"""Deterministic generator for the raw event logs behind the ETA-promise checkout experiment.

It writes the four raw datasets a food & parcel delivery platform would land in its lake,
including the mess real pipelines have to survive:

    user_exposures.parquet               client exposure events
    checkout_orders.parquet              order CDC rows (placed -> canceled updates)
    courier_deliveries/*.jsonl           courier-app events, one file per ingestion date
    user_pre_experiment_history.parquet  30-day pre-period order extract

and `_manifest.json`, the ground-truth count of every injected edge case. The dbt audit mart
(`mart_data_quality_audit`) must find exactly these counts; `tests/test_pipeline_integrity.py`
enforces it.

Injected edge cases
    * replayed exposure, order and courier events (same event id, later receipt)
    * variant labels with inconsistent casing/whitespace ("Treatment", " control ")
    * crossover users who were logged in both variants (identity merge)
    * orders placed before the user's first exposure, and orders after the window closes
    * orders from users who were never exposed
    * late-arriving courier events (phone reconnects 1-4 days later) in later partitions
    * legacy courier app sending epoch-millisecond timestamps
    * a pre-period extract that ran a day late and leaks experiment-period orders
    * --srm: treatment exposures silently dropped on one Android build (biased, not random)
    * --cancel-spike: the treatment raises cancellations, but only on food orders placed at the
      dinner peak (17:00-20:59), where restaurants cannot keep the promised window

Each scenario's root cause is recorded under `root_causes` in the manifest, so the AI
investigation (src/investigator.py) can be graded on whether it finds it.

Every random draw comes from per-component streams spawned from one seed, and draws are made
unconditionally, so scenario toggles change only the component they target. Same arguments ->
byte-identical files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

GENERATOR_VERSION = "1.1.0"
REPO_ROOT = Path(__file__).resolve().parents[1]
SEEDS_DIR = REPO_ROOT / "dbt" / "seeds"
LOG = logging.getLogger("generate_events")

MS_PER_SECOND = 1_000
MS_PER_MIN = 60_000
MS_PER_DAY = 86_400_000

PLATFORMS = np.array(["ios", "android", "web"])
PLATFORM_WEIGHTS = np.array([0.46, 0.40, 0.14])
CITIES = np.array(["New York", "Chicago", "Los Angeles", "Austin", "Seattle", "Atlanta"])
CITY_WEIGHTS = np.array([0.30, 0.18, 0.20, 0.10, 0.12, 0.10])
APP_VERSIONS: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "ios": (np.array(["9.4.1", "9.4.2"]), np.array([0.35, 0.65])),
    "android": (np.array(["8.11.3", "8.12.0"]), np.array([0.45, 0.55])),
    "web": (np.array(["web-2026.11"]), np.array([1.0])),
}
SRM_BUGGY_PLATFORM = "android"
SRM_BUGGY_APP_VERSION = "8.12.0"

# Behavioural parameters (probabilities). These are the only place they are written down.
BASE_CANCEL_RATE = 0.035
TREATMENT_CANCEL_UPLIFT = 0.0  # healthy scenario: no true effect on cancellations
# --cancel-spike: the badge promises windows restaurants cannot keep at the dinner rush, so
# treated food orders placed 17:00-20:59 are canceled far more often. Nothing else changes.
SPIKE_SEGMENT_CANCEL_UPLIFT = 0.20
# [start, end) hour of day on the one clock every timestamp uses (UTC). Cities have no time
# zones here, and orders are spread evenly over the day, so this is a band of hours rather
# than a demand peak. dbt repeats the band in fct_orders.sql (`daypart`): change both.
DINNER_PEAK_HOURS = (17, 21)
MS_PER_HOUR = 3_600_000
FAILED_DELIVERY_RATE = 0.004
BACKGROUND_USER_SHARE = 0.08

# Edge-case injection rates.
EXPOSURE_REPLAY_RATE = 0.015
VARIANT_NOISE_RATE = 0.01
CROSSOVER_RATE = 0.004
PRE_EXPOSURE_ORDER_RATE = 0.08
POST_WINDOW_ORDER_RATE = 0.05
ORDER_REPLAY_RATE = 0.01
COURIER_LATE_RATE = 0.07
COURIER_RETRY_RATE = 0.02
COURIER_EPOCH_RATE = 0.03
HISTORY_DUPLICATE_RATE = 0.005
HISTORY_EXTRACT_LAG_MS = MS_PER_DAY  # the extract ran a day late, so it leaks day-one orders

RAW_FILES = (
    "user_exposures.parquet",
    "checkout_orders.parquet",
    "user_pre_experiment_history.parquet",
    "_manifest.json",
)
COURIER_DIR = "courier_deliveries"


@dataclass(frozen=True)
class Experiment:
    """Experiment metadata, read from the dbt seeds so there is one source of truth."""

    experiment_id: str
    start_ms: int
    end_ms: int
    pre_period_days: int
    control: str
    treatment: str
    treatment_allocation: float

    @property
    def window_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass(frozen=True)
class ScenarioConfig:
    seed: int = 42
    users: int = 60_000
    srm: bool = False
    cancel_spike: bool = False
    conversion_lift_pp: float = 1.0
    delivery_delay_mins: float = 0.6

    @property
    def scenario(self) -> str:
        if self.srm and self.cancel_spike:
            return "srm+cancel_spike"
        if self.srm:
            return "srm"
        if self.cancel_spike:
            return "cancel_spike"
        if self.conversion_lift_pp == 0:
            return "flat"
        return "healthy"


def _parse_ts_ms(value: str) -> int:
    parsed = datetime.strptime(value.strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    return int(parsed.timestamp() * MS_PER_SECOND)


def load_experiment(seeds_dir: Path = SEEDS_DIR) -> Experiment:
    with (seeds_dir / "experiments.csv").open(newline="") as fh:
        experiment = next(csv.DictReader(fh))
    with (seeds_dir / "experiment_variants.csv").open(newline="") as fh:
        variants = [
            r for r in csv.DictReader(fh) if r["experiment_id"] == experiment["experiment_id"]
        ]
    controls = [v for v in variants if v["is_control"].strip().lower() == "true"]
    treatments = [v for v in variants if v["is_control"].strip().lower() != "true"]
    if len(controls) != 1 or len(treatments) != 1:
        raise ValueError("the generator supports exactly one control and one treatment variant")
    return Experiment(
        experiment_id=experiment["experiment_id"],
        start_ms=_parse_ts_ms(experiment["start_at"]),
        end_ms=_parse_ts_ms(experiment["end_at"]),
        pre_period_days=int(experiment["pre_period_days"]),
        control=controls[0]["variant"],
        treatment=treatments[0]["variant"],
        treatment_allocation=float(treatments[0]["expected_allocation"]),
    )


# --------------------------------------------------------------------------- helpers


def _hash_buckets(user_ids: np.ndarray, salt: str) -> np.ndarray:
    """Deterministic [0, 1) bucket per user, the way production assignment services hash."""
    return np.fromiter(
        (
            int.from_bytes(hashlib.sha256(f"{salt}:{u}".encode()).digest()[:8], "big") / 2**64
            for u in user_ids
        ),
        dtype=np.float64,
        count=len(user_ids),
    )


def _uuids(rng: np.random.Generator, size: int) -> np.ndarray:
    raw = rng.integers(0, np.iinfo(np.int64).max, size=(size, 2), dtype=np.int64)
    out = np.empty(size, dtype=object)
    for i, (a, b) in enumerate(raw):
        h = f"{a:016x}{b:016x}"
        out[i] = f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"
    return out


def _minutes(values: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(values, dtype=np.float64) * MS_PER_MIN).astype(np.int64)


def _iso(ms: np.ndarray) -> np.ndarray:
    return np.datetime_as_string(np.asarray(ms, dtype="datetime64[ms]"), unit="ms")


def _order_attributes(rng: np.random.Generator, size: int) -> dict[str, np.ndarray]:
    is_food = rng.random(size) < 0.78
    food_gross = rng.lognormal(np.log(29.0), 0.45, size)
    parcel_gross = rng.lognormal(np.log(15.0), 0.50, size)
    gross = np.round(np.clip(np.where(is_food, food_gross, parcel_gross), 6.0, 400.0), 2)
    has_promo = rng.random(size) < 0.25
    discount = np.where(has_promo, np.round(np.minimum(gross * 0.2, 8.0), 2), 0.0)
    fee = np.where(
        is_food,
        rng.choice(np.array([2.99, 3.99, 4.99]), size),
        rng.choice(np.array([5.99, 7.99]), size),
    )
    eta = np.where(is_food, rng.integers(34, 46, size), rng.integers(30, 42, size))
    return {
        "order_type": np.where(is_food, "food", "parcel").astype(object),
        "gross_order_value": gross,
        "discount_amount": discount,
        "delivery_fee": fee,
        "promised_eta_mins": eta.astype(np.int32),
    }


def _write_parquet(df: pd.DataFrame, schema: pa.Schema, path: Path) -> None:
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    pq.write_table(table, path, compression="zstd")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_id(file_hashes: dict[str, str]) -> str:
    """Identity of a landed batch: a digest of its file hashes, so equal data gets an equal id."""
    payload = json.dumps(file_hashes, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


# --------------------------------------------------------------------------- generation


def generate(cfg: ScenarioConfig, out_dir: Path, experiment: Experiment | None = None) -> dict:
    """Generate all raw datasets for one scenario into `out_dir` and return the manifest."""
    exp = experiment or load_experiment()
    streams = np.random.SeedSequence(cfg.seed).spawn(6)
    rng_users, rng_expo, rng_orders, rng_courier, rng_history, rng_ids = (
        np.random.default_rng(s) for s in streams
    )
    truth: dict[str, int] = {}

    # ---- users: the experiment population plus background users who never see checkout
    n = cfg.users
    n_background = round(n * BACKGROUND_USER_SHARE)
    n_all = n + n_background
    user_id = np.array([f"u_{i:06d}" for i in range(1, n_all + 1)], dtype=object)
    platform = rng_users.choice(PLATFORMS, size=n_all, p=PLATFORM_WEIGHTS)
    city = rng_users.choice(CITIES, size=n_all, p=CITY_WEIGHTS)
    app_version = np.empty(n_all, dtype=object)
    for name, (versions, weights) in APP_VERSIONS.items():
        mask = platform == name
        app_version[mask] = rng_users.choice(versions, size=int(mask.sum()), p=weights)
    propensity = rng_users.gamma(shape=0.5, scale=3.2, size=n_all)  # latent orders per 30 days
    is_treatment = _hash_buckets(user_id, exp.experiment_id) < exp.treatment_allocation
    in_experiment = np.arange(n_all) < n
    arrival = rng_users.beta(1.0, 1.6, size=n_all)
    first_exposed = exp.start_ms + np.floor(arrival * exp.window_ms).astype(np.int64)

    # ---- exposures (experiment population only)
    extra = np.where(in_experiment, rng_expo.poisson(1.0 + 0.4 * propensity), 0)
    first_extra_row = n + np.concatenate([[0], np.cumsum(extra[:n])[:-1]])
    owner_extra = np.repeat(np.arange(n), extra[:n])
    span = exp.end_ms - first_exposed[owner_extra]
    extra_ms = first_exposed[owner_extra] + np.floor(
        rng_expo.random(len(owner_extra)) * span
    ).astype(np.int64)
    expo_owner = np.concatenate([np.arange(n), owner_extra])
    expo_ms = np.concatenate([first_exposed[:n], extra_ms])
    expo_variant = np.where(is_treatment[expo_owner], exp.treatment, exp.control).astype(object)

    # SRM bug: on Android 8.12.0 the treatment badge crashes before the exposure event fires.
    # Crashes cluster on low-end devices, whose owners also convert less -> biased, not random.
    srm_draw = rng_expo.random(n)
    low_intent = propensity[:n] < np.median(propensity[:n])
    buggy = (
        is_treatment[:n]
        & (platform[:n] == SRM_BUGGY_PLATFORM)
        & (app_version[:n] == SRM_BUGGY_APP_VERSION)
    )
    dropped = cfg.srm & buggy & (srm_draw < np.where(low_intent, 0.40, 0.08))
    truth["srm_dropped_users"] = int(dropped.sum())

    # Crossovers: a later exposure logged under the other variant (logged-out -> logged-in merge).
    crossover_draw = rng_expo.random(n)
    crossover = (extra[:n] >= 1) & (crossover_draw < CROSSOVER_RATE) & ~dropped
    flip_rows = first_extra_row[crossover]
    expo_variant[flip_rows] = np.where(
        expo_variant[flip_rows] == exp.treatment, exp.control, exp.treatment
    )
    truth["crossover_users"] = int(crossover.sum())

    n_expo = len(expo_owner)
    received_ms = expo_ms + np.floor(rng_expo.exponential(1.5, n_expo) * MS_PER_SECOND).astype(
        np.int64
    )
    noise_draw = rng_expo.random(n_expo)
    noise_kind = rng_expo.integers(0, 3, n_expo)
    replay_draw = rng_expo.random(n_expo)
    replay_delay = np.floor(rng_expo.uniform(1, 30, n_expo) * MS_PER_SECOND).astype(np.int64)
    expo_ids = _uuids(rng_ids, n_expo)

    labels = expo_variant.copy()
    noisy = noise_draw < VARIANT_NOISE_RATE
    for kind, transform in enumerate((str.title, str.upper, lambda s: f" {s} ")):
        rows = noisy & (noise_kind == kind)
        labels[rows] = [transform(v) for v in labels[rows]]

    keep = ~dropped[expo_owner]
    exposures = pd.DataFrame(
        {
            "event_id": expo_ids,
            "user_id": user_id[expo_owner],
            "experiment_id": exp.experiment_id,
            "variant": labels,
            "exposed_at": expo_ms,
            "received_at": received_ms,
            "platform": platform[expo_owner],
            "city": city[expo_owner],
            "app_version": app_version[expo_owner],
        }
    )[keep]
    replays = exposures[replay_draw[keep] < EXPOSURE_REPLAY_RATE].copy()
    replays["received_at"] = (
        replays["received_at"] + replay_delay[keep][replay_draw[keep] < EXPOSURE_REPLAY_RATE]
    )
    truth["duplicate_exposure_events"] = len(replays)
    exposures = pd.concat([exposures, replays], ignore_index=True)
    exposures = exposures.iloc[rng_expo.permutation(len(exposures))].reset_index(drop=True)
    truth["variant_label_noise_rows"] = int(
        (exposures["variant"] != exposures["variant"].str.strip().str.lower()).sum()
    )
    logged = ~dropped
    truth["users_exposed_logged"] = int(logged.sum())
    clean_population = logged & ~crossover  # who the analysis can use

    # ---- experiment-period orders
    prop_n = propensity[:n]
    base = 1.0 - np.exp(-(0.05 + 0.45 * prop_n))
    base += np.select([platform[:n] == "web", platform[:n] == "ios"], [-0.04, 0.015], 0.0)
    p_convert = np.clip(base + is_treatment[:n] * cfg.conversion_lift_pp / 100.0, 0.001, 0.999)
    converted = rng_orders.random(n) < p_convert
    extra_orders = rng_orders.poisson(0.35 * prop_n)
    n_orders = np.where(converted, 1 + extra_orders, 0)
    owner_main = np.repeat(np.arange(n), n_orders)
    rank = np.arange(len(owner_main)) - np.repeat(np.cumsum(n_orders) - n_orders, n_orders)
    first_gap = np.floor(rng_orders.exponential(25.0, len(owner_main)) * MS_PER_MIN).astype(
        np.int64
    )
    later_frac = rng_orders.random(len(owner_main))
    fe = first_exposed[owner_main]
    placed_main = np.where(
        rank == 0, fe + first_gap, fe + np.floor(later_frac * (exp.end_ms - fe)).astype(np.int64)
    )

    # Orders placed before the first exposure (reorder shortcut that bypasses checkout).
    pre_draw = rng_orders.random(n)
    pre_frac = rng_orders.random(n)
    eligible = (first_exposed[:n] - exp.start_ms) > MS_PER_DAY
    owner_pre = np.flatnonzero(eligible & (pre_draw < PRE_EXPOSURE_ORDER_RATE))
    placed_pre = exp.start_ms + np.floor(
        pre_frac[owner_pre] * (first_exposed[owner_pre] - exp.start_ms)
    ).astype(np.int64)

    # Orders converters place after the window closes (the checkout extract runs 3 days past end).
    post_draw = rng_orders.random(n)
    post_frac = rng_orders.random(n)
    owner_post = np.flatnonzero(converted & (post_draw < POST_WINDOW_ORDER_RATE))
    placed_post = exp.end_ms + np.floor(post_frac[owner_post] * 3 * MS_PER_DAY).astype(np.int64)

    # Orders from background users who never reach the experiment's checkout screen.
    bg_owner_pool = np.arange(n, n_all)
    bg_counts = rng_orders.poisson(0.9 * propensity[n:])
    owner_bg = np.repeat(bg_owner_pool, bg_counts)
    placed_bg = exp.start_ms + np.floor(rng_orders.random(len(owner_bg)) * exp.window_ms).astype(
        np.int64
    )

    order_owner = np.concatenate([owner_main, owner_pre, owner_post, owner_bg])
    order_kind = np.concatenate(
        [
            np.full(len(owner_main), "main", dtype=object),
            np.full(len(owner_pre), "pre_exposure", dtype=object),
            np.full(len(owner_post), "post_window", dtype=object),
            np.full(len(owner_bg), "background", dtype=object),
        ]
    )
    placed = np.concatenate([placed_main, placed_pre, placed_post, placed_bg])
    m = len(order_owner)
    attrs = _order_attributes(rng_orders, m)
    treated_order = is_treatment[order_owner] & in_experiment[order_owner]
    hour = (placed // MS_PER_HOUR) % 24
    dinner_peak = (hour >= DINNER_PEAK_HOURS[0]) & (hour < DINNER_PEAK_HOURS[1])
    spike_segment = treated_order & (attrs["order_type"] == "food") & dinner_peak
    cancel_uplift = np.where(
        spike_segment & cfg.cancel_spike, SPIKE_SEGMENT_CANCEL_UPLIFT, TREATMENT_CANCEL_UPLIFT
    )
    cancel_draw = rng_orders.random(m)
    canceled = cancel_draw < BASE_CANCEL_RATE + treated_order * cancel_uplift
    truth["cancel_spike_segment_orders"] = int(spike_segment.sum()) if cfg.cancel_spike else 0
    cancel_ms = placed + np.floor(rng_orders.uniform(1, 15, m) * MS_PER_MIN).astype(np.int64)

    # ---- pre-period history (30 days before start)
    pre_counts = rng_history.poisson(propensity)
    hist_owner = np.repeat(np.arange(n_all), pre_counts)
    h = len(hist_owner)
    hist_placed = (
        exp.start_ms
        - 1
        - np.floor(rng_history.random(h) * (exp.pre_period_days * MS_PER_DAY - 1)).astype(np.int64)
    )
    hist_attrs = _order_attributes(rng_history, h)
    hist_canceled = rng_history.random(h) < BASE_CANCEL_RATE

    # ---- order ids: one sequence across history and experiment orders, in time order
    all_placed = np.concatenate([hist_placed, placed])
    all_owner = np.concatenate([hist_owner, order_owner])
    sequence = np.lexsort((all_owner, all_placed))
    all_ids = np.empty(len(all_placed), dtype=object)
    all_ids[sequence] = [f"o_{i:07d}" for i in range(1, len(all_placed) + 1)]
    hist_ids, order_ids = all_ids[:h], all_ids[h:]

    # ---- checkout_orders CDC rows: one 'placed' row per order, plus a 'canceled' update
    orders = pd.DataFrame(
        {
            "order_id": order_ids,
            "user_id": user_id[order_owner],
            "placed_at": placed,
            **attrs,
        }
    )
    placed_rows = orders.assign(status="placed", updated_at=orders["placed_at"])
    cancel_rows = orders[canceled].assign(status="canceled", updated_at=cancel_ms[canceled])
    cdc = pd.concat([placed_rows, cancel_rows], ignore_index=True)
    cdc["order_event_id"] = _uuids(rng_ids, len(cdc))
    cdc["currency"] = "USD"
    order_replay = rng_orders.random(len(cdc)) < ORDER_REPLAY_RATE
    truth["duplicate_order_events"] = int(order_replay.sum())
    cdc = pd.concat([cdc, cdc[order_replay]], ignore_index=True)
    cdc = cdc.iloc[rng_orders.permutation(len(cdc))].reset_index(drop=True)
    cdc = cdc[
        [
            "order_event_id",
            "order_id",
            "user_id",
            "status",
            "placed_at",
            "updated_at",
            "order_type",
            "gross_order_value",
            "discount_amount",
            "delivery_fee",
            "promised_eta_mins",
            "currency",
        ]
    ]
    truth["orders_total"] = int(m)
    truth["canceled_orders"] = int(canceled.sum())

    # Ground truth for attribution exclusions (population: users the analysis keeps).
    owner_in_clean = np.zeros(m, dtype=bool)
    owner_in_clean[order_owner < n] = clean_population[order_owner[order_owner < n]]
    owner_crossover = np.zeros(m, dtype=bool)
    owner_crossover[order_owner < n] = crossover[order_owner[order_owner < n]]
    owner_logged = np.zeros(m, dtype=bool)
    owner_logged[order_owner < n] = logged[order_owner[order_owner < n]]
    post_window = placed >= exp.end_ms
    truth["pre_exposure_orders"] = int((owner_in_clean & (order_kind == "pre_exposure")).sum())
    truth["post_window_orders"] = int((owner_in_clean & post_window).sum())
    truth["unexposed_user_orders"] = int((~owner_logged).sum())
    truth["crossover_user_orders"] = int(owner_crossover.sum())
    truth["attributed_orders"] = int((owner_in_clean & (order_kind == "main") & ~post_window).sum())

    # ---- courier events: assigned -> picked_up -> delivered | delivery_failed
    is_food = attrs["order_type"] == "food"
    assign_delay = rng_courier.gamma(2.0, 1.5, m)
    prep = np.clip(rng_courier.normal(np.where(is_food, 14.0, 9.0), 4.0), 4.0, 45.0)
    travel = rng_courier.gamma(6.0, 2.6, m) + treated_order * cfg.delivery_delay_mins
    failed = rng_courier.random(m) < FAILED_DELIVERY_RATE
    courier_id = rng_courier.integers(1, 2501, m)
    assigned_ms = placed + _minutes(assign_delay)
    picked_ms = placed + _minutes(np.maximum(prep, assign_delay + 1.0))
    done_ms = picked_ms + _minutes(travel)
    has_assigned = ~canceled | (assigned_ms < cancel_ms)
    slot_order = np.concatenate([np.arange(m)] * 3)
    slot_type = np.concatenate(
        [
            np.full(m, "courier_assigned", dtype=object),
            np.full(m, "picked_up", dtype=object),
            np.where(failed, "delivery_failed", "delivered").astype(object),
        ]
    )
    slot_ms = np.concatenate([assigned_ms, picked_ms, done_ms])
    slot_exists = np.concatenate([has_assigned, ~canceled, ~canceled])
    n_slots = len(slot_order)
    late_draw = rng_courier.random(n_slots)
    late_lag = np.floor(rng_courier.uniform(1.0, 4.0, n_slots) * MS_PER_DAY).astype(np.int64)
    normal_lag = np.floor(rng_courier.exponential(90.0, n_slots) * MS_PER_SECOND).astype(np.int64)
    epoch_draw = rng_courier.random(n_slots)
    retry_draw = rng_courier.random(n_slots)
    retry_lag = np.floor(rng_courier.uniform(5, 120, n_slots) * MS_PER_SECOND).astype(np.int64)
    slot_ids = _uuids(rng_ids, n_slots)

    is_late = late_draw < COURIER_LATE_RATE
    ingested_ms = slot_ms + np.where(is_late, late_lag, normal_lag)
    as_epoch = epoch_draw < COURIER_EPOCH_RATE
    sel = slot_exists
    event_at_text = _iso(slot_ms).astype(object)
    event_at_value = np.where(as_epoch, slot_ms, event_at_text).astype(object)
    courier = pd.DataFrame(
        {
            "courier_event_id": slot_ids[sel],
            "order_id": order_ids[slot_order[sel]],
            "courier_id": [f"c_{c:04d}" for c in courier_id[slot_order[sel]]],
            "event_type": slot_type[sel],
            "event_at": event_at_value[sel],
            "ingested_ms": ingested_ms[sel],
        }
    )
    truth["courier_events_unique"] = len(courier)
    truth["late_arriving_courier_events"] = int(is_late[sel].sum())
    truth["epoch_ms_courier_events"] = int(as_epoch[sel].sum())
    retries = courier[retry_draw[sel] < COURIER_RETRY_RATE].copy()
    retries["ingested_ms"] = (
        retries["ingested_ms"] + retry_lag[sel][retry_draw[sel] < COURIER_RETRY_RATE]
    )
    truth["duplicate_courier_events"] = len(retries)
    courier = pd.concat([courier, retries], ignore_index=True)
    courier["ingested_at"] = _iso(courier["ingested_ms"].to_numpy())
    courier["ingest_date"] = courier["ingested_at"].str.slice(0, 10)
    courier = courier.sort_values(["ingested_ms", "courier_event_id"], kind="stable")

    # ---- pre-period history extract (ran a day late -> leaks day-one experiment orders)
    leak = (placed >= exp.start_ms) & (placed < exp.start_ms + HISTORY_EXTRACT_LAG_MS)
    history = pd.DataFrame(
        {
            "order_id": np.concatenate([hist_ids, order_ids[leak]]),
            "user_id": np.concatenate([user_id[hist_owner], user_id[order_owner[leak]]]),
            "order_placed_at": np.concatenate([hist_placed, placed[leak]]),
            "order_type": np.concatenate([hist_attrs["order_type"], attrs["order_type"][leak]]),
            "net_order_value": np.round(
                np.concatenate(
                    [
                        hist_attrs["gross_order_value"] - hist_attrs["discount_amount"],
                        (attrs["gross_order_value"] - attrs["discount_amount"])[leak],
                    ]
                ),
                2,
            ),
            "was_canceled": np.concatenate([hist_canceled, canceled[leak]]),
        }
    )
    history["extracted_at"] = exp.start_ms + HISTORY_EXTRACT_LAG_MS + 2 * 60 * MS_PER_MIN
    truth["pre_history_rows_unique"] = len(history)
    truth["pre_history_leakage_rows"] = int(leak.sum())
    hist_dupe = rng_history.random(len(history)) < HISTORY_DUPLICATE_RATE
    truth["duplicate_pre_history_rows"] = int(hist_dupe.sum())
    history = pd.concat([history, history[hist_dupe]], ignore_index=True)
    history = history.iloc[rng_history.permutation(len(history))].reset_index(drop=True)

    truth["users_simulated"] = int(n)
    truth["users_background"] = int(n_background)
    truth["users_assigned_treatment"] = int(is_treatment[:n].sum())

    # ---- write
    out_dir.mkdir(parents=True, exist_ok=True)
    _clean_outputs(out_dir)
    ts_ms = pa.timestamp("ms")
    _write_parquet(
        exposures,
        pa.schema(
            [
                ("event_id", pa.string()),
                ("user_id", pa.string()),
                ("experiment_id", pa.string()),
                ("variant", pa.string()),
                ("exposed_at", ts_ms),
                ("received_at", ts_ms),
                ("platform", pa.string()),
                ("city", pa.string()),
                ("app_version", pa.string()),
            ]
        ),
        out_dir / "user_exposures.parquet",
    )
    _write_parquet(
        cdc,
        pa.schema(
            [
                ("order_event_id", pa.string()),
                ("order_id", pa.string()),
                ("user_id", pa.string()),
                ("status", pa.string()),
                ("placed_at", ts_ms),
                ("updated_at", ts_ms),
                ("order_type", pa.string()),
                ("gross_order_value", pa.float64()),
                ("discount_amount", pa.float64()),
                ("delivery_fee", pa.float64()),
                ("promised_eta_mins", pa.int32()),
                ("currency", pa.string()),
            ]
        ),
        out_dir / "checkout_orders.parquet",
    )
    _write_parquet(
        history,
        pa.schema(
            [
                ("order_id", pa.string()),
                ("user_id", pa.string()),
                ("order_placed_at", ts_ms),
                ("order_type", pa.string()),
                ("net_order_value", pa.float64()),
                ("was_canceled", pa.bool_()),
                ("extracted_at", ts_ms),
            ]
        ),
        out_dir / "user_pre_experiment_history.parquet",
    )
    courier_dir = out_dir / COURIER_DIR
    courier_dir.mkdir(exist_ok=True)
    columns = [
        "courier_event_id",
        "order_id",
        "courier_id",
        "event_type",
        "event_at",
        "ingested_at",
    ]
    for ingest_date, part in courier.groupby("ingest_date", sort=True):
        lines = [
            json.dumps(
                {
                    c: (int(v) if isinstance(v, np.integer) else v)
                    for c, v in zip(columns, row, strict=True)
                }
            )
            for row in part[columns].itertuples(index=False, name=None)
        ]
        (courier_dir / f"courier_events_{ingest_date}.jsonl").write_text("\n".join(lines) + "\n")

    files = sorted(
        [p for p in out_dir.glob("*.parquet")] + sorted(courier_dir.glob("*.jsonl")),
        key=lambda p: p.relative_to(out_dir).as_posix(),
    )
    file_hashes = {p.relative_to(out_dir).as_posix(): _sha256(p) for p in files}
    manifest = {
        "run_id": _run_id(file_hashes),
        "generator_version": GENERATOR_VERSION,
        "scenario": cfg.scenario,
        "config": asdict(cfg),
        "experiment": {
            "experiment_id": exp.experiment_id,
            "start_at": _iso(np.array([exp.start_ms]))[0],
            "end_at": _iso(np.array([exp.end_ms]))[0],
            "pre_period_days": exp.pre_period_days,
            "control": exp.control,
            "treatment": exp.treatment,
            "treatment_allocation": exp.treatment_allocation,
        },
        "row_counts": {
            "user_exposures": len(exposures),
            "checkout_orders": len(cdc),
            "courier_deliveries": len(courier),
            "user_pre_experiment_history": len(history),
        },
        "ground_truth": dict(sorted(truth.items())),
        "root_causes": root_causes(cfg),
        "files": file_hashes,
    }
    (out_dir / "_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def root_causes(cfg: ScenarioConfig) -> dict[str, dict[str, str]]:
    """What an investigation should find, keyed by the symptom it explains."""
    causes: dict[str, dict[str, str]] = {}
    if cfg.srm:
        causes["sample_ratio_mismatch"] = {
            "dimension": "app_version",
            "segment": SRM_BUGGY_APP_VERSION,
            "detail": f"{SRM_BUGGY_PLATFORM} {SRM_BUGGY_APP_VERSION} drops treatment exposures",
        }
    if cfg.cancel_spike:
        causes["order_cancel_rate"] = {
            "dimension": "order_type_x_daypart",
            "segment": "food:dinner_peak",
            "detail": "treated food orders placed 17:00-20:59 are canceled more often",
        }
    return causes


def _clean_outputs(out_dir: Path) -> None:
    """Remove only files this generator owns, so stale partitions never leak into a new run."""
    for name in RAW_FILES:
        (out_dir / name).unlink(missing_ok=True)
    courier_dir = out_dir / COURIER_DIR
    if courier_dir.is_dir():
        for part in courier_dir.glob("courier_events_*.jsonl"):
            part.unlink()


# --------------------------------------------------------------------------- CLI


def _default_out_dir() -> Path:
    env = os.environ.get("RAW_DATA_DIR")
    return Path(env).expanduser().resolve() if env else REPO_ROOT / "data" / "raw"


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in {"1", "true", "yes", "on"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=int(os.environ.get("SEED", 42)))
    parser.add_argument("--users", type=int, default=int(os.environ.get("USERS", 60_000)))
    parser.add_argument(
        "--srm",
        action="store_true",
        default=_env_flag("SRM"),
        help="inject a sample ratio mismatch",
    )
    parser.add_argument(
        "--cancel-spike",
        action="store_true",
        default=_env_flag("CANCEL_SPIKE"),
        help="make the treatment raise cancellations",
    )
    parser.add_argument(
        "--conversion-lift-pp",
        type=float,
        default=float(os.environ.get("CONVERSION_LIFT_PP", 1.0)),
        help="true treatment effect on conversion probability, in percentage points",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="output dir (default: $RAW_DATA_DIR)"
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    cfg = ScenarioConfig(
        seed=args.seed,
        users=args.users,
        srm=args.srm,
        cancel_spike=args.cancel_spike,
        conversion_lift_pp=args.conversion_lift_pp,
    )
    out_dir = (args.out or _default_out_dir()).resolve()
    started = time.perf_counter()
    manifest = generate(cfg, out_dir)
    LOG.info(
        "generated scenario=%s seed=%s users=%s into %s in %.1fs",
        manifest["scenario"],
        cfg.seed,
        cfg.users,
        out_dir,
        time.perf_counter() - started,
    )
    for table, rows in manifest["row_counts"].items():
        LOG.info("  %-28s %9s rows", table, f"{rows:,}")
    LOG.info("  injected edge cases: %s", json.dumps(manifest["ground_truth"]))


if __name__ == "__main__":
    main()
