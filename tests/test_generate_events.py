"""The generator is the foundation of every other test, so it is tested first and hardest."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipelines.generate_events import ScenarioConfig, generate, load_experiment

SMALL = 5_000


@pytest.fixture(scope="module")
def small_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Path, dict]]:
    runs = {}
    for name, cfg in {
        "healthy": ScenarioConfig(users=SMALL),
        "healthy_again": ScenarioConfig(users=SMALL),
        "other_seed": ScenarioConfig(users=SMALL, seed=7),
        "srm": ScenarioConfig(users=SMALL, srm=True),
        "cancel_spike": ScenarioConfig(users=SMALL, cancel_spike=True),
    }.items():
        out = tmp_path_factory.mktemp(name)
        runs[name] = (out, generate(cfg, out))
    return runs


def _exposures(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path / "user_exposures.parquet")


def _orders(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path / "checkout_orders.parquet")


def test_same_seed_is_byte_identical(small_runs):
    (_, a), (_, b) = small_runs["healthy"], small_runs["healthy_again"]
    assert a["files"] == b["files"]
    assert a["ground_truth"] == b["ground_truth"]


def test_different_seed_changes_the_data(small_runs):
    (_, a), (_, b) = small_runs["healthy"], small_runs["other_seed"]
    assert a["files"] != b["files"]


def test_manifest_row_counts_match_the_files(small_runs):
    out, manifest = small_runs["healthy"]
    counts = manifest["row_counts"]
    assert counts["user_exposures"] == len(_exposures(out))
    assert counts["checkout_orders"] == len(_orders(out))
    lines = sum(
        len(p.read_text().splitlines()) for p in (out / "courier_deliveries").glob("*.jsonl")
    )
    assert counts["courier_deliveries"] == lines


def test_every_edge_case_is_actually_injected(small_runs):
    _, manifest = small_runs["healthy"]
    truth = manifest["ground_truth"]
    for key in [
        "duplicate_exposure_events",
        "variant_label_noise_rows",
        "crossover_users",
        "duplicate_order_events",
        "pre_exposure_orders",
        "post_window_orders",
        "unexposed_user_orders",
        "duplicate_courier_events",
        "late_arriving_courier_events",
        "epoch_ms_courier_events",
        "pre_history_leakage_rows",
        "duplicate_pre_history_rows",
    ]:
        assert truth[key] > 0, key
    assert truth["srm_dropped_users"] == 0


def test_order_exclusions_partition_all_orders(small_runs):
    _, manifest = small_runs["healthy"]
    t = manifest["ground_truth"]
    assert t["orders_total"] == (
        t["attributed_orders"]
        + t["pre_exposure_orders"]
        + t["post_window_orders"]
        + t["unexposed_user_orders"]
        + t["crossover_user_orders"]
    )


def test_assignment_is_balanced(small_runs):
    _, manifest = small_runs["healthy"]
    t = manifest["ground_truth"]
    share = t["users_assigned_treatment"] / t["users_simulated"]
    assert abs(share - 0.5) < 3 * np.sqrt(0.25 / t["users_simulated"])


def test_timestamps_respect_the_experiment_window(small_runs):
    out, _ = small_runs["healthy"]
    exp = load_experiment()
    start = pd.Timestamp(exp.start_ms, unit="ms")
    end = pd.Timestamp(exp.end_ms, unit="ms")
    exposures = _exposures(out)
    assert exposures["exposed_at"].between(start, end, inclusive="left").all()
    assert (exposures["received_at"] >= exposures["exposed_at"]).all()
    history = pd.read_parquet(out / "user_pre_experiment_history.parquet")
    pre_start = start - pd.Timedelta(days=exp.pre_period_days)
    assert (history["order_placed_at"] >= pre_start).all()
    leaked = history["order_placed_at"] >= start
    assert history.loc[leaked, "order_placed_at"].lt(start + pd.Timedelta(days=1)).all()


def test_srm_toggle_drops_only_the_buggy_treatment_build(small_runs):
    healthy_out, healthy = small_runs["healthy"]
    srm_out, srm = small_runs["srm"]
    assert srm["ground_truth"]["srm_dropped_users"] > 0
    baseline = _exposures(healthy_out)
    after = _exposures(srm_out)
    missing = set(baseline["user_id"]) - set(after["user_id"])
    assert len(missing) == srm["ground_truth"]["srm_dropped_users"]
    dropped = baseline[baseline["user_id"].isin(missing)]
    assert set(dropped["platform"]) == {"android"}
    assert set(dropped["app_version"]) == {"8.12.0"}
    first = dropped.sort_values("exposed_at").groupby("user_id")["variant"].first()
    assert set(first.str.strip().str.lower()) == {"treatment"}
    # Scenario isolation: everyone else's exposure log is untouched.
    keys = ["event_id", "received_at"]
    kept = baseline[~baseline["user_id"].isin(missing)]
    pd.testing.assert_frame_equal(
        kept.sort_values(keys).reset_index(drop=True),
        after.sort_values(keys).reset_index(drop=True),
    )
    assert healthy["files"]["checkout_orders.parquet"] == srm["files"]["checkout_orders.parquet"]


def test_cancel_spike_is_confined_to_food_orders_at_the_dinner_peak(small_runs):
    healthy_out, healthy = small_runs["healthy"]
    spike_out, spike = small_runs["cancel_spike"]
    assert healthy["files"]["user_exposures.parquet"] == spike["files"]["user_exposures.parquet"]
    assert spike["root_causes"]["order_cancel_rate"]["segment"] == "food:dinner_peak"
    assert healthy["root_causes"] == {}

    def latest(out: Path) -> pd.DataFrame:
        orders = _orders(out).drop_duplicates("order_event_id")
        return orders.sort_values("updated_at").groupby("order_id").last()

    # A user's assignment is the variant of their first exposure (crossovers flip later ones).
    first = _exposures(healthy_out).sort_values("exposed_at").groupby("user_id")["variant"].first()
    treated = set(first[first.str.strip().str.lower() == "treatment"].index)
    before, after = latest(healthy_out), latest(spike_out)
    hour = pd.to_datetime(before["placed_at"]).dt.hour
    segment = (
        before["user_id"].isin(treated) & (before["order_type"] == "food") & hour.between(17, 20)
    )
    # Outside the segment every order's outcome is byte-for-byte the healthy one.
    pd.testing.assert_series_equal(before.loc[~segment, "status"], after.loc[~segment, "status"])
    rate_before = (before.loc[segment, "status"] == "canceled").mean()
    rate_after = (after.loc[segment, "status"] == "canceled").mean()
    assert rate_after > rate_before + 0.10
    assert spike["ground_truth"]["cancel_spike_segment_orders"] == int(segment.sum())


def test_courier_partitions_are_by_ingestion_date(small_runs):
    out, _ = small_runs["healthy"]
    for part in (out / "courier_deliveries").glob("*.jsonl"):
        day = part.stem.removeprefix("courier_events_")
        ingested = [json.loads(line)["ingested_at"] for line in part.read_text().splitlines()]
        assert all(ts.startswith(day) for ts in ingested), part.name
