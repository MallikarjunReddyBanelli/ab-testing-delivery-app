"""Whitelisted investigation tools: deterministic statistics over the warehouse.

The AI investigator (src/investigator.py) decides which of these to run; it never writes SQL.
Every query below is fixed text, with dimension and metric names taken from a closed list, so a
tool call can only ever read the marts it was written for.

* srm_by_dimension(dimension)      treatment share per segment, chi-square, and the same test on
                                   everyone *outside* the segment: a segment "localises" a sample
                                   ratio mismatch when it fails and the rest of traffic passes.
* segment_effect(metric, dimension) the treatment effect inside each segment and outside it, and
                                   their difference (an interaction test). Ratio metrics use the
                                   user-level delta method; the interaction's variance comes from
                                   per-user linearisation, so a user's orders in and out of the
                                   segment stay correlated, as they really are.
* effect_trend(metric)             the cumulative daily effect with its always-valid interval, and
                                   a week-1 vs week-2 exposure-cohort comparison (novelty).
* data_quality_by_variant()        data-quality rates per arm (mart_data_quality_by_variant).
* pipeline_stage_balance()         the treatment share before and after the pipeline's exclusions.

The search is exploratory, so every segment test of a run is one family: q-values are
Benjamini-Hochberg-adjusted across *all* calls made so far (src/reliability.py), and recomputed
when a later round adds tests.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from scipy import stats

from src.estimators import srm_test, two_proportion_ztest
from src.investigation_schema import (
    ORDER_DIMENSIONS,
    ORDER_METRICS,
    USER_DIMENSIONS,
    USER_METRICS,
    ToolCall,
)
from src.reliability import benjamini_hochberg

# per-user (numerator, denominator); None = one per user (a per-user mean)
METRIC_COLUMNS: dict[str, tuple[str, str | None]] = {
    "conversion_rate": ("conversion_flag", None),
    "net_order_value_per_user": ("net_order_value", None),
    "order_cancel_rate": ("orders_canceled", "orders_placed"),
    "avg_delivery_duration_mins": ("total_delivery_mins", "orders_delivered"),
    "late_delivery_rate": ("orders_late", "orders_delivered"),
}
ORDER_SEGMENT_SQL = {
    "order_type": "order_type",
    "daypart": "daypart",
    "order_type_x_daypart": "order_type || ':' || daypart",
}
DIMENSION_LABELS = {
    "platform": "platform",
    "app_version": "app version",
    "city": "city",
    "user_segment": "user segment",
    "exposure_week": "exposure cohort",
    "order_type": "order type",
    "daypart": "daypart",
    "order_type_x_daypart": "order type and daypart",
}


DAYPART_WORDS = {
    "breakfast": "at breakfast",
    "lunch": "at lunch",
    "afternoon": "in the afternoon",
    "dinner_peak": "at dinner peak",
    "late_night": "in the late night window",
}


def segment_label(dimension: str, segment: str) -> str:
    """Human wording for a segment: 'food:dinner_peak' -> 'food orders placed at dinner peak'.

    Labels keep the segment's own words, so a memo that names a root cause can be checked for it.
    """
    if dimension == "order_type_x_daypart":
        kind, part = segment.split(":", 1)
        return f"{kind} orders placed {DAYPART_WORDS.get(part, part.replace('_', ' '))}"
    if dimension == "order_type":
        return f"{segment} orders"
    if dimension == "daypart":
        return f"orders placed {DAYPART_WORDS.get(segment, segment.replace('_', ' '))}"
    if dimension == "app_version":
        return f"app version {segment}"
    if dimension == "city":
        return f"users in {segment}"
    if dimension == "exposure_week":
        return f"users first exposed in {segment.replace('_', ' ')}"
    return f"{segment} users"


def slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_").lower()


# --------------------------------------------------------------------------- result rows


class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str


class SrmSegmentRow(_Row):
    dimension: str
    segment: str
    control_users: int
    treatment_users: int
    treatment_share: float
    expected_share: float
    chi2: float
    p_value: float
    q_value: float = math.nan
    complement_treatment_share: float
    complement_p_value: float
    fails: bool = False
    localizes: bool = False


class SegmentEffectRow(_Row):
    metric: str
    dimension: str
    segment: str
    size_unit: Literal["users", "orders"]
    control_size: float
    treatment_size: float
    control_value: float
    treatment_value: float
    abs_diff: float
    ci_low: float
    ci_high: float
    p_value: float
    q_value: float = math.nan
    complement_abs_diff: float
    complement_p_value: float
    interaction_diff: float
    interaction_p_value: float
    interaction_q_value: float = math.nan
    large_enough: bool
    qualifies: bool = False


class QualityRow(_Row):
    check_name: str
    control_affected: int
    control_at_risk: int
    treatment_affected: int
    treatment_at_risk: int
    control_rate: float
    treatment_rate: float
    abs_diff: float
    p_value: float
    q_value: float = math.nan
    imbalanced: bool = False


class StageRow(_Row):
    stage: str
    stage_order: int
    control_users: int
    treatment_users: int
    treatment_share: float
    expected_share: float
    chi2: float
    p_value: float
    passed: bool


class TrendRow(_Row):
    metric: str
    estimator: str
    day_index: int
    estimate: float
    cs_low: float
    cs_high: float
    always_valid_p_value: float


class ToolResult(BaseModel):
    call_id: str
    round: int
    call: ToolCall
    srm: list[SrmSegmentRow] = []
    effects: list[SegmentEffectRow] = []
    quality: list[QualityRow] = []
    stages: list[StageRow] = []
    trend: list[TrendRow] = []


# --------------------------------------------------------------------------- validation


def call_issues(call: ToolCall) -> list[str]:
    """Argument rules the JSON schema cannot express."""
    issues = []
    needs_metric = call.tool in {"segment_effect", "effect_trend"}
    needs_dimension = call.tool in {"srm_by_dimension", "segment_effect"}
    if needs_metric and call.metric is None:
        issues.append(f"{call.tool} needs a metric")
    if not needs_metric and call.metric is not None:
        issues.append(f"{call.tool} takes no metric")
    if needs_dimension and call.dimension is None:
        issues.append(f"{call.tool} needs a dimension")
    if not needs_dimension and call.dimension is not None:
        issues.append(f"{call.tool} takes no dimension")
    if call.tool == "srm_by_dimension" and call.dimension in ORDER_DIMENSIONS:
        issues.append(f"srm_by_dimension needs a user dimension, not '{call.dimension}'")
    if (
        call.tool == "segment_effect"
        and call.metric in USER_METRICS
        and call.dimension in ORDER_DIMENSIONS
    ):
        issues.append(
            f"'{call.metric}' is a per-user metric and cannot be split by the order-level "
            f"dimension '{call.dimension}'"
        )
    return issues


def call_key(call: ToolCall) -> tuple[str, str | None, str | None]:
    return call.tool, call.metric, call.dimension


# --------------------------------------------------------------------------- warehouse access


@dataclass(frozen=True)
class ToolContext:
    experiment_id: str
    control: str
    treatment: str
    expected_share: float
    alpha: float
    srm_threshold: float
    min_segment_size: int
    overall_effects: dict[str, float]  # metric -> raw treatment - control (sign of "the effect")
    decision_estimators: dict[str, str]  # metric -> estimator of its sequential series


USERS_SQL = """
select
    f.user_id,
    f.variant,
    f.platform,
    f.city,
    d.app_version,
    d.user_segment,
    case when date_diff('day', v.start_at, f.first_exposed_at) < 7 then 'week_1'
         else 'week_2' end                                          as exposure_week,
    cast(f.conversion_flag as double)                              as conversion_flag,
    f.net_order_value,
    cast(f.orders_placed as double)                                as orders_placed,
    cast(f.orders_canceled as double)                              as orders_canceled,
    cast(f.orders_delivered as double)                             as orders_delivered,
    f.total_delivery_mins,
    cast(f.orders_late as double)                                  as orders_late
from marts.fct_experiment_user_metrics as f
inner join marts.dim_users as d
    on f.user_id = d.user_id
inner join (
    select distinct experiment_id, start_at from marts.dim_experiment_variants
) as v
    on f.experiment_id = v.experiment_id
where f.experiment_id = ?
order by f.user_id
"""

ORDER_SEGMENTS_SQL = """
select
    user_id,
    {segment} as segment,
    cast(count(*) as double)                                        as orders_placed,
    cast(count(*) filter (where is_canceled) as double)             as orders_canceled,
    cast(count(delivery_duration_mins) as double)                   as orders_delivered,
    coalesce(sum(delivery_duration_mins), 0)                        as total_delivery_mins,
    cast(count(*) filter (where is_late_delivery) as double)        as orders_late
from marts.fct_orders
where experiment_id = ?
group by all
"""


class Warehouse:
    """Read-only access to the marts the tools use, with per-run caching."""

    def __init__(self, con: duckdb.DuckDBPyConnection, ctx: ToolContext):
        self.con = con
        self.ctx = ctx
        self._users: pd.DataFrame | None = None
        self._orders: dict[str, pd.DataFrame] = {}

    def users(self) -> pd.DataFrame:
        if self._users is None:
            self._users = self.con.execute(USERS_SQL, [self.ctx.experiment_id]).df()
        return self._users

    def order_segments(self, dimension: str) -> pd.DataFrame:
        if dimension not in self._orders:
            sql = ORDER_SEGMENTS_SQL.format(segment=ORDER_SEGMENT_SQL[dimension])
            self._orders[dimension] = self.con.execute(sql, [self.ctx.experiment_id]).df()
        return self._orders[dimension]


# --------------------------------------------------------------------------- statistics


@dataclass(frozen=True)
class _ArmRatio:
    value: float
    variance: float
    psi: np.ndarray  # per-user linearisation, for covariances with other ratios


def _arm_ratio(num: np.ndarray, den: np.ndarray) -> _ArmRatio:
    """Ratio of sums over an arm's users and its delta-method variance via linearisation."""
    n = num.size
    total_den = den.sum()
    if total_den <= 0:
        return _ArmRatio(math.nan, math.nan, np.zeros(n))
    value = num.sum() / total_den
    psi = (num - value * den) / den.mean()
    return _ArmRatio(float(value), float(psi.var(ddof=1) / n), psi)


def _z(diff: float, variance: float) -> float:
    if not variance > 0:
        return math.nan
    return float(2 * stats.norm.sf(abs(diff) / math.sqrt(variance)))


def segment_effects(
    frame: pd.DataFrame,
    seg_num: dict[str, np.ndarray],
    seg_den: dict[str, np.ndarray],
    metric: str,
    dimension: str,
    size_unit: Literal["users", "orders"],
    ctx: ToolContext,
    call_id: str,
) -> list[SegmentEffectRow]:
    """Effect inside / outside each segment and the interaction, per arm by linearisation."""
    num_col, den_col = METRIC_COLUMNS[metric]
    total_num = frame[num_col].to_numpy(float)
    total_den = frame[den_col].to_numpy(float) if den_col else np.ones(len(frame))
    is_t = (frame["variant"] == ctx.treatment).to_numpy()
    crit = float(stats.norm.ppf(1 - ctx.alpha / 2))
    rows = []
    for segment in sorted(seg_num):
        num_s, den_s = seg_num[segment], seg_den[segment]
        num_c, den_c = total_num - num_s, total_den - den_s
        arms = {}
        for name, mask in (("c", ~is_t), ("t", is_t)):
            inside = _arm_ratio(num_s[mask], den_s[mask])
            outside = _arm_ratio(num_c[mask], den_c[mask])
            interaction_var = float(np.var(inside.psi - outside.psi, ddof=1) / mask.sum())
            arms[name] = (inside, outside, interaction_var, float(den_s[mask].sum()))
        (in_c, out_c, ivar_c, size_c), (in_t, out_t, ivar_t, size_t) = arms["c"], arms["t"]
        diff = in_t.value - in_c.value
        var = in_t.variance + in_c.variance
        se = math.sqrt(var) if var > 0 else math.nan
        comp_diff = out_t.value - out_c.value
        inter = (in_t.value - out_t.value) - (in_c.value - out_c.value)
        rows.append(
            SegmentEffectRow(
                call_id=call_id,
                metric=metric,
                dimension=dimension,
                segment=segment,
                size_unit=size_unit,
                control_size=size_c,
                treatment_size=size_t,
                control_value=in_c.value,
                treatment_value=in_t.value,
                abs_diff=diff,
                ci_low=diff - crit * se,
                ci_high=diff + crit * se,
                p_value=_z(diff, var),
                complement_abs_diff=comp_diff,
                complement_p_value=_z(comp_diff, out_t.variance + out_c.variance),
                interaction_diff=inter,
                interaction_p_value=_z(inter, ivar_c + ivar_t),
                large_enough=min(size_c, size_t) >= ctx.min_segment_size,
            )
        )
    return rows


# --------------------------------------------------------------------------- tools


def run_srm_by_dimension(wh: Warehouse, call: ToolCall, call_id: str) -> list[SrmSegmentRow]:
    ctx = wh.ctx
    users = wh.users()
    counts = users.groupby([call.dimension, "variant"]).size().unstack(fill_value=0)
    total_c = int((users["variant"] == ctx.control).sum())
    total_t = int((users["variant"] == ctx.treatment).sum())
    rows = []
    for segment, row in counts.sort_index().iterrows():
        c, t = int(row.get(ctx.control, 0)), int(row.get(ctx.treatment, 0))
        inside = srm_test(c, t, ctx.expected_share, ctx.srm_threshold)
        outside = srm_test(total_c - c, total_t - t, ctx.expected_share, ctx.srm_threshold)
        rows.append(
            SrmSegmentRow(
                call_id=call_id,
                dimension=str(call.dimension),
                segment=str(segment),
                control_users=c,
                treatment_users=t,
                treatment_share=inside.observed_treatment_share,
                expected_share=ctx.expected_share,
                chi2=inside.chi2,
                p_value=inside.p_value,
                complement_treatment_share=outside.observed_treatment_share,
                complement_p_value=outside.p_value,
            )
        )
    return rows


def run_segment_effect(
    wh: Warehouse, metric: str, dimension: str, call_id: str
) -> list[SegmentEffectRow]:
    users = wh.users()
    num_col, den_col = METRIC_COLUMNS[metric]
    seg_num: dict[str, np.ndarray] = {}
    seg_den: dict[str, np.ndarray] = {}
    if dimension in USER_DIMENSIONS:
        num = users[num_col].to_numpy(float)
        den = users[den_col].to_numpy(float) if den_col else np.ones(len(users))
        labels = users[dimension].astype(str).to_numpy()
        for segment in sorted(set(labels)):
            mask = labels == segment
            seg_num[segment] = np.where(mask, num, 0.0)
            seg_den[segment] = np.where(mask, den, 0.0)
        unit: Literal["users", "orders"] = "orders" if metric in ORDER_METRICS else "users"
    else:
        orders = wh.order_segments(dimension)
        index = pd.Index(users["user_id"])
        for segment, part in orders.groupby("segment", sort=True):
            pos = index.get_indexer(part["user_id"])
            if (pos < 0).any():
                raise ValueError(f"orders from users outside the experiment in '{segment}'")
            num = np.zeros(len(users))
            den = np.zeros(len(users))
            num[pos] = part[num_col].to_numpy(float)
            den[pos] = part[den_col].to_numpy(float)
            seg_num[str(segment)] = num
            seg_den[str(segment)] = den
        unit = "orders"
    return segment_effects(users, seg_num, seg_den, metric, dimension, unit, wh.ctx, call_id)


def run_effect_trend(
    wh: Warehouse, metric: str, call_id: str
) -> tuple[list[TrendRow], list[SegmentEffectRow]]:
    ctx = wh.ctx
    estimator = ctx.decision_estimators.get(metric, "raw")
    looks = wh.con.execute(
        """
        select day_index, estimate, cs_low, cs_high, always_valid_p_value
        from analysis.sequential_looks
        where experiment_id = ? and metric = ? and estimator = ?
        order by day_index
        """,
        [ctx.experiment_id, metric, estimator],
    ).fetchall()
    trend = [
        TrendRow(
            call_id=call_id,
            metric=metric,
            estimator=estimator,
            day_index=int(day),
            estimate=float(est),
            cs_low=float(low),
            cs_high=float(high),
            always_valid_p_value=float(p),
        )
        for day, est, low, high, p in looks
    ]
    cohorts = run_segment_effect(wh, metric, "exposure_week", call_id)
    return trend, cohorts


def run_data_quality_by_variant(wh: Warehouse, call_id: str) -> list[QualityRow]:
    ctx = wh.ctx
    frame = wh.con.execute(
        """
        select check_name, variant, affected_rows, rows_at_risk
        from marts.mart_data_quality_by_variant
        where experiment_id = ?
        """,
        [ctx.experiment_id],
    ).df()
    rows = []
    for check, part in frame.groupby("check_name", sort=True):
        by = part.set_index("variant")
        x_c, n_c = int(by.at[ctx.control, "affected_rows"]), int(by.at[ctx.control, "rows_at_risk"])
        x_t = int(by.at[ctx.treatment, "affected_rows"])
        n_t = int(by.at[ctx.treatment, "rows_at_risk"])
        if x_c + x_t == 0 or x_c + x_t == n_c + n_t:
            diff, p = 0.0, 1.0  # identical degenerate rates: nothing to test
        else:
            comp = two_proportion_ztest(x_c, n_c, x_t, n_t, ctx.alpha)
            diff, p = comp.abs_diff, comp.p_value
        rows.append(
            QualityRow(
                call_id=call_id,
                check_name=str(check),
                control_affected=x_c,
                control_at_risk=n_c,
                treatment_affected=x_t,
                treatment_at_risk=n_t,
                control_rate=x_c / n_c if n_c else 0.0,
                treatment_rate=x_t / n_t if n_t else 0.0,
                abs_diff=diff,
                p_value=p,
            )
        )
    return rows


STAGES = (
    (
        # dim_users is every assigned user (crossovers included). It is a table built in the
        # same `dbt build` as the fact below; the intermediate view it comes from is a live
        # query over data/raw and can already show the next batch.
        "logged_exposures",
        "select variant, count(*) from marts.dim_users where experiment_id = ? group by variant",
    ),
    (
        "analysed_users",
        "select variant, count(*) from marts.fct_experiment_user_metrics "
        "where experiment_id = ? group by variant",
    ),
)


def run_pipeline_stage_balance(wh: Warehouse, call_id: str) -> list[StageRow]:
    ctx = wh.ctx
    rows = []
    for order, (stage, sql) in enumerate(STAGES, start=1):
        counts = dict(wh.con.execute(sql, [ctx.experiment_id]).fetchall())
        c, t = int(counts.get(ctx.control, 0)), int(counts.get(ctx.treatment, 0))
        check = srm_test(c, t, ctx.expected_share, ctx.srm_threshold)
        rows.append(
            StageRow(
                call_id=call_id,
                stage=stage,
                stage_order=order,
                control_users=c,
                treatment_users=t,
                treatment_share=check.observed_treatment_share,
                expected_share=ctx.expected_share,
                chi2=check.chi2,
                p_value=check.p_value,
                passed=check.passed,
            )
        )
    return rows


def execute(wh: Warehouse, call: ToolCall, call_id: str, round_: int) -> ToolResult:
    """Run one validated call. Raises ValueError for a call that breaks the argument rules."""
    issues = call_issues(call)
    if issues:
        raise ValueError("; ".join(issues))
    result = ToolResult(call_id=call_id, round=round_, call=call)
    if call.tool == "srm_by_dimension":
        result.srm = run_srm_by_dimension(wh, call, call_id)
    elif call.tool == "segment_effect":
        result.effects = run_segment_effect(wh, call.metric, call.dimension, call_id)
    elif call.tool == "effect_trend":
        result.trend, result.effects = run_effect_trend(wh, call.metric, call_id)
    elif call.tool == "data_quality_by_variant":
        result.quality = run_data_quality_by_variant(wh, call_id)
    else:
        result.stages = run_pipeline_stage_balance(wh, call_id)
    return result


# --------------------------------------------------------------------------- one family


def apply_fdr(results: list[ToolResult], ctx: ToolContext) -> list[ToolResult]:
    """BH-adjust every segment test of the run as one family and set the decision flags.

    * SRM segment: fails if q < the SRM threshold; localises if it fails and the rest passes.
    * Segment effect: qualifies as a root cause if it is large enough, significant (q < alpha),
      different from the rest of the traffic (interaction q < alpha), pulls the same way as the
      overall effect and harder than the rest, *and the rest shows no significant effect of its
      own*. The last condition mirrors SRM localisation: a segment explains a symptom only if
      the symptom disappears outside it. Without it, any dimension correlated by chance with the
      true segment (a platform with a few more dinner orders) could pass as a "cause".
    * Data quality: imbalanced if q < alpha (BH within the data-quality checks).
    """
    srm = [r for res in results for r in res.srm]
    effects = [r for res in results for r in res.effects]
    quality = [r for res in results for r in res.quality]
    for row, q in zip(srm, benjamini_hochberg([r.p_value for r in srm]), strict=True):
        row.q_value = q
        row.fails = q < ctx.srm_threshold
        row.localizes = row.fails and row.complement_p_value >= ctx.srm_threshold
    finite = [r for r in effects if not math.isnan(r.p_value)]
    for row, q in zip(finite, benjamini_hochberg([r.p_value for r in finite]), strict=True):
        row.q_value = q
    inter = [r for r in effects if not math.isnan(r.interaction_p_value)]
    qs = benjamini_hochberg([r.interaction_p_value for r in inter])
    for row, q in zip(inter, qs, strict=True):
        row.interaction_q_value = q
    for row in effects:
        overall = ctx.overall_effects.get(row.metric, 0.0)
        same_way = overall != 0 and np.sign(row.abs_diff) == np.sign(overall)
        row.qualifies = bool(
            row.large_enough
            and row.q_value < ctx.alpha
            and row.interaction_q_value < ctx.alpha
            and same_way
            and abs(row.abs_diff) > abs(row.complement_abs_diff)
            and row.complement_p_value >= ctx.alpha
        )
    for row, q in zip(quality, benjamini_hochberg([r.p_value for r in quality]), strict=True):
        row.q_value = q
        row.imbalanced = q < ctx.alpha
    return results
