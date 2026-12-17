"""The investigation's statistics: segment effects against reference estimators, the interaction
test against cluster-robust regression, one BH family across calls, and false-discovery
calibration of the root-cause rule under a uniform (non-localised) effect."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from src.estimators import ratio_delta_test, two_proportion_ztest
from src.investigation_schema import ToolCall
from src.investigation_tools import (
    ToolContext,
    ToolResult,
    apply_fdr,
    call_issues,
    segment_effects,
    segment_label,
)


def _ctx(**overrides) -> ToolContext:
    base = {
        "experiment_id": "exp",
        "control": "control",
        "treatment": "treatment",
        "expected_share": 0.5,
        "alpha": 0.05,
        "srm_threshold": 0.001,
        "min_segment_size": 300,
        "overall_effects": {"conversion_rate": 0.01, "order_cancel_rate": 0.01},
        "decision_estimators": {},
    }
    return ToolContext(**{**base, **overrides})


def _users(rng: np.random.Generator, n: int, effect: float, segments: int = 6) -> pd.DataFrame:
    treat = rng.random(n) < 0.5
    orders = rng.poisson(1.6, n)
    canceled = rng.binomial(orders, np.clip(0.05 + effect * treat, 0, 1))
    return pd.DataFrame(
        {
            "variant": np.where(treat, "treatment", "control"),
            "segment": rng.integers(0, segments, n).astype(str),
            "conversion_flag": (rng.random(n) < 0.4 + effect * treat).astype(float),
            "orders_placed": orders.astype(float),
            "orders_canceled": canceled.astype(float),
        }
    )


def _split(frame: pd.DataFrame, num: str, den: str | None):
    labels = frame["segment"].to_numpy()
    numerator = frame[num].to_numpy(float)
    denominator = frame[den].to_numpy(float) if den else np.ones(len(frame))
    seg_num = {s: np.where(labels == s, numerator, 0.0) for s in sorted(set(labels))}
    seg_den = {s: np.where(labels == s, denominator, 0.0) for s in sorted(set(labels))}
    return seg_num, seg_den


# ----------------------------------------------------------------- reference checks


def test_segment_effect_on_a_ratio_metric_is_the_delta_method_test():
    frame = _users(np.random.default_rng(1), 20_000, 0.01)
    seg_num, seg_den = _split(frame, "orders_canceled", "orders_placed")
    rows = segment_effects(
        frame, seg_num, seg_den, "order_cancel_rate", "city", "orders", _ctx(), "c01"
    )
    t = (frame["variant"] == "treatment").to_numpy()
    for row in rows:
        ref = ratio_delta_test(
            seg_num[row.segment][~t], seg_den[row.segment][~t],
            seg_num[row.segment][t], seg_den[row.segment][t],
        )  # fmt: skip
        assert row.abs_diff == pytest.approx(ref.abs_diff, rel=1e-12)
        assert row.p_value == pytest.approx(ref.p_value, rel=1e-9)
        assert row.ci_low == pytest.approx(ref.abs_ci_low, rel=1e-9)


def test_segment_effect_on_conversion_matches_the_two_proportion_estimate():
    frame = _users(np.random.default_rng(2), 20_000, 0.02)
    seg_num, seg_den = _split(frame, "conversion_flag", None)
    rows = segment_effects(frame, seg_num, seg_den, "conversion_rate", "city", "users", _ctx(), "c")
    for row in rows:
        part = frame[frame["segment"] == row.segment]
        c, t = part[part.variant == "control"], part[part.variant == "treatment"]
        ref = two_proportion_ztest(
            int(c.conversion_flag.sum()), len(c), int(t.conversion_flag.sum()), len(t)
        )
        assert row.abs_diff == pytest.approx(ref.abs_diff, rel=1e-12)
        # Same Wald variance up to the n vs n - 1 denominators.
        assert (row.ci_high - row.ci_low) == pytest.approx(
            ref.abs_ci_high - ref.abs_ci_low, rel=5e-3
        )


def test_interaction_test_matches_cluster_robust_regression():
    """Order-level OLS y ~ treat * segment, clustered by user, gives the same interaction.

    Users here place orders in *both* segments, so the two sides are correlated; the per-user
    linearisation accounts for that exactly as cluster-robust errors do.
    """
    rng = np.random.default_rng(3)
    n = 8_000
    treat = rng.random(n) < 0.5
    in_seg = rng.poisson(1.2, n)
    out_seg = rng.poisson(1.6, n)
    frailty = rng.beta(1, 15, n)  # user-level cancel propensity shared by all their orders
    can_in = rng.binomial(in_seg, np.clip(frailty + 0.03 * treat, 0, 1))
    can_out = rng.binomial(out_seg, frailty)
    frame = pd.DataFrame(
        {
            "variant": np.where(treat, "treatment", "control"),
            "orders_canceled": (can_in + can_out).astype(float),
            "orders_placed": (in_seg + out_seg).astype(float),
        }
    )
    rows = segment_effects(
        frame, {"in": can_in.astype(float)}, {"in": in_seg.astype(float)},
        "order_cancel_rate", "order_type", "orders", _ctx(), "c01",
    )  # fmt: skip
    ours = rows[0]

    user = np.concatenate([np.repeat(np.arange(n), in_seg), np.repeat(np.arange(n), out_seg)])
    seg = np.concatenate([np.ones(in_seg.sum()), np.zeros(out_seg.sum())])
    y = np.concatenate(
        [
            np.concatenate([np.arange(k) < c for k, c in zip(in_seg, can_in, strict=True)]),
            np.concatenate([np.arange(k) < c for k, c in zip(out_seg, can_out, strict=True)]),
        ]
    ).astype(float)
    tr = treat[user].astype(float)
    x = sm.add_constant(np.column_stack([tr, seg, tr * seg]))
    fit = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": user})
    assert ours.interaction_diff == pytest.approx(fit.params[3], rel=1e-9)
    assert ours.interaction_p_value == pytest.approx(fit.pvalues[3], rel=0.05, abs=1e-4)


def test_every_segment_test_of_a_run_is_one_bh_family():
    frame = _users(np.random.default_rng(4), 12_000, 0.01)
    results = []
    for i, metric in enumerate(("conversion_rate", "order_cancel_rate")):
        num, den = ("conversion_flag", None) if i == 0 else ("orders_canceled", "orders_placed")
        seg_num, seg_den = _split(frame, num, den)
        unit = "users" if i == 0 else "orders"
        rows = segment_effects(frame, seg_num, seg_den, metric, "city", unit, _ctx(), f"c{i}")
        call = ToolCall(tool="segment_effect", metric=metric, dimension="city", rationale="t")
        results.append(ToolResult(call_id=f"c{i}", round=1, call=call, effects=rows))
    apply_fdr(results, _ctx())
    rows = [r for res in results for r in res.effects]
    expected = multipletests([r.p_value for r in rows], method="fdr_bh")[1]
    assert [r.q_value for r in rows] == pytest.approx(expected.tolist(), rel=1e-12)


# ----------------------------------------------------------------- calibration


def _false_root_cause_rates(sims: int) -> tuple[float, float]:
    """A real but *uniform* effect: no segment is a root cause. How often is one 'found'?"""
    rng = np.random.default_rng(5)
    ours = naive = 0
    for _ in range(sims):
        frame = _users(rng, 6_000, 0.02)
        seg_num, seg_den = _split(frame, "orders_canceled", "orders_placed")
        rows = segment_effects(
            frame, seg_num, seg_den, "order_cancel_rate", "city", "orders", _ctx(), "c"
        )
        call = ToolCall(tool="segment_effect", metric="order_cancel_rate", dimension="city",
                        rationale="t")  # fmt: skip
        apply_fdr([ToolResult(call_id="c", round=1, call=call, effects=rows)], _ctx())
        ours += any(r.qualifies for r in rows)
        naive += any(r.p_value < 0.05 and r.interaction_p_value < 0.05 for r in rows)
    return ours / sims, naive / sims


def test_root_cause_rule_rarely_blames_a_segment_for_a_uniform_effect():
    ours, naive = _false_root_cause_rates(300)
    assert naive > 0.10  # "significant and different" on raw p-values: frequent false culprits
    assert ours <= 0.02  # FDR control + "the effect vanishes outside the segment"


# ----------------------------------------------------------------- argument rules


@pytest.mark.parametrize(
    ("tool", "metric", "dimension", "problem"),
    [
        ("segment_effect", "conversion_rate", "order_type", "per-user metric"),
        ("segment_effect", None, "city", "needs a metric"),
        ("srm_by_dimension", None, "daypart", "user dimension"),
        ("srm_by_dimension", "order_cancel_rate", "city", "takes no metric"),
        ("effect_trend", "order_cancel_rate", "city", "takes no dimension"),
        ("pipeline_stage_balance", None, "platform", "takes no dimension"),
    ],
)
def test_invalid_tool_arguments_are_rejected(tool, metric, dimension, problem):
    call = ToolCall(tool=tool, metric=metric, dimension=dimension, rationale="t")
    assert any(problem in issue for issue in call_issues(call))


def test_valid_tool_arguments_pass():
    for call in (
        ToolCall(
            tool="segment_effect", metric="order_cancel_rate", dimension="daypart", rationale=""
        ),
        ToolCall(
            tool="segment_effect", metric="conversion_rate", dimension="platform", rationale=""
        ),
        ToolCall(tool="srm_by_dimension", metric=None, dimension="app_version", rationale=""),
        ToolCall(tool="effect_trend", metric="late_delivery_rate", dimension=None, rationale=""),
        ToolCall(tool="data_quality_by_variant", metric=None, dimension=None, rationale=""),
    ):
        assert call_issues(call) == []


def test_segment_labels_keep_the_segment_words():
    assert segment_label("order_type_x_daypart", "food:dinner_peak") == (
        "food orders placed at dinner peak"
    )
    assert segment_label("app_version", "8.12.0") == "app version 8.12.0"
    assert "late night" in segment_label("daypart", "late_night")
