"""Reliability checks: multiple-testing corrections against statsmodels, bootstrap and power
against theory and simulation, and the robustness rule that keeps a fragile win from shipping."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower

from src.decision_policy import evaluate_policy, load_policy
from src.estimators import cuped, minimum_detectable_effect, ratio_delta_test, welch_ttest
from src.reliability import (
    BootstrapSpec,
    benjamini_hochberg,
    bootstrap_intervals,
    holm,
    power_two_sided,
    resampled_sums,
    users_per_arm,
)
from src.stats_engine import AnalysisResult

# ----------------------------------------------------------------- multiple testing


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_holm_and_benjamini_hochberg_match_statsmodels(seed):
    rng = np.random.default_rng(seed)
    p = np.concatenate([rng.uniform(0, 0.05, 4), rng.uniform(0, 1, 8), [0.01, 0.01]])
    assert holm(p) == pytest.approx(multipletests(p, method="holm")[1].tolist(), rel=1e-12)
    assert benjamini_hochberg(p) == pytest.approx(
        multipletests(p, method="fdr_bh")[1].tolist(), rel=1e-12
    )


def test_holm_controls_the_family_wise_error_rate():
    """Four true-null secondary metrics: uncorrected, a false 'win' is likely; Holm keeps <= 5%."""
    rng = np.random.default_rng(4)
    p = rng.uniform(0, 1, (5_000, 4))
    uncorrected = np.mean((p < 0.05).any(axis=1))
    corrected = np.mean([min(holm(row)) < 0.05 for row in p])
    assert uncorrected > 0.17
    assert corrected <= 0.055


# ----------------------------------------------------------------- bootstrap


def test_resampled_sums_draw_n_users_with_replacement_deterministically():
    columns = np.column_stack([np.ones(1_000), np.arange(1_000, dtype=float)])
    first = resampled_sums(columns, 120, np.random.default_rng(1))
    again = resampled_sums(columns, 120, np.random.default_rng(1))
    assert np.array_equal(first, again)
    assert np.all(first[:, 0] == 1_000)  # every resample has exactly n users
    assert first[:, 1].std() > 0


def _synthetic_users(rng: np.random.Generator, n: int) -> pd.DataFrame:
    lam = rng.gamma(0.5, 3.2, 2 * n)
    orders = rng.poisson(0.5 + lam)
    return pd.DataFrame(
        {
            "variant": np.repeat(["control", "treatment"], n),
            "pre_experiment_orders_30d": rng.poisson(lam).astype(float),
            "conversion_flag": (rng.random(2 * n) < 1 - np.exp(-(0.05 + 0.45 * lam))).astype(float),
            "orders_placed": orders,
            "orders_canceled": rng.binomial(orders, 0.05),
        }
    )


def test_bootstrap_agrees_with_the_analytic_standard_errors():
    users = _synthetic_users(np.random.default_rng(6), 8_000)
    c, t = users[users.variant == "control"], users[users.variant == "treatment"]
    analytic = {
        ("conversion_rate", "raw"): welch_ttest(c.conversion_flag, t.conversion_flag),
        ("conversion_rate", "cuped"): cuped(
            c.conversion_flag, c.pre_experiment_orders_30d,
            t.conversion_flag, t.pre_experiment_orders_30d,
        ).comparison,
        ("order_cancel_rate", "raw"): ratio_delta_test(
            c.orders_canceled, c.orders_placed, t.orders_canceled, t.orders_placed
        ),
    }  # fmt: skip
    specs = [
        BootstrapSpec("conversion_rate", "raw", "mean", y="conversion_flag"),
        BootstrapSpec("conversion_rate", "cuped", "mean", y="conversion_flag"),
        BootstrapSpec(
            "order_cancel_rate", "raw", "ratio", num="orders_canceled", den="orders_placed"
        ),
    ]
    results = bootstrap_intervals(users, "control", "treatment", specs, analytic, 2_000, 0.05, 9)
    for result in results:
        assert 0.9 <= result.se_ratio <= 1.1, result
        assert result.bootstrap_ci_low < result.estimate < result.bootstrap_ci_high


# ----------------------------------------------------------------- power


def test_sample_size_matches_statsmodels():
    sd, effect = 0.49, 0.01
    reference = NormalIndPower().solve_power(effect_size=effect / sd, alpha=0.05, power=0.8)
    assert users_per_arm(effect, sd**2, sd**2, 0.05, 0.8) == math.ceil(reference)


def test_power_at_the_minimum_detectable_effect_is_the_target_power():
    se = 0.0035
    mde = minimum_detectable_effect(se, 0.05, 0.8)
    assert power_two_sided(mde, se, 0.05) == pytest.approx(0.8, abs=1e-6)


def test_predicted_power_is_calibrated_by_simulation():
    rng = np.random.default_rng(10)
    sims, n, p_c, effect = 1_500, 3_000, 0.40, 0.025
    se = math.sqrt(p_c * (1 - p_c) / n + (p_c + effect) * (1 - p_c - effect) / n)
    predicted = power_two_sided(effect, se, 0.05)
    k_c = rng.binomial(n, p_c, sims) / n
    k_t = rng.binomial(n, p_c + effect, sims) / n
    z = (k_t - k_c) / np.sqrt(k_c * (1 - k_c) / n + k_t * (1 - k_t) / n)
    assert np.mean(np.abs(z) > 1.959964) == pytest.approx(predicted, abs=0.04)


def test_cuped_power_analysis_reflects_its_variance_reduction(healthy):
    power = healthy.stats()["reliability"]["power"]
    assert power["power_at_planned_effect_cuped"] > power["power_at_planned_effect_raw"]
    assert power["users_per_arm_planned_effect_cuped"] < power["users_per_arm_planned_effect_raw"]
    # The 14-day test was sized for the planned lift: ~80% power with CUPED.
    assert power["power_at_planned_effect_cuped"] == pytest.approx(0.8, abs=0.05)


# ----------------------------------------------------------------- placebo + robustness


def test_placebo_is_clean_when_healthy_and_catches_the_srm_selection_bias(scenarios):
    healthy = scenarios.get("healthy").stats()["reliability"]["placebo"]
    srm = scenarios.get("srm").stats()["reliability"]["placebo"]
    assert all(c["passed"] for c in healthy)
    conversion = next(c for c in srm if c["metric"] == "pre_period_conversion")
    # Low-intent treatment users went missing, so treatment "ordered more" before launch.
    assert not conversion["passed"]
    assert conversion["abs_diff"] > 0


def test_winsorized_retest_caps_at_the_configured_quantile(healthy):
    cap = healthy.stats()["reliability"]["winsorize_cap"]
    values = healthy.scalar(
        "select quantile_cont(net_order_value, 0.99) from marts.fct_experiment_user_metrics"
    )
    assert cap == pytest.approx(values, rel=1e-9)


def test_required_robustness_checks_come_from_the_policy(healthy):
    rel = healthy.stats()["reliability"]
    required = {r["check_name"] for r in rel["robustness"] if r["required"]}
    assert required == set(load_policy().reliability.ship_requires)
    assert rel["robust"]
    assert rel["failed_checks"] == []


def test_a_win_that_fails_a_required_check_is_downgraded_to_iterate(healthy):
    stats_ = AnalysisResult.model_validate(healthy.stats())
    assert evaluate_policy(stats_, load_policy()).rule == "primary_positive"
    fragile = stats_.model_copy(
        update={
            "reliability": stats_.reliability.model_copy(
                update={"robust": False, "failed_checks": ["bootstrap"]}
            )
        }
    )
    verdict = evaluate_policy(fragile, load_policy())
    assert verdict.rule == "primary_not_robust"
    assert verdict.allowed == ["iterate", "rollback"]
    assert "ship" in verdict.blocked
    assert verdict.robustness_failures == ["bootstrap"]
