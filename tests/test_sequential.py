"""Sequential testing: the always-valid guarantees hold by simulation, the closed forms match
first principles, and the daily mart's last look reproduces the fixed-horizon analysis."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from src.sequential import (
    always_valid_p_values,
    confidence_sequence,
    log_mixture_likelihood_ratio,
    simulate_peeking,
)

# ----------------------------------------------------------------- closed forms


def test_mixture_likelihood_ratio_matches_numerical_integration():
    """Lambda = integral of N(D; d, V) / N(D; 0, V) over the mixing prior d ~ N(0, tau^2)."""
    estimate, variance, tau = 0.012, 2.5e-5, 0.01
    grid = np.linspace(-0.12, 0.12, 400_001)
    sd = math.sqrt(variance)
    integrand = (
        stats.norm.pdf(estimate, grid, sd)
        / stats.norm.pdf(estimate, 0, sd)
        * stats.norm.pdf(grid, 0, tau)
    )
    numeric = math.log(np.trapezoid(integrand, grid))
    assert log_mixture_likelihood_ratio(estimate, variance, tau) == pytest.approx(numeric, rel=1e-6)


def test_confidence_sequence_is_the_inverted_mixture_test():
    """At each boundary b, the mixture test of H0: effect = b sits exactly at 1 / alpha."""
    estimate, variance, tau, alpha = 0.012, 2.5e-5, 0.01, 0.05
    low, high = confidence_sequence(np.array([estimate]), np.array([variance]), tau, alpha)
    for bound in (low[0], high[0]):
        assert log_mixture_likelihood_ratio(estimate - bound, variance, tau) == pytest.approx(
            math.log(1 / alpha), rel=1e-9
        )


def test_always_valid_p_values_never_increase_and_stay_in_range():
    rng = np.random.default_rng(5)
    p = always_valid_p_values(rng.normal(0, 0.01, 30), np.full(30, 4e-5), 0.01)
    assert np.all(np.diff(p) <= 0)
    assert np.all((p > 0) & (p <= 1))


# ----------------------------------------------------------------- guarantees, by simulation


def test_daily_peeking_inflates_naive_false_positives_but_not_always_valid_ones():
    looks = np.arange(1, 21) * 1_500
    sim = simulate_peeking(looks, looks, 0.40, 0.01, 0.05, 4_000, seed=3)
    assert 0.03 <= sim.fixed_horizon_fpr <= 0.07  # one planned look: ~alpha
    assert sim.naive_peeking_fpr > 0.15  # twenty looks: the peeking problem
    assert sim.always_valid_fpr <= 0.05  # Ville's inequality: <= alpha at any number of looks


def test_confidence_sequence_covers_the_true_effect_at_every_look_simultaneously():
    rng = np.random.default_rng(8)
    sims, looks, per_look, p_c, p_t, alpha = 2_000, 20, 1_000, 0.40, 0.41, 0.05
    k_c = np.cumsum(rng.binomial(per_look, p_c, (sims, looks)), axis=1)
    k_t = np.cumsum(rng.binomial(per_look, p_t, (sims, looks)), axis=1)
    n = per_look * np.arange(1, looks + 1)
    est = k_t / n - k_c / n
    var = (k_c / n) * (1 - k_c / n) / n + (k_t / n) * (1 - k_t / n) / n
    missed = 0
    for i in range(sims):
        low, high = confidence_sequence(est[i], var[i], 0.01, alpha)
        missed += bool(np.any((low > p_t - p_c) | (high < p_t - p_c)))
    assert missed / sims <= alpha


# ----------------------------------------------------------------- the daily mart


def _series(stats_: dict, metric: str, estimator: str) -> list[dict]:
    looks = stats_["reliability"]["sequential_looks"]
    return [lk for lk in looks if lk["metric"] == metric and lk["estimator"] == estimator]


def test_last_daily_look_reproduces_the_fixed_horizon_analysis(healthy):
    stats_ = healthy.stats()
    for summary in stats_["reliability"]["sequential"]:
        last = _series(stats_, summary["metric"], summary["estimator"])[-1]
        fixed = healthy.metric(summary["metric"], summary["estimator"])
        assert last["estimate"] == pytest.approx(fixed["abs_diff"], rel=1e-9, abs=1e-12)
        assert last["naive_p_value"] == pytest.approx(fixed["p_value"], rel=1e-6)
        assert last["naive_ci_low"] == pytest.approx(fixed["abs_ci_low"], rel=1e-9, abs=1e-12)
        assert last["naive_ci_high"] == pytest.approx(fixed["abs_ci_high"], rel=1e-9, abs=1e-12)
        assert last["users_control"] + last["users_treatment"] == stats_["users_analyzed"]


def test_daily_mart_matches_a_direct_recount_on_a_middle_day(healthy):
    """Day 7 rebuilt straight from the facts, independently of the mart's window logic."""
    recount = healthy.scalar(
        """
        with users as (
            select user_id, variant from marts.fct_experiment_user_metrics
            where first_exposed_at < timestamp '2026-11-09'
        ),
        orders as (
            select user_id, count(*) as n, count(*) filter (where is_canceled) as canceled
            from marts.fct_orders where placed_at < timestamp '2026-11-09' group by user_id
        )
        select string_agg(
            variant || ':' || users || ':' || converted || ':' || placed || ':' || canceled,
            '|' order by variant)
        from (
            select u.variant, count(*) as users, count(o.user_id) as converted,
                   coalesce(sum(o.n), 0) as placed, coalesce(sum(o.canceled), 0) as canceled
            from users u left join orders o using (user_id) group by u.variant
        )
        """
    )
    mart = healthy.scalar(
        """
        select string_agg(
            variant || ':' || users || ':' || converted_users || ':' || orders_placed || ':'
            || orders_canceled, '|' order by variant)
        from marts.mart_experiment_daily where day_index = 7
        """
    )
    assert mart == recount


def test_healthy_win_is_detected_early_and_holds_under_always_valid_inference(healthy):
    seq = {(s["metric"], s["estimator"]): s for s in healthy.stats()["reliability"]["sequential"]}
    primary = seq[("conversion_rate", "cuped")]
    assert primary["final_cs_low"] > 0
    assert primary["first_always_valid_significant_day"] < primary["looks"]
    # The naive test can only reject earlier, never later: that is the peeking risk.
    assert primary["first_naive_significant_day"] <= primary["first_always_valid_significant_day"]
    assert seq[("order_cancel_rate", "raw")]["first_always_valid_breach_day"] is None


def test_sequential_guardrail_flags_the_cancellation_spike_before_the_end(scenarios):
    spike = scenarios.get("cancel_spike").stats()["reliability"]["sequential"]
    cancel = next(s for s in spike if s["metric"] == "order_cancel_rate")
    assert cancel["first_always_valid_breach_day"] is not None
    assert cancel["first_always_valid_breach_day"] < cancel["looks"]


def test_flat_experiment_is_not_called_by_the_always_valid_test(scenarios):
    flat = scenarios.get("flat").stats()["reliability"]["sequential"]
    primary = next(
        s for s in flat if s["metric"] == "conversion_rate" and s["estimator"] == "cuped"
    )
    assert primary["first_always_valid_significant_day"] is None
    assert primary["final_cs_low"] <= 0 <= primary["final_cs_high"]
