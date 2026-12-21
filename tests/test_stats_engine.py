"""Every estimator is checked against an independent reference implementation, and the test
procedures are checked for calibration: false-positive rate under A/A and CI coverage."""

from __future__ import annotations

import shutil

import duckdb
import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest
from statsmodels.stats.weightstats import CompareMeans, DescrStatsW

from src.decision_policy import classify_guardrail, load_policy
from src.stats_engine import (
    cuped,
    minimum_detectable_effect,
    ratio_delta_test,
    run_analysis,
    srm_test,
    standardized_mean_difference,
    two_proportion_ztest,
    welch_ttest,
)

# ----------------------------------------------------------------- reference implementations


def test_two_proportion_ztest_matches_statsmodels():
    x_c, n_c, x_t, n_t = 11_663, 29_884, 12_120, 29_925
    ours = two_proportion_ztest(x_c, n_c, x_t, n_t)
    z, p = proportions_ztest([x_t, x_c], [n_t, n_c])
    assert ours.statistic == pytest.approx(z, rel=1e-12)
    assert ours.p_value == pytest.approx(p, rel=1e-9)
    lo, hi = confint_proportions_2indep(x_t, n_t, x_c, n_c, method="wald", compare="diff")
    assert (ours.abs_ci_low, ours.abs_ci_high) == pytest.approx((lo, hi), rel=1e-9)


def test_welch_ttest_matches_scipy_and_statsmodels():
    rng = np.random.default_rng(1)
    y_c, y_t = rng.gamma(1.2, 18.0, 5_000), rng.gamma(1.25, 18.0, 5_200)
    ours = welch_ttest(y_c, y_t)
    ref = stats.ttest_ind(y_t, y_c, equal_var=False)
    assert ours.statistic == pytest.approx(ref.statistic, rel=1e-10)
    assert ours.p_value == pytest.approx(ref.pvalue, rel=1e-8)
    lo, hi = CompareMeans(DescrStatsW(y_t), DescrStatsW(y_c)).tconfint_diff(usevar="unequal")
    assert (ours.abs_ci_low, ours.abs_ci_high) == pytest.approx((lo, hi), rel=1e-9)


def test_delta_method_matches_cluster_robust_regression():
    """A ratio of sums tested per user == order-level OLS with user-clustered errors."""
    rng = np.random.default_rng(2)
    n = 6_000
    treat = np.repeat([0, 1], n // 2)
    orders = rng.poisson(2.5, n)
    user_cancel_propensity = np.clip(rng.beta(0.5, 8.0, n) + 0.01 * treat, 0, 1)
    canceled = rng.binomial(orders, user_cancel_propensity)
    ours = ratio_delta_test(
        canceled[treat == 0], orders[treat == 0], canceled[treat == 1], orders[treat == 1]
    )

    user = np.repeat(np.arange(n), orders)
    position = np.arange(user.size) - np.repeat(np.cumsum(orders) - orders, orders)
    y = (position < canceled[user]).astype(float)
    x = sm.add_constant(treat[user].astype(float))
    clustered = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": user})
    naive = sm.OLS(y, x).fit()

    assert ours.abs_diff == pytest.approx(clustered.params[1], rel=1e-9)
    assert ours.se == pytest.approx(clustered.bse[1], rel=0.01)
    # Why the delta method matters: treating clustered orders as independent understates SE.
    assert naive.bse[1] < 0.95 * ours.se


def test_cuped_matches_ancova_and_reduces_variance():
    rng = np.random.default_rng(3)
    n = 20_000
    x = rng.poisson(rng.gamma(0.5, 3.2, n)).astype(float)
    treat = rng.random(n) < 0.5
    y = 2.0 * x + rng.normal(0, 3, n) + 0.4 * treat
    res = cuped(y[~treat], x[~treat], y[treat], x[treat])
    ancova = sm.OLS(y, sm.add_constant(np.column_stack([treat.astype(float), x - x.mean()]))).fit()
    assert res.comparison.abs_diff == pytest.approx(ancova.params[1], abs=0.1 * res.comparison.se)
    raw = welch_ttest(y[~treat], y[treat])
    assert res.comparison.se < raw.se
    assert res.variance_reduction == pytest.approx(np.corrcoef(y, x)[0, 1] ** 2, abs=0.02)


def test_srm_matches_scipy_chisquare():
    ok = srm_test(29_884, 29_925, 0.5, 0.001)
    chi2, p = stats.chisquare([29_884, 29_925], [29_904.5, 29_904.5])
    assert ok.chi2 == pytest.approx(chi2)
    assert ok.p_value == pytest.approx(p)
    assert ok.passed
    assert not srm_test(29_884, 28_342, 0.5, 0.001).passed


def test_minimum_detectable_effect_formula():
    expected = (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * 0.004
    assert minimum_detectable_effect(0.004, 0.05, 0.8) == pytest.approx(expected)


def test_standardized_mean_difference_is_zero_for_identical_groups():
    x = np.arange(100, dtype=float)
    assert standardized_mean_difference(x, x) == 0.0


# ----------------------------------------------------------------- calibration


def _aa_dataset(rng: np.random.Generator, n: int):
    lam = rng.gamma(0.5, 3.2, 2 * n)
    pre = rng.poisson(lam).astype(float)
    conv = (rng.random(2 * n) < 1 - np.exp(-(0.05 + 0.45 * lam))).astype(float)
    orders = rng.poisson(1 + lam)
    canceled = rng.binomial(orders, 0.05)
    return pre, conv, orders, canceled


@pytest.mark.parametrize("method", ["z_test", "cuped", "delta_method"])
def test_false_positive_rate_is_calibrated_under_aa(method):
    """With no true effect, each test must reject at ~alpha = 5% (400 simulated A/A tests)."""
    rng = np.random.default_rng(11)
    sims, n = 400, 4_000
    c, t = slice(0, n), slice(n, 2 * n)
    rejections = 0
    for _ in range(sims):
        pre, conv, orders, canceled = _aa_dataset(rng, n)
        if method == "z_test":
            p = two_proportion_ztest(int(conv[c].sum()), n, int(conv[t].sum()), n).p_value
        elif method == "cuped":
            p = cuped(conv[c], pre[c], conv[t], pre[t]).comparison.p_value
        else:
            p = ratio_delta_test(canceled[c], orders[c], canceled[t], orders[t]).p_value
        rejections += p < 0.05
    assert 0.025 <= rejections / sims <= 0.08


def test_confidence_intervals_cover_the_true_effect():
    rng = np.random.default_rng(12)
    sims, n, p_c, p_t = 400, 4_000, 0.40, 0.42
    covered = 0
    for _ in range(sims):
        res = two_proportion_ztest(rng.binomial(n, p_c), n, rng.binomial(n, p_t), n)
        covered += res.abs_ci_low <= p_t - p_c <= res.abs_ci_high
    assert 0.92 <= covered / sims <= 0.98


# ----------------------------------------------------------------- guardrail policy


@pytest.mark.parametrize(
    ("abs_diff", "p_value", "expected"),
    [
        (0.036, 1e-9, "breach"),  # significant and above tolerance
        (0.003, 0.010, "warn"),  # significant but small
        (0.006, 0.300, "warn"),  # above tolerance but not significant: can't rule out harm
        (0.002, 0.300, "pass"),
        (-0.010, 1e-6, "pass"),  # significant improvement
    ],
)
def test_guardrail_classification(abs_diff, p_value, expected):
    assert classify_guardrail(abs_diff, p_value, 0.005, "increase_is_bad", 0.05) == expected
    assert classify_guardrail(-abs_diff, p_value, 0.005, "decrease_is_bad", 0.05) == expected


def test_policy_file_is_valid():
    policy = load_policy()
    assert policy.primary_metric.name == "conversion_rate"
    assert set(policy.guardrails) == {
        "order_cancel_rate",
        "avg_delivery_duration_mins",
        "late_delivery_rate",
    }


# ----------------------------------------------------------------- end-to-end scenarios

TRUE_CONVERSION_LIFT = {"healthy": 0.010, "flat": 0.0}


def test_healthy_scenario_recovers_the_injected_effect(healthy):
    stats_ = healthy.stats()
    assert stats_["srm"]["passed"]
    for estimator in ("raw", "cuped"):
        m = healthy.metric("conversion_rate", estimator)
        assert m["significant"]
        assert m["abs_diff"] > 0
        assert m["abs_ci_low"] <= TRUE_CONVERSION_LIFT["healthy"] <= m["abs_ci_high"]
    cuped_m = healthy.metric("conversion_rate", "cuped")
    raw_m = healthy.metric("conversion_rate", "raw")
    assert cuped_m["variance_reduction"] > 0.1
    assert (cuped_m["abs_ci_high"] - cuped_m["abs_ci_low"]) < (
        raw_m["abs_ci_high"] - raw_m["abs_ci_low"]
    )
    assert healthy.metric("order_cancel_rate")["guardrail_status"] != "breach"
    assert all(b["balanced"] for b in stats_["balance"])


def test_srm_scenario_fails_the_check_and_localises_it(scenarios):
    srm = scenarios.get("srm").stats()
    assert not srm["srm"]["passed"]
    by_platform = {s["segment"]: s["passed"] for s in srm["srm_segments"]}
    assert by_platform == {"android": False, "ios": True, "web": True}
    # The broken logging inflates the naive lift well above the true +1.0 pp.
    assert scenarios.get("srm").metric("conversion_rate")["abs_diff"] > 0.02


def test_cancel_spike_scenario_breaches_the_cancellation_guardrail(scenarios):
    spike = scenarios.get("cancel_spike")
    assert spike.metric("order_cancel_rate")["guardrail_status"] == "breach"
    assert spike.stats()["srm"]["passed"]


def test_flat_scenario_finds_no_effect(scenarios):
    flat = scenarios.get("flat")
    m = flat.metric("conversion_rate", "cuped")
    assert not m["significant"]
    assert m["abs_ci_low"] <= TRUE_CONVERSION_LIFT["flat"] <= m["abs_ci_high"]


def test_results_are_persisted_for_sql_citations(healthy):
    m = healthy.metric("conversion_rate", "cuped")
    stored = healthy.scalar(
        """
        select abs_diff from analysis.experiment_results
        where metric = 'conversion_rate' and estimator = 'cuped'
        """
    )
    assert stored == pytest.approx(m["abs_diff"], rel=1e-12)
    assert healthy.scalar("select count(*) from analysis.srm_checks") == 4


def test_statistics_do_not_depend_on_the_physical_row_order(healthy, tmp_path):
    """A table has no row order, and DuckDB writes the user fact in a different order on every
    build. The bootstrap resamples users by position, so the engine has to sort what it reads:
    the same users in another physical order must give the same statistics, bit for bit."""
    shuffled = tmp_path / "shuffled.duckdb"
    shutil.copy(healthy.duckdb_path, shuffled)
    with duckdb.connect(str(shuffled)) as con:
        con.execute(
            """
            create or replace table marts.fct_experiment_user_metrics as
            select * from marts.fct_experiment_user_metrics order by hash(user_id)
            """
        )
    policy = load_policy()
    with duckdb.connect(str(healthy.duckdb_path), read_only=True) as con:
        baseline = run_analysis(con, policy)
    with duckdb.connect(str(shuffled), read_only=True) as con:
        reordered = run_analysis(con, policy)
    assert reordered.model_dump_json() == baseline.model_dump_json()


@pytest.mark.parametrize("name", ["healthy", "srm", "cancel_spike", "flat"])
def test_engine_levels_equal_the_summary_mart(scenarios, name):
    """Each metric is defined twice: as SQL in mart_experiment_summary and as a numerator /
    denominator pair in stats_engine.METRICS. The dashboard and the memo print the mart's level
    next to the engine's difference, so the two definitions must give the same number."""
    scenario = scenarios.get(name)
    stats_ = scenario.stats()
    with scenario.connect() as con:
        summary = con.execute("select * from marts.mart_experiment_summary").df()
    summary = summary.set_index("variant")
    raw = [m for m in stats_["metrics"] if m["estimator"] == "raw"]
    assert len(raw) == 8
    for m in raw:
        for arm, value in (("control", m["control_value"]), ("treatment", m["treatment_value"])):
            mart_value = float(summary.at[stats_[arm], m["metric"]])
            assert mart_value == pytest.approx(value, rel=1e-9), (m["metric"], arm)
