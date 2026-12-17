"""Two-sample estimators for user-randomised experiments.

Pure functions with no warehouse access: every test in the project (the fixed-horizon readout,
the sequential monitor, the robustness checks and the investigation's segment analysis) is built
from these, and tests/test_stats_engine.py checks each one against statsmodels or SciPy.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy import stats


class Comparison(BaseModel):
    """Treatment vs control for one metric and one estimator."""

    model_config = ConfigDict(frozen=True)

    control_value: float
    treatment_value: float
    n_control: int
    n_treatment: int
    abs_diff: float
    se: float
    abs_ci_low: float
    abs_ci_high: float
    rel_lift: float
    rel_ci_low: float
    rel_ci_high: float
    statistic: float
    p_value: float


class CupedResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    comparison: Comparison
    theta: float
    variance_reduction: float


class SRMCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    scope: str
    segment: str
    control_users: int
    treatment_users: int
    expected_treatment_share: float
    observed_treatment_share: float
    chi2: float
    p_value: float
    passed: bool


def _crit_z(alpha: float) -> float:
    return float(stats.norm.ppf(1 - alpha / 2))


def _relative_lift(
    mean_c: float, mean_t: float, var_c: float, var_t: float, crit: float
) -> tuple[float, float, float]:
    """Relative lift mean_t / mean_c - 1 with a delta-method CI (var_* are estimate variances)."""
    if mean_c == 0:
        return math.nan, math.nan, math.nan
    rel = mean_t / mean_c - 1.0
    se = math.sqrt(var_t / mean_c**2 + mean_t**2 * var_c / mean_c**4)
    return rel, rel - crit * se, rel + crit * se


def two_proportion_ztest(
    successes_c: int, n_c: int, successes_t: int, n_t: int, alpha: float = 0.05
) -> Comparison:
    """Pooled-variance z-test for H0: p_t = p_c, with an unpooled (Wald) CI for the difference."""
    p_c, p_t = successes_c / n_c, successes_t / n_t
    diff = p_t - p_c
    pooled = (successes_c + successes_t) / (n_c + n_t)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    z_stat = diff / se_pooled if se_pooled > 0 else 0.0
    p_value = float(2 * stats.norm.sf(abs(z_stat)))
    var_c, var_t = p_c * (1 - p_c) / n_c, p_t * (1 - p_t) / n_t
    se = math.sqrt(var_c + var_t)
    crit = _crit_z(alpha)
    rel, rel_lo, rel_hi = _relative_lift(p_c, p_t, var_c, var_t, crit)
    return Comparison(
        control_value=p_c,
        treatment_value=p_t,
        n_control=n_c,
        n_treatment=n_t,
        abs_diff=diff,
        se=se,
        abs_ci_low=diff - crit * se,
        abs_ci_high=diff + crit * se,
        rel_lift=rel,
        rel_ci_low=rel_lo,
        rel_ci_high=rel_hi,
        statistic=z_stat,
        p_value=p_value,
    )


def welch_ttest(y_control: np.ndarray, y_treatment: np.ndarray, alpha: float = 0.05) -> Comparison:
    """Welch's unequal-variance t-test with a Welch-Satterthwaite CI for the difference in means."""
    yc = np.asarray(y_control, dtype=float)
    yt = np.asarray(y_treatment, dtype=float)
    n_c, n_t = yc.size, yt.size
    mean_c, mean_t = float(yc.mean()), float(yt.mean())
    var_c, var_t = float(yc.var(ddof=1)) / n_c, float(yt.var(ddof=1)) / n_t
    se = math.sqrt(var_c + var_t)
    diff = mean_t - mean_c
    t_stat = diff / se if se > 0 else 0.0
    dof = (var_c + var_t) ** 2 / (var_c**2 / (n_c - 1) + var_t**2 / (n_t - 1)) if se > 0 else 1.0
    p_value = float(2 * stats.t.sf(abs(t_stat), dof))
    crit = float(stats.t.ppf(1 - alpha / 2, dof))
    rel, rel_lo, rel_hi = _relative_lift(mean_c, mean_t, var_c, var_t, crit)
    return Comparison(
        control_value=mean_c,
        treatment_value=mean_t,
        n_control=n_c,
        n_treatment=n_t,
        abs_diff=diff,
        se=se,
        abs_ci_low=diff - crit * se,
        abs_ci_high=diff + crit * se,
        rel_lift=rel,
        rel_ci_low=rel_lo,
        rel_ci_high=rel_hi,
        statistic=t_stat,
        p_value=p_value,
    )


def _ratio_with_variance(numerator: np.ndarray, denominator: np.ndarray) -> tuple[float, float]:
    """Ratio of means and its delta-method variance, with users as independent units."""
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    mean_num, mean_den = float(num.mean()), float(den.mean())
    ratio = mean_num / mean_den
    cov = np.cov(num, den, ddof=1)
    variance = (cov[0, 0] - 2 * ratio * cov[0, 1] + ratio**2 * cov[1, 1]) / (num.size * mean_den**2)
    return ratio, float(variance)


def ratio_delta_test(
    num_c: np.ndarray,
    den_c: np.ndarray,
    num_t: np.ndarray,
    den_t: np.ndarray,
    alpha: float = 0.05,
) -> Comparison:
    """Two-sample z-test on a ratio metric (sum num / sum den) via the delta method.

    Var(R) ~= [Var(N) - 2R Cov(N, D) + R^2 Var(D)] / (n * mean(D)^2), computed per user, so the
    correlation between orders of the same user is respected (Deng et al., 2018).
    """
    r_c, var_c = _ratio_with_variance(num_c, den_c)
    r_t, var_t = _ratio_with_variance(num_t, den_t)
    diff = r_t - r_c
    se = math.sqrt(var_c + var_t)
    z_stat = diff / se if se > 0 else 0.0
    p_value = float(2 * stats.norm.sf(abs(z_stat)))
    crit = _crit_z(alpha)
    rel, rel_lo, rel_hi = _relative_lift(r_c, r_t, var_c, var_t, crit)
    return Comparison(
        control_value=r_c,
        treatment_value=r_t,
        n_control=len(num_c),
        n_treatment=len(num_t),
        abs_diff=diff,
        se=se,
        abs_ci_low=diff - crit * se,
        abs_ci_high=diff + crit * se,
        rel_lift=rel,
        rel_ci_low=rel_lo,
        rel_ci_high=rel_hi,
        statistic=z_stat,
        p_value=p_value,
    )


def cuped(
    y_c: np.ndarray, x_c: np.ndarray, y_t: np.ndarray, x_t: np.ndarray, alpha: float = 0.05
) -> CupedResult:
    """CUPED (Deng et al., 2013): Y' = Y - theta * (X - mean(X)), theta = Cov(Y, X) / Var(X).

    theta is estimated on both arms pooled, which keeps the estimator unbiased because X is
    measured before assignment. Variance reduction ~= corr(Y, X)^2.
    """
    yc, yt = np.asarray(y_c, dtype=float), np.asarray(y_t, dtype=float)
    xc, xt = np.asarray(x_c, dtype=float), np.asarray(x_t, dtype=float)
    y, x = np.concatenate([yc, yt]), np.concatenate([xc, xt])
    var_x = float(x.var(ddof=1))
    theta = float(np.cov(y, x, ddof=1)[0, 1] / var_x) if var_x > 0 else 0.0
    x_bar = float(x.mean())
    adjusted = welch_ttest(yc - theta * (xc - x_bar), yt - theta * (xt - x_bar), alpha)
    raw = welch_ttest(yc, yt, alpha)
    reduction = 1.0 - (adjusted.se / raw.se) ** 2 if raw.se > 0 else 0.0
    return CupedResult(comparison=adjusted, theta=theta, variance_reduction=reduction)


def srm_test(
    control_users: int,
    treatment_users: int,
    expected_treatment_share: float,
    threshold: float,
    scope: str = "overall",
    segment: str = "all",
) -> SRMCheck:
    """Chi-square goodness-of-fit of the observed split against the configured allocation."""
    observed = np.array([control_users, treatment_users], dtype=float)
    total = observed.sum()
    expected = total * np.array([1 - expected_treatment_share, expected_treatment_share])
    chi2, p_value = stats.chisquare(observed, expected)
    return SRMCheck(
        scope=scope,
        segment=segment,
        control_users=int(control_users),
        treatment_users=int(treatment_users),
        expected_treatment_share=expected_treatment_share,
        observed_treatment_share=float(treatment_users / total) if total else math.nan,
        chi2=float(chi2),
        p_value=float(p_value),
        passed=bool(p_value >= threshold),
    )


def standardized_mean_difference(x_c: np.ndarray, x_t: np.ndarray) -> float:
    pooled_sd = math.sqrt((np.var(x_c, ddof=1) + np.var(x_t, ddof=1)) / 2)
    return float((np.mean(x_t) - np.mean(x_c)) / pooled_sd) if pooled_sd > 0 else 0.0


def minimum_detectable_effect(se: float, alpha: float, power: float) -> float:
    """Smallest absolute effect detectable with the given power at this standard error."""
    return (_crit_z(alpha) + float(stats.norm.ppf(power))) * se
