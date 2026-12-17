"""Sequential testing: inference that stays valid when an experiment is checked every day.

A fixed-horizon test is valid once, at the planned end. Looking at it every morning and
stopping at the first p < 0.05 inflates the false-positive rate well above 5% (the "peeking
problem"). The mixture sequential probability ratio test (mSPRT; Johari, Koomen, Pekelis and
Walsh, 2017) fixes this. For an estimate D with variance V and a normal mixing distribution
N(0, tau^2) over the true effect, the likelihood ratio against "no effect" is

    Lambda = sqrt(V / (V + tau^2)) * exp(tau^2 * D^2 / (2 * V * (V + tau^2)))

The always-valid p-value is the running minimum of 1 / Lambda, and P(it ever drops below alpha |
no effect) <= alpha, however often it is checked (Ville's inequality). Inverting the test gives a
confidence sequence: D +/- sqrt(V (V + tau^2) / tau^2 * (log((V + tau^2) / V) + 2 log(1 / alpha))),
intersected over looks, which covers the true effect at every look simultaneously.

tau is the effect size worth detecting (config/decision_policy.yml). Each look's D and V are
rebuilt from the daily mart's sufficient statistics with the same estimators as the
fixed-horizon readout, so the last look reproduces it exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from scipy import stats

Kind = Literal["proportion", "cuped", "ratio"]


class SequentialLook(BaseModel):
    """One metric at one daily look: the naive fixed-horizon test and the always-valid one."""

    model_config = ConfigDict(frozen=True)

    metric: str
    estimator: str
    day_index: int
    users_control: int
    users_treatment: int
    estimate: float
    se: float
    naive_p_value: float
    naive_ci_low: float
    naive_ci_high: float
    always_valid_p_value: float
    cs_low: float
    cs_high: float


class SequentialSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    metric: str
    estimator: str
    role: str
    mixing_sd: float
    looks: int
    final_estimate: float
    final_always_valid_p_value: float
    final_cs_low: float
    final_cs_high: float
    first_naive_significant_day: int | None
    first_always_valid_significant_day: int | None
    first_always_valid_breach_day: int | None = None
    guardrail_tolerance: float | None = None


class PeekingSimulation(BaseModel):
    """False-positive rates of daily checking under A/A, on this experiment's traffic profile."""

    model_config = ConfigDict(frozen=True)

    simulations: int
    looks: int
    alpha: float
    baseline_rate: float
    mixing_sd: float
    seed: int
    fixed_horizon_fpr: float
    naive_peeking_fpr: float
    always_valid_fpr: float


@dataclass(frozen=True)
class SequentialSpec:
    """How to rebuild one metric's estimate from mart_experiment_daily columns."""

    metric: str
    estimator: str
    kind: Kind
    role: str
    # proportion / cuped: successes column; cuped also uses the covariate sums
    successes: str | None = None
    # ratio: numerator / denominator sums and their sums of squares and cross-products
    num: str | None = None
    den: str | None = None
    num_sq: str | None = None
    den_sq: str | None = None
    num_den: str | None = None


SPECS: tuple[SequentialSpec, ...] = (
    SequentialSpec("conversion_rate", "raw", "proportion", "primary", successes="converted_users"),
    SequentialSpec("conversion_rate", "cuped", "cuped", "primary", successes="converted_users"),
    SequentialSpec(
        "order_cancel_rate", "raw", "ratio", "guardrail",
        num="orders_canceled", den="orders_placed", num_sq="sum_canceled_sq",
        den_sq="sum_placed_sq", num_den="sum_placed_canceled",
    ),
    SequentialSpec(
        "avg_delivery_duration_mins", "raw", "ratio", "guardrail",
        num="total_delivery_mins", den="orders_delivered", num_sq="sum_delivery_mins_sq",
        den_sq="sum_delivered_sq", num_den="sum_delivered_delivery_mins",
    ),
    SequentialSpec(
        "late_delivery_rate", "raw", "ratio", "guardrail",
        num="orders_late", den="orders_delivered", num_sq="sum_late_sq",
        den_sq="sum_delivered_sq", num_den="sum_delivered_late",
    ),
)  # fmt: skip


# --------------------------------------------------------------------------- mSPRT


def log_mixture_likelihood_ratio(estimate: float, variance: float, tau: float) -> float:
    """log Lambda of the normal-mixture SPRT for H0: effect = 0."""
    if variance <= 0:
        return 0.0
    tau2 = tau * tau
    return 0.5 * math.log(variance / (variance + tau2)) + (
        tau2 * estimate * estimate / (2 * variance * (variance + tau2))
    )


def always_valid_p_values(estimates: np.ndarray, variances: np.ndarray, tau: float) -> np.ndarray:
    """Running minimum of min(1, 1 / Lambda_n): valid at every look simultaneously."""
    p = [
        min(1.0, math.exp(-log_mixture_likelihood_ratio(float(d), float(v), tau)))
        for d, v in zip(estimates, variances, strict=True)
    ]
    return np.minimum.accumulate(np.asarray(p, dtype=float))


def confidence_sequence(
    estimates: np.ndarray, variances: np.ndarray, tau: float, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """Always-valid (1 - alpha) intervals, intersected over looks."""
    d = np.asarray(estimates, dtype=float)
    v = np.asarray(variances, dtype=float)
    tau2 = tau * tau
    half = np.sqrt(v * (v + tau2) / tau2 * (np.log((v + tau2) / v) + 2 * math.log(1 / alpha)))
    low = np.maximum.accumulate(d - half)
    high = np.minimum.accumulate(d + half)
    # The intersection can only cross if the normal approximation is badly off; fall back to
    # the current look's interval rather than report an empty set.
    crossed = low > high
    low[crossed] = (d - half)[crossed]
    high[crossed] = (d + half)[crossed]
    return low, high


# --------------------------------------------------------------------------- per-look estimates


def _moments(n: float, s_a: float, s_b: float, s_aa: float, s_bb: float, s_ab: float):
    """Means, sample variances (n - 1) and covariance from sums."""
    mean_a, mean_b = s_a / n, s_b / n
    var_a = (s_aa - n * mean_a * mean_a) / (n - 1)
    var_b = (s_bb - n * mean_b * mean_b) / (n - 1)
    cov = (s_ab - n * mean_a * mean_b) / (n - 1)
    return mean_a, mean_b, var_a, var_b, cov


@dataclass(frozen=True)
class LookEstimate:
    estimate: float
    variance: float
    naive_p_value: float
    naive_ci_low: float
    naive_ci_high: float


def _proportion(c: pd.Series, t: pd.Series, spec: SequentialSpec, alpha: float) -> LookEstimate:
    """Mirrors estimators.two_proportion_ztest: pooled z for the p-value, Wald CI."""
    n_c, n_t = float(c["users"]), float(t["users"])
    k_c, k_t = float(c[spec.successes]), float(t[spec.successes])
    p_c, p_t = k_c / n_c, k_t / n_t
    diff = p_t - p_c
    pooled = (k_c + k_t) / (n_c + n_t)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    z = diff / se_pooled if se_pooled > 0 else 0.0
    variance = p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t
    crit = float(stats.norm.ppf(1 - alpha / 2))
    se = math.sqrt(variance)
    return LookEstimate(
        diff, variance, float(2 * stats.norm.sf(abs(z))), diff - crit * se, diff + crit * se
    )


def _cuped(c: pd.Series, t: pd.Series, spec: SequentialSpec, alpha: float) -> LookEstimate:
    """Mirrors estimators.cuped: theta pooled over both arms, Welch test on adjusted outcomes."""
    # y is binary, so sum(y^2) = sum(y); the covariate x is pre-experiment order frequency.
    arms = []
    for row in (c, t):
        n = float(row["users"])
        s_y = float(row[spec.successes])
        arms.append(
            (
                n,
                s_y,
                float(row["sum_x"]),
                s_y,
                float(row["sum_x_sq"]),
                float(row["sum_converted_x"]),
            )
        )
    pooled = [sum(a[i] for a in arms) for i in range(6)]
    _, x_bar, _, var_x, cov_yx = _moments(*pooled)
    theta = cov_yx / var_x if var_x > 0 else 0.0
    adj_means, adj_vars, ns = [], [], []
    for n, s_y, s_x, s_yy, s_xx, s_xy in arms:
        mean_y, mean_x, var_y, var_x_arm, cov = _moments(n, s_y, s_x, s_yy, s_xx, s_xy)
        adj_means.append(mean_y - theta * (mean_x - x_bar))
        adj_vars.append((var_y - 2 * theta * cov + theta * theta * var_x_arm) / n)
        ns.append(n)
    diff = adj_means[1] - adj_means[0]
    variance = adj_vars[0] + adj_vars[1]
    se = math.sqrt(variance)
    dof = variance**2 / (adj_vars[0] ** 2 / (ns[0] - 1) + adj_vars[1] ** 2 / (ns[1] - 1))
    t_stat = diff / se if se > 0 else 0.0
    crit = float(stats.t.ppf(1 - alpha / 2, dof))
    return LookEstimate(
        diff,
        variance,
        float(2 * stats.t.sf(abs(t_stat), dof)),
        diff - crit * se,
        diff + crit * se,
    )


def _ratio(c: pd.Series, t: pd.Series, spec: SequentialSpec, alpha: float) -> LookEstimate:
    """Mirrors estimators.ratio_delta_test: user-level delta method for a ratio of sums."""
    ratios, variances = [], []
    for row in (c, t):
        n = float(row["users"])
        mean_num, mean_den, var_num, var_den, cov = _moments(
            n,
            float(row[spec.num]),
            float(row[spec.den]),
            float(row[spec.num_sq]),
            float(row[spec.den_sq]),
            float(row[spec.num_den]),
        )
        r = mean_num / mean_den
        ratios.append(r)
        variances.append((var_num - 2 * r * cov + r * r * var_den) / (n * mean_den**2))
    diff = ratios[1] - ratios[0]
    variance = variances[0] + variances[1]
    se = math.sqrt(variance)
    z = diff / se if se > 0 else 0.0
    crit = float(stats.norm.ppf(1 - alpha / 2))
    return LookEstimate(
        diff, variance, float(2 * stats.norm.sf(abs(z))), diff - crit * se, diff + crit * se
    )


ESTIMATORS = {"proportion": _proportion, "cuped": _cuped, "ratio": _ratio}


# --------------------------------------------------------------------------- monitoring


def monitor(
    daily: pd.DataFrame,
    control: str,
    treatment: str,
    mixing_sd: dict[str, float],
    alpha: float,
    guardrails: dict[str, tuple[float, int]] | None = None,
) -> tuple[list[SequentialLook], list[SequentialSummary]]:
    """Run every spec over the daily looks in `daily` (rows of mart_experiment_daily).

    `guardrails` maps a guardrail metric to (tolerance, harm sign): +1 when an increase is
    harmful, -1 when a decrease is.
    """
    guardrails = guardrails or {}
    c_rows = daily[daily["variant"] == control].sort_values("day_index").reset_index(drop=True)
    t_rows = daily[daily["variant"] == treatment].sort_values("day_index").reset_index(drop=True)
    if list(c_rows["day_index"]) != list(t_rows["day_index"]):
        raise ValueError("control and treatment must have the same daily looks")
    days = [int(d) for d in c_rows["day_index"]]
    looks: list[SequentialLook] = []
    summaries: list[SequentialSummary] = []
    for spec in SPECS:
        tau = mixing_sd[spec.metric]
        per_day = [
            ESTIMATORS[spec.kind](c_rows.iloc[i], t_rows.iloc[i], spec, alpha)
            for i in range(len(days))
        ]
        est = np.array([e.estimate for e in per_day])
        var = np.array([e.variance for e in per_day])
        p_av = always_valid_p_values(est, var, tau)
        cs_low, cs_high = confidence_sequence(est, var, tau, alpha)
        for i, day in enumerate(days):
            looks.append(
                SequentialLook(
                    metric=spec.metric,
                    estimator=spec.estimator,
                    day_index=day,
                    users_control=int(c_rows.iloc[i]["users"]),
                    users_treatment=int(t_rows.iloc[i]["users"]),
                    estimate=float(est[i]),
                    se=math.sqrt(float(var[i])),
                    naive_p_value=per_day[i].naive_p_value,
                    naive_ci_low=per_day[i].naive_ci_low,
                    naive_ci_high=per_day[i].naive_ci_high,
                    always_valid_p_value=float(p_av[i]),
                    cs_low=float(cs_low[i]),
                    cs_high=float(cs_high[i]),
                )
            )

        def first_day(mask: np.ndarray) -> int | None:
            hits = np.flatnonzero(mask)
            return days[int(hits[0])] if hits.size else None

        tolerance, harm_sign = guardrails.get(spec.metric, (None, 1))
        breach_day = None
        if spec.role == "guardrail" and tolerance is not None:
            # Same rule as the fixed-horizon classifier (significant harm of at least the
            # tolerance), with the always-valid p-value so it can be checked every day.
            breach_day = first_day((p_av < alpha) & (harm_sign * est >= tolerance))
        summaries.append(
            SequentialSummary(
                metric=spec.metric,
                estimator=spec.estimator,
                role=spec.role,
                mixing_sd=tau,
                looks=len(days),
                final_estimate=float(est[-1]),
                final_always_valid_p_value=float(p_av[-1]),
                final_cs_low=float(cs_low[-1]),
                final_cs_high=float(cs_high[-1]),
                first_naive_significant_day=first_day(
                    np.array([e.naive_p_value < alpha for e in per_day])
                ),
                first_always_valid_significant_day=first_day(p_av < alpha),
                first_always_valid_breach_day=breach_day,
                guardrail_tolerance=tolerance,
            )
        )
    return looks, summaries


# --------------------------------------------------------------------------- peeking simulation


def simulate_peeking(
    users_per_look_control: np.ndarray,
    users_per_look_treatment: np.ndarray,
    baseline_rate: float,
    tau: float,
    alpha: float,
    simulations: int,
    seed: int,
) -> PeekingSimulation:
    """A/A experiments with this test's cumulative enrolment, checked once per look.

    Each simulated user converts with the control arm's observed rate in both arms, so every
    rejection is a false positive. Reports how often a test would *ever* reject when checked at
    every look (naive z-test vs always-valid mSPRT) and when checked only at the end.
    """
    rng = np.random.default_rng(seed)
    n_c = np.asarray(users_per_look_control, dtype=np.int64)
    n_t = np.asarray(users_per_look_treatment, dtype=np.int64)
    new_c = np.diff(n_c, prepend=0)
    new_t = np.diff(n_t, prepend=0)
    k_c = np.cumsum(rng.binomial(new_c, baseline_rate, size=(simulations, n_c.size)), axis=1)
    k_t = np.cumsum(rng.binomial(new_t, baseline_rate, size=(simulations, n_t.size)), axis=1)
    p_c, p_t = k_c / n_c, k_t / n_t
    diff = p_t - p_c
    pooled = (k_c + k_t) / (n_c + n_t)
    se_pooled = np.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    naive_p = 2 * stats.norm.sf(np.abs(diff / se_pooled))
    var = p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t
    tau2 = tau * tau
    log_lr = 0.5 * np.log(var / (var + tau2)) + tau2 * diff**2 / (2 * var * (var + tau2))
    always_valid_p = np.minimum.accumulate(np.minimum(1.0, np.exp(-log_lr)), axis=1)
    return PeekingSimulation(
        simulations=simulations,
        looks=int(n_c.size),
        alpha=alpha,
        baseline_rate=baseline_rate,
        mixing_sd=tau,
        seed=seed,
        fixed_horizon_fpr=float(np.mean(naive_p[:, -1] < alpha)),
        naive_peeking_fpr=float(np.mean((naive_p < alpha).any(axis=1))),
        always_valid_fpr=float(np.mean((always_valid_p < alpha).any(axis=1))),
    )
