"""Statistical reliability: is the result real, or an artefact of how it was measured?

* Multiple testing. Confirmatory claims on the secondary success metrics are corrected with Holm
  (family-wise error rate). The exploratory segment search in the investigation uses
  Benjamini-Hochberg (false discovery rate). Guardrails are deliberately not corrected: a
  correction would make harm harder to detect, the wrong trade-off for a safety check.
* Bootstrap. A user-level, arm-stratified percentile bootstrap re-derives every interval
  without the normal approximation or the delta method's linearisation.
* Outliers. Net order value per user is re-tested with each user's value capped (winsorised).
* Placebo. The same comparison on behaviour from *before* the experiment must find nothing:
  a "treatment effect" on the past means the arms were not comparable to begin with.
* Power. The power curve of this test and the users (and days) needed for a given effect.

`assess()` combines these with the sequential monitor into the robustness table behind the
decision policy's `primary_not_robust` rule: a win the policy may ship must survive every check
listed in `reliability.ship_requires`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from scipy import stats

from src.estimators import Comparison, cuped, two_proportion_ztest, welch_ttest
from src.sequential import PeekingSimulation, SequentialLook, SequentialSummary

CheckName = Literal[
    "bootstrap", "raw_direction", "placebo", "sequential", "winsorized", "multiple_testing"
]
COVARIATE = "pre_experiment_orders_30d"


# --------------------------------------------------------------------------- multiple testing


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    if m == 0:
        return []
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1.0, (m - np.arange(m)) * p[order])
    adjusted = np.maximum.accumulate(adjusted)
    out = np.empty(m)
    out[order] = adjusted
    return out.tolist()


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (q-values; control the false discovery rate)."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    if m == 0:
        return []
    order = np.argsort(p, kind="stable")
    scaled = p[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])
    out = np.empty(m)
    out[order] = adjusted
    return out.tolist()


# --------------------------------------------------------------------------- bootstrap


def resampled_sums(columns: np.ndarray, resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Column sums of `resamples` with-replacement resamples of the rows of `columns`.

    Each resample is turned into per-row counts with one bincount, so every metric's statistic
    comes from the same resampled users (a joint bootstrap) at the cost of one matrix product.
    """
    n, k = columns.shape
    out = np.empty((resamples, k))
    chunk = 50
    for start in range(0, resamples, chunk):
        b = min(chunk, resamples - start)
        idx = rng.integers(0, n, size=(b, n))
        flat = (idx + (np.arange(b) * n)[:, None]).ravel()
        counts = np.bincount(flat, minlength=b * n).reshape(b, n).astype(float)
        out[start : start + b] = counts @ columns
    return out


@dataclass(frozen=True)
class BootstrapSpec:
    metric: str
    estimator: Literal["raw", "cuped"]
    kind: Literal["mean", "ratio"]
    y: str | None = None
    num: str | None = None
    den: str | None = None


class BootstrapInterval(BaseModel):
    model_config = ConfigDict(frozen=True)

    metric: str
    estimator: str
    resamples: int
    estimate: float
    analytic_se: float
    analytic_ci_low: float
    analytic_ci_high: float
    bootstrap_se: float
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    se_ratio: float


def bootstrap_intervals(
    users: pd.DataFrame,
    control: str,
    treatment: str,
    specs: Sequence[BootstrapSpec],
    analytic: dict[tuple[str, str], Comparison],
    resamples: int,
    alpha: float,
    seed: int,
) -> list[BootstrapInterval]:
    """Percentile intervals for every spec, from one stratified (per-arm) user resampling."""
    names: list[str] = []
    for spec in specs:
        cols = [spec.y] if spec.kind == "mean" else [spec.num, spec.den]
        if spec.estimator == "cuped":
            cols += [COVARIATE, f"{spec.y}*x", "x*x"]
        names += [c for c in cols if c not in names]

    def matrix(frame: pd.DataFrame) -> np.ndarray:
        x = frame[COVARIATE].to_numpy(float)
        data = []
        for name in names:
            if name == "x*x":
                data.append(x * x)
            elif name.endswith("*x"):
                data.append(frame[name[:-2]].to_numpy(float) * x)
            else:
                data.append(frame[name].to_numpy(float))
        return np.column_stack(data)

    rng = np.random.default_rng(seed)
    arms = {}
    for variant in (control, treatment):
        frame = users[users["variant"] == variant]
        arms[variant] = (len(frame), resampled_sums(matrix(frame), resamples, rng))
    col = {name: i for i, name in enumerate(names)}

    def statistic(spec: BootstrapSpec, variant: str) -> np.ndarray:
        n, sums = arms[variant]
        if spec.kind == "ratio":
            return sums[:, col[spec.num]] / sums[:, col[spec.den]]
        return sums[:, col[spec.y]] / n

    results = []
    for spec in specs:
        diff = statistic(spec, treatment) - statistic(spec, control)
        if spec.estimator == "cuped":
            n_c, s_c = arms[control]
            n_t, s_t = arms[treatment]
            big_n = n_c + n_t
            s_y = s_c[:, col[spec.y]] + s_t[:, col[spec.y]]
            s_x = s_c[:, col[COVARIATE]] + s_t[:, col[COVARIATE]]
            s_xy = s_c[:, col[f"{spec.y}*x"]] + s_t[:, col[f"{spec.y}*x"]]
            s_xx = s_c[:, col["x*x"]] + s_t[:, col["x*x"]]
            theta = (s_xy - s_x * s_y / big_n) / (s_xx - s_x * s_x / big_n)
            x_diff = s_t[:, col[COVARIATE]] / n_t - s_c[:, col[COVARIATE]] / n_c
            diff = diff - theta * x_diff
        ref = analytic[(spec.metric, spec.estimator)]
        low, high = np.quantile(diff, [alpha / 2, 1 - alpha / 2])
        boot_se = float(diff.std(ddof=1))
        results.append(
            BootstrapInterval(
                metric=spec.metric,
                estimator=spec.estimator,
                resamples=resamples,
                estimate=ref.abs_diff,
                analytic_se=ref.se,
                analytic_ci_low=ref.abs_ci_low,
                analytic_ci_high=ref.abs_ci_high,
                bootstrap_se=boot_se,
                bootstrap_ci_low=float(low),
                bootstrap_ci_high=float(high),
                se_ratio=boot_se / ref.se if ref.se > 0 else math.nan,
            )
        )
    return results


# --------------------------------------------------------------------------- outliers, placebo


def winsorized_cuped(
    users: pd.DataFrame, control: str, treatment: str, column: str, quantile: float, alpha: float
) -> tuple[Comparison, float]:
    """CUPED on `column` with every user's value capped at the pooled `quantile`."""
    cap = float(np.quantile(users[column].to_numpy(float), quantile))
    c = users[users["variant"] == control]
    t = users[users["variant"] == treatment]
    result = cuped(
        np.minimum(c[column].to_numpy(float), cap),
        c[COVARIATE].to_numpy(float),
        np.minimum(t[column].to_numpy(float), cap),
        t[COVARIATE].to_numpy(float),
        alpha,
    )
    return result.comparison, cap


class PlaceboCheck(BaseModel):
    """A comparison of pre-experiment behaviour, where the true effect is zero by design."""

    model_config = ConfigDict(frozen=True)

    metric: str
    label: str
    method: str
    control_value: float
    treatment_value: float
    abs_diff: float
    abs_ci_low: float
    abs_ci_high: float
    p_value: float
    p_value_adjusted: float
    passed: bool


def placebo_checks(
    users: pd.DataFrame, control: str, treatment: str, alpha: float
) -> list[PlaceboCheck]:
    """Pre-period conversion and net value, Holm-corrected as one family of two."""
    c = users[users["variant"] == control]
    t = users[users["variant"] == treatment]
    pre_c = (c[COVARIATE] > 0).to_numpy(int)
    pre_t = (t[COVARIATE] > 0).to_numpy(int)
    tests = [
        (
            "pre_period_conversion",
            "Ordered in the 30 days before the experiment",
            "two_proportion_z_test",
            two_proportion_ztest(int(pre_c.sum()), len(c), int(pre_t.sum()), len(t), alpha),
        ),
        (
            "pre_period_net_value",
            "Net order value in the 30 days before the experiment",
            "welch_t_test",
            welch_ttest(
                c["pre_experiment_net_value_30d"].to_numpy(float),
                t["pre_experiment_net_value_30d"].to_numpy(float),
                alpha,
            ),
        ),
    ]
    adjusted = holm([comp.p_value for *_, comp in tests])
    return [
        PlaceboCheck(
            metric=metric,
            label=label,
            method=method,
            control_value=comp.control_value,
            treatment_value=comp.treatment_value,
            abs_diff=comp.abs_diff,
            abs_ci_low=comp.abs_ci_low,
            abs_ci_high=comp.abs_ci_high,
            p_value=comp.p_value,
            p_value_adjusted=adj,
            passed=adj >= alpha,
        )
        for (metric, label, method, comp), adj in zip(tests, adjusted, strict=True)
    ]


# --------------------------------------------------------------------------- power


class PowerPoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    estimator: str
    effect_abs: float
    power: float


class SampleSizeRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    estimator: str
    effect_multiple: float
    effect_abs: float
    users_per_arm: int
    days_needed: float


class PowerAnalysis(BaseModel):
    model_config = ConfigDict(frozen=True)

    metric: str
    planned_effect: float
    target_power: float
    avg_daily_users_per_arm: float
    power_at_planned_effect_raw: float
    power_at_planned_effect_cuped: float
    users_per_arm_planned_effect_raw: int
    users_per_arm_planned_effect_cuped: int
    days_planned_effect_cuped: float
    curve: list[PowerPoint]
    sample_size: list[SampleSizeRow]


def power_two_sided(effect: float, se: float, alpha: float) -> float:
    """P(reject) of a two-sided z-test when the true effect is `effect`."""
    z = float(stats.norm.ppf(1 - alpha / 2))
    if se <= 0:
        return 1.0
    return float(stats.norm.cdf(effect / se - z) + stats.norm.cdf(-effect / se - z))


def users_per_arm(effect: float, var_c: float, var_t: float, alpha: float, power: float) -> int:
    """Equal-allocation sample size: n = (z_{1-a/2} + z_power)^2 (s_c^2 + s_t^2) / effect^2."""
    z = float(stats.norm.ppf(1 - alpha / 2)) + float(stats.norm.ppf(power))
    return math.ceil(z * z * (var_c + var_t) / (effect * effect))


def power_analysis(
    y_c: np.ndarray,
    x_c: np.ndarray,
    y_t: np.ndarray,
    x_t: np.ndarray,
    metric: str,
    planned_effect: float,
    alpha: float,
    power: float,
    days: int,
) -> PowerAnalysis:
    """Power of this test's raw and CUPED estimators, and the traffic a given effect needs."""
    adj = cuped(y_c, x_c, y_t, x_t, alpha)
    theta = adj.theta
    variances = {
        "raw": (float(np.var(y_c, ddof=1)), float(np.var(y_t, ddof=1))),
        "cuped": (
            float(np.var(y_c - theta * x_c, ddof=1)),
            float(np.var(y_t - theta * x_t, ddof=1)),
        ),
    }
    n_c, n_t = len(y_c), len(y_t)
    daily = (n_c + n_t) / 2 / days
    curve, sizes = [], []
    planned = {}
    for estimator, (v_c, v_t) in variances.items():
        se = math.sqrt(v_c / n_c + v_t / n_t)
        for step in range(26):
            effect = planned_effect * 2.5 * step / 25
            curve.append(
                PowerPoint(
                    estimator=estimator,
                    effect_abs=effect,
                    power=power_two_sided(effect, se, alpha),
                )
            )
        for multiple in (0.5, 0.75, 1.0, 1.5, 2.0):
            effect = planned_effect * multiple
            n = users_per_arm(effect, v_c, v_t, alpha, power)
            sizes.append(
                SampleSizeRow(
                    estimator=estimator,
                    effect_multiple=multiple,
                    effect_abs=effect,
                    users_per_arm=n,
                    days_needed=n / daily,
                )
            )
        planned[estimator] = (
            power_two_sided(planned_effect, se, alpha),
            users_per_arm(planned_effect, v_c, v_t, alpha, power),
        )
    return PowerAnalysis(
        metric=metric,
        planned_effect=planned_effect,
        target_power=power,
        avg_daily_users_per_arm=daily,
        power_at_planned_effect_raw=planned["raw"][0],
        power_at_planned_effect_cuped=planned["cuped"][0],
        users_per_arm_planned_effect_raw=planned["raw"][1],
        users_per_arm_planned_effect_cuped=planned["cuped"][1],
        days_planned_effect_cuped=planned["cuped"][1] / daily,
        curve=curve,
        sample_size=sizes,
    )


# --------------------------------------------------------------------------- robustness table


class RobustnessCheck(BaseModel):
    """One way of re-deriving the result. `agrees` = it reaches the same conclusion."""

    model_config = ConfigDict(frozen=True)

    check_name: CheckName
    label: str
    metric: str
    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    p_value: float | None
    agrees: bool
    required: bool
    detail: str


def conclusion(ci_low: float, ci_high: float) -> Literal["positive", "negative", "null"]:
    """What an interval says: excludes zero above, below, or not at all."""
    if ci_low > 0:
        return "positive"
    if ci_high < 0:
        return "negative"
    return "null"


@dataclass(frozen=True)
class SecondaryClaim:
    metric: str
    estimator: str
    abs_diff: float
    abs_ci_low: float
    abs_ci_high: float
    p_value: float
    p_value_adjusted: float


def robustness_table(
    primary_metric: str,
    primary_decision: Comparison,
    primary_raw: Comparison,
    alpha: float,
    bootstrap: Sequence[BootstrapInterval],
    decision_estimator: str,
    placebo: Sequence[PlaceboCheck],
    sequential: SequentialSummary,
    winsorized: tuple[str, Comparison, Comparison],
    secondary: Sequence[SecondaryClaim],
    required: Sequence[str],
) -> list[RobustnessCheck]:
    """Re-derive the primary conclusion several ways; flag the checks that disagree."""
    if primary_decision.p_value < alpha:
        verdict = "positive" if primary_decision.abs_diff > 0 else "negative"
    else:
        verdict = "null"
    rows: list[RobustnessCheck] = []

    def add(check: CheckName, label: str, metric: str, agrees: bool, detail: str, **values) -> None:
        rows.append(
            RobustnessCheck(
                check_name=check,
                label=label,
                metric=metric,
                estimate=values.get("estimate"),
                ci_low=values.get("ci_low"),
                ci_high=values.get("ci_high"),
                p_value=values.get("p_value"),
                agrees=agrees,
                required=check in required,
                detail=detail,
            )
        )

    boot = next(
        b for b in bootstrap if b.metric == primary_metric and b.estimator == decision_estimator
    )
    add(
        "bootstrap",
        "Bootstrap percentile interval (pre-registered estimator)",
        primary_metric,
        conclusion(boot.bootstrap_ci_low, boot.bootstrap_ci_high) == verdict,
        "Resamples users within each arm; no normal approximation.",
        estimate=boot.estimate,
        ci_low=boot.bootstrap_ci_low,
        ci_high=boot.bootstrap_ci_high,
    )
    same_sign = verdict == "null" or (primary_raw.abs_diff > 0) == (verdict == "positive")
    add(
        "raw_direction",
        "Unadjusted estimate points the same way",
        primary_metric,
        same_sign,
        "CUPED must not flip the sign of the raw difference. Raw significance is not required: "
        "CUPED exists to detect effects the raw test is too noisy to see.",
        estimate=primary_raw.abs_diff,
        ci_low=primary_raw.abs_ci_low,
        ci_high=primary_raw.abs_ci_high,
        p_value=primary_raw.p_value,
    )
    for check in placebo:
        add(
            "placebo",
            f"Placebo: {check.label.lower()}",
            check.metric,
            check.passed,
            "Behaviour before the experiment cannot be caused by it; a difference means the arms "
            "were not comparable. Holm-corrected across the placebo family.",
            estimate=check.abs_diff,
            ci_low=check.abs_ci_low,
            ci_high=check.abs_ci_high,
            p_value=check.p_value_adjusted,
        )
    add(
        "sequential",
        "Always-valid (mSPRT) inference at the final look",
        primary_metric,
        conclusion(sequential.final_cs_low, sequential.final_cs_high) == verdict,
        "Holds even if the experiment was checked every day.",
        estimate=sequential.final_estimate,
        ci_low=sequential.final_cs_low,
        ci_high=sequential.final_cs_high,
        p_value=sequential.final_always_valid_p_value,
    )
    metric, base, capped = winsorized
    add(
        "winsorized",
        "Outliers capped at the 99th percentile",
        metric,
        conclusion(capped.abs_ci_low, capped.abs_ci_high)
        == conclusion(base.abs_ci_low, base.abs_ci_high),
        "The secondary value metric reaches the same conclusion without its largest users.",
        estimate=capped.abs_diff,
        ci_low=capped.abs_ci_low,
        ci_high=capped.abs_ci_high,
        p_value=capped.p_value,
    )
    for claim in secondary:
        add(
            "multiple_testing",
            "Holm-corrected secondary claim",
            claim.metric,
            (claim.p_value < alpha) == (claim.p_value_adjusted < alpha),
            "Agrees when the correction does not change whether the claim is significant.",
            estimate=claim.abs_diff,
            ci_low=claim.abs_ci_low,
            ci_high=claim.abs_ci_high,
            p_value=claim.p_value_adjusted,
        )
    return rows


class Reliability(BaseModel):
    sequential_looks: list[SequentialLook]
    sequential: list[SequentialSummary]
    peeking: PeekingSimulation
    bootstrap: list[BootstrapInterval]
    placebo: list[PlaceboCheck]
    winsorize_cap: float
    robustness: list[RobustnessCheck]
    power: PowerAnalysis
    required_checks: list[str]
    robust: bool
    failed_checks: list[str]

    def sequential_for(self, metric: str, estimator: str) -> SequentialSummary:
        return next(s for s in self.sequential if s.metric == metric and s.estimator == estimator)


def summarize_robustness(rows: Sequence[RobustnessCheck]) -> tuple[bool, list[str]]:
    failed = sorted({r.check_name for r in rows if r.required and not r.agrees})
    return not failed, failed
