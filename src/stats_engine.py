"""Statistical engine for the ETA-promise checkout experiment.

Reads the user-level fact `marts.fct_experiment_user_metrics` (the user is the randomisation
unit) and compares treatment with control:

* primary, checkout conversion: two-proportion z-test, 95% CIs on the absolute and relative
  lift, plus a CUPED estimate that uses pre-experiment order frequency to cut variance;
* secondary, net order value per user: Welch's t-test, plus CUPED;
* guardrails, cancellation rate / delivery time / late-delivery rate: ratio metrics whose
  unit of analysis (orders) differs from the unit of randomisation (users), so they use the
  delta method; a naive order-level test would understate the variance of clustered orders;
* health checks: sample ratio mismatch (chi-square, overall and per platform), pre-period
  covariate balance and the minimum detectable effect.

Results are written to `reports/stats_results.json` and to the warehouse's `analysis` schema,
so the AI decision memo can back every number with a SQL query.
"""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from scipy import stats

from src import formatting as fmt
from src.config import get_settings
from src.decision_policy import DecisionPolicy, GuardrailStatus, classify_guardrail, load_policy
from src.warehouse import connect, query_df, write_table

LOG = logging.getLogger("stats_engine")

Estimator = Literal["raw", "cuped"]
Role = Literal["primary", "secondary", "guardrail"]
Unit = Literal["rate", "usd", "mins", "count"]

COVARIATE = "pre_experiment_orders_30d"
SMD_BALANCE_LIMIT = 0.1


# --------------------------------------------------------------------------- result models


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


class MetricResult(Comparison):
    metric: str
    label: str
    role: Role
    unit: Unit
    estimator: Estimator
    method: str
    significant: bool
    variance_reduction: float | None = None
    cuped_theta: float | None = None
    mde_abs: float | None = None
    guardrail_tolerance: float | None = None
    guardrail_status: GuardrailStatus | None = None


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


class BalanceCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    covariate: str
    control_mean: float
    treatment_mean: float
    standardized_mean_difference: float
    balanced: bool


class AnalysisResult(BaseModel):
    experiment_id: str
    experiment_name: str
    control: str
    treatment: str
    start_at: str
    end_at: str
    pre_period_days: int
    alpha: float
    power: float
    srm_threshold: float
    users_analyzed: int
    srm: SRMCheck
    srm_segments: list[SRMCheck]
    balance: list[BalanceCheck]
    metrics: list[MetricResult]

    def get(self, metric: str, estimator: Estimator = "raw") -> MetricResult:
        for m in self.metrics:
            if m.metric == metric and m.estimator == estimator:
                return m
        raise KeyError(f"{metric}/{estimator}")

    @property
    def guardrails(self) -> list[MetricResult]:
        return [m for m in self.metrics if m.role == "guardrail"]


# --------------------------------------------------------------------------- estimators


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


# --------------------------------------------------------------------------- orchestration


@dataclass(frozen=True)
class MetricSpec:
    name: str
    label: str
    role: Role
    unit: Unit
    kind: Literal["proportion", "mean", "ratio"]
    column: str | None = None
    numerator: str | None = None
    denominator: str | None = None
    cuped: bool = False


METRICS: tuple[MetricSpec, ...] = (
    MetricSpec(
        "conversion_rate", "Checkout conversion", "primary", "rate", "proportion",
        column="conversion_flag", cuped=True,
    ),
    MetricSpec(
        "net_order_value_per_user", "Net order value per user", "secondary", "usd", "mean",
        column="net_order_value", cuped=True,
    ),
    MetricSpec(
        "order_cancel_rate", "Order cancellation rate", "guardrail", "rate", "ratio",
        numerator="orders_canceled", denominator="orders_placed",
    ),
    MetricSpec(
        "avg_delivery_duration_mins", "Average delivery time", "guardrail", "mins", "ratio",
        numerator="total_delivery_mins", denominator="orders_delivered",
    ),
    MetricSpec(
        "late_delivery_rate", "Late delivery rate", "guardrail", "rate", "ratio",
        numerator="orders_late", denominator="orders_delivered",
    ),
)  # fmt: skip

METHOD_NAMES = {
    "proportion": "two_proportion_z_test",
    "mean": "welch_t_test",
    "ratio": "delta_method_z_test",
}


def _compare(spec: MetricSpec, c: pd.DataFrame, t: pd.DataFrame, alpha: float) -> Comparison:
    if spec.kind == "proportion":
        col = spec.column
        return two_proportion_ztest(int(c[col].sum()), len(c), int(t[col].sum()), len(t), alpha)
    if spec.kind == "mean":
        return welch_ttest(c[spec.column].to_numpy(), t[spec.column].to_numpy(), alpha)
    return ratio_delta_test(
        c[spec.numerator].to_numpy(),
        c[spec.denominator].to_numpy(),
        t[spec.numerator].to_numpy(),
        t[spec.denominator].to_numpy(),
        alpha,
    )


def analyze_metrics(
    users: pd.DataFrame, control: str, treatment: str, policy: DecisionPolicy
) -> list[MetricResult]:
    c = users[users["variant"] == control]
    t = users[users["variant"] == treatment]
    alpha = policy.alpha
    results: list[MetricResult] = []
    for spec in METRICS:
        guardrail = policy.guardrails.get(spec.name)
        label = guardrail.label if guardrail else spec.label
        raw = _compare(spec, c, t, alpha)
        status = (
            classify_guardrail(
                raw.abs_diff, raw.p_value, guardrail.tolerance, guardrail.direction, alpha
            )
            if guardrail
            else None
        )
        estimates: list[tuple[Estimator, str, Comparison, CupedResult | None]] = [
            ("raw", METHOD_NAMES[spec.kind], raw, None)
        ]
        if spec.cuped:
            adj = cuped(
                c[spec.column].to_numpy(),
                c[COVARIATE].to_numpy(),
                t[spec.column].to_numpy(),
                t[COVARIATE].to_numpy(),
                alpha,
            )
            estimates.append(("cuped", "cuped_welch_t_test", adj.comparison, adj))
        for estimator, method, comp, adj in estimates:
            results.append(
                MetricResult(
                    **comp.model_dump(),
                    metric=spec.name,
                    label=label,
                    role=spec.role,
                    unit=spec.unit,
                    estimator=estimator,
                    method=method,
                    significant=comp.p_value < alpha,
                    variance_reduction=adj.variance_reduction if adj else None,
                    cuped_theta=adj.theta if adj else None,
                    mde_abs=(
                        minimum_detectable_effect(comp.se, alpha, policy.power)
                        if spec.role == "primary"
                        else None
                    ),
                    guardrail_tolerance=guardrail.tolerance if guardrail else None,
                    guardrail_status=status,
                )
            )
    return results


def run_analysis(con: duckdb.DuckDBPyConnection, policy: DecisionPolicy) -> AnalysisResult:
    variants = query_df(
        con,
        """
        select experiment_id, experiment_name, variant, is_control, expected_allocation,
               start_at, end_at, pre_period_days
        from marts.dim_experiment_variants
        order by is_control desc, variant
        """,
    )
    if variants["experiment_id"].nunique() != 1 or len(variants) != 2:
        raise ValueError(
            "the engine analyses exactly one experiment with one control and one treatment"
        )
    control_row = variants[variants["is_control"]].iloc[0]
    treatment_row = variants[~variants["is_control"]].iloc[0]
    experiment_id = str(control_row["experiment_id"])
    control, treatment = str(control_row["variant"]), str(treatment_row["variant"])
    expected_share = float(treatment_row["expected_allocation"])

    users = query_df(
        con,
        "select * from marts.fct_experiment_user_metrics where experiment_id = ?",
        [experiment_id],
    )
    c = users[users["variant"] == control]
    t = users[users["variant"] == treatment]
    threshold = policy.srm.p_value_threshold

    overall = srm_test(len(c), len(t), expected_share, threshold)
    segments = []
    for platform, group in users.groupby("platform", sort=True):
        segments.append(
            srm_test(
                int((group["variant"] == control).sum()),
                int((group["variant"] == treatment).sum()),
                expected_share,
                threshold,
                scope="platform",
                segment=str(platform),
            )
        )

    smd = standardized_mean_difference(c[COVARIATE].to_numpy(), t[COVARIATE].to_numpy())
    balance = [
        BalanceCheck(
            covariate=COVARIATE,
            control_mean=float(c[COVARIATE].mean()),
            treatment_mean=float(t[COVARIATE].mean()),
            standardized_mean_difference=smd,
            balanced=abs(smd) < SMD_BALANCE_LIMIT,
        )
    ]

    return AnalysisResult(
        experiment_id=experiment_id,
        experiment_name=str(control_row["experiment_name"]),
        control=control,
        treatment=treatment,
        start_at=pd.Timestamp(control_row["start_at"]).isoformat(),
        end_at=pd.Timestamp(control_row["end_at"]).isoformat(),
        pre_period_days=int(control_row["pre_period_days"]),
        alpha=policy.alpha,
        power=policy.power,
        srm_threshold=threshold,
        users_analyzed=len(users),
        srm=overall,
        srm_segments=segments,
        balance=balance,
        metrics=analyze_metrics(users, control, treatment, policy),
    )


def persist(result: AnalysisResult, con: duckdb.DuckDBPyConnection, reports_dir: Path) -> Path:
    """Write results to the `analysis` schema (for SQL citations) and to a JSON report."""
    metrics = pd.DataFrame([m.model_dump() for m in result.metrics])
    metrics.insert(0, "experiment_id", result.experiment_id)
    srm = pd.DataFrame([s.model_dump() for s in [result.srm, *result.srm_segments]])
    srm.insert(0, "experiment_id", result.experiment_id)
    balance = pd.DataFrame([b.model_dump() for b in result.balance])
    balance.insert(0, "experiment_id", result.experiment_id)
    start, end = pd.Timestamp(result.start_at), pd.Timestamp(result.end_at)
    run_config = pd.DataFrame(
        [
            {
                "experiment_id": result.experiment_id,
                "alpha": result.alpha,
                "ci_level": 1 - result.alpha,
                "power": result.power,
                "srm_p_value_threshold": result.srm_threshold,
                "experiment_days": (end - start).days,
                "pre_period_days": result.pre_period_days,
                "users_analyzed": result.users_analyzed,
            }
        ]
    )
    write_table(con, "analysis", "experiment_results", metrics)
    write_table(con, "analysis", "srm_checks", srm)
    write_table(con, "analysis", "balance_checks", balance)
    write_table(con, "analysis", "run_config", run_config)
    reports_dir.mkdir(parents=True, exist_ok=True)
    out = reports_dir / "stats_results.json"
    out.write_text(result.model_dump_json(indent=2) + "\n")
    return out


def summary_lines(result: AnalysisResult) -> list[str]:
    srm = result.srm
    lines = [
        f"experiment {result.experiment_id}: {result.users_analyzed:,} users analysed",
        f"SRM {'PASS' if srm.passed else 'FAIL'}: {srm.control_users:,} vs {srm.treatment_users:,}"
        f" (chi2={srm.chi2:.2f}, p={fmt.p_value(srm.p_value)})",
        f"{'metric':<28}{'est':<7}{'control':>12}{'treatment':>12}{'diff':>13}"
        f"{'95% CI':>28}{'p':>9}  status",
    ]
    for m in result.metrics:
        ci = f"[{fmt.diff(m.unit, m.abs_ci_low)}, {fmt.diff(m.unit, m.abs_ci_high)}]"
        status = m.guardrail_status or ("significant" if m.significant else "n.s.")
        lines.append(
            f"{m.metric:<28}{m.estimator:<7}{fmt.level(m.unit, m.control_value):>12}"
            f"{fmt.level(m.unit, m.treatment_value):>12}{fmt.diff(m.unit, m.abs_diff):>13}"
            f"{ci:>28}{fmt.p_value(m.p_value):>9}  {status}"
        )
    return lines


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Run the experiment statistics.")
    parser.parse_args(argv)
    settings = get_settings()
    policy = load_policy(settings.policy_path)
    with connect(settings.duckdb_path, read_only=False) as con:
        result = run_analysis(con, policy)
        out = persist(result, con, settings.reports_dir)
    for line in summary_lines(result):
        LOG.info(line)
    LOG.info("wrote %s and analysis.* tables", out)


if __name__ == "__main__":
    main()
