"""Statistical engine for the ETA-promise checkout experiment.

Reads the user-level fact `marts.fct_experiment_user_metrics` (the user is the randomisation
unit) and compares treatment with control:

* primary, checkout conversion: two-proportion z-test, 95% CIs on the absolute and relative
  lift, plus a CUPED estimate that uses pre-experiment order frequency to cut variance;
* secondary success metrics (net order value per user, completed orders per user, average order
  value, completed-order conversion): Welch / delta method, CUPED where it applies, and Holm's
  correction across the family so a secondary "win" is not a multiple-testing artefact;
* guardrails, cancellation rate / delivery time / late-delivery rate: ratio metrics whose
  unit of analysis (orders) differs from the unit of randomisation (users), so they use the
  delta method; a naive order-level test would understate the variance of clustered orders;
* health checks: sample ratio mismatch (chi-square, overall and per platform), pre-period
  covariate balance and the minimum detectable effect;
* reliability (src/reliability.py, src/sequential.py): always-valid sequential monitoring of
  the daily mart, a peeking simulation, bootstrap intervals, a pre-period placebo test, an
  outlier-capped re-test, power analysis, and the robustness table the decision policy reads.

Results are written to `reports/stats_results.json` and to the warehouse's `analysis` schema,
so the AI decision memo can back every number with a SQL query.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src import formatting as fmt
from src.config import get_settings
from src.decision_policy import DecisionPolicy, GuardrailStatus, classify_guardrail, load_policy
from src.estimators import (
    Comparison,
    CupedResult,
    SRMCheck,
    cuped,
    minimum_detectable_effect,
    ratio_delta_test,
    srm_test,
    standardized_mean_difference,
    two_proportion_ztest,
    welch_ttest,
)
from src.reliability import (
    BootstrapSpec,
    Reliability,
    SecondaryClaim,
    bootstrap_intervals,
    holm,
    placebo_checks,
    power_analysis,
    robustness_table,
    summarize_robustness,
    winsorized_cuped,
)
from src.sequential import monitor, simulate_peeking
from src.warehouse import connect, query_df, warehouse_run_id, write_table

__all__ = [
    "AnalysisResult",
    "Comparison",
    "MetricResult",
    "cuped",
    "minimum_detectable_effect",
    "ratio_delta_test",
    "run_analysis",
    "srm_test",
    "standardized_mean_difference",
    "two_proportion_ztest",
    "welch_ttest",
]

LOG = logging.getLogger("stats_engine")

Estimator = Literal["raw", "cuped"]
Role = Literal["primary", "secondary", "guardrail"]
Unit = Literal["rate", "usd", "mins", "count", "number"]

COVARIATE = "pre_experiment_orders_30d"
SMD_BALANCE_LIMIT = 0.1


# --------------------------------------------------------------------------- result models


class MetricResult(Comparison):
    metric: str
    label: str
    role: Role
    unit: Unit
    estimator: Estimator
    method: str
    significant: bool
    is_decision_estimator: bool = False
    variance_reduction: float | None = None
    cuped_theta: float | None = None
    mde_abs: float | None = None
    guardrail_tolerance: float | None = None
    guardrail_status: GuardrailStatus | None = None
    adjustment: str | None = None
    p_value_adjusted: float | None = None
    significant_adjusted: bool | None = None


class BalanceCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    covariate: str
    control_mean: float
    treatment_mean: float
    standardized_mean_difference: float
    balanced: bool


class AnalysisResult(BaseModel):
    run_id: str  # marts.mart_pipeline_run: the landed batch these numbers were computed from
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
    reliability: Reliability

    def get(self, metric: str, estimator: Estimator = "raw") -> MetricResult:
        for m in self.metrics:
            if m.metric == metric and m.estimator == estimator:
                return m
        raise KeyError(f"{metric}/{estimator}")

    @property
    def guardrails(self) -> list[MetricResult]:
        return [m for m in self.metrics if m.role == "guardrail"]

    @property
    def secondary(self) -> list[MetricResult]:
        """The secondary family at its decision estimator (CUPED where available)."""
        return [m for m in self.metrics if m.role == "secondary" and m.is_decision_estimator]


# --------------------------------------------------------------------------- metric catalog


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
        "orders_per_user", "Completed orders per user", "secondary", "number", "mean",
        column="orders_completed", cuped=True,
    ),
    MetricSpec(
        "avg_order_value", "Average order value", "secondary", "usd", "ratio",
        numerator="net_order_value", denominator="orders_completed",
    ),
    MetricSpec(
        "completed_conversion_rate", "Completed-order conversion", "secondary", "rate",
        "proportion", column="completed_flag", cuped=True,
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

BOOTSTRAP_SPECS: tuple[BootstrapSpec, ...] = tuple(
    spec
    for m in METRICS
    for spec in (
        BootstrapSpec(m.name, "raw", "ratio", num=m.numerator, den=m.denominator)
        if m.kind == "ratio"
        else BootstrapSpec(m.name, "raw", "mean", y=m.column),
        *([BootstrapSpec(m.name, "cuped", "mean", y=m.column)] if m.cuped else []),
    )
)


# --------------------------------------------------------------------------- analysis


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


def _decision_estimator(spec: MetricSpec, policy: DecisionPolicy) -> Estimator:
    if spec.role == "primary":
        return policy.primary_metric.estimator
    return "cuped" if spec.cuped and spec.role == "secondary" else "raw"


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
        decision = _decision_estimator(spec, policy)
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
                    is_decision_estimator=estimator == decision,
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
    return adjust_secondary_family(results, alpha)


def adjust_secondary_family(results: list[MetricResult], alpha: float) -> list[MetricResult]:
    """Holm's correction across the secondary metrics, at each one's decision estimator.

    The primary metric is pre-registered alone (a family of one); guardrails are left
    uncorrected on purpose, because a correction would make harm harder to detect.
    """
    family = [i for i, m in enumerate(results) if m.role == "secondary" and m.is_decision_estimator]
    adjusted = holm([results[i].p_value for i in family])
    out = list(results)
    for i, p_adj in zip(family, adjusted, strict=True):
        out[i] = results[i].model_copy(
            update={
                "adjustment": "holm",
                "p_value_adjusted": p_adj,
                "significant_adjusted": p_adj < alpha,
            }
        )
    return out


def assess_reliability(
    users: pd.DataFrame,
    daily: pd.DataFrame,
    metrics: list[MetricResult],
    control: str,
    treatment: str,
    policy: DecisionPolicy,
    experiment_days: int,
) -> Reliability:
    """Sequential monitoring, bootstrap, placebo, outliers, power and the robustness table."""
    alpha = policy.alpha
    by_key = {(m.metric, m.estimator): m for m in metrics}
    primary = policy.primary_metric
    decision = by_key[(primary.name, primary.estimator)]
    raw = by_key[(primary.name, "raw")]

    guardrails = {
        name: (g.tolerance, 1 if g.direction == "increase_is_bad" else -1)
        for name, g in policy.guardrails.items()
    }
    looks, sequential = monitor(
        daily, control, treatment, policy.sequential.mixing_sd, alpha, guardrails
    )
    c_days = daily[daily["variant"] == control].sort_values("day_index")
    t_days = daily[daily["variant"] == treatment].sort_values("day_index")
    peeking = simulate_peeking(
        c_days["users"].to_numpy(),
        t_days["users"].to_numpy(),
        float(c_days["conversion_rate"].iloc[-1]),
        policy.sequential.mixing_sd[primary.name],
        alpha,
        policy.sequential.peeking_simulations,
        policy.sequential.seed,
    )

    cfg = policy.reliability
    boot = bootstrap_intervals(
        users, control, treatment, BOOTSTRAP_SPECS, by_key, cfg.bootstrap_resamples, alpha, cfg.seed
    )
    placebo = placebo_checks(users, control, treatment, alpha)
    nov = "net_order_value_per_user"
    capped, cap = winsorized_cuped(
        users, control, treatment, "net_order_value", cfg.winsorize_quantile, alpha
    )
    c = users[users["variant"] == control]
    t = users[users["variant"] == treatment]
    spec = next(m for m in METRICS if m.name == primary.name)
    power = power_analysis(
        c[spec.column].to_numpy(float),
        c[COVARIATE].to_numpy(float),
        t[spec.column].to_numpy(float),
        t[COVARIATE].to_numpy(float),
        primary.name,
        primary.planned_effect,
        alpha,
        policy.power,
        experiment_days,
    )
    secondary = [
        SecondaryClaim(
            m.metric,
            m.estimator,
            m.abs_diff,
            m.abs_ci_low,
            m.abs_ci_high,
            m.p_value,
            float(m.p_value_adjusted),
        )
        for m in metrics
        if m.role == "secondary" and m.is_decision_estimator
    ]
    seq_primary = next(
        s for s in sequential if s.metric == primary.name and s.estimator == primary.estimator
    )
    rows = robustness_table(
        primary.name,
        decision,
        raw,
        alpha,
        boot,
        primary.estimator,
        placebo,
        seq_primary,
        (nov, by_key[(nov, "cuped")], capped),
        secondary,
        cfg.ship_requires,
    )
    robust, failed = summarize_robustness(rows)
    return Reliability(
        sequential_looks=looks,
        sequential=sequential,
        peeking=peeking,
        bootstrap=boot,
        placebo=placebo,
        winsorize_cap=cap,
        robustness=rows,
        power=power,
        required_checks=list(cfg.ship_requires),
        robust=robust,
        failed_checks=failed,
    )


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
    start, end = pd.Timestamp(control_row["start_at"]), pd.Timestamp(control_row["end_at"])

    # A table has no row order, and the bootstrap resamples users by position: without the
    # ORDER BY, each rebuild of the warehouse hands the same seed a different set of users.
    users = query_df(
        con,
        """
        select * from marts.fct_experiment_user_metrics
        where experiment_id = ?
        order by user_id
        """,
        [experiment_id],
    )
    daily = query_df(
        con,
        """
        select * from marts.mart_experiment_daily
        where experiment_id = ?
        order by day_index, variant
        """,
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
    metrics = analyze_metrics(users, control, treatment, policy)
    reliability = assess_reliability(
        users, daily, metrics, control, treatment, policy, (end - start).days
    )

    return AnalysisResult(
        run_id=warehouse_run_id(con),
        experiment_id=experiment_id,
        experiment_name=str(control_row["experiment_name"]),
        control=control,
        treatment=treatment,
        start_at=start.isoformat(),
        end_at=end.isoformat(),
        pre_period_days=int(control_row["pre_period_days"]),
        alpha=policy.alpha,
        power=policy.power,
        srm_threshold=threshold,
        users_analyzed=len(users),
        srm=overall,
        srm_segments=segments,
        balance=balance,
        metrics=metrics,
        reliability=reliability,
    )


# --------------------------------------------------------------------------- persistence


def _frame(rows: list[BaseModel], experiment_id: str) -> pd.DataFrame:
    frame = pd.DataFrame([r.model_dump() for r in rows])
    frame.insert(0, "experiment_id", experiment_id)
    return frame


def persist(
    result: AnalysisResult,
    con: duckdb.DuckDBPyConnection,
    reports_dir: Path,
    policy: DecisionPolicy,
) -> Path:
    """Write results to the `analysis` schema (for SQL citations) and to a JSON report."""
    exp = result.experiment_id
    rel = result.reliability
    start, end = pd.Timestamp(result.start_at), pd.Timestamp(result.end_at)
    run_config = pd.DataFrame(
        [
            {
                "experiment_id": exp,
                "run_id": result.run_id,
                "alpha": result.alpha,
                "ci_level": 1 - result.alpha,
                "power": result.power,
                "srm_p_value_threshold": result.srm_threshold,
                "experiment_days": (end - start).days,
                "pre_period_days": result.pre_period_days,
                "users_analyzed": result.users_analyzed,
                "planned_effect": policy.primary_metric.planned_effect,
                "bootstrap_resamples": policy.reliability.bootstrap_resamples,
                "winsorize_quantile": policy.reliability.winsorize_quantile,
                "winsorize_cap": rel.winsorize_cap,
                "secondary_metrics": len(result.secondary),
                "secondary_significant_raw": sum(m.significant for m in result.secondary),
                "secondary_significant_holm": sum(
                    bool(m.significant_adjusted) for m in result.secondary
                ),
                "robust": rel.robust,
            }
        ]
    )
    power = rel.power
    power_summary = pd.DataFrame(
        [
            {
                "experiment_id": exp,
                **power.model_dump(exclude={"curve", "sample_size"}),
            }
        ]
    )
    tables = {
        "experiment_results": _frame(result.metrics, exp),
        "srm_checks": _frame([result.srm, *result.srm_segments], exp),
        "balance_checks": _frame(result.balance, exp),
        "run_config": run_config,
        "sequential_looks": _frame(rel.sequential_looks, exp),
        "sequential_summary": _frame(rel.sequential, exp),
        "peeking_simulation": _frame([rel.peeking], exp),
        "bootstrap_intervals": _frame(rel.bootstrap, exp),
        "placebo_checks": _frame(rel.placebo, exp),
        "robustness_checks": _frame(rel.robustness, exp),
        "power_summary": power_summary,
        "power_curve": _frame(power.curve, exp),
        "sample_size": _frame(power.sample_size, exp),
    }
    for name, frame in tables.items():
        write_table(con, "analysis", name, frame)
    reports_dir.mkdir(parents=True, exist_ok=True)
    out = reports_dir / "stats_results.json"
    out.write_text(result.model_dump_json(indent=2) + "\n")
    return out


def summary_lines(result: AnalysisResult) -> list[str]:
    srm = result.srm
    rel = result.reliability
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
        if m.p_value_adjusted is not None:
            status += f" (Holm p={fmt.p_value(m.p_value_adjusted)})"
        lines.append(
            f"{m.metric:<28}{m.estimator:<7}{fmt.level(m.unit, m.control_value):>12}"
            f"{fmt.level(m.unit, m.treatment_value):>12}{fmt.diff(m.unit, m.abs_diff):>13}"
            f"{ci:>28}{fmt.p_value(m.p_value):>9}  {status}"
        )
    peek = rel.peeking
    lines.append(
        f"peeking ({peek.simulations:,} A/A sims, {peek.looks} daily looks): naive FPR "
        f"{fmt.rate(peek.naive_peeking_fpr)}, always-valid FPR {fmt.rate(peek.always_valid_fpr)}"
    )
    for s in rel.sequential:
        lines.append(
            f"sequential {s.metric}/{s.estimator}: always-valid p={fmt.p_value(s.final_always_valid_p_value)}"
            f", first significant day {s.first_always_valid_significant_day}"
            + (
                f", first breach day {s.first_always_valid_breach_day}"
                if s.role == "guardrail"
                else ""
            )
        )
    verdict = "ROBUST" if rel.robust else f"NOT ROBUST (failed: {', '.join(rel.failed_checks)})"
    lines.append(f"robustness: {verdict}")
    for r in rel.robustness:
        mark = "ok " if r.agrees else "XX "
        lines.append(f"  {mark}{r.check_name:<17}{r.metric:<28}{'required' if r.required else ''}")
    return lines


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Run the experiment statistics.")
    parser.parse_args(argv)
    settings = get_settings()
    policy = load_policy(settings.policy_path)
    with connect(settings.duckdb_path, read_only=False) as con:
        result = run_analysis(con, policy)
        out = persist(result, con, settings.reports_dir, policy)
    for line in summary_lines(result):
        LOG.info(line)
    LOG.info("wrote %s and analysis.* tables", out)


if __name__ == "__main__":
    main()
