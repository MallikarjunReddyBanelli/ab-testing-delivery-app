"""AI decision agent: verified warehouse numbers in, a grounded ship / iterate / rollback memo out.

1. Evidence pack: every number the memo may use is read from the warehouse by a SQL query that
   is stored next to it, so each one is reproducible.
2. Policy verdict: pre-registered hard rules (src/decision_policy.py) decide which decisions are
   allowed. The model chooses among them; it cannot override them.
3. Generation: Anthropic, OpenAI, Ollama or the deterministic offline writer returns a
   `DecisionMemo` through schema-enforced structured output.
4. Validation, independent of the model:
   * schema limits (lengths, counts);
   * policy: the decision is allowed (never "ship" on a failed SRM check or a guardrail breach);
   * citations: each cited SQL matches the evidence pack and is re-executed on a read-only
     connection with external file access disabled; the result must equal the cited value;
   * grounding: every number in the prose must match a fact at the precision written;
   * coverage: every non-passing guardrail and a failed SRM check must be reported with the
     status the statistics engine computed.
5. One repair round with the violations fed back; if the memo still fails, the deterministic
   offline memo is used and the fallback is recorded.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Literal

import duckdb
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

from src.config import REPO_ROOT, get_settings
from src.decision_policy import DecisionPolicy, PolicyVerdict, evaluate_policy, load_policy
from src.grounding import (
    Grounding,
    citation_connection,
    citation_issues,
    execute_fact_sql,
    make_fact,
    sql_literal,
)
from src.investigator import METRIC_UNITS, InvestigationRun, RootCause, load_run
from src.llm_providers import (
    LLMProvider,
    OfflineProvider,
    ProviderUnavailable,
    get_provider,
)
from src.memo_schema import DecisionMemo, EvidencePack, Fact, ReadoutRequest
from src.stats_engine import AnalysisResult
from src.warehouse import require_same_run, write_table

LOG = logging.getLogger("ai_readout")

MAX_HEADLINE_CHARS = 160
MAX_SUMMARY_CHARS = 1_200
MAX_RELIABILITY_CHARS = 900
MAX_INVESTIGATION_CHARS = 700
MIN_CITATIONS = 3
MAX_NEXT_STEPS = 4
DIFF_UNIT = {
    "rate": "pp",
    "usd": "usd_diff",
    "mins": "mins_diff",
    "count": "number",
    "number": "number",
}
LEVEL_UNIT = {"rate": "rate", "usd": "usd", "mins": "mins", "count": "count", "number": "number"}
QUALITY_CHECKS = (
    "late_arriving_courier_events",
    "duplicate_exposure_events",
    "crossover_users",
    "pre_history_leakage_rows",
)

SYSTEM_PROMPT = """\
You are the experimentation lead at a food and parcel delivery company. Write the decision memo
for one A/B test, for an executive audience, in plain language.

Hard rules (a validator enforces every one of them; violations are rejected):
1. Use only the evidence pack. Every number you write must be copied from a fact's `display`
   (you may drop its +/- sign). Never compute, round or invent a number, and never use outside
   knowledge. Write small counts in words ("three guardrails"). Do not number list items.
2. `decision` must be one of `policy.allowed`. The policy comes from pre-registered rules run in
   code; it outranks your judgement. If you disagree, say so in `next_steps`, not in `decision`.
3. Cite at least three facts. Copy each cited fact's `fact_id`, `value` and `sql` exactly.
4. Add one `guardrail_risks` entry per guardrail and one for `sample_ratio_mismatch`, each with
   the status given in `statuses`.
5. Headline under 160 characters; executive summary under 1,200 characters; one to four next
   steps. Lead with the decision and the reason for it.
6. `reliability_notes` (under 900 characters) says whether the result can be trusted, using the
   reliability facts: the bootstrap interval, the pre-period placebo, the always-valid
   (sequential) test, the peeking false-positive rates, Holm's correction or power.
7. `investigation_summary` (under 700 characters) reports what the automated investigation
   found. Name every root cause listed under `investigation.root_causes` in plain words and cite
   at least one `investigation.*` fact; if there is none, say the shift is broad-based.
"""


class ValidationIssue(BaseModel):
    model_config = ConfigDict(frozen=True)

    check: Literal["schema", "policy", "citation", "grounding", "coverage"]
    detail: str


class AttemptLog(BaseModel):
    attempt: int
    provider: str
    model: str
    ok: bool
    error: str | None = None
    issues: list[ValidationIssue] = []


class Readout(BaseModel):
    run_id: str  # the batch of the statistics this memo is written from
    experiment_id: str
    decision: Literal["ship", "iterate", "rollback"]
    memo: DecisionMemo
    root_causes: list[RootCause] = []
    provider: str
    model: str
    fallback_used: bool
    fallback_reason: str | None = None
    attempts: list[AttemptLog]
    policy: PolicyVerdict
    checks_passed: list[str]
    evidence: EvidencePack


# --------------------------------------------------------------------------- evidence


def first_root_causes(investigation: InvestigationRun | None) -> list[RootCause]:
    """One root cause per trigger (the investigation's first), as the memo reports them."""
    if investigation is None:
        return []
    return list({c.trigger: c for c in reversed(investigation.root_causes)}.values())[::-1]


def root_cause_keywords(cause: RootCause) -> list[str]:
    """Words a memo must contain to name a root cause: 'food:dinner_peak' -> food, dinner peak."""
    return [part.replace("_", " ").lower() for part in cause.segment.split(":")]


def build_evidence(
    con: duckdb.DuckDBPyConnection,
    stats: AnalysisResult,
    investigation: InvestigationRun | None = None,
) -> EvidencePack:
    exp = sql_literal(stats.experiment_id)
    facts: list[Fact] = []

    def add(fact_id: str, label: str, unit: str, sql: str) -> None:
        facts.append(make_fact(con, fact_id, label, unit, sql))

    cfg = f"from analysis.run_config where experiment_id = {exp}"
    add("experiment.duration_days", "Experiment duration", "days", f"select experiment_days {cfg}")
    add(
        "experiment.pre_period_days",
        "CUPED pre-period length",
        "days",
        f"select pre_period_days {cfg}",
    )
    add(
        "experiment.users_analyzed",
        "Users analysed (crossovers excluded)",
        "count",
        f"select users_analyzed {cfg}",
    )
    add("policy.alpha", "Significance level", "number", f"select alpha {cfg}")
    add("policy.ci_level", "Confidence level", "share", f"select ci_level {cfg}")
    add(
        "policy.power",
        "Power used for the minimum detectable effect",
        "share",
        f"select power {cfg}",
    )
    add(
        "policy.srm_p_value_threshold",
        "SRM failure threshold (p-value)",
        "number",
        f"select srm_p_value_threshold {cfg}",
    )

    summary_metrics = {m.metric: m for m in stats.metrics if m.estimator == "raw"}
    for variant in (stats.control, stats.treatment):
        src = f"from marts.mart_experiment_summary where experiment_id = {exp} and variant = {sql_literal(variant)}"
        add(f"{variant}.users", f"Users in {variant}", "count", f"select users {src}")
        for metric, m in summary_metrics.items():
            add(
                f"{variant}.{metric}",
                f"{m.label}, {variant}",
                LEVEL_UNIT[m.unit],
                f"select {metric} {src}",
            )

    srm = f"from analysis.srm_checks where experiment_id = {exp} and scope = 'overall'"
    add(
        "srm.p_value",
        "Sample ratio mismatch chi-square p-value",
        "p_value",
        f"select p_value {srm}",
    )
    add("srm.chi2", "Sample ratio mismatch chi-square statistic", "number", f"select chi2 {srm}")
    add(
        "srm.observed_treatment_share",
        "Observed treatment share of users",
        "share",
        f"select observed_treatment_share {srm}",
    )
    add(
        "srm.expected_treatment_share",
        "Configured treatment share",
        "share",
        f"select expected_treatment_share {srm}",
    )
    for seg in stats.srm_segments:
        src = (
            f"from analysis.srm_checks where experiment_id = {exp} "
            f"and scope = {sql_literal(seg.scope)} and segment = {sql_literal(seg.segment)}"
        )
        base = f"srm.{seg.scope}.{seg.segment}"
        add(f"{base}.p_value", f"SRM p-value on {seg.segment}", "p_value", f"select p_value {src}")
        add(
            f"{base}.observed_treatment_share",
            f"Treatment share on {seg.segment}",
            "share",
            f"select observed_treatment_share {src}",
        )

    for m in stats.metrics:
        src = (
            f"from analysis.experiment_results where experiment_id = {exp} "
            f"and metric = {sql_literal(m.metric)} and estimator = {sql_literal(m.estimator)}"
        )
        base = f"{m.metric}.{m.estimator}"
        name = f"{m.label} ({'CUPED' if m.estimator == 'cuped' else 'raw'})"
        unit = DIFF_UNIT[m.unit]
        add(f"{base}.abs_diff", f"{name}, treatment minus control", unit, f"select abs_diff {src}")
        add(f"{base}.abs_ci_low", f"{name}, 95% CI lower bound", unit, f"select abs_ci_low {src}")
        add(f"{base}.abs_ci_high", f"{name}, 95% CI upper bound", unit, f"select abs_ci_high {src}")
        add(f"{base}.rel_lift", f"{name}, relative change", "pct", f"select rel_lift {src}")
        add(f"{base}.p_value", f"{name}, p-value", "p_value", f"select p_value {src}")
        if m.mde_abs is not None:
            add(
                f"{base}.mde_abs",
                f"{name}, minimum detectable effect",
                unit,
                f"select mde_abs {src}",
            )
        if m.variance_reduction is not None:
            add(
                f"{base}.variance_reduction",
                f"{name}, variance reduction from CUPED",
                "share",
                f"select variance_reduction {src}",
            )
        if m.guardrail_tolerance is not None and m.estimator == "raw":
            add(
                f"{m.metric}.tolerance",
                f"{m.label}, guardrail tolerance",
                unit,
                f"select guardrail_tolerance {src}",
            )
        if m.p_value_adjusted is not None:
            add(
                f"{base}.p_value_adjusted",
                f"{name}, p-value after Holm's correction across the secondary metrics",
                "p_value",
                f"select p_value_adjusted {src}",
            )

    add_reliability_facts(add, stats, exp)
    if investigation is not None and investigation.results:
        add_investigation_facts(add, investigation)

    for check in QUALITY_CHECKS:
        add(
            f"quality.{check}",
            f"Data quality: {check.replace('_', ' ')}",
            "count",
            f"select affected_rows from marts.mart_data_quality_audit where check_name = {sql_literal(check)}",
        )

    hypothesis = con.execute(
        f"select hypothesis from marts.dim_experiment_variants where experiment_id = {exp} limit 1"
    ).fetchall()[0][0]
    return EvidencePack(
        experiment_id=stats.experiment_id,
        experiment_name=stats.experiment_name,
        hypothesis=str(hypothesis),
        control=stats.control,
        treatment=stats.treatment,
        start_date=stats.start_at[:10],
        end_date=stats.end_at[:10],
        facts=facts,
    )  # fmt: skip


def add_reliability_facts(add, stats: AnalysisResult, exp: str) -> None:
    """Facts from the reliability analysis: sequential tests, peeking, bootstrap, placebo, power."""
    rel = stats.reliability
    cfg = f"from analysis.run_config where experiment_id = {exp}"
    primary = next(m for m in stats.metrics if m.role == "primary" and m.is_decision_estimator)
    add(
        "policy.planned_effect",
        "Lift the test was designed to detect",
        "pp",
        f"select planned_effect {cfg}",
    )
    add(
        "secondary.metrics",
        "Secondary success metrics tested",
        "count",
        f"select secondary_metrics {cfg}",
    )
    add(
        "secondary.significant_raw",
        "Secondary metrics significant before correction",
        "count",
        f"select secondary_significant_raw {cfg}",
    )
    add(
        "secondary.significant_holm",
        "Secondary metrics significant after Holm's correction",
        "count",
        f"select secondary_significant_holm {cfg}",
    )

    for s in rel.sequential:
        src = (
            f"from analysis.sequential_summary where experiment_id = {exp} "
            f"and metric = {sql_literal(s.metric)} and estimator = {sql_literal(s.estimator)}"
        )
        base = f"sequential.{s.metric}.{s.estimator}"
        label = next(m.label for m in stats.metrics if m.metric == s.metric)
        unit = DIFF_UNIT[next(m.unit for m in stats.metrics if m.metric == s.metric)]
        add(
            f"{base}.always_valid_p_value",
            f"{label}, always-valid (mSPRT) p-value at the final look",
            "p_value",
            f"select final_always_valid_p_value {src}",
        )
        add(
            f"{base}.cs_low",
            f"{label}, always-valid 95% interval, lower bound",
            unit,
            f"select final_cs_low {src}",
        )
        add(
            f"{base}.cs_high",
            f"{label}, always-valid 95% interval, upper bound",
            unit,
            f"select final_cs_high {src}",
        )
        days = (
            ("first_always_valid_significant_day", "first day the always-valid test rejects"),
            ("first_naive_significant_day", "first day a naive daily z-test rejects"),
            ("first_always_valid_breach_day", "first day the always-valid test shows a breach"),
        )
        for column, text in days:
            if getattr(s, column) is not None:
                add(f"{base}.{column}", f"{label}, {text}", "days", f"select {column} {src}")

    peek = f"from analysis.peeking_simulation where experiment_id = {exp}"
    add(
        "peeking.simulations",
        "A/A simulations of daily peeking",
        "count",
        f"select simulations {peek}",
    )
    add("peeking.looks", "Daily looks per simulated experiment", "count", f"select looks {peek}")
    add(
        "peeking.naive_fpr",
        "False-positive rate of a naive z-test checked every day",
        "rate",
        f"select naive_peeking_fpr {peek}",
    )
    add(
        "peeking.always_valid_fpr",
        "False-positive rate of the always-valid test checked every day",
        "rate",
        f"select always_valid_fpr {peek}",
    )
    add(
        "peeking.fixed_horizon_fpr",
        "False-positive rate of a single test at the planned end",
        "rate",
        f"select fixed_horizon_fpr {peek}",
    )

    boot = (
        f"from analysis.bootstrap_intervals where experiment_id = {exp} "
        f"and metric = {sql_literal(primary.metric)} and estimator = {sql_literal(primary.estimator)}"
    )
    unit = DIFF_UNIT[primary.unit]
    add(
        "bootstrap.primary.ci_low",
        f"{primary.label}, bootstrap 95% interval, lower bound",
        unit,
        f"select bootstrap_ci_low {boot}",
    )
    add(
        "bootstrap.primary.ci_high",
        f"{primary.label}, bootstrap 95% interval, upper bound",
        unit,
        f"select bootstrap_ci_high {boot}",
    )

    for check in rel.placebo:
        src = f"from analysis.placebo_checks where experiment_id = {exp} and metric = {sql_literal(check.metric)}"
        unit = "pp" if check.metric == "pre_period_conversion" else "usd_diff"
        add(
            f"placebo.{check.metric}.abs_diff",
            f"Placebo: {check.label}, treatment minus control",
            unit,
            f"select abs_diff {src}",
        )
        add(
            f"placebo.{check.metric}.p_value_adjusted",
            f"Placebo: {check.label}, Holm-adjusted p-value",
            "p_value",
            f"select p_value_adjusted {src}",
        )

    wins = (
        f"from analysis.robustness_checks where experiment_id = {exp} and check_name = 'winsorized'"
    )
    add(
        "winsorized.net_order_value_per_user.abs_diff",
        "Net order value per user with outliers capped, treatment minus control",
        "usd_diff",
        f"select estimate {wins}",
    )
    add(
        "winsorized.net_order_value_per_user.p_value",
        "Net order value per user with outliers capped, p-value",
        "p_value",
        f"select p_value {wins}",
    )

    power = f"from analysis.power_summary where experiment_id = {exp}"
    add(
        "power.cuped.power_at_planned_effect",
        "Power to detect the planned lift (CUPED)",
        "share",
        f"select power_at_planned_effect_cuped {power}",
    )
    add(
        "power.raw.power_at_planned_effect",
        "Power to detect the planned lift (raw)",
        "share",
        f"select power_at_planned_effect_raw {power}",
    )
    add(
        "power.cuped.users_per_arm",
        "Users per arm to detect the planned lift (CUPED)",
        "count",
        f"select users_per_arm_planned_effect_cuped {power}",
    )
    add(
        "power.raw.users_per_arm",
        "Users per arm to detect the planned lift (raw)",
        "count",
        f"select users_per_arm_planned_effect_raw {power}",
    )
    add(
        "power.cuped.days_needed",
        "Days of traffic to detect the planned lift (CUPED)",
        "days",
        f"select days_planned_effect_cuped {power}",
    )


def add_investigation_facts(add, investigation: InvestigationRun) -> None:
    """The root causes the investigation found, read from investigation.* by their own SQL."""
    add("investigation.tool_calls", "Tool calls the automated investigation ran", "count",
        "select count(*) from investigation.tool_calls")  # fmt: skip
    for cause in first_root_causes(investigation):
        base = f"investigation.{cause.trigger}"
        key = f"call_id = {sql_literal(cause.call_id)} and segment = {sql_literal(cause.segment)}"
        if cause.kind == "srm":
            src = f"from investigation.srm_segments where {key}"
            add(
                f"{base}.treatment_share",
                f"Treatment share among {cause.label}",
                "share",
                f"select treatment_share {src}",
            )
            add(
                f"{base}.q_value",
                f"Sample ratio check, {cause.label}: BH-adjusted p-value",
                "p_value",
                f"select q_value {src}",
            )
            add(
                f"{base}.complement_p_value",
                f"Sample ratio check outside {cause.label}",
                "p_value",
                f"select complement_p_value {src}",
            )
            continue
        src = f"from investigation.segment_effects where {key} and metric = {sql_literal(cause.metric)}"
        unit = METRIC_UNITS[cause.metric][1]
        name = f"{cause.metric.replace('_', ' ')} among {cause.label}"
        add(f"{base}.abs_diff", f"{name}, treatment minus control", unit, f"select abs_diff {src}")
        add(f"{base}.ci_low", f"{name}, 95% CI lower bound", unit, f"select ci_low {src}")
        add(f"{base}.ci_high", f"{name}, 95% CI upper bound", unit, f"select ci_high {src}")
        add(f"{base}.q_value", f"{name}, BH-adjusted p-value", "p_value", f"select q_value {src}")
        add(f"{base}.complement_abs_diff",
            f"{cause.metric.replace('_', ' ')} outside {cause.label}, treatment minus control",
            unit, f"select complement_abs_diff {src}")  # fmt: skip


def expected_statuses(stats: AnalysisResult) -> dict[str, str]:
    statuses = {g.metric: str(g.guardrail_status) for g in stats.guardrails}
    statuses["sample_ratio_mismatch"] = "pass" if stats.srm.passed else "fail"
    return statuses


def render_user_prompt(
    evidence: EvidencePack,
    verdict: PolicyVerdict,
    stats: AnalysisResult,
    investigation: InvestigationRun | None = None,
) -> str:
    payload = {
        "experiment": {
            "id": evidence.experiment_id,
            "name": evidence.experiment_name,
            "hypothesis": evidence.hypothesis,
            "control": evidence.control,
            "treatment": evidence.treatment,
            "window": f"{evidence.start_date} (inclusive) to {evidence.end_date} (exclusive)",
        },
        "policy": {
            "allowed": verdict.allowed,
            "recommended": verdict.recommended,
            "blocked": verdict.blocked,
            "rule": verdict.rule,
            "reasons": verdict.reasons,
        },
        "statuses": expected_statuses(stats),
        "investigation": {
            "ran": bool(investigation and investigation.results),
            "triggers": [t.name for t in investigation.triggers] if investigation else [],
            "root_causes": [
                {"trigger": c.trigger, "dimension": c.dimension, "segment": c.segment,
                 "in_words": c.label}
                for c in first_root_causes(investigation)
            ],
            "report_summary": investigation.report.summary
            if investigation and investigation.report
            else None,
        },
        "facts": [
            {"fact_id": f.fact_id, "label": f.label, "display": f.display, "value": f.value, "sql": f.sql}
            for f in evidence.facts
        ],
    }  # fmt: skip
    return (
        "Write the decision memo for this experiment. The evidence pack is below as JSON.\n\n"
        + json.dumps(payload, indent=1)
    )


# --------------------------------------------------------------------------- validation


class MemoValidator:
    """Checks a memo against the evidence, the policy and the warehouse. Model-agnostic."""

    def __init__(
        self,
        evidence: EvidencePack,
        verdict: PolicyVerdict,
        stats: AnalysisResult,
        con: duckdb.DuckDBPyConnection,
        investigation: InvestigationRun | None = None,
    ):
        self.evidence = evidence
        self.verdict = verdict
        self.statuses = expected_statuses(stats)
        self.con = con
        self.root_causes = first_root_causes(investigation)
        self.allowed_dates = {evidence.start_date, evidence.end_date}
        literals = investigation.segments if investigation else set()
        self.grounding = Grounding(evidence.facts, self.allowed_dates, literals)

    def number_is_grounded(self, token: str) -> bool:
        return self.grounding.number_is_grounded(token)

    def ungrounded_numbers(self, text: str) -> list[str]:
        return self.grounding.ungrounded_numbers(text)

    def validate(self, memo: DecisionMemo) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []

        def issue(check: str, detail: str) -> None:
            issues.append(ValidationIssue(check=check, detail=detail))

        # schema limits
        if len(memo.headline) > MAX_HEADLINE_CHARS:
            issue(
                "schema", f"headline is {len(memo.headline)} characters (max {MAX_HEADLINE_CHARS})"
            )
        if len(memo.reliability_notes) > MAX_RELIABILITY_CHARS:
            issue(
                "schema",
                f"reliability_notes is {len(memo.reliability_notes)} characters "
                f"(max {MAX_RELIABILITY_CHARS})",
            )
        if len(memo.investigation_summary) > MAX_INVESTIGATION_CHARS:
            issue(
                "schema",
                f"investigation_summary is {len(memo.investigation_summary)} characters "
                f"(max {MAX_INVESTIGATION_CHARS})",
            )
        if len(memo.executive_summary) > MAX_SUMMARY_CHARS:
            issue(
                "schema",
                f"executive_summary is {len(memo.executive_summary)} characters (max {MAX_SUMMARY_CHARS})",
            )
        if not 1 <= len(memo.next_steps) <= MAX_NEXT_STEPS:
            issue(
                "schema",
                f"next_steps has {len(memo.next_steps)} items (allowed 1-{MAX_NEXT_STEPS})",
            )
        if len(memo.citations) < MIN_CITATIONS:
            issue("schema", f"only {len(memo.citations)} citations (min {MIN_CITATIONS})")

        # policy: the hard rules
        if memo.decision not in self.verdict.allowed:
            issue(
                "policy",
                f"decision '{memo.decision}' is not allowed by rule '{self.verdict.rule}'; "
                f"allowed: {self.verdict.allowed}",
            )

        # citations: SQL-backed and reproducible
        facts = {f.fact_id: f for f in self.evidence.facts}
        for check, detail in citation_issues(memo.citations, facts, self.con):
            issue(check, detail)
        if not any(c.fact_id.startswith(f"{self.verdict.primary_metric}.") for c in memo.citations):
            issue("citation", f"no citation for the primary metric '{self.verdict.primary_metric}'")

        # grounding: no number without a fact behind it
        texts = {
            "headline": memo.headline,
            "executive_summary": memo.executive_summary,
            "reliability_notes": memo.reliability_notes,
            "investigation_summary": memo.investigation_summary,
            **{f"guardrail_risks[{i}]": r.explanation for i, r in enumerate(memo.guardrail_risks)},
            **{f"next_steps[{i}]": s for i, s in enumerate(memo.next_steps)},
            **{f"citations[{i}].claim": c.claim for i, c in enumerate(memo.citations)},
        }
        for where, text in texts.items():
            for token in self.ungrounded_numbers(text):
                issue("grounding", f"{where} contains '{token}', which matches no fact")

        # coverage: every risk reported, with the computed status
        reported = {r.metric: r.status for r in memo.guardrail_risks}
        for metric, status in self.statuses.items():
            if metric in reported and reported[metric] != status:
                issue("coverage", f"{metric} is reported as '{reported[metric]}' but is '{status}'")
            elif metric not in reported and status in {"warn", "breach", "fail"}:
                issue(
                    "coverage",
                    f"{metric} has status '{status}' but is missing from guardrail_risks",
                )

        # coverage: every root cause the investigation found is named and backed by a fact
        text = memo.investigation_summary.lower()
        for cause in self.root_causes:
            missing = [w for w in root_cause_keywords(cause) if w not in text]
            if missing:
                issue(
                    "coverage",
                    f"investigation_summary does not name the root cause for {cause.trigger} "
                    f"({cause.label}); missing: {', '.join(missing)}",
                )
        if self.root_causes and not any(
            c.fact_id.startswith("investigation.") for c in memo.citations
        ):
            issue(
                "coverage",
                "the investigation found a root cause but no investigation fact is cited",
            )
        return issues

    def _execute(self, sql: str) -> float | None:
        return execute_fact_sql(self.con, sql)


CHECKS = (
    "schema: lengths and counts within limits",
    "policy: decision is allowed by the pre-registered rules",
    "citations: every cited SQL re-executed read-only and reproduced its value",
    "grounding: every number in the memo matches a SQL-backed fact",
    "coverage: every non-passing guardrail, the SRM check and every investigated root cause reported",
)


# --------------------------------------------------------------------------- orchestration


def generate_readout(
    stats: AnalysisResult,
    policy: DecisionPolicy,
    provider: LLMProvider,
    db_path: Path,
    max_attempts: int = 2,
    unavailable_reason: str | None = None,
    investigation: InvestigationRun | None = None,
) -> Readout:
    verdict = evaluate_policy(stats, policy)
    with citation_connection(db_path) as con:
        require_same_run(con, "stats_results.json", stats.run_id)
        if investigation is not None:
            require_same_run(con, "investigation.json", investigation.run_id)
        evidence = build_evidence(con, stats, investigation)
        request = ReadoutRequest(
            system=SYSTEM_PROMPT,
            user=render_user_prompt(evidence, verdict, stats, investigation),
            evidence=evidence,
            verdict=verdict,
            stats=stats,
            investigation=investigation,
        )
        validator = MemoValidator(evidence, verdict, stats, con, investigation)
        attempts: list[AttemptLog] = []
        current = request
        for attempt in range(1, max_attempts + 1):
            memo, error, issues = None, None, []
            try:
                memo = provider.generate(current)
            except Exception as exc:  # any provider failure is recoverable: we fall back
                error = f"{type(exc).__name__}: {exc}"[:800]
            if memo is not None:
                issues = validator.validate(memo)
            attempts.append(
                AttemptLog(
                    attempt=attempt,
                    provider=provider.name,
                    model=provider.model,
                    ok=memo is not None and not issues,
                    error=error,
                    issues=issues,
                )
            )
            if memo is not None and not issues:
                return Readout(
                    run_id=stats.run_id,
                    experiment_id=stats.experiment_id,
                    decision=memo.decision,
                    memo=memo,
                    root_causes=first_root_causes(investigation),
                    provider=provider.name,
                    model=provider.model,
                    fallback_used=unavailable_reason is not None,
                    fallback_reason=unavailable_reason,
                    attempts=attempts,
                    policy=verdict,
                    checks_passed=list(CHECKS),
                    evidence=evidence,
                )
            if provider.name == "offline":
                raise RuntimeError(f"the offline memo failed validation: {issues or error}")
            current = request.with_repair([i.detail for i in issues] or [error or "unknown error"])

        offline = OfflineProvider()
        memo = offline.generate(request)
        fallback_issues = validator.validate(memo)
        if fallback_issues:
            raise RuntimeError(f"the offline memo failed validation: {fallback_issues}")
        LOG.warning(
            "%s failed validation %d times; using the offline memo", provider.name, max_attempts
        )
        return Readout(
            run_id=stats.run_id,
            experiment_id=stats.experiment_id,
            decision=memo.decision,
            memo=memo,
            root_causes=first_root_causes(investigation),
            provider=offline.name,
            model=offline.model,
            fallback_used=True,
            fallback_reason=f"{provider.name} did not produce a valid memo in {max_attempts} attempts",
            attempts=attempts,
            policy=verdict,
            checks_passed=list(CHECKS),
            evidence=evidence,
        )


def render_markdown(readout: Readout) -> str:
    memo, ev = readout.memo, readout.evidence
    by_id = {f.fact_id: f for f in ev.facts}
    writer = f"`{readout.provider}` ({readout.model})"
    if readout.fallback_used:
        writer += f", fallback: {readout.fallback_reason}"
    lines = [
        f"# Decision memo: {ev.experiment_name}",
        "",
        f"**Decision: {memo.decision.upper()}** · confidence: {memo.confidence} · written by {writer}",
        "",
        f"> {memo.headline}",
        "",
        "## Executive summary",
        "",
        memo.executive_summary,
        "",
        "## Statistical reliability",
        "",
        memo.reliability_notes,
        "",
        "## Investigation",
        "",
        memo.investigation_summary,
        "",
        "## Guardrails and health checks",
        "",
        "| Check | Status | Severity | Detail |",
        "|---|---|---|---|",
        *[
            f"| `{r.metric}` | **{r.status}** | {r.severity} | {r.explanation} |"
            for r in memo.guardrail_risks
        ],
        "",
        "## Next steps",
        "",
        *[f"{i}. {step}" for i, step in enumerate(memo.next_steps, start=1)],
        "",
        "## Evidence (every number is reproducible with its SQL)",
        "",
        "| Claim | Value | SQL |",
        "|---|---|---|",
        *[
            f"| {c.claim} | {by_id[c.fact_id].display} | `{c.sql}` |"
            for c in memo.citations
            if c.fact_id in by_id
        ],
        "",
        "## Policy and validation",
        "",
        f"- Rule fired: `{readout.policy.rule}`; allowed decisions: "
        + ", ".join(f"`{d}`" for d in readout.policy.allowed),
        "- Robustness checks required to ship: "
        + (
            "all agree"
            if not readout.policy.robustness_failures
            else "failed: " + ", ".join(f"`{c}`" for c in readout.policy.robustness_failures)
        ),
        *[f"- {reason}" for reason in readout.policy.reasons],
        *[f"- Passed: {check}" for check in readout.checks_passed],
        "",
    ]
    return "\n".join(lines)


def write_outputs(readout: Readout, reports_dir: Path, db_path: Path) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "decision_memo.json"
    md_path = reports_dir / "decision_memo.md"
    json_path.write_text(readout.model_dump_json(indent=2) + "\n")
    md_path.write_text(render_markdown(readout))
    row = pd.DataFrame(
        [
            {
                "experiment_id": readout.experiment_id,
                "decision": readout.decision,
                "recommended_by_policy": readout.policy.recommended,
                "policy_rule": readout.policy.rule,
                "provider": readout.provider,
                "model": readout.model,
                "fallback_used": readout.fallback_used,
                "attempts": len(readout.attempts),
                "headline": readout.memo.headline,
                "confidence": readout.memo.confidence,
                "root_causes": "; ".join(f"{c.trigger}: {c.label}" for c in readout.root_causes),
            }
        ]
    )
    con = duckdb.connect(str(db_path))
    try:
        write_table(con, "analysis", "decision_readout", row)
    finally:
        con.close()
    return json_path, md_path


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    load_dotenv(REPO_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description="Generate the grounded AI decision memo.")
    parser.add_argument(
        "--provider", help="offline | anthropic | openai | ollama (default: $LLM_PROVIDER)"
    )
    parser.add_argument("--model", help="model name (default: $LLM_MODEL or the provider default)")
    parser.add_argument("--max-attempts", type=int, default=2)
    args = parser.parse_args(argv)

    settings = get_settings()
    stats_path = settings.reports_dir / "stats_results.json"
    if not stats_path.exists():
        raise SystemExit(f"{stats_path} not found; run `make analyze` (stats first)")
    stats = AnalysisResult.model_validate_json(stats_path.read_text())
    policy = load_policy(settings.policy_path)

    unavailable_reason = None
    try:
        provider = get_provider(args.provider, args.model)
    except ProviderUnavailable as exc:
        unavailable_reason = f"requested provider unavailable ({exc}); used the offline writer"
        LOG.warning(unavailable_reason)
        provider = OfflineProvider()

    investigation = load_run(settings.reports_dir)
    if investigation is None:
        LOG.warning("no reports/investigation.json: run `python -m src.investigator` first")
    readout = generate_readout(
        stats,
        policy,
        provider,
        settings.duckdb_path,
        args.max_attempts,
        unavailable_reason,
        investigation,
    )
    json_path, md_path = write_outputs(readout, settings.reports_dir, settings.duckdb_path)
    LOG.info("decision: %s (policy rule: %s)", readout.decision.upper(), readout.policy.rule)
    LOG.info("headline: %s", readout.memo.headline)
    LOG.info(
        "written by %s/%s in %d attempt(s)%s",
        readout.provider,
        readout.model,
        len(readout.attempts),
        " [fallback]" if readout.fallback_used else "",
    )
    LOG.info("wrote %s and %s", json_path, md_path)


if __name__ == "__main__":
    main()
