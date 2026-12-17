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
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import duckdb
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

from src import formatting as fmt
from src.config import REPO_ROOT, get_settings
from src.decision_policy import DecisionPolicy, PolicyVerdict, evaluate_policy, load_policy
from src.llm_providers import (
    LLMProvider,
    OfflineProvider,
    ProviderUnavailable,
    get_provider,
)
from src.memo_schema import DecisionMemo, EvidencePack, Fact, ReadoutRequest
from src.stats_engine import AnalysisResult
from src.warehouse import write_table

LOG = logging.getLogger("ai_readout")

MAX_HEADLINE_CHARS = 160
MAX_SUMMARY_CHARS = 1_200
MAX_CLAIM_CHARS = 300
MAX_RELIABILITY_CHARS = 900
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
PERCENT_UNITS = {"rate", "pp", "pct", "share"}
QUALITY_CHECKS = (
    "late_arriving_courier_events",
    "duplicate_exposure_events",
    "crossover_users",
    "pre_history_leakage_rows",
)
SAFE_LITERAL = re.compile(r"^[A-Za-z0-9_:\-. ]+$")
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")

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
    experiment_id: str
    decision: Literal["ship", "iterate", "rollback"]
    memo: DecisionMemo
    provider: str
    model: str
    fallback_used: bool
    fallback_reason: str | None = None
    attempts: list[AttemptLog]
    policy: PolicyVerdict
    checks_passed: list[str]
    evidence: EvidencePack


# --------------------------------------------------------------------------- evidence


def normalize_sql(sql: str) -> str:
    return " ".join(sql.split())


def _lit(value: str) -> str:
    if not SAFE_LITERAL.match(value):
        raise ValueError(f"refusing to embed {value!r} in SQL")
    return f"'{value}'"


@contextmanager
def citation_connection(db_path: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    """Read-only connection that cannot touch files outside the warehouse."""
    con = duckdb.connect(str(db_path), read_only=True, config={"enable_external_access": False})
    try:
        yield con
    finally:
        con.close()


def build_evidence(con: duckdb.DuckDBPyConnection, stats: AnalysisResult) -> EvidencePack:
    exp = _lit(stats.experiment_id)
    facts: list[Fact] = []

    def add(fact_id: str, label: str, unit: str, sql: str) -> None:
        sql = normalize_sql(sql)
        rows = con.execute(sql).fetchall()
        if len(rows) != 1 or len(rows[0]) != 1 or rows[0][0] is None:
            raise ValueError(f"fact {fact_id} did not return exactly one value: {sql}")
        value = float(rows[0][0])
        facts.append(
            Fact(
                fact_id=fact_id,
                label=label,
                value=value,
                unit=unit,
                display=fmt.by_unit(unit, value),
                sql=sql,
            )
        )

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
        src = f"from marts.mart_experiment_summary where experiment_id = {exp} and variant = {_lit(variant)}"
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
            f"and scope = {_lit(seg.scope)} and segment = {_lit(seg.segment)}"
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
            f"and metric = {_lit(m.metric)} and estimator = {_lit(m.estimator)}"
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

    for check in QUALITY_CHECKS:
        add(
            f"quality.{check}",
            f"Data quality: {check.replace('_', ' ')}",
            "count",
            f"select affected_rows from marts.mart_data_quality_audit where check_name = {_lit(check)}",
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
            f"and metric = {_lit(s.metric)} and estimator = {_lit(s.estimator)}"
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
        f"and metric = {_lit(primary.metric)} and estimator = {_lit(primary.estimator)}"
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
        src = f"from analysis.placebo_checks where experiment_id = {exp} and metric = {_lit(check.metric)}"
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


def expected_statuses(stats: AnalysisResult) -> dict[str, str]:
    statuses = {g.metric: str(g.guardrail_status) for g in stats.guardrails}
    statuses["sample_ratio_mismatch"] = "pass" if stats.srm.passed else "fail"
    return statuses


def render_user_prompt(
    evidence: EvidencePack, verdict: PolicyVerdict, stats: AnalysisResult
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
    ):
        self.evidence = evidence
        self.verdict = verdict
        self.statuses = expected_statuses(stats)
        self.con = con
        self.allowed_dates = {evidence.start_date, evidence.end_date}
        self._decimal_reps: list[float] = []
        self._integer_reps: set[int] = set()
        for fact in evidence.facts:
            reps = [abs(fact.value)]
            if fact.unit in PERCENT_UNITS:
                reps.append(abs(fact.value) * 100)
            reps += [float(tok.replace(",", "")) for tok in NUMBER.findall(fact.display)]
            for rep in reps:
                self._decimal_reps.append(rep)
                if math.isclose(rep, round(rep), abs_tol=1e-9):
                    self._integer_reps.add(round(rep))

    def number_is_grounded(self, token: str) -> bool:
        """A written number is grounded if it equals a fact at the precision it is written."""
        value = float(token.replace(",", ""))
        if "." not in token:
            return round(value) in self._integer_reps
        decimals = len(token.split(".", 1)[1])
        tolerance = 0.5 * 10 ** (-decimals) + 1e-9
        return any(abs(rep - value) <= tolerance for rep in self._decimal_reps)

    def ungrounded_numbers(self, text: str) -> list[str]:
        bad = [d for d in ISO_DATE.findall(text) if d not in self.allowed_dates]
        text = ISO_DATE.sub(" ", text)
        return bad + [tok for tok in NUMBER.findall(text) if not self.number_is_grounded(tok)]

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
        for c in memo.citations:
            if not self.evidence.has(c.fact_id):
                issue("citation", f"unknown fact_id '{c.fact_id}'")
                continue
            fact = self.evidence.get(c.fact_id)
            if normalize_sql(c.sql) != fact.sql:
                issue("citation", f"SQL for '{c.fact_id}' does not match the evidence pack")
                continue
            if not math.isclose(c.value, fact.value, rel_tol=5e-3, abs_tol=1e-12):
                issue(
                    "citation", f"value for '{c.fact_id}' is {c.value}, evidence says {fact.value}"
                )
            reproduced = self._execute(fact.sql)
            if reproduced is None or not math.isclose(
                reproduced, fact.value, rel_tol=1e-9, abs_tol=1e-12
            ):
                issue(
                    "citation",
                    f"re-running the SQL for '{c.fact_id}' gave {reproduced}, not {fact.value}",
                )
            if len(c.claim) > MAX_CLAIM_CHARS:
                issue(
                    "schema", f"claim for '{c.fact_id}' is longer than {MAX_CLAIM_CHARS} characters"
                )
        if not any(c.fact_id.startswith(f"{self.verdict.primary_metric}.") for c in memo.citations):
            issue("citation", f"no citation for the primary metric '{self.verdict.primary_metric}'")

        # grounding: no number without a fact behind it
        texts = {
            "headline": memo.headline,
            "executive_summary": memo.executive_summary,
            "reliability_notes": memo.reliability_notes,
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
        return issues

    def _execute(self, sql: str) -> float | None:
        statements = self.con.extract_statements(sql)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            return None
        rows = self.con.execute(sql).fetchall()
        if len(rows) != 1 or len(rows[0]) != 1 or rows[0][0] is None:
            return None
        return float(rows[0][0])


CHECKS = (
    "schema: lengths and counts within limits",
    "policy: decision is allowed by the pre-registered rules",
    "citations: every cited SQL re-executed read-only and reproduced its value",
    "grounding: every number in the memo matches a SQL-backed fact",
    "coverage: every non-passing guardrail and the SRM check reported with the computed status",
)


# --------------------------------------------------------------------------- orchestration


def generate_readout(
    stats: AnalysisResult,
    policy: DecisionPolicy,
    provider: LLMProvider,
    db_path: Path,
    max_attempts: int = 2,
    unavailable_reason: str | None = None,
) -> Readout:
    verdict = evaluate_policy(stats, policy)
    with citation_connection(db_path) as con:
        evidence = build_evidence(con, stats)
        request = ReadoutRequest(
            system=SYSTEM_PROMPT,
            user=render_user_prompt(evidence, verdict, stats),
            evidence=evidence,
            verdict=verdict,
            stats=stats,
        )
        validator = MemoValidator(evidence, verdict, stats, con)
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
                    experiment_id=stats.experiment_id,
                    decision=memo.decision,
                    memo=memo,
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
            experiment_id=stats.experiment_id,
            decision=memo.decision,
            memo=memo,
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

    readout = generate_readout(
        stats, policy, provider, settings.duckdb_path, args.max_attempts, unavailable_reason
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
