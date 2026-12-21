"""AI investigation agent: when a readout looks wrong, find out why, without fooling itself.

1. Triggers. Deterministic symptoms from the statistics: a failed sample ratio check or
   placebo test, a guardrail warning or breach, a primary lift too large to believe (Twyman's
   law: "any figure that looks interesting or different is usually wrong").
2. Plan. The model picks tool calls from a fixed catalog (src/investigation_tools.py). Tools,
   metrics and dimensions are enums in the JSON schema, so it cannot pass SQL, table names or
   paths; a validator then checks argument rules, the call budget, duplicates and that every
   trigger gets a call that can explain it.
3. Execute. The engine runs the calls and Benjamini-Hochberg-adjusts every segment test of the
   run as one family. A second round lets the model drill down where round one points.
4. Report. The model writes hypotheses (supported / refuted / inconclusive) with SQL-backed
   evidence. A validator independent of the model enforces:
   * causal claims: a segment is a root cause only if the statistics say it qualifies (FDR-
     significant, different from the rest of traffic, and the symptom vanishes outside it);
     claiming any other segment is a false discovery, and hiding a qualifying one is rejected;
   * pipeline / data-quality / novelty claims must match their tool's result;
   * coverage of every trigger, citations re-executed read-only, every number grounded.
5. One repair round with the violations fed back, then the deterministic offline playbook.

The offline playbook (no API key needed) is the default, the fallback and the reference the
evals grade against: it must find each scenario's injected root cause, and nothing in scenarios
that have none.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import duckdb
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

from src.config import REPO_ROOT, get_settings
from src.decision_policy import DecisionPolicy, load_policy
from src.grounding import (
    Grounding,
    citation_connection,
    citation_issues,
    make_fact,
    sql_literal,
)
from src.investigation_schema import (
    ORDER_DIMENSIONS,
    ORDER_METRICS,
    USER_DIMENSIONS,
    USER_METRICS,
    Hypothesis,
    InvestigationPlan,
    InvestigationReport,
    StructuredRequest,
    ToolCall,
    TriggerName,
)
from src.investigation_tools import (
    QualityRow,
    SegmentEffectRow,
    SrmSegmentRow,
    StageRow,
    ToolContext,
    ToolResult,
    TrendRow,
    Warehouse,
    apply_fdr,
    call_issues,
    call_key,
    execute,
    segment_label,
    slug,
)
from src.llm_providers import LLMProvider, OfflineProvider, ProviderUnavailable, get_provider
from src.memo_schema import Citation, Fact
from src.stats_engine import AnalysisResult
from src.warehouse import connect, require_same_run, write_table

LOG = logging.getLogger("investigator")

MAX_SUMMARY_CHARS = 1_200
MAX_STATEMENT_CHARS = 400
MAX_HYPOTHESES = 10
MAX_ACTIONS = 4
MIN_CITATIONS = 2
SRM_TRIGGERS = ("sample_ratio_mismatch", "placebo")
TRIGGER_METRIC: dict[str, str] = {
    "primary_lift": "conversion_rate",
    "order_cancel_rate": "order_cancel_rate",
    "avg_delivery_duration_mins": "avg_delivery_duration_mins",
    "late_delivery_rate": "late_delivery_rate",
}
METRIC_UNITS: dict[str, tuple[str, str]] = {  # metric -> (level unit, difference unit)
    "conversion_rate": ("rate", "pp"),
    "net_order_value_per_user": ("usd", "usd_diff"),
    "order_cancel_rate": ("rate", "pp"),
    "avg_delivery_duration_mins": ("mins", "mins_diff"),
    "late_delivery_rate": ("rate", "pp"),
}

PLANNER_SYSTEM = """\
You are the experimentation analyst investigating why an A/B test readout looks wrong. You never
write SQL and cannot see raw rows: you choose calls from a fixed tool catalog and a deterministic
engine runs them.

Tools:
- srm_by_dimension(dimension): sample ratio check per segment of a user dimension, and the same
  check on everyone outside the segment. A segment `localizes` a mismatch when it fails and the
  rest of the traffic passes.
- segment_effect(metric, dimension): the treatment effect inside each segment, outside it, and
  their difference (interaction). A segment `qualifies` as a root cause when its effect is
  significant, differs from the rest, and the rest shows no effect of its own.
- effect_trend(metric): the cumulative daily effect with its always-valid interval, plus a
  week-1 vs week-2 exposure-cohort comparison (novelty).
- data_quality_by_variant(): data-quality rates per arm.
- pipeline_stage_balance(): the treatment share before and after the pipeline's exclusions.

Rules (a validator enforces them; violations are rejected):
1. Use only the tools, metrics and dimensions in the schema. User dimensions: platform,
   app_version, city, user_segment, exposure_week. The order dimensions (order_type, daypart,
   order_type_x_daypart) only split order-level metrics (order_cancel_rate,
   avg_delivery_duration_mins, late_delivery_rate); srm_by_dimension takes user dimensions only.
2. In the first round, give every trigger at least one call that can explain it.
3. Stay within the call budget and never repeat a call that already ran.
4. In a follow-up round, drill down only where the results point (for example the cross of two
   dimensions that both qualify), or return no calls with done = true.
"""

REPORTER_SYSTEM = """\
You write the investigation report for an A/B test whose readout looked wrong. The tool results
are below with `qualifies` / `localizes` / `imbalanced` flags computed by the statistics engine,
and every number you may use is a fact with the SQL that reproduces it.

Hard rules (a validator enforces every one; violations are rejected):
1. Every number you write must be copied from a fact's `display`. Never compute or invent one.
   Write small counts in words. Segment names (such as app versions) may be written as given.
2. Give every trigger at least one hypothesis. Kinds: segment_concentration (the symptom is
   concentrated in one segment), pipeline_exclusion (the pipeline's exclusions created an
   imbalance), data_quality_imbalance (a data-quality problem hits one arm harder),
   novelty_effect (the effect differs between week-1 and week-2 exposure cohorts).
3. Statuses follow the statistics, not intuition. segment_concentration is `supported` only for
   a segment flagged `qualifies` (effects) or `localizes` (sample ratio), and if any segment is
   flagged for a trigger you must report one as supported, preferring the most specific.
   pipeline_exclusion is supported only if the share passes before the exclusions and fails
   after; data_quality_imbalance only if a check is `imbalanced`; novelty_effect only if the
   exposure-cohort interaction q-value is below alpha. A hypothesis whose tool did not run is
   `inconclusive`.
4. For a supported segment_concentration give `dimension` and `segment` exactly as in the results.
5. Put the deciding fact_ids in `evidence`. Cite at least two facts, copying fact_id, value and
   sql exactly.
6. Summary under 1,200 characters, statements under 400, one to four recommended actions.
"""


class Trigger(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: TriggerName
    severity: Literal["high", "medium"]
    metric: str | None
    reason: str


class InvestigationIssue(BaseModel):
    model_config = ConfigDict(frozen=True)

    check: Literal["schema", "plan", "citation", "grounding", "coverage", "causal", "evidence"]
    detail: str


class AttemptLog(BaseModel):
    stage: str
    attempt: int
    provider: str
    model: str
    ok: bool
    error: str | None = None
    issues: list[InvestigationIssue] = []


class RoundLog(BaseModel):
    round: int
    source: Literal["llm", "offline", "fallback"]
    rationale: str
    call_ids: list[str]


class RootCause(BaseModel):
    trigger: TriggerName
    kind: Literal["srm", "effect"]
    metric: str | None
    dimension: str
    segment: str
    label: str
    call_id: str


class InvestigationRun(BaseModel):
    run_id: str  # the batch of the statistics this investigation explains
    experiment_id: str
    triggers: list[Trigger]
    budget: int
    rounds: list[RoundLog]
    results: list[ToolResult]
    report: InvestigationReport | None
    facts: list[Fact]
    root_causes: list[RootCause]
    provider: str
    model: str
    fallback_used: bool
    fallback_reasons: list[str]
    attempts: list[AttemptLog]
    checks_passed: list[str]

    @property
    def segments(self) -> set[str]:
        return {r.segment for res in self.results for r in [*res.srm, *res.effects]}


CHECKS = (
    "plan: whitelisted tools, valid arguments, within budget, every trigger covered",
    "causal: every supported root cause meets the FDR-controlled criteria; none is hidden",
    "claims: pipeline, data-quality and novelty statuses match their tool results",
    "citations: every cited SQL re-executed read-only and reproduced its value",
    "grounding: every number in the report matches a SQL-backed fact",
)


# --------------------------------------------------------------------------- triggers


def detect_triggers(stats: AnalysisResult, policy: DecisionPolicy) -> list[Trigger]:
    triggers: list[Trigger] = []
    if not stats.srm.passed:
        triggers.append(
            Trigger(
                name="sample_ratio_mismatch",
                severity="high",
                metric=None,
                reason="The observed split differs from the configured allocation.",
            )
        )
    elif not all(c.passed for c in stats.reliability.placebo):
        triggers.append(
            Trigger(
                name="placebo",
                severity="high",
                metric=None,
                reason="The arms already differed before the experiment started.",
            )
        )
    for g in stats.guardrails:
        if g.guardrail_status in {"breach", "warn"}:
            triggers.append(
                Trigger(
                    name=g.metric,
                    severity="high" if g.guardrail_status == "breach" else "medium",
                    metric=g.metric,
                    reason=f"{g.label} moved the wrong way (guardrail {g.guardrail_status}).",
                )
            )
    primary = stats.get(policy.primary_metric.name, policy.primary_metric.estimator)
    limit = policy.investigation.surprising_lift_multiple * policy.primary_metric.planned_effect
    if abs(primary.abs_diff) >= limit:
        triggers.append(
            Trigger(
                name="primary_lift",
                severity="medium",
                metric=primary.metric,
                reason="The primary lift is at least twice the planned effect: too good to "
                "believe without checking where it comes from.",
            )
        )
    return triggers


def tool_context(stats: AnalysisResult, policy: DecisionPolicy) -> ToolContext:
    return ToolContext(
        experiment_id=stats.experiment_id,
        control=stats.control,
        treatment=stats.treatment,
        expected_share=stats.srm.expected_treatment_share,
        alpha=policy.alpha,
        srm_threshold=policy.srm.p_value_threshold,
        min_segment_size=policy.investigation.min_segment_size,
        overall_effects={m.metric: m.abs_diff for m in stats.metrics if m.estimator == "raw"},
        decision_estimators={
            s.metric: s.estimator
            for s in stats.reliability.sequential
            if s.role == "guardrail" or s.estimator == policy.primary_metric.estimator
        },
    )


def relevant(call: ToolCall, trigger: Trigger) -> bool:
    """Can this call explain this trigger?"""
    if trigger.name in SRM_TRIGGERS:
        return call.tool in {
            "srm_by_dimension",
            "pipeline_stage_balance",
            "data_quality_by_variant",
        }
    metric = TRIGGER_METRIC[trigger.name]
    return call.tool in {"segment_effect", "effect_trend"} and call.metric == metric


# --------------------------------------------------------------------------- contexts


@dataclass
class PlanContext:
    stats: AnalysisResult
    policy: DecisionPolicy
    triggers: list[Trigger]
    executed: list[ToolResult]
    round: int
    budget_left: int

    @property
    def max_calls(self) -> int:
        return min(self.budget_left, self.policy.investigation.max_calls_per_round)


@dataclass
class ReportContext:
    stats: AnalysisResult
    policy: DecisionPolicy
    triggers: list[Trigger]
    executed: list[ToolResult]
    facts: list[Fact]
    labels: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.labels = {m.metric: m.label for m in self.stats.metrics}
        self.by_id = {f.fact_id: f for f in self.facts}

    @property
    def alpha(self) -> float:
        return self.policy.alpha

    def srm_rows(self) -> list[SrmSegmentRow]:
        return [r for res in self.executed for r in res.srm]

    def effect_rows(self, metric: str) -> list[SegmentEffectRow]:
        return [r for res in self.executed for r in res.effects if r.metric == metric]

    def cohort_rows(self, metric: str) -> list[SegmentEffectRow]:
        return [
            r
            for res in self.executed
            if res.call.tool == "effect_trend" and res.call.metric == metric
            for r in res.effects
        ]

    def stage_rows(self) -> list[StageRow]:
        return [r for res in self.executed for r in res.stages]

    def quality_rows(self) -> list[QualityRow]:
        return [r for res in self.executed for r in res.quality]

    def calls_run(self, tool: str) -> bool:
        return any(res.call.tool == tool for res in self.executed)

    # deterministic verdicts the report must agree with
    def segment_rows(self, trigger: str) -> list[tuple[str, str, bool, int]]:
        """(dimension, segment, qualifies, size) of every segment tested for a trigger."""
        if trigger in SRM_TRIGGERS:
            return [
                (r.dimension, r.segment, r.localizes, r.control_users + r.treatment_users)
                for r in self.srm_rows()
            ]
        return [
            (r.dimension, r.segment, r.qualifies, int(min(r.control_size, r.treatment_size)))
            for r in self.effect_rows(TRIGGER_METRIC[trigger])
        ]

    def root_cause(self, trigger: str) -> tuple[str, str] | None:
        """The most specific qualifying segment (smallest population), if any."""
        qualifying = [row for row in self.segment_rows(trigger) if row[2]]
        if not qualifying:
            return None
        dimension, segment, _, _ = min(qualifying, key=lambda row: (row[3], row[0], row[1]))
        return dimension, segment

    def pipeline_verdict(self) -> bool | None:
        stages = sorted(self.stage_rows(), key=lambda s: s.stage_order)
        if not stages:
            return None
        return stages[0].passed and not stages[-1].passed

    def quality_verdict(self) -> bool | None:
        rows = self.quality_rows()
        return None if not rows else any(r.imbalanced for r in rows)

    def novelty_verdict(self, metric: str) -> bool | None:
        rows = self.cohort_rows(metric)
        if not rows:
            return None
        return any(r.interaction_q_value < self.alpha for r in rows)


# --------------------------------------------------------------------------- planning


def validate_plan(plan: InvestigationPlan, ctx: PlanContext) -> list[InvestigationIssue]:
    issues: list[InvestigationIssue] = []

    def issue(detail: str) -> None:
        issues.append(InvestigationIssue(check="plan", detail=detail))

    if len(plan.calls) > ctx.max_calls:
        issue(f"{len(plan.calls)} calls requested; at most {ctx.max_calls} allowed this round")
    seen = {call_key(r.call) for r in ctx.executed}
    for i, call in enumerate(plan.calls):
        for problem in call_issues(call):
            issue(f"calls[{i}]: {problem}")
        if call_key(call) in seen:
            issue(f"calls[{i}]: {call.tool}({call.metric}, {call.dimension}) was already run")
        seen.add(call_key(call))
    if ctx.round == 1:
        if not plan.calls:
            issue("the first round must run at least one call")
        for trigger in ctx.triggers:
            if not any(relevant(c, trigger) for c in plan.calls):
                issue(f"trigger '{trigger.name}' has no call that can explain it")
    return issues


def _call(tool: str, metric: str | None, dimension: str | None, why: str) -> ToolCall:
    return ToolCall(tool=tool, metric=metric, dimension=dimension, rationale=why)


def playbook(trigger: Trigger) -> list[ToolCall]:
    """The offline investigator's standard sweep for one trigger."""
    if trigger.name == "sample_ratio_mismatch":
        return [
            _call(
                "pipeline_stage_balance", None, None, "Is the imbalance upstream of the pipeline?"
            ),
            _call("srm_by_dimension", None, "platform", "Does one platform lose users?"),
            _call("srm_by_dimension", None, "app_version", "Is one app build broken?"),
            _call("srm_by_dimension", None, "city", "Is one market affected?"),
            _call("data_quality_by_variant", None, None, "Does a data-quality filter hit one arm?"),
        ]
    if trigger.name == "placebo":
        return [
            _call("pipeline_stage_balance", None, None, "Did an exclusion select users by arm?"),
            _call(
                "srm_by_dimension", None, "user_segment", "Are low- or high-intent users missing?"
            ),
            _call("srm_by_dimension", None, "platform", "Does one platform lose users?"),
            _call("data_quality_by_variant", None, None, "Does a data-quality filter hit one arm?"),
        ]
    metric = TRIGGER_METRIC[trigger.name]
    if trigger.name == "primary_lift":
        return [
            _call("segment_effect", metric, "platform", "Is the lift driven by one platform?"),
            _call("segment_effect", metric, "user_segment", "Is the lift driven by one segment?"),
            _call("effect_trend", metric, None, "Is the lift a novelty effect?"),
        ]
    if trigger.severity == "high":
        return [
            _call("segment_effect", metric, "order_type", "Food or parcel?"),
            _call("segment_effect", metric, "daypart", "Is it tied to a time of day?"),
            _call("segment_effect", metric, "platform", "Is one platform affected?"),
            _call("segment_effect", metric, "city", "Is one market affected?"),
            _call("effect_trend", metric, None, "Did the harm grow or fade over time?"),
        ]
    return [
        _call("segment_effect", metric, "daypart", "Is the shift tied to a time of day?"),
        _call("segment_effect", metric, "city", "Is the shift tied to one market?"),
    ]


def offline_plan(ctx: PlanContext) -> InvestigationPlan:
    seen = {call_key(r.call) for r in ctx.executed}
    calls: list[ToolCall] = []

    def take(call: ToolCall) -> None:
        if call_key(call) not in seen and len(calls) < ctx.max_calls:
            calls.append(call)
            seen.add(call_key(call))

    if ctx.round == 1:
        ordered = sorted(ctx.triggers, key=lambda t: t.severity != "high")
        sweeps = [playbook(t) for t in ordered]
        # First every trigger's opening call, then the rest, so a tight budget still covers all.
        for sweep in sweeps:
            if sweep:
                take(sweep[0])
        for sweep in sweeps:
            for call in sweep[1:]:
                take(call)
        return InvestigationPlan(
            calls=calls,
            done=False,
            rationale="Standard sweep: localise each symptom by the dimensions most likely to "
            "explain it, plus pipeline and data-quality checks for assignment problems.",
        )
    executed = ReportContext(ctx.stats, ctx.policy, ctx.triggers, ctx.executed, [])
    for trigger in ctx.triggers:
        if trigger.name in SRM_TRIGGERS:
            platform_hit = any(
                r.localizes and r.dimension == "platform" for r in executed.srm_rows()
            )
            if platform_hit:
                take(
                    _call(
                        "srm_by_dimension", None, "app_version", "Narrow the platform to a build."
                    )
                )
            continue
        metric = TRIGGER_METRIC[trigger.name]
        dims = {r.dimension for r in executed.effect_rows(metric) if r.qualifies}
        if metric in ORDER_METRICS and {"order_type", "daypart"} <= dims:
            take(
                _call(
                    "segment_effect",
                    metric,
                    "order_type_x_daypart",
                    "Both order type and daypart stand out: test their cross.",
                )
            )
    return InvestigationPlan(
        calls=calls,
        done=True,
        rationale="Drill down where round one localised the symptom; otherwise stop."
        if calls
        else "Round one answered every trigger; no drill-down needed.",
    )


def _compact(results: list[ToolResult]) -> list[dict]:
    """Round-one results for the planner: enough to decide where to drill down."""
    out = []
    for res in results:
        rows: list[dict] = []
        for r in res.srm:
            rows.append(
                {
                    "segment": r.segment,
                    "treatment_share": round(r.treatment_share, 4),
                    "q_value": r.q_value,
                    "complement_p_value": r.complement_p_value,
                    "localizes": r.localizes,
                }
            )
        for r in res.effects:
            rows.append(
                {
                    "segment": r.segment,
                    "abs_diff": round(r.abs_diff, 5),
                    "q_value": r.q_value,
                    "interaction_q_value": r.interaction_q_value,
                    "complement_abs_diff": round(r.complement_abs_diff, 5),
                    "qualifies": r.qualifies,
                }
            )
        for r in res.quality:
            rows.append({"check": r.check_name, "q_value": r.q_value, "imbalanced": r.imbalanced})
        for r in res.stages:
            rows.append({"stage": r.stage, "p_value": r.p_value, "passed": r.passed})
        out.append(
            {
                "call_id": res.call_id,
                "tool": res.call.tool,
                "metric": res.call.metric,
                "dimension": res.call.dimension,
                "rows": rows,
            }
        )
    return out


def render_plan_prompt(ctx: PlanContext) -> str:
    payload = {
        "experiment": {
            "id": ctx.stats.experiment_id,
            "name": ctx.stats.experiment_name,
            "control": ctx.stats.control,
            "treatment": ctx.stats.treatment,
        },
        "triggers": [t.model_dump() for t in ctx.triggers],
        "round": ctx.round,
        "max_rounds": ctx.policy.investigation.max_rounds,
        "max_calls_this_round": ctx.max_calls,
        "dimensions": {"user": list(USER_DIMENSIONS), "order": list(ORDER_DIMENSIONS)},
        "metrics": {"per_user": list(USER_METRICS), "order_level": list(ORDER_METRICS)},
        "results_so_far": _compact(ctx.executed),
    }
    return f"Plan round {ctx.round} of the investigation. Context as JSON:\n\n" + json.dumps(
        payload, indent=1, default=str
    )


# --------------------------------------------------------------------------- facts


def build_facts(
    con: duckdb.DuckDBPyConnection, executed: list[ToolResult], experiment_id: str
) -> list[Fact]:
    """Every number the report may use, read back from investigation.* by its own SQL."""
    cfg = f"from analysis.run_config where experiment_id = {sql_literal(experiment_id)}"
    facts: list[Fact] = [
        make_fact(
            con, "run.tool_calls", "Tool calls the investigation ran", "count",
            "select count(*) from investigation.tool_calls",
        ),
        make_fact(con, "policy.ci_level", "Confidence level", "share", f"select ci_level {cfg}"),
        make_fact(con, "policy.alpha", "Significance level (and FDR target)", "number",
                  f"select alpha {cfg}"),
    ]  # fmt: skip

    def add(fact_id: str, label: str, unit: str, sql: str, value: float) -> None:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return
        facts.append(make_fact(con, fact_id, label, unit, sql))

    for res in executed:
        cid = sql_literal(res.call_id)
        for r in res.srm:
            where = f"from investigation.srm_segments where call_id = {cid} and segment = {sql_literal(r.segment)}"
            base, name = f"{res.call_id}.{slug(r.segment)}", segment_label(r.dimension, r.segment)
            add(
                f"{base}.treatment_share",
                f"Treatment share among {name}",
                "share",
                f"select treatment_share {where}",
                r.treatment_share,
            )
            add(
                f"{base}.q_value",
                f"Sample ratio check, {name}: BH-adjusted p-value",
                "p_value",
                f"select q_value {where}",
                r.q_value,
            )
            add(
                f"{base}.complement_p_value",
                f"Sample ratio check outside {name}: p-value",
                "p_value",
                f"select complement_p_value {where}",
                r.complement_p_value,
            )
            add(
                f"{base}.complement_treatment_share",
                f"Treatment share outside {name}",
                "share",
                f"select complement_treatment_share {where}",
                r.complement_treatment_share,
            )
        for r in res.effects:
            where = f"from investigation.segment_effects where call_id = {cid} and segment = {sql_literal(r.segment)}"
            base, name = f"{res.call_id}.{slug(r.segment)}", segment_label(r.dimension, r.segment)
            level, diff = METRIC_UNITS[r.metric]
            metric = r.metric.replace("_", " ")
            for column, text, unit in (
                ("abs_diff", "treatment minus control", diff),
                ("ci_low", "95% CI lower bound", diff),
                ("ci_high", "95% CI upper bound", diff),
                ("q_value", "BH-adjusted p-value", "p_value"),
                (
                    "interaction_q_value",
                    "BH-adjusted p-value of the difference from the rest",
                    "p_value",
                ),
                ("complement_abs_diff", "treatment minus control outside the segment", diff),
                ("complement_p_value", "p-value outside the segment", "p_value"),
                ("control_value", "control level", level),
                ("treatment_value", "treatment level", level),
            ):
                add(
                    f"{base}.{column}",
                    f"{metric}, {name}: {text}",
                    unit,
                    f"select {column} {where}",
                    getattr(r, column),
                )
        for r in res.quality:
            where = f"from investigation.quality_by_variant where call_id = {cid} and check_name = {sql_literal(r.check_name)}"
            base, name = f"{res.call_id}.{r.check_name}", r.check_name.replace("_", " ")
            add(
                f"{base}.control_rate",
                f"Data quality, {name}: control rate",
                "rate",
                f"select control_rate {where}",
                r.control_rate,
            )
            add(
                f"{base}.treatment_rate",
                f"Data quality, {name}: treatment rate",
                "rate",
                f"select treatment_rate {where}",
                r.treatment_rate,
            )
            add(
                f"{base}.q_value",
                f"Data quality, {name}: BH-adjusted p-value",
                "p_value",
                f"select q_value {where}",
                r.q_value,
            )
        for r in res.stages:
            where = f"from investigation.stage_balance where call_id = {cid} and stage = {sql_literal(r.stage)}"
            base, name = f"{res.call_id}.{r.stage}", r.stage.replace("_", " ")
            add(
                f"{base}.treatment_share",
                f"Treatment share at the {name} stage",
                "share",
                f"select treatment_share {where}",
                r.treatment_share,
            )
            add(
                f"{base}.p_value",
                f"Sample ratio check at the {name} stage: p-value",
                "p_value",
                f"select p_value {where}",
                r.p_value,
            )
        if res.trend:
            last = res.trend[-1]
            where = (
                f"from investigation.trend where call_id = {cid} and day_index = {last.day_index}"
            )
            diff = METRIC_UNITS[last.metric][1]
            for column, text in (
                ("estimate", "cumulative effect on the last day"),
                ("cs_low", "always-valid interval, lower bound"),
                ("cs_high", "always-valid interval, upper bound"),
            ):
                add(f"{res.call_id}.final.{column}", f"{last.metric.replace('_', ' ')}: {text}",
                    diff, f"select {column} {where}", getattr(last, column))  # fmt: skip
    return facts


# --------------------------------------------------------------------------- report validation


class ReportValidator:
    """Checks a report against the tool results, the facts and the warehouse. Model-agnostic."""

    def __init__(self, ctx: ReportContext, con: duckdb.DuckDBPyConnection, dates: set[str]):
        self.ctx = ctx
        self.con = con
        literals = {r.segment for res in ctx.executed for r in [*res.srm, *res.effects]}
        self.grounding = Grounding(ctx.facts, dates, literals)

    def validate(self, report: InvestigationReport) -> list[InvestigationIssue]:
        ctx = self.ctx
        issues: list[InvestigationIssue] = []

        def issue(check: str, detail: str) -> None:
            issues.append(InvestigationIssue(check=check, detail=detail))

        # schema limits
        if len(report.summary) > MAX_SUMMARY_CHARS:
            issue(
                "schema", f"summary is {len(report.summary)} characters (max {MAX_SUMMARY_CHARS})"
            )
        if not 1 <= len(report.hypotheses) <= MAX_HYPOTHESES:
            issue("schema", f"{len(report.hypotheses)} hypotheses (allowed 1-{MAX_HYPOTHESES})")
        if not 1 <= len(report.recommended_actions) <= MAX_ACTIONS:
            issue("schema", f"{len(report.recommended_actions)} actions (allowed 1-{MAX_ACTIONS})")
        if len(report.citations) < MIN_CITATIONS:
            issue("schema", f"only {len(report.citations)} citations (min {MIN_CITATIONS})")
        ids = [h.hypothesis_id for h in report.hypotheses]
        if len(ids) != len(set(ids)):
            issue("schema", "hypothesis ids are not unique")

        names = {t.name for t in ctx.triggers}
        for h in report.hypotheses:
            where = f"{h.hypothesis_id}"
            if len(h.statement) > MAX_STATEMENT_CHARS:
                issue("schema", f"{where}: statement longer than {MAX_STATEMENT_CHARS} characters")
            if h.trigger not in names:
                issue("coverage", f"{where}: '{h.trigger}' is not a trigger of this run")
                continue
            if not h.evidence:
                issue("evidence", f"{where}: no evidence fact_ids")
            for fact_id in h.evidence:
                if fact_id not in ctx.by_id:
                    issue("evidence", f"{where}: unknown fact_id '{fact_id}' in evidence")
            for problem in self._status_problems(h):
                issue("causal", f"{where}: {problem}")

        # coverage: every trigger addressed, no qualifying root cause hidden
        for trigger in ctx.triggers:
            own = [h for h in report.hypotheses if h.trigger == trigger.name]
            if not own:
                issue("coverage", f"trigger '{trigger.name}' has no hypothesis")
            cause = ctx.root_cause(trigger.name)
            if cause and not any(
                h.kind == "segment_concentration" and h.status == "supported" for h in own
            ):
                issue(
                    "coverage",
                    f"'{trigger.name}': segment '{cause[1]}' ({cause[0]}) meets the root-cause "
                    "criteria but no supported segment_concentration hypothesis reports it",
                )

        for check, detail in citation_issues(report.citations, ctx.by_id, self.con):
            issue(check, detail)

        texts = {
            "summary": report.summary,
            **{f"{h.hypothesis_id}.statement": h.statement for h in report.hypotheses},
            **{f"recommended_actions[{i}]": a for i, a in enumerate(report.recommended_actions)},
            **{f"citations[{i}].claim": c.claim for i, c in enumerate(report.citations)},
        }
        for where, text in texts.items():
            for token in self.grounding.ungrounded_numbers(text):
                issue("grounding", f"{where} contains '{token}', which matches no fact")
        return issues

    def _status_problems(self, h: Hypothesis) -> list[str]:
        ctx = self.ctx
        if h.kind == "segment_concentration":
            rows = ctx.segment_rows(h.trigger)
            if h.status == "supported":
                if h.dimension is None or h.segment is None:
                    return ["a supported segment_concentration needs a dimension and a segment"]
                match = [r for r in rows if r[0] == h.dimension and r[1] == h.segment]
                if not match:
                    return [
                        f"segment '{h.segment}' ({h.dimension}) was never tested for this trigger"
                    ]
                if not any(r[2] for r in match):
                    return [
                        f"segment '{h.segment}' ({h.dimension}) does not meet the root-cause "
                        "criteria after false-discovery control: claiming it is a false discovery"
                    ]
                return []
            scope = [r for r in rows if h.dimension in (None, r[0])]
            if h.segment is not None:
                scope = [r for r in scope if r[1] == h.segment]
            hits = [r for r in scope if r[2]]
            if hits:
                return [
                    f"says '{h.status}', but segment '{hits[0][1]}' ({hits[0][0]}) meets the "
                    "root-cause criteria"
                ]
            if h.status == "refuted" and not scope:
                return ["refuted without a tool result that tests it; use inconclusive"]
            return []
        if h.kind == "pipeline_exclusion":
            expected = ctx.pipeline_verdict() if h.trigger in SRM_TRIGGERS else None
            return self._match(h, expected, "pipeline_stage_balance")
        if h.kind == "data_quality_imbalance":
            return self._match(h, ctx.quality_verdict(), "data_quality_by_variant")
        metric = TRIGGER_METRIC.get(h.trigger)
        expected = ctx.novelty_verdict(metric) if metric else None
        return self._match(h, expected, "effect_trend")

    @staticmethod
    def _match(h: Hypothesis, expected: bool | None, tool: str) -> list[str]:
        if expected is None:
            return [] if h.status == "inconclusive" else [f"{tool} did not run: use inconclusive"]
        if expected and h.status != "supported":
            return [f"{tool} supports this hypothesis but it is marked '{h.status}'"]
        if not expected and h.status == "supported":
            return [f"{tool} does not support this hypothesis"]
        return []


# --------------------------------------------------------------------------- offline report


def offline_report(ctx: ReportContext) -> InvestigationReport:
    """Deterministic report: every number is a fact's display string."""

    def d(fact_id: str) -> str:
        return ctx.by_id[fact_id].display

    def q(fact_id: str, symbol: str = "q") -> str:
        shown = d(fact_id)
        return f"{symbol} < {shown[1:]}" if shown.startswith("<") else f"{symbol} = {shown}"

    hypotheses: list[Hypothesis] = []
    actions: list[str] = []
    sentences: list[str] = [f"The investigation ran {d('run.tool_calls')} tool calls."]
    cite: list[str] = ["run.tool_calls"]

    def hyp(trigger: str, kind: str, status: str, statement: str, evidence: list[str],
            dimension: str | None = None, segment: str | None = None) -> None:  # fmt: skip
        hypotheses.append(
            Hypothesis(
                hypothesis_id=f"H{len(hypotheses) + 1}",
                trigger=trigger,
                kind=kind,
                statement=statement,
                status=status,
                dimension=dimension,
                segment=segment,
                evidence=evidence,
            )
        )

    def call_of(dimension: str, segment: str, srm: bool, metric: str | None = None) -> str:
        for res in ctx.executed:
            rows = res.srm if srm else [r for r in res.effects if r.metric == metric]
            if any(r.dimension == dimension and r.segment == segment for r in rows):
                return res.call_id
        raise KeyError(segment)

    broad: list[str] = []
    for trigger in ctx.triggers:
        name = trigger.name
        cause = ctx.root_cause(name)
        if name in SRM_TRIGGERS:
            symptom = "sample ratio mismatch" if name == "sample_ratio_mismatch" else "placebo gap"
            if cause:
                dim, seg = cause
                base = f"{call_of(dim, seg, srm=True)}.{slug(seg)}"
                label = segment_label(dim, seg)
                text = (
                    f"The {symptom} is confined to {label}: treatment received "
                    f"{d(f'{base}.treatment_share')} of its users ({q(f'{base}.q_value')}), while "
                    f"everyone else is balanced ({q(f'{base}.complement_p_value', 'p')})."
                )
                ev = [f"{base}.treatment_share", f"{base}.q_value", f"{base}.complement_p_value"]
                hyp(name, "segment_concentration", "supported", text, ev, dim, seg)
                sentences.append(text)
                cite += ev
                actions.append(
                    f"Fix the exposure logging for {label}, confirm the split with an A/A test, "
                    "then re-run the experiment."
                )
            elif ctx.srm_rows():
                worst = min(ctx.srm_rows(), key=lambda r: r.q_value)
                base = f"{call_of(worst.dimension, worst.segment, srm=True)}.{slug(worst.segment)}"
                hyp(
                    name, "segment_concentration", "inconclusive",
                    f"No single segment accounts for the {symptom}: even the most affected one, "
                    f"{segment_label(worst.dimension, worst.segment)}, leaves the rest of the "
                    f"traffic imbalanced ({q(f'{base}.complement_p_value', 'p')}).",
                    [f"{base}.complement_p_value"],
                )  # fmt: skip
            verdict = ctx.pipeline_verdict()
            if verdict is not None:
                stages = sorted(ctx.stage_rows(), key=lambda s: s.stage_order)
                first, last = stages[0], stages[-1]
                fb = f"{first.call_id}.{first.stage}"
                lb = f"{last.call_id}.{last.stage}"
                if verdict:
                    text = (
                        f"The pipeline created the imbalance: the split is balanced among logged "
                        f"exposures ({q(f'{fb}.p_value', 'p')}) but not among analysed users "
                        f"({q(f'{lb}.p_value', 'p')})."
                    )
                else:
                    state = "already" if not first.passed else "not"
                    text = (
                        f"The pipeline did not create the {symptom}: the treatment share among "
                        f"logged exposures, before any exclusion, is {state} off "
                        f"({d(f'{fb}.treatment_share')}, {q(f'{fb}.p_value', 'p')})."
                    )
                hyp(name, "pipeline_exclusion", "supported" if verdict else "refuted", text,
                    [f"{fb}.p_value", f"{lb}.p_value"])  # fmt: skip
            quality = ctx.quality_verdict()
            if quality is not None:
                worst_q = min(ctx.quality_rows(), key=lambda r: r.q_value)
                qb = f"{worst_q.call_id}.{worst_q.check_name}"
                check = worst_q.check_name.replace("_", " ")
                if quality:
                    text = (
                        f"Data quality differs between the arms: {check} affects "
                        f"{d(f'{qb}.control_rate')} of control and {d(f'{qb}.treatment_rate')} of "
                        f"treatment ({q(f'{qb}.q_value')})."
                    )
                else:
                    text = (
                        "No data-quality check differs between the arms after false-discovery "
                        f"control; the closest, {check}, has {q(f'{qb}.q_value')}."
                    )
                hyp(name, "data_quality_imbalance", "supported" if quality else "refuted", text,
                    [f"{qb}.q_value"])  # fmt: skip
            continue

        metric = TRIGGER_METRIC[name]
        label_metric = ctx.labels[metric]
        if cause:
            dim, seg = cause
            base = f"{call_of(dim, seg, srm=False, metric=metric)}.{slug(seg)}"
            label = segment_label(dim, seg)
            text = (
                f"The {label_metric.lower()} change is concentrated in {label}: "
                f"{d(f'{base}.abs_diff')} (95% CI {d(f'{base}.ci_low')} to {d(f'{base}.ci_high')}, "
                f"{q(f'{base}.q_value')}), against {d(f'{base}.complement_abs_diff')} everywhere "
                f"else ({q(f'{base}.complement_p_value', 'p')})."
            )
            ev = [
                f"{base}.abs_diff",
                f"{base}.q_value",
                f"{base}.interaction_q_value",
                f"{base}.complement_abs_diff",
                f"{base}.complement_p_value",
            ]
            hyp(name, "segment_concentration", "supported", text, ev, dim, seg)
            sentences.append(text)
            cite += [f"{base}.abs_diff", f"{base}.q_value", f"{base}.complement_abs_diff"]
            if name == "primary_lift":
                actions.append(f"Treat the lift as unproven until it is confirmed outside {label}.")
            else:
                actions.append(
                    f"Turn the ETA promise off for {label}, or make its promised window "
                    "capacity-aware there, then re-test against the same guardrails."
                )
        else:
            rows = [r for r in ctx.effect_rows(metric) if not math.isnan(r.interaction_q_value)]
            if rows:
                closest = min(rows, key=lambda r: r.interaction_q_value)
                cb = f"{call_of(closest.dimension, closest.segment, srm=False, metric=metric)}.{slug(closest.segment)}"
                hyp(
                    name, "segment_concentration", "inconclusive",
                    f"No segment stands out for {label_metric.lower()} after false-discovery "
                    f"control: the closest, {segment_label(closest.dimension, closest.segment)}, "
                    f"differs from the rest with {q(f'{cb}.interaction_q_value')}, so the shift "
                    "looks broad-based.",
                    [f"{cb}.interaction_q_value"],
                )  # fmt: skip
            broad.append(label_metric.lower())
            if trigger.severity == "medium" and name != "primary_lift":
                actions.append(
                    f"Monitor {label_metric.lower()} after launch: the shift is broad-based, so "
                    "no segment needs a targeted fix."
                )
        novelty = ctx.novelty_verdict(metric)
        if novelty is not None:
            weeks = {r.segment: r for r in ctx.cohort_rows(metric)}
            w1, w2 = weeks.get("week_1"), weeks.get("week_2")
            if w1 and w2:
                b1, b2 = f"{w1.call_id}.week_1", f"{w2.call_id}.week_2"
                text = (
                    f"The {label_metric.lower()} effect is {'not ' if novelty else ''}stable "
                    f"across exposure cohorts: {d(f'{b1}.abs_diff')} for users first exposed in "
                    f"the first week and {d(f'{b2}.abs_diff')} for the second "
                    f"({q(f'{b1}.interaction_q_value')})."
                )
                hyp(name, "novelty_effect", "supported" if novelty else "refuted", text,
                    [f"{b1}.abs_diff", f"{b2}.abs_diff", f"{b1}.interaction_q_value"])  # fmt: skip

    if broad:
        sentences.append(
            f"{' and '.join(broad).capitalize()} moved broadly: no segment stands out after "
            "false-discovery control."
        )
    if not actions:
        actions.append("No targeted fix is needed; keep the standard post-launch monitoring.")
    citations = [
        Citation(
            fact_id=f, claim=f"{ctx.by_id[f].label}: {ctx.by_id[f].display}",
            value=ctx.by_id[f].value, sql=ctx.by_id[f].sql,
        )
        for f in dict.fromkeys(cite)
    ]  # fmt: skip
    if len(citations) < MIN_CITATIONS:
        extra = next(f for h in hypotheses for f in h.evidence if f not in cite)
        citations.append(
            Citation(
                fact_id=extra,
                claim=f"{ctx.by_id[extra].label}: {ctx.by_id[extra].display}",
                value=ctx.by_id[extra].value,
                sql=ctx.by_id[extra].sql,
            )
        )
    return InvestigationReport(
        summary=" ".join(sentences),
        hypotheses=hypotheses,
        recommended_actions=list(dict.fromkeys(actions))[:MAX_ACTIONS],
        citations=citations,
    )


def render_report_prompt(ctx: ReportContext) -> str:
    payload = {
        "experiment": {"id": ctx.stats.experiment_id, "name": ctx.stats.experiment_name},
        "alpha": ctx.alpha,
        "triggers": [t.model_dump() for t in ctx.triggers],
        "results": _compact(ctx.executed),
        "facts": [
            {
                "fact_id": f.fact_id,
                "label": f.label,
                "display": f.display,
                "value": f.value,
                "sql": f.sql,
            }
            for f in ctx.facts
        ],
    }
    return (
        "Write the investigation report. Results and facts as JSON (fact_ids are "
        "<call_id>.<segment>.<field>):\n\n" + json.dumps(payload, indent=1, default=str)
    )


def extract_root_causes(report: InvestigationReport, ctx: ReportContext) -> list[RootCause]:
    causes: list[RootCause] = []
    for h in report.hypotheses:
        if h.kind != "segment_concentration" or h.status != "supported":
            continue
        srm = h.trigger in SRM_TRIGGERS
        metric = None if srm else TRIGGER_METRIC[h.trigger]
        call_id = next(
            res.call_id
            for res in ctx.executed
            for r in (res.srm if srm else [e for e in res.effects if e.metric == metric])
            if r.dimension == h.dimension and r.segment == h.segment
        )
        causes.append(
            RootCause(
                trigger=h.trigger,
                kind="srm" if srm else "effect",
                metric=metric,
                dimension=h.dimension,
                segment=h.segment,
                label=segment_label(h.dimension, h.segment),
                call_id=call_id,
            )
        )
    return causes


# --------------------------------------------------------------------------- orchestration


def _attempt(
    provider: LLMProvider,
    request: StructuredRequest,
    stage: str,
    max_attempts: int,
    validate,
    attempts: list[AttemptLog],
) -> BaseModel | None:
    """Ask the model, validate, repair once; None if it never produced a valid answer."""
    current = request
    for n in range(1, max_attempts + 1):
        answer, error, issues = None, None, []
        try:
            answer = provider.complete(current)
            if not isinstance(answer, request.schema):
                raise TypeError(f"expected {request.schema.__name__}, got {type(answer).__name__}")
        except Exception as exc:  # any provider failure is recoverable: we fall back
            answer, error = None, f"{type(exc).__name__}: {exc}"[:800]
        if answer is not None:
            issues = validate(answer)
        ok = answer is not None and not issues
        attempts.append(
            AttemptLog(
                stage=stage,
                attempt=n,
                provider=provider.name,
                model=provider.model,
                ok=ok,
                error=error,
                issues=issues,
            )
        )
        if ok:
            return answer
        current = current.with_repair([i.detail for i in issues] or [error or "unknown error"])
    return None


def _write_tables(db_path: Path, tables: dict[str, pd.DataFrame]) -> None:
    con = duckdb.connect(str(db_path))
    try:
        for name, frame in tables.items():
            write_table(con, "investigation", name, frame)
    finally:
        con.close()


def _rows_frame(rows: list[BaseModel], model: type[BaseModel]) -> pd.DataFrame:
    if rows:
        return pd.DataFrame([r.model_dump() for r in rows])
    return pd.DataFrame({name: pd.Series(dtype="object") for name in model.model_fields})


def persist_results(
    db_path: Path, triggers: list[Trigger], executed: list[ToolResult], rounds: list[RoundLog]
) -> None:
    calls = pd.DataFrame(
        [
            {
                "call_id": res.call_id,
                "round": res.round,
                "tool": res.call.tool,
                "metric": res.call.metric,
                "dimension": res.call.dimension,
                "rationale": res.call.rationale,
            }
            for res in executed
        ],
        columns=["call_id", "round", "tool", "metric", "dimension", "rationale"],
    )
    _write_tables(
        db_path,
        {
            "triggers": pd.DataFrame(
                [t.model_dump() for t in triggers], columns=["name", "severity", "metric", "reason"]
            ),
            "tool_calls": calls,
            "srm_segments": _rows_frame([r for x in executed for r in x.srm], SrmSegmentRow),
            "segment_effects": _rows_frame(
                [r for x in executed for r in x.effects], SegmentEffectRow
            ),
            "quality_by_variant": _rows_frame([r for x in executed for r in x.quality], QualityRow),
            "stage_balance": _rows_frame([r for x in executed for r in x.stages], StageRow),
            "trend": _rows_frame([r for x in executed for r in x.trend], TrendRow),
        },
    )


def run_investigation(
    stats: AnalysisResult,
    policy: DecisionPolicy,
    provider: LLMProvider,
    db_path: Path,
    max_attempts: int = 2,
    unavailable_reason: str | None = None,
) -> InvestigationRun:
    with connect(db_path) as con:
        require_same_run(con, "stats_results.json", stats.run_id)
    triggers = detect_triggers(stats, policy)
    tool_ctx = tool_context(stats, policy)
    cfg = policy.investigation
    attempts: list[AttemptLog] = []
    fallbacks: list[str] = [unavailable_reason] if unavailable_reason else []
    executed: list[ToolResult] = []
    rounds: list[RoundLog] = []
    offline = provider.name == "offline"

    for round_ in range(1, cfg.max_rounds + 1 if triggers else 1):
        ctx = PlanContext(
            stats, policy, triggers, executed, round_, cfg.max_tool_calls - len(executed)
        )
        if ctx.max_calls <= 0:
            break
        plan, source = None, "offline"
        if not offline:
            request = StructuredRequest(
                PLANNER_SYSTEM, render_plan_prompt(ctx), InvestigationPlan, ctx
            )
            plan = _attempt(
                provider, request, f"plan:{round_}", max_attempts,
                lambda p, c=ctx: validate_plan(p, c), attempts,
            )  # fmt: skip
            source = "llm"
            if plan is None:
                fallbacks.append(f"round {round_}: {provider.name} did not produce a valid plan")
                source = "fallback"
        if plan is None:
            plan = offline_plan(ctx)
        if not plan.calls:
            break
        with duckdb.connect(str(db_path), read_only=True) as con:
            wh = Warehouse(con, tool_ctx)
            ids = []
            for call in plan.calls:
                call_id = f"c{len(executed) + 1:02d}"
                executed.append(execute(wh, call, call_id, round_))
                ids.append(call_id)
        apply_fdr(executed, tool_ctx)
        rounds.append(RoundLog(round=round_, source=source, rationale=plan.rationale, call_ids=ids))
        persist_results(db_path, triggers, executed, rounds)
        if plan.done:
            break
    if not executed:
        persist_results(db_path, triggers, executed, rounds)

    report, root_causes, facts = None, [], []
    if triggers:
        dates = {stats.start_at[:10], stats.end_at[:10]}
        with citation_connection(db_path) as con:
            facts = build_facts(con, executed, stats.experiment_id)
            rctx = ReportContext(stats, policy, triggers, executed, facts)
            validator = ReportValidator(rctx, con, dates)
            if not offline:
                request = StructuredRequest(
                    REPORTER_SYSTEM, render_report_prompt(rctx), InvestigationReport, rctx
                )
                report = _attempt(
                    provider, request, "report", max_attempts, validator.validate, attempts
                )
                if report is None:
                    fallbacks.append(f"{provider.name} did not produce a valid report")
            if report is None:
                report = offline_report(rctx)
                problems = validator.validate(report)
                if problems:
                    raise RuntimeError(f"the offline report failed validation: {problems}")
            root_causes = extract_root_causes(report, rctx)
    return InvestigationRun(
        run_id=stats.run_id,
        experiment_id=stats.experiment_id,
        triggers=triggers,
        budget=cfg.max_tool_calls,
        rounds=rounds,
        results=executed,
        report=report,
        facts=facts,
        root_causes=root_causes,
        provider=provider.name,
        model=provider.model,
        fallback_used=bool(fallbacks),
        fallback_reasons=fallbacks,
        attempts=attempts,
        checks_passed=list(CHECKS) if report else [],
    )


# --------------------------------------------------------------------------- outputs


def render_markdown(run: InvestigationRun) -> str:
    status_icon = {"supported": "✅", "refuted": "❌", "inconclusive": "❔"}
    lines = [
        f"# Investigation: {run.experiment_id}",
        "",
        f"Written by `{run.provider}` ({run.model})"
        + (f"; fallback: {'; '.join(run.fallback_reasons)}" if run.fallback_used else ""),
        "",
        "## Triggers",
        "",
    ]
    if not run.triggers:
        lines += ["No symptom needed explaining: no investigation ran.", ""]
        return "\n".join(lines)
    lines += [f"- **{t.name}** ({t.severity}): {t.reason}" for t in run.triggers]
    lines += ["", "## Findings", "", run.report.summary, ""]
    lines += ["| Hypothesis | Trigger | Status | Statement |", "|---|---|---|---|"]
    lines += [
        f"| {h.hypothesis_id} · {h.kind} | `{h.trigger}` | {status_icon[h.status]} {h.status} | "
        f"{h.statement} |"
        for h in run.report.hypotheses
    ]
    lines += ["", "## Recommended actions", ""]
    lines += [f"{i}. {a}" for i, a in enumerate(run.report.recommended_actions, start=1)]
    lines += ["", "## Plan", ""]
    by_id = {res.call_id: res for res in run.results}
    for rnd in run.rounds:
        lines.append(f"**Round {rnd.round}** ({rnd.source}): {rnd.rationale}")
        lines.append("")
        for cid in rnd.call_ids:
            call = by_id[cid].call
            args = ", ".join(a for a in (call.metric, call.dimension) if a)
            lines.append(f"- `{cid}` `{call.tool}({args})`: {call.rationale}")
        lines.append("")
    lines += ["## Evidence (every number is reproducible with its SQL)", ""]
    lines += ["| Claim | Value | SQL |", "|---|---|---|"]
    facts = {f.fact_id: f for f in run.facts}
    lines += [
        f"| {c.claim} | {facts[c.fact_id].display} | `{c.sql}` |"
        for c in run.report.citations
        if c.fact_id in facts
    ]
    lines += ["", "## Validation", "", *[f"- Passed: {c}" for c in run.checks_passed], ""]
    return "\n".join(lines)


def write_outputs(run: InvestigationRun, reports_dir: Path, db_path: Path) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "investigation.json"
    md_path = reports_dir / "investigation.md"
    json_path.write_text(run.model_dump_json(indent=2) + "\n")
    md_path.write_text(render_markdown(run))
    hypotheses = pd.DataFrame(
        [
            {**h.model_dump(exclude={"evidence"}), "evidence": ", ".join(h.evidence)}
            for h in (run.report.hypotheses if run.report else [])
        ],
        columns=[
            "hypothesis_id", "trigger", "kind", "statement", "status", "dimension", "segment",
            "evidence",
        ],
    )  # fmt: skip
    summary = pd.DataFrame(
        [
            {
                "experiment_id": run.experiment_id,
                "triggers": len(run.triggers),
                "tool_calls": len(run.results),
                "rounds": len(run.rounds),
                "root_causes": "; ".join(f"{c.trigger}: {c.label}" for c in run.root_causes),
                "provider": run.provider,
                "model": run.model,
                "fallback_used": run.fallback_used,
            }
        ]
    )
    _write_tables(db_path, {"hypotheses": hypotheses, "runs": summary})
    return json_path, md_path


def load_run(reports_dir: Path) -> InvestigationRun | None:
    path = reports_dir / "investigation.json"
    return InvestigationRun.model_validate_json(path.read_text()) if path.exists() else None


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    load_dotenv(REPO_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description="Investigate what the readout's symptoms mean.")
    parser.add_argument("--provider", help="offline | anthropic | openai | ollama")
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
        unavailable_reason = f"requested provider unavailable ({exc}); used the offline playbook"
        LOG.warning(unavailable_reason)
        provider = OfflineProvider()

    run = run_investigation(
        stats, policy, provider, settings.duckdb_path, args.max_attempts, unavailable_reason
    )
    json_path, md_path = write_outputs(run, settings.reports_dir, settings.duckdb_path)
    LOG.info("triggers: %s", ", ".join(f"{t.name} ({t.severity})" for t in run.triggers) or "none")
    LOG.info("tool calls: %d in %d round(s)", len(run.results), len(run.rounds))
    for cause in run.root_causes:
        LOG.info("root cause for %s: %s (%s)", cause.trigger, cause.label, cause.dimension)
    if run.triggers and not run.root_causes:
        LOG.info("no segment explains the symptoms: they are broad-based")
    LOG.info("wrote %s and %s", json_path, md_path)


if __name__ == "__main__":
    main()
