"""Schemas for the AI investigation: what the model may ask for, and what it must report.

Every field an LLM fills is an enum or free text: a tool, metric or dimension outside these
literals fails schema validation before anything runs, so the model can never pass SQL, a table
name or a file path to the warehouse. As with the decision memo, the JSON schema carries no
length or count limits (providers support different keyword subsets); the validators in
src/investigator.py enforce those.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.memo_schema import Citation

ToolName = Literal[
    "srm_by_dimension",
    "segment_effect",
    "effect_trend",
    "data_quality_by_variant",
    "pipeline_stage_balance",
]
MetricName = Literal[
    "conversion_rate",
    "net_order_value_per_user",
    "order_cancel_rate",
    "avg_delivery_duration_mins",
    "late_delivery_rate",
]
Dimension = Literal[
    "platform",
    "app_version",
    "city",
    "user_segment",
    "exposure_week",
    "order_type",
    "daypart",
    "order_type_x_daypart",
]
TriggerName = Literal[
    "sample_ratio_mismatch",
    "placebo",
    "primary_lift",
    "order_cancel_rate",
    "avg_delivery_duration_mins",
    "late_delivery_rate",
]
HypothesisKind = Literal[
    "segment_concentration", "pipeline_exclusion", "data_quality_imbalance", "novelty_effect"
]
Status = Literal["supported", "refuted", "inconclusive"]

USER_DIMENSIONS: tuple[str, ...] = (
    "platform",
    "app_version",
    "city",
    "user_segment",
    "exposure_week",
)
ORDER_DIMENSIONS: tuple[str, ...] = ("order_type", "daypart", "order_type_x_daypart")
USER_METRICS: tuple[str, ...] = ("conversion_rate", "net_order_value_per_user")
ORDER_METRICS: tuple[str, ...] = (
    "order_cancel_rate",
    "avg_delivery_duration_mins",
    "late_delivery_rate",
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- planning


class ToolCall(_Strict):
    tool: ToolName
    metric: MetricName | None = Field(
        description="Required by segment_effect and effect_trend; null for the other tools."
    )
    dimension: Dimension | None = Field(
        description="Required by srm_by_dimension and segment_effect; null for the other tools."
    )
    rationale: str = Field(description="One sentence: which hypothesis this call tests.")


class InvestigationPlan(_Strict):
    calls: list[ToolCall] = Field(description="Tool calls to run this round, most useful first.")
    done: bool = Field(description="True when no further calls are needed.")
    rationale: str = Field(description="One or two sentences on the plan.")


# --------------------------------------------------------------------------- reporting


class Hypothesis(_Strict):
    hypothesis_id: str = Field(description="H1, H2, ...")
    trigger: TriggerName = Field(description="The symptom this hypothesis tries to explain.")
    kind: HypothesisKind
    statement: str = Field(description="One or two sentences, numbers copied from facts.")
    status: Status
    dimension: Dimension | None = Field(
        description="For segment_concentration: the dimension searched (and of the root cause)."
    )
    segment: str | None = Field(
        description="For a supported segment_concentration: the root-cause segment, exactly as "
        "it appears in the tool results; otherwise null."
    )
    evidence: list[str] = Field(description="fact_ids of the facts that decide the status.")


class InvestigationReport(_Strict):
    summary: str = Field(description="Three or four plain sentences, numbers copied from facts.")
    hypotheses: list[Hypothesis] = Field(description="At least one hypothesis per trigger.")
    recommended_actions: list[str] = Field(description="One to four concrete actions.")
    citations: list[Citation] = Field(description="At least two facts backing the summary.")


# --------------------------------------------------------------------------- requests


@dataclass(frozen=True)
class StructuredRequest:
    """A prompt pair plus the schema to return. Hosted LLMs use the prompts; the offline
    playbook and the scripted test providers read `context`."""

    system: str
    user: str
    schema: type[BaseModel]
    context: Any = None
    repair_feedback: tuple[str, ...] = field(default_factory=tuple)

    def with_repair(self, issues: list[str]) -> StructuredRequest:
        feedback = (
            "\n\nYour previous answer was rejected by the validator. Fix every issue and return "
            "a complete answer:\n" + "\n".join(f"- {issue}" for issue in issues)
        )
        return replace(self, user=self.user + feedback, repair_feedback=tuple(issues))
