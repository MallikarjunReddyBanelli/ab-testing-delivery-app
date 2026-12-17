"""Schemas shared by the AI decision agent and its providers.

`DecisionMemo` is the structured output every provider must return. It deliberately carries no
length or count constraints in its JSON schema (providers' structured-output modes support
different keyword subsets); those limits are enforced by the validator in src/ai_readout.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from src.decision_policy import PolicyVerdict
    from src.stats_engine import AnalysisResult

FactUnit = Literal[
    "rate", "pp", "pct", "share", "usd", "usd_diff", "mins", "mins_diff",
    "count", "p_value", "number", "days",
]  # fmt: skip
RiskMetric = Literal[
    "order_cancel_rate", "avg_delivery_duration_mins", "late_delivery_rate", "sample_ratio_mismatch"
]  # fmt: skip


class Fact(BaseModel):
    """One number the memo may use, with the SQL that reproduces it from the warehouse."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fact_id: str
    label: str
    value: float
    unit: FactUnit
    display: str
    sql: str


class EvidencePack(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    experiment_name: str
    hypothesis: str
    control: str
    treatment: str
    start_date: str
    end_date: str
    facts: list[Fact]

    def get(self, fact_id: str) -> Fact:
        for fact in self.facts:
            if fact.fact_id == fact_id:
                return fact
        raise KeyError(fact_id)

    def has(self, fact_id: str) -> bool:
        return any(f.fact_id == fact_id for f in self.facts)


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact_id: str = Field(description="The `fact_id` of a fact in the evidence pack.")
    claim: str = Field(description="One short sentence stating what the fact shows.")
    value: float = Field(description="The fact's `value`, copied exactly.")
    sql: str = Field(description="The fact's `sql`, copied verbatim.")


class GuardrailRisk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric: RiskMetric = Field(description="Guardrail metric, or `sample_ratio_mismatch`.")
    status: Literal["pass", "warn", "breach", "fail"] = Field(
        description="Status exactly as given in the evidence (SRM uses pass/fail)."
    )
    severity: Literal["low", "medium", "high"]
    explanation: str = Field(description="One or two sentences, numbers copied from facts.")


class DecisionMemo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["ship", "iterate", "rollback"] = Field(
        description="Must be one of the policy's allowed decisions."
    )
    headline: str = Field(description="One line, under 160 characters.")
    executive_summary: str = Field(description="Plain-language summary, under 1,200 characters.")
    guardrail_risks: list[GuardrailRisk] = Field(
        description="One entry per guardrail and one for the sample ratio mismatch check."
    )
    reliability_notes: str = Field(
        description=(
            "Two or three sentences on whether the result can be trusted: robustness checks, "
            "sequential (always-valid) monitoring, peeking risk, multiple-testing corrections "
            "or power, with numbers copied from facts. Under 900 characters."
        )
    )
    investigation_summary: str = Field(
        description=(
            "One or two sentences on what the automated investigation found. Name every root "
            "cause it identified; if it found none, say the shift is broad-based. Under 700 "
            "characters."
        )
    )
    next_steps: list[str] = Field(description="One to four concrete next steps.")
    citations: list[Citation] = Field(description="At least three facts backing the memo.")
    confidence: Literal["high", "medium", "low"]


@dataclass(frozen=True)
class ReadoutRequest:
    """Everything a provider needs. LLM providers use the prompts; the offline writer uses the
    structured fields directly."""

    system: str
    user: str
    evidence: EvidencePack
    verdict: PolicyVerdict
    stats: AnalysisResult
    repair_feedback: tuple[str, ...] = field(default_factory=tuple)
    investigation: Any = None  # src.investigator.InvestigationRun, when one ran

    def with_repair(self, issues: list[str]) -> ReadoutRequest:
        feedback = (
            "\n\nYour previous memo was rejected by the validator. Fix every issue and return "
            "a complete memo:\n" + "\n".join(f"- {issue}" for issue in issues)
        )
        return replace(self, user=self.user + feedback, repair_feedback=tuple(issues))
