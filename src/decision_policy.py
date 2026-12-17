"""Pre-registered decision policy: thresholds, guardrail classification and hard rules.

Everything here is deterministic. The AI agent may only pick among the decisions this module
allows, so the rules that protect the business (never ship on a broken experiment or a
guardrail breach) are enforced in code, not in a prompt.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import get_settings

if TYPE_CHECKING:
    from src.stats_engine import AnalysisResult

GuardrailStatus = Literal["pass", "warn", "breach"]
Direction = Literal["increase_is_bad", "decrease_is_bad"]
Decision = Literal["ship", "iterate", "rollback"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SRMSpec(_Strict):
    p_value_threshold: float = Field(gt=0, lt=1)


class PrimaryMetricSpec(_Strict):
    name: str
    estimator: Literal["raw", "cuped"] = "cuped"
    planned_effect: float = Field(gt=0)


class GuardrailSpec(_Strict):
    label: str
    direction: Direction
    tolerance: float = Field(gt=0)
    unit: Literal["rate", "mins", "usd", "count"]


class MultipleTestingSpec(_Strict):
    secondary: Literal["holm"] = "holm"
    exploratory: Literal["fdr_bh"] = "fdr_bh"


class SequentialSpec(_Strict):
    method: Literal["msprt"] = "msprt"
    mixing_sd: dict[str, float]
    peeking_simulations: int = Field(ge=100)
    seed: int


ReliabilityCheck = Literal["bootstrap", "raw_direction", "placebo", "sequential"]


class ReliabilitySpec(_Strict):
    bootstrap_resamples: int = Field(ge=100)
    seed: int
    winsorize_quantile: float = Field(gt=0.5, lt=1)
    ship_requires: list[ReliabilityCheck]


class InvestigationSpec(_Strict):
    max_tool_calls: int = Field(ge=1, le=40)
    max_calls_per_round: int = Field(ge=1, le=40)
    max_rounds: int = Field(ge=1, le=4)
    surprising_lift_multiple: float = Field(gt=1)
    min_segment_size: int = Field(ge=1)


class DecisionPolicy(_Strict):
    version: int
    alpha: float = Field(gt=0, lt=1)
    power: float = Field(gt=0, lt=1)
    srm: SRMSpec
    primary_metric: PrimaryMetricSpec
    guardrails: dict[str, GuardrailSpec]
    multiple_testing: MultipleTestingSpec
    sequential: SequentialSpec
    reliability: ReliabilitySpec
    investigation: InvestigationSpec

    @model_validator(mode="after")
    def _mixing_sd_covers_monitored_metrics(self) -> DecisionPolicy:
        missing = {self.primary_metric.name, *self.guardrails} - set(self.sequential.mixing_sd)
        if missing:
            raise ValueError(f"sequential.mixing_sd is missing {sorted(missing)}")
        return self

    @property
    def ci_level(self) -> float:
        return 1 - self.alpha


def load_policy(path: Path | None = None) -> DecisionPolicy:
    path = path or get_settings().policy_path
    return DecisionPolicy.model_validate(yaml.safe_load(path.read_text()))


def classify_guardrail(
    abs_diff: float, p_value: float, tolerance: float, direction: Direction, alpha: float
) -> GuardrailStatus:
    """breach: significant harm >= tolerance; warn: significant harm, or harm >= tolerance."""
    harm = abs_diff if direction == "increase_is_bad" else -abs_diff
    significant_harm = harm > 0 and p_value < alpha
    if significant_harm and harm >= tolerance:
        return "breach"
    if significant_harm or harm >= tolerance:
        return "warn"
    return "pass"


class PolicyVerdict(_Strict):
    """What the evidence allows. The AI agent must choose a decision from `allowed`."""

    recommended: Decision
    allowed: list[Decision]
    blocked: list[Decision]
    rule: str
    reasons: list[str]
    srm_passed: bool
    primary_metric: str
    primary_estimator: str
    primary_effect: Literal["positive", "negative", "inconclusive"]
    guardrail_breaches: list[str]
    guardrail_warnings: list[str]
    robustness_failures: list[str] = []


ALL_DECISIONS: tuple[Decision, ...] = ("ship", "iterate", "rollback")


def evaluate_policy(result: AnalysisResult, policy: DecisionPolicy) -> PolicyVerdict:
    """Apply the hard rules, in priority order. Reasons are deliberately free of numbers: the
    numbers live in the evidence pack, where every one of them is backed by SQL.

    1. srm_failed          -> iterate   (the readout cannot be trusted)
    2. guardrail_breach    -> rollback  (significant harm beyond tolerance)
    3. primary_negative    -> rollback
    4. primary_not_robust  -> iterate   (a win that fails a required robustness check)
    5. primary_positive    -> ship
    6. primary_inconclusive-> iterate
    """
    primary = result.get(policy.primary_metric.name, policy.primary_metric.estimator)
    breaches = [g.metric for g in result.guardrails if g.guardrail_status == "breach"]
    warnings = [g.metric for g in result.guardrails if g.guardrail_status == "warn"]
    labels = {g.metric: g.label.lower() for g in result.guardrails}
    if primary.significant:
        effect = "positive" if primary.abs_diff > 0 else "negative"
    else:
        effect = "inconclusive"

    if not result.srm.passed:
        rule, recommended, allowed = "srm_failed", "iterate", ["iterate", "rollback"]
        reasons = [
            "Sample ratio mismatch: the observed split differs from the configured allocation, "
            "so assignment or logging is broken and no metric can be trusted.",
            "Fix the root cause and re-run the experiment before deciding.",
        ]
    elif breaches:
        rule, recommended, allowed = "guardrail_breach", "rollback", ["rollback", "iterate"]
        reasons = [
            f"Guardrail breach on {', '.join(labels[m] for m in breaches)}: a statistically significant "
            "degradation larger than the pre-registered tolerance."
        ]
    elif effect == "negative":
        rule, recommended, allowed = "primary_negative", "rollback", ["rollback", "iterate"]
        reasons = ["The primary metric is significantly worse in treatment."]
    elif effect == "positive" and not result.reliability.robust:
        rule, recommended, allowed = "primary_not_robust", "iterate", ["iterate", "rollback"]
        failed = ", ".join(c.replace("_", " ") for c in result.reliability.failed_checks)
        reasons = [
            "The primary metric improved significantly, but the win does not survive every "
            f"pre-registered robustness check (failed: {failed}).",
            "A result that depends on how it is measured is not ready to ship.",
        ]
    elif effect == "positive":
        rule, recommended, allowed = "primary_positive", "ship", ["ship", "iterate"]
        reasons = [
            "The primary metric improved significantly, the win survives every pre-registered "
            "robustness check, and no guardrail is breached."
        ]
        if warnings:
            reasons.append(
                f"Monitor after launch: {' and '.join(labels[m] for m in warnings)} moved the wrong way "
                "but stayed within tolerance."
            )
    else:
        rule, recommended, allowed = "primary_inconclusive", "iterate", ["iterate", "rollback"]
        reasons = ["No significant effect on the primary metric: there is no evidence to ship."]

    return PolicyVerdict(
        recommended=recommended,
        allowed=allowed,
        blocked=[d for d in ALL_DECISIONS if d not in allowed],
        rule=rule,
        reasons=reasons,
        srm_passed=result.srm.passed,
        primary_metric=primary.metric,
        primary_estimator=primary.estimator,
        primary_effect=effect,
        guardrail_breaches=breaches,
        guardrail_warnings=warnings,
        robustness_failures=list(result.reliability.failed_checks),
    )
