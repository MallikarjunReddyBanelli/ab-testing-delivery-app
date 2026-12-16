"""Pre-registered decision policy: thresholds, guardrail classification and hard rules.

Everything here is deterministic. The AI agent may only pick among the decisions this module
allows, so the rules that protect the business (never ship on a broken experiment or a
guardrail breach) are enforced in code, not in a prompt.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from src.config import get_settings

GuardrailStatus = Literal["pass", "warn", "breach"]
Direction = Literal["increase_is_bad", "decrease_is_bad"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SRMSpec(_Strict):
    p_value_threshold: float = Field(gt=0, lt=1)


class PrimaryMetricSpec(_Strict):
    name: str
    estimator: Literal["raw", "cuped"] = "cuped"


class GuardrailSpec(_Strict):
    label: str
    direction: Direction
    tolerance: float = Field(gt=0)
    unit: Literal["rate", "mins", "usd", "count"]


class DecisionPolicy(_Strict):
    version: int
    alpha: float = Field(gt=0, lt=1)
    power: float = Field(gt=0, lt=1)
    srm: SRMSpec
    primary_metric: PrimaryMetricSpec
    guardrails: dict[str, GuardrailSpec]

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
