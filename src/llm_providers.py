"""Providers that turn a ReadoutRequest into a schema-validated DecisionMemo.

* anthropic: Claude via `messages.parse(output_format=DecisionMemo)` (native structured output)
* openai:    `responses.parse(text_format=DecisionMemo)` (strict JSON schema)
* ollama:    a local model via `/api/chat` with `format=<JSON schema>`
* offline:   a deterministic writer that needs no network or key. It is the default, the
             fallback whenever an LLM fails validation, and the reference the evals compare to.

Every provider returns a parsed `DecisionMemo` from `generate()`, and any other schema (the
investigation's plans and reports) from `complete()`. Validators then check the content
(policy, citations, grounding) independently of which model wrote it.
"""

from __future__ import annotations

import os
from typing import Any, Protocol, TypeVar

import httpx2
from pydantic import BaseModel

from src.investigation_schema import StructuredRequest
from src.memo_schema import Citation, DecisionMemo, EvidencePack, GuardrailRisk, ReadoutRequest

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-5.5",
    "ollama": "llama3.1",
    "offline": "deterministic-template-v1",
}


class ProviderError(RuntimeError):
    """The provider answered, but not with a usable memo."""


class ProviderUnavailable(RuntimeError):
    """The provider cannot be used at all (no API key, server not running, ...)."""


class LLMProvider(Protocol):
    name: str
    model: str

    def generate(self, request: ReadoutRequest) -> DecisionMemo: ...

    def complete(self, request: StructuredRequest) -> BaseModel: ...


# --------------------------------------------------------------------------- hosted LLMs


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str | None = None, client: Any | None = None, timeout: float = 120.0):
        self.model = model or DEFAULT_MODELS["anthropic"]
        if client is None:
            api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
            if not api_key:
                raise ProviderUnavailable("ANTHROPIC_API_KEY is not set")
            import anthropic

            client = anthropic.Anthropic(api_key=api_key, timeout=timeout, max_retries=2)
        self._client = client

    def generate(self, request: ReadoutRequest) -> DecisionMemo:
        return self._parse(request.system, request.user, DecisionMemo)

    def complete(self, request: StructuredRequest) -> BaseModel:
        return self._parse(request.system, request.user, request.schema)

    def _parse(self, system: str, user: str, schema: type[T]) -> T:
        response = self._client.messages.parse(
            model=self.model,
            max_tokens=8192,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
        )
        parsed = response.parsed_output
        if parsed is None:
            raise ProviderError(f"no structured output (stop_reason={response.stop_reason})")
        return parsed


class OpenAIProvider:
    name = "openai"

    def __init__(self, model: str | None = None, client: Any | None = None, timeout: float = 120.0):
        self.model = model or DEFAULT_MODELS["openai"]
        if client is None:
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not api_key:
                raise ProviderUnavailable("OPENAI_API_KEY is not set")
            import openai

            client = openai.OpenAI(api_key=api_key, timeout=timeout, max_retries=2)
        self._client = client

    def generate(self, request: ReadoutRequest) -> DecisionMemo:
        return self._parse(request.system, request.user, DecisionMemo)

    def complete(self, request: StructuredRequest) -> BaseModel:
        return self._parse(request.system, request.user, request.schema)

    def _parse(self, system: str, user: str, schema: type[T]) -> T:
        response = self._client.responses.parse(
            model=self.model,
            instructions=system,
            input=user,
            text_format=schema,
        )
        parsed = response.output_parsed
        if parsed is None:
            raise ProviderError("no structured output in the response")
        return parsed


class OllamaProvider:
    name = "ollama"

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        client: httpx2.Client | None = None,
        timeout: float = 600.0,
    ):
        self.model = model or DEFAULT_MODELS["ollama"]
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self._client = client or httpx2.Client(timeout=timeout)

    def generate(self, request: ReadoutRequest) -> DecisionMemo:
        return self._parse(request.system, request.user, DecisionMemo)

    def complete(self, request: StructuredRequest) -> BaseModel:
        return self._parse(request.system, request.user, request.schema)

    def _parse(self, system: str, user: str, schema: type[T]) -> T:
        payload = {
            "model": self.model,
            "stream": False,
            "format": schema.model_json_schema(),
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        try:
            response = self._client.post(f"{self.host}/api/chat", json=payload)
        except httpx2.ConnectError as exc:
            raise ProviderUnavailable(f"Ollama is not reachable at {self.host}") from exc
        response.raise_for_status()
        return schema.model_validate_json(response.json()["message"]["content"])


# --------------------------------------------------------------------------- offline writer


class OfflineProvider:
    """Deterministic memo writer. Every number it writes is a fact's `display` string."""

    name = "offline"

    def __init__(self, model: str | None = None):
        self.model = DEFAULT_MODELS["offline"]

    def generate(self, request: ReadoutRequest) -> DecisionMemo:
        return write_offline_memo(request)

    def complete(self, request: StructuredRequest) -> BaseModel:
        raise ProviderError(
            "the offline provider has no free-form completion; the investigator uses its "
            "deterministic playbook instead"
        )


CONSEQUENCES = {
    "order_cancel_rate": (
        "A conversion gain that turns into canceled orders costs refunds, courier time and "
        "customer trust."
    ),
    "avg_delivery_duration_mins": "Slower deliveries erode the very promise the badge makes.",
    "late_delivery_rate": (
        "Missing the promised window more often breaks the badge's promise and drives refunds."
    ),
}


def write_offline_memo(request: ReadoutRequest) -> DecisionMemo:
    ev, verdict, stats = request.evidence, request.verdict, request.stats

    def d(fact_id: str) -> str:
        return ev.get(fact_id).display

    def p(fact_id: str) -> str:
        shown = d(fact_id)
        return f"p < {shown[1:]}" if shown.startswith("<") else f"p = {shown}"

    pm, pe = verdict.primary_metric, verdict.primary_estimator
    key = f"{pm}.{pe}"
    c, t = stats.control, stats.treatment
    primary = (
        f"{d(f'{key}.abs_diff')} (95% CI {d(f'{key}.abs_ci_low')} to "
        f"{d(f'{key}.abs_ci_high')}, {p(f'{key}.p_value')})"
    )
    guardrails = stats.guardrails
    labels = {g.metric: g.label for g in guardrails}

    def lower_first(text: str) -> str:
        return text[:1].lower() + text[1:]

    def guardrail_short(metric: str) -> str:
        return (
            f"{lower_first(labels[metric])} {d(f'{metric}.raw.abs_diff')} "
            f"(tolerance {d(f'{metric}.tolerance')})"
        )

    def guardrail_detail(metric: str) -> str:
        base = f"{metric}.raw"
        return (
            f"{labels[metric]} {d(f'{c}.{metric}')} → {d(f'{t}.{metric}')} "
            f"({d(f'{base}.abs_diff')}, 95% CI {d(f'{base}.abs_ci_low')} to "
            f"{d(f'{base}.abs_ci_high')}; tolerance {d(f'{metric}.tolerance')})"
        )

    cite = [f"{key}.abs_diff", f"{key}.p_value", f"{c}.{pm}", f"{t}.{pm}", "srm.p_value"]
    failing_segments = [s for s in stats.srm_segments if not s.passed]
    causes = {cause.trigger: cause for cause in _root_causes(request)}

    if verdict.rule == "srm_failed":
        seg_text = "The imbalance is not concentrated in a single platform."
        if failing_segments:
            worst = min(failing_segments, key=lambda s: s.p_value)
            seg_id = f"srm.{worst.scope}.{worst.segment}"
            seg_text = (
                f"The gap is concentrated on {worst.segment} ({p(f'{seg_id}.p_value')}), which "
                "points to an exposure-logging fault rather than chance."
            )
            cite.append(f"{seg_id}.p_value")
        headline = (
            "Do not decide yet: the sample ratio mismatch check failed, so this readout cannot "
            "be trusted"
        )
        summary = (
            f"The experiment targets a {d('srm.expected_treatment_share')} treatment share, but "
            f"treatment received {d('srm.observed_treatment_share')} of the "
            f"{d('experiment.users_analyzed')} analysed users (chi-square {p('srm.p_value')}, "
            f"failing threshold {d('policy.srm_p_value_threshold')}). {seg_text} Users missing "
            "from one arm are not missing at random, so every metric is biased: the apparent "
            f"conversion lift of {d(f'{pm}.raw.abs_diff')} cannot be trusted. Fix the logging, "
            "confirm the split with an A/A test, and re-run before deciding."
        )
        srm_cause = causes.get("sample_ratio_mismatch")
        next_steps = [
            f"Fix the exposure logging on {srm_cause.label}, which the investigation isolated as "
            "the source of the mismatch."
            if srm_cause
            else "Find and fix the exposure-logging fault, starting with the platform where the "
            "imbalance is concentrated.",
            "Run an A/A test to confirm the traffic split is clean.",
            "Re-run the experiment with the fixed logging, then decide.",
        ]
        cite += [
            "srm.observed_treatment_share",
            "srm.expected_treatment_share",
            f"{pm}.raw.abs_diff",
        ]
        confidence = "low"
    elif verdict.rule == "guardrail_breach":
        breach = verdict.guardrail_breaches[0]
        base = f"{breach}.raw"
        headline = (
            f"Roll back: {lower_first(labels[breach])} rose {d(f'{base}.abs_diff')}, past the "
            f"{d(f'{breach}.tolerance')} tolerance"
        )
        summary = (
            f"Checkout conversion moved {primary}, but {lower_first(labels[breach])} rose from "
            f"{d(f'{c}.{breach}')} to {d(f'{t}.{breach}')} ({d(f'{base}.abs_diff')}, 95% CI "
            f"{d(f'{base}.abs_ci_low')} to {d(f'{base}.abs_ci_high')}, {p(f'{base}.p_value')}), "
            f"beyond the pre-registered tolerance of {d(f'{breach}.tolerance')}. "
            f"{CONSEQUENCES[breach]} The sample ratio check passed ({p('srm.p_value')}), so the "
            "harm is real, not a logging artefact."
        )
        breach_cause = causes.get(breach)
        next_steps = [
            "Turn the ETA-promise badge off for all users.",
            f"Make the promised window capacity-aware for {breach_cause.label}, where the "
            "investigation localised the harm, before re-testing."
            if breach_cause
            else f"Investigate why the promise raises {lower_first(labels[breach])}, for example "
            "promised windows that couriers cannot meet.",
            "Redesign the treatment and re-test it against the same guardrails.",
        ]
        cite += [
            f"{c}.{breach}",
            f"{t}.{breach}",
            f"{base}.abs_diff",
            f"{base}.p_value",
            f"{breach}.tolerance",
        ]
        confidence = "high"
    elif verdict.rule == "primary_negative":
        headline = f"Roll back: checkout conversion fell {d(f'{key}.abs_diff')} in treatment"
        summary = (
            f"Checkout conversion fell from {d(f'{c}.{pm}')} to {d(f'{t}.{pm}')}; the "
            f"pre-registered estimate is {primary}. The sample ratio check passed "
            f"({p('srm.p_value')}), so the drop is real. Roll the badge back."
        )
        next_steps = [
            "Turn the ETA-promise badge off for all users.",
            "Review session recordings and survey feedback to learn why the promise deters orders.",
        ]
        confidence = "high"
    elif verdict.rule == "primary_not_robust":
        failed = ", ".join(c.replace("_", " ") for c in verdict.robustness_failures)
        headline = (
            f"Iterate: checkout conversion rose {d(f'{key}.abs_diff')}, but the win fails a "
            "pre-registered robustness check"
        )
        summary = (
            f"Checkout conversion moved {primary}, which passes the pre-registered test, but the "
            "policy only ships a win that survives every required robustness check, and this one "
            f"fails: {failed}. The sample ratio check passed ({p('srm.p_value')}). A result that "
            "depends on how it is measured is not ready to ship."
        )
        next_steps = [
            "Do not ship yet: find out why the result depends on how it is measured.",
            "Extend or re-run the experiment, then re-check the robustness table before deciding.",
        ]
        confidence = "low"
    elif verdict.rule == "primary_positive":
        vr = (
            d(f"{pm}.cuped.variance_reduction")
            if ev.has(f"{pm}.cuped.variance_reduction")
            else None
        )
        cuped_text = (
            f" CUPED used each user's pre-experiment order frequency and cut the variance by {vr}."
            if vr
            else ""
        )
        guardrail_text = "; ".join(guardrail_short(g.metric) for g in guardrails)
        warn_labels = [lower_first(labels[m]) for m in verdict.guardrail_warnings]
        monitor_text = (
            f" Watch {' and '.join(warn_labels)}: they moved the wrong way but stayed within "
            "tolerance."
            if warn_labels
            else ""
        )
        headline = (
            f"Ship: the ETA promise lifts checkout conversion by {d(f'{key}.abs_diff')} with no "
            "guardrail breached"
        )
        summary = (
            f"Over {d('experiment.duration_days')}, {d('experiment.users_analyzed')} users were "
            "split between the standard ETA text and the ETA-promise badge, and the sample "
            f"ratio check passed ({p('srm.p_value')}). Checkout conversion rose from "
            f"{d(f'{c}.{pm}')} to {d(f'{t}.{pm}')}; the pre-registered CUPED estimate is "
            f"{primary}.{cuped_text} Guardrails: {guardrail_text}.{monitor_text}"
        )
        next_steps = ["Roll the ETA-promise badge out to all users behind the feature flag."]
        if warn_labels:
            next_steps.append(
                f"Monitor {' and '.join(warn_labels)} daily after launch against their "
                "guardrail tolerances."
            )
        next_steps.append(
            "Check courier capacity before peak hours, when the promise is hardest to keep."
        )
        cite += [f"{key}.abs_ci_low", f"{key}.abs_ci_high"]
        if vr:
            cite.append(f"{pm}.cuped.variance_reduction")
        cite += [f"{g.metric}.raw.abs_diff" for g in guardrails]
        strong = stats.get(pm, pe).p_value < 0.01 and not verdict.guardrail_warnings
        confidence = "high" if strong else "medium"
    else:  # primary_inconclusive
        mde_id = f"{key}.mde_abs"
        mde_text = (
            f" At this sample size the test could only detect effects of about {d(mde_id)} "
            f"with {d('policy.power')} power."
            if ev.has(mde_id)
            else ""
        )
        headline = f"Iterate: no detectable effect on checkout conversion ({d(f'{key}.abs_diff')})"
        summary = (
            f"Over {d('experiment.duration_days')}, checkout conversion moved from "
            f"{d(f'{c}.{pm}')} to {d(f'{t}.{pm}')}; the pre-registered CUPED estimate is "
            f"{primary}, so there is no evidence of an effect.{mde_text} The sample ratio check "
            f"passed ({p('srm.p_value')}). Do not ship on this evidence."
        )
        next_steps = [
            "Do not ship: the effect is too small to detect with this traffic.",
            "Strengthen the treatment, or extend the test until it can detect the effect you care about.",
        ]
        if ev.has(mde_id):
            cite.append(mde_id)
        confidence = "medium"

    risks = [
        GuardrailRisk(
            metric=g.metric,
            status=g.guardrail_status,
            severity={"breach": "high", "warn": "medium", "pass": "low"}[g.guardrail_status],
            explanation=guardrail_detail(g.metric) + ".",
        )
        for g in guardrails
    ]
    risks.append(
        GuardrailRisk(
            metric="sample_ratio_mismatch",
            status="pass" if stats.srm.passed else "fail",
            severity="low" if stats.srm.passed else "high",
            explanation=(
                f"Observed treatment share {d('srm.observed_treatment_share')} against a "
                f"{d('srm.expected_treatment_share')} target ({p('srm.p_value')}; the check "
                f"fails below {d('policy.srm_p_value_threshold')})."
            ),
        )
    )
    notes, note_facts = reliability_notes(request, d, p)
    cite += note_facts
    findings, finding_facts = investigation_summary(request, d, p, labels_all(stats))
    cite += finding_facts
    citations = [_citation(ev, fact_id) for fact_id in dict.fromkeys(cite)]
    return DecisionMemo(
        decision=verdict.recommended,
        headline=headline,
        executive_summary=summary,
        guardrail_risks=risks,
        reliability_notes=notes,
        investigation_summary=findings,
        next_steps=next_steps,
        citations=citations,
        confidence=confidence,
    )


def _root_causes(request: ReadoutRequest) -> list:
    """One root cause per trigger, the investigation's first (mirrors ai_readout)."""
    run = request.investigation
    if run is None:
        return []
    return list({c.trigger: c for c in reversed(run.root_causes)}.values())[::-1]


def labels_all(stats) -> dict[str, str]:
    return {m.metric: m.label for m in stats.metrics}


def investigation_summary(request: ReadoutRequest, d, p, labels: dict[str, str]):
    """The memo's account of the automated investigation, and the facts it rests on."""
    run = request.investigation
    ev = request.evidence
    if run is None or not run.triggers or not ev.has("investigation.tool_calls"):
        return "No investigation was triggered: nothing in the readout needed explaining.", []

    def q(fact_id: str) -> str:
        shown = d(fact_id)
        return f"q < {shown[1:]}" if shown.startswith("<") else f"q = {shown}"

    facts = ["investigation.tool_calls"]
    found = []
    for cause in _root_causes(request):
        base = f"investigation.{cause.trigger}"
        if cause.kind == "srm":
            found.append(
                f"localised the sample ratio mismatch to {cause.label}: treatment received "
                f"{d(f'{base}.treatment_share')} of its users ({q(f'{base}.q_value')}), while "
                f"all other traffic is balanced ({p(f'{base}.complement_p_value')})"
            )
            facts += [f"{base}.treatment_share", f"{base}.q_value", f"{base}.complement_p_value"]
        else:
            found.append(
                f"traced the {labels[cause.metric].lower()} change to {cause.label}: "
                f"{d(f'{base}.abs_diff')} (95% CI {d(f'{base}.ci_low')} to {d(f'{base}.ci_high')}, "
                f"{q(f'{base}.q_value')}), against {d(f'{base}.complement_abs_diff')} everywhere "
                "else"
            )
            facts += [f"{base}.abs_diff", f"{base}.q_value", f"{base}.complement_abs_diff"]
    explained = {c.trigger for c in _root_causes(request)}
    broad = [
        labels[t.metric].lower()
        for t in run.triggers
        if t.metric and t.name not in explained and t.name != "primary_lift"
    ]
    calls = d("investigation.tool_calls")
    if found:
        text = f"The automated investigation ({calls} tool calls) " + "; it ".join(found) + "."
        if broad:
            text += (
                f" {' and '.join(broad).capitalize()} moved broadly, with no segment standing out "
                "after false-discovery control."
            )
    else:
        symptoms = " and ".join(broad) or "the flagged symptoms"
        text = (
            f"The automated investigation ran {calls} tool calls on {symptoms} and found no "
            "segment that stands out after false-discovery control: the shift is broad-based."
        )
    return text, facts


def reliability_notes(request: ReadoutRequest, d, p) -> tuple[str, list[str]]:
    """The memo's reliability paragraph for the rule that fired, and the facts it rests on."""
    ev, verdict, stats = request.evidence, request.verdict, request.stats
    pm, pe = verdict.primary_metric, verdict.primary_estimator
    seq = f"sequential.{pm}.{pe}"
    placebo = "placebo.pre_period_conversion"
    facts: list[str] = []

    def use(*fact_ids: str) -> None:
        facts.extend(fact_ids)

    peeking = (
        f"a naive z-test checked every day raises false alarms in {d('peeking.naive_fpr')} of "
        f"A/A simulations, the always-valid test in {d('peeking.always_valid_fpr')}"
    )
    use("peeking.naive_fpr", "peeking.always_valid_fpr")
    placebo_clean = all(c.passed for c in stats.reliability.placebo)
    placebo_text = f"{d(f'{placebo}.abs_diff')}, {p(f'{placebo}.p_value_adjusted')} Holm-adjusted"

    if verdict.rule == "primary_positive":
        first = f"{seq}.first_always_valid_significant_day"
        early = f" and could have been called after {d(first)}" if ev.has(first) else ""
        text = (
            "The win is robust: the bootstrap interval of the CUPED estimate "
            f"({d('bootstrap.primary.ci_low')} to {d('bootstrap.primary.ci_high')}) agrees, and "
            f"the pre-period placebo finds no difference before launch ({placebo_text}). The "
            f"always-valid sequential test also rejects ({p(f'{seq}.always_valid_p_value')}){early}, "
            f"so the result holds even with daily checking; {peeking}. "
            f"{d('secondary.significant_holm')} of {d('secondary.metrics')} secondary metrics stay "
            "significant after Holm's correction."
        )
        use("bootstrap.primary.ci_low", "bootstrap.primary.ci_high", f"{placebo}.p_value_adjusted")
        use(f"{seq}.always_valid_p_value", "secondary.significant_holm", "secondary.metrics")
        if ev.has(first):
            use(first)
    elif verdict.rule == "primary_not_robust":
        parts = []
        failures = set(verdict.robustness_failures)
        if "bootstrap" in failures:
            parts.append(
                "the bootstrap interval of the CUPED estimate "
                f"({d('bootstrap.primary.ci_low')} to {d('bootstrap.primary.ci_high')}) does not "
                "support it"
            )
            use("bootstrap.primary.ci_low", "bootstrap.primary.ci_high")
        if "raw_direction" in failures:
            parts.append(
                f"the unadjusted difference ({d(f'{pm}.raw.abs_diff')}) points the other way"
            )
            use(f"{pm}.raw.abs_diff")
        if "placebo" in failures:
            parts.append(f"the arms already differed before the experiment ({placebo_text})")
            use(f"{placebo}.abs_diff", f"{placebo}.p_value_adjusted")
        if "sequential" in failures:
            parts.append(
                f"the always-valid test does not reject ({p(f'{seq}.always_valid_p_value')})"
            )
            use(f"{seq}.always_valid_p_value")
        text = (
            "The win does not survive the pre-registered robustness checks: "
            + "; ".join(parts)
            + f". For reference, {peeking}."
        )
    elif verdict.rule == "srm_failed":
        if placebo_clean:
            text = (
                f"The pre-period placebo shows no difference ({placebo_text}), but users missing "
                "from one arm still bias every metric, and no robustness check can repair a "
                "broken assignment."
            )
        else:
            text = (
                "The pre-period placebo confirms the bias: the arms already differed before the "
                f"experiment started ({placebo_text}), so the users who are missing were not "
                "missing at random. No robustness check can repair a broken assignment."
            )
        use(f"{placebo}.abs_diff", f"{placebo}.p_value_adjusted")
    elif verdict.rule == "guardrail_breach":
        breach = verdict.guardrail_breaches[0]
        seq_g = f"sequential.{breach}.raw"
        day = f"{seq_g}.first_always_valid_breach_day"
        flagged = (
            f" and would have flagged it after {d(day)}, against a planned run of "
            f"{d('experiment.duration_days')}"
            if ev.has(day)
            else ""
        )
        text = (
            "The breach is not a monitoring artefact: the always-valid test, which stays valid "
            f"under daily checks, confirms it ({p(f'{seq_g}.always_valid_p_value')}){flagged}. "
            f"A sequential guardrail would have stopped the harm early; {peeking}. The pre-period "
            f"placebo is {'clean' if placebo_clean else 'not clean'} ({placebo_text})."
        )
        use(f"{seq_g}.always_valid_p_value", f"{placebo}.p_value_adjusted")
        if ev.has(day):
            use(day, "experiment.duration_days")
    elif verdict.rule == "primary_negative":
        text = (
            f"The drop holds under the always-valid test ({p(f'{seq}.always_valid_p_value')}) and "
            f"the bootstrap ({d('bootstrap.primary.ci_low')} to {d('bootstrap.primary.ci_high')}); "
            f"the pre-period placebo is {'clean' if placebo_clean else 'not clean'} ({placebo_text})."
        )
        use(f"{seq}.always_valid_p_value", "bootstrap.primary.ci_low", "bootstrap.primary.ci_high")
    else:  # primary_inconclusive
        naive_day = f"{seq}.first_naive_significant_day"
        crossed = (
            f" On this experiment a naive daily check crossed p < 0.05 after {d(naive_day)}: a "
            "false alarm the always-valid test did not raise."
            if ev.has(naive_day)
            else ""
        )
        text = (
            "The null result is informative, not underpowered: with CUPED the test had "
            f"{d('power.cuped.power_at_planned_effect')} power to detect the planned "
            f"{d('policy.planned_effect')} lift. The always-valid test agrees there is no effect "
            f"({p(f'{seq}.always_valid_p_value')}); {peeking}.{crossed}"
        )
        use("power.cuped.power_at_planned_effect", "policy.planned_effect")
        use(f"{seq}.always_valid_p_value")
        if ev.has(naive_day):
            use(naive_day)
    return text, facts


def _citation(ev: EvidencePack, fact_id: str) -> Citation:
    fact = ev.get(fact_id)
    return Citation(
        fact_id=fact.fact_id,
        claim=f"{fact.label}: {fact.display}",
        value=fact.value,
        sql=fact.sql,
    )


# --------------------------------------------------------------------------- factory

PROVIDERS: dict[str, type] = {
    "offline": OfflineProvider,
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "ollama": OllamaProvider,
}


def get_provider(name: str | None = None, model: str | None = None) -> LLMProvider:
    """Build the configured provider (LLM_PROVIDER / LLM_MODEL env vars by default)."""
    chosen = (name or os.environ.get("LLM_PROVIDER") or "offline").strip().lower()
    if chosen not in PROVIDERS:
        raise ValueError(f"unknown LLM provider {chosen!r}; choose one of {sorted(PROVIDERS)}")
    model = model or os.environ.get("LLM_MODEL", "").strip() or None
    return PROVIDERS[chosen](model=model)
