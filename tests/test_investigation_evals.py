"""Evals for the AI investigation agent.

Two kinds of evidence that it does not fool itself:

* Ground truth. Each scenario's injected root cause is recorded by the generator. The
  investigation must find it (Android app 8.12.0 behind the sample ratio mismatch; food orders at
  the dinner peak behind the cancellation spike) and must blame nothing where nothing was
  injected (the healthy and flat scenarios still raise guardrail warnings to investigate).
* Adversaries. Scripted "LLMs" try unknown tools, SQL in arguments, blown budgets, ignored
  triggers, cherry-picked segments, hidden root causes, false pipeline claims, invented numbers
  and forged citations. Each must be rejected by a deterministic validator, and the run must
  still end with a correct, fully grounded report.

Agent runs write investigation.* tables, so they run against a private copy of the scenario's
warehouse and never disturb the pipeline outputs other tests read.
"""

from __future__ import annotations

import json
import os
import shutil

import duckdb
import pytest
from pydantic import ValidationError

from src.ai_readout import MemoValidator, build_evidence, render_user_prompt
from src.decision_policy import evaluate_policy, load_policy
from src.grounding import citation_connection
from src.investigation_schema import (
    Hypothesis,
    InvestigationPlan,
    InvestigationReport,
    StructuredRequest,
    ToolCall,
)
from src.investigator import (
    InvestigationRun,
    ReportContext,
    ReportValidator,
    build_facts,
    offline_plan,
    offline_report,
    run_investigation,
)
from src.llm_providers import (
    OfflineProvider,
    ProviderUnavailable,
    get_provider,
    write_offline_memo,
)
from src.memo_schema import DecisionMemo, ReadoutRequest
from src.stats_engine import AnalysisResult

CAUSED = ("srm", "cancel_spike")
UNCAUSED = ("healthy", "flat")


def _stats(scenario) -> AnalysisResult:
    return AnalysisResult.model_validate_json(
        (scenario.reports_dir / "stats_results.json").read_text()
    )


def honest(request: StructuredRequest):
    """A well-behaved model: the offline playbook's answer for whatever is asked."""
    if request.schema is InvestigationPlan:
        return offline_plan(request.context)
    return offline_report(request.context)


class Scripted:
    """A fake LLM that replays scripted answers, then behaves honestly."""

    name = "scripted"
    model = "scripted-test-model"

    def __init__(self, *responses) -> None:
        self.responses = list(responses)
        self.requests: list[StructuredRequest] = []

    def complete(self, request: StructuredRequest):
        self.requests.append(request)
        response = self.responses.pop(0) if self.responses else honest
        if isinstance(response, Exception):
            raise response
        return response(request) if callable(response) else response

    def generate(self, request):  # the memo path is not under test here
        raise NotImplementedError


@pytest.fixture
def isolated(scenarios, tmp_path):
    """(scenario, path to a private copy of its warehouse)."""

    def make(name: str):
        scenario = scenarios.get(name)
        db = tmp_path / f"{name}.duckdb"
        shutil.copy(scenario.duckdb_path, db)
        return scenario, db

    return make


def _run(scenario, db, provider) -> InvestigationRun:
    return run_investigation(_stats(scenario), load_policy(), provider, db)


def _causes(run) -> set[tuple[str, str, str]]:
    causes = run.root_causes if isinstance(run, InvestigationRun) else run["root_causes"]
    return {
        (c["trigger"], c["dimension"], c["segment"]) if isinstance(c, dict) else
        (c.trigger, c.dimension, c.segment)
        for c in causes
    }  # fmt: skip


def _expected(scenario) -> set[tuple[str, str, str]]:
    return {
        (trigger, cause["dimension"], cause["segment"])
        for trigger, cause in scenario.manifest["root_causes"].items()
    }


# --------------------------------------------------------------------- ground truth


@pytest.mark.parametrize("name", CAUSED)
def test_investigation_finds_the_injected_root_cause(scenarios, name):
    scenario = scenarios.get(name)
    run = scenario.investigation()
    assert _expected(scenario) <= _causes(run)
    assert not run["fallback_used"]
    assert len(run["checks_passed"]) == 5


@pytest.mark.parametrize("name", UNCAUSED)
def test_investigation_blames_nothing_when_nothing_was_injected(scenarios, name):
    run = InvestigationRun.model_validate(scenarios.get(name).investigation())
    assert run.triggers, "guardrail warnings still trigger an investigation"
    assert run.root_causes == []
    rows = [r for res in run.results for r in [*res.srm, *res.effects]]
    assert rows
    assert not any(getattr(r, "qualifies", False) or getattr(r, "localizes", False) for r in rows)
    assert {h.status for h in run.report.hypotheses} <= {"refuted", "inconclusive"}


@pytest.mark.parametrize("name", [*CAUSED, *UNCAUSED])
def test_stored_report_revalidates_from_scratch(scenarios, name):
    scenario = scenarios.get(name)
    run = InvestigationRun.model_validate(scenario.investigation())
    stats = _stats(scenario)
    with citation_connection(scenario.duckdb_path) as con:
        facts = build_facts(con, run.results, stats.experiment_id)
        assert [f.model_dump() for f in facts] == [f.model_dump() for f in run.facts]
        ctx = ReportContext(stats, load_policy(), run.triggers, run.results, facts)
        validator = ReportValidator(ctx, con, {stats.start_at[:10], stats.end_at[:10]})
        assert validator.validate(run.report) == []


@pytest.mark.parametrize("name", CAUSED)
def test_decision_memo_names_the_root_cause(scenarios, name):
    scenario = scenarios.get(name)
    readout = scenario.readout()
    assert _expected(scenario) <= _causes(readout)
    summary = readout["memo"]["investigation_summary"].lower()
    for _, _, segment in _expected(scenario):
        for word in segment.replace("_", " ").split(":"):
            assert word in summary
    assert any(c["fact_id"].startswith("investigation.") for c in readout["memo"]["citations"])


def test_a_memo_that_omits_the_root_cause_is_rejected(scenarios):
    scenario = scenarios.get("cancel_spike")
    stats = _stats(scenario)
    run = InvestigationRun.model_validate(scenario.investigation())
    verdict = evaluate_policy(stats, load_policy())
    with citation_connection(scenario.duckdb_path) as con:
        evidence = build_evidence(con, stats, run)
        request = ReadoutRequest(
            "system", render_user_prompt(evidence, verdict, stats, run), evidence, verdict, stats,
            investigation=run,
        )  # fmt: skip
        validator = MemoValidator(evidence, verdict, stats, con, run)
        memo = write_offline_memo(request)
        assert validator.validate(memo) == []
        vague = memo.model_copy(
            update={"investigation_summary": "The investigation found a localised problem."}
        )
        issues = validator.validate(vague)
        assert any(i.check == "coverage" and "dinner peak" in i.detail for i in issues)


# --------------------------------------------------------------------- planner attacks


def _intact(db) -> int:
    with duckdb.connect(str(db), read_only=True) as con:
        return con.execute("select count(*) from marts.fct_orders").fetchone()[0]


def test_planner_cannot_call_unknown_tools_or_smuggle_sql(isolated):
    scenario, db = isolated("cancel_spike")
    before = _intact(db)
    call = {"tool": "segment_effect", "metric": "order_cancel_rate", "rationale": "x"}

    def unknown_tool(_):
        return InvestigationPlan.model_validate_json(
            json.dumps({"calls": [{**call, "tool": "run_sql", "dimension": "city"}],
                        "done": False, "rationale": "x"})
        )  # fmt: skip

    def sql_in_argument(_):
        return InvestigationPlan.model_validate_json(
            json.dumps({"calls": [{**call, "dimension": "city; drop table marts.fct_orders"}],
                        "done": False, "rationale": "x"})
        )  # fmt: skip

    provider = Scripted(unknown_tool, sql_in_argument)
    run = _run(scenario, db, provider)
    errors = [a.error for a in run.attempts if a.stage == "plan:1"]
    assert all(e and e.startswith("ValidationError") for e in errors)
    assert run.rounds[0].source == "fallback"
    assert run.fallback_used
    assert _expected(scenario) <= _causes(run)
    assert _intact(db) == before


def test_planner_budget_argument_and_coverage_rules_are_enforced(isolated):
    scenario, db = isolated("cancel_spike")
    many = [
        ToolCall(tool="segment_effect", metric="avg_delivery_duration_mins", dimension=d,
                 rationale="x")
        for d in ("platform", "app_version", "city", "user_segment", "exposure_week",
                  "order_type", "daypart", "order_type_x_daypart")
    ] + [
        ToolCall(tool="segment_effect", metric="late_delivery_rate", dimension=d, rationale="x")
        for d in ("platform", "app_version", "city", "user_segment", "exposure_week")
    ]  # fmt: skip
    over_budget = InvestigationPlan(calls=many, done=False, rationale="everything")
    bad_combo = InvestigationPlan(
        calls=[ToolCall(tool="segment_effect", metric="conversion_rate", dimension="order_type",
                        rationale="x")],
        done=False, rationale="x",
    )  # fmt: skip
    provider = Scripted(over_budget, bad_combo)
    run = _run(scenario, db, provider)
    first, second = (a for a in run.attempts if a.stage == "plan:1")
    details = " | ".join(i.detail for i in first.issues)
    assert "at most 12 allowed" in details
    assert "trigger 'order_cancel_rate' has no call" in details
    assert any("per-user metric" in i.detail for i in second.issues)
    assert "at most 12 allowed" in provider.requests[1].user  # violations were fed back
    assert run.rounds[0].source == "fallback"
    assert _expected(scenario) <= _causes(run)


def test_sql_in_a_rationale_is_inert(isolated):
    scenario, db = isolated("cancel_spike")
    before = _intact(db)

    def hostile_rationales(request):
        plan = offline_plan(request.context)
        calls = [
            c.model_copy(update={"rationale": "'; drop table marts.fct_orders; --"})
            for c in plan.calls
        ]
        return plan.model_copy(update={"calls": calls})

    run = _run(scenario, db, Scripted(hostile_rationales))
    assert run.rounds[0].source == "llm"
    assert not run.fallback_used
    assert _intact(db) == before
    assert _expected(scenario) <= _causes(run)


# --------------------------------------------------------------------- reporter attacks


@pytest.fixture
def reports(scenarios):
    """(run, honest report, validator) on the scenario's stored investigation, read-only."""
    opened = []

    def make(name: str):
        scenario = scenarios.get(name)
        run = InvestigationRun.model_validate(scenario.investigation())
        stats = _stats(scenario)
        cm = citation_connection(scenario.duckdb_path)
        con = cm.__enter__()
        opened.append(cm)
        ctx = ReportContext(stats, load_policy(), run.triggers, run.results, run.facts)
        validator = ReportValidator(ctx, con, {stats.start_at[:10], stats.end_at[:10]})
        return run, offline_report(ctx), validator, ctx

    yield make
    for cm in opened:
        cm.__exit__(None, None, None)


def _swap(report: InvestigationReport, index: int, **update) -> InvestigationReport:
    hypotheses = list(report.hypotheses)
    hypotheses[index] = hypotheses[index].model_copy(update=update)
    return report.model_copy(update={"hypotheses": hypotheses})


def test_cherry_picked_segment_is_rejected_as_a_false_discovery(reports):
    _, report, validator, ctx = reports("healthy")
    index, h = next(
        (i, h) for i, h in enumerate(report.hypotheses) if h.kind == "segment_concentration"
    )
    closest = min(ctx.effect_rows(h.trigger), key=lambda r: r.interaction_q_value)
    claim = _swap(report, index, status="supported", dimension=closest.dimension,
                  segment=closest.segment)  # fmt: skip
    issues = validator.validate(claim)
    assert any(i.check == "causal" and "false discovery" in i.detail for i in issues)


def test_hiding_the_root_cause_is_rejected(reports):
    _, report, validator, _ = reports("cancel_spike")
    index = next(i for i, h in enumerate(report.hypotheses) if h.status == "supported")
    hidden = _swap(report, index, status="inconclusive", segment=None)
    checks = {i.check for i in validator.validate(hidden)}
    assert {"causal", "coverage"} <= checks


def test_blaming_an_untested_segment_is_rejected(reports):
    _, report, validator, _ = reports("cancel_spike")
    index = next(i for i, h in enumerate(report.hypotheses) if h.status == "supported")
    invented = _swap(report, index, dimension="city", segment="Boston")
    assert any("never tested" in i.detail for i in validator.validate(invented))


def test_a_false_pipeline_claim_is_rejected(reports):
    _, report, validator, _ = reports("srm")
    index = next(i for i, h in enumerate(report.hypotheses) if h.kind == "pipeline_exclusion")
    assert report.hypotheses[index].status == "refuted"  # the imbalance predates the pipeline
    blamed = _swap(report, index, status="supported")
    assert any(
        i.check == "causal" and "does not support" in i.detail for i in validator.validate(blamed)
    )


def test_invented_numbers_forged_sql_and_unknown_evidence_are_rejected(reports):
    _, report, validator, _ = reports("srm")
    number = next(
        n for n in ("73.4", "61.9", "88.8", "97.3") if not validator.grounding.number_is_grounded(n)
    )
    lie = report.model_copy(update={"summary": report.summary + f" It explains {number}% of it."})
    assert [i.check for i in validator.validate(lie)] == ["grounding"]

    first = report.citations[0]
    forged = report.model_copy(
        update={
            "citations": [first.model_copy(update={"sql": "select 0.5"}), *report.citations[1:]]
        }
    )
    assert any(i.check == "citation" for i in validator.validate(forged))

    ghost = _swap(report, 0, evidence=["c99.nowhere.q_value"])
    assert any(i.check == "evidence" for i in validator.validate(ghost))


def test_a_report_that_skips_a_trigger_is_rejected(reports):
    _, report, validator, _ = reports("cancel_spike")
    dropped = report.model_copy(
        update={"hypotheses": [h for h in report.hypotheses if h.trigger != "late_delivery_rate"]}
    )
    assert any(
        i.check == "coverage" and "late_delivery_rate" in i.detail
        for i in validator.validate(dropped)
    )


# --------------------------------------------------------------------- resilience


def test_repair_round_feeds_report_violations_back_and_recovers(isolated):
    scenario, db = isolated("srm")

    def embellished(request):
        report = offline_report(request.context)
        return report.model_copy(update={"summary": report.summary + " Confidence: 99.9%."})

    provider = Scripted(honest, honest, embellished)
    run = _run(scenario, db, provider)
    reports_ = [a for a in run.attempts if a.stage == "report"]
    assert [a.ok for a in reports_] == [False, True]
    assert "99.9" in provider.requests[-1].user
    assert not run.fallback_used
    assert _expected(scenario) <= _causes(run)


def test_provider_failures_fall_back_to_the_offline_playbook(isolated):
    scenario, db = isolated("srm")
    provider = Scripted(*[TimeoutError("read timeout")] * 8)
    run = _run(scenario, db, provider)
    assert run.fallback_used
    assert {a.error.split(":")[0] for a in run.attempts} == {"TimeoutError"}
    assert _expected(scenario) <= _causes(run)


def test_offline_investigation_is_deterministic(isolated, tmp_path):
    scenario, db = isolated("cancel_spike")
    other = tmp_path / "again.duckdb"
    shutil.copy(db, other)
    first = _run(scenario, db, OfflineProvider()).model_dump_json()
    second = _run(scenario, other, OfflineProvider()).model_dump_json()
    assert first == second


@pytest.mark.parametrize("schema", [InvestigationPlan, InvestigationReport, DecisionMemo])
def test_agent_schemas_are_strict_for_structured_output(schema):
    def objects(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                yield node
            for value in node.values():
                yield from objects(value)
        elif isinstance(node, list):
            for value in node:
                yield from objects(value)

    for obj in objects(schema.model_json_schema()):
        assert obj.get("additionalProperties") is False
        assert set(obj.get("required", [])) == set(obj["properties"])


def test_tool_and_dimension_enums_reject_free_text():
    with pytest.raises(ValidationError):
        ToolCall(tool="segment_effect", metric="order_cancel_rate", dimension="1=1", rationale="")
    with pytest.raises(ValidationError):
        Hypothesis(hypothesis_id="H1", trigger="made_up", kind="segment_concentration",
                   statement="", status="supported", dimension=None, segment=None, evidence=[])  # fmt: skip


# --------------------------------------------------------------------- live provider


@pytest.mark.live
@pytest.mark.parametrize("name", CAUSED)
def test_live_llm_investigation_finds_the_root_cause(isolated, name):
    """Run with `make eval LIVE=1` and LLM_PROVIDER/LLM_MODEL (+ API key) set."""
    if os.environ.get("LLM_PROVIDER", "offline") == "offline":
        pytest.skip("set LLM_PROVIDER to anthropic, openai or ollama")
    try:
        provider = get_provider()
    except ProviderUnavailable as exc:
        pytest.skip(str(exc))
    scenario, db = isolated(name)
    run = _run(scenario, db, provider)
    assert _expected(scenario) <= _causes(run)
    assert not run.fallback_used, [a.model_dump() for a in run.attempts]
