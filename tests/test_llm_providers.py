"""Contract tests for the LLM providers, with the HTTP layer mocked (no network, no keys).

They pin down the exact request each SDK sends (native structured output, system prompt,
schema) and prove the response is parsed back into a DecisionMemo.
"""

from __future__ import annotations

import json

import anthropic
import httpx2
import openai
import pytest
from pydantic import ValidationError

from src.ai_readout import build_evidence, citation_connection, render_user_prompt
from src.decision_policy import evaluate_policy, load_policy
from src.investigation_schema import InvestigationPlan, StructuredRequest, ToolCall
from src.investigator import InvestigationRun
from src.llm_providers import (
    AnthropicProvider,
    OfflineProvider,
    OllamaProvider,
    OpenAIProvider,
    ProviderError,
    ProviderUnavailable,
    get_provider,
    write_offline_memo,
)
from src.memo_schema import ReadoutRequest
from src.stats_engine import AnalysisResult


@pytest.fixture(scope="module")
def request_and_memo(healthy):
    stats = AnalysisResult.model_validate_json(
        (healthy.reports_dir / "stats_results.json").read_text()
    )
    run = InvestigationRun.model_validate(healthy.investigation())
    verdict = evaluate_policy(stats, load_policy())
    with citation_connection(healthy.duckdb_path) as con:
        evidence = build_evidence(con, stats, run)
    request = ReadoutRequest(
        system="You write decision memos.",
        user=render_user_prompt(evidence, verdict, stats, run),
        evidence=evidence,
        verdict=verdict,
        stats=stats,
        investigation=run,
    )
    return request, write_offline_memo(request)


def _mock_client(handler) -> httpx2.Client:
    return httpx2.Client(transport=httpx2.MockTransport(handler))


def test_anthropic_provider_uses_native_structured_output(request_and_memo):
    request, memo = request_and_memo
    seen = {}

    def handler(http_request: httpx2.Request) -> httpx2.Response:
        seen["url"] = str(http_request.url)
        seen["body"] = json.loads(http_request.content)
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": memo.model_dump_json()}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 20},
            },
        )

    client = anthropic.Anthropic(api_key="test-key", http_client=_mock_client(handler))
    result = AnthropicProvider(client=client).generate(request)

    assert result == memo
    assert seen["url"].endswith("/v1/messages")
    assert seen["body"]["model"] == "claude-sonnet-5-5"
    assert seen["body"]["system"] == request.system
    assert seen["body"]["messages"] == [{"role": "user", "content": request.user}]
    output_format = seen["body"]["output_config"]["format"]
    assert output_format["type"] == "json_schema"
    assert {"decision", "citations", "guardrail_risks"} <= set(
        output_format["schema"]["properties"]
    )


def test_openai_provider_uses_strict_json_schema(request_and_memo):
    request, memo = request_and_memo
    seen = {}

    def handler(http_request: httpx2.Request) -> httpx2.Response:
        seen["url"] = str(http_request.url)
        seen["body"] = json.loads(http_request.content)
        return httpx2.Response(
            200,
            json={
                "id": "resp_test",
                "object": "response",
                "created_at": 1_765_000_000,
                "status": "completed",
                "model": "gpt-5.5",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_test",
                        "status": "completed",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": memo.model_dump_json(),
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        )

    client = openai.OpenAI(api_key="test-key", http_client=_mock_client(handler))
    result = OpenAIProvider(client=client).generate(request)

    assert result == memo
    assert seen["url"].endswith("/responses")
    assert seen["body"]["instructions"] == request.system
    text_format = seen["body"]["text"]["format"]
    assert text_format["type"] == "json_schema"
    assert text_format["strict"] is True


def test_ollama_provider_sends_the_schema_as_format(request_and_memo):
    request, memo = request_and_memo
    seen = {}

    def handler(http_request: httpx2.Request) -> httpx2.Response:
        seen["url"] = str(http_request.url)
        seen["body"] = json.loads(http_request.content)
        return httpx2.Response(
            200,
            json={
                "model": "llama3.1",
                "message": {"role": "assistant", "content": memo.model_dump_json()},
                "done": True,
            },
        )

    provider = OllamaProvider(host="http://ollama.test", client=_mock_client(handler))
    assert provider.generate(request) == memo
    assert seen["url"] == "http://ollama.test/api/chat"
    assert seen["body"]["format"]["title"] == "DecisionMemo"
    assert seen["body"]["options"]["temperature"] == 0
    assert seen["body"]["stream"] is False


PLAN = InvestigationPlan(
    calls=[
        ToolCall(
            tool="segment_effect",
            metric="order_cancel_rate",
            dimension="daypart",
            rationale="Is it tied to a time of day?",
        )
    ],
    done=False,
    rationale="Localise the breach.",
)


def test_anthropic_complete_returns_any_structured_schema():
    seen = {}

    def handler(http_request: httpx2.Request) -> httpx2.Response:
        seen["body"] = json.loads(http_request.content)
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": PLAN.model_dump_json()}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 20},
            },
        )

    client = anthropic.Anthropic(api_key="test-key", http_client=_mock_client(handler))
    request = StructuredRequest("You investigate.", "Plan round 1.", InvestigationPlan)
    assert AnthropicProvider(client=client).complete(request) == PLAN
    schema = seen["body"]["output_config"]["format"]["schema"]
    assert {"calls", "done", "rationale"} <= set(schema["properties"])


def test_ollama_complete_rejects_a_tool_outside_the_catalog():
    bad = PLAN.model_dump()
    bad["calls"][0]["tool"] = "run_sql"

    def handler(http_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "model": "llama3.1",
                "message": {"role": "assistant", "content": json.dumps(bad)},
                "done": True,
            },
        )

    provider = OllamaProvider(host="http://ollama.test", client=_mock_client(handler))
    with pytest.raises(ValidationError):
        provider.complete(StructuredRequest("s", "u", InvestigationPlan))


def test_offline_provider_has_no_free_form_completion():
    with pytest.raises(ProviderError):
        OfflineProvider().complete(StructuredRequest("s", "u", InvestigationPlan))


def test_ollama_unreachable_is_reported_as_unavailable(request_and_memo):
    request, _ = request_and_memo

    def handler(http_request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused", request=http_request)

    provider = OllamaProvider(host="http://ollama.test", client=_mock_client(handler))
    with pytest.raises(ProviderUnavailable):
        provider.generate(request)


@pytest.mark.parametrize(
    ("provider_cls", "key"),
    [(AnthropicProvider, "ANTHROPIC_API_KEY"), (OpenAIProvider, "OPENAI_API_KEY")],
)
def test_missing_api_key_makes_the_provider_unavailable(monkeypatch, provider_cls, key):
    monkeypatch.delenv(key, raising=False)
    with pytest.raises(ProviderUnavailable):
        provider_cls()


def test_provider_factory(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert isinstance(get_provider(), OfflineProvider)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen3:8b")
    provider = get_provider()
    assert isinstance(provider, OllamaProvider)
    assert provider.model == "qwen3:8b"
    with pytest.raises(ValueError, match="unknown LLM provider"):
        get_provider("gemini")
