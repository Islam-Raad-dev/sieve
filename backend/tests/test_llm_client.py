"""T-031/T-032: the OpenAI-compatible LLM client (Groq), tested with httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from app.agent.faithfulness import unsupported_numbers
from app.agent.llm_client import LLMError, OpenAICompatibleClient, strip_reasoning

KEY = "gsk_test_secret"


def client_for(handler) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        "https://llm.test/openai/v1/", KEY, "qwen-test", transport=httpx.MockTransport(handler)
    )


def reply(message: dict, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json={"choices": [{"message": message}]})


def test_request_format_and_tool_call_parsing():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return reply(
            {
                "content": None,
                "tool_calls": [
                    {"function": {"name": "assess_quality", "arguments": "{}"}},
                    {"function": {"name": "explain_local", "arguments": '{"row_index": 3}'}},
                    {"function": {"name": "inspect_dataset", "arguments": "{not json"}},
                ],
            }
        )

    tools = [{"type": "function", "function": {"name": "assess_quality", "parameters": {}}}]
    out = client_for(handler).chat([{"role": "user", "content": "hi"}], tools=tools)

    assert seen["url"] == "https://llm.test/openai/v1/chat/completions"
    assert seen["auth"] == f"Bearer {KEY}"
    assert seen["body"]["model"] == "qwen-test"
    assert seen["body"]["tools"] == tools and seen["body"]["tool_choice"] == "auto"
    assert seen["body"]["temperature"] == 0
    assert [(c.name, c.arguments) for c in out.tool_calls] == [
        ("assess_quality", {}),
        ("explain_local", {"row_index": 3}),
        ("inspect_dataset", None),
    ]


@pytest.mark.parametrize("raw_arguments", ["", "   ", None, "[1, 2]", '"text"'])
def test_missing_blank_or_non_object_arguments_are_not_corrected(raw_arguments):
    function = {"name": "inspect_dataset"}
    if raw_arguments is not None:
        function["arguments"] = raw_arguments

    def handler(request: httpx.Request) -> httpx.Response:
        return reply({"content": "", "tool_calls": [{"function": function}]})

    [call] = client_for(handler).chat([]).tool_calls
    assert call.name == "inspect_dataset"
    assert call.arguments is None  # rejected by the agent, never replaced by {}


def test_no_tools_means_no_tool_fields_and_reasoning_is_stripped():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "tools" not in json.loads(request.content)
        return reply({"content": "<think>let me count</think>\nYou have 300 leads."})

    assert client_for(handler).chat([]).content == "You have 300 leads."


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (401, "LLM_AUTH_FAILED"),
        (429, "LLM_RATE_LIMITED"),
        (404, "LLM_REQUEST_REJECTED"),
        (503, "LLM_UNAVAILABLE"),
    ],
)
def test_http_errors_become_user_safe_llm_errors(status, code):
    client = client_for(lambda request: httpx.Response(status, text=f"error mentioning {KEY}"))
    with pytest.raises(LLMError) as err:
        client.chat([])
    assert err.value.code == code
    assert KEY not in err.value.message


def test_network_failure_and_unreadable_answer():
    def offline(request):
        raise httpx.ConnectError("no route")

    with pytest.raises(LLMError) as err:
        client_for(offline).chat([])
    assert err.value.code == "LLM_UNREACHABLE"

    with pytest.raises(LLMError) as err:
        client_for(lambda request: httpx.Response(200, text="not json")).chat([])
    assert err.value.code == "LLM_BAD_RESPONSE"


def sse_body(*events: object) -> bytes:
    lines = [f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n" for e in events]
    return "".join(lines).encode()


def piece(text: str) -> dict:
    return {"choices": [{"delta": {"content": text}}]}


def test_stream_request_and_pieces():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        body = sse_body(
            {"choices": [{"delta": {"role": "assistant"}}]},
            piece("You have "),
            piece("300 leads."),
            {"choices": [], "x_groq": {"usage": {}}},
            "[DONE]",
            piece("ignored after DONE"),
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    pieces = list(client_for(handler).stream([{"role": "user", "content": "hi"}]))
    assert pieces == ["You have ", "300 leads."]
    assert seen["body"]["stream"] is True and "tools" not in seen["body"]


@pytest.mark.parametrize(
    ("response", "code"),
    [
        (httpx.Response(429, text="slow down"), "LLM_RATE_LIMITED"),
        (httpx.Response(200, content=sse_body("{not json")), "LLM_BAD_RESPONSE"),
        (httpx.Response(200, content=sse_body({"error": {"message": KEY}})), "LLM_UNAVAILABLE"),
    ],
)
def test_stream_errors_become_user_safe_llm_errors(response, code):
    with pytest.raises(LLMError) as err:
        list(client_for(lambda request: response).stream([]))
    assert err.value.code == code
    assert KEY not in err.value.message


def test_stream_network_failure():
    def offline(request):
        raise httpx.ConnectError("no route")

    with pytest.raises(LLMError) as err:
        list(client_for(offline).stream([]))
    assert err.value.code == "LLM_UNREACHABLE"


def test_strip_reasoning_handles_unclosed_think_block():
    assert strip_reasoning("<think>never closed") == ""


@pytest.mark.parametrize(
    ("answer", "source", "flagged"),
    [
        ("Conversion is 43%.", '"conversion_rate": 0.4321', []),
        ("PR-AUC is 0.51.", '"pr_auc": 0.5123', []),
        ("PR-AUC is 0.60.", '"pr_auc": 0.5123', ["0.60"]),
        ("There are 3 warnings and 1,234 rows.", '"rows": 1234', []),
        ("You have 999 leads.", '"rows": 300', ["999"]),
        ("Your file has 5000 rows.", '"rows": 50', ["5000"]),
        ("About 43 leads convert.", '"conversion_rate": 0.43', ["43"]),
        ("About 43% convert.", '"conversion_rate": 0.43', []),
        ("Step 1 then step 2.", "", []),
    ],
)
def test_unsupported_numbers(answer, source, flagged):
    assert unsupported_numbers(answer, source) == flagged
