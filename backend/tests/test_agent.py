"""T-031/T-032: the LangGraph chat agent, tested with a fake LLM (no network, no API key).

Acceptance (TASKS.md): invalid tool calls are rejected, never corrected; numbers come only from
tools. Also: the session is chosen by Sieve, LLM input stays filtered (NFR-003), and LLM or
tool failures give a user-safe answer instead of an error.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.agent import graph as agent_graph
from app.agent.graph import (
    MAX_TOOL_CALLS,
    UNSUPPORTED_NUMBERS_NOTE,
    Agent,
    AnswerCleaner,
    build_graph,
    tool_definitions,
)
from app.agent.llm_client import LLMError, LLMReply, ToolCall, _tool_calls
from app.agent.llm_input import BLOCK_END, BLOCK_START
from app.api.v1.chat import AGENT_FAILED, get_llm_client
from app.config.settings import Settings
from app.config.thresholds import get_thresholds
from app.main import create_app
from app.tools.builtin import build_registry
from app.tools.registry import ToolContext


class FailAfter:
    """A streamed reply that sends `text`, then fails with `error`."""

    def __init__(self, text: str, error: Exception) -> None:
        self.text = text
        self.error = error


class FakeLLM:
    """Returns scripted replies in order and records every request.

    `chat` answers the tool-choosing call; `stream` answers the explain call in 3-character
    pieces, so tags and Markdown marks are split across pieces as a real stream may do.
    """

    def __init__(self, *replies: LLMReply | FailAfter | Exception) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def _next(self, messages, tools):
        self.calls.append({"messages": messages, "tools": tools})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def chat(self, messages, tools=None):
        return self._next(messages, tools)

    def stream(self, messages):
        reply = self._next(messages, None)
        text = reply.text if isinstance(reply, FailAfter) else reply.content
        for i in range(0, len(text), 3):
            yield text[i : i + 3]
        if isinstance(reply, FailAfter):
            raise reply.error


def choose(*calls: tuple[str, dict[str, Any] | None]) -> LLMReply:
    return LLMReply(content="", tool_calls=[ToolCall(name, args) for name, args in calls])


def say(text: str) -> LLMReply:
    return LLMReply(content=text)


def explained_results(llm: FakeLLM) -> list[dict[str, Any]]:
    """The tool summaries the fake LLM received in the explain call."""
    content = llm.calls[-1]["messages"][-1]["content"]
    start = content.index(BLOCK_START) + len(BLOCK_START)
    return json.loads(content[start : content.rindex(BLOCK_END)])


@pytest.fixture
def registry():
    return build_registry()


@pytest.fixture
def ctx(store, jobs, settings):
    return ToolContext(store, jobs, get_thresholds(), settings)


@pytest.fixture
def session_id(store, fixture_bytes):
    return store.create(fixture_bytes("pii_leads.csv")).session_id


@pytest.fixture(params=["fallback", "langgraph"])
def graph_mode(request, monkeypatch):
    """Run a test on both paths: the same nodes in order, and the compiled LangGraph graph."""
    if request.param == "langgraph":
        pytest.importorskip("langgraph")
    else:
        monkeypatch.setattr(agent_graph, "build_graph", lambda agent: None)
    return request.param


@pytest.fixture
def dispatch_spy(registry, monkeypatch):
    """Records every input that reaches `ToolRegistry.dispatch`."""
    ran: list[dict[str, Any]] = []
    real_dispatch = registry.dispatch

    def spy(tool, raw, tool_ctx):
        ran.append(raw)
        return real_dispatch(tool, raw, tool_ctx)

    monkeypatch.setattr(registry, "dispatch", spy)
    return ran


def run(registry, ctx, session_id, llm, question="Is my data good enough?") -> str:
    return Agent(registry, ctx, llm).run(session_id, question)


# --- the happy path ---------------------------------------------------------------------
def test_real_tool_runs_and_its_filtered_summary_is_explained(registry, ctx, session_id):
    llm = FakeLLM(choose(("assess_quality", {})), say("Your data has some findings."))
    answer = run(registry, ctx, session_id, llm)

    assert answer == "Your data has some findings."
    [result] = explained_results(llm)
    assert result["tool"] == "assess_quality"
    assert "can_continue" in result["result"]
    # NFR-003: nothing the LLM received in either call contains PII from the fixture.
    sent = json.dumps(llm.calls)
    assert "example.com" not in sent
    assert "555-01" not in sent


def test_tool_list_has_only_llm_allowed_tools_and_no_session_id(registry):
    definitions = tool_definitions(registry)
    names = {d["function"]["name"] for d in definitions}
    allowed = {s["name"] for s in registry.describe_for_llm()}
    assert names == allowed
    assert "set_session_config" not in names and "score_leads" not in names
    for d in definitions:
        params = d["function"]["parameters"]
        assert "session_id" not in params.get("properties", {})
        assert "session_id" not in params.get("required", [])


def test_no_tool_call_still_answers_from_an_empty_result_list(registry, ctx, session_id):
    llm = FakeLLM(choose(), say("Hello! Ask me about your leads."))
    assert run(registry, ctx, session_id, llm, "hi") == "Hello! Ask me about your leads."
    assert explained_results(llm) == []


@pytest.mark.parametrize("use_langgraph", [False, True])
def test_langgraph_and_fallback_runner_give_the_same_answer(
    registry, ctx, session_id, monkeypatch, use_langgraph
):
    if use_langgraph:
        pytest.importorskip("langgraph")
        assert build_graph(Agent(registry, ctx, FakeLLM())) is not None
    else:
        monkeypatch.setattr(agent_graph, "build_graph", lambda agent: None)
    llm = FakeLLM(choose(("inspect_dataset", {})), say("Your file has 120 leads."))
    assert run(registry, ctx, session_id, llm).startswith("Your file has 120 leads.")


# --- invalid calls are rejected, never corrected ------------------------------------------
@pytest.mark.parametrize(
    ("name", "args", "code"),
    [
        ("run_python", {"code": "import os"}, "TOOL_NOT_ALLOWED"),
        ("set_session_config", {"config": {}}, "TOOL_NOT_ALLOWED"),
        ("inspect_dataset", {"session_id": "0" * 32}, "TOOL_INPUT_INVALID"),
        ("inspect_dataset", None, "TOOL_INPUT_INVALID"),
        ("get_job_status", {"job_id": "not-a-job"}, "TOOL_INPUT_INVALID"),
        ("inspect_dataset", {"extra": "field"}, "TOOL_INPUT_INVALID"),
    ],
)
def test_invalid_calls_are_rejected_and_reported(
    registry, ctx, session_id, graph_mode, dispatch_spy, name, args, code
):
    ran = dispatch_spy
    llm = FakeLLM(choose((name, args)), say("That call was rejected."))
    run(registry, ctx, session_id, llm)

    [result] = explained_results(llm)
    assert result["error"]["code"] == code
    assert "result" not in result
    if code == "TOOL_NOT_ALLOWED" or args is None or (args and "session_id" in args):
        assert ran == []  # rejected before anything ran
    for raw in ran:  # never "fixed": the model's arguments are passed through unchanged
        assert raw == {**args, "session_id": session_id}


@pytest.mark.parametrize("raw_arguments", ["", None])
def test_blank_or_missing_arguments_from_the_model_never_reach_dispatch(
    registry, ctx, session_id, graph_mode, dispatch_spy, raw_arguments
):
    function = {"name": "inspect_dataset"}
    if raw_arguments is not None:
        function["arguments"] = raw_arguments
    calls = _tool_calls({"tool_calls": [{"function": function}]})
    llm = FakeLLM(LLMReply(content="", tool_calls=calls), say("That call was rejected."))
    run(registry, ctx, session_id, llm)

    assert dispatch_spy == []
    [result] = explained_results(llm)
    assert result["error"]["code"] == "TOOL_INPUT_INVALID"


def test_contact_details_in_the_question_reach_neither_llm_request(
    registry, ctx, session_id, graph_mode
):
    llm = FakeLLM(choose(("inspect_dataset", {})), say("Here is a summary."))
    question = "Can you email the summary to jane.doe@example.com or call +1-555-0100?"
    run(registry, ctx, session_id, llm, question)

    assert len(llm.calls) == 2  # the tool-choosing request and the explain request
    sent = json.dumps(llm.calls)
    assert "jane.doe@example.com" not in sent and "555-0100" not in sent
    assert "[email removed]" in sent and "[phone removed]" in sent


def test_ui_only_tools_stay_blocked_on_both_paths(
    registry, ctx, session_id, graph_mode, dispatch_spy
):
    blocked = [s for s in registry.names() if not registry.get(s).llm_allowed]
    assert "set_session_config" in blocked and "score_leads" in blocked
    llm = FakeLLM(choose(*[(name, {}) for name in blocked[:3]]), say("Rejected."))
    run(registry, ctx, session_id, llm)
    assert dispatch_spy == []
    assert all(r["error"]["code"] == "TOOL_NOT_ALLOWED" for r in explained_results(llm))


def test_run_eda_requires_active_training_cohort(registry, ctx, session_id):
    llm = FakeLLM(choose(("run_eda", {})), say("EDA is not available yet."))
    run(registry, ctx, session_id, llm)
    [result] = explained_results(llm)
    assert result["error"]["code"] == "VALIDATION_ERROR"


def test_at_most_max_tool_calls_run(registry, ctx, session_id):
    calls = [("inspect_dataset", {})] * (MAX_TOOL_CALLS + 2)
    llm = FakeLLM(choose(*calls), say("Done."))
    run(registry, ctx, session_id, llm)
    assert len(explained_results(llm)) == MAX_TOOL_CALLS


def test_unexpected_tool_failure_is_reported_not_raised(registry, ctx, session_id, monkeypatch):
    def broken(tool, raw, tool_ctx):
        raise RuntimeError("boom")

    monkeypatch.setattr(registry, "dispatch", broken)
    llm = FakeLLM(choose(("inspect_dataset", {})), say("The tool failed."))
    assert run(registry, ctx, session_id, llm) == "The tool failed."
    [result] = explained_results(llm)
    assert result["error"]["code"] == "TOOL_FAILED"
    assert "boom" not in json.dumps(llm.calls)


# --- numbers come only from tools ---------------------------------------------------------
def test_numbers_from_the_tool_are_accepted(registry, ctx, session_id):
    llm = FakeLLM(choose(("inspect_dataset", {})), say("Your file has 120 leads."))
    assert UNSUPPORTED_NUMBERS_NOTE not in run(registry, ctx, session_id, llm)


def test_invented_numbers_are_flagged(registry, ctx, session_id):
    llm = FakeLLM(choose(("inspect_dataset", {})), say("Your leads convert at 12345.67%."))
    answer = run(registry, ctx, session_id, llm)
    assert answer.startswith("Your leads convert at 12345.67%.")
    assert answer.endswith(UNSUPPORTED_NUMBERS_NOTE)


# --- LLM failures -----------------------------------------------------------------------
def test_llm_failure_while_choosing_tools_gives_its_message(registry, ctx, session_id):
    llm = FakeLLM(LLMError("LLM_RATE_LIMITED", "The assistant is busy."))
    assert run(registry, ctx, session_id, llm) == "The assistant is busy."
    assert len(llm.calls) == 1  # no tool ran and no second call was made


def test_llm_failure_while_explaining_gives_its_message(registry, ctx, session_id):
    llm = FakeLLM(choose(("inspect_dataset", {})), LLMError("LLM_TIMEOUT", "Too slow."))
    assert run(registry, ctx, session_id, llm) == "Too slow."


def test_markdown_is_removed_from_the_answer(registry, ctx, session_id):
    llm = FakeLLM(choose(), say("## Summary\nYou have **3 warnings** in lead__source."))
    assert run(registry, ctx, session_id, llm) == "Summary\nYou have 3 warnings in lead__source."


def test_llm_failure_mid_answer_keeps_the_text_and_adds_the_reason(registry, ctx, session_id):
    llm = FakeLLM(choose(), FailAfter("You have 3 warn", LLMError("LLM_UNAVAILABLE", "Stopped.")))
    assert run(registry, ctx, session_id, llm) == "You have 3 warn\n\nStopped."


def test_answer_streams_in_several_pieces(registry, ctx, session_id):
    llm = FakeLLM(choose(), say("Your data passed the checks, so you can train a model."))
    pieces = list(Agent(registry, ctx, llm).stream(session_id, "Can I train?"))
    assert len(pieces) > 1
    assert "".join(pieces) == "Your data passed the checks, so you can train a model."


@pytest.mark.parametrize(
    ("pieces", "shown"),
    [
        (["<thi", "nk>secret plan</th", "ink>Hello"], "Hello"),
        (["<think>never closed"], ""),
        (["You have *", "*3*", "* warnings."], "You have 3 warnings."),
        (["#", "# Summary\nAll ", "good."], "Summary\nAll good."),
        (["  Hi", " there  "], "Hi there"),
        (["a * b"], "a * b"),
    ],
)
def test_answer_cleaner_never_shows_reasoning_or_markdown(pieces, shown):
    cleaner = AnswerCleaner()
    out = [cleaner.feed(p) for p in pieces] + [cleaner.finish()]
    assert "".join(out) == shown
    assert "think" not in "".join(out[:-1]) and "*" * 2 not in "".join(out)


def test_empty_answer_is_replaced(registry, ctx, session_id):
    llm = FakeLLM(choose(), say("   "))
    assert run(registry, ctx, session_id, llm) == agent_graph.EMPTY_ANSWER


# --- through the API ----------------------------------------------------------------------
@pytest.fixture
def llm_settings(tmp_path):
    return Settings(
        storage_root=tmp_path / "sessions",
        llm_base_url="https://llm.invalid/v1",
        llm_api_key=SecretStr("test-key"),
        llm_model="test-model",
    )


def _chat(llm_settings, fixture_bytes, llm) -> str:
    app = create_app(llm_settings, get_thresholds())
    app.dependency_overrides[get_llm_client] = lambda: llm
    with TestClient(app) as client:
        files = {"file": ("clean_leads.csv", fixture_bytes("clean_leads.csv"), "text/csv")}
        sid = client.post("/api/v1/sessions", files=files).json()["session_id"]
        assert client.get("/api/v1/health").json()["llm"]["available"] is True
        res = client.post(f"/api/v1/sessions/{sid}/chat", json={"message": "How many leads?"})
        assert res.status_code == 200
        return res.text


def test_chat_endpoint_streams_the_answer_in_pieces(llm_settings, fixture_bytes):
    answer = "Your file has 300 leads."
    text = _chat(llm_settings, fixture_bytes, FakeLLM(choose(("inspect_dataset", {})), say(answer)))
    assert '"llm_available": true' in text
    pieces = [
        json.loads(line[len("data: ") :])["text"]
        for block in text.split("\n\n")
        if block.startswith("event: message")
        for line in block.splitlines()
        if line.startswith("data: ")
    ]
    assert len(pieces) > 1
    assert "".join(pieces) == answer
    assert text.rstrip().endswith("data: {}")


def test_chat_endpoint_survives_an_agent_crash(llm_settings, fixture_bytes):
    text = _chat(llm_settings, fixture_bytes, FakeLLM(RuntimeError("bug")))
    assert AGENT_FAILED in text
    assert "event: done" in text
