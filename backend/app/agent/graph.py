"""LangGraph chat agent (A5, T-031).

One chat question runs three nodes in a fixed order:

1. `choose_tools`: the LLM sees the question and the allowlisted tool list (no data) and asks
   for tools.
2. `run_tools`: every requested call is checked and run through `ToolRegistry.dispatch`, the
   same path the UI uses. Unknown tools, UI-only tools, invalid arguments and calls that try
   to choose the session are rejected and never corrected (NFR-001). Sieve, not the LLM,
   fills in the session ID.
3. `explain`: the LLM gets `build_llm_input()` (filtered summaries only, NFR-003) and writes
   the answer. Numbers that do not match the tool results are flagged (NFR-002).

The graph runs on LangGraph when it is installed (`requirements-agent.txt`). Without it (for
example in CI, which installs only `requirements-dev.txt`), the same three nodes run in the
same order, so tests exercise the same code. The agent never computes metrics itself, and it
never raises: LLM and tool failures become a user-safe answer.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, TypedDict

from app.agent.faithfulness import unsupported_numbers
from app.agent.llm_client import LLMClient, LLMError, ToolCall
from app.agent.llm_input import (
    build_llm_input,
    build_tool_choice_input,
    tool_error_record,
    tool_result_record,
)
from app.core.errors import AppError, ToolInputInvalid, ToolNotFound
from app.core.logging import get_logger
from app.tools.registry import ToolContext, ToolRegistry

log = get_logger("agent")

MAX_TOOL_CALLS = 3
EMPTY_ANSWER = "Sorry, I could not write an answer. Please rephrase your question."
UNSUPPORTED_NUMBERS_NOTE = (
    "Note: some numbers in this answer do not match Sieve's results. Check them on the "
    "matching page before relying on them."
)


_MARKDOWN_RE = re.compile(r"\*\*|^#{1,6}\s+", re.MULTILINE)


def plain_text(answer: str) -> str:
    """Drop Markdown emphasis and heading marks: the chat panel shows plain text only."""
    return _MARKDOWN_RE.sub("", answer).strip()


class AgentState(TypedDict, total=False):
    session_id: str
    question: str
    tool_calls: list[ToolCall]
    records: list[dict[str, Any]]
    llm_error: str
    answer: str


def tool_definitions(registry: ToolRegistry) -> list[dict[str, Any]]:
    """OpenAI-style tool list for the LLM: allowlisted tools only, without `session_id`."""
    definitions = []
    for spec in registry.describe_for_llm():
        schema = dict(spec["input_schema"])
        schema["properties"] = {
            k: v for k, v in schema.get("properties", {}).items() if k != "session_id"
        }
        schema["required"] = [r for r in schema.get("required", []) if r != "session_id"]
        definitions.append(
            {
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": spec["description"],
                    "parameters": schema,
                },
            }
        )
    return definitions


@dataclass
class Agent:
    registry: ToolRegistry
    ctx: ToolContext
    llm: LLMClient

    # --- nodes ---------------------------------------------------------------------------
    def choose_tools(self, state: AgentState) -> AgentState:
        try:
            reply = self.llm.chat(
                build_tool_choice_input(state["question"]), tools=tool_definitions(self.registry)
            )
        except LLMError as exc:
            return {"tool_calls": [], "llm_error": exc.message}
        return {"tool_calls": reply.tool_calls}

    def run_tools(self, state: AgentState) -> AgentState:
        calls = state.get("tool_calls", [])
        if len(calls) > MAX_TOOL_CALLS:
            log.info("Agent asked for %d tools; running the first %d", len(calls), MAX_TOOL_CALLS)
        return {"records": [self._run_one(state["session_id"], c) for c in calls[:MAX_TOOL_CALLS]]}

    def explain(self, state: AgentState) -> AgentState:
        if state.get("llm_error"):
            return {"answer": state["llm_error"]}
        messages = build_llm_input(state["question"], state.get("records", []))
        try:
            answer = plain_text(self.llm.chat(messages).content)
        except LLMError as exc:
            return {"answer": exc.message}
        if not answer:
            return {"answer": EMPTY_ANSWER}
        if unsupported_numbers(answer, messages[-1]["content"]):
            answer = f"{answer}\n\n{UNSUPPORTED_NUMBERS_NOTE}"
        return {"answer": answer}

    # --- tool calls ------------------------------------------------------------------------
    def _run_one(self, session_id: str, call: ToolCall) -> dict[str, Any]:
        name = call.name
        try:
            spec = self.registry.get(name)
        except ToolNotFound:
            return tool_error_record(
                name, ToolNotFound.code, "The assistant asked for a tool that does not exist."
            )
        if not spec.llm_allowed:
            return tool_error_record(
                name, ToolNotFound.code, "The assistant is not allowed to use this tool."
            )
        if call.arguments is None:
            return tool_error_record(
                name, ToolInputInvalid.code, "The call was rejected: its arguments were not JSON."
            )
        if "session_id" in call.arguments:
            return tool_error_record(
                name,
                ToolInputInvalid.code,
                "The call was rejected: Sieve chooses the session, not the assistant.",
            )
        try:
            output = self.registry.dispatch(
                name, {**call.arguments, "session_id": session_id}, self.ctx
            )
        except AppError as exc:
            return tool_error_record(name, exc.code, exc.message)
        except Exception:  # noqa: BLE001 - one failing tool must not break the chat
            log.exception("Agent tool %s failed", name)
            return tool_error_record(name, "TOOL_FAILED", "The tool failed unexpectedly.")
        return tool_result_record(name, output)

    # --- running ---------------------------------------------------------------------------
    def nodes(self) -> list[tuple[str, Callable[[AgentState], AgentState]]]:
        return [
            ("choose_tools", self.choose_tools),
            ("run_tools", self.run_tools),
            ("explain", self.explain),
        ]

    def run(self, session_id: str, question: str) -> str:
        state: AgentState = {"session_id": session_id, "question": question}
        graph = build_graph(self)
        if graph is not None:
            final = graph.invoke(state)
        else:
            final = state
            for _, node in self.nodes():
                final = {**final, **node(final)}
        return final.get("answer") or EMPTY_ANSWER


def build_graph(agent: Agent) -> Any | None:
    """The compiled LangGraph graph, or None when LangGraph is not installed."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        return None
    graph = StateGraph(AgentState)
    previous = START
    for name, node in agent.nodes():
        graph.add_node(name, node)
        graph.add_edge(previous, name)
        previous = name
    graph.add_edge(previous, END)
    return graph.compile()


def _stream_chunks(answer: str, max_chars: int = 80) -> Iterator[str]:
    """Yield natural plain-text streaming chunks while preserving exact whitespace/content."""
    if len(answer) <= max_chars:
        yield answer
        return
    start = 0
    total = len(answer)
    while start < total:
        end = min(start + max_chars, total)
        if end < total:
            split_at = max(
                answer.rfind("\n", start + 1, end),
                answer.rfind(". ", start + 1, end) + 1,
                answer.rfind(" ", start + 1, end),
            )
            if split_at > start:
                end = split_at + (1 if split_at < total and answer[split_at] == " " else 0)
        yield answer[start:end]
        start = end


def run_agent(
    session_id: str,
    user_message: str,
    *,
    registry: ToolRegistry,
    ctx: ToolContext,
    llm: LLMClient,
) -> Iterator[str]:
    """Run the verified agent graph and yield plain-text chunks for SSE streaming (T-032)."""
    answer = Agent(registry, ctx, llm).run(session_id, user_message)
    yield from _stream_chunks(answer)
