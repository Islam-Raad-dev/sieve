"""LangGraph chat agent (A5, T-031, T-032).

One chat question goes through three steps:

1. `choose_tools` (graph node): the LLM sees the question and the allowlisted tool list (no
   data) and asks for tools.
2. `run_tools` (graph node): every requested call is checked and run through
   `ToolRegistry.dispatch`, the same path the UI uses. Unknown tools, UI-only tools, invalid
   arguments and calls that try to choose the session are rejected and never corrected
   (NFR-001). Sieve, not the LLM, fills in the session ID.
3. `explain` (streamed, T-032): the LLM gets `build_llm_input()` (filtered summaries only,
   NFR-003) and the answer is streamed piece by piece, cleaned of reasoning blocks and
   Markdown. Numbers that do not match the tool results get a note at the end (NFR-002).

The two nodes run on LangGraph when it is installed (`requirements-agent.txt`). Without it
(for example in CI, which installs only `requirements-dev.txt`), the same nodes run in the
same order, so tests exercise the same code. The agent never computes metrics itself, and it
never raises for LLM or tool failures: they become a user-safe answer.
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


# The chat panel shows plain text only, so Markdown emphasis and heading marks are dropped,
# and reasoning blocks (`<think>...</think>`, hidden until closed) are never shown.
_MARKDOWN_RE = re.compile(r"\*\*|^#{1,6}\s+", re.MULTILINE)
_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)
_HELD_TAGS = ("<think>", "</think>")


def _clean(raw: str) -> str:
    return _MARKDOWN_RE.sub("", _THINK_RE.sub("", raw)).lstrip()


def _held_back(raw: str) -> int:
    """How many trailing characters might still change meaning when more text arrives."""
    for size in range(min(len(raw), max(len(tag) for tag in _HELD_TAGS) - 1), 0, -1):
        if any(tag.startswith(raw[-size:]) for tag in _HELD_TAGS):
            return size
    if raw.endswith("*"):
        return 1
    last_line = raw.rsplit("\n", 1)[-1]
    if last_line and set(last_line) == {"#"}:
        return len(last_line)
    return 0


class AnswerCleaner:
    """Turns raw streamed pieces into clean text pieces (no reasoning, no Markdown).

    The cleaned text of everything received so far is computed again for each piece, holding
    back a short tail that could be the start of `<think>`, `**` or a heading; only the new
    part of the cleaned text is returned, so what was shown never changes.
    """

    def __init__(self) -> None:
        self.raw = ""
        self.shown = ""

    def feed(self, piece: str) -> str:
        self.raw += piece
        # Trailing spaces wait for the next word, so the final trim never disagrees.
        return self._advance(_clean(self.raw[: len(self.raw) - _held_back(self.raw)]).rstrip())

    def finish(self) -> str:
        return self._advance(_clean(self.raw).rstrip())

    def _advance(self, cleaned: str) -> str:
        if not cleaned.startswith(self.shown):
            return ""
        new = cleaned[len(self.shown) :]
        self.shown = cleaned
        return new


class AgentState(TypedDict, total=False):
    session_id: str
    question: str
    tool_calls: list[ToolCall]
    records: list[dict[str, Any]]
    llm_error: str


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

    def explain(self, state: AgentState) -> Iterator[str]:
        """Stream the answer for the prepared state as clean text pieces."""
        if state.get("llm_error"):
            yield state["llm_error"]
            return
        messages = build_llm_input(state["question"], state.get("records", []))
        cleaner = AnswerCleaner()
        try:
            for piece in self.llm.stream(messages):
                text = cleaner.feed(piece)
                if text:
                    yield text
        except LLMError as exc:
            rest = cleaner.finish()
            if rest:
                yield rest
            yield f"\n\n{exc.message}" if cleaner.shown else exc.message
            return
        rest = cleaner.finish()
        if rest:
            yield rest
        if not cleaner.shown:
            yield EMPTY_ANSWER
        elif unsupported_numbers(cleaner.shown, messages[-1]["content"]):
            yield f"\n\n{UNSUPPORTED_NUMBERS_NOTE}"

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
        return [("choose_tools", self.choose_tools), ("run_tools", self.run_tools)]

    def prepare(self, session_id: str, question: str) -> AgentState:
        """Run the graph nodes: choose the tools and run them."""
        state: AgentState = {"session_id": session_id, "question": question}
        graph = build_graph(self)
        if graph is not None:
            return graph.invoke(state)
        for _, node in self.nodes():
            state = {**state, **node(state)}
        return state

    def stream(self, session_id: str, question: str) -> Iterator[str]:
        """Answer text pieces, in order. Joined, they are the whole answer."""
        yield from self.explain(self.prepare(session_id, question))

    def run(self, session_id: str, question: str) -> str:
        return "".join(self.stream(session_id, question))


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


def run_agent(
    session_id: str,
    user_message: str,
    *,
    registry: ToolRegistry,
    ctx: ToolContext,
    llm: LLMClient,
) -> Iterator[str]:
    """Yield the answer as text pieces while the LLM writes it (T-032)."""
    yield from Agent(registry, ctx, llm).stream(session_id, user_message)
