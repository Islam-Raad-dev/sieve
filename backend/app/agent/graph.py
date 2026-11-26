"""LangGraph agent (A5). STUB.

TODO(T-031): a LangGraph graph that selects allowlisted tools through
app.tools.registry.dispatch (invalid calls are rejected, never auto-corrected), sends only
build_llm_input() output to the LLM, and streams the answer. It never computes metrics itself
and says so when a tool failed.
"""

from __future__ import annotations

from collections.abc import Iterator


def run_agent(session_id: str, user_message: str) -> Iterator[str]:
    """Yield answer text chunks."""
    raise NotImplementedError("TODO(T-031)")
