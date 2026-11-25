"""The ONE place that builds what is sent to the cloud LLM (A5). STUB.

Privacy contract (AGENTS.md §3): Qwen runs on Ollama Cloud, an EXTERNAL service. It may
receive only tool-produced summaries (aggregates, metrics, warnings, rankings without PII).
Never raw rows, PII columns, cell values of a single lead, or whole files.

TODO(T-030): implement with a per-tool allowlist of output fields, small-group suppression,
and quoting/length-capping of dataset-derived strings (column names and category values are
untrusted data, not instructions). Tests must prove that PII fixture values never appear in
the output.
"""

from __future__ import annotations

from typing import Any


def build_llm_input(user_message: str, tool_outputs: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Return chat messages that are safe to send to the cloud LLM."""
    raise NotImplementedError("TODO(T-030)")
