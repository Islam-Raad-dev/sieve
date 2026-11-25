"""Allowlisted tool registry (A5).

The UI (through the REST routers) and the LLM agent call the SAME tools through `dispatch`.
Every tool declares a Pydantic input model and output model. `dispatch` validates the raw
input against the input model and REJECTS invalid calls (ToolInputInvalid); it never
"fixes" them. Unknown tool names are rejected (ToolNotFound). A tool whose implementation is
not written yet raises NotImplementedError and is reported as NOT_IMPLEMENTED (HTTP 501).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from app.config.settings import Settings
from app.config.thresholds import Thresholds
from app.core.errors import NotImplementedFeature, ToolInputInvalid, ToolNotFound
from app.core.jobs import JobManager
from app.core.session_store import SessionStore


@dataclass(frozen=True)
class ToolContext:
    store: SessionStore
    jobs: JobManager
    thresholds: Thresholds
    settings: Settings


Handler = Callable[[ToolContext, Any], BaseModel]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    handler: Handler
    task_id: str | None = None  # backlog task that implements a stubbed tool
    llm_allowed: bool = True  # False: UI-only (e.g. uploads that need a file)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        self._tools[spec.name] = spec

    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFound() from None

    def describe_for_llm(self) -> list[dict[str, Any]]:
        """Tool names, descriptions, and JSON input schemas for the agent (no data)."""
        return [
            {
                "name": s.name,
                "description": s.description,
                "input_schema": s.input_model.model_json_schema(),
            }
            for s in self._tools.values()
            if s.llm_allowed
        ]

    def dispatch(self, name: str, raw_input: Any, ctx: ToolContext) -> BaseModel:
        spec = self.get(name)
        if isinstance(raw_input, spec.input_model):
            raw_input = raw_input.model_dump()
        try:
            validated = spec.input_model.model_validate(raw_input)
        except ValidationError as exc:
            fields = ", ".join(".".join(str(p) for p in e["loc"]) or "input" for e in exc.errors())
            raise ToolInputInvalid(f"The call to '{name}' was rejected: invalid {fields}.") from exc
        try:
            result = spec.handler(ctx, validated)
        except NotImplementedError as exc:
            raise NotImplementedFeature(spec.task_id) from exc
        if not isinstance(result, spec.output_model):
            raise TypeError(f"Tool {name} returned {type(result).__name__}")
        return result
