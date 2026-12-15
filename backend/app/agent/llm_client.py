"""Cloud LLM client (A5, T-031): Qwen on Groq through its OpenAI-compatible chat API.

Only `app.agent.graph` calls this module, and only with messages built by
`app.agent.llm_input`. The API key is sent as a bearer header; it is never logged and never
returned. Every failure becomes an `LLMError` with a user-safe message, so the chat can say
what went wrong and the rest of the app keeps working (NFR-009).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from app.config.settings import Settings

TIMEOUT_S = 30.0
MAX_ANSWER_TOKENS = 800

_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)


@dataclass(frozen=True)
class ToolCall:
    """One tool the model asked for.

    `arguments` is None when they are missing, blank or not a JSON object; the agent then rejects
    the call (NFR-001: invalid calls are never corrected, not even to `{}`).
    """

    name: str
    arguments: dict[str, Any] | None


@dataclass(frozen=True)
class LLMReply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMError(Exception):
    """A user-safe reason why the cloud LLM could not answer."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class LLMClient(Protocol):
    def chat(
        self, messages: list[dict[str, str]], tools: list[dict[str, Any]] | None = None
    ) -> LLMReply: ...

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Yield the answer's raw text pieces as the model writes them (T-032)."""
        ...


def strip_reasoning(text: str) -> str:
    """Remove `<think>...</think>` blocks that reasoning models may put in their answer."""
    return _THINK_RE.sub("", text or "").strip()


def _status_error(status: int) -> LLMError:
    if status in (401, 403):
        return LLMError(
            "LLM_AUTH_FAILED",
            "The assistant's API key was rejected. Check LLM_API_KEY in backend/.env.",
        )
    if status == 429:
        return LLMError(
            "LLM_RATE_LIMITED",
            "The assistant is busy (free-tier limit reached). Please try again in a minute.",
        )
    if status in (400, 404, 422):
        return LLMError(
            "LLM_REQUEST_REJECTED",
            "The assistant rejected the request. Check LLM_MODEL and LLM_BASE_URL in backend/.env.",
        )
    return LLMError("LLM_UNAVAILABLE", "The assistant is unavailable right now. Please try again.")


def _tool_calls(message: dict[str, Any]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for raw in message.get("tool_calls") or []:
        function = raw.get("function") if isinstance(raw, dict) else None
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        args: Any = function.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else None
            except ValueError:
                args = None
        calls.append(
            ToolCall(
                name=name if isinstance(name, str) else "",
                arguments=args if isinstance(args, dict) else None,
            )
        )
    return calls


_DONE = object()


def _stream_piece(line: str) -> str | object | None:
    """The content in one SSE line: text, `_DONE` at the end, or None for anything else."""
    if not line.startswith("data:"):
        return None
    data = line[5:].strip()
    if data == "[DONE]":
        return _DONE
    try:
        event = json.loads(data)
    except ValueError as exc:
        raise LLMError(
            "LLM_BAD_RESPONSE", "The assistant's answer could not be read. Please try again."
        ) from exc
    if not isinstance(event, dict):
        return None
    if "error" in event:
        raise LLMError("LLM_UNAVAILABLE", "The assistant stopped answering. Please try again.")
    choices = event.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    delta = choices[0].get("delta")
    if not isinstance(delta, dict):
        return None
    content = delta.get("content")
    return content if isinstance(content, str) else None


class OpenAICompatibleClient:
    """Calls `POST {base_url}/chat/completions` (Groq, or any OpenAI-compatible provider)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = TIMEOUT_S,
    ) -> None:
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._model = model
        self._transport = transport
        self._timeout = timeout

    def chat(
        self, messages: list[dict[str, str]], tools: list[dict[str, Any]] | None = None
    ) -> LLMReply:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": MAX_ANSWER_TOKENS,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                res = client.post(self._url, headers=self._headers, json=body)
        except httpx.TimeoutException as exc:
            raise LLMError(
                "LLM_TIMEOUT", "The assistant took too long to answer. Please try again."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(
                "LLM_UNREACHABLE",
                "The assistant cannot be reached. Check the internet connection and try again.",
            ) from exc
        if res.status_code != 200:
            raise _status_error(res.status_code)
        try:
            message = res.json()["choices"][0]["message"]
            content = message.get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMError(
                "LLM_BAD_RESPONSE", "The assistant's answer could not be read. Please try again."
            ) from exc
        return LLMReply(content=strip_reasoning(str(content)), tool_calls=_tool_calls(message))

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Yield raw content pieces from a streamed reply (`"stream": true`, OpenAI SSE format).

        Reasoning blocks are not removed here, because a `<think>` tag can be split across
        pieces; the agent's answer cleaner removes them.
        """
        body = {
            "model": self._model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": MAX_ANSWER_TOKENS,
            "stream": True,
        }
        try:
            with (
                httpx.Client(timeout=self._timeout, transport=self._transport) as client,
                client.stream("POST", self._url, headers=self._headers, json=body) as res,
            ):
                if res.status_code != 200:
                    raise _status_error(res.status_code)
                for line in res.iter_lines():
                    piece = _stream_piece(line)
                    if piece is _DONE:
                        return
                    if piece:
                        yield piece
        except httpx.TimeoutException as exc:
            raise LLMError(
                "LLM_TIMEOUT", "The assistant took too long to answer. Please try again."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(
                "LLM_UNREACHABLE",
                "The assistant cannot be reached. Check the internet connection and try again.",
            ) from exc


def client_from_settings(settings: Settings) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        settings.llm_base_url, settings.llm_api_key.get_secret_value(), settings.llm_model
    )
