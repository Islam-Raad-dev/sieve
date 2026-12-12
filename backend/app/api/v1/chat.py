"""Chat endpoint (A5): Server-Sent Events (T-031, T-032).

Event types: `status` ({llm_available, reason, notice}), `delta` ({text}) for progressive
verified plain-text chunks, `message` ({text}) with the final complete plain-text answer,
and `done` ({}). Without an LLM, only the status (with the reason) and `done` are sent,
and the rest of the app works as before.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.agent.graph import run_agent
from app.agent.llm_client import LLMClient, client_from_settings
from app.agent.llm_status import llm_status
from app.core.logging import get_logger
from app.core.state import AppState, get_state
from app.schemas.common import ERROR_RESPONSES
from app.schemas.workflow import ChatRequest

router = APIRouter(prefix="/sessions/{session_id}", tags=["chat"])
log = get_logger("chat")

CLOUD_NOTICE = (
    "Your questions and summaries of Sieve's results are processed by a cloud LLM (Qwen on "
    "Groq). Your uploaded data is never sent, and email addresses and phone numbers in your "
    "questions are removed first."
)


AGENT_FAILED = "The assistant failed unexpectedly. Please try again."


def get_llm_client(state: Annotated[AppState, Depends(get_state)]) -> LLMClient:
    """The cloud LLM client. Tests override this dependency with a fake model."""
    return client_from_settings(state.settings)


def sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post(
    "/chat",
    responses={
        **ERROR_RESPONSES,
        200: {
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
            "description": "SSE stream with `status`, `delta`, `message`, and `done` events.",
        },
    },
    response_class=StreamingResponse,
    summary="Chat with the assistant (Server-Sent Events)",
)
def post_chat(
    session_id: str,
    body: ChatRequest,
    state: Annotated[AppState, Depends(get_state)],
    llm: Annotated[LLMClient, Depends(get_llm_client)],
) -> StreamingResponse:
    state.store.load(session_id)
    available, reason = llm_status(state.settings)

    def stream() -> Iterator[str]:
        yield sse("status", {"llm_available": available, "reason": reason, "notice": CLOUD_NOTICE})
        if available:
            try:
                answers = run_agent(
                    session_id,
                    body.message,
                    registry=state.registry,
                    ctx=state.tool_context,
                    llm=llm,
                )
                chunks: list[str] = []
                for chunk in answers:
                    if chunk:
                        chunks.append(chunk)
                        yield sse("delta", {"text": chunk})
                if chunks:
                    yield sse("message", {"text": "".join(chunks)})
            except Exception:  # noqa: BLE001 - the stream must always end cleanly
                log.exception("Chat agent failed")
                yield sse("message", {"text": AGENT_FAILED})
        yield sse("done", {})

    return StreamingResponse(stream(), media_type="text/event-stream")
