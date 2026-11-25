"""Chat endpoint (A5): Server-Sent Events.

Until T-031/T-032, it streams a fixed status + "not implemented" message and never calls
the LLM. Event types: `status` ({llm_available, reason}), `message` ({text}), `done` ({}).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.agent.llm_status import llm_status
from app.core.state import AppState, get_state
from app.schemas.common import ERROR_RESPONSES
from app.schemas.workflow import ChatRequest

router = APIRouter(prefix="/sessions/{session_id}", tags=["chat"])

CLOUD_NOTICE = (
    "Chat summaries are processed by a cloud LLM (Qwen on Ollama Cloud). "
    "Your raw data and personal details are never sent."
)


def sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post(
    "/chat",
    responses={
        **ERROR_RESPONSES,
        200: {
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
            "description": "SSE stream with `status`, `message`, and `done` events.",
        },
    },
    response_class=StreamingResponse,
    summary="Chat with the assistant (Server-Sent Events)",
)
def post_chat(
    session_id: str, body: ChatRequest, state: Annotated[AppState, Depends(get_state)]
) -> StreamingResponse:
    state.store.load(session_id)
    available, reason = llm_status(state.settings)

    def stream() -> Iterator[str]:
        yield sse("status", {"llm_available": available, "reason": reason, "notice": CLOUD_NOTICE})
        yield sse("message", {"text": "Chat is not implemented yet (T-031)."})
        yield sse("done", {})

    return StreamingResponse(stream(), media_type="text/event-stream")
