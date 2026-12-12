"""Session endpoints (A1/A6): upload a CSV, get the inspection, delete the session."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, UploadFile, status
from pydantic import ValidationError

from app.core.errors import SessionCorrupted, ValidationFailed
from app.core.logging import get_logger
from app.core.state import AppState, get_state
from app.data.upload import parse_csv, validate_columns, validate_filename, validate_size
from app.schemas.common import ERROR_RESPONSES
from app.schemas.session import DatasetInspection, SessionDeleted, SessionResponse
from app.schemas.workflow import SessionConfigResponse

router = APIRouter(prefix="/sessions", tags=["sessions"])
log = get_logger("api.sessions")
CHUNK = 1024 * 1024
DEMO_DATASET_PATH = Path(__file__).resolve().parents[4] / "demo" / "demo_leads_1200.csv"
DEMO_DEFAULT_CONFIG = {
    "target_column": "converted",
    "positive_label": "1",
    "prediction_moment": "before contacting the client",
    "confirmed_features": [
        "industry",
        "company_size",
        "lead_source",
        "country",
        "pages_visited",
        "emails_opened",
        "days_since_first_touch",
    ],
    "primary_metric": "pr_auc",
    "k": 30,
}


def storage_note(state: AppState) -> str:
    hours = state.thresholds.session_expiry_hours
    return (
        "Your file is stored only on this computer's Sieve backend, never sent to the chat "
        f"assistant. It is kept for up to {hours:g} hours or until you delete the session."
    )


async def _read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while chunk := await upload.read(CHUNK):
        total += len(chunk)
        validate_size(total, max_bytes)
        chunks.append(chunk)
    return b"".join(chunks)


def _saved_config(config: dict[str, Any] | None) -> SessionConfigResponse | None:
    if config is None:
        return None
    try:
        return SessionConfigResponse.model_validate(config)
    except ValidationError as exc:
        raise SessionCorrupted() from exc


def _session_response(state: AppState, session_id: str) -> SessionResponse:
    meta = state.store.load(session_id)
    inspection = state.registry.dispatch(
        "inspect_dataset", {"session_id": session_id}, state.tool_context
    )
    assert isinstance(inspection, DatasetInspection)
    return SessionResponse(
        session_id=meta.session_id,
        created_at=meta.created_at,
        expires_at=meta.expires_at,
        storage_note=storage_note(state),
        inspection=inspection,
        config=_saved_config(meta.config),
    )


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=SessionResponse,
    responses={**ERROR_RESPONSES, 413: ERROR_RESPONSES[400], 415: ERROR_RESPONSES[400]},
    summary="Upload a CSV and create a session",
)
async def create_session(
    file: Annotated[UploadFile, File(description="Historical leads CSV (UTF-8).")],
    state: Annotated[AppState, Depends(get_state)],
) -> SessionResponse:
    validate_filename(file.filename)
    data = await _read_limited(file, state.thresholds.max_upload_bytes)
    validate_columns(parse_csv(data))  # reject empty/malformed files before anything is stored
    meta = state.store.create(data)
    log.info("Created session %s (%d bytes)", meta.session_id, len(data))
    return _session_response(state, meta.session_id)


@router.post(
    "/demo",
    status_code=status.HTTP_201_CREATED,
    response_model=SessionResponse,
    responses=ERROR_RESPONSES,
    summary="Create a pre-configured offline demo session (T-039)",
)
def create_demo_session(state: Annotated[AppState, Depends(get_state)]) -> SessionResponse:
    if not DEMO_DATASET_PATH.is_file():
        raise ValidationFailed(
            "Offline demo dataset is not available. Run python scripts/make_demo_leads.py."
        )
    data = DEMO_DATASET_PATH.read_bytes()
    validate_columns(parse_csv(data))
    meta = state.store.create(data)
    state.registry.dispatch(
        "set_session_config",
        {"session_id": meta.session_id, "config": DEMO_DEFAULT_CONFIG},
        state.tool_context,
    )
    log.info("Created offline demo session %s (%d bytes)", meta.session_id, len(data))
    return _session_response(state, meta.session_id)


@router.get(
    "/{session_id}",
    response_model=SessionResponse,
    responses=ERROR_RESPONSES,
    summary="Get a session and its dataset inspection",
)
def get_session(session_id: str, state: Annotated[AppState, Depends(get_state)]) -> SessionResponse:
    return _session_response(state, session_id)


@router.delete(
    "/{session_id}",
    response_model=SessionDeleted,
    responses=ERROR_RESPONSES,
    summary="Delete a session and all of its data",
)
def delete_session(
    session_id: str, state: Annotated[AppState, Depends(get_state)]
) -> SessionDeleted:
    state.store.delete(session_id)
    log.info("Deleted session %s", session_id)
    return SessionDeleted(session_id=session_id)
