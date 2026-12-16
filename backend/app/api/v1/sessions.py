"""Session endpoints (A1/A6): upload a CSV, get the inspection, delete the session."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, UploadFile, status
from pydantic import ValidationError

from app.core.errors import SessionCorrupted
from app.core.logging import get_logger
from app.core.state import AppState, get_state
from app.data.cohort_manifest import load_active_manifest
from app.data.upload import parse_csv, validate_columns, validate_filename, validate_size
from app.schemas.common import ERROR_RESPONSES
from app.schemas.session import DatasetInspection, SessionDeleted, SessionResponse
from app.schemas.workflow import SessionConfigResponse

router = APIRouter(prefix="/sessions", tags=["sessions"])
log = get_logger("api.sessions")
CHUNK = 1024 * 1024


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


def _saved_cohort_manifest(state: AppState, session_id: str, value: dict[str, Any] | None):
    if value is None:
        return None
    return load_active_manifest(state.store, session_id).public()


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
        cohort_manifest=_saved_cohort_manifest(state, session_id, meta.cohort_manifest),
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
