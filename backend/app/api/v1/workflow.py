"""Workflow endpoints. Routers are thin: validate the session, then call a registry tool.

Stubbed tools raise NotImplementedError and the API answers 501 NOT_IMPLEMENTED.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, UploadFile, status
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.api.v1.sessions import _read_limited
from app.core.state import AppState, get_state
from app.data.upload import validate_filename
from app.schemas.common import ERROR_RESPONSES
from app.schemas.workflow import (
    CohortLockRequest,
    CohortManifestResponse,
    EdaReport,
    ExportReport,
    GlobalExplanation,
    JobResponse,
    LocalExplanation,
    LocalExplanationRequest,
    ModelComparison,
    QualityReport,
    ScoringResult,
    SessionConfigRequest,
    SessionConfigResponse,
    TrainRequest,
)
from app.scoring.uploads import stage_new_leads

router = APIRouter(prefix="/sessions/{session_id}", tags=["workflow"])
State = Annotated[AppState, Depends(get_state)]


def _call(state: AppState, tool: str, session_id: str, **extra: Any) -> BaseModel:
    state.store.load(session_id)  # 400/404/409/410 before any tool runs
    return state.registry.dispatch(tool, {"session_id": session_id, **extra}, state.tool_context)


@router.put(
    "/config",
    response_model=SessionConfigResponse,
    responses=ERROR_RESPONSES,
    summary="Set target, prediction moment, features, primary metric, and K",
)
def put_config(session_id: str, body: SessionConfigRequest, state: State) -> Any:
    return _call(state, "set_session_config", session_id, config=body.model_dump())


@router.get(
    "/quality",
    response_model=QualityReport,
    responses=ERROR_RESPONSES,
    summary="Data-quality, leakage, and PII report",
)
def get_quality(session_id: str, state: State) -> Any:
    return _call(state, "assess_quality", session_id)


@router.post(
    "/cohort/lock",
    response_model=CohortManifestResponse,
    responses=ERROR_RESPONSES,
    summary="Persist and activate the Full cohort split before EDA or training",
)
def post_cohort_lock(
    session_id: str, body: CohortLockRequest, state: State
) -> CohortManifestResponse:
    return _call(
        state,
        "lock_training_cohort",
        session_id,
        request=body.model_dump(),
    )


@router.get(
    "/eda", response_model=EdaReport, responses=ERROR_RESPONSES, summary="Exploratory data analysis"
)
def get_eda(session_id: str, state: State) -> Any:
    return _call(state, "run_eda", session_id)


@router.post(
    "/train",
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses=ERROR_RESPONSES,
    summary="Start training (background job)",
)
def post_train(session_id: str, body: TrainRequest, state: State) -> Any:
    return _call(state, "train_models", session_id, request=body.model_dump(exclude_unset=True))


@router.get(
    "/jobs/{job_id}",
    response_model=JobResponse,
    responses=ERROR_RESPONSES,
    summary="Background job status",
)
def get_job(session_id: str, job_id: str, state: State) -> Any:
    return _call(state, "get_job_status", session_id, job_id=job_id)


@router.get(
    "/models",
    response_model=ModelComparison,
    responses=ERROR_RESPONSES,
    summary="Model comparison including random and prior-rate baselines",
)
def get_models(session_id: str, state: State) -> Any:
    return _call(state, "compare_models", session_id)


@router.get(
    "/explain/global",
    response_model=GlobalExplanation,
    responses=ERROR_RESPONSES,
    summary="Global feature importance",
)
def get_explain_global(session_id: str, state: State) -> Any:
    # FastAPI dispatches synchronous routes to its worker pool for SHAP computation.
    return _call(state, "explain_global", session_id)


@router.post(
    "/explain/local",
    response_model=LocalExplanation,
    responses=ERROR_RESPONSES,
    summary="Explain one lead's score",
)
def post_explain_local(session_id: str, body: LocalExplanationRequest, state: State) -> Any:
    return _call(state, "explain_local", session_id, row_index=body.row_index)


@router.post(
    "/score",
    response_model=ScoringResult,
    responses=ERROR_RESPONSES,
    summary="Score and rank a new-leads CSV",
)
async def post_score(
    session_id: str,
    file: Annotated[UploadFile, File(description="New leads CSV with the training features.")],
    state: State,
) -> Any:
    await run_in_threadpool(state.store.load, session_id)
    validate_filename(file.filename)
    limit = state.thresholds.max_upload_bytes
    data = await _read_limited(file, limit)
    upload_id = await run_in_threadpool(
        stage_new_leads, state.store, session_id, file.filename, data, limit
    )
    return await run_in_threadpool(_call, state, "score_leads", session_id, upload_id=upload_id)


@router.get(
    "/export",
    response_model=ExportReport,
    responses=ERROR_RESPONSES,
    summary="Exportable report with warnings, overrides, and limitations",
)
def get_export(session_id: str, state: State) -> Any:
    return _call(state, "export_report", session_id)
