from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app import __version__
from app.agent.llm_status import llm_status
from app.core.state import AppState, get_state
from app.ml.tabpfn_support import tabpfn_status
from app.schemas.session import ComponentStatus, HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Backend health and optional parts")
def health(state: Annotated[AppState, Depends(get_state)]) -> HealthResponse:
    llm_ok, llm_reason = llm_status(state.settings)
    tab_ok, tab_reason = tabpfn_status()
    return HealthResponse(
        version=__version__,
        llm=ComponentStatus(available=llm_ok, reason=llm_reason),
        tabpfn=ComponentStatus(available=tab_ok, reason=tab_reason),
    )
