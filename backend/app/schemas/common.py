"""Shared API schemas."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    code: str = Field(examples=["SESSION_NOT_FOUND"])
    message: str = Field(examples=["This session does not exist or was deleted."])


class ErrorResponse(BaseModel):
    """The only error format the API returns."""

    error: ErrorDetail


class Severity(StrEnum):
    BLOCKER = "BLOCKER"  # cannot continue, cannot be overridden
    WARNING = "WARNING"  # can continue after explicit acknowledgement (recorded)
    INFO = "INFO"


class Finding(BaseModel):
    id: str = Field(description="Stable ID used when acknowledging a WARNING.")
    severity: Severity
    code: str = Field(examples=["SINGLE_CLASS_TARGET"])
    title: str
    message: str = Field(description="Plain-language explanation for a sales user.")
    column: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    risk: Literal["high", "medium", "low"] | None = Field(
        default=None,
        description=(
            "How likely the problem is real, for findings that are suspicions (leakage). High and "
            "medium are WARNINGs; low is INFO, listed for the user to review. None elsewhere."
        ),
    )


ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "Bad request"},
    404: {"model": ErrorResponse, "description": "Not found"},
    409: {"model": ErrorResponse, "description": "Session data damaged"},
    410: {"model": ErrorResponse, "description": "Session expired"},
    422: {"model": ErrorResponse, "description": "Validation error"},
    501: {"model": ErrorResponse, "description": "Not implemented yet"},
}
