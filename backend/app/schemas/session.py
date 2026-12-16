"""Health, session, and dataset-inspection schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.workflow import CohortManifestResponse, SessionConfigResponse


class ComponentStatus(BaseModel):
    available: bool
    reason: str | None = Field(default=None, description="Why the component is unavailable.")


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    llm: ComponentStatus
    tabpfn: ComponentStatus


class ColumnInfo(BaseModel):
    name: str
    dtype: str
    non_null_count: int
    missing_count: int
    unique_count: int


class DatasetInspection(BaseModel):
    """Basic facts about an uploaded dataset. Computed by the `inspect_dataset` tool."""

    rows: int
    columns: int
    column_info: list[ColumnInfo]
    sample_records: list[dict[str, str | None]] = Field(
        description="First rows as plain strings (null for missing). Render as plain text."
    )
    memory_usage_bytes: int
    file_size_bytes: int


class SessionResponse(BaseModel):
    session_id: str
    created_at: datetime
    expires_at: datetime
    storage_note: str = Field(description="Tells the user where and how long data is stored.")
    inspection: DatasetInspection
    config: SessionConfigResponse | None = Field(
        default=None, description="The saved setup (PUT /config); null until it is saved."
    )
    cohort_manifest: CohortManifestResponse | None = Field(
        default=None,
        description="The active immutable split lock; null until POST /cohort/lock succeeds.",
    )


class SessionDeleted(BaseModel):
    session_id: str
    deleted: bool = True
