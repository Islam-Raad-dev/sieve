"""Tool definitions. `inspect_dataset` and `get_job_status` are real; the rest are stubs
registered with the backlog task that will implement them.
"""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.core.session_store import SESSION_ID_RE
from app.data.inspection import inspect_dataframe
from app.data.upload import parse_csv
from app.schemas.session import DatasetInspection
from app.schemas.workflow import (
    EdaReport,
    ExportReport,
    GlobalExplanation,
    JobResponse,
    LocalExplanation,
    ModelComparison,
    QualityReport,
    ScoringResult,
    SessionConfigRequest,
    SessionConfigResponse,
    TrainRequest,
)
from app.tools.registry import ToolContext, ToolRegistry, ToolSpec

SessionIdField = Field(pattern=SESSION_ID_RE.pattern, description="Server-generated session ID.")


class SessionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = SessionIdField


class ConfigInput(SessionInput):
    config: SessionConfigRequest


class TrainInput(SessionInput):
    request: TrainRequest


class JobInput(SessionInput):
    job_id: str = Field(pattern=r"^[0-9a-f]{32}$")


class LocalExplainInput(SessionInput):
    row_index: int = Field(ge=0)


class ScoreInput(SessionInput):
    upload_id: str = Field(
        pattern=r"^[0-9a-f]{32}$", description="ID of a new-leads file stored in the session."
    )


# --- real tools ----------------------------------------------------------------------
def _inspect_dataset(ctx: ToolContext, inp: SessionInput) -> DatasetInspection:
    path = ctx.store.dataset_path(inp.session_id)
    data = path.read_bytes()
    df: pd.DataFrame = parse_csv(data)
    return inspect_dataframe(df, file_size_bytes=len(data))


def _get_job_status(ctx: ToolContext, inp: JobInput) -> JobResponse:
    record = ctx.jobs.get(inp.session_id, inp.job_id)
    return JobResponse.model_validate(record.model_dump())


# --- stubs ---------------------------------------------------------------------------
def _not_implemented(ctx: ToolContext, inp: BaseModel) -> BaseModel:
    raise NotImplementedError


def build_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            "inspect_dataset",
            "Basic facts about the uploaded dataset: rows, columns, types, sample rows.",
            SessionInput,
            DatasetInspection,
            _inspect_dataset,
        )
    )
    reg.register(
        ToolSpec(
            "get_job_status",
            "Status and progress of a background job.",
            JobInput,
            JobResponse,
            _get_job_status,
        )
    )
    stubs: list[tuple[str, str, type[BaseModel], type[BaseModel], str, bool]] = [
        (
            "set_session_config",
            "Save target, prediction moment, features, metric, and K.",
            ConfigInput,
            SessionConfigResponse,
            "T-011",
            False,
        ),
        (
            "assess_quality",
            "Data-quality, leakage, and PII findings (BLOCKER/WARNING/INFO).",
            SessionInput,
            QualityReport,
            "T-012",
            True,
        ),
        (
            "run_eda",
            "Conversion rate, distributions, and charts.",
            SessionInput,
            EdaReport,
            "T-017",
            True,
        ),
        (
            "train_models",
            "Start a background training job.",
            TrainInput,
            JobResponse,
            "T-019",
            True,
        ),
        (
            "compare_models",
            "Model comparison with random and prior-rate baselines.",
            SessionInput,
            ModelComparison,
            "T-023",
            True,
        ),
        (
            "explain_global",
            "Which features the selected model relies on overall.",
            SessionInput,
            GlobalExplanation,
            "T-025",
            True,
        ),
        (
            "explain_local",
            "Why the model scored one lead the way it did.",
            LocalExplainInput,
            LocalExplanation,
            "T-025",
            True,
        ),
        (
            "score_leads",
            "Score and rank a new-leads file.",
            ScoreInput,
            ScoringResult,
            "T-027",
            False,
        ),
        (
            "export_report",
            "Build the exportable report.",
            SessionInput,
            ExportReport,
            "T-034",
            True,
        ),
    ]
    for name, desc, inp, out, task, llm_ok in stubs:
        reg.register(ToolSpec(name, desc, inp, out, _not_implemented, task, llm_ok))
    return reg
