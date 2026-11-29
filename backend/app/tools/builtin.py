"""Tool definitions. `inspect_dataset` and `get_job_status` are real; the rest are stubs
registered with the backlog task that will implement them.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from numbers import Real

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.core.errors import ValidationFailed
from app.core.export import build_report
from app.core.session_store import SESSION_ID_RE
from app.data.inspection import inspect_dataframe
from app.data.upload import parse_csv
from app.ml.train import TRAIN_JOB_KIND, register_train_job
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


def _export_report(ctx: ToolContext, inp: SessionInput) -> ExportReport:
    return build_report(ctx.store, inp.session_id)


def _label_matches(value: object, label: str) -> bool:
    if isinstance(value, bool):
        return str(value).casefold() == label.casefold()
    if isinstance(value, Real):
        try:
            return Decimal(str(value)) == Decimal(label)
        except InvalidOperation:
            return False
    return str(value) == label


def _set_session_config(ctx: ToolContext, inp: ConfigInput) -> SessionConfigResponse:
    dataset_path = ctx.store.dataset_path(inp.session_id)
    data = dataset_path.read_bytes()
    dataframe = parse_csv(data)
    config = inp.config

    if config.target_column not in dataframe.columns:
        raise ValidationFailed("The request is invalid: target_column must name a dataset column.")

    target = dataframe[config.target_column].dropna()
    values = target.unique().tolist()
    if len(values) != 2:
        raise ValidationFailed("The request is invalid: target_column must contain two classes.")

    positive_label = config.positive_label
    if positive_label is None:
        if all(isinstance(value, bool) for value in values):
            positive_label = str(next(value for value in values if value))
        elif all(isinstance(value, Real) for value in values) and {
            Decimal(str(value)) for value in values
        } == {Decimal(0), Decimal(1)}:
            positive_label = str(next(value for value in values if Decimal(str(value)) == 1))
        else:
            raise ValidationFailed(
                "The request is invalid: positive_label is required for this target."
            )
    elif not any(_label_matches(value, positive_label) for value in values):
        raise ValidationFailed(
            "The request is invalid: positive_label must be a value in target_column."
        )
    else:
        positive_label = str(
            next(value for value in values if _label_matches(value, positive_label))
        )

    if config.target_column in config.confirmed_features:
        raise ValidationFailed(
            "The request is invalid: confirmed_features must not include target_column."
        )
    if any(feature not in dataframe.columns for feature in config.confirmed_features):
        raise ValidationFailed(
            "The request is invalid: confirmed_features must name dataset columns."
        )
    if config.primary_metric.value == "precision_at_k" and config.k is None:
        raise ValidationFailed("The request is invalid: k is required for precision_at_k.")
    if config.k is not None and config.k > len(dataframe):
        raise ValidationFailed("The request is invalid: k must not exceed the row count.")

    response = SessionConfigResponse(
        **config.model_dump(exclude={"positive_label"}),
        positive_label=positive_label,
        session_id=inp.session_id,
        updated_at=datetime.now(UTC),
    )
    metadata = ctx.store.load(inp.session_id)
    ctx.store.save_metadata(
        metadata.model_copy(update={"config": response.model_dump(mode="json")})
    )
    return response


def _train_models(ctx: ToolContext, inp: TrainInput) -> JobResponse:
    metadata = ctx.store.load(inp.session_id)
    if metadata.config is None:
        raise ValidationFailed("Session configuration must be saved before training.")
    config = SessionConfigResponse.model_validate(metadata.config)
    if not config.confirmed_features:
        raise ValidationFailed("At least one feature must be confirmed before training.")
    if not inp.request.models:
        raise ValidationFailed("The request is invalid: models must include at least one model.")

    register_train_job(ctx.jobs, ctx.store)
    record = ctx.jobs.submit(
        inp.session_id,
        TRAIN_JOB_KIND,
        {
            "session_id": inp.session_id,
            "models": list(inp.request.models),
            "seed": inp.request.seed,
        },
    )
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
    reg.register(
        ToolSpec(
            "set_session_config",
            "Save target, prediction moment, features, metric, and K.",
            ConfigInput,
            SessionConfigResponse,
            _set_session_config,
            llm_allowed=False,
        )
    )
    reg.register(
        ToolSpec(
            "train_models",
            "Start a background training job.",
            TrainInput,
            JobResponse,
            _train_models,
        )
    )
    reg.register(
        ToolSpec(
            "export_report",
            "Build the exportable report from local session artifacts.",
            SessionInput,
            ExportReport,
            _export_report,
            llm_allowed=True,
        )
    )
    stubs: list[tuple[str, str, type[BaseModel], type[BaseModel], str, bool]] = [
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
    ]
    for name, desc, inp, out, task, llm_ok in stubs:
        reg.register(ToolSpec(name, desc, inp, out, _not_implemented, task, llm_ok))
    return reg
