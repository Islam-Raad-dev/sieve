"""Tool definitions. All 11 allowlisted tools are registered with schema validation (T-029)."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from numbers import Real

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.core.errors import AppError, QualityBlocked, ValidationFailed, WarningsNotAcknowledged
from app.core.export import build_report
from app.core.session_store import SESSION_ID_RE
from app.data import finding_codes as codes
from app.data.eda import run_eda as run_aggregate_eda
from app.data.inspection import inspect_dataframe
from app.data.leakage import detect_leakage
from app.data.pii import detect_pii
from app.data.quality import assess_quality, load_csv, load_findings, sort_findings
from app.data.split import split_dataset
from app.data.split_artifacts import load_split_artifact
from app.data.upload import check_session_bytes, parse_csv, read_session_csv
from app.explain.shap_explain import explain_global as run_explain_global
from app.explain.shap_explain import explain_local as run_explain_local
from app.ml.compare import compare_models
from app.ml.storage import list_run_ids
from app.ml.train import TRAIN_JOB_KIND, register_train_job
from app.schemas.common import Finding, Severity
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
from app.scoring.loader import select_run_id
from app.scoring.score import score_leads as run_score_leads
from app.scoring.uploads import read_new_leads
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
    df: pd.DataFrame = read_session_csv(data)
    return inspect_dataframe(df, file_size_bytes=len(data))


def _get_job_status(ctx: ToolContext, inp: JobInput) -> JobResponse:
    record = ctx.jobs.get(inp.session_id, inp.job_id)
    return JobResponse.model_validate(record.model_dump())


def _export_report(ctx: ToolContext, inp: SessionInput) -> ExportReport:
    quality_report = _assess_quality(ctx, inp)
    return build_report(ctx.store, inp.session_id, quality_report.findings)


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
    dataframe = read_session_csv(data)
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

    for field in ("group_column", "time_column"):
        split_column = getattr(config, field)
        if split_column is None:
            continue
        if split_column not in dataframe.columns:
            raise ValidationFailed(f"The request is invalid: {field} must name a dataset column.")
        if split_column == config.target_column:
            raise ValidationFailed(
                f"The request is invalid: {field} must not be the target_column."
            )
        # [ASSUMPTION] A split column is not also a model input (to confirm with A2).
        if split_column in config.confirmed_features:
            raise ValidationFailed(
                f"The request is invalid: {field} must not be in confirmed_features."
            )
    personal = config.personal_data_columns
    if any(column not in dataframe.columns for column in personal):
        raise ValidationFailed(
            "The request is invalid: personal_data_columns must name dataset columns."
        )
    if config.target_column in personal:
        raise ValidationFailed(
            "The request is invalid: personal_data_columns must not include target_column."
        )
    # Personal data is never a model input (FR-006, T-013).
    if set(personal) & set(config.confirmed_features):
        raise ValidationFailed(
            "The request is invalid: a column cannot be both personal data and a confirmed feature."
        )

    # Team decision 2026-12-03 (docs/ARCHITECTURE.md D-7): a group split and a time split are
    # not combined in the MVP, so the session config accepts at most one split column.
    if config.group_column is not None and config.time_column is not None:
        raise ValidationFailed(
            "The request is invalid: group_column and time_column cannot be combined yet; "
            "choose one."
        )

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


QUALITY_THRESHOLD_KEYS = (
    "min_rows",
    "min_minority_class_count",
    "missing_fraction_warning",
    "missing_fraction_blocker",
    "high_cardinality_unique_ratio",
    "high_cardinality_max_unique",
    "severe_imbalance_minority_ratio",
    "leakage_single_feature_auc",
    "leakage_unusual_auc",
    "leakage_fill_pattern_auc",
    "leakage_fill_pattern_high_auc",
    "pii_value_match_fraction",
    "pii_email_match_fraction",
    "pii_email_min_count",
)


def _drop_unused_columns(findings: list[Finding], config: SessionConfigResponse) -> list[Finding]:
    """Leave out quality findings about columns the user did not confirm as model inputs.

    Repeated IDs stay: they mean the same lead may be in the data twice, which affects
    training even when the ID column is not a model input. With no confirmed features every
    column is reported.
    """
    if not config.confirmed_features:
        return findings
    used = {
        None,
        config.target_column,
        config.group_column,
        config.time_column,
        *config.confirmed_features,
    }
    return [f for f in findings if f.column in used or f.code == codes.DUPLICATE_IDS]


def _assess_quality(ctx: ToolContext, inp: SessionInput) -> QualityReport:
    metadata = ctx.store.load(inp.session_id)
    data = ctx.store.dataset_path(inp.session_id).read_bytes()
    # Uploads are comma-separated (app.data.upload.parse_csv), so do not sniff here.
    check_session_bytes(data)
    loaded = load_csv(data, delimiter=",")
    df = loaded.dataframe
    findings = load_findings(loaded)
    if metadata.config is None:
        findings += assess_quality(df, None, ctx.thresholds)
        findings += detect_pii(df, ctx.thresholds)
    else:
        config = SessionConfigResponse.model_validate(metadata.config)
        features = config.confirmed_features
        findings += _drop_unused_columns(
            assess_quality(df, config.target_column, ctx.thresholds, features), config
        )
        # Every column: the Setup page builds its personal-data review from these findings.
        findings += detect_pii(df, ctx.thresholds, features)
        findings += detect_leakage(
            df,
            config.target_column,
            config.prediction_moment,
            ctx.thresholds,
            # Check only the confirmed features; with none confirmed, check every column.
            features or None,
        )
    findings = sort_findings(findings)
    return QualityReport(
        session_id=inp.session_id,
        can_continue=not any(f.severity == Severity.BLOCKER for f in findings),
        findings=findings,
        thresholds={key: getattr(ctx.thresholds, key) for key in QUALITY_THRESHOLD_KEYS},
    )


def _check_training_allowed(
    ctx: ToolContext, session_id: str, config: SessionConfigResponse
) -> list[str]:
    """Refuse training on BLOCKERs or unaccepted WARNINGs (FR-007).

    Returns the IDs of the current WARNINGs, all accepted by the user, so they can be recorded
    with the run. Acknowledged IDs that are not current WARNINGs are ignored, which is also why
    acknowledging a BLOCKER has no effect.
    """
    findings = _assess_quality(ctx, SessionInput(session_id=session_id)).findings
    if any(f.severity == Severity.BLOCKER for f in findings):
        raise QualityBlocked()
    warnings = [f.id for f in findings if f.severity == Severity.WARNING]
    waiting = len(set(warnings) - set(config.acknowledged_warnings))
    if waiting:
        noun = "warning needs" if waiting == 1 else "warnings need"
        raise WarningsNotAcknowledged(
            f"{waiting} data-quality {noun} your confirmation. Open Data quality, review and "
            "accept before training."
        )
    return warnings


def _train_models(ctx: ToolContext, inp: TrainInput) -> JobResponse:
    metadata = ctx.store.load(inp.session_id)
    if metadata.config is None:
        raise ValidationFailed("Session configuration must be saved before training.")
    config = SessionConfigResponse.model_validate(metadata.config)
    if not config.confirmed_features:
        raise ValidationFailed("At least one feature must be confirmed before training.")
    if not inp.request.models:
        raise ValidationFailed("The request is invalid: models must include at least one model.")

    user_overrides = _check_training_allowed(ctx, inp.session_id, config)
    register_train_job(ctx.jobs, ctx.store, thresholds=ctx.thresholds)
    record = ctx.jobs.submit(
        inp.session_id,
        TRAIN_JOB_KIND,
        {
            "session_id": inp.session_id,
            "models": list(inp.request.models),
            "seed": inp.request.seed,
            "user_overrides": user_overrides,
        },
    )
    return JobResponse.model_validate(record.model_dump())


def _compare_models(ctx: ToolContext, inp: SessionInput) -> ModelComparison:
    return compare_models(ctx.store, inp.session_id)


def _explain_global(ctx: ToolContext, inp: SessionInput) -> GlobalExplanation:
    with ctx.jobs.heavy_operation():
        return run_explain_global(ctx.store, inp.session_id)


def _explain_local(ctx: ToolContext, inp: LocalExplainInput) -> LocalExplanation:
    with ctx.jobs.heavy_operation():
        return run_explain_local(ctx.store, inp.session_id, inp.row_index)


def _score_leads(ctx: ToolContext, inp: ScoreInput) -> ScoringResult:
    raw = read_new_leads(ctx.store, inp.session_id, inp.upload_id)
    df = parse_csv(raw)
    with ctx.jobs.heavy_operation():
        return run_score_leads(ctx.store, inp.session_id, df)


def _run_eda(ctx: ToolContext, inp: SessionInput) -> EdaReport:
    metadata = ctx.store.load(inp.session_id)
    if metadata.config is None:
        raise ValidationFailed("Save session setup before running data exploration.")
    config = SessionConfigResponse.model_validate(metadata.config)
    df = read_session_csv(ctx.store.dataset_path(inp.session_id).read_bytes())

    cohort_positions: list[int] | None = None
    split_artifact_ref: str | None = None
    extra_limitations: list[str] = []

    if list_run_ids(ctx.store, inp.session_id):
        try:
            run_id = select_run_id(ctx.store, inp.session_id)
            artifact = load_split_artifact(ctx.store, inp.session_id, run_id)
            if (
                artifact.target_column == config.target_column
                and artifact.group_column == config.group_column
                and artifact.time_column == config.time_column
            ):
                cohort_positions = list(artifact.train)
                split_artifact_ref = f"runs/{run_id}/split.json"
        except AppError:
            cohort_positions = None

    if cohort_positions is None:
        try:
            split = split_dataset(
                df,
                config.target_column,
                seed=42,
                group_column=config.group_column,
                time_column=config.time_column,
                full_level=False,
            )
            cohort_positions = list(split["train"])
        except ValidationFailed:
            cohort_positions = [
                int(i) for i in range(len(df)) if pd.notna(df[config.target_column].iloc[i])
            ]
            extra_limitations.append(
                "Pre-split exploration used all known-outcome rows because a leakage-safe "
                "train/validation/test split could not yet be formed."
            )

    report = run_aggregate_eda(
        inp.session_id,
        df,
        config.target_column,
        positive_label=config.positive_label,
        cohort_positions=cohort_positions,
        approved_columns=config.confirmed_features or None,
        personal_data_columns=config.personal_data_columns,
        split_artifact_ref=split_artifact_ref,
    )
    if extra_limitations:
        report = report.model_copy(
            update={"limitations": [*report.limitations, *extra_limitations]}
        )
    return report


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
            "assess_quality",
            "Data-quality, leakage, and personal-data findings (BLOCKER/WARNING/INFO) and "
            "whether the workflow can continue.",
            SessionInput,
            QualityReport,
            _assess_quality,
        )
    )
    reg.register(
        ToolSpec(
            "run_eda",
            "Conversion rate, distributions, and charts.",
            SessionInput,
            EdaReport,
            _run_eda,
            llm_allowed=True,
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
            "compare_models",
            "Model comparison with random and prior-rate baselines.",
            SessionInput,
            ModelComparison,
            _compare_models,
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
    reg.register(
        ToolSpec(
            "explain_global",
            "Which features the selected model relies on overall.",
            SessionInput,
            GlobalExplanation,
            _explain_global,
            llm_allowed=True,
        )
    )
    reg.register(
        ToolSpec(
            "explain_local",
            "Why the model scored one lead the way it did.",
            LocalExplainInput,
            LocalExplanation,
            _explain_local,
            llm_allowed=True,
        )
    )
    reg.register(
        ToolSpec(
            "score_leads",
            "Score and rank a new-leads file.",
            ScoreInput,
            ScoringResult,
            _score_leads,
            llm_allowed=False,
        )
    )
    return reg
