"""Schemas for workflow endpoints: config, quality, EDA, jobs, models, explain, score, export, chat.

Most of these endpoints are stubs (HTTP 501) until their backlog task is done; the schemas
are the contract both sides build against. Change them only with a PR note (AGENTS.md §7).
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.jobs import JobError, JobStatus
from app.schemas.common import Finding


class PrimaryMetric(StrEnum):
    PR_AUC = "pr_auc"
    PRECISION_AT_K = "precision_at_k"
    ROC_AUC = "roc_auc"
    F1 = "f1"


ModelName = Literal["logistic_regression", "random_forest", "xgboost", "tabpfn"]
CalibrationMethod = Literal["uncalibrated", "platt", "isotonic"]


# --- config (T-011) ------------------------------------------------------------------
class SessionConfigRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_column: str = Field(min_length=1, max_length=256)
    positive_label: str | None = Field(
        default=None, description="Target value meaning 'converted'. Required if not boolean/0-1."
    )
    prediction_moment: str = Field(
        min_length=1,
        max_length=1000,
        description="When the prediction is made, e.g. 'after first contact, before demo'.",
    )
    confirmed_features: list[str] = Field(default_factory=list)
    acknowledged_warnings: list[str] = Field(
        default_factory=list, description="IDs of WARNING findings the user accepted."
    )
    primary_metric: PrimaryMetric = PrimaryMetric.PR_AUC
    k: int | None = Field(default=None, ge=1, description="K for Precision@K (asked from user).")
    group_column: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        description=(
            "Optional column whose rows belong together (e.g. account ID); the split keeps each "
            "group in one part. Cannot be combined with time_column yet."
        ),
    )
    time_column: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        description=(
            "Optional date column for a time-based split (older rows train, newer rows "
            "evaluate). Cannot be combined with group_column yet."
        ),
    )
    personal_data_columns: list[str] = Field(
        default_factory=list,
        description=(
            "Columns the user confirmed as personal data after reviewing Sieve's suggestions "
            "(FR-006). They are never model inputs, so they must not be in confirmed_features."
        ),
    )


class SessionConfigResponse(SessionConfigRequest):
    session_id: str
    updated_at: datetime


class CohortLockRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0, lt=2**32, strict=True)


class CohortManifestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    algorithm_version: Literal["cohort-lock-v1"]
    revision: int = Field(ge=1)
    session_id: str
    status: Literal["LOCKED", "TRAINING", "TRAINED", "FAILED"]
    seed: int = Field(ge=0, lt=2**32)
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_rows: int = Field(ge=1)
    dataset_columns: int = Field(ge=1)
    split_artifact_ref: str
    split_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split_algorithm_version: str
    disclosure_policy_version: str
    demo_min_cell_count: int = Field(ge=5)
    charts_available: Literal[False] = False
    disclosure_status: Literal["suppressed_until_privacy_approval"]
    created_at: datetime
    selected_run_id: str | None = None


# --- quality (T-012, T-013) ----------------------------------------------------------
class QualityReport(BaseModel):
    session_id: str
    can_continue: bool = Field(description="False if any BLOCKER exists.")
    findings: list[Finding]
    thresholds: dict[str, float | int]


# --- EDA (T-017) ---------------------------------------------------------------------
class ChartSpec(BaseModel):
    id: str
    title: str
    plotly: dict[str, Any] = Field(description="Plotly figure JSON (data + layout).")


class EdaReport(BaseModel):
    session_id: str
    analysis_status: Literal["available", "suppressed", "unavailable"] = "available"
    conversion_rate: float | None = Field(default=None, ge=0, le=1)
    target_distribution: dict[str, int] | None = None
    charts: list[ChartSpec]
    insights: list[str] = Field(description="Descriptive, non-causal statements.")
    analyzed_cohort: dict[str, Any] | None = None
    dataset_fingerprint: dict[str, Any] | None = None
    provenance: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    limitations: list[str] = Field(default_factory=list)


# --- training & jobs (T-019..T-024) --------------------------------------------------
class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[ModelName] = Field(
        default_factory=lambda: ["logistic_regression", "random_forest", "xgboost", "tabpfn"]
    )
    seed: int = 42


class JobResponse(BaseModel):
    job_id: str
    session_id: str
    kind: str
    status: JobStatus
    progress: float
    message: str
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: JobError | None = None
    result: dict[str, Any] | None = None


class Metrics(BaseModel):
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    roc_auc: float | None = None
    pr_auc: float | None = None
    precision_at_k: float | None = None
    brier: float | None = None
    log_loss: float | None = None


class MetricConfidenceInterval(BaseModel):
    """Bootstrap percentile confidence interval for one holdout test metric (T-037)."""

    lower: float = Field(ge=0.0)
    upper: float = Field(ge=0.0)
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    n_bootstrap: int = Field(default=500, ge=10)


class CalibrationCurveBin(BaseModel):
    bin_index: int = Field(ge=0)
    bin_lower: float = Field(ge=0.0, le=1.0)
    bin_upper: float = Field(ge=0.0, le=1.0)
    count: int = Field(ge=0)
    mean_predicted: float | None = None
    observed_rate: float | None = None


class CalibrationCandidateMetrics(BaseModel):
    method: CalibrationMethod
    status: Literal["evaluated", "skipped"] = "evaluated"
    reason: str | None = None
    brier: float | None = None
    log_loss: float | None = None
    selected: bool = False
    curve: list[CalibrationCurveBin] = Field(default_factory=list)


class CalibrationReport(BaseModel):
    selected_method: CalibrationMethod = "uncalibrated"
    score_type: Literal["relative", "calibrated"] = "relative"
    calibration_set_size: int = Field(ge=0)
    selection_set_size: int = Field(ge=0)
    isotonic_min_rows: int = Field(ge=2)
    n_bins: int = Field(ge=2)
    brier: float | None = None
    log_loss: float | None = None
    candidates: list[CalibrationCandidateMetrics] = Field(default_factory=list)
    curve: list[CalibrationCurveBin] = Field(default_factory=list)
    plot: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)


class ModelResult(BaseModel):
    model_name: ModelName
    status: Literal["ok", "failed", "skipped"]
    reason: str | None = None
    validation_metrics: Metrics | None = None
    test_metrics: Metrics | None = None
    test_confidence_intervals: dict[str, MetricConfidenceInterval] | None = None
    training_time_s: float | None = None
    inference_time_s: float | None = None
    calibrated: bool = False
    calibration: CalibrationReport | None = None
    limitations: list[str] = Field(default_factory=list)


class BaselineResult(BaseModel):
    name: Literal["random_ranking", "prior_rate"]
    validation_metrics: Metrics
    test_metrics: Metrics | None = None


class ModelComparison(BaseModel):
    session_id: str
    primary_metric: PrimaryMetric
    k: int | None
    models: list[ModelResult]
    baselines: list[BaselineResult]
    selected_model: ModelName | None
    selection_basis: str = "validation"


# --- explain (T-025) -----------------------------------------------------------------
CAUSAL_DISCLAIMER = (
    "These numbers describe how the model uses each feature. They do not show cause and effect."
)


class FeatureImportance(BaseModel):
    feature: str
    mean_abs_contribution: float


AttributionUnit = Literal["log_odds", "class_1_probability"]


class ExplanationContext(BaseModel):
    run_id: str
    attribution_unit: AttributionUnit
    score_kind: Literal["relative_score", "calibrated_probability"]
    validation_row_count: int = Field(ge=1, description="Size of the full validation partition.")
    provenance: Literal["persisted", "stratified_replay"]


class GlobalExplanation(BaseModel):
    session_id: str
    model_name: ModelName
    method: Literal["shap", "coefficients", "feature_importance"]
    features: list[FeatureImportance]
    plot: dict[str, Any] | None = None
    disclaimer: str = CAUSAL_DISCLAIMER
    context: ExplanationContext | None = None
    explained_row_count: int | None = Field(default=None, ge=1)


class LocalExplanationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row_index: int = Field(
        ge=0, strict=True, description="Zero-based position in validation order."
    )


class FeatureContribution(BaseModel):
    feature: str
    value: str | None
    contribution: float


class LocalExplanation(BaseModel):
    session_id: str
    model_name: ModelName
    row_index: int
    score: float = Field(description="Raw base-estimator class-1 score, before calibration.")
    base_value: float
    contributions: list[FeatureContribution]
    disclaimer: str = CAUSAL_DISCLAIMER
    context: ExplanationContext | None = None
    base_model_output: float | None = Field(default=None, description="Output in SHAP units.")
    calibrated_probability: float | None = Field(default=None, ge=0, le=1)


# --- scoring (T-027) -----------------------------------------------------------------
class RankedLead(BaseModel):
    rank: int = Field(ge=1)
    row_index: int = Field(ge=0)
    score: float
    top_factors: list[str] = Field(default_factory=list)


class ScoringResult(BaseModel):
    session_id: str
    model_name: ModelName
    model_version: str
    score_kind: Literal["calibrated_probability", "relative_score"] = Field(
        description="Uncalibrated scores are relative rankings, never real probabilities."
    )
    scored_count: int
    leads: list[RankedLead]
    warnings: list[Finding] = Field(default_factory=list)


# --- export (T-034) ------------------------------------------------------------------
class ExportReport(BaseModel):
    session_id: str
    generated_at: datetime
    summary: str
    dataset: dict[str, Any]
    quality_findings: list[Finding]
    user_overrides: list[str]
    model_comparison: ModelComparison | None = None
    limitations: list[str]


# --- chat (T-031, T-032) -------------------------------------------------------------
class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=2000)
