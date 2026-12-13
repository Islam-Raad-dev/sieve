"""ExperimentRecord: saved as JSON for every training run (AGENTS.md §3, T-019)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.workflow import CalibrationReport, MetricConfidenceInterval, Metrics


class DatasetFingerprint(BaseModel):
    sha256: str
    rows: int
    columns: int


class FeatureDecision(BaseModel):
    feature: str
    reason: str


class ClassImbalanceRecord(BaseModel):
    """Training-split class distribution and imbalance weights applied (T-047, D6)."""

    strategy: str
    computed_on: str = "train"
    train_class_counts: dict[str, int]
    train_positive_rate: float
    class_weight: str | None = None
    effective_weights: dict[str, float] = Field(default_factory=dict)
    scale_pos_weight: float | None = None


class ExperimentRecord(BaseModel):
    schema_version: int = 1
    run_id: str
    timestamp: datetime
    dataset: DatasetFingerprint
    target_definition: str = Field(description="Target column and positive label.")
    prediction_moment: str
    features_used: list[str]
    features_excluded: list[FeatureDecision]
    split_strategy: str = Field(description="chronological | group | stratified")
    seed: int
    split_class_balance: dict[str, dict[str, int]] = Field(default_factory=dict)
    split_artifact_ref: str | None = Field(
        default=None,
        description=(
            "Session-relative reference to the persisted A2 split artifact "
            "(runs/<run_id>/split.json) when mandatory for this run; null for legacy runs."
        ),
    )
    split_level: Literal["outer", "full"] | None = Field(
        default=None,
        description=(
            "Durable split-level discriminator written by A3 ('full' for verified Full Level "
            "60/10/10/20 runs; 'outer' or null for historical outer-only runs)."
        ),
    )
    class_imbalance: ClassImbalanceRecord | None = None
    preprocessing_config: dict[str, Any]
    preprocessing_version: str | None = None
    preprocessing_metadata: dict[str, Any] | None = None
    output_representation: Literal["dense_float64", "pandas_dataframe"] | None = None
    categorical_indices: list[int] = Field(default_factory=list)
    fit_mode: Literal["fit_preprocessors", "fit_with_cache"] | None = None
    model_name: str
    model_version: str
    score_type: Literal["relative", "calibrated"] = "relative"
    calibration: CalibrationReport | None = None
    hyperparameters: dict[str, Any]
    primary_metric: str
    selection_basis: str = "validation"
    selected_for_test: bool = False
    test_evaluation_count: int = 0
    validation_metrics: Metrics
    test_metrics: Metrics | None = None
    test_confidence_intervals: dict[str, MetricConfidenceInterval] | None = None
    training_time_s: float
    inference_time_s: float | None = None
    warnings: list[str] = Field(default_factory=list)
    user_overrides: list[str] = Field(default_factory=list)
    library_versions: dict[str, str]
    model_license: str | None = None
    model_limits: dict[str, Any] | None = None
    skipped_models: dict[str, str] = Field(default_factory=dict)
