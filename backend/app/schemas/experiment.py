"""ExperimentRecord: saved as JSON for every training run (AGENTS.md §3, T-019)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.workflow import CalibrationReport, Metrics


class DatasetFingerprint(BaseModel):
    sha256: str
    rows: int
    columns: int


class FeatureDecision(BaseModel):
    feature: str
    reason: str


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
    preprocessing_config: dict[str, Any]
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
    training_time_s: float
    inference_time_s: float | None = None
    warnings: list[str] = Field(default_factory=list)
    user_overrides: list[str] = Field(default_factory=list)
    library_versions: dict[str, str]
