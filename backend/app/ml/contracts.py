"""Typed A2<->A3<->A4 ML contracts (A3, T-019, T-020, T-024, T-046).

Production training in `backend/app/ml/train.py` consumes:
- A2's merged T-016 Full Level split (`app.data.split_prepared.prepare_split_with_provenance`
  with `full_level=True` and `save_split_artifact`, persisting `runs/<run_id>/split.json`
  schema v2 with train/calibration/selection/test memberships).
- A2's merged T-015 model-specific preprocessing (`app.data.preprocess.build_preprocessor`
  and `describe_fitted_preprocessor`).

Deprecated legacy helpers (`StringCategoryCaster`, `extract_feature_metadata`,
`temporary_prepare_split`, `temporary_build_preprocessor`,
`temporary_partition_validation_split`) live in `app.ml.legacy_compat` and are re-exported
here ONLY for Legacy LR Replay (`app/scoring/loader.py`), historical `pipeline.joblib`
pickles, and legacy test fixtures until coordinated removal with A4.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from numbers import Real
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.core.errors import ValidationFailed
from app.ml.legacy_compat import (  # DEPRECATED: Legacy LR Replay & test-fixture compatibility
    StringCategoryCaster,
    extract_feature_metadata,
    temporary_build_preprocessor,
    temporary_partition_validation_split,
    temporary_prepare_split,
)
from app.schemas.experiment import DatasetFingerprint
from app.schemas.workflow import CalibrationMethod, ModelName

RUN_METADATA_SCHEMA_VERSION = 1
DEFAULT_TABPFN_FIT_MODE: Literal["fit_preprocessors"] = "fit_preprocessors"
TabPFNFitMode = Literal["fit_preprocessors", "fit_with_cache"]
OutputRepresentation = Literal["dense_float64", "pandas_dataframe"]
SplitLevel = Literal["outer", "full"]


class ExcludedColumn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    reason: str


class RunMetadata(BaseModel):
    """Saved at `<session>/runs/<run_id>/metadata.json` (schema_version = 1)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = RUN_METADATA_SCHEMA_VERSION
    run_id: str
    model_type: ModelName
    score_type: Literal["relative", "calibrated"] = "relative"
    calibration_method: CalibrationMethod = "uncalibrated"
    target: str
    positive_label: str
    classes: list[int]
    input_columns: list[str]
    input_dtypes: dict[str, str]
    excluded_columns: list[ExcludedColumn]
    feature_names_out: list[str]
    feature_groups: dict[str, str]
    seed: int
    dataset_fingerprint: DatasetFingerprint | None = None
    split_artifact_ref: str | None = None
    split_level: SplitLevel | None = None
    split_class_balance: dict[str, dict[str, int]] | None = None
    preprocessing_version: str | None = None
    preprocessing_metadata: dict[str, Any] | None = None
    output_representation: OutputRepresentation | None = None
    categorical_indices: list[int] = Field(default_factory=list)
    fit_mode: TabPFNFitMode | None = None


def effective_tabpfn_fit_mode(metadata: RunMetadata) -> TabPFNFitMode | None:
    """Return effective TabPFN fit_mode, treating legacy TabPFN runs (`None`) as fit_preprocessors.

    Non-TabPFN models always return `None`.
    """
    if metadata.model_type != "tabpfn":
        return None
    return metadata.fit_mode or DEFAULT_TABPFN_FIT_MODE


@dataclass(frozen=True)
class PreparedSplit:
    """Shared train / validation (calibration + selection) / test split consumed by all models."""

    X_train: pd.DataFrame
    X_valid: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_valid: np.ndarray
    y_test: np.ndarray
    train_indices: list[int]
    valid_indices: list[int]
    test_indices: list[int]
    split_strategy: str
    split_class_balance: dict[str, dict[str, int]]
    input_columns: list[str]
    input_dtypes: dict[str, str]
    excluded_columns: list[ExcludedColumn]
    numeric_columns: list[str]
    categorical_columns: list[str]
    target_column: str
    positive_label: str
    classes: list[int]
    seed: int
    warnings: list[str] = field(default_factory=list)
    X_cal: pd.DataFrame | None = None
    X_sel: pd.DataFrame | None = None
    y_cal: np.ndarray | None = None
    y_sel: np.ndarray | None = None
    cal_indices: list[int] | None = None
    sel_indices: list[int] | None = None


@dataclass(frozen=True)
class PreprocessorBundle:
    """Unfitted per-model preprocessing pipeline and its recorded configuration."""

    pipeline: Any
    config: dict[str, Any]
    numeric_columns: list[str]
    categorical_columns: list[str]


SplitBuilder = Callable[..., PreparedSplit]
PreprocessorBuilder = Callable[[ModelName, list[str], list[str]], PreprocessorBundle]


def label_matches(value: object, label: str) -> bool:
    """Match a dataset target cell against the configured positive_label string (same as T-011)."""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value)).casefold() == label.casefold()
    if isinstance(value, Real):
        try:
            return Decimal(str(value)) == Decimal(label)
        except InvalidOperation:
            return False
    return str(value) == label


def encode_binary_target(
    series: pd.Series, positive_label: str
) -> tuple[np.ndarray, pd.Index, int]:
    """Encode a binary target so positive_label -> 1 and the negative class -> 0.

    Returns (encoded_y, valid_index, dropped_missing_count).
    """
    valid_mask = series.notna()
    dropped_missing = int((~valid_mask).sum())
    clean = series.loc[valid_mask]
    unique_values = clean.unique().tolist()
    if len(unique_values) != 2:
        raise ValidationFailed("The target column must contain exactly two classes for training.")
    if not any(label_matches(v, positive_label) for v in unique_values):
        raise ValidationFailed("The configured positive_label does not match the target column.")

    y = np.fromiter(
        (1 if label_matches(v, positive_label) else 0 for v in clean),
        dtype=np.int64,
        count=len(clean),
    )
    if set(np.unique(y).tolist()) != {0, 1}:
        raise ValidationFailed("Target encoding failed to produce both negative and positive rows.")
    return y, clean.index, dropped_missing


__all__ = [
    "DEFAULT_TABPFN_FIT_MODE",
    "RUN_METADATA_SCHEMA_VERSION",
    "ExcludedColumn",
    "OutputRepresentation",
    "PreparedSplit",
    "PreprocessorBuilder",
    "PreprocessorBundle",
    "RunMetadata",
    "SplitBuilder",
    "SplitLevel",
    "StringCategoryCaster",
    "TabPFNFitMode",
    "effective_tabpfn_fit_mode",
    "encode_binary_target",
    "extract_feature_metadata",
    "label_matches",
    "temporary_build_preprocessor",
    "temporary_partition_validation_split",
    "temporary_prepare_split",
]
