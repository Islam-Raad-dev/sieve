"""Typed A2<->A3 ML contracts and temporary A2 adapter (A3, T-019).

A3 never re-implements A2's splitting or preprocessing inside A2's folder. Until T-015
(preprocessing) and T-016 (leakage-aware splitting) are merged on `main`, the temporary
adapter functions below build a stratified split and per-model scikit-learn pipeline behind
the typed `PreparedSplit` and `PreprocessorBundle` interfaces.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from numbers import Real
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.core.errors import ValidationFailed
from app.schemas.workflow import CalibrationMethod, ModelName

RUN_METADATA_SCHEMA_VERSION = 1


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


@dataclass(frozen=True)
class PreparedSplit:
    """Shared train / validation / test split consumed by all models in a training run."""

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


class StringCategoryCaster(BaseEstimator, TransformerMixin):
    """Normalize categorical columns to object strings while preserving missingness as np.nan."""

    def fit(self, X: Any, y: Any = None) -> StringCategoryCaster:
        return self

    def transform(self, X: Any) -> np.ndarray:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        out = np.empty(frame.shape, dtype=object)
        for col_idx in range(frame.shape[1]):
            col = frame.iloc[:, col_idx]
            out[:, col_idx] = [np.nan if pd.isna(v) else str(v) for v in col]
        return out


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


def _class_balance(y: np.ndarray) -> dict[str, int]:
    return {"0": int(np.sum(y == 0)), "1": int(np.sum(y == 1))}


# TEMPORARY: replace with A2 code when T-016 adds the 50/50 calibration/selection validation split
def temporary_partition_validation_split(
    prepared: PreparedSplit,
    *,
    seed: int | None = None,
) -> PreparedSplit:
    """TEMPORARY: replace with A2 code when T-016 adds the calibration/selection partition.

    Splits the validation split 50/50 stratified (fixed seed, original row indices preserved)
    into disjoint calibration and selection sets. If A2 already populated X_cal/X_sel, returns
    `prepared` unchanged.
    """
    if (
        prepared.X_cal is not None
        and prepared.X_sel is not None
        and prepared.y_cal is not None
        and prepared.y_sel is not None
        and prepared.cal_indices is not None
        and prepared.sel_indices is not None
    ):
        return prepared

    y_valid = np.asarray(prepared.y_valid, dtype=np.int64)
    n_valid = len(prepared.X_valid)
    if (
        n_valid != len(y_valid)
        or n_valid != len(prepared.valid_indices)
        or n_valid < 4
        or min(int(np.sum(y_valid == 0)), int(np.sum(y_valid == 1))) < 2
    ):
        raise ValidationFailed(
            "Not enough examples of both classes in the validation split to create "
            "calibration and selection sets."
        )

    effective_seed = prepared.seed if seed is None else seed
    val_positions = np.arange(n_valid)
    try:
        cal_pos, sel_pos, y_cal, y_sel = train_test_split(
            val_positions,
            y_valid,
            test_size=0.5,
            random_state=effective_seed + 2,
            stratify=y_valid,
        )
    except ValueError as exc:
        raise ValidationFailed(
            "Could not stratify the validation set into calibration and selection splits."
        ) from exc

    for part_y in (y_cal, y_sel):
        if len(np.unique(part_y)) < 2:
            raise ValidationFailed(
                "Both calibration and selection splits must contain positive and negative examples."
            )

    X_cal = prepared.X_valid.iloc[cal_pos].reset_index(drop=True)
    X_sel = prepared.X_valid.iloc[sel_pos].reset_index(drop=True)
    cal_indices = [int(prepared.valid_indices[i]) for i in cal_pos]
    sel_indices = [int(prepared.valid_indices[i]) for i in sel_pos]

    updated_balance = dict(prepared.split_class_balance)
    updated_balance["calibration"] = _class_balance(y_cal)
    updated_balance["selection"] = _class_balance(y_sel)

    return replace(
        prepared,
        X_cal=X_cal,
        X_sel=X_sel,
        y_cal=np.asarray(y_cal, dtype=np.int64),
        y_sel=np.asarray(y_sel, dtype=np.int64),
        cal_indices=cal_indices,
        sel_indices=sel_indices,
        split_class_balance=updated_balance,
    )


# TEMPORARY: replace with A2 code when T-015/T-016 are merged
def temporary_prepare_split(
    df: pd.DataFrame,
    *,
    target_column: str,
    positive_label: str,
    confirmed_features: list[str],
    seed: int,
) -> PreparedSplit:
    """TEMPORARY: replace with A2 code when T-015/T-016 are merged.

    Builds a deterministic stratified 60/20/20 train/valid/test split on confirmed features.
    """
    if target_column not in df.columns:
        raise ValidationFailed("The configured target_column is not present in the dataset.")

    features = list(dict.fromkeys(confirmed_features))
    if not features:
        raise ValidationFailed("At least one feature must be confirmed before training.")
    if target_column in features:
        raise ValidationFailed("Confirmed features must not include the target column.")
    missing_cols = [c for c in features if c not in df.columns]
    if missing_cols:
        raise ValidationFailed("Confirmed features must name columns in the dataset.")

    excluded = [
        ExcludedColumn(name=str(col), reason="not in confirmed_features")
        for col in df.columns
        if col != target_column and col not in features
    ]

    y, valid_index, dropped_missing = encode_binary_target(df[target_column], positive_label)
    warnings: list[str] = [
        "Using temporary stratified 60/20/20 split adapter until A2 splitting (T-016) is merged."
    ]
    if dropped_missing > 0:
        warnings.append(f"Dropped {dropped_missing} row(s) with missing target values.")

    X_all = df.loc[valid_index, features].copy()
    positions = np.arange(len(X_all))

    if len(positions) < 6 or min(int(np.sum(y == 0)), int(np.sum(y == 1))) < 3:
        raise ValidationFailed(
            "Not enough examples of both classes to create train, validation, and test splits."
        )

    try:
        train_pos, temp_pos, y_train, y_temp = train_test_split(
            positions, y, test_size=0.4, random_state=seed, stratify=y
        )
        valid_pos, test_pos, y_valid, y_test = train_test_split(
            temp_pos, y_temp, test_size=0.5, random_state=seed + 1, stratify=y_temp
        )
    except ValueError as exc:
        raise ValidationFailed(
            "Could not stratify the dataset into train, validation, and test splits."
        ) from exc

    for split_y in (y_train, y_valid, y_test):
        if len(np.unique(split_y)) < 2:
            raise ValidationFailed(
                "Each split must contain both classes; dataset has too few minority examples."
            )

    X_train = X_all.iloc[train_pos].reset_index(drop=True)
    X_valid = X_all.iloc[valid_pos].reset_index(drop=True)
    X_test = X_all.iloc[test_pos].reset_index(drop=True)

    numeric_cols = [
        c
        for c in features
        if pd.api.types.is_numeric_dtype(X_all[c]) and not pd.api.types.is_bool_dtype(X_all[c])
    ]
    categorical_cols = [c for c in features if c not in numeric_cols]

    base_split = PreparedSplit(
        X_train=X_train,
        X_valid=X_valid,
        X_test=X_test,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        train_indices=[int(valid_index[i]) for i in train_pos],
        valid_indices=[int(valid_index[i]) for i in valid_pos],
        test_indices=[int(valid_index[i]) for i in test_pos],
        split_strategy="stratified",
        split_class_balance={
            "train": _class_balance(y_train),
            "valid": _class_balance(y_valid),
            "test": _class_balance(y_test),
        },
        input_columns=features,
        input_dtypes={c: str(X_all[c].dtype) for c in features},
        excluded_columns=excluded,
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        target_column=target_column,
        positive_label=positive_label,
        classes=[0, 1],
        seed=seed,
        warnings=warnings,
    )
    return temporary_partition_validation_split(base_split, seed=seed)


# TEMPORARY: replace with A2 code when T-015/T-016 are merged
def temporary_build_preprocessor(
    model_type: ModelName,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> PreprocessorBundle:
    """TEMPORARY: replace with A2 code when T-015/T-016 are merged.

    Returns an unfitted per-model preprocessing pipeline (scaling enabled for LR).
    """
    transformers: list[tuple[str, Any, list[str]]] = []
    scale_numeric = model_type == "logistic_regression"

    if numeric_columns:
        num_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
        ]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), list(numeric_columns)))

    if categorical_columns:
        cat_steps: list[tuple[str, Any]] = [
            ("cast", StringCategoryCaster()),
            ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        transformers.append(("cat", Pipeline(cat_steps), list(categorical_columns)))

    if not transformers:
        raise ValidationFailed("At least one numeric or categorical feature is required.")

    pipeline = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    config: dict[str, Any] = {
        "source": "temporary_a3_adapter_until_T015",
        "model_type": model_type,
        "numeric_columns": list(numeric_columns),
        "categorical_columns": list(categorical_columns),
        "numeric_imputer": "median",
        "numeric_scaler": "standard" if scale_numeric else "none",
        "categorical_imputer": "constant(__missing__)",
        "categorical_encoder": "one_hot(handle_unknown=ignore)",
    }
    return PreprocessorBundle(
        pipeline=pipeline,
        config=config,
        numeric_columns=list(numeric_columns),
        categorical_columns=list(categorical_columns),
    )


def extract_feature_metadata(
    fitted_pipeline: ColumnTransformer,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> tuple[list[str], dict[str, str]]:
    """Return (feature_names_out, feature_groups) in the exact transformed matrix column order."""
    feature_names_out: list[str] = []
    feature_groups: dict[str, str] = {}

    for col in numeric_columns:
        feature_names_out.append(col)
        feature_groups[col] = col

    if categorical_columns:
        cat_pipe = fitted_pipeline.named_transformers_["cat"]
        encoder: OneHotEncoder = cat_pipe.named_steps["encoder"]
        raw_names = [str(name) for name in encoder.get_feature_names_out(categorical_columns)]
        offset = 0
        for orig_col, categories in zip(categorical_columns, encoder.categories_, strict=True):
            count = len(categories)
            for encoded in raw_names[offset : offset + count]:
                unique_name = encoded if encoded not in feature_groups else f"cat__{encoded}"
                feature_names_out.append(unique_name)
                feature_groups[unique_name] = orig_col
            offset += count

    return feature_names_out, feature_groups
