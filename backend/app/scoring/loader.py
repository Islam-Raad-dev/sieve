"""Load a saved training run for scoring and explanations (A4, T-025, T-027).

Read-only: never refits. Supports:
- All 4 core model families (`logistic_regression`, `random_forest`, `xgboost`, `tabpfn`),
- Both `relative` and `calibrated` runs (via A3's run-bound `load_calibrator`),
- Version-aware pipeline validation: A2 T-015 `ModelPreprocessor` (via
  `describe_fitted_preprocessor`) AND Legacy LR Replay (`ColumnTransformer`),
- Authoritative selected-model resolution from `<session>/runs/evaluation.json` (with
  timestamp fallback for legacy sessions), and
- Persisted A2 split recovery via `load_validation_rows` (with Legacy LR Replay fallback
  via `rebuild_split` ONLY when `split_artifact_ref is None`).

Joblib files are pickles: only load files the backend itself wrote inside the session root.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.core.errors import AppError, InvalidSessionId, SessionCorrupted, ValidationFailed
from app.core.session_store import SessionStore
from app.data.preprocess import ModelPreprocessor, describe_fitted_preprocessor
from app.data.split_artifacts import load_validation_rows
from app.data.upload import parse_csv
from app.ml.contracts import (
    RUN_METADATA_SCHEMA_VERSION,
    PreparedSplit,
    RunMetadata,
    StringCategoryCaster,
    extract_feature_metadata,
    temporary_prepare_split,
)
from app.ml.storage import (
    CALIBRATOR_FILENAME,
    EVALUATION_FILENAME,
    EXPERIMENT_RECORD_FILENAME,
    METADATA_FILENAME,
    MODEL_FILENAME,
    PIPELINE_FILENAME,
    RUNS_DIRNAME,
    SPLIT_FILENAME,
    list_run_ids,
    load_calibrator,
    load_evaluation_record,
    validate_run_id,
)
from app.schemas.experiment import ExperimentRecord

# Reader compatibility is independent of the version the trainer currently writes.
SUPPORTED_LR_MODEL_VERSION = "1.0"
SUPPORTED_MODEL_VERSIONS: dict[str, str] = {
    "logistic_regression": "1.0",
    "random_forest": "1.0",
    "xgboost": "1.0",
    "tabpfn": "v2",
}
SUPPORTED_EXPERIMENT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class RunBundle:
    model: Any
    pipeline: Any
    calibrator: Any | None
    metadata: RunMetadata


def _check_session(store: SessionStore, session_id: str) -> None:
    try:
        store.load(session_id)
    except (SessionCorrupted, OSError, RuntimeError):
        raise SessionCorrupted() from None


def _run_path(store: SessionStore, session_id: str, run_id: str, *parts: str) -> Path:
    try:
        return store.resolve_in_session(session_id, RUNS_DIRNAME, run_id, *parts)
    except (InvalidSessionId, OSError, RuntimeError):
        raise SessionCorrupted("This training run has an invalid artifact path.") from None


def _read_record(path: Path) -> ExperimentRecord:
    try:
        record = ExperimentRecord.model_validate_json(path.read_bytes(), strict=True)
    except (OSError, ValidationError):
        raise SessionCorrupted("This experiment record is damaged.") from None
    if "schema_version" not in record.model_fields_set or (
        record.schema_version != SUPPORTED_EXPERIMENT_SCHEMA_VERSION
    ):
        raise SessionCorrupted("This experiment record uses an unsupported schema version.")
    if record.timestamp.utcoffset() is None:
        raise SessionCorrupted("This experiment record has an invalid timestamp.")
    return record


def _read_metadata(path: Path) -> RunMetadata:
    try:
        metadata = RunMetadata.model_validate_json(path.read_bytes(), strict=True)
    except (OSError, ValidationError):
        raise SessionCorrupted("This run metadata file is damaged.") from None
    if "schema_version" not in metadata.model_fields_set or (
        metadata.schema_version != RUN_METADATA_SCHEMA_VERSION
    ):
        raise SessionCorrupted("This run metadata uses an unsupported schema version.")
    return metadata


def _validate_records(run_id: str, metadata: RunMetadata, record: ExperimentRecord) -> None:
    if (
        metadata.run_id != run_id
        or record.run_id != run_id
        or metadata.model_type != record.model_name
        or metadata.score_type != record.score_type
        or metadata.seed != record.seed
        or metadata.input_columns != record.features_used
        or metadata.split_artifact_ref != record.split_artifact_ref
    ):
        raise SessionCorrupted("This training run has inconsistent artifacts.")
    expected_version = SUPPORTED_MODEL_VERSIONS.get(metadata.model_type)
    if expected_version is None or record.model_version != expected_version:
        raise SessionCorrupted("This saved model version is unsupported.")
    if metadata.score_type not in ("relative", "calibrated"):
        raise SessionCorrupted("This saved score type is unsupported.")
    if metadata.classes != [0, 1]:
        raise SessionCorrupted("This training run has an unexpected class order.")
    if record.target_definition != f"{metadata.target} == {metadata.positive_label}":
        raise SessionCorrupted("This training run has an inconsistent target definition.")

    input_columns = set(metadata.input_columns)
    output_names = set(metadata.feature_names_out)
    if (
        not input_columns
        or len(input_columns) != len(metadata.input_columns)
        or set(metadata.input_dtypes) != input_columns
        or metadata.target in input_columns
        or len(output_names) != len(metadata.feature_names_out)
        or set(metadata.feature_groups) != output_names
        or set(metadata.feature_groups.values()) != input_columns
    ):
        raise SessionCorrupted("This training run has an invalid feature mapping.")
    try:
        for dtype in metadata.input_dtypes.values():
            pd.api.types.pandas_dtype(dtype)
    except (TypeError, ValueError):
        raise SessionCorrupted("This training run has an invalid input dtype.") from None


def _load_binary(path: Path) -> Any:
    try:
        return joblib.load(path)
    except Exception:  # noqa: BLE001 - pickle decoding can raise arbitrary exceptions
        raise SessionCorrupted("This training run has an unreadable model or pipeline.") from None


def _validate_legacy_transformed_features(
    pipeline: ColumnTransformer, metadata: RunMetadata
) -> None:
    """Verify legacy LR v1.0 ColumnTransformer blocks using the legacy feature mapping."""
    blocks = pipeline.transformers_
    block_names = tuple(name for name, _, _ in blocks)
    if block_names not in {("num",), ("cat",), ("num", "cat")}:
        raise SessionCorrupted("This fitted pipeline has an unsupported transformer layout.")

    block_columns: dict[str, list[str]] = {}
    for name, transformer, columns in blocks:
        if not isinstance(transformer, Pipeline) or not isinstance(columns, list) or not columns:
            raise SessionCorrupted("This fitted pipeline has an unsupported transformer layout.")
        expected_steps = (
            (("imputer", SimpleImputer), ("scaler", StandardScaler))
            if name == "num"
            else (
                ("cast", StringCategoryCaster),
                ("imputer", SimpleImputer),
                ("encoder", OneHotEncoder),
            )
        )
        if len(transformer.steps) != len(expected_steps) or any(
            step_name != expected_name or not isinstance(step, expected_type)
            for (step_name, step), (expected_name, expected_type) in zip(
                transformer.steps, expected_steps, strict=True
            )
        ):
            raise SessionCorrupted("This fitted pipeline has an unsupported transformer layout.")
        if name == "num" and list(transformer.get_feature_names_out(columns)) != columns:
            raise SessionCorrupted("This fitted pipeline has an unexpected numeric feature order.")
        block_columns[name] = columns

    numeric = block_columns.get("num", [])
    categorical = block_columns.get("cat", [])
    inputs = numeric + categorical
    if len(inputs) != len(metadata.input_columns) or set(inputs) != set(metadata.input_columns):
        raise SessionCorrupted("This fitted pipeline has inconsistent input blocks.")

    names, groups = extract_feature_metadata(pipeline, numeric, categorical)
    if names != metadata.feature_names_out or groups != metadata.feature_groups:
        raise SessionCorrupted("This fitted pipeline has an inconsistent transformed feature map.")

    output_indices = pipeline.output_indices_
    expected_indices = {"remainder": slice(0, 0)}
    if numeric:
        expected_indices["num"] = slice(0, len(numeric))
    if categorical:
        expected_indices["cat"] = slice(len(numeric), len(names))
    if not isinstance(output_indices, dict) or output_indices != expected_indices:
        raise SessionCorrupted(
            "This fitted pipeline has an unexpected output width or block order."
        )


def _validate_a2_preprocessor(pipeline: ModelPreprocessor, metadata: RunMetadata) -> None:
    """Verify A2 T-015 fitted `ModelPreprocessor` lineage against run metadata."""
    description = describe_fitted_preprocessor(pipeline)
    if description.profile != metadata.model_type:
        raise SessionCorrupted("This fitted pipeline does not match the saved model profile.")
    if list(description.input_columns) != metadata.input_columns:
        raise SessionCorrupted("This fitted pipeline does not match the saved run metadata.")
    if (
        list(description.feature_names_out) != metadata.feature_names_out
        or dict(description.feature_groups) != metadata.feature_groups
    ):
        raise SessionCorrupted("This fitted pipeline has an inconsistent transformed feature map.")
    if (
        metadata.output_representation is not None
        and description.output_representation != metadata.output_representation
    ):
        raise SessionCorrupted("This fitted pipeline has an unexpected output representation.")
    if (
        metadata.categorical_indices
        and list(description.categorical_indices) != metadata.categorical_indices
    ):
        raise SessionCorrupted("This fitted pipeline has inconsistent categorical indices.")


def _validate_fitted_model(model: Any, metadata: RunMetadata) -> None:
    output_width = len(metadata.feature_names_out)
    classes = getattr(model, "classes_", None)
    if not np.array_equal(classes, metadata.classes) or not callable(
        getattr(model, "predict_proba", None)
    ):
        raise SessionCorrupted("This fitted model does not match the saved run metadata.")

    if metadata.model_type == "logistic_regression":
        if (
            not isinstance(model, LogisticRegression)
            or getattr(model, "n_features_in_", None) != output_width
            or np.shape(getattr(model, "coef_", None)) != (1, output_width)
            or np.shape(getattr(model, "intercept_", None)) != (1,)
        ):
            raise SessionCorrupted("This fitted model does not match the saved run metadata.")
    elif metadata.model_type == "random_forest":
        if (
            not isinstance(model, RandomForestClassifier)
            or getattr(model, "n_features_in_", None) != output_width
            or not getattr(model, "estimators_", None)
        ):
            raise SessionCorrupted("This fitted model does not match the saved run metadata.")
    elif metadata.model_type == "xgboost":
        if (
            type(model).__name__ != "XGBClassifier"
            or getattr(model, "n_features_in_", None) != output_width
        ):
            raise SessionCorrupted("This fitted model does not match the saved run metadata.")
    elif metadata.model_type == "tabpfn":
        n_in = getattr(model, "n_features_in_", None)
        if n_in is not None and int(n_in) != output_width:
            raise SessionCorrupted("This fitted model does not match the saved run metadata.")


def _validate_fitted_artifacts(model: Any, pipeline: Any, metadata: RunMetadata) -> None:
    _validate_fitted_model(model, metadata)
    if isinstance(pipeline, ModelPreprocessor):
        _validate_a2_preprocessor(pipeline, metadata)
        return
    input_width = len(metadata.input_columns)
    if not isinstance(pipeline, ColumnTransformer) or (
        pipeline.n_features_in_ != input_width
        or not np.array_equal(pipeline.feature_names_in_, metadata.input_columns)
    ):
        raise SessionCorrupted("This fitted pipeline does not match the saved run metadata.")
    _validate_legacy_transformed_features(pipeline, metadata)


def select_run_id(store: SessionStore, session_id: str) -> str:
    """Pick the authoritative selected run from `evaluation.json`, else latest valid run."""
    _check_session(store, session_id)
    eval_path = store.resolve_in_session(session_id, RUNS_DIRNAME, EVALUATION_FILENAME)
    if eval_path.is_file():
        eval_data = load_evaluation_record(store, session_id)
        selected_run_id = eval_data.get("selected_run_id")
        if isinstance(selected_run_id, str) and selected_run_id:
            return validate_run_id(selected_run_id)
        raise ValidationFailed("No trained model was found. Train a model first.")

    try:
        run_ids = list_run_ids(store, session_id)
    except (InvalidSessionId, SessionCorrupted, OSError, RuntimeError):
        raise SessionCorrupted("This session's training runs could not be read.") from None
    candidates: list[tuple[datetime, str]] = []
    for run_id in run_ids:
        try:
            record = _read_record(_run_path(store, session_id, run_id, EXPERIMENT_RECORD_FILENAME))
        except SessionCorrupted:
            continue
        candidates.append((record.timestamp, run_id))
    if not candidates:
        raise ValidationFailed("No trained model was found. Train a model first.")
    return max(candidates)[1]


def load_run(
    store: SessionStore, session_id: str, run_id: str | None = None
) -> tuple[RunBundle, ExperimentRecord]:
    """Load one run (the selected or latest run when `run_id` is None) with its record."""
    if run_id is None:
        chosen = select_run_id(store, session_id)
    else:
        _check_session(store, session_id)
        chosen = validate_run_id(run_id)
    run_dir = _run_path(store, session_id, chosen)
    if not run_dir.is_dir():
        raise ValidationFailed("This training run does not exist.")

    metadata = _read_metadata(_run_path(store, session_id, chosen, METADATA_FILENAME))
    record = _read_record(_run_path(store, session_id, chosen, EXPERIMENT_RECORD_FILENAME))
    _validate_records(chosen, metadata, record)

    calibrator_path = _run_path(store, session_id, chosen, CALIBRATOR_FILENAME)
    calibrator: Any | None = None
    if metadata.score_type == "calibrated":
        calibrator = load_calibrator(store, session_id, chosen)
    elif calibrator_path.exists():
        raise SessionCorrupted("This relative-score run has an unexpected calibrator.")

    model_path = _run_path(store, session_id, chosen, MODEL_FILENAME)
    pipeline_path = _run_path(store, session_id, chosen, PIPELINE_FILENAME)
    model = _load_binary(model_path)
    pipeline = _load_binary(pipeline_path)
    try:
        _validate_fitted_artifacts(model, pipeline, metadata)
    except SessionCorrupted:
        raise
    except Exception:  # noqa: BLE001 - fitted artifact inspection can raise library exceptions
        raise SessionCorrupted("This training run has malformed fitted artifacts.") from None
    return RunBundle(
        model=model, pipeline=pipeline, calibrator=calibrator, metadata=metadata
    ), record


def load_validation_dataframe(
    store: SessionStore, session_id: str, bundle: RunBundle, record: ExperimentRecord
) -> pd.DataFrame:
    """Recover validation feature rows from persisted A2 split.json, else Legacy LR Replay."""
    meta = bundle.metadata
    if meta.split_artifact_ref is not None:
        expected_ref = f"{RUNS_DIRNAME}/{meta.run_id}/{SPLIT_FILENAME}"
        if meta.split_artifact_ref != expected_ref or record.split_artifact_ref != expected_ref:
            raise SessionCorrupted("This training run has an invalid split artifact reference.")
        try:
            rows = load_validation_rows(store, session_id, meta.run_id)
        except ValidationFailed as exc:
            raise SessionCorrupted(
                "This training run's split artifact cannot be recovered."
            ) from exc
        if any(col not in rows.columns for col in meta.input_columns):
            raise SessionCorrupted("Recovered validation rows are missing required model inputs.")
        return rows[meta.input_columns].reset_index(drop=True)
    return rebuild_split(store, session_id, bundle, record).X_valid


def rebuild_split(
    store: SessionStore, session_id: str, bundle: RunBundle, record: ExperimentRecord
) -> PreparedSplit:
    """Legacy LR Replay: rebuild temporary split for historical runs without split_artifact_ref."""
    meta = bundle.metadata
    _check_session(store, session_id)
    try:
        data = store.dataset_path(session_id).read_bytes()
    except (InvalidSessionId, SessionCorrupted, OSError, RuntimeError):
        raise SessionCorrupted("This training run's dataset cannot be read.") from None
    if hashlib.sha256(data).hexdigest() != record.dataset.sha256:
        raise SessionCorrupted("This training run's dataset has changed.")
    try:
        split = temporary_prepare_split(
            parse_csv(data),
            target_column=meta.target,
            positive_label=meta.positive_label,
            confirmed_features=list(meta.input_columns),
            seed=meta.seed,
        )
    except (AppError, ValueError, TypeError, OverflowError):
        raise SessionCorrupted("The training split could not be reproduced for this run.") from None
    if (
        split.split_strategy != record.split_strategy
        or split.split_class_balance != record.split_class_balance
    ):
        raise SessionCorrupted("The training split could not be reproduced for this run.")
    return split
