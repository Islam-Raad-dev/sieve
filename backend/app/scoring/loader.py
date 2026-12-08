"""Load a saved training run for scoring and explanations (A4). Read-only: never refits.

Layout written by A3 (app.ml.storage): <session>/runs/<run_id>/{model,pipeline}.joblib,
metadata.json, experiment_record.json.

Joblib files are pickles: only load files the backend itself wrote inside the session root.
"""

from __future__ import annotations

import hashlib
import json
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from app.core.errors import AppError, InvalidSessionId, SessionCorrupted, ValidationFailed
from app.core.session_store import SessionStore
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
    load_evaluation_record,
    validate_run_id,
)
from app.schemas.experiment import ExperimentRecord
from app.schemas.workflow import ModelName, PrimaryMetric

# Reader compatibility is independent of the version the trainer currently writes.
SUPPORTED_MODEL_VERSIONS = {"logistic_regression": "1.0", "xgboost": "1.0"}
SUPPORTED_EXPERIMENT_SCHEMA_VERSION = 1
INVALID_SELECTION = "The saved model selection is damaged or inconsistent."
MISSING_SELECTED_RUN = "The saved model selection references a missing training run."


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
    ):
        raise SessionCorrupted("This training run has inconsistent artifacts.")
    if record.model_version != SUPPORTED_MODEL_VERSIONS.get(metadata.model_type):
        raise SessionCorrupted("This saved model version is unsupported.")
    if metadata.score_type != "relative":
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


def _validate_transformed_features(pipeline: ColumnTransformer, metadata: RunMetadata) -> None:
    """Verify the fitted v1.0 blocks using the same feature mapping as the writer."""
    blocks = pipeline.transformers_
    block_names = tuple(name for name, _, _ in blocks)
    if block_names not in {("num",), ("cat",), ("num", "cat")}:
        raise SessionCorrupted("This fitted pipeline has an unsupported transformer layout.")

    numeric_steps = (("imputer", SimpleImputer),)
    if metadata.model_type == "logistic_regression":
        numeric_steps += (("scaler", StandardScaler),)
    categorical_steps = (
        ("cast", StringCategoryCaster),
        ("imputer", SimpleImputer),
        ("encoder", OneHotEncoder),
    )
    block_columns: dict[str, list[str]] = {}
    for name, transformer, columns in blocks:
        if not isinstance(transformer, Pipeline) or not isinstance(columns, list) or not columns:
            raise SessionCorrupted("This fitted pipeline has an unsupported transformer layout.")
        expected_steps = numeric_steps if name == "num" else categorical_steps
        if len(transformer.steps) != len(expected_steps) or any(
            step_name != expected_name or not isinstance(step, expected_type)
            for (step_name, step), (expected_name, expected_type) in zip(
                transformer.steps, expected_steps, strict=True
            )
        ):
            raise SessionCorrupted("This fitted pipeline has an unsupported transformer layout.")
        if name == "num" and list(transformer.get_feature_names_out(columns)) != columns:
            raise SessionCorrupted("This fitted pipeline has an unexpected numeric feature order.")
        if metadata.model_type == "xgboost":
            imputer = transformer.named_steps["imputer"]
            check_is_fitted(imputer, "statistics_")
            if name == "num":
                if imputer.strategy != "median" or not imputer.keep_empty_features:
                    raise SessionCorrupted(
                        "This fitted pipeline has incompatible numeric imputation."
                    )
            else:
                encoder = transformer.named_steps["encoder"]
                if (
                    imputer.strategy != "constant"
                    or imputer.fill_value != "__missing__"
                    or encoder.handle_unknown != "ignore"
                    or encoder.sparse_output
                ):
                    raise SessionCorrupted(
                        "This fitted pipeline has incompatible categorical preprocessing."
                    )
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


def _validate_fitted_xgboost(model: Any, metadata: RunMetadata, output_width: int) -> None:
    from xgboost import XGBClassifier

    if not isinstance(model, XGBClassifier):
        raise SessionCorrupted("This fitted model does not match the saved run metadata.")
    booster = model.get_booster()
    if booster.num_boosted_rounds() < 1:
        raise SessionCorrupted("This XGBoost model has no fitted boosting rounds.")
    objective = json.loads(booster.save_config())["learner"]["objective"]["name"]
    if model.objective != "binary:logistic" or objective != "binary:logistic":
        raise SessionCorrupted("This fitted XGBoost model has an unsupported objective.")
    if model.n_classes_ != 2 or not np.array_equal(model.classes_, metadata.classes):
        raise SessionCorrupted("This fitted XGBoost model has an unexpected class contract.")
    if model.n_features_in_ != output_width or booster.num_features() != output_width:
        raise SessionCorrupted("This fitted XGBoost model has an unexpected feature width.")


def _validate_fitted_artifacts(model: Any, pipeline: Any, metadata: RunMetadata) -> None:
    input_width = len(metadata.input_columns)
    output_width = len(metadata.feature_names_out)
    if metadata.model_type == "xgboost":
        _validate_fitted_xgboost(model, metadata, output_width)
    elif not isinstance(model, LogisticRegression) or (
        not np.array_equal(getattr(model, "classes_", None), metadata.classes)
        or getattr(model, "n_features_in_", None) != output_width
        or np.shape(getattr(model, "coef_", None)) != (1, output_width)
        or np.shape(getattr(model, "intercept_", None)) != (1,)
    ):
        raise SessionCorrupted("This fitted model does not match the saved run metadata.")
    if not isinstance(pipeline, ColumnTransformer) or (
        pipeline.n_features_in_ != input_width
        or not np.array_equal(pipeline.feature_names_in_, metadata.input_columns)
    ):
        raise SessionCorrupted("This fitted pipeline does not match the saved run metadata.")
    _validate_transformed_features(pipeline, metadata)


class _EvaluationModel(BaseModel):
    model_name: ModelName
    status: Literal["ok", "skipped"]
    run_id: str | None


class _EvaluationSelection(BaseModel):
    """Fields from A3's v1 evaluation used to resolve the published run."""

    schema_version: int
    selection_basis: Literal["validation", "validation_selection"]
    selected_run_id: str | None
    selected_model: ModelName | None
    run_ids: list[str]
    models: list[_EvaluationModel]
    seed: int
    primary_metric: str
    split_strategy: str
    test_evaluation_count: int


def _read_selection(store: SessionStore, session_id: str) -> _EvaluationSelection:
    try:
        selection = _EvaluationSelection.model_validate(
            load_evaluation_record(store, session_id), strict=True
        )
        PrimaryMetric(selection.primary_metric)
        for run_id in selection.run_ids:
            validate_run_id(run_id)
    except (
        SessionCorrupted,
        InvalidSessionId,
        ValidationFailed,
        OSError,
        RuntimeError,
        ValueError,
    ):
        raise SessionCorrupted(INVALID_SELECTION) from None

    successful = [entry for entry in selection.models if entry.status == "ok"]
    models_by_run = {entry.run_id: entry.model_name for entry in successful}
    if (
        selection.schema_version != 1
        or not selection.models
        or any(entry.run_id is not None for entry in selection.models if entry.status == "skipped")
        or len(models_by_run) != len(successful)
        or len(set(selection.run_ids)) != len(selection.run_ids)
        or models_by_run.keys() != set(selection.run_ids)
    ):
        raise SessionCorrupted(INVALID_SELECTION)

    chosen = selection.selected_run_id
    if chosen is None and selection.selected_model is None:
        if selection.run_ids or selection.test_evaluation_count != 0:
            raise SessionCorrupted(INVALID_SELECTION)
        raise ValidationFailed(
            "No model was selected by the latest training job. Train a supported model first."
        )
    if (
        chosen not in models_by_run
        or selection.selected_model != models_by_run[chosen]
        or selection.test_evaluation_count != 1
    ):
        raise SessionCorrupted(INVALID_SELECTION)
    return selection


def _legacy_run_id(runs_dir: Path) -> str:
    try:
        directories = [path.name for path in runs_dir.iterdir() if path.is_dir()]
    except FileNotFoundError:
        directories = []
    except OSError:
        raise SessionCorrupted("This session's training runs could not be read.") from None
    if not directories:
        raise ValidationFailed("No trained model was found. Train a model first.")
    if len(directories) > 1:
        raise ValidationFailed(
            "No selected model is recorded for this session. Retrain or provide a run ID."
        )
    try:
        return validate_run_id(directories[0])
    except ValidationFailed:
        raise SessionCorrupted("This session has an invalid training run directory.") from None


def _resolve_implicit_run(
    store: SessionStore, session_id: str
) -> tuple[str, ExperimentRecord | None]:
    _check_session(store, session_id)
    try:
        runs_dir = store.resolve_in_session(session_id, RUNS_DIRNAME)
        try:
            mode = (runs_dir / EVALUATION_FILENAME).lstat().st_mode
        except FileNotFoundError:
            mode = None
    except (InvalidSessionId, OSError, RuntimeError):
        raise SessionCorrupted(INVALID_SELECTION) from None
    if mode is None:
        return _legacy_run_id(runs_dir), None
    if not stat.S_ISREG(mode):
        raise SessionCorrupted(INVALID_SELECTION)

    selection = _read_selection(store, session_id)
    chosen = validate_run_id(selection.selected_run_id)
    if not _run_path(store, session_id, chosen).is_dir():
        raise SessionCorrupted(MISSING_SELECTED_RUN)
    record = _read_record(_run_path(store, session_id, chosen, EXPERIMENT_RECORD_FILENAME))
    if (
        record.run_id != chosen
        or record.model_name != selection.selected_model
        or record.seed != selection.seed
        or record.primary_metric != selection.primary_metric
        or record.split_strategy != selection.split_strategy
        or record.selection_basis != selection.selection_basis
        or not record.selected_for_test
        or record.test_evaluation_count != selection.test_evaluation_count
        or record.test_metrics is None
    ):
        raise SessionCorrupted(INVALID_SELECTION)
    return chosen, record


def select_run_id(store: SessionStore, session_id: str) -> str:
    """Resolve the last published selection or a single legacy run."""
    chosen, _ = _resolve_implicit_run(store, session_id)
    return chosen


def load_run(
    store: SessionStore, session_id: str, run_id: str | None = None
) -> tuple[RunBundle, ExperimentRecord]:
    """Load the explicit or implicitly resolved run with its experiment record."""
    record = None
    if run_id is None:
        chosen, record = _resolve_implicit_run(store, session_id)
    else:
        _check_session(store, session_id)
        chosen = validate_run_id(run_id)
    run_dir = _run_path(store, session_id, chosen)
    if not run_dir.is_dir():
        if record is not None:
            raise SessionCorrupted(MISSING_SELECTED_RUN)
        raise ValidationFailed("This training run does not exist.")

    metadata = _read_metadata(_run_path(store, session_id, chosen, METADATA_FILENAME))
    if record is None:
        record = _read_record(_run_path(store, session_id, chosen, EXPERIMENT_RECORD_FILENAME))
    _validate_records(chosen, metadata, record)

    calibrator_path = _run_path(store, session_id, chosen, CALIBRATOR_FILENAME)
    if calibrator_path.exists():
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
    return RunBundle(model=model, pipeline=pipeline, calibrator=None, metadata=metadata), record


def rebuild_split(
    store: SessionStore, session_id: str, bundle: RunBundle, record: ExperimentRecord
) -> PreparedSplit:
    """Rebuild the temporary split after checking its dataset, strategy and class counts.

    These checks cannot establish row identity because the split indices are not persisted.
    """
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
