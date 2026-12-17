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
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from app.core.errors import AppError, InvalidSessionId, SessionCorrupted, ValidationFailed
from app.core.session_store import SessionStore
from app.data.split import EFFECTIVE_PARTITIONS
from app.data.split_artifacts import load_validation_snapshot
from app.data.upload import parse_csv
from app.ml.calibration import ProbabilityCalibrator
from app.ml.contracts import (
    RUN_METADATA_SCHEMA_VERSION,
    PreparedSplit,
    RunMetadata,
    StringCategoryCaster,
    encode_binary_target,
    extract_feature_metadata,
    label_matches,
)
from app.ml.legacy_compat import temporary_prepare_split
from app.ml.storage import (
    CALIBRATOR_FILENAME,
    EVALUATION_FILENAME,
    EXPERIMENT_RECORD_FILENAME,
    METADATA_FILENAME,
    MODEL_FILENAME,
    PIPELINE_FILENAME,
    RUNS_DIRNAME,
    SPLIT_FILENAME,
    load_calibrator,
    load_evaluation_record,
    validate_run_id,
    verify_run_split_level,
)
from app.ml.tabpfn_support import TABPFN_MODEL_VERSION
from app.schemas.experiment import ExperimentRecord
from app.schemas.workflow import CalibrationMethod, ModelName, PrimaryMetric
from app.scoring.preprocessing import T015_PREPROCESSING_VERSION, validate_saved_a2_preprocessor
from app.scoring.tabpfn import (
    require_tabpfn_device,
    validate_fitted_tabpfn,
    validate_tabpfn_record,
)

# Reader compatibility is independent of the version the trainer currently writes.
SUPPORTED_MODEL_VERSIONS = {
    "logistic_regression": "1.0",
    "random_forest": "1.0",
    "xgboost": "1.0",
    "tabpfn": TABPFN_MODEL_VERSION,
}
SUPPORTED_EXPERIMENT_SCHEMA_VERSION = 1
INVALID_SELECTION = "The saved model selection is damaged or inconsistent."
MISSING_SELECTED_RUN = "The saved model selection references a missing training run."
_OUTER_SPLIT_PARTS = {"train", "valid", "test"}
_LEGACY_STRATIFIED_WARNING = (
    "Using temporary stratified 60/20/20 split adapter until A2 splitting (T-016) is merged."
)


@dataclass(frozen=True)
class RunBundle:
    model: Any
    pipeline: Any
    calibrator: ProbabilityCalibrator | None
    metadata: RunMetadata
    full_validation_rows: pd.DataFrame | None = None


def require_current_features(
    store: SessionStore,
    session_id: str,
    bundle: RunBundle,
    *,
    action: Literal["scoring", "explaining"],
) -> None:
    """Respect personal-data corrections made after fitting this run."""
    config = store.load(session_id).config or {}
    personal = config.get("personal_data_columns", [])
    if not isinstance(personal, list) or not all(isinstance(column, str) for column in personal):
        raise SessionCorrupted("The session's saved personal-data settings are invalid.")
    if set(personal).intersection(bundle.metadata.input_columns):
        raise ValidationFailed(
            "The saved model uses a column now marked as personal data. "
            f"Retrain with the current features before {action}."
        )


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


def _canonical_split_ref(run_id: str) -> str:
    return f"{RUNS_DIRNAME}/{run_id}/{SPLIT_FILENAME}"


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
    split_ref = metadata.split_artifact_ref
    if split_ref != record.split_artifact_ref or (
        split_ref is not None and split_ref != _canonical_split_ref(run_id)
    ):
        raise SessionCorrupted("This training run has an invalid split artifact reference.")
    if metadata.split_level != record.split_level or (
        metadata.split_level == "full" and split_ref is None
    ):
        raise SessionCorrupted("This training run has inconsistent split levels or provenance.")
    if (
        (
            metadata.dataset_fingerprint is not None
            and metadata.dataset_fingerprint != record.dataset
        )
        or (
            metadata.split_class_balance is not None
            and metadata.split_class_balance != record.split_class_balance
        )
        or (
            metadata.split_level == "full"
            and (metadata.dataset_fingerprint is None or metadata.split_class_balance is None)
        )
    ):
        raise SessionCorrupted("This training run has inconsistent dataset or split class counts.")
    if (
        metadata.preprocessing_version != record.preprocessing_version
        or metadata.preprocessing_version not in (None, T015_PREPROCESSING_VERSION)
        or metadata.categorical_indices != record.categorical_indices
        or (
            metadata.preprocessing_version is None
            and (
                metadata.preprocessing_metadata is not None
                or record.preprocessing_metadata is not None
                or metadata.output_representation not in (None, "dense_float64")
                or record.output_representation not in (None, "dense_float64")
                or metadata.categorical_indices
                or record.preprocessing_config.get("source") == "a2_t015"
            )
        )
        or (
            metadata.preprocessing_version is not None
            and (
                metadata.output_representation != record.output_representation
                or "categorical_indices" not in metadata.model_fields_set
                or "categorical_indices" not in record.model_fields_set
            )
        )
    ):
        raise SessionCorrupted(
            "This training run has an unsupported or inconsistent preprocessing contract."
        )
    if metadata.fit_mode != record.fit_mode or (
        metadata.model_type != "tabpfn" and metadata.fit_mode is not None
    ):
        raise SessionCorrupted("This training run has inconsistent fit modes.")
    if record.model_version != SUPPORTED_MODEL_VERSIONS.get(metadata.model_type):
        raise SessionCorrupted("This saved model version is unsupported.")
    calibrated = metadata.score_type == "calibrated"
    report = record.calibration
    if (
        calibrated != (metadata.calibration_method != "uncalibrated")
        or (calibrated and report is None)
        or (
            report is not None
            and (
                report.score_type != metadata.score_type
                or report.selected_method != metadata.calibration_method
            )
        )
    ):
        raise SessionCorrupted("This training run has inconsistent calibration records.")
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


def _validate_fitted_calibrator(calibrator: ProbabilityCalibrator) -> None:
    estimator = calibrator.estimator
    message = "This calibrator has an incompatible fitted estimator."
    try:
        if calibrator.method == "platt" and isinstance(estimator, LogisticRegression):
            check_is_fitted(estimator, ("coef_", "intercept_", "classes_", "n_features_in_"))
            if estimator.n_features_in_ == 1 and np.array_equal(estimator.classes_, [0, 1]):
                return
        elif calibrator.method == "isotonic" and isinstance(estimator, IsotonicRegression):
            check_is_fitted(estimator, ("X_thresholds_", "y_thresholds_", "f_"))
            return
    except Exception:  # noqa: BLE001 - malformed fitted state can raise library exceptions
        raise SessionCorrupted(message) from None
    raise SessionCorrupted(message)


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
        if metadata.model_type in {"xgboost", "random_forest", "tabpfn"}:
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


def _validate_fitted_artifacts(
    model: Any, pipeline: Any, metadata: RunMetadata, record: ExperimentRecord
) -> None:
    input_width = len(metadata.input_columns)
    output_width = len(metadata.feature_names_out)
    if metadata.model_type == "xgboost":
        _validate_fitted_xgboost(model, metadata, output_width)
    elif metadata.model_type == "tabpfn":
        validate_fitted_tabpfn(model, metadata, record)
    elif metadata.model_type == "random_forest":
        if not isinstance(model, RandomForestClassifier):
            raise SessionCorrupted("This fitted model does not match the saved run metadata.")
        if not getattr(model, "estimators_", None):
            raise SessionCorrupted("This Random Forest model has no fitted trees.")
        if (
            model.n_outputs_ != 1
            or model.n_classes_ != 2
            or not np.array_equal(model.classes_, metadata.classes)
        ):
            raise SessionCorrupted("This Random Forest model has an unexpected class contract.")
        if model.n_features_in_ != output_width:
            raise SessionCorrupted("This Random Forest model has an unexpected feature width.")
    elif not isinstance(model, LogisticRegression) or (
        not np.array_equal(getattr(model, "classes_", None), metadata.classes)
        or getattr(model, "n_features_in_", None) != output_width
        or np.shape(getattr(model, "coef_", None)) != (1, output_width)
        or np.shape(getattr(model, "intercept_", None)) != (1,)
    ):
        raise SessionCorrupted("This fitted model does not match the saved run metadata.")
    if metadata.preprocessing_version == T015_PREPROCESSING_VERSION:
        validate_saved_a2_preprocessor(pipeline, metadata, record)
        return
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
    split_artifact_ref: str | None = None
    score_type: Literal["relative", "calibrated"] | None = None
    calibration_method: CalibrationMethod | None = None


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
        or any(
            entry.run_id is not None or entry.split_artifact_ref is not None
            for entry in selection.models
            if entry.status == "skipped"
        )
        or len(models_by_run) != len(successful)
        or len(set(selection.run_ids)) != len(selection.run_ids)
        or models_by_run.keys() != set(selection.run_ids)
        or any(
            entry.split_artifact_ref is not None
            and entry.split_artifact_ref != _canonical_split_ref(entry.run_id)
            for entry in successful
        )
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
        directories = [
            path.name
            for path in runs_dir.iterdir()
            if path.is_dir() and not path.name.startswith("cohort_")
        ]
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
) -> tuple[RunMetadata, ExperimentRecord]:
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
        chosen = _legacy_run_id(runs_dir)
        metadata = _read_metadata(_run_path(store, session_id, chosen, METADATA_FILENAME))
        record = _read_record(_run_path(store, session_id, chosen, EXPERIMENT_RECORD_FILENAME))
        _validate_records(chosen, metadata, record)
        if metadata.split_artifact_ref is not None or metadata.split_level is not None:
            raise ValidationFailed(
                "No selected model is recorded for this training run. Retrain or provide a run ID."
            )
        return metadata, record
    if not stat.S_ISREG(mode):
        raise SessionCorrupted(INVALID_SELECTION)

    selection = _read_selection(store, session_id)
    chosen = validate_run_id(selection.selected_run_id)
    if not _run_path(store, session_id, chosen).is_dir():
        raise SessionCorrupted(MISSING_SELECTED_RUN)
    record = _read_record(_run_path(store, session_id, chosen, EXPERIMENT_RECORD_FILENAME))
    selected_summary = next(entry for entry in selection.models if entry.run_id == chosen)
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
        or record.split_artifact_ref != selected_summary.split_artifact_ref
    ):
        raise SessionCorrupted(INVALID_SELECTION)
    metadata = _read_metadata(_run_path(store, session_id, chosen, METADATA_FILENAME))
    _validate_records(chosen, metadata, record)
    if (
        "score_type" in selected_summary.model_fields_set
        and selected_summary.score_type != metadata.score_type
    ) or (
        "calibration_method" in selected_summary.model_fields_set
        and selected_summary.calibration_method != metadata.calibration_method
    ):
        raise SessionCorrupted(INVALID_SELECTION)
    return metadata, record


def select_run_id(store: SessionStore, session_id: str) -> str:
    """Resolve the last published selection or a single legacy run."""
    metadata, _ = _resolve_implicit_run(store, session_id)
    return metadata.run_id


def _load_full_validation_rows(
    store: SessionStore, session_id: str, metadata: RunMetadata, record: ExperimentRecord
) -> pd.DataFrame:
    """Verify mandatory Full provenance once, before making the run available for inference."""
    run_id = metadata.run_id
    error = "The required Full validation split is missing, damaged or incompatible."
    path = store.session_dir(session_id) / RUNS_DIRNAME / run_id / SPLIT_FILENAME
    try:
        if _run_path(store, session_id, run_id, SPLIT_FILENAME) != path or not stat.S_ISREG(
            path.lstat().st_mode
        ):
            raise SessionCorrupted(error)
        artifact, rows = load_validation_snapshot(store, session_id, run_id)
        verify_run_split_level(
            store, session_id, run_id, metadata=metadata, record=record, artifact=artifact
        )
        balance = record.split_class_balance
        labels = rows[metadata.target]
        encoded, _, _ = encode_binary_target(labels, metadata.positive_label)
        valid_counts = dict(
            zip(("0", "1"), np.bincount(encoded, minlength=2).tolist(), strict=True)
        )
        if (
            artifact.dataset != record.dataset
            or artifact.target_column != metadata.target
            or artifact.seed != metadata.seed
            or artifact.split_strategy != record.split_strategy
            or record.selection_basis != "validation_selection"
            or balance.keys() != _OUTER_SPLIT_PARTS | {"calibration", "selection"}
            or artifact.effective_class_balance
            != {part: balance[part] for part in EFFECTIVE_PARTITIONS}
            or any(
                label_matches(label, artifact.positive_label)
                != label_matches(label, metadata.positive_label)
                for label in labels.unique()
            )
            or balance["valid"] != valid_counts
        ):
            raise SessionCorrupted(error)
        return rows[metadata.input_columns]
    except (AppError, OSError, ValueError, TypeError, KeyError, RuntimeError):
        raise SessionCorrupted(error) from None


def load_run(
    store: SessionStore,
    session_id: str,
    run_id: str | None = None,
    *,
    for_explanation: bool = False,
) -> tuple[RunBundle, ExperimentRecord]:
    """Load the explicit or implicitly resolved run with its experiment record."""
    if run_id is None:
        metadata, record = _resolve_implicit_run(store, session_id)
        chosen = metadata.run_id
        run_dir = _run_path(store, session_id, chosen)
    else:
        _check_session(store, session_id)
        chosen = validate_run_id(run_id)
        run_dir = _run_path(store, session_id, chosen)
        if not run_dir.is_dir():
            raise ValidationFailed("This training run does not exist.")
        metadata = _read_metadata(_run_path(store, session_id, chosen, METADATA_FILENAME))
        record = _read_record(_run_path(store, session_id, chosen, EXPERIMENT_RECORD_FILENAME))
        _validate_records(chosen, metadata, record)
    if metadata.model_type == "tabpfn":
        if for_explanation:
            raise ValidationFailed(
                "Historical SHAP explanations are unavailable for the selected TabPFN v2 model.",
                code="EXPLANATION_UNAVAILABLE",
            )
        device = validate_tabpfn_record(metadata, record)
        require_tabpfn_device(device)

    full_rows = (
        _load_full_validation_rows(store, session_id, metadata, record)
        if metadata.split_level == "full"
        else None
    )

    calibrator_path = _run_path(store, session_id, chosen, CALIBRATOR_FILENAME)
    calibrator = None
    if metadata.score_type == "calibrated":
        try:
            calibrator = load_calibrator(store, session_id, chosen)
        except SessionCorrupted as exc:
            raise SessionCorrupted(str(exc)) from None
        except (InvalidSessionId, OSError, RuntimeError):
            raise SessionCorrupted("This run's calibrator could not be loaded.") from None
        if calibrator.method != metadata.calibration_method:
            raise SessionCorrupted("This calibrator does not match the resolved training run.")
        _validate_fitted_calibrator(calibrator)
    elif calibrator_path.exists() or (run_dir / CALIBRATOR_FILENAME).is_symlink():
        raise SessionCorrupted("This relative-score run has an unexpected calibrator.")
    model_path = _run_path(store, session_id, chosen, MODEL_FILENAME)
    pipeline_path = _run_path(store, session_id, chosen, PIPELINE_FILENAME)
    model = _load_binary(model_path)
    pipeline = _load_binary(pipeline_path)
    try:
        _validate_fitted_artifacts(model, pipeline, metadata, record)
    except SessionCorrupted:
        raise
    except Exception:  # noqa: BLE001 - fitted artifact inspection can raise library exceptions
        raise SessionCorrupted("This training run has malformed fitted artifacts.") from None
    bundle = RunBundle(model, pipeline, calibrator, metadata, full_validation_rows=full_rows)
    return bundle, record


def _replay_legacy_lr_split(frame: pd.DataFrame, metadata: RunMetadata) -> PreparedSplit:
    """Replay the pre-calibration A3 stratified split from 7a309e6."""
    y, valid_index, dropped = encode_binary_target(frame[metadata.target], metadata.positive_label)
    if len(y) < 6 or min(np.bincount(y)) < 3:
        raise ValidationFailed(
            "Not enough examples of both classes to reproduce the training split."
        )
    features = metadata.input_columns
    inputs = frame.loc[valid_index, features]
    train_pos, rest_pos, y_train, y_rest = train_test_split(
        np.arange(len(y)), y, test_size=0.4, random_state=metadata.seed, stratify=y
    )
    valid_pos, test_pos, y_valid, y_test = train_test_split(
        rest_pos, y_rest, test_size=0.5, random_state=metadata.seed + 1, stratify=y_rest
    )
    class_balance = {
        part: {"0": int(np.sum(labels == 0)), "1": int(np.sum(labels == 1))}
        for part, labels in (("train", y_train), ("valid", y_valid), ("test", y_test))
    }
    if any(0 in counts.values() for counts in class_balance.values()):
        raise ValidationFailed("Each training split partition must contain both classes.")
    numeric = [
        column
        for column in features
        if pd.api.types.is_numeric_dtype(inputs[column])
        and not pd.api.types.is_bool_dtype(inputs[column])
    ]
    warnings = [_LEGACY_STRATIFIED_WARNING]
    if dropped:
        warnings.append(f"Dropped {dropped} row(s) with missing target values.")
    return PreparedSplit(
        X_train=inputs.iloc[train_pos].reset_index(drop=True),
        X_valid=inputs.iloc[valid_pos].reset_index(drop=True),
        X_test=inputs.iloc[test_pos].reset_index(drop=True),
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        train_indices=valid_index[train_pos].tolist(),
        valid_indices=valid_index[valid_pos].tolist(),
        test_indices=valid_index[test_pos].tolist(),
        split_strategy="stratified",
        split_class_balance=class_balance,
        input_columns=list(features),
        input_dtypes={column: str(inputs[column].dtype) for column in features},
        excluded_columns=list(metadata.excluded_columns),
        numeric_columns=numeric,
        categorical_columns=[column for column in features if column not in numeric],
        target_column=metadata.target,
        positive_label=metadata.positive_label,
        classes=list(metadata.classes),
        seed=metadata.seed,
        warnings=warnings,
    )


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

    error = "The training split could not be reproduced for this run."
    balance = record.split_class_balance
    # The original A3 splitter saved this warning. Three counts alone can also come
    # from an injected split builder or an incomplete newer record.
    legacy = (
        balance.keys() == _OUTER_SPLIT_PARTS
        and meta.model_type == "logistic_regression"
        and meta.score_type == "relative"
        and meta.calibration_method == "uncalibrated"
        and record.calibration is None
        and record.selection_basis == "validation"
        and _LEGACY_STRATIFIED_WARNING in record.warnings
    )
    current = (
        balance.keys() == _OUTER_SPLIT_PARTS | {"calibration", "selection"}
        and record.selection_basis == "validation_selection"
    )
    if (
        record.split_strategy != "stratified"
        or not (legacy or current)
        or any(
            not isinstance(counts, dict)
            or counts.keys() != {"0", "1"}
            or any(type(count) is not int or count < 1 for count in counts.values())
            for counts in balance.values()
        )
    ):
        raise SessionCorrupted(error)

    try:
        frame = parse_csv(data)
        if legacy:
            split = _replay_legacy_lr_split(frame, meta)
        else:
            split = temporary_prepare_split(
                frame,
                target_column=meta.target,
                positive_label=meta.positive_label,
                confirmed_features=list(meta.input_columns),
                seed=meta.seed,
            )
    except (AppError, ValueError, TypeError, OverflowError):
        raise SessionCorrupted(error) from None
    if split.split_strategy != record.split_strategy or split.split_class_balance != balance:
        raise SessionCorrupted(error)
    return split
