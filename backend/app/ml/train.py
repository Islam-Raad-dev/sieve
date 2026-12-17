"""Model training (A3, T-019, T-020, T-021, T-022, T-024, T-046, T-047).

Implements Logistic Regression, Random Forest, XGBoost, TabPFN v2 (core model, skipped
with a clear reason when weights/limits/hardware prevent execution), random-ranking and
prior-rate baselines, shared probability calibration (Platt/isotonic fitted on the
calibration split), selection-set-only model selection, single-touch test-set evaluation,
per-run ExperimentRecord + atomic run-folder persistence, and background training job
execution.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import inspect
import logging
import platform
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import ValidationError
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from app.config.thresholds import Thresholds, get_thresholds
from app.core.errors import AppError, ValidationFailed
from app.core.jobs import JobFn, JobManager, ProgressFn
from app.core.session_store import SessionStore
from app.data.cohort_manifest import (
    cohort_session_lock,
    load_active_manifest,
    load_locked_split,
    lock_cohort,
    update_manifest_status,
)
from app.data.preprocess import (
    ModelPreprocessor,
    build_preprocessor,
    describe_fitted_preprocessor,
)
from app.data.preprocess_schema import ExcludedFeature, PreprocessingConfig
from app.data.split import fingerprint_dataframe
from app.data.split_artifacts import load_split_artifact, save_split_artifact
from app.data.split_prepared import (
    prepare_saved_split,
    prepare_split,
    prepare_split_with_provenance,
)
from app.data.upload import parse_csv
from app.ml.baselines import attach_baseline_test_metrics, evaluate_baselines
from app.ml.calibration import (
    ProbabilityCalibrator,
    apply_calibrator,
    fit_and_select_calibrator,
    validate_binary_labels,
)
from app.ml.contracts import (
    OutputRepresentation,
    PreparedSplit,
    PreprocessorBuilder,
    PreprocessorBundle,
    RunMetadata,
    SplitBuilder,
    TabPFNFitMode,
)
from app.ml.evaluate import (
    SelectionCandidate,
    SingleTouchTestEvaluator,
    compute_metrics,
    k_clamp_warning,
    select_best_model,
    validate_metric_config,
)
from app.ml.legacy_compat import extract_feature_metadata
from app.ml.storage import (
    BASELINES_FILENAME,
    CALIBRATOR_FILENAME,
    EVALUATION_FILENAME,
    EXPERIMENT_RECORD_FILENAME,
    METADATA_FILENAME,
    MODEL_FILENAME,
    PIPELINE_FILENAME,
    RUNS_DIRNAME,
    SPLIT_FILENAME,
    best_effort_remove_paths,
    best_effort_restore_bytes,
    new_run_id,
    save_baselines_record,
    save_evaluation_record,
    save_run_artifacts,
)
from app.ml.sufficiency import calibration_size_warning, check_split_sufficiency
from app.ml.tabpfn_support import (
    TABPFN_DEFAULT_FIT_MODE,
    TABPFN_LICENSE_NOTE,
    TABPFN_MODEL_VERSION,
    TabPFNSkippedError,
    check_tabpfn_limits,
    create_tabpfn_v2_classifier,
    resolve_tabpfn_device,
    tabpfn_limits_metadata,
    tabpfn_status,
)
from app.schemas.experiment import (
    ClassImbalanceRecord,
    DatasetFingerprint,
    ExperimentRecord,
    FeatureDecision,
)
from app.schemas.workflow import (
    CalibrationMethod,
    CalibrationReport,
    ModelName,
    SessionConfigResponse,
)

logger = logging.getLogger(__name__)

TRAIN_JOB_KIND = "train"
LR_MODEL_VERSION = "1.0"
RF_MODEL_VERSION = "1.0"
XGB_MODEL_VERSION = "1.0"
SELECTION_BASIS = "validation_selection"
_TRACKED_PACKAGES = ("numpy", "pandas", "scikit-learn", "joblib", "xgboost", "tabpfn", "torch")
TABPFN_IMBALANCE_NOTE = (
    "TabPFN v2 does not support class_weight; class imbalance was not reweighted during "
    "fitting (calibration is applied on the held-out calibration split)."
)
TABPFN_DETERMINISM_NOTE = (
    "TabPFN v2 is seeded with random_state and torch.manual_seed; minor floating-point "
    "differences may occur across hardware or PyTorch backends."
)

# Single source for conservative default hyperparameters per model (seed added per run).
DEFAULT_LR_HYPERPARAMETERS: dict[str, Any] = {
    "C": 1.0,
    "max_iter": 1000,
    "solver": "lbfgs",
    "class_weight": "balanced",
}
DEFAULT_RF_HYPERPARAMETERS: dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": 10,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "n_jobs": 1,
}
DEFAULT_XGB_HYPERPARAMETERS: dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 4,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "n_jobs": 1,
}


@dataclass(frozen=True)
class TrainedRun:
    """Artifacts and records produced by training a single model on a PreparedSplit."""

    run_id: str
    model: Any
    pipeline: Any
    metadata: RunMetadata
    experiment_record: ExperimentRecord
    calibrator: ProbabilityCalibrator | None = None


def collect_library_versions() -> dict[str, str]:
    """Record Python and installed ML library versions for reproducibility (NFR-008)."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _append_unique(target: list[str], items: list[str]) -> None:
    for item in items:
        if item and item not in target:
            target.append(item)


def compute_class_imbalance(
    y_train: Any,
    model_name: ModelName,
) -> tuple[ClassImbalanceRecord, dict[str, Any]]:
    """Compute class-imbalance weights strictly from `y_train` without resampling (D6, T-047)."""
    try:
        y = validate_binary_labels(y_train)
    except ValueError as exc:
        raise ValidationFailed("The training split must contain valid binary labels.") from exc
    n_neg = int(np.sum(y == 0))
    n_pos = int(np.sum(y == 1))
    if n_neg <= 0 or n_pos <= 0:
        raise ValidationFailed(
            "The training split must contain both positive and negative examples."
        )
    n_total = n_neg + n_pos
    positive_rate = float(n_pos / n_total)
    counts = {"0": n_neg, "1": n_pos}

    if model_name in ("logistic_regression", "random_forest"):
        weight_0 = float(n_total / (2.0 * n_neg))
        weight_1 = float(n_total / (2.0 * n_pos))
        record = ClassImbalanceRecord(
            strategy="class_weight_balanced",
            computed_on="train",
            train_class_counts=counts,
            train_positive_rate=positive_rate,
            class_weight="balanced",
            effective_weights={"0": weight_0, "1": weight_1},
            scale_pos_weight=None,
        )
        return record, {"class_weight": "balanced"}

    if model_name == "xgboost":
        scale_pos_weight = float(n_neg / n_pos)
        record = ClassImbalanceRecord(
            strategy="scale_pos_weight",
            computed_on="train",
            train_class_counts=counts,
            train_positive_rate=positive_rate,
            class_weight=None,
            effective_weights={"0": 1.0, "1": scale_pos_weight},
            scale_pos_weight=scale_pos_weight,
        )
        return record, {"scale_pos_weight": scale_pos_weight}

    if model_name == "tabpfn":
        record = ClassImbalanceRecord(
            strategy="none_unsupported",
            computed_on="train",
            train_class_counts=counts,
            train_positive_rate=positive_rate,
            class_weight=None,
            effective_weights={},
            scale_pos_weight=None,
        )
        return record, {}

    raise ValidationFailed(f"Unsupported model for class-imbalance weighting: {model_name}.")


def build_preprocessing_config(
    model_type: ModelName,
    prepared: PreparedSplit,
    *,
    config: SessionConfigResponse | None = None,
    user_overrides: Sequence[str] | None = None,
    max_dense_bytes: int | None = None,
    max_output_features: int | None = None,
) -> PreprocessingConfig:
    """Resolve the full A2 T-015 `PreprocessingConfig` from approved features and A1 decisions."""
    group_column = config.group_column if config is not None else None
    time_column = config.time_column if config is not None else None
    personal_data = tuple(dict.fromkeys(config.personal_data_columns)) if config is not None else ()
    personal_set = set(personal_data)

    seen_excluded: set[str] = set()
    excluded_items: list[ExcludedFeature] = []
    for item in prepared.excluded_columns:
        if item.name in seen_excluded or item.name in prepared.input_columns:
            continue
        seen_excluded.add(item.name)
        if item.name == group_column:
            reason = "split column (group_column)"
        elif item.name == time_column:
            reason = "split column (time_column)"
        elif item.name in personal_set:
            reason = "personal data (excluded)"
        else:
            reason = item.reason or "not in confirmed_features"
        excluded_items.append(ExcludedFeature(name=item.name, reason=reason))

    acknowledged = tuple(
        dict.fromkeys(
            user_overrides
            if user_overrides is not None
            else (config.acknowledged_warnings if config is not None else ())
        )
    )
    try:
        return PreprocessingConfig(
            profile=model_type,
            input_columns=tuple(prepared.input_columns),
            numeric_columns=tuple(prepared.numeric_columns),
            categorical_columns=tuple(prepared.categorical_columns),
            target_column=prepared.target_column,
            group_column=group_column,
            time_column=time_column,
            personal_data_columns=personal_data,
            excluded_columns=tuple(excluded_items),
            acknowledged_warnings=acknowledged,
            seed=prepared.seed,
            max_dense_bytes=max_dense_bytes,
            max_output_features=max_output_features,
        )
    except ValidationError as exc:
        raise ValidationFailed("The preprocessing configuration is invalid.") from exc


def _format_preprocessing_diagnostics(diagnostics: Sequence[Any], split_name: str) -> list[str]:
    """Convert A2 preprocessing diagnostics into user-safe summaries (never raw cell values)."""
    warnings: list[str] = []
    for diag in diagnostics:
        if getattr(diag, "code", None) == "UNSEEN_CATEGORY":
            warnings.append(
                f"Column '{diag.column}' had {diag.count} row(s) with unseen category "
                f"value(s) in the {split_name} split."
            )
    return warnings


def _extract_pipeline_metadata(
    pipeline: Any,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> tuple[
    list[str],
    dict[str, str],
    str | None,
    dict[str, Any] | None,
    OutputRepresentation | None,
    list[int],
]:
    """Read fitted preprocessing lineage from A2 T-015 `ModelPreprocessor` (or legacy fallback)."""
    if isinstance(pipeline, ModelPreprocessor) or hasattr(pipeline, "description_"):
        description = describe_fitted_preprocessor(pipeline)
        return (
            list(description.feature_names_out),
            dict(description.feature_groups),
            f"a2_t015-v{description.format_version}",
            description.model_dump(mode="json"),
            description.output_representation,
            list(description.categorical_indices),
        )
    feature_names_out, feature_groups = extract_feature_metadata(
        pipeline, numeric_columns, categorical_columns
    )
    return feature_names_out, feature_groups, None, None, "dense_float64", []


def _fit_and_build_run(
    *,
    model_name: ModelName,
    model_version: str,
    model: Any,
    hyperparameters: dict[str, Any],
    prepared: PreparedSplit,
    preprocessor: PreprocessorBundle,
    dataset: DatasetFingerprint,
    prediction_moment: str,
    primary_metric: str,
    k: int | None,
    class_imbalance: ClassImbalanceRecord | None = None,
    user_overrides: list[str] | None = None,
    extra_warnings: list[str] | None = None,
    run_id: str | None = None,
    calibrate: bool = False,
    isotonic_min_rows: int = 1000,
    model_license: str | None = None,
    model_limits: dict[str, Any] | None = None,
    fit_mode: TabPFNFitMode | None = None,
    pre_fit_check: Callable[[Any, Any], None] | None = None,
) -> TrainedRun:
    """Fit preprocessing + model on train only, calibrate on cal only, evaluate on selection only.

    The test split is intentionally never accessed here; final test evaluation is handled
    once for the selection-set winner via `SingleTouchTestEvaluator`.
    """
    has_val_partition = (
        prepared.X_cal is not None
        and prepared.X_sel is not None
        and prepared.y_cal is not None
        and prepared.y_sel is not None
        and prepared.cal_indices is not None
        and prepared.sel_indices is not None
    )
    if calibrate and not has_val_partition:
        raise ValidationFailed(
            "Calibrated training requires a 4-way split with disjoint calibration and "
            "selection partitions."
        )
    if has_val_partition:
        assert prepared.X_cal is not None and prepared.X_sel is not None
        assert prepared.y_cal is not None and prepared.y_sel is not None
        split = prepared
        eval_X = split.X_sel
        eval_y = split.y_sel
        selection_basis = SELECTION_BASIS
        eval_split_name = "selection"
    else:
        split = prepared
        eval_X = split.X_valid
        eval_y = split.y_valid
        selection_basis = "validation"
        eval_split_name = "validation"

    pipeline = preprocessor.pipeline
    X_train_t = pipeline.fit_transform(split.X_train)
    preprocess_warnings: list[str] = []
    if hasattr(pipeline, "transform_with_diagnostics"):
        X_eval_t, eval_diags = pipeline.transform_with_diagnostics(eval_X)
        preprocess_warnings.extend(_format_preprocessing_diagnostics(eval_diags, eval_split_name))
    else:
        X_eval_t = pipeline.transform(eval_X)

    (
        feature_names_out,
        feature_groups,
        preprocessing_version,
        preprocessing_metadata,
        output_representation,
        categorical_indices,
    ) = _extract_pipeline_metadata(
        pipeline, preprocessor.numeric_columns, preprocessor.categorical_columns
    )
    if len(feature_names_out) != X_train_t.shape[1]:
        raise RuntimeError("Transformed feature count does not match extracted feature names.")
    if pre_fit_check is not None:
        pre_fit_check(X_train_t, split.y_train)

    train_start = time.perf_counter()
    model.fit(X_train_t, split.y_train)
    training_time_s = max(0.0, time.perf_counter() - train_start)

    classes = [int(c) for c in model.classes_]
    if classes != [0, 1] or classes[-1] != 1:
        raise RuntimeError("Positive class must be the last column of predict_proba.")

    infer_start = time.perf_counter()
    raw_eval_scores = model.predict_proba(X_eval_t)[:, -1]
    inference_time_s = max(0.0, time.perf_counter() - infer_start)

    resolved_run_id = run_id or new_run_id(model_name)

    score_type: Literal["relative", "calibrated"] = "relative"
    calibration_method: CalibrationMethod = "uncalibrated"
    calibrator: ProbabilityCalibrator | None = None
    calibration_report: CalibrationReport | None = None
    eval_scores = raw_eval_scores
    cal_warnings: list[str] = []

    if calibrate:
        assert split.X_cal is not None and split.y_cal is not None
        if hasattr(pipeline, "transform_with_diagnostics"):
            X_cal_t, cal_diags = pipeline.transform_with_diagnostics(split.X_cal)
            preprocess_warnings.extend(_format_preprocessing_diagnostics(cal_diags, "calibration"))
        else:
            X_cal_t = pipeline.transform(split.X_cal)
        raw_cal_scores = model.predict_proba(X_cal_t)[:, -1]
        cal_outcome = fit_and_select_calibrator(
            raw_cal_scores,
            split.y_cal,
            raw_eval_scores,
            eval_y,
            isotonic_min_rows=isotonic_min_rows,
            seed=split.seed,
            run_id=resolved_run_id,
        )
        score_type = cal_outcome.score_type
        calibration_method = cal_outcome.selected_method
        calibrator = cal_outcome.calibrator
        calibration_report = cal_outcome.report
        eval_scores = cal_outcome.selection_scores
        cal_warnings.extend(cal_outcome.report.warnings)
        if cal_outcome.limitation_note:
            cal_warnings.append(cal_outcome.limitation_note)
        if calibrator is not None:
            cal_infer_start = time.perf_counter()
            apply_calibrator(raw_eval_scores, calibrator)
            inference_time_s += max(0.0, time.perf_counter() - cal_infer_start)

    validation_metrics = compute_metrics(eval_y, eval_scores, k=k)

    all_warnings: list[str] = []
    _append_unique(all_warnings, list(split.warnings))
    _append_unique(all_warnings, preprocess_warnings)
    clamp_warn = k_clamp_warning(k, len(eval_y), eval_split_name)
    if clamp_warn:
        _append_unique(all_warnings, [clamp_warn])
    _append_unique(all_warnings, cal_warnings)
    if extra_warnings:
        _append_unique(all_warnings, list(extra_warnings))

    resolved_fit_mode: TabPFNFitMode | None = fit_mode if model_name == "tabpfn" else None

    metadata = RunMetadata(
        run_id=resolved_run_id,
        model_type=model_name,
        score_type=score_type,
        calibration_method=calibration_method,
        target=split.target_column,
        positive_label=split.positive_label,
        classes=classes,
        input_columns=list(split.input_columns),
        input_dtypes=dict(split.input_dtypes),
        excluded_columns=list(split.excluded_columns),
        feature_names_out=feature_names_out,
        feature_groups=feature_groups,
        seed=split.seed,
        dataset_fingerprint=dataset,
        split_class_balance={
            part: dict(counts) for part, counts in split.split_class_balance.items()
        },
        preprocessing_version=preprocessing_version,
        preprocessing_metadata=preprocessing_metadata,
        output_representation=output_representation,
        categorical_indices=categorical_indices,
        fit_mode=resolved_fit_mode,
    )
    record = ExperimentRecord(
        run_id=resolved_run_id,
        timestamp=datetime.now(UTC),
        dataset=dataset,
        target_definition=f"{split.target_column} == {split.positive_label}",
        prediction_moment=prediction_moment,
        features_used=list(split.input_columns),
        features_excluded=[
            FeatureDecision(feature=col.name, reason=col.reason) for col in split.excluded_columns
        ],
        split_strategy=split.split_strategy,
        seed=split.seed,
        split_class_balance=split.split_class_balance,
        class_imbalance=class_imbalance,
        preprocessing_config=dict(preprocessor.config),
        preprocessing_version=preprocessing_version,
        preprocessing_metadata=preprocessing_metadata,
        output_representation=output_representation,
        categorical_indices=categorical_indices,
        fit_mode=resolved_fit_mode,
        model_name=model_name,
        model_version=model_version,
        score_type=score_type,
        calibration=calibration_report,
        hyperparameters=hyperparameters,
        primary_metric=primary_metric,
        selection_basis=selection_basis,
        selected_for_test=False,
        test_evaluation_count=0,
        validation_metrics=validation_metrics,
        test_metrics=None,
        training_time_s=training_time_s,
        inference_time_s=inference_time_s,
        warnings=all_warnings,
        user_overrides=list(user_overrides or []),
        library_versions=collect_library_versions(),
        model_license=model_license,
        model_limits=model_limits,
    )
    return TrainedRun(
        run_id=resolved_run_id,
        model=model,
        pipeline=pipeline,
        metadata=metadata,
        experiment_record=record,
        calibrator=calibrator,
    )


def train_logistic_regression_run(
    prepared: PreparedSplit,
    preprocessor: PreprocessorBundle,
    *,
    dataset: DatasetFingerprint,
    prediction_moment: str,
    primary_metric: str,
    k: int | None,
    user_overrides: list[str] | None = None,
    extra_warnings: list[str] | None = None,
    run_id: str | None = None,
    calibrate: bool = False,
    isotonic_min_rows: int = 1000,
) -> TrainedRun:
    """Fit preprocessing + Logistic Regression on train only and evaluate on selection split."""
    class_imbalance, imbalance_params = compute_class_imbalance(
        prepared.y_train, "logistic_regression"
    )
    hyperparameters: dict[str, Any] = {
        **DEFAULT_LR_HYPERPARAMETERS,
        **imbalance_params,
        "random_state": prepared.seed,
    }
    return _fit_and_build_run(
        model_name="logistic_regression",
        model_version=LR_MODEL_VERSION,
        model=LogisticRegression(**hyperparameters),
        hyperparameters=hyperparameters,
        prepared=prepared,
        preprocessor=preprocessor,
        dataset=dataset,
        prediction_moment=prediction_moment,
        primary_metric=primary_metric,
        k=k,
        class_imbalance=class_imbalance,
        user_overrides=user_overrides,
        extra_warnings=extra_warnings,
        run_id=run_id,
        calibrate=calibrate,
        isotonic_min_rows=isotonic_min_rows,
    )


def train_random_forest_run(
    prepared: PreparedSplit,
    preprocessor: PreprocessorBundle,
    *,
    dataset: DatasetFingerprint,
    prediction_moment: str,
    primary_metric: str,
    k: int | None,
    user_overrides: list[str] | None = None,
    extra_warnings: list[str] | None = None,
    run_id: str | None = None,
    calibrate: bool = False,
    isotonic_min_rows: int = 1000,
) -> TrainedRun:
    """Fit per-model unscaled preprocessing + deterministic Random Forest on train only (T-046)."""
    class_imbalance, imbalance_params = compute_class_imbalance(prepared.y_train, "random_forest")
    hyperparameters: dict[str, Any] = {
        **DEFAULT_RF_HYPERPARAMETERS,
        **imbalance_params,
        "random_state": prepared.seed,
    }
    return _fit_and_build_run(
        model_name="random_forest",
        model_version=RF_MODEL_VERSION,
        model=RandomForestClassifier(**hyperparameters),
        hyperparameters=hyperparameters,
        prepared=prepared,
        preprocessor=preprocessor,
        dataset=dataset,
        prediction_moment=prediction_moment,
        primary_metric=primary_metric,
        k=k,
        class_imbalance=class_imbalance,
        user_overrides=user_overrides,
        extra_warnings=extra_warnings,
        run_id=run_id,
        calibrate=calibrate,
        isotonic_min_rows=isotonic_min_rows,
    )


def train_xgboost_run(
    prepared: PreparedSplit,
    preprocessor: PreprocessorBundle,
    *,
    dataset: DatasetFingerprint,
    prediction_moment: str,
    primary_metric: str,
    k: int | None,
    user_overrides: list[str] | None = None,
    extra_warnings: list[str] | None = None,
    run_id: str | None = None,
    calibrate: bool = False,
    isotonic_min_rows: int = 1000,
) -> TrainedRun:
    """Fit per-model preprocessing + deterministic XGBoost on train only (T-020)."""
    from xgboost import XGBClassifier

    class_imbalance, imbalance_params = compute_class_imbalance(prepared.y_train, "xgboost")
    hyperparameters: dict[str, Any] = {
        **DEFAULT_XGB_HYPERPARAMETERS,
        **imbalance_params,
        "random_state": prepared.seed,
    }
    return _fit_and_build_run(
        model_name="xgboost",
        model_version=XGB_MODEL_VERSION,
        model=XGBClassifier(**hyperparameters),
        hyperparameters=hyperparameters,
        prepared=prepared,
        preprocessor=preprocessor,
        dataset=dataset,
        prediction_moment=prediction_moment,
        primary_metric=primary_metric,
        k=k,
        class_imbalance=class_imbalance,
        user_overrides=user_overrides,
        extra_warnings=extra_warnings,
        run_id=run_id,
        calibrate=calibrate,
        isotonic_min_rows=isotonic_min_rows,
    )


def train_tabpfn_run(
    prepared: PreparedSplit,
    preprocessor: PreprocessorBundle,
    *,
    dataset: DatasetFingerprint,
    prediction_moment: str,
    primary_metric: str,
    k: int | None,
    user_overrides: list[str] | None = None,
    extra_warnings: list[str] | None = None,
    run_id: str | None = None,
    calibrate: bool = False,
    isotonic_min_rows: int = 1000,
    model_factory: Callable[..., tuple[Any, dict[str, Any]]] | None = None,
    device: str | None = None,
) -> TrainedRun:
    """Fit per-model unscaled preprocessing + TabPFN v2 on train only (T-024, D9).

    Raises `TabPFNSkippedError` with a user-safe reason whenever TabPFN is unavailable,
    weights are missing locally, dataset dimensions exceed v2/CPU limits, or execution
    fails due to resource/runtime constraints.
    """
    class_imbalance, _ = compute_class_imbalance(prepared.y_train, "tabpfn")
    resolved_device = (
        device if device is not None else ("cpu" if model_factory is not None else None)
    )
    if model_factory is None:
        available, reason = tabpfn_status()
        if not available:
            raise TabPFNSkippedError(reason or "TabPFN v2 is not available.")
    if resolved_device is None:
        resolved_device = resolve_tabpfn_device()

    raw_limit_reason = check_tabpfn_limits(
        n_train_rows=len(prepared.y_train),
        n_features=len(prepared.input_columns),
        n_classes=len(np.unique(prepared.y_train)),
        device=resolved_device,
    )
    if raw_limit_reason is not None:
        raise TabPFNSkippedError(raw_limit_reason)

    factory = model_factory or create_tabpfn_v2_classifier
    model, hyperparameters = factory(seed=prepared.seed, device=resolved_device)
    raw_fit_mode = hyperparameters.get("fit_mode") or getattr(model, "fit_mode", None)
    resolved_fit_mode: TabPFNFitMode = (
        raw_fit_mode
        if raw_fit_mode in ("fit_preprocessors", "fit_with_cache")
        else TABPFN_DEFAULT_FIT_MODE
    )

    def _check_encoded_limits(X_train_t: Any, y_train: Any) -> None:
        encoded_limit_reason = check_tabpfn_limits(
            n_train_rows=len(y_train),
            n_features=int(X_train_t.shape[1]),
            n_classes=len(np.unique(y_train)),
            device=resolved_device,
        )
        if encoded_limit_reason is not None:
            raise TabPFNSkippedError(encoded_limit_reason)

    tabpfn_warnings = [*(extra_warnings or []), TABPFN_IMBALANCE_NOTE, TABPFN_DETERMINISM_NOTE]
    try:
        return _fit_and_build_run(
            model_name="tabpfn",
            model_version=TABPFN_MODEL_VERSION,
            model=model,
            hyperparameters=hyperparameters,
            prepared=prepared,
            preprocessor=preprocessor,
            dataset=dataset,
            prediction_moment=prediction_moment,
            primary_metric=primary_metric,
            k=k,
            class_imbalance=class_imbalance,
            user_overrides=user_overrides,
            extra_warnings=tabpfn_warnings,
            run_id=run_id,
            calibrate=calibrate,
            isotonic_min_rows=isotonic_min_rows,
            model_license=TABPFN_LICENSE_NOTE,
            model_limits=tabpfn_limits_metadata(device=resolved_device),
            fit_mode=resolved_fit_mode,
            pre_fit_check=_check_encoded_limits,
        )
    except (TabPFNSkippedError, AppError, AssertionError):
        raise
    except MemoryError as exc:
        logger.warning("TabPFN v2 skipped due to memory limit: %s", type(exc).__name__)
        raise TabPFNSkippedError(
            "TabPFN v2 skipped: insufficient memory on this machine to complete training."
        ) from exc
    except Exception as exc:  # noqa: BLE001 - isolate runtime/torch failures without crashing job
        logger.warning("TabPFN v2 skipped due to runtime error: %s", type(exc).__name__)
        raise TabPFNSkippedError(
            "TabPFN v2 skipped: the model could not complete training or inference in this "
            "environment."
        ) from exc


_MODEL_TRAINERS: dict[ModelName, Callable[..., TrainedRun]] = {
    "logistic_regression": train_logistic_regression_run,
    "random_forest": train_random_forest_run,
    "xgboost": train_xgboost_run,
}


def _resolve_store(params: dict[str, Any], store: SessionStore | None) -> SessionStore:
    if store is not None:
        return store
    if "storage_root" not in params or "expiry_hours" not in params:
        raise ValueError("train_models_job requires a SessionStore.")
    return SessionStore(Path(params["storage_root"]), float(params["expiry_hours"]))


def _load_session_config(store: SessionStore, session_id: str) -> SessionConfigResponse:
    meta = store.load(session_id)
    if meta.config is None:
        raise ValidationFailed("Session configuration must be saved before training.")
    try:
        config = SessionConfigResponse.model_validate(meta.config)
    except ValidationError as exc:
        raise ValidationFailed("Saved session configuration is invalid.") from exc
    if not config.confirmed_features:
        raise ValidationFailed("At least one feature must be confirmed before training.")
    if config.positive_label is None:
        raise ValidationFailed("A positive_label must be configured before training.")
    validate_metric_config(config.primary_metric.value, config.k)
    return config


_RESERVED_RUN_SPLIT_KWARGS: frozenset[str] = frozenset(
    {
        "df",
        "config",
        "store",
        "session_id",
        "run_id",
        "seed",
        "target_column",
        "positive_label",
        "confirmed_features",
        "group_column",
        "time_column",
        "full_level",
        "thresholds",
    }
)


def _verify_dataset_unchanged(
    store: SessionStore, session_id: str, expected_dataset: DatasetFingerprint
) -> None:
    """Confirm raw session CSV bytes still match the fingerprint captured before training."""
    try:
        current_bytes = store.dataset_path(session_id).read_bytes()
    except OSError as exc:
        raise ValidationFailed(
            "The session dataset changed during training; results were not published."
        ) from exc
    if hashlib.sha256(current_bytes).hexdigest() != expected_dataset.sha256:
        raise ValidationFailed(
            "The session dataset changed during training; results were not published."
        )


def _resolve_a2_split_builder(split_builder: SplitBuilder) -> tuple[bool, dict[str, Any]]:
    """Return `(is_a2_prepare_split, forward_kwargs)` for direct, partial, or wrapped callables.

    Unwraps `functools.partial`, `__wrapped__` (`functools.wraps` / `inspect.unwrap`), and
    `unittest.mock` `_mock_wraps` layers without relying on bare callable identity, and
    extracts any bound keyword arguments accepted by `prepare_split_with_provenance`.
    """
    bound_kwargs: dict[str, Any] = {}
    current: Any = split_builder
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, functools.partial):
            for key, value in (current.keywords or {}).items():
                bound_kwargs.setdefault(key, value)
            current = current.func
            continue
        try:
            unwrapped = inspect.unwrap(current, stop=lambda obj: isinstance(obj, functools.partial))
        except ValueError:
            break
        if unwrapped is not current:
            current = unwrapped
            continue
        mock_wraps = getattr(current, "_mock_wraps", None)
        if callable(mock_wraps) and mock_wraps is not current:
            current = mock_wraps
            continue
        break

    if current is not prepare_split:
        return False, {}

    sig = inspect.signature(prepare_split_with_provenance)
    accepts_var_kw = any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )
    forward_kwargs = {
        key: value
        for key, value in bound_kwargs.items()
        if key not in _RESERVED_RUN_SPLIT_KWARGS and (accepts_var_kw or key in sig.parameters)
    }
    return True, forward_kwargs


def _verify_split_matches_config(
    *,
    split_result: dict[str, Any],
    prepared: PreparedSplit,
    config: SessionConfigResponse,
    seed: int,
    expected_thresholds: Thresholds,
) -> None:
    """Validate explicit split-config fields before training and publication.

    A2's `SplitArtifact` does not yet carry a shared `config_hash` field, so A3 validates
    every explicit effective split configuration field directly (`target_column`,
    `positive_label`, `group_column`, `time_column`, `seed`, `split_strategy`,
    `full_level_thresholds`, and all four effective partition memberships).
    """
    expected_threshold_map = {
        "min_split_class_count": expected_thresholds.min_split_class_count,
        "min_split_groups": expected_thresholds.min_split_groups,
    }
    if (
        split_result.get("target_column") != config.target_column
        or split_result.get("positive_label") != config.positive_label
        or split_result.get("group_column") != config.group_column
        or split_result.get("time_column") != config.time_column
        or split_result.get("seed") != seed
        or split_result.get("split_strategy") != prepared.split_strategy
        or split_result.get("full_level_thresholds") != expected_threshold_map
        or split_result.get("train") != prepared.train_indices
        or split_result.get("valid") != prepared.valid_indices
        or split_result.get("calibration") != prepared.cal_indices
        or split_result.get("selection") != prepared.sel_indices
        or split_result.get("test") != prepared.test_indices
        or not isinstance(split_result.get("source_dataframe_sha256"), str)
    ):
        raise ValidationFailed(
            "Prepared A2 full-level split does not match the effective session configuration."
        )


def _persist_and_verify_a2_splits(
    *,
    store: SessionStore,
    session_id: str,
    config: SessionConfigResponse,
    prepared: PreparedSplit,
    split_result: dict[str, Any],
    trained_runs: dict[str, TrainedRun],
    expected_dataset: DatasetFingerprint,
    seed: int,
    expected_thresholds: Thresholds,
    created_paths: list[Path] | None = None,
    created_dirs: list[Path] | None = None,
) -> dict[str, str]:
    """Persist A2 v2 Full Level split artifacts per trained run and verify provenance & config.

    Reuses the single-pass `split_result` produced by `prepare_split_with_provenance(...,
    full_level=True)` without re-running the splitter. Verifies raw CSV bytes before
    persisting and reloads each persisted `split.json` to confirm dataset fingerprint,
    `source_dataframe_sha256`, explicit effective config fields (no shared `config_hash`
    exists yet), and all four partition memberships (`train`, `calibration`, `selection`,
    `test`) plus outer `valid` match the trained runs before publication.
    """
    _verify_dataset_unchanged(store, session_id, expected_dataset)
    _verify_split_matches_config(
        split_result=split_result,
        prepared=prepared,
        config=config,
        seed=seed,
        expected_thresholds=expected_thresholds,
    )

    split_artifact_refs: dict[str, str] = {}
    local_created: list[Path] = []
    local_created_dirs: list[Path] = []
    tracked_paths = local_created if created_paths is None else created_paths
    tracked_dirs = local_created_dirs if created_dirs is None else created_dirs
    expected_threshold_map = {
        "min_split_class_count": expected_thresholds.min_split_class_count,
        "min_split_groups": expected_thresholds.min_split_groups,
    }
    try:
        for run in trained_runs.values():
            run_dir = store.resolve_in_session(session_id, RUNS_DIRNAME, run.run_id)
            split_path = store.resolve_in_session(
                session_id, RUNS_DIRNAME, run.run_id, SPLIT_FILENAME
            )
            run_dir_preexisted = run_dir.exists()
            preexisted = split_path.exists()
            try:
                split_ref = save_split_artifact(store, session_id, run.run_id, split_result)
            finally:
                if not run_dir_preexisted and run_dir.is_dir() and run_dir not in tracked_dirs:
                    tracked_dirs.append(run_dir)
                if not preexisted and split_path.exists():
                    tracked_paths.append(split_path)

            expected_ref = f"{RUNS_DIRNAME}/{run.run_id}/{SPLIT_FILENAME}"
            if split_ref != expected_ref:
                raise RuntimeError("Persisted A2 split reference does not match the run ID.")

            artifact = load_split_artifact(store, session_id, run.run_id)
            if (
                artifact.schema_version != 2
                or artifact.run_id != run.run_id
                or artifact.dataset != expected_dataset
                or artifact.dataset != run.experiment_record.dataset
                or artifact.source_dataframe_sha256 != split_result["source_dataframe_sha256"]
            ):
                raise ValidationFailed(
                    "The persisted split dataset fingerprint does not match the trained "
                    "experiment record; results were not published."
                )
            if (
                artifact.target_column != config.target_column
                or artifact.positive_label != config.positive_label
                or artifact.group_column != config.group_column
                or artifact.time_column != config.time_column
                or artifact.seed != seed
                or artifact.split_strategy != prepared.split_strategy
                or artifact.full_level_thresholds != expected_threshold_map
                or artifact.effective_partition_sizes is None
                or artifact.effective_class_balance is None
                or artifact.effective_duplicate_overlap_counts is None
                or (config.group_column is not None and artifact.effective_group_counts is None)
                or artifact.train != prepared.train_indices
                or artifact.valid != prepared.valid_indices
                or artifact.calibration != prepared.cal_indices
                or artifact.selection != prepared.sel_indices
                or artifact.test != prepared.test_indices
            ):
                raise RuntimeError(
                    "Reloaded A2 full-level split artifact does not match the shared split."
                )
            split_artifact_refs[run.run_id] = split_ref
    except BaseException:
        if created_paths is None:
            best_effort_remove_paths(
                local_created,
                empty_dirs=local_created_dirs if created_dirs is None else None,
            )
        raise
    return split_artifact_refs


def train_models_job(
    params: dict[str, Any],
    progress: ProgressFn,
    *,
    store: SessionStore | None = None,
    split_builder: SplitBuilder = prepare_split,
    preprocessor_builder: PreprocessorBuilder | None = None,
    isotonic_min_rows: int | None = None,
    thresholds: Thresholds | None = None,
    enforce_sufficiency_gate: bool | None = None,
    tabpfn_factory: Callable[..., tuple[Any, dict[str, Any]]] | None = None,
    max_dense_bytes: int | None = None,
    max_output_features: int | None = None,
) -> dict[str, Any]:
    """Job function registered as kind 'train'.

    Trains requested models on one shared A2 Full Level leakage-aware split
    (`prepare_split_with_provenance(..., full_level=True)`, persisting v2
    `runs/<run_id>/split.json` with train/calibration/selection/test memberships per
    trained run), builds per-model A2 T-015 preprocessing pipelines via
    `build_preprocessor(model_type, config)`, enforces per-split data sufficiency in all
    runtime paths, fits calibrators strictly on the calibration split, selects the winner
    strictly on selection-set primary_metric, and evaluates the test set once for the
    winning model only.
    """
    session_store = _resolve_store(params, store)
    session_id = str(params["session_id"])
    raw_models: list[ModelName] = list(dict.fromkeys(params.get("models") or []))
    if not raw_models:
        raise ValidationFailed("The request is invalid: models must include at least one model.")
    seed = int(params.get("seed", 42))
    resolved_thresholds = thresholds if thresholds is not None else get_thresholds()
    resolved_isotonic_min_rows = (
        resolved_thresholds.calibration_isotonic_min_rows
        if isotonic_min_rows is None
        else int(isotonic_min_rows)
    )
    should_enforce_gate = (
        enforce_sufficiency_gate
        if enforce_sufficiency_gate is not None
        else (thresholds is not None)
    )
    resolved_max_dense_bytes = (
        max_dense_bytes if max_dense_bytes is not None else params.get("max_dense_bytes")
    )
    resolved_max_output_features = (
        max_output_features
        if max_output_features is not None
        else params.get("max_output_features")
    )

    progress(0.05, "Loading session config and dataset")
    config = _load_session_config(session_store, session_id)
    cohort_error = params.get("cohort_error")
    if isinstance(cohort_error, str) and cohort_error:
        raise ValidationFailed(cohort_error)
    dataset_bytes = session_store.dataset_path(session_id).read_bytes()
    df = parse_csv(dataset_bytes)
    fingerprint = DatasetFingerprint(
        sha256=hashlib.sha256(dataset_bytes).hexdigest(),
        rows=int(df.shape[0]),
        columns=int(df.shape[1]),
    )

    # The WARNINGs accepted when training was requested (FR-007, T-014).
    user_overrides = list(params.get("user_overrides", config.acknowledged_warnings))

    progress(0.15, "Preparing shared A2 full-level split (train / calibration / selection / test)")
    persist_a2_split, a2_split_kwargs = _resolve_a2_split_builder(split_builder)
    split_thresholds = (
        resolved_thresholds
        if should_enforce_gate
        else resolved_thresholds.model_copy(
            update={"min_split_class_count": 1, "min_split_groups": 1}
        )
    )
    split_result: dict[str, Any] | None = None
    cohort_revision = params.get("cohort_revision")
    if cohort_revision is not None:
        if type(cohort_revision) is not int or cohort_revision < 1:
            raise ValidationFailed("The locked cohort revision is invalid.")
        manifest, saved_artifact = load_locked_split(
            session_store,
            session_id,
            config,
            expected_revision=cohort_revision,
        )
        if seed != manifest.seed:
            raise ValidationFailed("The training seed must match the locked cohort split.")
        if (
            saved_artifact.dataset != fingerprint
            or saved_artifact.source_dataframe_sha256 != fingerprint_dataframe(df)
        ):
            raise ValidationFailed(
                "The session dataset changed after the cohort was locked; lock it again."
            )
        split_result = saved_artifact.model_dump(mode="python", exclude={"run_id", "dataset"})
        prepared = prepare_saved_split(
            df,
            target_column=config.target_column,
            positive_label=config.positive_label,
            confirmed_features=list(config.confirmed_features),
            seed=seed,
            split_result=split_result,
        )
        _verify_split_matches_config(
            split_result=split_result,
            prepared=prepared,
            config=config,
            seed=seed,
            expected_thresholds=split_thresholds,
        )
        persist_a2_split = True
    elif persist_a2_split:
        prepared, split_result = prepare_split_with_provenance(
            df,
            target_column=config.target_column,
            positive_label=config.positive_label,
            confirmed_features=list(config.confirmed_features),
            seed=seed,
            group_column=config.group_column,
            time_column=config.time_column,
            full_level=True,
            thresholds=split_thresholds,
            **a2_split_kwargs,
        )
        _verify_split_matches_config(
            split_result=split_result,
            prepared=prepared,
            config=config,
            seed=seed,
            expected_thresholds=split_thresholds,
        )
    else:
        prepared = split_builder(
            df,
            target_column=config.target_column,
            positive_label=config.positive_label,
            confirmed_features=list(config.confirmed_features),
            seed=seed,
            group_column=config.group_column,
            time_column=config.time_column,
        )
        if (
            prepared.X_cal is None
            or prepared.X_sel is None
            or prepared.y_cal is None
            or prepared.y_sel is None
            or prepared.cal_indices is None
            or prepared.sel_indices is None
        ):
            raise ValidationFailed(
                "Training requires a 4-way split with disjoint calibration and selection sets."
            )
    assert prepared.y_cal is not None and prepared.y_sel is not None

    sufficiency_warnings: list[str] = []
    if should_enforce_gate:
        progress(0.2, "Checking per-split training-data sufficiency")
        sufficiency = check_split_sufficiency(
            prepared,
            thresholds=resolved_thresholds,
            group_values=(df[config.group_column] if config.group_column is not None else None),
        )
        sufficiency_warnings = list(sufficiency.warnings)
    else:
        cal_warn = calibration_size_warning(len(prepared.y_cal), thresholds=resolved_thresholds)
        if cal_warn is not None:
            sufficiency_warnings.append(cal_warn)

    progress(0.25, "Evaluating random-ranking and prior-rate baselines on selection split")
    baselines = evaluate_baselines(prepared.y_train, prepared.y_sel, seed=seed, k=config.k)

    def _make_preprocessor(model_type: ModelName) -> PreprocessorBundle:
        if preprocessor_builder is not None:
            return preprocessor_builder(
                model_type, prepared.numeric_columns, prepared.categorical_columns
            )
        prep_config = build_preprocessing_config(
            model_type,
            prepared,
            config=config,
            user_overrides=user_overrides,
            max_dense_bytes=resolved_max_dense_bytes,
            max_output_features=resolved_max_output_features,
        )
        return build_preprocessor(model_type, prep_config)

    trained_runs: dict[str, TrainedRun] = {}
    run_ids: list[str] = []
    model_summaries: list[dict[str, Any]] = []
    skipped_models: dict[str, str] = {}
    total_models = len(raw_models)

    for idx, model_name in enumerate(raw_models, start=1):
        step_progress = 0.3 + 0.45 * (idx / total_models)
        if model_name in _MODEL_TRAINERS:
            progress(step_progress - 0.1, f"Training and calibrating {model_name}")
            preprocessor = _make_preprocessor(model_name)
            trainer = _MODEL_TRAINERS[model_name]
            trained = trainer(
                prepared,
                preprocessor,
                dataset=fingerprint,
                prediction_moment=config.prediction_moment,
                primary_metric=config.primary_metric.value,
                k=config.k,
                user_overrides=user_overrides,
                extra_warnings=sufficiency_warnings,
                calibrate=True,
                isotonic_min_rows=resolved_isotonic_min_rows,
            )
            trained_runs[trained.run_id] = trained
            run_ids.append(trained.run_id)
            model_summaries.append(
                {
                    "model_name": model_name,
                    "status": "ok",
                    "run_id": trained.run_id,
                    "reason": None,
                    "score_type": trained.metadata.score_type,
                    "calibration_method": trained.metadata.calibration_method,
                }
            )
        elif model_name == "tabpfn":
            progress(step_progress - 0.1, "Training and calibrating tabpfn")
            preprocessor = _make_preprocessor(model_name)
            try:
                trained = train_tabpfn_run(
                    prepared,
                    preprocessor,
                    dataset=fingerprint,
                    prediction_moment=config.prediction_moment,
                    primary_metric=config.primary_metric.value,
                    k=config.k,
                    user_overrides=user_overrides,
                    extra_warnings=sufficiency_warnings,
                    calibrate=True,
                    isotonic_min_rows=resolved_isotonic_min_rows,
                    model_factory=tabpfn_factory,
                )
            except TabPFNSkippedError as exc:
                skipped_models["tabpfn"] = exc.reason
                model_summaries.append(
                    {
                        "model_name": model_name,
                        "status": "skipped",
                        "run_id": None,
                        "reason": exc.reason,
                    }
                )
            else:
                trained_runs[trained.run_id] = trained
                run_ids.append(trained.run_id)
                model_summaries.append(
                    {
                        "model_name": model_name,
                        "status": "ok",
                        "run_id": trained.run_id,
                        "reason": None,
                        "score_type": trained.metadata.score_type,
                        "calibration_method": trained.metadata.calibration_method,
                    }
                )
        progress(step_progress, f"Finished {model_name}")

    selected_model: ModelName | None = None
    selected_run_id: str | None = None
    test_evaluation_count = 0

    if trained_runs:
        progress(0.8, "Selecting best model on selection-set metrics")
        candidates = [
            SelectionCandidate(
                run_id=run.run_id,
                model_name=run.metadata.model_type,
                validation_metrics=run.experiment_record.validation_metrics,
            )
            for run in trained_runs.values()
        ]
        decision = select_best_model(
            candidates,
            config.primary_metric.value,
            selection_basis=SELECTION_BASIS,
        )
        selected_model = decision.selected_model
        selected_run_id = decision.selected_run_id

        progress(0.88, f"Evaluating selected model ({selected_model}) once on test set")
        evaluator = SingleTouchTestEvaluator(prepared.X_test, prepared.y_test)
        winner = trained_runs[selected_run_id]
        test_metrics, test_warnings = evaluator.evaluate_once(
            winner.model,
            winner.pipeline,
            run_id=winner.run_id,
            k=config.k,
            calibrator=winner.calibrator,
            seed=seed,
        )
        test_evaluation_count = evaluator.touch_count
        merged_warnings = list(winner.experiment_record.warnings)
        _append_unique(merged_warnings, test_warnings)
        updated_record = winner.experiment_record.model_copy(
            update={
                "selected_for_test": True,
                "test_evaluation_count": test_evaluation_count,
                "test_metrics": test_metrics,
                "test_confidence_intervals": evaluator.test_confidence_intervals,
                "warnings": merged_warnings,
            }
        )
        trained_runs[selected_run_id] = TrainedRun(
            run_id=winner.run_id,
            model=winner.model,
            pipeline=winner.pipeline,
            metadata=winner.metadata,
            experiment_record=updated_record,
            calibrator=winner.calibrator,
        )
        baselines = attach_baseline_test_metrics(
            baselines, prepared.y_train, prepared.y_test, seed=seed, k=config.k
        )

    progress(0.95, "Saving model artifacts, split provenance, calibrators, and evaluation summary")
    if skipped_models:
        for rid, run in list(trained_runs.items()):
            trained_runs[rid] = TrainedRun(
                run_id=run.run_id,
                model=run.model,
                pipeline=run.pipeline,
                metadata=run.metadata,
                experiment_record=run.experiment_record.model_copy(
                    update={"skipped_models": dict(skipped_models)}
                ),
                calibrator=run.calibrator,
            )

    split_artifact_refs: dict[str, str] = {}
    created_publish_paths: list[Path] = []
    created_publish_dirs: list[Path] = []
    baselines_path = session_store.resolve_in_session(session_id, RUNS_DIRNAME, BASELINES_FILENAME)
    prior_baselines_bytes: bytes | None = None
    baselines_attempted = False
    try:
        if persist_a2_split and trained_runs:
            assert split_result is not None
            split_artifact_refs = _persist_and_verify_a2_splits(
                store=session_store,
                session_id=session_id,
                config=config,
                prepared=prepared,
                split_result=split_result,
                trained_runs=trained_runs,
                expected_dataset=fingerprint,
                seed=seed,
                expected_thresholds=split_thresholds,
                created_paths=created_publish_paths,
                created_dirs=created_publish_dirs,
            )
            for rid, run in list(trained_runs.items()):
                split_ref = split_artifact_refs[rid]
                trained_runs[rid] = TrainedRun(
                    run_id=run.run_id,
                    model=run.model,
                    pipeline=run.pipeline,
                    metadata=run.metadata.model_copy(
                        update={"split_artifact_ref": split_ref, "split_level": "full"}
                    ),
                    experiment_record=run.experiment_record.model_copy(
                        update={"split_artifact_ref": split_ref, "split_level": "full"}
                    ),
                    calibrator=run.calibrator,
                )

        for summary in model_summaries:
            run_id = summary.get("run_id")
            if (
                summary.get("status") == "ok"
                and isinstance(run_id, str)
                and run_id in split_artifact_refs
            ):
                summary["split_artifact_ref"] = split_artifact_refs[run_id]

        for run in trained_runs.values():
            run_dir = session_store.resolve_in_session(session_id, RUNS_DIRNAME, run.run_id)
            run_dir_preexisted = run_dir.exists()
            run_artifact_paths = [
                session_store.resolve_in_session(session_id, RUNS_DIRNAME, run.run_id, fname)
                for fname in (
                    MODEL_FILENAME,
                    PIPELINE_FILENAME,
                    CALIBRATOR_FILENAME,
                    METADATA_FILENAME,
                    EXPERIMENT_RECORD_FILENAME,
                )
            ]
            preexisting = {p for p in run_artifact_paths if p.exists()}
            try:
                save_run_artifacts(
                    session_store,
                    session_id,
                    run.run_id,
                    model=run.model,
                    pipeline=run.pipeline,
                    metadata=run.metadata,
                    experiment_record=run.experiment_record,
                    calibrator=run.calibrator,
                )
            finally:
                if (
                    not run_dir_preexisted
                    and run_dir.is_dir()
                    and run_dir not in created_publish_dirs
                ):
                    created_publish_dirs.append(run_dir)
                for p in run_artifact_paths:
                    if p not in preexisting and p.exists():
                        created_publish_paths.append(p)

        _verify_dataset_unchanged(session_store, session_id, fingerprint)

        serialized_baselines = [b.model_dump(mode="json") for b in baselines]
        prior_baselines_bytes = baselines_path.read_bytes() if baselines_path.is_file() else None
        baselines_preexisted = prior_baselines_bytes is not None
        baselines_attempted = True
        try:
            save_baselines_record(
                session_store,
                session_id,
                {
                    "schema_version": 1,
                    "seed": seed,
                    "primary_metric": config.primary_metric.value,
                    "k": config.k,
                    "split_strategy": prepared.split_strategy,
                    "selection_basis": SELECTION_BASIS,
                    "baselines": serialized_baselines,
                },
            )
        finally:
            if not baselines_preexisted and baselines_path.exists():
                created_publish_paths.append(baselines_path)

        successful_model_entries = {
            summary["run_id"]: summary["model_name"]
            for summary in model_summaries
            if summary.get("status") == "ok" and isinstance(summary.get("run_id"), str)
        }
        if selected_run_id is not None:
            if (
                selected_run_id not in trained_runs
                or selected_run_id not in run_ids
                or successful_model_entries.get(selected_run_id) != selected_model
            ):
                raise RuntimeError(
                    "Evaluation summary invariant violated: selected_run_id must be a "
                    "successful candidate."
                )
        elif selected_model is not None or any(
            run.experiment_record.selected_for_test for run in trained_runs.values()
        ):
            raise RuntimeError(
                "Evaluation summary invariant violated: cannot mark a run selected "
                "without selected_run_id."
            )

        evaluation_summary: dict[str, Any] = {
            "schema_version": 1,
            "primary_metric": config.primary_metric.value,
            "k": config.k,
            "seed": seed,
            "split_strategy": prepared.split_strategy,
            "selection_basis": SELECTION_BASIS,
            "selected_model": selected_model,
            "selected_run_id": selected_run_id,
            "test_evaluation_count": test_evaluation_count,
            "run_ids": run_ids,
            "models": model_summaries,
            "baselines": serialized_baselines,
        }
        evaluation_path = session_store.resolve_in_session(
            session_id, RUNS_DIRNAME, EVALUATION_FILENAME
        )
        evaluation_preexisted = evaluation_path.exists()
        try:
            save_evaluation_record(session_store, session_id, evaluation_summary)
        finally:
            if not evaluation_preexisted and evaluation_path.exists():
                created_publish_paths.append(evaluation_path)
    except BaseException:
        best_effort_remove_paths(created_publish_paths, empty_dirs=created_publish_dirs)
        if baselines_attempted and prior_baselines_bytes is not None:
            best_effort_restore_bytes(baselines_path, prior_baselines_bytes)
        raise

    active_run_id = selected_run_id
    if active_run_id is None:
        active_run_id = next(
            (
                run_id
                for run_id in run_ids
                if session_store.resolve_in_session(
                    session_id, RUNS_DIRNAME, run_id, SPLIT_FILENAME
                ).is_file()
            ),
            None,
        )
    if active_run_id is not None:
        split_ref = f"{RUNS_DIRNAME}/{active_run_id}/{SPLIT_FILENAME}"
        active_meta = session_store.load(session_id)
        session_store.save_metadata(
            active_meta.model_copy(
                update={
                    "active_eda_cohort": {
                        "run_id": active_run_id,
                        "split_artifact_ref": split_ref,
                        "dataset_sha256": hashlib.sha256(
                            session_store.dataset_path(session_id).read_bytes()
                        ).hexdigest(),
                        "config_snapshot": config.model_dump(mode="json"),
                    }
                }
            )
        )

    return {
        "run_ids": run_ids,
        "selected_model": selected_model,
        "selected_run_id": selected_run_id,
        "selection_basis": SELECTION_BASIS,
        "test_evaluation_count": test_evaluation_count,
        "primary_metric": config.primary_metric.value,
        "k": config.k,
        "seed": seed,
        "split_strategy": prepared.split_strategy,
        "models": model_summaries,
        "baselines": serialized_baselines,
    }


def make_train_job(store: SessionStore, thresholds: Thresholds | None = None) -> JobFn:
    """Bind SessionStore and Thresholds to `train_models_job` with mandatory sufficiency gate."""
    resolved_thresholds = thresholds if thresholds is not None else get_thresholds()

    def _run(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
        revision = params.get("cohort_revision")
        expected_revision = params.get("expected_cohort_revision")
        marked_training = False
        session_id = str(params["session_id"])
        try:
            with cohort_session_lock(store, session_id):
                config = _load_session_config(store, session_id)
                expected_updated_at = params.get("config_updated_at")
                if (
                    isinstance(expected_updated_at, str)
                    and expected_updated_at != config.updated_at.isoformat()
                ):
                    raise ValidationFailed(
                        "Session configuration changed before training started. "
                        "Start training again."
                    )
                latest = store.load(session_id)
                if revision is None:
                    if expected_revision is not None and (
                        latest.cohort_manifest is not None
                        or latest.cohort_revision != expected_revision
                    ):
                        raise ValidationFailed(
                            "The active cohort revision changed before training started. "
                            "Start training again."
                        )
                    manifest = lock_cohort(
                        store,
                        session_id,
                        seed=int(params.get("seed", 42)),
                        thresholds=resolved_thresholds,
                    )
                    revision = manifest.revision
                    update_manifest_status(store, session_id, revision, "TRAINING")
                    marked_training = True
                    params = {**params, "cohort_revision": revision}
                else:
                    if type(revision) is not int or revision < 1:
                        raise ValidationFailed("The locked cohort revision is invalid.")
                    if latest.cohort_manifest is None:
                        raise ValidationFailed(
                            "The active cohort revision changed before training started. "
                            "Start training again."
                        )
                    active = load_active_manifest(store, session_id)
                    if active.revision != revision or (
                        expected_revision is not None and active.revision != expected_revision
                    ):
                        raise ValidationFailed(
                            "The active cohort revision changed before training started. "
                            "Start training again."
                        )
                    if "seed" in params and int(params["seed"]) != active.seed:
                        raise ValidationFailed(
                            "The training seed must match the locked cohort split."
                        )
                    if active.status == "TRAINING":
                        raise ValidationFailed("The cohort is locked by an active training job.")
                    update_manifest_status(store, session_id, revision, "TRAINING")
                    marked_training = True

            result = train_models_job(
                params,
                progress,
                store=store,
                thresholds=resolved_thresholds,
                enforce_sufficiency_gate=True,
            )
        except Exception:
            if marked_training and type(revision) is int and revision >= 1:
                update_manifest_status(store, session_id, revision, "FAILED")
            raise
        if marked_training and type(revision) is int and revision >= 1:
            update_manifest_status(
                store,
                session_id,
                revision,
                "TRAINED",
                selected_run_id=result.get("selected_run_id"),
            )
        return result

    return _run


def register_train_job(
    jobs: JobManager,
    store: SessionStore,
    thresholds: Thresholds | None = None,
) -> None:
    """Register the 'train' job kind on the given JobManager."""
    jobs.register_kind(TRAIN_JOB_KIND, make_train_job(store, thresholds=thresholds), heavy=True)
