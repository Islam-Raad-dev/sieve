"""Model training (A3, T-019).

Implements Logistic Regression, random-ranking and prior-rate baselines, per-run
ExperimentRecord + run-folder persistence, and background training job execution.
TODO(T-020): XGBoost. TODO(T-024): TabPFN (optional; skipped with reason when unavailable).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sklearn.linear_model import LogisticRegression

from app.core.errors import ValidationFailed
from app.core.jobs import JobFn, JobManager, ProgressFn
from app.core.session_store import SessionStore
from app.data.upload import parse_csv
from app.ml.baselines import evaluate_baselines
from app.ml.contracts import (
    PreparedSplit,
    PreprocessorBuilder,
    PreprocessorBundle,
    RunMetadata,
    SplitBuilder,
    extract_feature_metadata,
    temporary_build_preprocessor,
    temporary_prepare_split,
)
from app.ml.evaluate import compute_metrics
from app.ml.storage import new_run_id, save_baselines_record, save_run_artifacts
from app.ml.tabpfn_support import tabpfn_status
from app.schemas.experiment import DatasetFingerprint, ExperimentRecord, FeatureDecision
from app.schemas.workflow import ModelName, SessionConfigResponse

TRAIN_JOB_KIND = "train"
LR_MODEL_VERSION = "1.0"
_TRACKED_PACKAGES = ("numpy", "pandas", "scikit-learn", "joblib", "xgboost")


@dataclass(frozen=True)
class TrainedRun:
    """Artifacts and records produced by training a single model on a PreparedSplit."""

    run_id: str
    model: Any
    pipeline: Any
    metadata: RunMetadata
    experiment_record: ExperimentRecord


def collect_library_versions() -> dict[str, str]:
    """Record Python and installed ML library versions for reproducibility (NFR-008)."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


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
) -> TrainedRun:
    """Fit preprocessing + Logistic Regression on train only and evaluate on validation only.

    The test split is intentionally never accessed here (test-set touch happens once in T-021).
    """
    pipeline = preprocessor.pipeline
    X_train_t = pipeline.fit_transform(prepared.X_train)
    X_valid_t = pipeline.transform(prepared.X_valid)

    feature_names_out, feature_groups = extract_feature_metadata(
        pipeline, preprocessor.numeric_columns, preprocessor.categorical_columns
    )
    if len(feature_names_out) != X_train_t.shape[1]:
        raise RuntimeError("Transformed feature count does not match extracted feature names.")

    hyperparameters: dict[str, Any] = {
        "C": 1.0,
        "max_iter": 1000,
        "solver": "lbfgs",
        "random_state": prepared.seed,
    }
    model = LogisticRegression(**hyperparameters)

    train_start = time.perf_counter()
    model.fit(X_train_t, prepared.y_train)
    training_time_s = max(0.0, time.perf_counter() - train_start)

    classes = [int(c) for c in model.classes_]
    if classes != [0, 1] or classes[-1] != 1:
        raise RuntimeError("Positive class must be the last column of predict_proba.")

    infer_start = time.perf_counter()
    y_valid_score = model.predict_proba(X_valid_t)[:, -1]
    inference_time_s = max(0.0, time.perf_counter() - infer_start)

    validation_metrics = compute_metrics(prepared.y_valid, y_valid_score, k=k)
    resolved_run_id = run_id or new_run_id("logistic_regression")

    all_warnings = list(prepared.warnings)
    if extra_warnings:
        all_warnings.extend(extra_warnings)

    metadata = RunMetadata(
        run_id=resolved_run_id,
        model_type="logistic_regression",
        score_type="relative",
        target=prepared.target_column,
        positive_label=prepared.positive_label,
        classes=classes,
        input_columns=list(prepared.input_columns),
        input_dtypes=dict(prepared.input_dtypes),
        excluded_columns=list(prepared.excluded_columns),
        feature_names_out=feature_names_out,
        feature_groups=feature_groups,
        seed=prepared.seed,
    )
    record = ExperimentRecord(
        run_id=resolved_run_id,
        timestamp=datetime.now(UTC),
        dataset=dataset,
        target_definition=f"{prepared.target_column} == {prepared.positive_label}",
        prediction_moment=prediction_moment,
        features_used=list(prepared.input_columns),
        features_excluded=[
            FeatureDecision(feature=col.name, reason=col.reason)
            for col in prepared.excluded_columns
        ],
        split_strategy=prepared.split_strategy,
        seed=prepared.seed,
        split_class_balance=prepared.split_class_balance,
        preprocessing_config=dict(preprocessor.config),
        model_name="logistic_regression",
        model_version=LR_MODEL_VERSION,
        score_type="relative",
        hyperparameters=hyperparameters,
        primary_metric=primary_metric,
        validation_metrics=validation_metrics,
        test_metrics=None,
        training_time_s=training_time_s,
        inference_time_s=inference_time_s,
        warnings=all_warnings,
        user_overrides=list(user_overrides or []),
        library_versions=collect_library_versions(),
    )
    return TrainedRun(
        run_id=resolved_run_id,
        model=model,
        pipeline=pipeline,
        metadata=metadata,
        experiment_record=record,
    )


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
    return config


def train_models_job(
    params: dict[str, Any],
    progress: ProgressFn,
    *,
    store: SessionStore | None = None,
    split_builder: SplitBuilder = temporary_prepare_split,
    preprocessor_builder: PreprocessorBuilder = temporary_build_preprocessor,
) -> dict[str, Any]:
    """Job function registered as kind 'train'. Returns run IDs and baseline summaries."""
    session_store = _resolve_store(params, store)
    session_id = str(params["session_id"])
    raw_models: list[ModelName] = list(dict.fromkeys(params.get("models") or []))
    if not raw_models:
        raise ValidationFailed("The request is invalid: models must include at least one model.")
    seed = int(params.get("seed", 42))

    progress(0.05, "Loading session config and dataset")
    config = _load_session_config(session_store, session_id)
    dataset_bytes = session_store.dataset_path(session_id).read_bytes()
    df = parse_csv(dataset_bytes)
    fingerprint = DatasetFingerprint(
        sha256=hashlib.sha256(dataset_bytes).hexdigest(),
        rows=int(df.shape[0]),
        columns=int(df.shape[1]),
    )

    progress(0.2, "Preparing shared train/validation/test split")
    prepared = split_builder(
        df,
        target_column=config.target_column,
        positive_label=config.positive_label,
        confirmed_features=list(config.confirmed_features),
        seed=seed,
    )

    progress(0.35, "Evaluating random-ranking and prior-rate baselines")
    baselines = evaluate_baselines(prepared.y_train, prepared.y_valid, seed=seed, k=config.k)
    baselines_payload = {
        "schema_version": 1,
        "seed": seed,
        "primary_metric": config.primary_metric.value,
        "k": config.k,
        "split_strategy": prepared.split_strategy,
        "baselines": [b.model_dump(mode="json") for b in baselines],
    }
    save_baselines_record(session_store, session_id, baselines_payload)

    run_ids: list[str] = []
    model_summaries: list[dict[str, Any]] = []
    total_models = len(raw_models)

    for idx, model_name in enumerate(raw_models, start=1):
        step_progress = 0.4 + 0.55 * (idx / total_models)
        if model_name == "logistic_regression":
            progress(step_progress - 0.1, "Training logistic_regression")
            preprocessor = preprocessor_builder(
                "logistic_regression", prepared.numeric_columns, prepared.categorical_columns
            )
            trained = train_logistic_regression_run(
                prepared,
                preprocessor,
                dataset=fingerprint,
                prediction_moment=config.prediction_moment,
                primary_metric=config.primary_metric.value,
                k=config.k,
                user_overrides=list(config.acknowledged_warnings),
            )
            save_run_artifacts(
                session_store,
                session_id,
                trained.run_id,
                model=trained.model,
                pipeline=trained.pipeline,
                metadata=trained.metadata,
                experiment_record=trained.experiment_record,
            )
            run_ids.append(trained.run_id)
            model_summaries.append(
                {
                    "model_name": model_name,
                    "status": "ok",
                    "run_id": trained.run_id,
                    "reason": None,
                }
            )
        elif model_name == "xgboost":
            model_summaries.append(
                {
                    "model_name": model_name,
                    "status": "skipped",
                    "run_id": None,
                    "reason": "XGBoost training is not implemented yet (T-020).",
                }
            )
        elif model_name == "tabpfn":
            available, reason = tabpfn_status()
            skip_reason = (
                "TabPFN training is not implemented yet (T-024)."
                if available
                else (reason or "TabPFN is not available.")
            )
            model_summaries.append(
                {
                    "model_name": model_name,
                    "status": "skipped",
                    "run_id": None,
                    "reason": skip_reason,
                }
            )
        progress(step_progress, f"Finished {model_name}")

    return {
        "run_ids": run_ids,
        "primary_metric": config.primary_metric.value,
        "k": config.k,
        "seed": seed,
        "split_strategy": prepared.split_strategy,
        "models": model_summaries,
        "baselines": [b.model_dump(mode="json") for b in baselines],
    }


def make_train_job(store: SessionStore) -> JobFn:
    """Bind a SessionStore to `train_models_job` for JobManager registration."""

    def _run(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
        return train_models_job(params, progress, store=store)

    return _run


def register_train_job(jobs: JobManager, store: SessionStore) -> None:
    """Register the 'train' job kind on the given JobManager."""
    jobs.register_kind(TRAIN_JOB_KIND, make_train_job(store))
