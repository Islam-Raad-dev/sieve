"""Model comparison service (A3, T-023, FR-015, AC-007).

Builds `ModelComparison` strictly from saved local training artifacts (`evaluation.json`,
`baselines.json`, and per-run `experiment_record.json`). Always includes both required
baselines (`random_ranking` and `prior_rate`) and honestly reports when a model does not
beat them or produces uncalibrated relative scores.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from app.core.errors import AppError, SessionCorrupted
from app.core.session_store import SessionStore
from app.ml.calibration import UNCALIBRATED_FALLBACK_LIMITATION, attach_calibration_plot
from app.ml.evaluate import SelectionCandidate, select_best_model
from app.ml.storage import (
    BASELINES_FILENAME,
    EVALUATION_FILENAME,
    RUNS_DIRNAME,
    list_run_ids,
    load_baselines_record,
    load_evaluation_record,
    load_experiment_record,
    verify_run_split_level,
)
from app.schemas.experiment import ExperimentRecord
from app.schemas.workflow import (
    BaselineResult,
    ModelComparison,
    ModelName,
    ModelResult,
    PrimaryMetric,
)

REQUIRED_BASELINES: tuple[str, str] = ("random_ranking", "prior_rate")
UNCALIBRATED_LIMITATION = (
    "Scores are shown as relative rankings, not calibrated conversion probabilities."
)


class ModelsNotTrainedError(AppError):
    status_code = 404
    code = "NO_TRAINED_MODELS"
    message = "No models have been trained for this session yet. Start a training job first."


def _parse_baselines(raw_baselines: Any) -> list[BaselineResult]:
    if not isinstance(raw_baselines, list):
        raise SessionCorrupted("Saved baseline comparison metrics are damaged.")
    by_name: dict[str, BaselineResult] = {}
    for entry in raw_baselines:
        try:
            parsed = BaselineResult.model_validate(entry)
        except ValidationError as exc:
            raise SessionCorrupted("Saved baseline comparison metrics are damaged.") from exc
        by_name[parsed.name] = parsed
    if not all(name in by_name for name in REQUIRED_BASELINES):
        raise SessionCorrupted("Saved comparison is missing required baseline metrics.")
    return [by_name["random_ranking"], by_name["prior_rate"]]


def _best_baseline_validation_score(
    baselines: list[BaselineResult], primary_metric: PrimaryMetric
) -> float | None:
    scores = [
        val
        for baseline in baselines
        if (val := getattr(baseline.validation_metrics, primary_metric.value)) is not None
    ]
    return max(scores) if scores else None


def _build_limitations(
    record: ExperimentRecord,
    primary_metric: PrimaryMetric,
    best_baseline_score: float | None,
) -> list[str]:
    limitations: list[str] = []
    if record.score_type != "calibrated":
        if UNCALIBRATED_FALLBACK_LIMITATION in record.warnings:
            limitations.append(UNCALIBRATED_FALLBACK_LIMITATION)
        else:
            limitations.append(UNCALIBRATED_LIMITATION)

    model_score = getattr(record.validation_metrics, primary_metric.value)
    if (
        model_score is not None
        and best_baseline_score is not None
        and model_score <= best_baseline_score
    ):
        limitations.append(f"Did not beat the baselines on validation {primary_metric.value}.")

    for warning in record.warnings:
        if warning not in limitations:
            limitations.append(warning)
    return limitations


def _model_result_from_record(
    record: ExperimentRecord,
    primary_metric: PrimaryMetric,
    best_baseline_score: float | None,
) -> ModelResult:
    calibration = (
        attach_calibration_plot(record.calibration, model_name=record.model_name)
        if record.calibration is not None
        else None
    )
    return ModelResult(
        model_name=record.model_name,  # type: ignore[arg-type]
        status="ok",
        reason=None,
        validation_metrics=record.validation_metrics,
        test_metrics=record.test_metrics,
        test_confidence_intervals=record.test_confidence_intervals,
        training_time_s=record.training_time_s,
        inference_time_s=record.inference_time_s,
        calibrated=record.score_type == "calibrated",
        calibration=calibration,
        limitations=_build_limitations(record, primary_metric, best_baseline_score),
    )


def _parse_k(raw_k: Any) -> int | None:
    if raw_k is None:
        return None
    if isinstance(raw_k, bool) or not isinstance(raw_k, int) or raw_k < 1:
        raise SessionCorrupted("Saved evaluation summary has an invalid K value.")
    return raw_k


def _compare_from_evaluation(
    store: SessionStore, session_id: str, eval_data: dict[str, Any]
) -> ModelComparison:
    if eval_data.get("schema_version") != 1:
        raise SessionCorrupted("Saved evaluation summary has an unsupported schema version.")

    try:
        primary_metric = PrimaryMetric(eval_data["primary_metric"])
    except (KeyError, ValueError) as exc:
        raise SessionCorrupted("Saved evaluation summary has an invalid primary metric.") from exc

    k = _parse_k(eval_data.get("k"))

    raw_baselines = eval_data.get("baselines")
    if raw_baselines is None:
        raw_baselines = load_baselines_record(store, session_id).get("baselines")
    baselines = _parse_baselines(raw_baselines)
    best_baseline_score = _best_baseline_validation_score(baselines, primary_metric)

    raw_models = eval_data.get("models")
    if not isinstance(raw_models, list):
        raise SessionCorrupted("Saved evaluation summary is missing model entries.")

    models: list[ModelResult] = []
    for entry in raw_models:
        if not isinstance(entry, dict) or "model_name" not in entry or "status" not in entry:
            raise SessionCorrupted("Saved evaluation summary contains a damaged model entry.")
        status = entry["status"]
        if status == "ok":
            run_id = entry.get("run_id")
            if not isinstance(run_id, str):
                raise SessionCorrupted("Saved evaluation entry is missing its run_id.")
            record = load_experiment_record(store, session_id, run_id)
            verify_run_split_level(store, session_id, run_id, record=record)
            models.append(_model_result_from_record(record, primary_metric, best_baseline_score))
        elif status in ("skipped", "failed"):
            try:
                models.append(
                    ModelResult(
                        model_name=entry["model_name"],
                        status=status,
                        reason=entry.get("reason"),
                        calibrated=False,
                        limitations=[],
                    )
                )
            except ValidationError as exc:
                raise SessionCorrupted("Saved evaluation entry has an invalid model name.") from exc
        else:
            raise SessionCorrupted("Saved evaluation entry has an unsupported model status.")

    selected_model: ModelName | None = eval_data.get("selected_model")
    selection_basis = str(eval_data.get("selection_basis") or "validation_selection")
    try:
        return ModelComparison(
            session_id=session_id,
            primary_metric=primary_metric,
            k=k,
            models=models,
            baselines=baselines,
            selected_model=selected_model,
            selection_basis=selection_basis,
        )
    except ValidationError as exc:
        raise SessionCorrupted("Saved evaluation summary has invalid comparison fields.") from exc


def _compare_from_runs_fallback(store: SessionStore, session_id: str) -> ModelComparison:
    """Fallback for sessions that have saved runs and baselines.json without evaluation.json."""
    run_ids = list_run_ids(store, session_id)
    if not run_ids:
        raise ModelsNotTrainedError()

    baselines_path = store.resolve_in_session(session_id, RUNS_DIRNAME, BASELINES_FILENAME)
    if not baselines_path.is_file():
        raise SessionCorrupted("Saved baseline comparison metrics are missing.")
    baselines_data = load_baselines_record(store, session_id)
    baselines = _parse_baselines(baselines_data.get("baselines"))

    records = [load_experiment_record(store, session_id, rid) for rid in run_ids]
    for record in records:
        verify_run_split_level(store, session_id, record.run_id, record=record)
    latest_by_model: dict[str, ExperimentRecord] = {}
    for record in sorted(records, key=lambda r: r.timestamp):
        latest_by_model[record.model_name] = record

    latest_record = max(records, key=lambda r: r.timestamp)
    try:
        primary_metric = PrimaryMetric(
            baselines_data.get("primary_metric") or latest_record.primary_metric
        )
    except ValueError as exc:
        raise SessionCorrupted("Saved experiment record has an invalid primary metric.") from exc

    k = _parse_k(baselines_data.get("k"))
    best_baseline_score = _best_baseline_validation_score(baselines, primary_metric)
    ordered_records = list(latest_by_model.values())
    models = [
        _model_result_from_record(rec, primary_metric, best_baseline_score)
        for rec in ordered_records
    ]

    candidates = [
        SelectionCandidate(
            run_id=rec.run_id,
            model_name=rec.model_name,  # type: ignore[arg-type]
            validation_metrics=rec.validation_metrics,
        )
        for rec in ordered_records
    ]
    decision = select_best_model(
        candidates,
        primary_metric.value,
        selection_basis=latest_record.selection_basis,
    )
    return ModelComparison(
        session_id=session_id,
        primary_metric=primary_metric,
        k=k,
        models=models,
        baselines=baselines,
        selected_model=decision.selected_model,
        selection_basis=decision.selection_basis,
    )


def compare_models(store: SessionStore, session_id: str) -> ModelComparison:
    """Assemble `ModelComparison` for a session, always including both required baselines."""
    store.load(session_id)
    eval_path = store.resolve_in_session(session_id, RUNS_DIRNAME, EVALUATION_FILENAME)
    if eval_path.is_file():
        eval_data = load_evaluation_record(store, session_id)
        return _compare_from_evaluation(store, session_id, eval_data)
    return _compare_from_runs_fallback(store, session_id)
