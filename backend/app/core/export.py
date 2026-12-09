"""Report export assembled only from local session artifacts (A6, T-034)."""

from __future__ import annotations

from datetime import UTC, datetime

from app.core.session_store import SessionStore
from app.data.inspection import inspect_dataframe
from app.data.upload import parse_csv
from app.ml.storage import (
    list_run_ids,
    load_baselines_record,
    load_experiment_record,
)
from app.schemas.experiment import ExperimentRecord
from app.schemas.workflow import BaselineResult, ExportReport, ModelComparison, ModelResult


def build_report(store: SessionStore, session_id: str) -> ExportReport:
    meta = store.load(session_id)
    data = store.dataset_path(session_id).read_bytes()
    inspection = inspect_dataframe(parse_csv(data), file_size_bytes=len(data))

    overrides = list(meta.config.get("acknowledged_warnings", [])) if meta.config else []
    run_ids = list_run_ids(store, session_id)
    records: list[ExperimentRecord] = []
    model_results: list[ModelResult] = []
    for run_id in run_ids:
        record = load_experiment_record(store, session_id, run_id)
        records.append(record)
        model_results.append(
            ModelResult(
                model_name=record.model_name,
                status="ok",
                validation_metrics=record.validation_metrics,
                test_metrics=record.test_metrics,
                training_time_s=record.training_time_s,
                inference_time_s=record.inference_time_s,
                calibrated=record.score_type == "calibrated",
                limitations=[],
            )
        )

    model_comparison = None
    if records:
        # What the runs recorded, not what is ticked now (FR-007).
        overrides = sorted({override for record in records for override in record.user_overrides})
        latest = max(records, key=lambda record: record.timestamp)
        baselines: list[BaselineResult] = []
        raw_baselines = load_baselines_record(store, session_id).get("baselines", [])
        for raw in raw_baselines:
            if raw.get("name") in {"random_ranking", "prior_rate"}:
                baselines.append(BaselineResult.model_validate(raw))
        model_comparison = ModelComparison(
            session_id=session_id,
            primary_metric=latest.primary_metric,
            k=meta.config.get("k") if meta.config else None,
            models=model_results,
            baselines=baselines,
            selected_model=latest.model_name,
            selection_basis="validation",
        )

    warning_ids = sorted({warning for record in records for warning in record.warnings})
    limitations = [
        "Quality and leakage findings are provided when T-012/T-013 quality "
        "services are available.",
        "Explanations describe model behavior, not causal effects.",
        "Uncalibrated scores are rankings, not real conversion probabilities.",
    ]
    if warning_ids:
        limitations.append("Training warnings: " + ", ".join(warning_ids))

    summary = (
        f"Local report for {inspection.rows} leads with {inspection.columns} columns. "
        f"{len(records)} completed training run(s) are included."
    )
    return ExportReport(
        session_id=session_id,
        generated_at=datetime.now(UTC),
        summary=summary,
        dataset={"rows": inspection.rows, "columns": inspection.columns},
        quality_findings=[],
        user_overrides=overrides,
        model_comparison=model_comparison,
        limitations=limitations,
    )
