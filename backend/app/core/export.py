"""Report export assembled only from local session artifacts (A6, T-034)."""

from __future__ import annotations

from datetime import UTC, datetime

from app.core.session_store import SessionStore
from app.data.inspection import inspect_dataframe
from app.data.upload import parse_csv
from app.ml.compare import compare_models
from app.ml.storage import (
    EVALUATION_FILENAME,
    RUNS_DIRNAME,
    list_run_ids,
    load_experiment_record,
)
from app.schemas.common import Finding
from app.schemas.experiment import ExperimentRecord
from app.schemas.workflow import ExportReport


def build_report(
    store: SessionStore, session_id: str, quality_findings: list[Finding]
) -> ExportReport:
    meta = store.load(session_id)
    data = store.dataset_path(session_id).read_bytes()
    inspection = inspect_dataframe(parse_csv(data), file_size_bytes=len(data))

    overrides = list(meta.config.get("acknowledged_warnings", [])) if meta.config else []
    run_ids = list_run_ids(store, session_id)
    records: list[ExperimentRecord] = []
    for run_id in run_ids:
        record = load_experiment_record(store, session_id, run_id)
        records.append(record)

    model_comparison = None
    evaluation_path = store.resolve_in_session(session_id, RUNS_DIRNAME, EVALUATION_FILENAME)
    if evaluation_path.is_file():
        # What the runs recorded, not what is ticked now (FR-007).
        overrides = sorted({override for record in records for override in record.user_overrides})
        model_comparison = compare_models(store, session_id)

    warning_ids = sorted({warning for record in records for warning in record.warnings})
    limitations = [
        "Explanations describe model behavior, not causal effects.",
        "Uncalibrated scores are rankings, not real conversion probabilities.",
    ]
    if warning_ids:
        limitations.append("Training warnings: " + ", ".join(warning_ids))
    if model_comparison is not None:
        limitations.append(f"Model selection basis: {model_comparison.selection_basis}.")
        if model_comparison.selected_model is not None:
            selected = next(
                (
                    model
                    for model in model_comparison.models
                    if model.model_name == model_comparison.selected_model
                ),
                None,
            )
            if selected is not None:
                for limitation in selected.limitations:
                    if limitation not in limitations:
                        limitations.append(limitation)

    summary = (
        f"Local report for {inspection.rows} leads with {inspection.columns} columns. "
        f"{len(records)} completed training run(s) are included."
    )
    return ExportReport(
        session_id=session_id,
        generated_at=datetime.now(UTC),
        summary=summary,
        dataset={"rows": inspection.rows, "columns": inspection.columns},
        quality_findings=quality_findings,
        user_overrides=overrides,
        model_comparison=model_comparison,
        limitations=limitations,
    )
