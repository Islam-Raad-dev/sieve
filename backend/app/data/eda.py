"""A6 adapter for A2's cohort-bound EDA core (T-017)."""

from __future__ import annotations

import hashlib

import pandas as pd

from app.core.errors import ValidationFailed
from app.core.session_store import SessionStore
from app.data.eda_core import compute_eda
from app.data.eda_types import (
    EdaColumns,
    EdaContext,
    EdaOptions,
    membership_digest,
)
from app.data.split import fingerprint_dataframe
from app.data.split_artifacts import load_split_artifact, load_train_rows
from app.data.upload import parse_csv
from app.schemas.workflow import EdaReport


def run_eda(store: SessionStore, session_id: str) -> EdaReport:
    """Adapt A2 EDA aggregates to the public report contract."""
    meta = store.load(session_id)
    if meta.config is None:
        raise ValidationFailed("EDA requires saved setup and an active training cohort.")
    active = meta.active_eda_cohort
    if not isinstance(active, dict):
        raise ValidationFailed("EDA requires an active training cohort. Train the models first.")

    run_id = active.get("run_id")
    split_ref = active.get("split_artifact_ref")
    config_snapshot = active.get("config_snapshot")
    if not isinstance(run_id, str) or not isinstance(split_ref, str):
        raise ValidationFailed("The active training cohort reference is incomplete.")
    if config_snapshot != meta.config:
        raise ValidationFailed(
            "The setup changed after training. Train the models again before running EDA."
        )

    artifact = load_split_artifact(store, session_id, run_id)
    if split_ref != f"runs/{run_id}/split.json":
        raise ValidationFailed("The active EDA cohort does not reference a valid split artifact.")

    data = store.dataset_path(session_id).read_bytes()
    frame = parse_csv(data)
    train = load_train_rows(store, session_id, run_id, source_frame=frame)
    target_column = meta.config["target_column"]
    positive_label = meta.config.get("positive_label")
    if not isinstance(positive_label, str) or not positive_label:
        raise ValidationFailed("EDA requires the saved positive target label.")
    negative_labels = sorted(
        {
            str(value)
            for value in frame[target_column].dropna().unique()
            if str(value) != positive_label
        },
        key=str,
    )
    if len(negative_labels) != 1:
        raise ValidationFailed("EDA requires exactly two target labels.")

    confirmed = meta.config.get("confirmed_features") or []
    personal = set(meta.config.get("personal_data_columns") or [])
    excluded = {
        target_column,
        *personal,
        meta.config.get("group_column"),
        meta.config.get("time_column"),
    }
    approved = [
        column
        for column in confirmed
        if isinstance(column, str)
        and column in frame.columns
        and column not in excluded
    ]
    numeric = tuple(column for column in approved if pd.api.types.is_numeric_dtype(frame[column]))
    categorical = tuple(column for column in approved if column not in numeric)

    options = EdaOptions(
        histogram_bins=8,
        top_categories=20,
        max_rows=max(len(frame), 1),
        max_features=max(len(approved), 1),
        max_input_cells=max(len(train) * len(train.columns), len(frame) * len(frame.columns), 1),
        max_categories=20,
        max_correlation_pairs=100,
        max_charts=50,
        max_output_bytes=500_000,
        max_label_chars=64,
        disclosure=None,
    )
    context = EdaContext(
        session_id=session_id,
        cohort="train",
        dataset_sha256=active.get("dataset_sha256")
        if isinstance(active.get("dataset_sha256"), str)
        else hashlib.sha256(data).hexdigest(),
        analyzed_dataframe_sha256=fingerprint_dataframe(train),
        membership_sha256=membership_digest(tuple(artifact.train)),
        source_rows=len(frame),
        original_positions=tuple(artifact.train),
        run_id=run_id,
        split_artifact_ref=split_ref,
    )
    analysis = compute_eda(
        train,
        EdaColumns(
            target_column=target_column,
            positive_label=positive_label,
            negative_label=negative_labels[0],
            numeric_columns=numeric,
            categorical_columns=categorical,
            personal_data_columns=tuple(sorted(personal)),
            excluded_columns=tuple(
                column
                for column in excluded
                if isinstance(column, str) and column not in (target_column, None)
            ),
            group_column=meta.config.get("group_column"),
            time_column=meta.config.get("time_column"),
        ),
        context,
        options,
    )

    return EdaReport(
        session_id=session_id,
        analysis_status="suppressed",
        conversion_rate=analysis.conversion_rate,
        target_distribution=analysis.target_distribution,
        charts=[],
        insights=list(analysis.insights),
        analyzed_cohort={
            "rows": len(train),
            "source_rows": len(frame),
            "approved_features": approved,
            "positive_label": positive_label,
        },
        dataset_fingerprint={
            "sha256": active.get("dataset_sha256"),
            "rows": len(frame),
            "columns": len(frame.columns),
        },
        provenance={
            "cohort_source": "active_saved_training_cohort",
            "run_id": run_id,
            "split_artifact_ref": split_ref,
        },
        summary=analysis.role_counts,
        limitations=[
            "EDA aggregates require an approved disclosure policy before chart data is released.",
            "This report uses only the saved training cohort.",
        ],
    )
