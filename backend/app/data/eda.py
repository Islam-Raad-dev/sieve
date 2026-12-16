"""A6 adapter for A2's cohort-bound EDA core (T-017)."""

from __future__ import annotations

import hashlib

import pandas as pd

from app.core.errors import ValidationFailed
from app.core.session_store import SessionStore
from app.data.cohort_manifest import CohortManifest, load_locked_split
from app.data.eda_core import compute_eda
from app.data.eda_types import (
    EdaColumns,
    EdaContext,
    EdaOptions,
    membership_digest,
)
from app.data.split import fingerprint_dataframe
from app.data.split_artifacts import load_split_artifact, load_train_rows
from app.data.split_identity_adapter import LoadedFullCohort, load_full_cohort
from app.data.upload import parse_csv
from app.schemas.workflow import EdaReport, SessionConfigResponse


def run_eda(store: SessionStore, session_id: str) -> EdaReport:
    """Adapt A2 EDA aggregates to the public report contract."""
    meta = store.load(session_id)
    if meta.config is None:
        raise ValidationFailed(
            "EDA requires saved setup and an active training cohort or locked cohort."
        )
    config = SessionConfigResponse.model_validate(meta.config)
    active = meta.active_eda_cohort
    manifest: CohortManifest | None = None
    if meta.cohort_manifest is not None:
        manifest, artifact = load_locked_split(store, session_id, config)
        run_id = manifest.selected_run_id or manifest.split_run_id
        split_ref = f"runs/{run_id}/split.json"
        if not store.resolve_in_session(session_id, split_ref).is_file():
            split_ref = manifest.split_artifact_ref
        if split_ref != f"runs/{run_id}/split.json":
            raise ValidationFailed("The cohort manifest does not reference its saved split.")
    else:
        if not isinstance(active, dict):
            raise ValidationFailed(
                "EDA requires an active training cohort or locked cohort. "
                "Lock the split before EDA."
            )
        run_id = active.get("run_id")
        split_ref = active.get("split_artifact_ref")
        if not isinstance(run_id, str) or not isinstance(split_ref, str):
            raise ValidationFailed("The active training cohort reference is incomplete.")
        if active.get("config_snapshot") != meta.config:
            raise ValidationFailed(
                "The setup changed after training. Lock a new cohort before running EDA."
            )
        artifact = load_split_artifact(store, session_id, run_id)
        if split_ref != f"runs/{run_id}/split.json":
            raise ValidationFailed(
                "The active EDA cohort does not reference a valid split artifact."
            )

    data = store.dataset_path(session_id).read_bytes()
    frame = parse_csv(data)
    loaded: LoadedFullCohort | None = None
    if manifest is not None:
        loaded = load_full_cohort(
            store,
            session_id,
            manifest.split_run_id,
            config,
            semantics_version="conversion-label-v1",
            sufficiency_policy_version="split-sufficiency-v1",
            source_frame=frame,
        )
        train = loaded.train_rows
        context = loaded.context
        negative_label = loaded.identity.target.negative_label
    else:
        train = load_train_rows(store, session_id, run_id, source_frame=frame)
        context = None
        negative_label = None
    target_column = config.target_column
    positive_label = config.positive_label
    if not isinstance(positive_label, str) or not positive_label:
        raise ValidationFailed("EDA requires the saved positive target label.")
    if negative_label is None:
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
        negative_label = negative_labels[0]

    confirmed = config.confirmed_features
    personal = set(config.personal_data_columns)
    excluded = {
        target_column,
        *personal,
        config.group_column,
        config.time_column,
    }
    approved = [
        column
        for column in confirmed
        if isinstance(column, str) and column in frame.columns and column not in excluded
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
    columns = EdaColumns(
        target_column=target_column,
        positive_label=positive_label,
        negative_label=negative_label,
        numeric_columns=numeric,
        categorical_columns=categorical,
        personal_data_columns=tuple(sorted(personal)),
        excluded_columns=tuple(
            column
            for column in excluded
            if isinstance(column, str) and column not in (target_column, None)
        ),
        group_column=config.group_column,
        time_column=config.time_column,
    )
    if loaded is not None:
        identity = loaded.analysis_identity(columns, options, computation_version="eda-core-v1")
        columns, options = identity.columns, identity.options
    else:
        context = EdaContext(
            session_id=session_id,
            cohort="train",
            dataset_sha256=(
                active.get("dataset_sha256")
                if isinstance(active.get("dataset_sha256"), str)
                else hashlib.sha256(data).hexdigest()
            ),
            analyzed_dataframe_sha256=fingerprint_dataframe(train),
            membership_sha256=membership_digest(tuple(artifact.train)),
            source_rows=len(frame),
            original_positions=tuple(artifact.train),
            run_id=run_id,
            split_artifact_ref=split_ref,
        )
    analysis = compute_eda(train, columns, context, options)

    demo_min_cell_count = manifest.demo_min_cell_count if manifest is not None else 5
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
            "sha256": (
                manifest.dataset.sha256 if manifest is not None else active.get("dataset_sha256")
            ),
            "rows": len(frame),
            "columns": len(frame.columns),
        },
        provenance={
            "cohort_source": (
                "active_locked_cohort_manifest"
                if manifest is not None
                else "active_saved_training_cohort"
            ),
            "run_id": run_id,
            "split_artifact_ref": split_ref,
            "cohort_revision": manifest.revision if manifest is not None else None,
            "cohort_manifest_version": manifest.schema_version if manifest is not None else None,
        },
        summary=analysis.role_counts,
        limitations=[
            "Real or unverified uploaded datasets remain suppressed pending privacy approval.",
            "The synthetic demo disclosure policy requires at least "
            f"{demo_min_cell_count} observations per cell.",
            "This report uses only the persisted training cohort split.",
        ],
    )
