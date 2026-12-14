"""Persist and recover T-016 splits alongside existing per-run artifacts.

The reference is ``runs/<run_id>/split.json``: callers associate it using the existing
run ID, without adding fields to A3's ExperimentRecord or RunMetadata schemas. Wiring
the production training job remains with A3. All positions refer to parsed CSV rows,
not file line numbers (CSV records may contain newlines) or DataFrame index labels.
"""

from __future__ import annotations

import hashlib
from itertools import combinations
from numbers import Number
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.core.errors import SessionCorrupted, ValidationFailed
from app.core.session_store import SessionStore, atomic_write_json
from app.data.split import (
    EFFECTIVE_PARTITIONS,
    PARTITIONS,
    SplitRatios,
    _full_partition_metadata,
    duplicate_overlap_counts,
    fingerprint_dataframe,
)
from app.data.upload import parse_csv
from app.ml.storage import RUNS_DIRNAME, validate_run_id
from app.schemas.experiment import DatasetFingerprint

SPLIT_FILENAME = "split.json"
FULL_ARTIFACT_FIELDS = (
    "calibration",
    "selection",
    "positive_label",
    "full_level_thresholds",
    "effective_partition_sizes",
    "effective_class_balance",
    "effective_group_counts",
    "effective_duplicate_overlap_counts",
)


class SplitArtifact(BaseModel):
    """V2 binds source-frame provenance; v1 remains inspectable but cannot recover rows.

    Both versions retain the raw CSV fingerprint. Source-frame hashing uses the canonical
    sieve-frame-v1 format in app.data.split. Outer counts retain raw labels. Optional Full
    counts encode the configured positive class as 1 and the other class as 0 for A3.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[1, 2] = 2
    algorithm_version: Literal["t016-v1"] = "t016-v1"
    row_reference: Literal["zero_based_position"] = "zero_based_position"
    run_id: str
    dataset: DatasetFingerprint
    source_dataframe_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    target_column: str
    split_strategy: Literal["stratified", "group", "chronological"]
    seed: int = Field(ge=0, lt=2**32)
    group_column: str | None
    time_column: str | None
    requested_ratios: dict[str, float]
    train: list[int]
    valid: list[int]
    test: list[int]
    excluded_positions: list[int]
    partition_sizes: dict[str, int]
    split_class_balance: dict[str, dict[str, int]]
    duplicate_overlap_counts: dict[str, int]
    # Additive v2 extension. Historical v2 files omit all of these fields.
    calibration: list[int] | None = None
    selection: list[int] | None = None
    positive_label: str | None = Field(default=None, min_length=1)
    full_level_thresholds: dict[str, int] | None = None
    effective_partition_sizes: dict[str, int] | None = None
    effective_class_balance: dict[str, dict[str, int]] | None = None
    effective_group_counts: dict[str, int] | None = None
    effective_duplicate_overlap_counts: dict[str, int] | None = None

    @model_validator(mode="after")
    def validate_full_fields(self) -> SplitArtifact:
        if (self.calibration is None) != (self.selection is None):
            raise ValueError("Calibration and selection membership must be present together.")
        if self.calibration is None:
            if any(getattr(self, name) is not None for name in FULL_ARTIFACT_FIELDS[2:]):
                raise ValueError("Full Level metadata requires both inner memberships.")
        elif self.schema_version != 2 or any(
            getattr(self, name) is None
            for name in (
                "positive_label",
                "full_level_thresholds",
                "effective_partition_sizes",
                "effective_class_balance",
                "effective_duplicate_overlap_counts",
            )
        ):
            raise ValueError("Full Level artifacts require schema v2 and complete metadata.")
        return self


def _fingerprint(data: bytes, frame: pd.DataFrame) -> DatasetFingerprint:
    return DatasetFingerprint(
        sha256=hashlib.sha256(data).hexdigest(), rows=len(frame), columns=len(frame.columns)
    )


def _path(store: SessionStore, session_id: str, run_id: str) -> Path:
    validate_run_id(run_id)
    store.load(session_id)
    return store.resolve_in_session(session_id, RUNS_DIRNAME, run_id, SPLIT_FILENAME)


def _validate_dataset_bytes(artifact: SplitArtifact, data: bytes) -> None:
    # Check bytes before parsing, so even invalid replacement CSV gets the mismatch error.
    if artifact.dataset.sha256 != hashlib.sha256(data).hexdigest():
        raise ValidationFailed("The dataset fingerprint does not match the saved split artifact.")


def _validate_against_dataset(artifact: SplitArtifact, data: bytes) -> pd.DataFrame:
    _validate_dataset_bytes(artifact, data)
    return _validate_against_frame(artifact, parse_csv(data))


def _validate_against_frame(artifact: SplitArtifact, frame: pd.DataFrame) -> pd.DataFrame:
    """Share source-frame and membership checks with callers retaining original index labels."""
    if frame.shape != (artifact.dataset.rows, artifact.dataset.columns):
        raise SessionCorrupted("The saved split dataset dimensions are invalid.")
    if artifact.schema_version == 2 and artifact.source_dataframe_sha256 is None:
        raise SessionCorrupted("The split artifact is missing its source dataframe fingerprint.")
    if (
        artifact.source_dataframe_sha256 is not None
        and artifact.source_dataframe_sha256 != fingerprint_dataframe(frame)
    ):
        raise ValidationFailed(
            "The source dataframe fingerprint does not match the saved split artifact."
        )
    try:
        SplitRatios(**artifact.requested_ratios)
    except (ValidationFailed, TypeError) as exc:
        raise SessionCorrupted("The saved split configuration is invalid.") from exc
    columns = (artifact.target_column, artifact.group_column, artifact.time_column)
    if any(column is not None and column not in frame.columns for column in columns):
        raise SessionCorrupted("The saved split references missing dataset columns.")
    if artifact.group_column is not None and artifact.time_column is not None:
        raise SessionCorrupted("The saved split selects both group and time columns.")
    strategy = (
        "chronological"
        if artifact.time_column is not None
        else "group"
        if artifact.group_column is not None
        else "stratified"
    )
    if artifact.split_strategy != strategy or artifact.target_column in columns[1:]:
        raise SessionCorrupted("The saved split strategy is invalid.")
    partitions = {name: getattr(artifact, name) for name in PARTITIONS}
    target = frame[artifact.target_column]
    eligible = set(i for i, present in enumerate(target.notna()) if present)
    combined = [i for rows in partitions.values() for i in rows]
    if (
        len(combined) != len(set(combined))
        or set(combined) != eligible
        or artifact.excluded_positions != [i for i in range(len(frame)) if i not in eligible]
        or any(not rows for rows in partitions.values())
    ):
        raise SessionCorrupted("The saved split row positions are invalid.")
    sizes = {name: len(rows) for name, rows in partitions.items()}
    balance = {
        name: {str(label): int(count) for label, count in target.iloc[rows].value_counts().items()}
        for name, rows in partitions.items()
    }
    overlap = duplicate_overlap_counts(frame, partitions)
    if (
        sizes != artifact.partition_sizes
        or balance != artifact.split_class_balance
        or any(target.iloc[rows].nunique() != 2 for rows in partitions.values())
        or overlap != artifact.duplicate_overlap_counts
        or any(overlap.values())
    ):
        raise SessionCorrupted("The saved split diagnostics are invalid.")
    if artifact.group_column is not None:
        groups = frame[artifact.group_column]
        values = [set(groups.iloc[rows]) for rows in partitions.values()]
        if (
            groups.iloc[combined].isna().any()
            or groups.iloc[combined].astype(str).str.strip().eq("").any()
            or any(left & right for left, right in combinations(values, 2))
        ):
            raise SessionCorrupted("The saved split does not isolate groups.")
    if artifact.time_column is not None:
        raw = frame[artifact.time_column]
        times = pd.to_datetime(raw, errors="coerce", utc=True, format="mixed")
        values = [times.iloc[rows] for rows in partitions.values()]
        if (
            pd.api.types.is_numeric_dtype(raw)
            or raw.iloc[combined].map(lambda value: isinstance(value, Number)).any()
            or times.iloc[combined].isna().any()
            or any(not value.is_monotonic_increasing for value in values)
            or values[0].max() >= values[1].min()
            or values[1].max() >= values[2].min()
        ):
            raise SessionCorrupted("The saved split does not preserve chronological ordering.")
    if artifact.calibration is not None:
        try:
            expected = _full_partition_metadata(frame, artifact.model_dump())
        except (ValidationFailed, KeyError, TypeError, ValueError) as exc:
            raise SessionCorrupted("The saved Full Level split is invalid.") from exc
        if any(getattr(artifact, name) != value for name, value in expected.items()):
            raise SessionCorrupted("The saved Full Level split diagnostics are invalid.")
    # Stored positions are authoritative: never re-run a library's random splitter on load.
    return frame


def save_split_artifact(
    store: SessionStore, session_id: str, run_id: str, result: dict[str, Any]
) -> str:
    """Save a verified split atomically; return its session-relative reference.

    The split must carry the fingerprint calculated from its original dataframe at split
    creation. Verify it against the parsed session CSV before saving anything. New saves
    require v2 provenance; legacy results are never backfilled with a save-time fingerprint.
    An identical existing artifact may be reused; a different artifact is never overwritten.
    Failed writes remove only empty directories created by this call. Existing directories
    and artifacts are preserved, and cleanup never replaces the original write exception.
    """
    path = _path(store, session_id, run_id)
    data = store.dataset_path(session_id).read_bytes()
    frame = parse_csv(data)
    if result.get("source_dataframe_sha256") != fingerprint_dataframe(frame):
        raise ValidationFailed(
            "The split source dataframe fingerprint does not match the session dataset. "
            "Create a new split from the original session dataframe."
        )
    try:
        artifact = SplitArtifact(run_id=run_id, dataset=_fingerprint(data, frame), **result)
    except (ValidationError, TypeError) as exc:
        raise ValidationFailed("The split result is invalid and cannot be saved.") from exc
    if artifact.schema_version != 2:
        raise ValidationFailed("New split artifacts require schema version 2 source provenance.")
    _validate_against_dataset(artifact, data)
    if path.exists():
        if load_split_artifact(store, session_id, run_id) != artifact:
            raise ValidationFailed("A different split artifact already exists for this run.")
    else:
        payload = artifact.model_dump(mode="json")
        if artifact.calibration is None:
            # Preserve the historical outer-only JSON shape, including required null
            # group/time fields. Do not write unused additive fields into legacy-shaped files.
            for name in FULL_ARTIFACT_FIELDS:
                payload.pop(name)
        created_directories: list[Path] = []
        try:
            # Claim creation explicitly rather than inferring ownership from exists().
            # In particular, an already existing empty run directory is not ours to remove.
            for directory in (path.parent.parent, path.parent):
                try:
                    directory.mkdir()
                except FileExistsError:
                    if not directory.is_dir():
                        raise
                else:
                    created_directories.append(directory)
            atomic_write_json(path, payload)
        except BaseException:
            for directory in reversed(created_directories):
                try:
                    # Non-recursive: preserve any artifact another writer has published.
                    directory.rmdir()
                except OSError:
                    pass
            raise
    return f"{RUNS_DIRNAME}/{run_id}/{SPLIT_FILENAME}"


def _load_validated_snapshot(
    store: SessionStore, session_id: str, run_id: str
) -> tuple[SplitArtifact, pd.DataFrame]:
    """Keep the parsed, fully validated source snapshot with its matching artifact.

    Private to this module; no cache or caller-owned frame is retained. Consumers that
    recover rows can reuse this frame instead of parsing and validating the CSV again.
    """
    path = _path(store, session_id, run_id)
    try:
        artifact = SplitArtifact.model_validate_json(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise SessionCorrupted("This split artifact is missing or damaged.") from exc
    if artifact.run_id != run_id:
        raise SessionCorrupted("The split artifact does not belong to the requested run.")
    frame = _validate_against_dataset(artifact, store.dataset_path(session_id).read_bytes())
    return artifact, frame


def load_split_artifact(store: SessionStore, session_id: str, run_id: str) -> SplitArtifact:
    """Load a split and verify schema, original dataset bytes, and exact row membership."""
    artifact, _ = _load_validated_snapshot(store, session_id, run_id)
    return artifact


def load_validation_rows(store: SessionStore, session_id: str, run_id: str) -> pd.DataFrame:
    """Recover A4's exact original validation rows, in training order, including all columns."""
    artifact = load_split_artifact(store, session_id, run_id)
    if artifact.schema_version != 2 or artifact.source_dataframe_sha256 is None:
        raise ValidationFailed(
            "This legacy split artifact has no verified source dataframe fingerprint. "
            "Validation rows cannot be recovered safely; recreate the split through training."
        )
    # Validate and select from the same bytes to avoid a change between check and selection.
    frame = _validate_against_dataset(artifact, store.dataset_path(session_id).read_bytes())
    return frame.iloc[artifact.valid].copy()


def load_train_rows(
    store: SessionStore,
    session_id: str,
    run_id: str,
    *,
    source_frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Recover the exact saved Train rows as an isolated copy, in saved positional order.

    The existing loader verifies the session path, run ID, original CSV bytes, source
    fingerprint and partition diagnostics. Reuse its validated dataset snapshot, then
    recheck saved bytes before selection without parsing again. An optional frame is copied
    before the same frame/membership validation, so subsequent caller edits cannot change checked
    rows. Its index labels are preserved and never identify membership. Index labels are
    deliberately excluded from the source fingerprint.

    Returns all original columns, without filtering, fitting or running a splitter.
    Historical v1 artifacts cannot recover rows. This verifies saved-run provenance,
    not that the run is the session's active pre-training cohort: current configuration,
    positive-label metadata coherence and cohort locking remain the caller's responsibility.
    """
    artifact, frame = _load_validated_snapshot(store, session_id, run_id)
    """Recover the exact saved train rows without rerunning or regenerating a split."""
    artifact = load_split_artifact(store, session_id, run_id)
    if artifact.schema_version != 2 or artifact.source_dataframe_sha256 is None:
        raise ValidationFailed(
            "This legacy split artifact has no verified source dataframe provenance. "
            "Train rows cannot be recovered safely."
        )
    if source_frame is not None:
        if not isinstance(source_frame, pd.DataFrame):
            raise ValidationFailed("Train recovery requires an original parsed source dataframe.")
        frame = _validate_against_frame(artifact, source_frame.copy(deep=True))
    # Detect persisted-source edits during validation without rebuilding the parsed frame.
    # Selection below uses only the checked local snapshot, never a newly read dataframe.
    _validate_dataset_bytes(artifact, store.dataset_path(session_id).read_bytes())
    return frame.iloc[artifact.train].copy()
    frame = (
        source_frame.copy(deep=True)
        if source_frame is not None
        else _validate_against_dataset(artifact, store.dataset_path(session_id).read_bytes())
    )
    if source_frame is not None:
        if frame.shape != (artifact.dataset.rows, artifact.dataset.columns):
            raise SessionCorrupted("The saved split dataset dimensions are invalid.")
        if fingerprint_dataframe(frame) != artifact.source_dataframe_sha256:
            raise ValidationFailed(
                "The source dataframe fingerprint does not match the saved split artifact."
            )
    data = store.dataset_path(session_id).read_bytes()
    if hashlib.sha256(data).hexdigest() != artifact.dataset.sha256:
        raise ValidationFailed("The dataset fingerprint does not match the saved split artifact.")
    return frame.iloc[artifact.train].copy()


def load_effective_rows(
    store: SessionStore, session_id: str, run_id: str
) -> dict[str, pd.DataFrame]:
    """Recover saved train/calibration/selection/test rows without running any splitter.

    Historical outer-only artifacts remain usable for SHAP via load_validation_rows.
    Their absent inner memberships cannot safely be inferred; Full recovery fails closed.
    """
    artifact = load_split_artifact(store, session_id, run_id)
    if artifact.schema_version != 2 or artifact.calibration is None:
        raise ValidationFailed(
            "This historical split has no saved calibration/selection membership. "
            "Create a new Full Level run; saved inner membership is never regenerated."
        )
    frame = _validate_against_dataset(artifact, store.dataset_path(session_id).read_bytes())
    return {name: frame.iloc[getattr(artifact, name)].copy() for name in EFFECTIVE_PARTITIONS}
