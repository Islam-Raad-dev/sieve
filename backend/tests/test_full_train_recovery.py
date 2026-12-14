"""Native merged Full reader and defensive Train recovery, without historical Git fixtures."""

from __future__ import annotations

import json
from unittest.mock import Mock

import pandas as pd
import pytest

from app.core.errors import SessionCorrupted, ValidationFailed
from app.data import split, split_artifacts
from tests.test_eda_saved_train import _persist_run


@pytest.fixture(params=["stratified", "group", "chronological"])
def native_full_run(store, request):
    assert {"calibration", "selection"}.issubset(split_artifacts.SplitArtifact.model_fields)
    return _persist_run(store, (split, split_artifacts, True), request.param)


@pytest.mark.parametrize("index_kind", ["duplicate", "offset"])
def test_native_full_optional_frame_exact_order_and_isolation(
    store, native_full_run, monkeypatch, index_kind
):
    saved = native_full_run
    source = saved.source.copy(deep=True)
    source.index = pd.Index(
        ["same"] * len(source) if index_kind == "duplicate" else range(1000, 1000 + len(source)),
        name="caller_index",
    )
    before = source.copy(deep=True)
    path = store.resolve_in_session(saved.session_id, saved.reference)
    original_artifact = path.read_bytes()

    def forbidden(*args, **kwargs):
        pytest.fail("Recovery must never invoke an outer or inner splitter.")

    monkeypatch.setattr(split, "split_dataset", forbidden)
    monkeypatch.setattr(split, "partition_validation", forbidden)
    recovered = split_artifacts.load_train_rows(
        store, saved.session_id, saved.run_id, source_frame=source
    )
    pd.testing.assert_frame_equal(recovered, before.iloc[saved.artifact.train])
    held_out = (
        saved.artifact.valid
        + saved.artifact.calibration
        + saved.artifact.selection
        + saved.artifact.test
    )
    assert set(recovered.row_id).isdisjoint(saved.source.iloc[held_out].row_id)
    recovered.iloc[0, recovered.columns.get_loc("budget")] = -999.0
    pd.testing.assert_frame_equal(source, before)
    assert path.read_bytes() == original_artifact
    assert store.dataset_path(saved.session_id).read_bytes() == saved.raw


def _damage(artifact, damage):
    if damage == "duplicate_inner":
        artifact.calibration[0] = artifact.calibration[1]
    elif damage == "overlap_train":
        artifact.calibration[0] = artifact.train[0]
    elif damage == "missing_selection":
        artifact.selection = None
    elif damage == "encoded_counts":
        artifact.effective_class_balance["calibration"]["1"] += 1
    elif damage == "group_counts":
        if artifact.effective_group_counts is None:
            artifact.effective_group_counts = {"train": 1}
        else:
            artifact.effective_group_counts["calibration"] += 1
    elif damage == "partition_sizes":
        artifact.effective_partition_sizes["selection"] += 1
    elif damage == "duplicate_counts":
        artifact.effective_duplicate_overlap_counts["calibration_selection"] += 1
    elif damage == "thresholds":
        artifact.full_level_thresholds["min_split_class_count"] = artifact.dataset.rows + 1
    else:
        assert damage == "positive_label"
        artifact.positive_label = "not-an-observed-class"


@pytest.mark.parametrize(
    "damage",
    [
        "duplicate_inner",
        "overlap_train",
        "missing_selection",
        "encoded_counts",
        "group_counts",
        "partition_sizes",
        "duplicate_counts",
        "thresholds",
        "positive_label",
    ],
)
def test_native_full_artifact_corruption_rejected_for_both_paths(store, native_full_run, damage):
    saved = native_full_run
    artifact = saved.artifact.model_copy(deep=True)
    _damage(artifact, damage)
    store.resolve_in_session(saved.session_id, saved.reference).write_text(
        json.dumps(artifact.model_dump(mode="json")), encoding="utf-8"
    )
    for supplied in (None, saved.source):
        with pytest.raises(SessionCorrupted):
            split_artifacts.load_train_rows(
                store, saved.session_id, saved.run_id, source_frame=supplied
            )


@pytest.mark.parametrize(
    "damage", ["overlap_train", "encoded_counts", "group_counts", "thresholds"]
)
def test_optional_frame_runs_full_checks_after_snapshot_load(
    store, native_full_run, monkeypatch, damage
):
    saved = native_full_run
    loader = split_artifacts._load_validated_snapshot

    def load_then_damage(*args):
        artifact, frame = loader(*args)
        _damage(artifact, damage)
        return artifact, frame

    # The initial disk validation succeeds. The copied optional frame must also receive
    # Full membership/diagnostic validation, not just the old outer-only checks.
    monkeypatch.setattr(split_artifacts, "_load_validated_snapshot", load_then_damage)
    with pytest.raises(SessionCorrupted):
        split_artifacts.load_train_rows(
            store, saved.session_id, saved.run_id, source_frame=saved.source
        )


@pytest.mark.parametrize("supplied", [False, True])
def test_native_full_reuses_one_parse_with_complete_validation(
    store, native_full_run, monkeypatch, supplied
):
    saved = native_full_run
    parse = Mock(wraps=split_artifacts.parse_csv)
    full = Mock(wraps=split_artifacts._full_partition_metadata)
    monkeypatch.setattr(split_artifacts, "parse_csv", parse)
    monkeypatch.setattr(split_artifacts, "_full_partition_metadata", full)
    recovered = split_artifacts.load_train_rows(
        store, saved.session_id, saved.run_id, source_frame=saved.source if supplied else None
    )
    pd.testing.assert_frame_equal(recovered, saved.source.iloc[saved.artifact.train])
    parse.assert_called_once()
    assert full.call_count == (2 if supplied else 1)


@pytest.mark.parametrize("damage", ["modified", "reordered"])
def test_native_full_optional_frame_fingerprint_rejection(store, native_full_run, damage):
    saved = native_full_run
    source = saved.source.copy()
    if damage == "modified":
        source.iloc[0, source.columns.get_loc("budget")] = -999.0
    else:
        source = source.iloc[::-1]
    with pytest.raises(ValidationFailed, match="source dataframe fingerprint"):
        split_artifacts.load_train_rows(store, saved.session_id, saved.run_id, source_frame=source)


def test_native_full_caller_edit_after_validation_cannot_change_snapshot(
    store, native_full_run, monkeypatch
):
    saved = native_full_run
    source = saved.source.copy()
    source.index = pd.Index(["duplicate"] * len(source), name="caller_owned")
    expected = source.iloc[saved.artifact.train].copy()
    validator = split_artifacts._validate_against_frame

    def validate_then_edit(artifact, frame):
        checked = validator(artifact, frame)
        if frame.index.name == "caller_owned":
            source.iloc[saved.artifact.train[0], source.columns.get_loc("budget")] = -999.0
        return checked

    monkeypatch.setattr(split_artifacts, "_validate_against_frame", validate_then_edit)
    recovered = split_artifacts.load_train_rows(
        store, saved.session_id, saved.run_id, source_frame=source
    )
    assert source.iloc[saved.artifact.train[0]].budget == -999.0
    pd.testing.assert_frame_equal(recovered, expected)
