"""Saved-run Train recovery; no pre-training authority or new artifact format is implied."""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from app.core.errors import InvalidSessionId, SessionCorrupted, SessionNotFound, ValidationFailed
from app.data import split_artifacts
from app.data.split import split_dataset
from app.data.split_artifacts import load_split_artifact, load_train_rows, save_split_artifact
from app.data.upload import parse_csv

RUN_ID = "run_lr_train_recovery"
STRATEGIES = ({}, {"group_column": "account_id"}, {"time_column": "when"})
PR25_SHA = "61dda583455cf375c6e01735f09dfd525c081053"


def _save(store, **options):
    frame = pd.DataFrame(
        {
            "row_id": range(100),
            "account_id": [f"g{i // 10}" for i in range(100)],
            "when": pd.date_range("2025-01-01", periods=100, tz="UTC").astype(str),
            "converted": pd.Series([i % 2 for i in range(100)], dtype="Int64"),
            "signal": [i * 0.25 for i in range(100)],
        }
    )
    frame.loc[[1, 4, 9], "converted"] = pd.NA
    raw = frame.to_csv(index=False).encode()
    session = store.create(raw)
    source = parse_csv(raw)
    result = split_dataset(source, "converted", seed=42, **options)
    reference = save_split_artifact(store, session.session_id, RUN_ID, result)
    return SimpleNamespace(
        session_id=session.session_id,
        source=source,
        raw=raw,
        path=store.resolve_in_session(session.session_id, reference),
        artifact=load_split_artifact(store, session.session_id, RUN_ID),
    )


@pytest.fixture
def saved(store):
    return _save(store)


@pytest.mark.parametrize("options", STRATEGIES)
def test_exact_saved_train_membership_and_order(store, options):
    saved = _save(store, **options)
    rows = load_train_rows(store, saved.session_id, RUN_ID)
    pd.testing.assert_frame_equal(rows, saved.source.iloc[saved.artifact.train])
    assert rows.row_id.tolist() == saved.artifact.train
    assert set(rows.row_id).isdisjoint(
        saved.artifact.valid + saved.artifact.test + saved.artifact.excluded_positions
    )


def test_saved_order_is_not_sorted_or_regenerated(store, saved):
    payload = json.loads(saved.path.read_bytes())
    payload["train"] = list(reversed(payload["train"]))
    saved.path.write_text(json.dumps(payload), encoding="utf8")
    artifact = load_split_artifact(store, saved.session_id, RUN_ID)
    assert artifact.train != sorted(artifact.train)
    rows = load_train_rows(store, saved.session_id, RUN_ID)
    assert rows.row_id.tolist() == payload["train"]


@pytest.mark.parametrize("index_kind", ["offset", "reversed", "duplicates"])
def test_source_index_labels_are_preserved_but_never_used_for_membership(store, saved, index_kind):
    source = saved.source.copy()
    labels = {
        "offset": list(range(1000, 1100)),
        "reversed": list(reversed(range(100))),
        "duplicates": ["same-label"] * 100,
    }[index_kind]
    source.index = pd.Index(labels, name="original_index")
    before = source.copy(deep=True)
    rows = load_train_rows(store, saved.session_id, RUN_ID, source_frame=source)
    pd.testing.assert_frame_equal(rows, before.iloc[saved.artifact.train])
    assert rows.row_id.tolist() == saved.artifact.train
    if index_kind == "reversed":
        assert rows.row_id.tolist() != source.loc[saved.artifact.train].row_id.tolist()
    rows.iloc[0, rows.columns.get_loc("signal")] = -999.0
    pd.testing.assert_frame_equal(source, before)
    pd.testing.assert_frame_equal(
        load_train_rows(store, saved.session_id, RUN_ID, source_frame=source),
        before.iloc[saved.artifact.train],
    )


def test_default_recovery_is_an_isolated_copy_and_does_not_write(store, saved):
    original_artifact = saved.path.read_bytes()
    rows = load_train_rows(store, saved.session_id, RUN_ID)
    rows.iloc[0, rows.columns.get_loc("signal")] = -999.0
    pd.testing.assert_frame_equal(
        load_train_rows(store, saved.session_id, RUN_ID), saved.source.iloc[saved.artifact.train]
    )
    assert saved.path.read_bytes() == original_artifact
    assert store.dataset_path(saved.session_id).read_bytes() == saved.raw


@pytest.mark.parametrize("supplied_frame", [False, True])
def test_train_reuses_one_parsed_validated_snapshot(store, saved, monkeypatch, supplied_frame):
    # Wrap the real boundaries after fixture creation: count work without replacing validation.
    tracked = {}
    for name in ("parse_csv", "_validate_against_dataset", "_validate_against_frame"):
        tracked[name] = Mock(wraps=getattr(split_artifacts, name))
        monkeypatch.setattr(split_artifacts, name, tracked[name])
    byte_check = Mock(wraps=split_artifacts._validate_dataset_bytes)
    monkeypatch.setattr(split_artifacts, "_validate_dataset_bytes", byte_check)
    rows = load_train_rows(
        store, saved.session_id, RUN_ID, source_frame=saved.source if supplied_frame else None
    )
    pd.testing.assert_frame_equal(rows, saved.source.iloc[saved.artifact.train])
    assert tracked["parse_csv"].call_count == 1
    assert tracked["_validate_against_dataset"].call_count == 1
    assert tracked["_validate_against_frame"].call_count == (2 if supplied_frame else 1)
    assert byte_check.call_count == 2  # Original bytes plus the defensive pre-selection recheck.


def test_public_artifact_loader_preserves_return_contract_and_single_parse(
    store, saved, monkeypatch
):
    parse = Mock(wraps=split_artifacts.parse_csv)
    monkeypatch.setattr(split_artifacts, "parse_csv", parse)
    artifact = load_split_artifact(store, saved.session_id, RUN_ID)
    assert isinstance(artifact, split_artifacts.SplitArtifact)
    assert artifact == saved.artifact
    parse.assert_called_once()


@pytest.mark.parametrize(
    "damage",
    [
        "duplicate",
        "negative",
        "out_of_range",
        "bool",
        "float",
        "string",
        "valid",
        "test",
        "excluded",
        "empty",
    ],
)
def test_invalid_membership_is_rejected_by_existing_loader_before_selection(store, saved, damage):
    payload = json.loads(saved.path.read_bytes())
    replacements = {
        "duplicate": payload["train"][1],
        "negative": -1,
        "out_of_range": len(saved.source),
        "bool": True,
        "float": 1.0,
        "string": "1",
        "valid": payload["valid"][0],
        "test": payload["test"][0],
        "excluded": payload["excluded_positions"][0],
    }
    if damage == "empty":
        payload["train"] = []
    else:
        payload["train"][0] = replacements[damage]
    saved.path.write_text(json.dumps(payload), encoding="utf8")
    with pytest.raises(SessionCorrupted):
        load_split_artifact(store, saved.session_id, RUN_ID)
    with pytest.raises(SessionCorrupted):
        load_train_rows(store, saved.session_id, RUN_ID, source_frame=saved.source)


def _changed(source, damage):
    frame = source.copy()
    if damage == "values":
        frame.loc[0, "signal"] = -999.0
    elif damage == "reordered":
        frame = frame.iloc[::-1]
    elif damage == "missing":
        frame = frame.iloc[:-1]
    elif damage == "additional":
        frame = pd.concat([frame, frame.iloc[-1:]], ignore_index=True)
    elif damage == "columns":
        frame = frame[frame.columns[::-1]]
    elif damage == "dtype":
        frame["signal"] = frame.signal.astype("float32")
    return frame


@pytest.mark.parametrize("damage", ["values", "reordered", "missing", "additional", "whitespace"])
@pytest.mark.parametrize("supplied_frame", [False, True])
def test_changed_session_bytes_rejected_even_with_original_frame(
    store, saved, damage, supplied_frame
):
    changed = (
        saved.raw + b"\n"
        if damage == "whitespace"
        else _changed(saved.source, damage).to_csv(index=False).encode()
    )
    store.dataset_path(saved.session_id).write_bytes(changed)
    with pytest.raises(ValidationFailed, match="dataset fingerprint"):
        load_train_rows(
            store, saved.session_id, RUN_ID, source_frame=saved.source if supplied_frame else None
        )


@pytest.mark.parametrize(
    "damage", ["values", "reordered", "missing", "additional", "columns", "dtype"]
)
def test_supplied_frame_uses_the_same_source_validator(store, saved, damage):
    changed = _changed(saved.source, damage)
    before = changed.copy(deep=True)
    error = SessionCorrupted if damage in {"missing", "additional"} else ValidationFailed
    with pytest.raises(error, match="dimensions|fingerprint"):
        load_train_rows(store, saved.session_id, RUN_ID, source_frame=changed)
    pd.testing.assert_frame_equal(changed, before)


@pytest.mark.parametrize("supplied_frame", [False, True])
def test_dataset_rechecked_after_snapshot_load(store, saved, monkeypatch, supplied_frame):
    # Hook the new private boundary, preserving the original after-load mutation scenario.
    original_loader = split_artifacts._load_validated_snapshot

    def load_then_change(*args):
        snapshot = original_loader(*args)
        store.dataset_path(saved.session_id).write_bytes(saved.raw + b"\n")
        return snapshot

    monkeypatch.setattr(split_artifacts, "_load_validated_snapshot", load_then_change)
    with pytest.raises(ValidationFailed, match="dataset fingerprint"):
        load_train_rows(
            store, saved.session_id, RUN_ID, source_frame=saved.source if supplied_frame else None
        )


def test_dataset_rechecked_after_optional_frame_validation(store, saved, monkeypatch):
    source = saved.source.copy()
    source.index.name = "caller_owned"
    validator = split_artifacts._validate_against_frame

    def validate_then_change(artifact, frame):
        checked = validator(artifact, frame)
        if frame.index.name == "caller_owned":
            store.dataset_path(saved.session_id).write_bytes(saved.raw + b"\n")
        return checked

    monkeypatch.setattr(split_artifacts, "_validate_against_frame", validate_then_change)
    with pytest.raises(ValidationFailed, match="dataset fingerprint"):
        load_train_rows(store, saved.session_id, RUN_ID, source_frame=source)


@pytest.mark.parametrize(
    "damage", ["missing", "json", "run_id", "missing_fingerprint", "wrong_fingerprint"]
)
def test_missing_corrupt_or_mismatched_artifact_is_rejected(store, saved, damage):
    payload = json.loads(saved.path.read_bytes())
    if damage == "missing":
        saved.path.unlink()
    elif damage == "json":
        saved.path.write_text("{", encoding="utf8")
    else:
        if damage == "run_id":
            payload["run_id"] = "run_lr_other"
        elif damage == "missing_fingerprint":
            del payload["source_dataframe_sha256"]
        else:
            payload["source_dataframe_sha256"] = "0" * 64
        saved.path.write_text(json.dumps(payload), encoding="utf8")
    error = ValidationFailed if damage == "wrong_fingerprint" else SessionCorrupted
    with pytest.raises(error):
        load_train_rows(store, saved.session_id, RUN_ID)


def test_wrong_session_and_run_references_fail(store, saved):
    other = store.create(b"different\n1\n")
    with pytest.raises(SessionCorrupted):
        load_train_rows(store, other.session_id, RUN_ID)
    with pytest.raises(SessionCorrupted):
        load_train_rows(store, saved.session_id, "run_lr_other")
    with pytest.raises(SessionNotFound):
        load_train_rows(store, "0" * 32, RUN_ID)
    with pytest.raises(InvalidSessionId):
        load_train_rows(store, "../escape", RUN_ID)
    with pytest.raises(ValidationFailed):
        load_train_rows(store, saved.session_id, "../escape")
    copied = store.resolve_in_session(other.session_id, "runs", RUN_ID, "split.json")
    copied.parent.mkdir(parents=True)
    copied.write_bytes(saved.path.read_bytes())
    with pytest.raises(ValidationFailed, match="dataset fingerprint"):
        load_train_rows(store, other.session_id, RUN_ID)


def test_v1_remains_inspectable_but_train_recovery_never_backfills_provenance(store, saved):
    payload = json.loads(saved.path.read_bytes())
    payload["schema_version"] = 1
    del payload["source_dataframe_sha256"]
    saved.path.write_text(json.dumps(payload), encoding="utf8")
    original = saved.path.read_bytes()
    assert load_split_artifact(store, saved.session_id, RUN_ID).schema_version == 1
    with pytest.raises(ValidationFailed, match="legacy"):
        load_train_rows(store, saved.session_id, RUN_ID)
    assert saved.path.read_bytes() == original


def test_recovery_never_calls_a_splitter(store, saved, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Recovery must not create or reconstruct split membership.")

    monkeypatch.setattr("app.data.split.split_dataset", forbidden)
    monkeypatch.setattr("app.data.split_prepared.prepare_split", forbidden)
    monkeypatch.setattr("app.data.split_prepared.prepare_run_split", forbidden)
    monkeypatch.setattr("app.ml.contracts.temporary_prepare_split", forbidden)
    monkeypatch.setattr("app.ml.contracts.temporary_partition_validation_split", forbidden)
    monkeypatch.setattr("app.data.split.train_test_split", forbidden)
    monkeypatch.setattr("app.data.split.GroupShuffleSplit", forbidden)
    pd.testing.assert_frame_equal(
        load_train_rows(store, saved.session_id, RUN_ID), saved.source.iloc[saved.artifact.train]
    )


@pytest.fixture
def pr25_reader(monkeypatch):
    """Compatibility-only harness; inspect available PR #25 Git objects without merging.

    The production branch still rejects Full fields until its supported reader is adopted.
    Attach the new private loading/byte helpers and default recovery function to PR #25's
    existing reader, preserving its complete _validate_against_dataset implementation.
    Its missing _validate_against_frame means source_frame is not supported by this harness.
    This is not A3/A4 production adoption verification.
    """
    import app.data

    sources = {}
    for suffix in ("split", "split_artifacts"):
        result = subprocess.run(
            ["git", "show", f"{PR25_SHA}:backend/app/data/{suffix}.py"],
            cwd=Path(__file__).parents[2],
            capture_output=True,
            text=True,
            encoding="utf8",
            check=False,
        )
        if result.returncode:
            pytest.skip(f"PR #25 compatibility needs locally available Git object {PR25_SHA}.")
        sources[suffix] = result.stdout
    for suffix, source in sources.items():
        name = f"app.data.{suffix}"
        module = types.ModuleType(name)
        module.__file__ = f"git:{PR25_SHA}/{suffix}.py"
        monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setattr(app.data, suffix, module)
        exec(compile(source, module.__file__, "exec"), module.__dict__)
    reader = sys.modules["app.data.split_artifacts"]
    for function in (
        split_artifacts._validate_dataset_bytes,
        split_artifacts._load_validated_snapshot,
        load_train_rows,
    ):
        exec(compile(inspect.getsource(function), __file__, "exec"), reader.__dict__)
    return sys.modules["app.data.split"], reader


@pytest.fixture
def full_reader(request):
    """After Full adoption these cases run natively and cannot skip for missing Git history."""
    fields = split_artifacts.SplitArtifact.model_fields
    if "calibration" in fields or "selection" in fields:
        assert {"calibration", "selection"}.issubset(fields)
        import app.data.split

        return app.data.split, split_artifacts
    return request.getfixturevalue("pr25_reader")


@pytest.mark.parametrize("options", STRATEGIES)
def test_default_train_recovery_with_available_full_reader(
    store, full_reader, options, monkeypatch
):
    split, reader = full_reader
    raw = (
        pd.DataFrame(
            {
                "row_id": range(800),
                "account_id": [f"g{i // 16}" for i in range(800)],
                "when": pd.date_range("2025-01-01", periods=800, tz="UTC").astype(str),
                "converted": [i % 2 for i in range(800)],
            }
        )
        .to_csv(index=False)
        .encode()
    )
    source = parse_csv(raw)
    session = store.create(raw)
    result = split.split_dataset(
        source, "converted", seed=42, full_level=True, positive_label="1", **options
    )
    reader.save_split_artifact(store, session.session_id, RUN_ID, result)
    artifact = reader.load_split_artifact(store, session.session_id, RUN_ID)

    def forbidden(*args, **kwargs):
        pytest.fail("Full recovery must not regenerate membership.")

    monkeypatch.setattr(split, "split_dataset", forbidden)
    monkeypatch.setattr(split, "partition_validation", forbidden)
    recovered = reader.load_train_rows(store, session.session_id, RUN_ID)
    pd.testing.assert_frame_equal(recovered, source.iloc[artifact.train])
    assert set(recovered.row_id).isdisjoint(
        artifact.valid + artifact.calibration + artifact.selection + artifact.test
    )
    assert set(artifact.valid) == set(artifact.calibration + artifact.selection)
    # The new helper must not bypass PR #25's validation of its inner partitions.
    path = store.resolve_in_session(session.session_id, "runs", RUN_ID, "split.json")
    payload = json.loads(path.read_bytes())
    payload["calibration"][0] = payload["train"][0]
    path.write_text(json.dumps(payload), encoding="utf8")
    with pytest.raises(SessionCorrupted):
        reader.load_train_rows(store, session.session_id, RUN_ID)
