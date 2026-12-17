"""Provisional A2 snapshot consistency; no active lifecycle/manifest authority."""

from __future__ import annotations

import json
from unittest.mock import Mock

import pandas as pd
import pytest
from pydantic import ValidationError

from app.core.errors import AppError, ValidationFailed
from app.data import split, split_artifacts, split_prepared
from app.data.eda_charts import build_eda_charts
from app.data.eda_core import compute_eda
from app.data.split_artifacts import SplitArtifact, SplitArtifactContent
from app.data.split_identity_adapter import load_full_cohort
from app.data.split_snapshot import FullSnapshotReference, verify_full_snapshot
from tests.test_full_identity_mapping import _config
from tests.test_full_train_recovery import native_full_run as native_full_run

VERSIONS = {"semantics_version": "test-target-v1", "sufficiency_policy_version": "test-full-v1"}


@pytest.fixture
def snapshot_input(store, native_full_run):
    saved = native_full_run
    content = SplitArtifactContent.model_validate(saved.artifact.model_dump(exclude={"run_id"}))
    config = _config(saved)
    loaded = load_full_cohort(store, saved.session_id, saved.run_id, config, **VERSIONS)
    reference = FullSnapshotReference(
        session_id=saved.session_id, revision=3, identity_sha256=loaded.identity.sha256
    )
    return saved, content, config, reference


def _verify(store, args, **kwargs):
    saved, content, config, reference = args
    return verify_full_snapshot(
        store, saved.session_id, content, config, reference=reference, **VERSIONS, **kwargs
    )


def _forbid(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Recovery/materialization must never generate membership.")

    monkeypatch.setattr(split, "split_dataset", forbidden)
    monkeypatch.setattr(split, "partition_validation", forbidden)
    monkeypatch.setattr(split_prepared, "split_dataset", forbidden)


def test_exact_snapshot_prepared_eda_charts_without_run_or_manifest(
    store, snapshot_input, monkeypatch
):
    saved, content, config, reference = snapshot_input
    before = {
        p.relative_to(store.session_dir(saved.session_id)): p.read_bytes()
        for p in store.session_dir(saved.session_id).rglob("*")
        if p.is_file()
    }
    source = saved.source.copy(deep=True)
    source.index = pd.Index(["same"] * len(source), name="original")
    _forbid(monkeypatch)
    parse = Mock(wraps=split_artifacts.parse_csv)
    monkeypatch.setattr(split_artifacts, "parse_csv", parse)
    snapshot = _verify(store, snapshot_input, source_frame=source)
    # Mutating caller-owned source and content cannot retarget the validated snapshot.
    source.iloc[0, source.columns.get_loc("budget")] = -999
    content.train.reverse()
    loaded = snapshot.recover(config, current_reference=reference)
    prepared = snapshot.prepared(config, current_reference=reference)
    assert parse.call_count == 1
    assert loaded.context.run_id is None and loaded.context.split_artifact_ref is None
    assert loaded.context.original_positions == tuple(saved.artifact.train)
    assert loaded.train_rows.index.tolist() == ["same"] * len(saved.artifact.train)
    pd.testing.assert_frame_equal(
        loaded.train_rows.reset_index(drop=True),
        saved.source.iloc[saved.artifact.train].reset_index(drop=True),
    )
    for name, x_name, y_name, indices_name in (
        ("train", "X_train", "y_train", "train_indices"),
        ("valid", "X_valid", "y_valid", "valid_indices"),
        ("calibration", "X_cal", "y_cal", "cal_indices"),
        ("selection", "X_sel", "y_sel", "sel_indices"),
        ("test", "X_test", "y_test", "test_indices"),
    ):
        positions = getattr(saved.artifact, name)
        assert getattr(prepared, indices_name) == positions
        pd.testing.assert_frame_equal(
            getattr(prepared, x_name),
            saved.source.iloc[positions][config.confirmed_features].reset_index(drop=True),
        )
        assert getattr(prepared, y_name).tolist() == (
            saved.source.iloc[positions].converted.eq("won").astype(int).tolist()
        )
    assert set(prepared.train_indices).isdisjoint(prepared.valid_indices + prepared.test_indices)
    analysis_id = loaded.analysis_identity(
        saved.columns, saved.options, computation_version="test-eda-v1"
    )
    analysis = compute_eda(
        loaded.train_rows, analysis_id.columns, loaded.context, analysis_id.options
    )
    assert build_eda_charts(analysis, analysis_id.options)
    assert analysis_id.cohort_sha256 == reference.identity_sha256
    after = {
        p.relative_to(store.session_dir(saved.session_id)): p.read_bytes()
        for p in store.session_dir(saved.session_id).rglob("*")
        if p.is_file()
    }
    assert before == after and not list(store.session_dir(saved.session_id).glob("cohorts/*"))
    # Identity hashes contain neither revision nor run/session storage references.
    next_reference = reference.model_copy(update={"revision": 4})
    next_snapshot = _verify(
        store,
        (
            saved,
            SplitArtifactContent.model_validate_json(snapshot._content),
            config,
            next_reference,
        ),
    )
    assert (
        next_snapshot.recover(config, current_reference=next_reference).identity == loaded.identity
    )


@pytest.mark.parametrize(
    "damage", ["missing", "revision", "identity", "session", "invalid_revision"]
)
@pytest.mark.parametrize("operation", ["recover", "prepared", "split_result"])
def test_missing_invalid_stale_or_mismatched_reference_fails_closed(
    store, snapshot_input, monkeypatch, damage, operation
):
    _, _, config, reference = snapshot_input
    snapshot = _verify(store, snapshot_input)
    _forbid(monkeypatch)
    current = (
        None
        if damage == "missing"
        else reference.model_copy(
            update={
                "revision": reference.revision + 1 if damage == "revision" else False,
            }
        )
        if damage in ("revision", "invalid_revision")
        else reference.model_copy(
            update={
                "identity_sha256" if damage == "identity" else "session_id": "f"
                * (64 if damage == "identity" else 32)
            }
        )
    )
    with pytest.raises(ValidationFailed):
        getattr(snapshot, operation)(config, current_reference=current)


@pytest.mark.parametrize(
    "damage", ["duplicate", "out_of_range", "inner", "class_counts", "fingerprint"]
)
def test_corrupt_membership_reuses_native_full_validator(store, snapshot_input, damage):
    saved, content, config, reference = snapshot_input
    if damage == "duplicate":
        content.train[0] = content.train[1]
    elif damage == "out_of_range":
        content.train[0] = len(saved.source)
    elif damage == "inner":
        content.selection = None
    elif damage == "class_counts":
        content.effective_class_balance["train"]["1"] += 1
    else:
        content.source_dataframe_sha256 = "0" * 64
    with pytest.raises((AppError, ValidationError)):
        _verify(store, (saved, content, config, reference))


@pytest.mark.parametrize("operation", ["recover", "prepared", "split_result"])
@pytest.mark.parametrize("damage", ["dataset", "missing_dataset", "private_frame"])
def test_snapshot_rechecks_source_without_splitting(
    store, snapshot_input, monkeypatch, operation, damage
):
    saved, _, config, reference = snapshot_input
    snapshot = _verify(store, snapshot_input)
    _forbid(monkeypatch)
    if damage == "dataset":
        store.dataset_path(saved.session_id).write_bytes(b"changed")
    elif damage == "missing_dataset":
        store.dataset_path(saved.session_id).unlink()
    else:
        snapshot._frame.iloc[0, snapshot._frame.columns.get_loc("budget")] = -999
    with pytest.raises(AppError):
        getattr(snapshot, operation)(config, current_reference=reference)


@pytest.mark.parametrize("damage", ["modified", "reordered"])
def test_supplied_source_must_match_actual_dataset(store, snapshot_input, damage):
    saved, *_ = snapshot_input
    source = saved.source.copy()
    if damage == "modified":
        source.iloc[0, source.columns.get_loc("budget")] = -999
    else:
        source = source.iloc[::-1]
    with pytest.raises(ValidationFailed, match="fingerprint"):
        _verify(store, snapshot_input, source_frame=source)


def test_config_changes_preserve_identity_only_when_membership_semantics_unchanged(
    store, snapshot_input
):
    _, _, config, reference = snapshot_input
    snapshot = _verify(store, snapshot_input)
    reordered = config.model_copy(
        update={"confirmed_features": list(reversed(config.confirmed_features))}
    )
    prepared = snapshot.prepared(reordered, current_reference=reference)
    assert prepared.input_columns == reordered.confirmed_features
    changed = config.model_copy(update={"positive_label": "lost"})
    with pytest.raises(ValidationFailed):
        snapshot.prepared(changed, current_reference=reference)
    personal = config.model_copy(
        update={"confirmed_features": [*config.confirmed_features, "private_email"]}
    )
    with pytest.raises(ValidationFailed, match="overlap"):
        snapshot.prepared(personal, current_reference=reference)


def test_saved_artifact_schema_is_unchanged_and_historical_content_stays_inspectable(
    store, snapshot_input
):
    saved, content, config, reference = snapshot_input
    assert set(SplitArtifact.model_fields) == set(SplitArtifactContent.model_fields) | {"run_id"}
    assert saved.artifact == SplitArtifact.model_validate_json(saved.artifact.model_dump_json())
    historic = content.model_dump()
    from app.data.split_artifacts import FULL_ARTIFACT_FIELDS

    for name in FULL_ARTIFACT_FIELDS:
        historic[name] = None
    historic["schema_version"] = 1
    historic["source_dataframe_sha256"] = None
    old = SplitArtifactContent.model_validate(historic)
    with pytest.raises(ValidationFailed, match="inner"):
        _verify(store, (saved, old, config, reference))
    assert json.loads(old.model_dump_json())["schema_version"] == 1


def test_target_or_source_must_not_be_self_attested_as_active_authority(store, snapshot_input):
    # This API cannot query active state: owner-supplied consistent references are
    # accepted, including a different revision. A6 must authenticate/revalidate them.
    _, _, config, reference = snapshot_input
    other = reference.model_copy(update={"revision": 99})
    snapshot = _verify(store, (*snapshot_input[:3], other))
    assert (
        snapshot.recover(config, current_reference=other).identity.sha256
        == reference.identity_sha256
    )


@pytest.mark.parametrize("revision", [None, 0, -1, True, 1.0, "1", 2**53])
def test_reference_revision_is_explicit_positive_json_safe_integer(revision):
    with pytest.raises(ValidationError):
        FullSnapshotReference(session_id="a" * 32, revision=revision, identity_sha256="b" * 64)


def test_materialization_rechecks_dataset_after_constructor(store, snapshot_input, monkeypatch):
    from app.data import split_snapshot

    saved, _, config, reference = snapshot_input
    snapshot = _verify(store, snapshot_input)
    original = split_snapshot._prepared_from_membership

    def change_after_build(*args, **kwargs):
        prepared = original(*args, **kwargs)
        store.dataset_path(saved.session_id).write_bytes(b"changed-during-materialization")
        return prepared

    monkeypatch.setattr(split_snapshot, "_prepared_from_membership", change_after_build)
    with pytest.raises(ValidationFailed, match="fingerprint"):
        snapshot.prepared(config, current_reference=reference)


def test_real_lr_consumes_snapshot_partitions_and_fits_only_train(store, snapshot_input):
    import joblib
    import numpy as np

    from app.data.preprocess import build_preprocessor
    from app.data.preprocess_schema import PreprocessingConfig
    from app.ml.train import train_logistic_regression_run

    _, content, config, reference = snapshot_input
    snapshot = _verify(store, snapshot_input)
    prepared = snapshot.prepared(config, current_reference=reference)
    bundle = build_preprocessor(
        "logistic_regression",
        PreprocessingConfig(
            profile="logistic_regression",
            input_columns=tuple(prepared.input_columns),
            numeric_columns=tuple(prepared.numeric_columns),
            categorical_columns=tuple(prepared.categorical_columns),
            target_column=config.target_column,
            group_column=config.group_column,
            time_column=config.time_column,
            personal_data_columns=tuple(config.personal_data_columns),
        ),
    )
    trained = train_logistic_regression_run(
        prepared,
        bundle,
        dataset=content.dataset,
        prediction_moment=config.prediction_moment,
        primary_metric=config.primary_metric,
        k=20,
        calibrate=True,
    )
    assert trained.experiment_record.test_metrics is None
    assert trained.experiment_record.split_class_balance == prepared.split_class_balance
    np.testing.assert_allclose(
        trained.pipeline.imputer_.statistics_,
        prepared.X_train[prepared.numeric_columns].median().fillna(0).to_numpy(),
    )
    assert trained.pipeline.scaler_.n_samples_seen_ == len(prepared.y_train)
    fitted = joblib.hash(trained.pipeline)
    for rows in (prepared.X_cal, prepared.X_sel, prepared.X_test):
        assert len(trained.pipeline.transform(rows)) == len(rows)
        assert joblib.hash(trained.pipeline) == fitted


def test_detached_result_persists_under_caller_allocated_run_id_without_replay(
    store, snapshot_input, monkeypatch
):
    from app.ml.storage import new_run_id

    saved, _, config, reference = snapshot_input
    snapshot = _verify(store, snapshot_input)
    _forbid(monkeypatch)
    result = snapshot.split_result(config, current_reference=reference)
    assert "run_id" not in result and "dataset" not in result
    run_id = new_run_id("logistic_regression")  # A3 contract supplies it; A2 never allocates it.
    ref = split_artifacts.save_split_artifact(store, saved.session_id, run_id, result)
    assert ref == f"runs/{run_id}/split.json"
    loaded = load_full_cohort(store, saved.session_id, run_id, config, **VERSIONS)
    assert loaded.identity.sha256 == reference.identity_sha256
    assert loaded.context.run_id == run_id
    result["train"].reverse()
    assert (
        snapshot.prepared(config, current_reference=reference).train_indices == saved.artifact.train
    )
