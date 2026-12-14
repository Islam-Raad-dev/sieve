"""T-016 invariants: original rows, leakage prevention, and reproducible run artifacts."""

from __future__ import annotations

import json
from itertools import combinations
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest

from app.core.errors import SessionCorrupted, ValidationFailed
from app.data.split import PARTITIONS, SplitRatios, fingerprint_dataframe, split_dataset
from app.data.split_artifacts import (
    load_split_artifact,
    load_validation_rows,
    save_split_artifact,
)
from app.data.split_prepared import prepare_run_split, prepare_split
from app.data.upload import parse_csv
from app.ml.contracts import PreparedSplit, temporary_build_preprocessor
from app.ml.storage import load_experiment_record, save_run_artifacts
from app.ml.train import train_logistic_regression_run, train_models_job
from app.schemas.workflow import SessionConfigRequest
from tests.conftest import FIXTURES

RUN_ID = "run_lr_split_test"


@pytest.fixture
def leads():
    # Each group/time block includes both outcomes. A unique row ID prevents accidental
    # exact duplicates; index labels deliberately differ from original CSV row positions.
    return pd.DataFrame(
        {
            "row_id": range(100),
            "account_id": [f"a{i // 10}" for i in range(100)],
            "when": pd.date_range("2025-01-01", periods=100, tz="UTC"),
            "converted": [i % 2 for i in range(100)],
            "signal": [i * 0.5 for i in range(100)],
        },
        index=[f"source-{i}" for i in range(100)],
    )


def _assert_membership(frame, result):
    positions = [set(result[p]) for p in PARTITIONS]
    for left, right in combinations(positions, 2):
        assert not left & right
    assert set.union(*positions) | set(result["excluded_positions"]) == set(range(len(frame)))
    assert sum(len(result[p]) for p in PARTITIONS) == len(frame) - len(result["excluded_positions"])


@pytest.mark.parametrize("options", [{}, {"group_column": "account_id"}, {"time_column": "when"}])
def test_splits_reproducible_and_complete(leads, options):
    first = split_dataset(leads, "converted", seed=42, **options)
    assert first == split_dataset(leads, "converted", seed=42, **options)
    _assert_membership(leads, first)
    for name in PARTITIONS:
        assert sum(first["split_class_balance"][name].values()) == len(first[name])


def test_default_ratios_and_stratification_without_group_inference(leads):
    result = split_dataset(leads, "converted", seed=42)
    assert result["split_strategy"] == "stratified"
    assert result["group_column"] is None
    assert result["partition_sizes"] == {"train": 60, "valid": 20, "test": 20}
    for name in PARTITIONS:
        assert leads.iloc[result[name]]["converted"].mean() == pytest.approx(0.5)
    # Repeated account_id is deliberately NOT inferred as an isolation constraint.
    assert set(leads.iloc[result["train"]].account_id) & set(leads.iloc[result["test"]].account_id)
    assert result["train"] != split_dataset(leads, "converted", seed=43)["train"]


def test_internal_ratios_are_configurable(leads):
    result = split_dataset(leads, "converted", seed=42, ratios=SplitRatios(0.5, 0.3, 0.2))
    assert result["partition_sizes"] == {"train": 50, "valid": 30, "test": 20}


@pytest.mark.parametrize("values", [(0, 0.5, 0.5), (0.6, 0.3, 0.2), (float("nan"), 0.2, 0.2)])
def test_invalid_internal_ratios_rejected(values):
    with pytest.raises(ValidationFailed):
        SplitRatios(*values)


def test_group_disjointness_with_unequal_sizes(leads):
    frame = pd.concat([leads, leads.iloc[:10].assign(row_id=range(100, 110))])
    result = split_dataset(frame, "converted", seed=7, group_column="account_id")
    groups = [set(frame.iloc[result[name]].account_id) for name in PARTITIONS]
    for left, right in combinations(groups, 2):
        assert not left & right
    _assert_membership(frame, result)


def test_duplicate_entities_acceptance():
    frame = pd.read_csv(FIXTURES / "duplicate_entities.csv")
    result = split_dataset(frame, "converted", seed=42, group_column="account_id")
    groups = [set(frame.iloc[result[name]].account_id) for name in PARTITIONS]
    assert all(not left & right for left, right in combinations(groups, 2))
    assert not any(result["duplicate_overlap_counts"].values())
    _assert_membership(frame, result)


def test_chronology_uses_values_not_input_order(leads):
    frame = leads.sample(frac=1, random_state=8)
    result = split_dataset(frame, "converted", seed=42, time_column="when")
    times = [frame.iloc[result[name]]["when"] for name in PARTITIONS]
    assert all(values.is_monotonic_increasing for values in times)
    assert times[0].max() < times[1].min()
    assert times[1].max() < times[2].min()


def test_time_ties_not_split_and_ratios_may_differ(leads):
    leads["when"] = [f"2025-01-{1 + i // 14:02d}" for i in range(100)]
    result = split_dataset(leads, "converted", seed=42, time_column="when")
    times = [set(leads.iloc[result[name]]["when"]) for name in PARTITIONS]
    assert all(not left & right for left, right in combinations(times, 2))
    assert result["partition_sizes"] != {"train": 60, "valid": 20, "test": 20}


def test_time_offsets_normalized_to_utc(leads):
    leads["when"] = [
        date.tz_convert("Etc/GMT-3" if i % 2 else "UTC").isoformat()
        for i, date in enumerate(leads["when"])
    ]
    result = split_dataset(leads, "converted", seed=42, time_column="when")
    assert result["train"] == list(range(60))
    assert result["valid"] == list(range(60, 80))


def test_both_split_columns_rejected(leads):
    with pytest.raises(ValidationFailed, match="not both"):
        split_dataset(leads, "converted", seed=42, group_column="account_id", time_column="when")


@pytest.mark.parametrize("bad", [None, "", "not a date", 42, True])
def test_missing_invalid_time_rejected(leads, bad):
    leads["when"] = leads["when"].astype(object)
    leads.iloc[0, leads.columns.get_loc("when")] = bad
    with pytest.raises(ValidationFailed, match="date/time"):
        split_dataset(leads, "converted", seed=42, time_column="when")


def test_ambiguous_numeric_time_and_too_few_time_blocks_rejected(leads):
    leads["when"] = range(100)
    with pytest.raises(ValidationFailed, match="date/time"):
        split_dataset(leads, "converted", seed=42, time_column="when")
    leads["when"] = "2025-01-01"
    with pytest.raises(ValidationFailed, match="three distinct time"):
        split_dataset(leads, "converted", seed=42, time_column="when")


@pytest.mark.parametrize("bad", [None, "", "   "])
def test_missing_group_rejected(leads, bad):
    leads.iloc[0, leads.columns.get_loc("account_id")] = bad
    with pytest.raises(ValidationFailed, match="missing group"):
        split_dataset(leads, "converted", seed=42, group_column="account_id")


def test_insufficient_groups_rejected(leads):
    leads["account_id"] = "one"
    with pytest.raises(ValidationFailed, match="three distinct groups"):
        split_dataset(leads, "converted", seed=42, group_column="account_id")


@pytest.mark.parametrize("options", [{"group_column": "missing"}, {"time_column": "missing"}])
def test_unknown_columns_rejected(leads, options):
    with pytest.raises(ValidationFailed, match="dataset column"):
        split_dataset(leads, "converted", seed=42, **options)


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5])
def test_invalid_seed_rejected(leads, seed):
    with pytest.raises(ValidationFailed, match="seed"):
        split_dataset(leads, "converted", seed=seed)


def test_missing_targets_preserve_original_positions(leads):
    leads["converted"] = leads["converted"].astype(float)
    leads.iloc[[2, 17], leads.columns.get_loc("converted")] = float("nan")
    result = split_dataset(leads, "converted", seed=42)
    assert result["excluded_positions"] == [2, 17]
    _assert_membership(leads, result)
    assert all(leads.iloc[result[name]].converted.notna().all() for name in PARTITIONS)


def test_duplicate_rows_across_partitions_rejected(leads):
    # Many copies of each outcome force overlap whatever seed is selected.
    frame = pd.concat([leads.iloc[:2]] * 50, ignore_index=True)
    with pytest.raises(ValidationFailed, match="duplicate rows"):
        split_dataset(frame, "converted", seed=42)


@pytest.mark.parametrize("options", [{}, {"group_column": "account_id"}, {"time_column": "when"}])
def test_artifact_roundtrip_and_original_validation_rows(store, leads, options):
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    original = parse_csv(raw)
    result = split_dataset(original, "converted", seed=42, **options)
    reference = save_split_artifact(store, session.session_id, RUN_ID, result)
    assert reference == f"runs/{RUN_ID}/split.json"
    artifact = load_split_artifact(store, session.session_id, RUN_ID)
    assert artifact.valid == result["valid"]
    assert artifact.partition_sizes == result["partition_sizes"]
    assert artifact.row_reference == "zero_based_position"
    pd.testing.assert_frame_equal(
        load_validation_rows(store, session.session_id, RUN_ID), original.iloc[result["valid"]]
    )
    assert save_split_artifact(store, session.session_id, RUN_ID, result) == reference


def test_fingerprint_mismatch_detected_before_recovering_rows(store, leads):
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    result = split_dataset(parse_csv(raw), "converted", seed=42)
    save_split_artifact(store, session.session_id, RUN_ID, result)
    store.dataset_path(session.session_id).write_bytes(b"invalid replacement")
    with pytest.raises(ValidationFailed, match="fingerprint"):
        load_validation_rows(store, session.session_id, RUN_ID)


@pytest.mark.parametrize("damage", ["indices", "size", "schema", "run", "json"])
def test_corrupt_artifact_rejected(store, leads, damage):
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    result = split_dataset(parse_csv(raw), "converted", seed=42)
    reference = save_split_artifact(store, session.session_id, RUN_ID, result)
    path = store.resolve_in_session(session.session_id, reference)
    saved = json.loads(path.read_text(encoding="utf-8"))
    if damage == "indices":
        saved["valid"][0] = saved["train"][0]
    elif damage == "size":
        saved["partition_sizes"]["valid"] += 1
    elif damage == "schema":
        saved["schema_version"] = 3
    elif damage == "run":
        saved["run_id"] = "run_lr_another"
    path.write_text("{" if damage == "json" else json.dumps(saved), encoding="utf-8")
    with pytest.raises(SessionCorrupted):
        load_split_artifact(store, session.session_id, RUN_ID)


def test_missing_artifact_and_path_traversal(store, leads):
    session = store.create(leads.to_csv(index=False).encode())
    with pytest.raises(SessionCorrupted):
        load_split_artifact(store, session.session_id, RUN_ID)
    with pytest.raises(ValidationFailed):
        load_split_artifact(store, session.session_id, "../escape")


def test_existing_artifact_cannot_be_replaced_by_another_split(store, leads):
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    original = parse_csv(raw)
    save_split_artifact(
        store, session.session_id, RUN_ID, split_dataset(original, "converted", seed=42)
    )
    with pytest.raises(ValidationFailed, match="already exists"):
        save_split_artifact(
            store, session.session_id, RUN_ID, split_dataset(original, "converted", seed=43)
        )


@pytest.mark.parametrize("change", ["reordered", "modified", "missing", "additional"])
def test_split_from_different_source_cannot_be_saved(store, leads, change):
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    original = parse_csv(raw)
    source = original.copy(deep=True)
    if change == "reordered":
        # Swap same-class rows across train/validation. Labels and all counts stay the
        # same, so this reproduces the audit failure that membership checks missed.
        baseline = split_dataset(original, "converted", seed=42)
        left = next(i for i in baseline["train"] if original.iloc[i].converted == 0)
        right = next(i for i in baseline["valid"] if original.iloc[i].converted == 0)
        order = list(range(len(source)))
        order[left], order[right] = order[right], order[left]
        source = source.iloc[order].reset_index(drop=True)
    elif change == "modified":
        source.loc[0, "signal"] += 1
    elif change == "missing":
        source = source.iloc[:-1].copy()
    else:
        source = pd.concat([source, source.iloc[-2:].assign(row_id=[100, 101])], ignore_index=True)
    result = split_dataset(source, "converted", seed=42)
    assert result["source_dataframe_sha256"] == fingerprint_dataframe(source)
    assert result["source_dataframe_sha256"] != fingerprint_dataframe(original)
    with pytest.raises(ValidationFailed, match="source dataframe fingerprint"):
        save_split_artifact(store, session.session_id, RUN_ID, result)
    assert not store.resolve_in_session(session.session_id, "runs", RUN_ID).exists()


@pytest.mark.parametrize("change", ["reordered", "modified", "missing", "additional"])
def test_source_changed_after_split_cannot_be_saved(store, leads, change):
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    source = parse_csv(raw)
    result = split_dataset(source, "converted", seed=42)
    fingerprint_at_creation = result["source_dataframe_sha256"]
    if change == "reordered":
        source = source.iloc[::-1]
    elif change == "modified":
        source.loc[0, "signal"] += 1
    elif change == "missing":
        source = source.iloc[:-1]
    else:
        source = pd.concat([source, source.iloc[-2:].assign(row_id=[100, 101])], ignore_index=True)
    store.dataset_path(session.session_id).write_bytes(source.to_csv(index=False).encode())
    assert result["source_dataframe_sha256"] == fingerprint_at_creation
    with pytest.raises(ValidationFailed, match="source dataframe fingerprint"):
        save_split_artifact(store, session.session_id, RUN_ID, result)


@pytest.mark.parametrize("change", ["reordered", "modified", "missing", "additional"])
def test_changed_dataset_rejected_before_validation_row_recovery(store, leads, change):
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    original = parse_csv(raw)
    result = split_dataset(original, "converted", seed=42)
    save_split_artifact(store, session.session_id, RUN_ID, result)
    changed = original.copy(deep=True)
    if change == "reordered":
        changed = changed.iloc[::-1]
    elif change == "modified":
        changed.loc[0, "signal"] += 1
    elif change == "missing":
        changed = changed.iloc[:-1]
    else:
        changed = pd.concat(
            [changed, changed.iloc[-2:].assign(row_id=[100, 101])], ignore_index=True
        )
    store.dataset_path(session.session_id).write_bytes(changed.to_csv(index=False).encode())
    with pytest.raises(ValidationFailed, match="fingerprint"):
        load_validation_rows(store, session.session_id, RUN_ID)


def test_source_fingerprint_reproducible_and_position_based(leads):
    first = split_dataset(leads, "converted", seed=42)
    second = split_dataset(leads.copy(deep=True), "converted", seed=42)
    assert first == second
    assert fingerprint_dataframe(leads) == fingerprint_dataframe(leads.reset_index(drop=True))
    assert first["source_dataframe_sha256"] == fingerprint_dataframe(leads)
    # A different seed changes membership, not the source identity.
    other_seed = split_dataset(leads, "converted", seed=43)
    assert other_seed["source_dataframe_sha256"] == first["source_dataframe_sha256"]
    assert other_seed["valid"] != first["valid"]


def test_source_fingerprint_covers_precision_schema_and_missing_target_rows(leads):
    original = leads.copy(deep=True)
    assert fingerprint_dataframe(original) != fingerprint_dataframe(
        original[original.columns[::-1]]
    )
    changed = original.copy(deep=True)
    changed["row_id"] = changed.row_id.astype(float)
    assert fingerprint_dataframe(original) != fingerprint_dataframe(changed)
    changed = original.copy(deep=True)
    changed.loc[changed.index[1], "signal"] = float.fromhex("0x1.0000000000001p-1")
    assert fingerprint_dataframe(original) != fingerprint_dataframe(changed)
    original["converted"] = original.converted.astype(float)
    original.loc[original.index[0], "converted"] = float("nan")
    result = split_dataset(original, "converted", seed=42)
    original.loc[original.index[0], "signal"] += 1
    assert result["excluded_positions"] == [0]
    assert result["source_dataframe_sha256"] != fingerprint_dataframe(original)


def test_v2_artifact_retains_source_fingerprint_and_exact_original_rows(store, leads):
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    original = parse_csv(raw)
    result = split_dataset(original, "converted", seed=42)
    save_split_artifact(store, session.session_id, RUN_ID, result)
    artifact = load_split_artifact(store, session.session_id, RUN_ID)
    assert artifact.schema_version == 2
    assert artifact.source_dataframe_sha256 == result["source_dataframe_sha256"]
    pd.testing.assert_frame_equal(
        load_validation_rows(store, session.session_id, RUN_ID), original.iloc[result["valid"]]
    )


def test_legacy_artifact_inspection_supported_but_row_recovery_refused(store, leads):
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    result = split_dataset(parse_csv(raw), "converted", seed=42)
    reference = save_split_artifact(store, session.session_id, RUN_ID, result)
    path = store.resolve_in_session(session.session_id, reference)
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["schema_version"] = 1
    del saved["source_dataframe_sha256"]
    path.write_text(json.dumps(saved), encoding="utf-8")
    legacy = load_split_artifact(store, session.session_id, RUN_ID)
    assert legacy.schema_version == 1
    assert legacy.source_dataframe_sha256 is None
    with pytest.raises(ValidationFailed, match="legacy"):
        load_validation_rows(store, session.session_id, RUN_ID)
    assert json.loads(path.read_text(encoding="utf-8")) == saved  # Never silently upgrade v1.


def test_missing_provenance_cannot_be_backfilled_on_save(store, leads):
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    result = split_dataset(parse_csv(raw), "converted", seed=42)
    del result["source_dataframe_sha256"]
    with pytest.raises(ValidationFailed, match="source dataframe fingerprint"):
        save_split_artifact(store, session.session_id, RUN_ID, result)


@pytest.mark.parametrize("damage", ["missing", "wrong"])
def test_v2_source_fingerprint_checked_before_returning_rows(store, leads, damage):
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    result = split_dataset(parse_csv(raw), "converted", seed=42)
    reference = save_split_artifact(store, session.session_id, RUN_ID, result)
    path = store.resolve_in_session(session.session_id, reference)
    saved = json.loads(path.read_text(encoding="utf-8"))
    if damage == "missing":
        del saved["source_dataframe_sha256"]
        expected_error = SessionCorrupted
    else:
        saved["source_dataframe_sha256"] = "0" * 64
        expected_error = ValidationFailed
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(expected_error, match="fingerprint"):
        load_validation_rows(store, session.session_id, RUN_ID)


@pytest.mark.parametrize("options", [{}, {"group_column": "account_id"}, {"time_column": "when"}])
def test_prepared_split_preserves_a3_contract_and_original_positions(leads, options):
    leads["converted"] = leads["converted"].astype(float)
    leads.iloc[[2, 17], leads.columns.get_loc("converted")] = float("nan")
    prepared = prepare_split(
        leads,
        target_column="converted",
        positive_label="1",
        confirmed_features=["signal"],
        seed=42,
        **options,
    )
    assert isinstance(prepared, PreparedSplit)
    assert prepared.classes == [0, 1]
    assert set(prepared.valid_indices).isdisjoint({2, 17})
    assert prepared.numeric_columns == ["signal"]
    assert prepared.categorical_columns == []
    pd.testing.assert_frame_equal(
        prepared.X_valid, leads.iloc[prepared.valid_indices][["signal"]].reset_index(drop=True)
    )
    assert (
        prepared.y_valid.tolist()
        == leads.iloc[prepared.valid_indices].converted.astype(int).tolist()
    )
    assert prepared.warnings == ["Dropped 2 row(s) with missing target values."]
    # T-015 is untouched: the current PreprocessorBundle consumes the prepared columns.
    bundle = temporary_build_preprocessor(
        "logistic_regression", prepared.numeric_columns, prepared.categorical_columns
    )
    assert bundle.pipeline.fit_transform(prepared.X_train).shape[1] == 1


def test_artifact_recovers_positions_after_target_exclusions(store, leads):
    leads["converted"] = leads["converted"].astype(float)
    leads.iloc[[1, 4, 9], leads.columns.get_loc("converted")] = float("nan")
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    original = parse_csv(raw)
    result = split_dataset(original, "converted", seed=42)
    save_split_artifact(store, session.session_id, RUN_ID, result)
    artifact = load_split_artifact(store, session.session_id, RUN_ID)
    assert artifact.excluded_positions == [1, 4, 9]
    pd.testing.assert_frame_equal(
        load_validation_rows(store, session.session_id, RUN_ID), original.iloc[result["valid"]]
    )


def test_a3_training_accepts_a2_builder_without_schema_changes(store, leads):
    from datetime import UTC, datetime

    from app.config.thresholds import get_thresholds
    from app.schemas.workflow import SessionConfigResponse

    session = store.create(leads.to_csv(index=False).encode())
    config = SessionConfigResponse(
        session_id=session.session_id,
        updated_at=datetime.now(UTC),
        target_column="converted",
        positive_label="1",
        prediction_moment="before contact",
        confirmed_features=["signal"],
    )
    store.save_metadata(session.model_copy(update={"config": config.model_dump(mode="json")}))
    result = train_models_job(
        {"session_id": session.session_id, "models": ["logistic_regression"], "seed": 42},
        lambda *_: None,
        store=store,
        split_builder=prepare_split,
    )
    assert result["split_strategy"] == "stratified"
    assert result["models"][0]["status"] == "ok"
    assert len(result["run_ids"]) == 1
    # A3 now persists a Full Level v2 split artifact for the run; re-saving the same Full Level
    # split is idempotent and preserves outer validation recovery for A4.
    run_id = result["run_ids"][0]
    original = parse_csv(store.dataset_path(session.session_id).read_bytes())
    artifact = load_split_artifact(store, session.session_id, run_id)
    assert artifact.calibration is not None and artifact.selection is not None
    split = split_dataset(
        original,
        "converted",
        seed=42,
        full_level=True,
        positive_label="1",
        thresholds=get_thresholds().model_copy(
            update=artifact.full_level_thresholds or {},
        ),
    )
    assert (
        save_split_artifact(store, session.session_id, run_id, split) == f"runs/{run_id}/split.json"
    )
    assert load_experiment_record(store, session.session_id, run_id).dataset == artifact.dataset
    prepared = prepare_split(
        original,
        target_column="converted",
        positive_label="1",
        confirmed_features=["signal"],
        seed=42,
    )
    pd.testing.assert_frame_equal(
        load_validation_rows(store, session.session_id, run_id)[["signal"]].reset_index(drop=True),
        prepared.X_valid,
    )


@pytest.fixture
def split_config():
    # Actual A1 field names; optional fields are passed through as stored, not inferred.
    return {
        "target_column": "converted",
        "positive_label": "1",
        "confirmed_features": ["signal"],
        "prediction_moment": "before contact",
        "primary_metric": "pr_auc",
        "k": 5,
        "group_column": None,
        "time_column": None,
    }


@pytest.mark.parametrize("options", [{}, {"group_column": "account_id"}, {"time_column": "when"}])
def test_a3_run_to_a4_validation_recovery_uses_one_exact_split(
    store, leads, split_config, options, monkeypatch
):
    leads["converted"] = leads.converted.astype(float)
    leads.iloc[[1, 4, 9], leads.columns.get_loc("converted")] = float("nan")
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    original = parse_csv(raw)
    config = {**split_config, **options}
    caller_run_id = "run_lr_a3_provided"

    # A3 allocates the ID before calling A2. Neither A2 nor the training function may
    # substitute another ID; this also prevents accidentally testing an unrelated run.
    def unexpected_run_id(*_):
        pytest.fail("A provided A3 run ID must be reused")

    monkeypatch.setattr("app.ml.train.new_run_id", unexpected_run_id)
    with patch("app.data.split_prepared.split_dataset", wraps=split_dataset) as split_call:
        prepared, reference = prepare_run_split(
            original,
            config,
            store=store,
            session_id=session.session_id,
            run_id=caller_run_id,
            seed=42,
        )
    assert split_call.call_count == 1
    assert isinstance(prepared, PreparedSplit)
    assert reference == f"runs/{caller_run_id}/split.json"
    artifact = load_split_artifact(store, session.session_id, caller_run_id)
    assert artifact.schema_version == 2
    assert artifact.run_id == caller_run_id
    assert artifact.source_dataframe_sha256 == fingerprint_dataframe(original)
    assert artifact.train == prepared.train_indices
    assert artifact.valid == prepared.valid_indices
    assert artifact.test == prepared.test_indices
    assert artifact.excluded_positions == [1, 4, 9]
    assert artifact.group_column == config["group_column"]
    assert artifact.time_column == config["time_column"]

    bundle = temporary_build_preprocessor(
        "logistic_regression", prepared.numeric_columns, prepared.categorical_columns
    )
    trained = train_logistic_regression_run(
        prepared,
        bundle,
        dataset=artifact.dataset,
        prediction_moment=config["prediction_moment"],
        primary_metric=config["primary_metric"],
        k=config["k"],
        run_id=caller_run_id,
    )
    run_dir = save_run_artifacts(
        store,
        session.session_id,
        caller_run_id,
        model=trained.model,
        pipeline=trained.pipeline,
        metadata=trained.metadata,
        experiment_record=trained.experiment_record,
    )
    assert (run_dir / "split.json").is_file()
    assert (
        load_experiment_record(store, session.session_id, caller_run_id).run_id == artifact.run_id
    )

    # Simulate A4 after persistence, with no training DataFrame or in-memory model access.
    recovered = load_validation_rows(store, session.session_id, caller_run_id)
    pd.testing.assert_frame_equal(recovered, original.iloc[prepared.valid_indices])
    pd.testing.assert_frame_equal(
        recovered[prepared.input_columns].reset_index(drop=True), prepared.X_valid
    )
    reloaded_pipeline = joblib.load(run_dir / "pipeline.joblib")
    reloaded_model = joblib.load(run_dir / "model.joblib")
    np.testing.assert_allclose(
        reloaded_model.predict_proba(
            reloaded_pipeline.transform(recovered[prepared.input_columns])
        ),
        trained.model.predict_proba(trained.pipeline.transform(prepared.X_valid)),
    )


def test_run_entry_point_accepts_existing_a1_model(store, leads, split_config):
    # No replacement config schema: the existing A1 request remains a supported input.
    fields = {k: v for k, v in split_config.items() if k not in {"group_column", "time_column"}}
    config = SessionConfigRequest(**fields)
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    prepared, reference = prepare_run_split(
        parse_csv(raw),
        config,
        store=store,
        session_id=session.session_id,
        run_id=RUN_ID,
        seed=42,
        ratios=SplitRatios(0.5, 0.3, 0.2),
    )
    assert len(prepared.X_train) == 50
    assert len(prepared.X_valid) == 30
    assert reference == f"runs/{RUN_ID}/split.json"
    assert load_split_artifact(store, session.session_id, RUN_ID).requested_ratios == {
        "train": 0.5,
        "valid": 0.3,
        "test": 0.2,
    }


def test_run_entry_point_rejects_both_columns_in_splitting_layer(store, leads, split_config):
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    config = {**split_config, "group_column": "account_id", "time_column": "when"}
    # A2 accepts the mapping with both fields, then rejects it in split_dataset.
    with patch("app.data.split_prepared.split_dataset", wraps=split_dataset) as split_call:
        with pytest.raises(ValidationFailed, match="not both"):
            prepare_run_split(
                parse_csv(raw),
                config,
                store=store,
                session_id=session.session_id,
                run_id=RUN_ID,
                seed=42,
            )
    assert split_call.call_count == 1
    assert not store.resolve_in_session(session.session_id, "runs", RUN_ID).exists()


@pytest.mark.parametrize("change", ["reordered", "modified"])
def test_run_entry_point_rejects_source_mismatch(store, leads, split_config, change):
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    source = parse_csv(raw)
    if change == "reordered":
        source = source.iloc[::-1]
    else:
        source.loc[0, "signal"] += 1
    with pytest.raises(ValidationFailed, match="source dataframe fingerprint"):
        prepare_run_split(
            source,
            split_config,
            store=store,
            session_id=session.session_id,
            run_id=RUN_ID,
            seed=42,
        )
    assert not store.resolve_in_session(session.session_id, "runs", RUN_ID).exists()


def test_per_run_artifacts_keep_their_ids_and_are_reproducible(store, leads, split_config):
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    original = parse_csv(raw)
    results = []
    for run_id in ("run_lr_first", "run_lr_second"):
        prepared, reference = prepare_run_split(
            original,
            split_config,
            store=store,
            session_id=session.session_id,
            run_id=run_id,
            seed=42,
        )
        assert load_split_artifact(store, session.session_id, run_id).run_id == run_id
        assert reference == f"runs/{run_id}/split.json"
        results.append(prepared)
    assert results[0].valid_indices == results[1].valid_indices
    pd.testing.assert_frame_equal(results[0].X_valid, results[1].X_valid)


@pytest.mark.parametrize(
    "updates",
    [
        {"positive_label": None},
        {"confirmed_features": "signal"},
        {"group_column": 3},
        {"session_id": "different-session"},
    ],
)
def test_invalid_run_config_does_not_write_artifacts(store, leads, split_config, updates):
    raw = leads.to_csv(index=False).encode()
    session = store.create(raw)
    with pytest.raises(ValidationFailed):
        prepare_run_split(
            parse_csv(raw),
            {**split_config, **updates},
            store=store,
            session_id=session.session_id,
            run_id=RUN_ID,
            seed=42,
        )
    assert not store.resolve_in_session(session.session_id, "runs", RUN_ID).exists()
