"""Non-authoritative A2 materialization; saved readers validate before this seam."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import fields
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from app.core.errors import SessionCorrupted, ValidationFailed
from app.data import split, split_artifacts, split_prepared
from app.data.split_prepared import _prepared_from_membership, prepare_split_with_provenance
from tests.test_eda_saved_train import _persist_run

FEATURES = ["source", "engagement", "budget"]
PARTS = (
    ("train", "X_train", "y_train", "train_indices"),
    ("valid", "X_valid", "y_valid", "valid_indices"),
    ("calibration", "X_cal", "y_cal", "cal_indices"),
    ("selection", "X_sel", "y_sel", "sel_indices"),
    ("test", "X_test", "y_test", "test_indices"),
)


@pytest.fixture(params=["stratified", "group", "chronological"])
def saved(store, request):
    return _persist_run(store, (split, split_artifacts, True), request.param)


def _snapshot(store, saved):
    artifact, frame = split_artifacts._load_validated_snapshot(
        store, saved.session_id, saved.run_id
    )
    return frame, artifact.model_dump(mode="python", exclude={"run_id", "dataset"})


def _forbid_splitting(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Materialization must never generate or regenerate membership.")

    monkeypatch.setattr(split_prepared, "split_dataset", forbidden)
    monkeypatch.setattr(split, "split_dataset", forbidden)
    monkeypatch.setattr(split, "partition_validation", forbidden)
    monkeypatch.setattr(split, "train_test_split", forbidden)
    monkeypatch.setattr(split, "GroupShuffleSplit", forbidden)


def _assert_same(first, second):
    for item in fields(first):
        left, right = getattr(first, item.name), getattr(second, item.name)
        if isinstance(left, pd.DataFrame):
            pd.testing.assert_frame_equal(left, right)
        elif isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        else:
            assert left == right, item.name


@pytest.mark.parametrize("index_kind", ["original", "offset", "duplicate"])
def test_saved_full_membership_order_alignment_and_contract(store, saved, monkeypatch, index_kind):
    frame, result = _snapshot(store, saved)
    if index_kind != "original":
        frame.index = (
            pd.Index(["same"] * len(frame), name="original_index")
            if index_kind == "duplicate"
            else pd.Index(range(9000, 9000 + len(frame)), name="original_index")
        )
        split_artifacts._validate_against_frame(saved.artifact, frame)
    original, original_result = frame.copy(deep=True), deepcopy(result)
    features = FEATURES.copy()
    _forbid_splitting(monkeypatch)
    # The seam must not repeat full-dataset fingerprint/reader work already performed.
    monkeypatch.setattr(
        split_artifacts, "_validate_against_frame", Mock(side_effect=AssertionError)
    )
    prepared, returned = _prepared_from_membership(
        frame, result, features=features, positive_label="won"
    )
    assert returned is result and result == original_result
    expected_balance = {}
    for name, x_name, y_name, indices_name in PARTS:
        positions = result[name]
        assert getattr(prepared, indices_name) == positions
        pd.testing.assert_frame_equal(
            getattr(prepared, x_name), frame.iloc[positions][features].reset_index(drop=True)
        )
        expected = frame.iloc[positions].converted.map({"lost": 0, "won": 1}).to_numpy()
        np.testing.assert_array_equal(getattr(prepared, y_name), expected)
        expected_balance[name] = {
            "0": int((expected == 0).sum()),
            "1": int((expected == 1).sum()),
        }
    assert set(prepared.cal_indices).isdisjoint(prepared.sel_indices)
    assert set(prepared.cal_indices + prepared.sel_indices) == set(prepared.valid_indices)
    assert set(prepared.train_indices).isdisjoint(prepared.valid_indices + prepared.test_indices)
    assert prepared.split_class_balance == expected_balance
    assert prepared.input_columns == features
    assert prepared.input_dtypes == {name: str(frame[name].dtype) for name in features}
    assert prepared.numeric_columns == ["engagement", "budget"]
    assert prepared.categorical_columns == ["source"]
    assert [(c.name, c.reason) for c in prepared.excluded_columns] == [
        (name, "not in confirmed_features")
        for name in frame.columns
        if name != "converted" and name not in features
    ]
    assert prepared.target_column == "converted" and prepared.positive_label == "won"
    assert prepared.classes == [0, 1] and prepared.seed == result["seed"]
    assert prepared.split_strategy == result["split_strategy"] and prepared.warnings == []
    prepared.train_indices.reverse()
    prepared.input_columns.reverse()
    prepared.X_train.iloc[0, 0] = "changed after construction"
    assert result == original_result and features == FEATURES
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("full_level", [False, True])
def test_existing_preparation_delegates_and_matches_restoration(
    store, saved, monkeypatch, full_level
):
    frame = saved.source
    columns = {name: getattr(saved.artifact, name) for name in ("group_column", "time_column")}
    materializer = Mock(wraps=_prepared_from_membership)
    monkeypatch.setattr(split_prepared, "_prepared_from_membership", materializer)
    first, result = prepare_split_with_provenance(
        frame,
        target_column="converted",
        positive_label="won",
        confirmed_features=[*FEATURES, "source"],
        seed=42,
        full_level=full_level,
        **columns,
    )
    assert materializer.call_count == 1
    assert first.input_columns == FEATURES  # Existing feature deduplication/order is retained.
    _forbid_splitting(monkeypatch)
    second, returned = _prepared_from_membership(
        frame, result, features=FEATURES, positive_label="won"
    )
    assert returned is result
    _assert_same(first, second)
    if not full_level:
        assert all(
            getattr(second, field) is None
            for field in ("X_cal", "X_sel", "y_cal", "y_sel", "cal_indices", "sel_indices")
        )


def test_tuple_positions_are_detached_lists_without_changing_saved_order(store, saved, monkeypatch):
    frame, result = _snapshot(store, saved)
    for name, *_ in PARTS:
        result[name] = tuple(result[name])
    _forbid_splitting(monkeypatch)
    prepared, _ = _prepared_from_membership(frame, result, features=FEATURES, positive_label="won")
    for name, _, _, field in PARTS:
        assert type(getattr(prepared, field)) is list
        assert getattr(prepared, field) == list(result[name])


@pytest.mark.parametrize(
    "damage",
    [
        "frame_type",
        "duplicate_columns",
        "metadata_type",
        "missing_metadata",
        "target",
        "seed",
        "strategy",
        "strategy_type",
        "empty_features",
        "missing_feature",
        "duplicate_features",
        "target_feature",
        "positive_type",
        "positive_mismatch",
        "partial_inner",
        "positions_type",
        "negative_position",
        "out_of_range",
        "boolean_position",
        "empty_partition",
    ],
)
def test_incompatible_construction_inputs_fail_clearly(store, saved, monkeypatch, damage):
    frame, result = _snapshot(store, saved)
    features, positive = FEATURES.copy(), "won"
    if damage == "frame_type":
        frame = None
    elif damage == "duplicate_columns":
        frame = pd.concat([frame, frame[["budget"]]], axis=1)
    elif damage == "metadata_type":
        result = None
    elif damage == "missing_metadata":
        del result["train"]
    elif damage == "target":
        result["target_column"] = "RAW_PRIVATE_COLUMN"
    elif damage == "seed":
        result["seed"] = True
    elif damage == "strategy":
        result["split_strategy"] = "RAW_PRIVATE_STRATEGY"
    elif damage == "strategy_type":
        result["split_strategy"] = np.array(["stratified", "group"])
    elif damage == "empty_features":
        features = []
    elif damage == "missing_feature":
        features = ["RAW_PRIVATE_COLUMN"]
    elif damage == "duplicate_features":
        features.append("source")
    elif damage == "target_feature":
        features.append("converted")
    elif damage == "positive_type":
        positive = None
    elif damage == "positive_mismatch":
        positive = "lost"
    elif damage == "partial_inner":
        result["selection"] = None
    elif damage == "positions_type":
        result["train"] = "RAW_PRIVATE_POSITIONS"
    elif damage == "negative_position":
        result["train"][0] = -1
    elif damage == "out_of_range":
        result["train"][0] = len(frame)
    elif damage == "boolean_position":
        result["train"][0] = True
    else:
        result["train"] = []
    _forbid_splitting(monkeypatch)
    with pytest.raises(ValidationFailed) as error:
        _prepared_from_membership(frame, result, features=features, positive_label=positive)
    assert "RAW_PRIVATE" not in str(error.value)


@pytest.mark.parametrize("damage", ["duplicate", "missing_inner", "out_of_range"])
def test_reader_rejects_invalid_membership_before_materialization(store, saved, damage):
    artifact = saved.artifact.model_copy(deep=True)
    if damage == "duplicate":
        artifact.train[0] = artifact.train[1]
    elif damage == "missing_inner":
        artifact.selection = None
    else:
        artifact.train[0] = len(saved.source)
    store.resolve_in_session(saved.session_id, saved.reference).write_text(
        json.dumps(artifact.model_dump(mode="json")), encoding="utf-8"
    )
    materializer = Mock(wraps=_prepared_from_membership)
    with pytest.raises(SessionCorrupted):
        frame, result = _snapshot(store, saved)
        materializer(frame, result, features=FEATURES, positive_label="won")
    materializer.assert_not_called()


@pytest.mark.parametrize("damage", ["changed", "reordered"])
def test_source_fingerprint_is_checked_by_reader_before_materialization(store, saved, damage):
    frame = saved.source.copy(deep=True)
    if damage == "changed":
        frame.loc[0, "budget"] = -999
    else:
        frame = frame.iloc[::-1]
    materializer = Mock(wraps=_prepared_from_membership)
    with pytest.raises(ValidationFailed, match="fingerprint"):
        checked = split_artifacts._validate_against_frame(saved.artifact, frame)
        result = saved.artifact.model_dump(mode="python", exclude={"run_id", "dataset"})
        materializer(checked, result, features=FEATURES, positive_label="won")
    materializer.assert_not_called()


@pytest.mark.parametrize("kind,positive", [("number", "1.00"), ("boolean", "TRUE")])
def test_existing_label_semantics_and_boolean_feature_roles(monkeypatch, kind, positive):
    frame = pd.DataFrame(
        {
            "converted": [0, 1] * 400 if kind == "number" else [False, True] * 400,
            "amount": np.arange(800),
            "flag": [True, False] * 400,
        }
    )
    saved_label = "1" if kind == "number" else "true"
    result = split.split_dataset(
        frame, "converted", seed=42, full_level=True, positive_label=saved_label
    )
    _forbid_splitting(monkeypatch)
    prepared, _ = _prepared_from_membership(
        frame, result, features=["flag", "amount"], positive_label=positive
    )
    assert prepared.numeric_columns == ["amount"] and prepared.categorical_columns == ["flag"]
    for name, _, y_name, _ in PARTS:
        np.testing.assert_array_equal(
            getattr(prepared, y_name), frame.iloc[result[name]].converted.astype(int).to_numpy()
        )


def test_missing_outcomes_keep_original_positions_and_existing_warning(monkeypatch):
    frame = pd.DataFrame({"converted": ["lost", "won"] * 400 + [None, None], "amount": range(802)})
    frame.index = ["duplicate"] * len(frame)
    result = split.split_dataset(frame, "converted", seed=42, full_level=True, positive_label="won")
    _forbid_splitting(monkeypatch)
    prepared, _ = _prepared_from_membership(
        frame, result, features=["amount"], positive_label="won"
    )
    assert result["excluded_positions"] == [800, 801]
    assert prepared.warnings == ["Dropped 2 row(s) with missing target values."]
    for name, x_name, _, index_name in PARTS:
        assert getattr(prepared, index_name) == result[name]
        assert getattr(prepared, x_name).amount.tolist() == result[name]
    result["train"][0] = 800
    with pytest.raises(ValidationFailed, match="without a target outcome"):
        _prepared_from_membership(frame, result, features=["amount"], positive_label="won")


@pytest.mark.parametrize("full_level", [False, True])
def test_existing_string_and_integer_subclass_inputs_remain_supported(full_level):
    class Seed(int):
        pass

    frame = pd.DataFrame({"converted": ["lost", "won"] * 400, "amount": range(800)})
    prepared, result = prepare_split_with_provenance(
        frame,
        target_column=np.str_("converted"),
        positive_label=np.str_("won"),
        confirmed_features=[np.str_("amount")],
        seed=Seed(42),
        full_level=full_level,
    )
    assert prepared.input_columns == ["amount"] and prepared.seed == 42
    for name, x_name, y_name, indices_name in PARTS:
        if not full_level and name in ("calibration", "selection"):
            continue
        assert getattr(prepared, indices_name) == result[name]
        assert getattr(prepared, x_name).amount.tolist() == result[name]
        np.testing.assert_array_equal(
            getattr(prepared, y_name), frame.iloc[result[name]].converted.eq("won").astype(int)
        )
