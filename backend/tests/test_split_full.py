"""Full Level T-016: fixed membership, isolation, operational counts, and v2 recovery."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from app.config.thresholds import get_thresholds
from app.core.errors import SessionCorrupted, ValidationFailed
from app.data.split import (
    EFFECTIVE_PARTITIONS,
    PARTITIONS,
    SplitRatios,
    duplicate_overlap_counts,
    fingerprint_dataframe,
    partition_validation,
    split_dataset,
)
from app.data.split_artifacts import (
    FULL_ARTIFACT_FIELDS,
    load_effective_rows,
    load_split_artifact,
    load_validation_rows,
    save_split_artifact,
)
from app.data.split_prepared import (
    prepare_run_split,
    prepare_split,
    prepare_split_with_provenance,
)
from app.data.upload import parse_csv
from app.ml.contracts import temporary_build_preprocessor, temporary_partition_validation_split
from app.ml.storage import list_run_ids, save_run_artifacts
from app.ml.sufficiency import check_split_sufficiency
from app.ml.train import train_logistic_regression_run

OPTIONS = ({}, {"group_column": "account_id"}, {"time_column": "when"})
RUN_ID = "run_lr_full_a2"


@pytest.fixture
def full_frame():
    return pd.DataFrame(
        {
            "row_id": range(800),
            "signal": np.random.default_rng(7).normal(size=800),
            "account_id": [f"g{i // 16}" for i in range(800)],
            "when": pd.date_range("2025-01-01", periods=800, tz="UTC").astype(str),
            "converted": ["yes" if i % 2 else "no" for i in range(800)],
        },
        index=[f"original-{i}" for i in range(800)],
    )


def _full(frame, **kwargs):
    return split_dataset(
        frame, "converted", seed=42, positive_label="yes", full_level=True, **kwargs
    )


def _config(**kwargs):
    return {
        "target_column": "converted",
        "positive_label": "yes",
        "prediction_moment": "before contact",
        "confirmed_features": ["signal"],
        **kwargs,
    }


@pytest.mark.parametrize(
    ("options", "expected_sha256"),
    [
        ({}, "02ac3fd701127638681348a543c746756c6efbd1bf6f1b6cf6d64498550027f8"),
        (
            {"group_column": "account_id"},
            "03b62de53e7cc61a33ceaf0fb656367ba17f6f12f9c0ffd0e37f3d613743cf80",
        ),
        (
            {"time_column": "when"},
            "4b8a80975c511e9675442ac1bba0dbeea0810ec98f89c698149545c1338ca108",
        ),
    ],
)
def test_outer_membership_matches_independently_verified_main_golden(
    full_frame, options, expected_sha256
):
    # Frozen from the original splitter at main 0deec7a:
    # blob e231a5391dd4330590fd9c339732ae3c56198148, evaluated independently of this module.
    # Hash ordered positions, not merely sizes/counts.
    for result in (
        split_dataset(full_frame, "converted", seed=42, **options),
        _full(full_frame, **options),
    ):
        membership = {name: result[name] for name in PARTITIONS}
        encoded = json.dumps(membership, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(encoded).hexdigest() == expected_sha256


@pytest.mark.parametrize("options", OPTIONS)
def test_full_strategies_preserve_outer_membership_counts_and_isolation(full_frame, options):
    outer = split_dataset(full_frame, "converted", seed=42, **options)
    assert (
        duplicate_overlap_counts(full_frame, {name: outer[name] for name in reversed(PARTITIONS)})
        == outer["duplicate_overlap_counts"]
    )
    full = _full(full_frame, **options)
    for name in PARTITIONS:
        assert full[name] == outer[name]
    assert full == _full(full_frame, **options)
    assert full["effective_partition_sizes"] == {
        "train": 480,
        "calibration": 80,
        "selection": 80,
        "test": 160,
    }
    sets = [set(full[name]) for name in EFFECTIVE_PARTITIONS]
    assert all(not left & right for left, right in combinations(sets, 2))
    assert set.union(*sets) == set(range(len(full_frame)))
    assert set(full["calibration"]) | set(full["selection"]) == set(full["valid"])
    assert len(full["effective_duplicate_overlap_counts"]) == 6
    assert not any(full["effective_duplicate_overlap_counts"].values())
    for name, counts in full["effective_class_balance"].items():
        assert counts == {"0": len(full[name]) // 2, "1": len(full[name]) // 2}
    if options.get("group_column"):
        groups = [set(full_frame.iloc[full[name]].account_id) for name in EFFECTIVE_PARTITIONS]
        assert all(not left & right for left, right in combinations(groups, 2))
        assert full["effective_group_counts"] == {
            "train": 30,
            "calibration": 5,
            "selection": 5,
            "test": 10,
        }
    if options.get("time_column"):
        times = [pd.to_datetime(full_frame.iloc[full[name]].when) for name in EFFECTIVE_PARTITIONS]
        assert all(t.is_monotonic_increasing for t in times)
        assert all(a.max() < b.min() for a, b in zip(times, times[1:], strict=False))


@pytest.mark.parametrize("options", OPTIONS)
@pytest.mark.parametrize("seed", [2**32 - 1, 2**32 - 2])
def test_full_seed_boundaries_are_reproducible(full_frame, options, seed):
    first = split_dataset(
        full_frame, "converted", seed=seed, full_level=True, positive_label="yes", **options
    )
    assert first == split_dataset(
        full_frame, "converted", seed=seed, full_level=True, positive_label="yes", **options
    )


def test_actual_counts_respect_positive_definition_and_imbalance(full_frame):
    full_frame["converted"] = ["yes" if i % 10 < 3 else "no" for i in range(800)]
    result = split_dataset(full_frame, "converted", seed=42, full_level=True, positive_label="no")
    assert result["effective_class_balance"]["calibration"] == {"0": 24, "1": 56}
    assert result["effective_class_balance"]["train"] == {"0": 144, "1": 336}


@pytest.mark.parametrize("part", EFFECTIVE_PARTITIONS)
@pytest.mark.parametrize("scarce", ["yes", "no"])
def test_each_fixed_partition_rejects_insufficient_positive_or_negative_counts(
    full_frame, part, scarce
):
    fixed = _full(full_frame, time_column="when")
    column = full_frame.columns.get_loc("converted")
    full_frame.iloc[fixed[part], column] = "no" if scarce == "yes" else "yes"
    full_frame.iloc[fixed[part][0], column] = scarce
    label = "positive" if scarce == "yes" else "negative"
    with pytest.raises(ValidationFailed, match=f"{part} has 1 {label}"):
        _full(full_frame, time_column="when")


def test_group_minimums_are_actual_counts_not_row_percentages(full_frame):
    full_frame["account_id"] = [f"g{i // 32}" for i in range(800)]
    with pytest.raises(ValidationFailed, match=r"calibration has 2 distinct groups, minimum 5"):
        _full(full_frame, group_column="account_id")


@pytest.mark.parametrize("part", EFFECTIVE_PARTITIONS)
@pytest.mark.parametrize("scarce", ["yes", "no"])
@pytest.mark.parametrize("count", [19, 20])
def test_exact_configured_class_count_boundary(full_frame, part, scarce, count):
    fixed = _full(full_frame, time_column="when")
    positions = fixed[part]
    column = full_frame.columns.get_loc("converted")
    full_frame.iloc[positions, column] = "no" if scarce == "yes" else "yes"
    full_frame.iloc[positions[:count], column] = scarce
    label = "positive" if scarce == "yes" else "negative"
    if count == 19:
        with pytest.raises(ValidationFailed, match=f"{part} has 19 {label}.*minimum 20"):
            _full(full_frame, time_column="when")
    else:
        accepted = _full(full_frame, time_column="when")
        assert accepted[part] == positions
        encoded_label = "1" if scarce == "yes" else "0"
        assert accepted["effective_class_balance"][part][encoded_label] == 20


@pytest.mark.parametrize(
    ("part", "groups", "ratios", "expected"),
    [
        ("train", 24, SplitRatios(0.2, 0.4, 0.4), 4),
        ("train", 25, SplitRatios(0.2, 0.4, 0.4), 5),
        ("calibration", 45, SplitRatios(), 4),
        ("calibration", 50, SplitRatios(), 5),
        ("selection", 40, SplitRatios(), 4),
        ("selection", 50, SplitRatios(), 5),
        ("test", 25, SplitRatios(0.45, 0.4, 0.15), 4),
        ("test", 30, SplitRatios(0.45, 0.4, 0.15), 5),
    ],
)
def test_exact_configured_group_count_boundary(part, groups, ratios, expected):
    # Internal ratios isolate train/test count boundaries; no product ratio UI is added.
    frame = pd.DataFrame(
        {
            "row_id": range(groups * 16),
            "account_id": [f"g{i // 16}" for i in range(groups * 16)],
            "converted": ["yes" if i % 2 else "no" for i in range(groups * 16)],
        }
    )
    if expected == 4:
        with pytest.raises(ValidationFailed, match=f"{part} has 4 distinct groups, minimum 5"):
            _full(frame, group_column="account_id", ratios=ratios)
    else:
        accepted = _full(frame, group_column="account_id", ratios=ratios)
        assert accepted["effective_group_counts"][part] == 5
        assert all(count >= 5 for count in accepted["effective_group_counts"].values())


@pytest.mark.parametrize("options", [{}, {"time_column": "when"}])
def test_odd_outer_validation_preserves_exact_persisted_inner_membership(
    store, full_frame, options
):
    raw = full_frame.iloc[:795].to_csv(index=False).encode()
    source = parse_csv(raw)
    session = store.create(raw)
    outer = split_dataset(source, "converted", seed=42, **options)
    prepared, _ = prepare_run_split(
        source,
        _config(**options),
        store=store,
        session_id=session.session_id,
        run_id=RUN_ID,
        seed=42,
        full_level=True,
    )
    artifact = load_split_artifact(store, session.session_id, RUN_ID)
    assert len(outer["valid"]) == 159
    assert (len(artifact.calibration), len(artifact.selection)) == (79, 80)
    for name in PARTITIONS:
        assert getattr(artifact, name) == outer[name]
    assert set(artifact.calibration).isdisjoint(artifact.selection)
    assert set(artifact.calibration) | set(artifact.selection) == set(outer["valid"])
    recovered = load_effective_rows(store, session.session_id, RUN_ID)
    assert recovered["calibration"].index.tolist() == prepared.cal_indices
    assert recovered["selection"].index.tolist() == prepared.sel_indices
    assert not (set(artifact.calibration) | set(artifact.selection)) & set(artifact.test)


def test_unequal_group_sizes_preserve_whole_groups_and_outer_membership():
    sizes = [200] + [16] * 49
    groups = [f"g{group}" for group, size in enumerate(sizes) for _ in range(size)]
    frame = pd.DataFrame(
        {
            "row_id": range(sum(sizes)),
            "account_id": groups,
            "converted": ["yes" if i % 2 else "no" for i in range(sum(sizes))],
        }
    )
    outer = split_dataset(frame, "converted", seed=42, group_column="account_id")
    full = _full(frame, group_column="account_id")
    for name in PARTITIONS:
        assert full[name] == outer[name]
    parts = {name: set(full[name]) for name in EFFECTIVE_PARTITIONS}
    for positions in frame.groupby("account_id", sort=False).indices.values():
        assert sum(set(positions) <= rows for rows in parts.values()) == 1
    assert set.union(*parts.values()) == set(range(len(frame)))
    assert all(not a & b for a, b in combinations(parts.values(), 2))
    assert len(full["train"]) != int(0.6 * len(frame))  # Whole groups take precedence over ratios.


@pytest.mark.parametrize("strategy", ["group", "time"])
def test_infeasible_inner_partition_fails_without_persistence(store, full_frame, strategy):
    frame = full_frame.iloc[:768].copy()
    if strategy == "group":
        frame["account_id"] = [f"g{i // 256}" for i in range(768)]
        options = {"group_column": "account_id"}
        message = "two distinct groups"
    else:
        frame["when"] = ["2025-01-01"] * 460 + ["2025-01-02"] * 154 + ["2025-01-03"] * 154
        options = {"time_column": "when"}
        message = "two distinct timestamps"
    raw = frame.to_csv(index=False).encode()
    session = store.create(raw)
    with pytest.raises(ValidationFailed, match=message):
        prepare_run_split(
            parse_csv(raw),
            _config(**options),
            store=store,
            session_id=session.session_id,
            run_id=RUN_ID,
            seed=42,
            full_level=True,
        )
    assert not store.resolve_in_session(session.session_id, "runs", RUN_ID).exists()


def test_chronological_ties_stay_together_and_ratios_can_be_approximate(full_frame):
    full_frame["when"] = [f"2025-01-{1 + i // 32:02d}" for i in range(800)]
    frame = full_frame.sample(frac=1, random_state=9)
    full = _full(frame, time_column="when")
    sets = [set(frame.iloc[full[name]].when) for name in EFFECTIVE_PARTITIONS]
    assert all(not a & b for a, b in combinations(sets, 2))
    assert full["effective_partition_sizes"]["calibration"] != 80
    assert max(sets[0]) < min(sets[1]) < min(sets[2]) < min(sets[3])


def test_chronological_boundary_does_not_search_labels_for_a_better_cut():
    frame = pd.DataFrame(
        {
            "row_id": range(1000),
            "when": pd.date_range("2025-01-01", periods=1000, tz="UTC").astype(str),
            "converted": ["yes" if i % 2 else "no" for i in range(1000)],
        }
    )
    # Outer valid is positions 600:800. Nearest 50% cut is 700 and has zero cal positives.
    # A label-driven search could move to 730 and pass 20/class, which is forbidden.
    frame.loc[600:799, "converted"] = ["no"] * 100 + ["yes"] * 60 + ["no"] * 40
    with pytest.raises(ValidationFailed, match="calibration has 0 positive"):
        _full(frame, time_column="when")


def test_group_assignment_is_single_pass_without_label_driven_retry(full_frame):
    initial = _full(full_frame, group_column="account_id")
    # The same fixed groups now make cal all negative and selection all positive.
    # A different assignment could mix outcomes, but A2 must not search for it.
    col = full_frame.columns.get_loc("converted")
    full_frame.iloc[initial["calibration"], col] = "no"
    full_frame.iloc[initial["selection"], col] = "yes"
    from app.data.split import GroupShuffleSplit

    with patch("app.data.split.GroupShuffleSplit", wraps=GroupShuffleSplit) as splitter:
        with pytest.raises(ValidationFailed, match="calibration has 0 positive"):
            _full(full_frame, group_column="account_id")
    assert splitter.call_count == 3  # Two outer assignments and one inner assignment.
    assert all(call.kwargs["n_splits"] == 1 for call in splitter.call_args_list)


def test_exact_duplicates_between_calibration_and_selection_are_rejected(full_frame):
    fixed = _full(full_frame)
    left = next(i for i in fixed["calibration"] if full_frame.iloc[i].converted == "no")
    right = next(i for i in fixed["selection"] if full_frame.iloc[i].converted == "no")
    full_frame.iloc[right] = full_frame.iloc[left]
    outer = split_dataset(full_frame, "converted", seed=42)
    assert not any(duplicate_overlap_counts(full_frame, {p: outer[p] for p in PARTITIONS}).values())
    with pytest.raises(ValidationFailed, match="calibration_selection"):
        _full(full_frame)
    assert full_frame.iloc[left].equals(full_frame.iloc[right])  # No silent deduplication.


def test_both_split_columns_rejected_in_full_layer(full_frame):
    with pytest.raises(ValidationFailed, match="not both"):
        _full(full_frame, group_column="account_id", time_column="when")


@pytest.mark.parametrize("options", OPTIONS)
def test_prepared_full_contract_matches_a3_gate_and_preserves_outer(full_frame, options):
    prepared = prepare_split(
        full_frame,
        target_column="converted",
        positive_label="yes",
        confirmed_features=["signal"],
        seed=42,
        full_level=True,
        **options,
    )
    assert temporary_partition_validation_split(prepared) is prepared
    outcome = check_split_sufficiency(
        prepared, group_values=full_frame.account_id if options.get("group_column") else None
    )
    assert outcome.part_class_counts == {
        name: prepared.split_class_balance[name] for name in EFFECTIVE_PARTITIONS
    }
    for name, positions in (("cal", prepared.cal_indices), ("sel", prepared.sel_indices)):
        pd.testing.assert_frame_equal(
            getattr(prepared, f"X_{name}"),
            full_frame.iloc[positions][["signal"]].reset_index(drop=True),
        )
        assert getattr(prepared, f"y_{name}").tolist() == [
            int(value == "yes") for value in full_frame.iloc[positions].converted
        ]


@pytest.mark.parametrize("options", OPTIONS)
def test_full_artifact_exact_identity_and_recovery_without_regeneration(store, full_frame, options):
    # Include exclusions, but keep positions tied to the original parsed frame.
    full_frame.iloc[[3, 19], full_frame.columns.get_loc("converted")] = None
    raw = full_frame.to_csv(index=False).encode()
    source = parse_csv(raw)
    session = store.create(raw)
    with patch("app.data.split_prepared.split_dataset", wraps=split_dataset) as splitter:
        prepared, ref = prepare_run_split(
            source,
            _config(**options),
            store=store,
            session_id=session.session_id,
            run_id=RUN_ID,
            seed=42,
            full_level=True,
        )
    assert splitter.call_count == 1
    assert ref == f"runs/{RUN_ID}/split.json"
    artifact = load_split_artifact(store, session.session_id, RUN_ID)
    assert artifact.schema_version == 2
    assert artifact.run_id == RUN_ID
    assert artifact.calibration == prepared.cal_indices
    assert artifact.selection == prepared.sel_indices
    assert artifact.valid == prepared.valid_indices
    assert artifact.excluded_positions == [3, 19]
    assert artifact.source_dataframe_sha256 == fingerprint_dataframe(source)
    with patch("app.data.split.split_dataset", side_effect=AssertionError("Do not regenerate")):
        recovered = load_effective_rows(store, session.session_id, RUN_ID)
        shap = load_validation_rows(store, session.session_id, RUN_ID)
    assert tuple(recovered) == EFFECTIVE_PARTITIONS
    for name, rows in recovered.items():
        pd.testing.assert_frame_equal(rows, source.iloc[getattr(artifact, name)])
        assert set(rows.index).isdisjoint({3, 19})
    pd.testing.assert_frame_equal(shap, source.iloc[artifact.valid])
    assert len(shap) == len(recovered["calibration"]) + len(recovered["selection"])
    for name in ("train", "calibration", "selection"):
        assert set(recovered[name].index).isdisjoint(recovered["test"].index)


def test_full_is_configurable_and_has_no_global_thousand_row_cutoff(store, full_frame):
    _full(full_frame)  # Default policy succeeds with only 800 total rows.
    frame = full_frame.iloc[:100]
    thresholds = get_thresholds().model_copy(
        update={"min_split_class_count": 2, "min_split_groups": 1}
    )
    raw = frame.to_csv(index=False).encode()
    source = parse_csv(raw)
    session = store.create(raw)
    prepared, _ = prepare_run_split(
        source,
        _config(),
        store=store,
        session_id=session.session_id,
        run_id=RUN_ID,
        seed=42,
        full_level=True,
        thresholds=thresholds,
    )
    assert len(prepared.X_cal) == len(prepared.X_sel) == 10
    artifact = load_split_artifact(store, session.session_id, RUN_ID)
    assert artifact.full_level_thresholds == {"min_split_class_count": 2, "min_split_groups": 1}
    stricter = thresholds.model_copy(update={"min_split_class_count": 999})
    with patch("app.data.split.get_thresholds", return_value=stricter):
        assert len(load_effective_rows(store, session.session_id, RUN_ID)["calibration"]) == 10


def test_multi_model_provenance_interface_persists_one_split_under_each_a3_id(store, full_frame):
    raw = full_frame.to_csv(index=False).encode()
    source = parse_csv(raw)
    session = store.create(raw)
    with patch("app.data.split_prepared.split_dataset", wraps=split_dataset) as splitter:
        prepared, result = prepare_split_with_provenance(
            source,
            target_column="converted",
            positive_label="yes",
            confirmed_features=["signal"],
            seed=42,
            full_level=True,
        )
        assert not store.resolve_in_session(session.session_id, "runs").exists()
        for run_id in ("run_lr_shared_full", "run_rf_shared_full"):
            ref = save_split_artifact(store, session.session_id, run_id, result)
            assert ref == f"runs/{run_id}/split.json"
            saved = load_split_artifact(store, session.session_id, run_id)
            assert saved.run_id == run_id
            assert saved.calibration == prepared.cal_indices
            assert saved.selection == prepared.sel_indices
            assert saved.train == prepared.train_indices
            assert saved.test == prepared.test_indices
        assert splitter.call_count == 1


def test_outer_result_is_not_mutated_or_repartitioned_by_full_extension(full_frame):
    outer = split_dataset(full_frame, "converted", seed=42)
    before = json.dumps(outer, sort_keys=True)
    full = partition_validation(full_frame, outer, positive_label="yes")
    assert json.dumps(outer, sort_keys=True) == before
    assert "calibration" not in outer
    with pytest.raises(ValidationFailed, match="do not repartition"):
        partition_validation(full_frame, full, positive_label="yes")


@pytest.mark.parametrize("positive_label", [None, "", "unknown"])
def test_full_requires_explicit_valid_positive_label(full_frame, positive_label):
    with pytest.raises(ValidationFailed, match="positive_label"):
        split_dataset(
            full_frame, "converted", seed=42, full_level=True, positive_label=positive_label
        )


@pytest.mark.parametrize("change", ["reordered", "modified", "missing", "additional"])
def test_full_saving_and_recovery_reject_changed_sources(store, full_frame, change):
    raw = full_frame.to_csv(index=False).encode()
    source = parse_csv(raw)
    session = store.create(raw)
    result = _full(source)
    changed = source.copy()
    if change == "reordered":
        changed = changed.iloc[::-1]
    elif change == "modified":
        changed.loc[0, "signal"] += 1
    elif change == "missing":
        changed = changed.iloc[:-2]
    else:
        changed = pd.concat(
            [changed, changed.iloc[-2:].assign(row_id=[800, 801])], ignore_index=True
        )
    with pytest.raises(ValidationFailed, match="source dataframe fingerprint"):
        partition_validation(
            changed, split_dataset(source, "converted", seed=42), positive_label="yes"
        )
    other = _full(changed)
    with pytest.raises(ValidationFailed, match="source dataframe fingerprint"):
        save_split_artifact(store, session.session_id, RUN_ID, other)
    save_split_artifact(store, session.session_id, RUN_ID, result)
    store.dataset_path(session.session_id).write_bytes(changed.to_csv(index=False).encode())
    with pytest.raises(ValidationFailed, match="fingerprint"):
        load_effective_rows(store, session.session_id, RUN_ID)


@pytest.mark.parametrize(
    "damage", ["missing_cal", "missing_sel", "test_row", "overlap", "counts", "minimum", "run"]
)
def test_full_artifact_corruption_rejected_before_returning_rows(store, full_frame, damage):
    raw = full_frame.to_csv(index=False).encode()
    session = store.create(raw)
    result = _full(parse_csv(raw))
    ref = save_split_artifact(store, session.session_id, RUN_ID, result)
    path = store.resolve_in_session(session.session_id, ref)
    saved = json.loads(path.read_bytes())
    if damage in {"missing_cal", "missing_sel"}:
        saved.pop("calibration" if damage == "missing_cal" else "selection")
    elif damage == "test_row":
        saved["calibration"][0] = saved["test"][0]
    elif damage == "overlap":
        saved["selection"][0] = saved["calibration"][0]
    elif damage == "counts":
        saved["effective_class_balance"]["calibration"]["1"] += 1
    elif damage == "minimum":
        saved["full_level_thresholds"]["min_split_class_count"] = 0
    else:
        saved["run_id"] = "run_lr_wrong_identity"
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(SessionCorrupted):
        load_effective_rows(store, session.session_id, RUN_ID)


@pytest.mark.parametrize("options", [{"group_column": "account_id"}, {"time_column": "when"}])
def test_saved_inner_isolation_is_validated_even_when_sizes_and_labels_still_match(
    store, full_frame, options
):
    raw = full_frame.to_csv(index=False).encode()
    session = store.create(raw)
    result = _full(parse_csv(raw), **options)
    ref = save_split_artifact(store, session.session_id, RUN_ID, result)
    path = store.resolve_in_session(session.session_id, ref)
    saved = json.loads(path.read_bytes())
    # Swap same-class records, preserving union, disjoint positions, sizes and class counts.
    cal = next(
        i for i, pos in enumerate(saved["calibration"]) if full_frame.iloc[pos].converted == "no"
    )
    sel = next(
        i for i, pos in enumerate(saved["selection"]) if full_frame.iloc[pos].converted == "no"
    )
    saved["calibration"][cal], saved["selection"][sel] = (
        saved["selection"][sel],
        saved["calibration"][cal],
    )
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(SessionCorrupted, match="Full Level"):
        load_effective_rows(store, session.session_id, RUN_ID)


@pytest.mark.parametrize("removed", ["calibration", "selection"])
def test_partial_full_result_is_rejected_before_any_artifact_is_written(store, full_frame, removed):
    raw = full_frame.to_csv(index=False).encode()
    session = store.create(raw)
    result = _full(parse_csv(raw))
    result.pop(removed)
    with pytest.raises(ValidationFailed, match="invalid"):
        save_split_artifact(store, session.session_id, RUN_ID, result)
    assert not store.resolve_in_session(session.session_id, "runs", RUN_ID).exists()


@pytest.mark.parametrize("preexisting", ["none", "runs", "empty_run", "run_files"])
def test_atomic_write_failure_cleans_only_new_empty_directories(store, full_frame, preexisting):
    raw = full_frame.to_csv(index=False).encode()
    session = store.create(raw)
    result = _full(parse_csv(raw))
    run_dir = store.resolve_in_session(session.session_id, "runs", RUN_ID)
    if preexisting != "none":
        run_dir.parent.mkdir()
    if preexisting in {"empty_run", "run_files"}:
        run_dir.mkdir()
    if preexisting == "run_files":
        (run_dir / "model.joblib").write_bytes(b"existing artifact bytes")
    before_ids = list_run_ids(store, session.session_id)
    failure = OSError("Injected atomic replace failure")
    with patch("app.core.session_store.os.replace", side_effect=failure):
        with pytest.raises(OSError) as caught:
            save_split_artifact(store, session.session_id, RUN_ID, result)
    assert caught.value is failure
    assert not (run_dir / "split.json").exists()
    assert run_dir.exists() == (preexisting in {"empty_run", "run_files"})
    assert run_dir.parent.exists() == (preexisting != "none")
    assert list_run_ids(store, session.session_id) == before_ids
    if preexisting == "run_files":
        assert (run_dir / "model.joblib").read_bytes() == b"existing artifact bytes"
        assert sorted(path.name for path in run_dir.iterdir()) == ["model.joblib"]


def test_existing_valid_full_artifact_is_reused_and_never_overwritten(store, full_frame):
    raw = full_frame.to_csv(index=False).encode()
    session = store.create(raw)
    source = parse_csv(raw)
    result = _full(source)
    ref = save_split_artifact(store, session.session_id, RUN_ID, result)
    path = store.resolve_in_session(session.session_id, ref)
    original = path.read_bytes()
    different = split_dataset(source, "converted", seed=43, positive_label="yes", full_level=True)
    with patch(
        "app.core.session_store.os.replace", side_effect=OSError("Must not write")
    ) as replace:
        assert save_split_artifact(store, session.session_id, RUN_ID, result) == ref
        with pytest.raises(ValidationFailed, match="already exists"):
            save_split_artifact(store, session.session_id, RUN_ID, different)
        replace.assert_not_called()
    assert path.read_bytes() == original
    assert (
        load_split_artifact(store, session.session_id, RUN_ID).calibration == result["calibration"]
    )


def test_cleanup_failure_preserves_original_atomic_write_exception(store, full_frame):
    raw = full_frame.to_csv(index=False).encode()
    session = store.create(raw)
    result = _full(parse_csv(raw))
    failure = OSError("Original atomic replace failure")
    with (
        patch("app.core.session_store.os.replace", side_effect=failure),
        patch.object(Path, "rmdir", side_effect=PermissionError("Cleanup unavailable")),
    ):
        with pytest.raises(OSError) as caught:
            save_split_artifact(store, session.session_id, RUN_ID, result)
    assert caught.value is failure


def test_failed_write_cleanup_preserves_a_valid_artifact_published_by_another_writer(
    store, full_frame
):
    raw = full_frame.to_csv(index=False).encode()
    session = store.create(raw)
    result = _full(parse_csv(raw))
    failure = OSError("Concurrent publication before our replace failed")

    def concurrent_publish_then_fail(source, destination):
        # The complete validated JSON is published by another writer. Cleanup must never
        # unlink files, even within a directory that this operation originally created.
        Path(destination).write_bytes(Path(source).read_bytes())
        raise failure

    with patch("app.core.session_store.os.replace", side_effect=concurrent_publish_then_fail):
        with pytest.raises(OSError) as caught:
            save_split_artifact(store, session.session_id, RUN_ID, result)
    assert caught.value is failure
    saved = load_split_artifact(store, session.session_id, RUN_ID)
    assert saved.calibration == result["calibration"]
    assert saved.selection == result["selection"]
    assert list_run_ids(store, session.session_id) == [RUN_ID]


def test_full_recovery_checks_raw_bytes_even_when_parsed_values_are_unchanged(store, full_frame):
    raw = full_frame.to_csv(index=False).encode()
    session = store.create(raw)
    result = _full(parse_csv(raw))
    save_split_artifact(store, session.session_id, RUN_ID, result)
    assert fingerprint_dataframe(parse_csv(raw)) == fingerprint_dataframe(parse_csv(raw + b"\n"))
    store.dataset_path(session.session_id).write_bytes(raw + b"\n")
    with pytest.raises(ValidationFailed, match="fingerprint"):
        load_effective_rows(store, session.session_id, RUN_ID)


def test_historical_v2_and_v1_remain_inspectable_without_unsafe_inner_replay(store, full_frame):
    raw = full_frame.to_csv(index=False).encode()
    source = parse_csv(raw)
    session = store.create(raw)
    result = split_dataset(source, "converted", seed=42)
    ref = save_split_artifact(store, session.session_id, RUN_ID, result)
    path = store.resolve_in_session(session.session_id, ref)
    historical_bytes = path.read_bytes()
    assert not set(FULL_ARTIFACT_FIELDS) & set(json.loads(historical_bytes))
    assert load_split_artifact(store, session.session_id, RUN_ID).calibration is None
    pd.testing.assert_frame_equal(
        load_validation_rows(store, session.session_id, RUN_ID), source.iloc[result["valid"]]
    )
    with pytest.raises(ValidationFailed, match="never regenerated"):
        load_effective_rows(store, session.session_id, RUN_ID)
    assert path.read_bytes() == historical_bytes
    legacy = json.loads(historical_bytes)
    legacy["schema_version"] = 1
    legacy.pop("source_dataframe_sha256")
    path.write_text(json.dumps(legacy), encoding="utf-8")
    assert load_split_artifact(store, session.session_id, RUN_ID).schema_version == 1
    with pytest.raises(ValidationFailed, match="legacy"):
        load_validation_rows(store, session.session_id, RUN_ID)


def test_full_prepared_is_consumed_by_existing_a3_trainer_without_test_access(store, full_frame):
    raw = full_frame.to_csv(index=False).encode()
    source = parse_csv(raw)
    session = store.create(raw)
    prepared, _ = prepare_run_split(
        source,
        _config(),
        store=store,
        session_id=session.session_id,
        run_id=RUN_ID,
        seed=42,
        full_level=True,
    )
    artifact = load_split_artifact(store, session.session_id, RUN_ID)

    class ForbiddenHoldout:
        def __array__(self, *args, **kwargs):
            raise AssertionError("Holdout must not be read for training or calibration")

        def __len__(self):
            raise AssertionError("Holdout must not be read for model selection")

    protected = replace(prepared, X_test=ForbiddenHoldout(), y_test=ForbiddenHoldout())
    trained = train_logistic_regression_run(
        protected,
        temporary_build_preprocessor("logistic_regression", ["signal"], []),
        dataset=artifact.dataset,
        prediction_moment="before contact",
        primary_metric="pr_auc",
        k=5,
        run_id=RUN_ID,
        calibrate=True,
    )
    assert trained.experiment_record.test_metrics is None
    assert trained.experiment_record.calibration.calibration_set_size == len(artifact.calibration)
    assert trained.experiment_record.calibration.selection_set_size == len(artifact.selection)
    save_run_artifacts(
        store,
        session.session_id,
        RUN_ID,
        model=trained.model,
        pipeline=trained.pipeline,
        metadata=trained.metadata,
        experiment_record=trained.experiment_record,
        calibrator=trained.calibrator,
    )
    assert (
        load_split_artifact(store, session.session_id, RUN_ID).calibration == prepared.cal_indices
    )
    pd.testing.assert_frame_equal(
        load_validation_rows(store, session.session_id, RUN_ID), source.iloc[prepared.valid_indices]
    )
