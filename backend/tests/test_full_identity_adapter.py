"""Saved Full artifacts -> identity -> exact Train -> EDA identity -> real statistics/charts.

These are A2 composition tests, not production A3/A6 lifecycle/API verification.
Version tags and disclosure limits are explicit synthetic-test inputs, not policy approval.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from app.core.errors import SessionCorrupted, ValidationFailed
from app.data import split, split_artifacts, split_identity_adapter
from app.data.eda_charts import build_eda_charts
from app.data.eda_core import compute_eda
from app.data.eda_types import DisclosurePolicy
from app.data.split_identity_adapter import load_full_cohort
from app.data.upload import parse_csv
from app.ml.storage import new_run_id
from app.schemas.workflow import SessionConfigRequest, SessionConfigResponse
from tests.test_analysis_identity import cohort_payload as cohort_payload
from tests.test_eda_saved_train import _assert_charts_are_released_aggregates, _table
from tests.test_full_identity_mapping import _config
from tests.test_full_identity_mapping import caller_versions as caller_versions
from tests.test_full_train_recovery import _damage
from tests.test_full_train_recovery import native_full_run as native_full_run


def _load(store, saved, versions, **kwargs):
    return load_full_cohort(
        store, saved.session_id, saved.run_id, _config(saved), **versions, **kwargs
    )


def _analyze(loaded, saved, *, options=None, columns=None):
    options = options or saved.options
    columns = columns or saved.columns
    analysis_id = loaded.analysis_identity(columns, options, computation_version="test-eda-v1")
    analysis = compute_eda(
        loaded.train_rows, analysis_id.columns, loaded.context, analysis_id.options
    )
    charts = build_eda_charts(analysis, analysis_id.options)
    return analysis_id, analysis, charts


def test_complete_native_full_identity_train_eda_chart_path(
    store, native_full_run, caller_versions, monkeypatch
):
    saved = native_full_run
    original = saved.source.copy(deep=True)
    artifact_bytes = store.resolve_in_session(saved.session_id, saved.reference).read_bytes()

    def forbidden(*args, **kwargs):
        pytest.fail("Saved membership must never be regenerated.")

    monkeypatch.setattr(split, "split_dataset", forbidden)
    monkeypatch.setattr(split, "partition_validation", forbidden)
    loaded = _load(store, saved, caller_versions)
    analysis_id, analysis, charts = _analyze(loaded, saved)
    identity = loaded.identity
    assert identity.target.negative_label == "lost"
    assert analysis_id.cohort_sha256 == identity.sha256
    for name in ("train", "valid", "calibration", "selection", "test", "excluded_positions"):
        assert getattr(identity.membership, name) == tuple(getattr(saved.artifact, name))
    pd.testing.assert_frame_equal(loaded.train_rows, original.iloc[saved.artifact.train])
    assert set(loaded.train_rows.row_id).isdisjoint(
        original.iloc[saved.artifact.valid + saved.artifact.test].row_id
    )
    assert loaded.context.original_positions == identity.membership.train
    assert loaded.context.run_id == saved.run_id
    assert loaded.context.split_artifact_ref == saved.reference
    assert analysis.provenance["dataset_sha256"] == identity.dataset.sha256
    assert analysis.shape["analyzed_rows"] == len(loaded.train_rows) == 480
    assert analysis.target_distribution == {"0": 240, "1": 240}
    assert analysis.conversion_rate == 0.5
    association = _table(analysis, "conversion_by_feature", "feature_0000")
    masks = [loaded.train_rows.budget.eq(n) for n in range(4)] + [loaded.train_rows.budget.isna()]
    for row, mask in zip(association.rows, masks, strict=True):
        outcomes = loaded.train_rows.loc[mask, "converted"]
        assert row["known_target_count"] == len(outcomes)
        assert row["positive_count"] == int(outcomes.eq("won").sum())
        assert row["conversion_rate"] == outcomes.eq("won").mean()
    assert _table(analysis, "numeric_distribution", "feature_0002").status == "unavailable"
    _assert_charts_are_released_aggregates(analysis, charts)
    encoded = json.dumps(
        [analysis.model_dump(mode="json"), [c.model_dump(mode="json") for c in charts]],
        allow_nan=False,
    )
    for forbidden_text in (
        "sensitive.invalid",
        "private_email",
        "deal_notes",
        "EXCLUDED_PRIVATE_RECORD_",
        "unapproved_text",
        "UNAPPROVED_RECORD_",
        "original_positions",
        "<b>",
    ):
        assert forbidden_text not in encoded
    chart_json = json.dumps([c.model_dump(mode="json") for c in charts])
    assert all(str(value) not in chart_json for value in original.row_id)
    assert "&lt;b&gt;event&lt;/b&gt;" in encoded
    assert "sensitive.invalid" not in repr(loaded)
    pd.testing.assert_frame_equal(saved.source, original)
    assert store.dataset_path(saved.session_id).read_bytes() == saved.raw
    assert (
        store.resolve_in_session(saved.session_id, saved.reference).read_bytes() == artifact_bytes
    )


@pytest.mark.parametrize("supplied", [False, True])
def test_adapter_one_parse_complete_validation_and_two_byte_checks(
    store, native_full_run, caller_versions, monkeypatch, supplied
):
    parse = Mock(wraps=split_artifacts.parse_csv)
    full = Mock(wraps=split_artifacts._full_partition_metadata)
    checks = Mock(wraps=split_artifacts._validate_dataset_bytes)
    monkeypatch.setattr(split_artifacts, "parse_csv", parse)
    monkeypatch.setattr(split_artifacts, "_full_partition_metadata", full)
    monkeypatch.setattr(split_artifacts, "_validate_dataset_bytes", checks)
    monkeypatch.setattr(split_identity_adapter, "_validate_dataset_bytes", checks)
    loaded = _load(
        store,
        native_full_run,
        caller_versions,
        source_frame=native_full_run.source if supplied else None,
    )
    assert len(loaded.train_rows) == 480
    assert parse.call_count == 1
    assert full.call_count == (2 if supplied else 1)
    assert checks.call_count == 2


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
def test_corrupt_full_artifact_rejected_by_supported_reader(
    store, native_full_run, caller_versions, damage
):
    saved = native_full_run
    artifact = saved.artifact.model_copy(deep=True)
    _damage(artifact, damage)
    store.resolve_in_session(saved.session_id, saved.reference).write_text(
        json.dumps(artifact.model_dump(mode="json")), encoding="utf-8"
    )
    with pytest.raises(SessionCorrupted):
        _load(store, saved, caller_versions, source_frame=saved.source)


@pytest.mark.parametrize("damage", ["train_value", "held_out_value", "reordered"])
def test_original_dataset_change_rejected_before_identity_or_analysis(
    store, native_full_run, caller_versions, damage
):
    saved = native_full_run
    changed = saved.source.copy()
    if damage == "reordered":
        changed = changed.iloc[::-1]
    else:
        pos = saved.artifact.train[0] if damage == "train_value" else saved.artifact.test[0]
        changed.iloc[pos, changed.columns.get_loc("budget")] = 999.0
    store.dataset_path(saved.session_id).write_bytes(changed.to_csv(index=False).encode())
    with pytest.raises(ValidationFailed, match="dataset fingerprint"):
        _load(store, saved, caller_versions)


@pytest.mark.parametrize("damage", ["modified", "reordered"])
def test_optional_source_frame_must_match_saved_provenance(
    store, native_full_run, caller_versions, damage
):
    saved = native_full_run
    changed = saved.source.copy()
    if damage == "reordered":
        changed = changed.iloc[::-1]
    else:
        changed.iloc[0, changed.columns.get_loc("budget")] = -999.0
    with pytest.raises(ValidationFailed, match="source dataframe fingerprint"):
        _load(store, saved, caller_versions, source_frame=changed)


def test_duplicate_index_labels_and_defensive_source_snapshot(
    store, native_full_run, caller_versions, monkeypatch
):
    saved = native_full_run
    source = saved.source.copy()
    source.index = pd.Index(["duplicate"] * len(source), name="caller_owned")
    expected = source.iloc[saved.artifact.train].copy()
    validator = split_artifacts._validate_against_frame

    def validate_then_edit(artifact, frame):
        result = validator(artifact, frame)
        if frame.index.name == "caller_owned":
            source.iloc[saved.artifact.train[0], source.columns.get_loc("budget")] = -999.0
        return result

    monkeypatch.setattr(split_artifacts, "_validate_against_frame", validate_then_edit)
    loaded = _load(store, saved, caller_versions, source_frame=source)
    pd.testing.assert_frame_equal(loaded.train_rows, expected)
    _analyze(loaded, saved)
    loaded.train_rows.iloc[0, loaded.train_rows.columns.get_loc("budget")] = 999.0
    with pytest.raises(ValidationFailed, match="fingerprint"):
        _analyze(loaded, saved)


def test_final_byte_recheck_after_identity_context_preparation(
    store, native_full_run, caller_versions, monkeypatch
):
    saved = native_full_run
    fingerprint = split_identity_adapter.fingerprint_dataframe

    def fingerprint_then_change(frame):
        result = fingerprint(frame)
        store.dataset_path(saved.session_id).write_bytes(saved.raw + b"\n")
        return result

    monkeypatch.setattr(split_identity_adapter, "fingerprint_dataframe", fingerprint_then_change)
    with pytest.raises(ValidationFailed, match="dataset fingerprint"):
        _load(store, saved, caller_versions)


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_column", "private_email"),
        ("positive_label", "lost"),
        ("positive_label", "RAW_SECRET_NOT_A_LABEL"),
        ("positive_label", None),
        ("group_column", "row_id"),
        ("time_column", "when"),
    ],
)
def test_trusted_configuration_must_match_saved_semantics(
    store, native_full_run, caller_versions, field, value
):
    saved = native_full_run
    # An unchanged time role is not a mismatch for chronological artifacts.
    if field == "time_column" and saved.artifact.time_column == value:
        value = "other_time"
    config = _config(saved).model_copy(update={field: value})
    with pytest.raises(ValidationFailed) as exc:
        load_full_cohort(store, saved.session_id, saved.run_id, config, **caller_versions)
    assert "RAW_SECRET" not in str(exc.value)


def test_response_configuration_must_belong_to_requested_session(
    store, native_full_run, caller_versions
):
    saved = native_full_run
    response = SessionConfigResponse(
        **_config(saved).model_dump(),
        session_id=store.create(saved.raw).session_id,
        updated_at=datetime.now(UTC),
    )
    with pytest.raises(ValidationFailed, match="another session"):
        load_full_cohort(store, saved.session_id, saved.run_id, response, **caller_versions)


@pytest.mark.parametrize(
    "field,value",
    [
        ("semantics_version", ""),
        ("semantics_version", None),
        ("semantics_version", np.str_("test-v1")),
        ("sufficiency_policy_version", " "),
        ("sufficiency_policy_version", 1),
        ("sufficiency_policy_version", np.str_("test-v1")),
        ("negative_label", "won"),
        ("negative_label", "RAW_SECRET"),
        ("negative_label", 0),
    ],
)
def test_versions_and_explicit_negative_semantics_fail_safely(
    store, native_full_run, caller_versions, field, value
):
    versions = {**caller_versions, field: value}
    with pytest.raises(ValidationFailed) as exc:
        _load(store, native_full_run, versions)
    assert "RAW_SECRET" not in str(exc.value)


@pytest.mark.parametrize("damage", ["unapproved", "pii", "omitted_pii"])
def test_analysis_roles_cannot_bypass_trusted_feature_and_pii_approval(
    store, native_full_run, caller_versions, damage
):
    saved = native_full_run
    loaded = _load(store, saved, caller_versions)
    if damage == "unapproved":
        roles = saved.columns.model_copy(update={"categorical_columns": ("unapproved_text",)})
    elif damage == "pii":
        roles = saved.columns.model_copy(
            update={"categorical_columns": ("private_email",), "personal_data_columns": ()}
        )
    else:
        roles = saved.columns.model_copy(update={"personal_data_columns": ()})
    with pytest.raises(ValidationFailed, match="feature/PII approval"):
        _analyze(loaded, saved, columns=roles)


def test_approval_order_is_incidental_but_selected_roles_change_only_analysis(
    store, native_full_run, caller_versions
):
    saved = native_full_run
    config = _config(saved)
    loaded = _load(store, saved, caller_versions)
    reordered = config.model_copy(update={"confirmed_features": config.confirmed_features[::-1]})
    equivalent = load_full_cohort(
        store, saved.session_id, saved.run_id, reordered, **caller_versions
    )
    first = loaded.analysis_identity(
        saved.columns, saved.options, computation_version="test-eda-v1"
    )
    assert equivalent.identity.sha256 == loaded.identity.sha256
    assert (
        equivalent.analysis_identity(
            saved.columns, saved.options, computation_version="test-eda-v1"
        ).sha256
        == first.sha256
    )
    roles = saved.columns.model_copy(update={"numeric_columns": ("budget",)})
    restricted = config.model_copy(
        update={"confirmed_features": ["budget", *roles.categorical_columns]}
    )
    selected = load_full_cohort(
        store, saved.session_id, saved.run_id, restricted, **caller_versions
    )
    second = selected.analysis_identity(roles, saved.options, computation_version="test-eda-v1")
    assert second.cohort_sha256 == first.cohort_sha256 == selected.identity.sha256
    assert second.sha256 != first.sha256
    assert "confirmed_features" not in selected.identity.canonical_json()


@pytest.mark.parametrize("version", ["", " \t\n", None, True, 1, b"v1", {}, []])
def test_analysis_version_boundary_uses_shared_safe_validation(
    store, native_full_run, caller_versions, version
):
    saved = native_full_run
    loaded = _load(store, saved, caller_versions)
    with pytest.raises(ValidationFailed, match="identity inputs"):
        loaded.analysis_identity(saved.columns, saved.options, computation_version=version)


@pytest.mark.parametrize("policy", [None, DisclosurePolicy(min_cell_count=241)])
def test_disclosure_shared_by_analysis_identity_statistics_and_charts(
    store, native_full_run, caller_versions, policy
):
    saved = native_full_run
    loaded = _load(store, saved, caller_versions)
    original_id, _, _ = _analyze(loaded, saved)
    options = saved.options.model_copy(update={"disclosure": policy})
    identity = loaded.analysis_identity(saved.columns, options, computation_version="test-eda-v1")
    analysis = compute_eda(loaded.train_rows, identity.columns, loaded.context, identity.options)
    if policy is None:
        with pytest.raises(ValidationFailed, match="explicit disclosure policy"):
            build_eda_charts(analysis, identity.options)
        charts = []
    else:
        charts = build_eda_charts(analysis, identity.options)
    assert identity.cohort_sha256 == original_id.cohort_sha256
    assert identity.sha256 != original_id.sha256
    assert identity.disclosure_policy_sha256 == analysis.disclosure_policy_sha256
    assert analysis.conversion_rate is analysis.target_distribution is None
    assert all(
        table.status != "ok"
        for table in analysis.tables
        if table.kind in ("target", "conversion_by_feature")
    )
    if policy is not None:
        _assert_charts_are_released_aggregates(analysis, charts)
    assert not any("240" in text or "50.0%" in text for text in analysis.insights)


def test_eda_only_and_unrelated_config_changes_do_not_recreate_membership(
    store, native_full_run, caller_versions
):
    saved = native_full_run
    config = _config(saved)
    first = load_full_cohort(store, saved.session_id, saved.run_id, config, **caller_versions)
    config.prediction_moment = "different UI description"
    config.k = 10
    second = load_full_cohort(store, saved.session_id, saved.run_id, config, **caller_versions)
    assert first.identity.sha256 == second.identity.sha256
    a, _, _ = _analyze(first, saved)
    b, _, _ = _analyze(first, saved, options=saved.options.model_copy(update={"histogram_bins": 3}))
    assert a.sha256 != b.sha256
    assert a.cohort_sha256 == b.cohort_sha256
    config.confirmed_features.append("unapproved_text")
    config.personal_data_columns.clear()
    with pytest.raises(ValidationFailed):
        _analyze(
            first,
            saved,
            columns=saved.columns.model_copy(update={"categorical_columns": ("unapproved_text",)}),
        )


def test_pure_train_computation_independent_of_in_memory_heldout_mutations(
    store, native_full_run, caller_versions
):
    saved = native_full_run
    loaded = _load(store, saved, caller_versions)
    _, original, charts = _analyze(loaded, saved)
    changed = saved.source.copy()
    changed.loc[saved.artifact.valid + saved.artifact.test, "converted"] = "won"
    changed.loc[saved.artifact.valid + saved.artifact.test, "budget"] = -999.0
    pd.testing.assert_frame_equal(changed.iloc[saved.artifact.train], loaded.train_rows)
    repeated = compute_eda(
        changed.iloc[saved.artifact.train], saved.columns, loaded.context, saved.options
    )
    assert repeated == original
    assert build_eda_charts(repeated, saved.options) == charts


@pytest.mark.parametrize(
    "damage", ["run_identity", "duplicate_train", "out_of_range", "missing_file"]
)
def test_run_reference_and_outer_membership_rejected_by_reader(
    store, native_full_run, caller_versions, damage
):
    saved = native_full_run
    artifact = saved.artifact.model_copy(deep=True)
    requested_run = saved.run_id
    if damage == "run_identity":
        artifact.run_id = new_run_id("random_forest")
    elif damage == "duplicate_train":
        artifact.train[0] = artifact.train[1]
    elif damage == "out_of_range":
        artifact.train[0] = artifact.dataset.rows
    else:
        requested_run = new_run_id("random_forest")
    if damage != "missing_file":
        store.resolve_in_session(saved.session_id, saved.reference).write_text(
            json.dumps(artifact.model_dump(mode="json")), encoding="utf-8"
        )
    with pytest.raises(SessionCorrupted):
        load_full_cohort(store, saved.session_id, requested_run, _config(saved), **caller_versions)


def test_full_excluded_target_membership_is_saved_not_inferred(store, caller_versions):
    frame = pd.DataFrame({"converted": ["lost", "won"] * 400 + [None, None], "amount": range(802)})
    raw = frame.to_csv(index=False).encode()
    source = parse_csv(raw)
    session_id = store.create(raw).session_id
    run_id = new_run_id("logistic_regression")
    result = split.split_dataset(
        source, "converted", seed=42, full_level=True, positive_label="won"
    )
    split_artifacts.save_split_artifact(store, session_id, run_id, result)
    config = SessionConfigRequest(
        target_column="converted",
        positive_label="won",
        prediction_moment="test",
        confirmed_features=["amount"],
    )
    loaded = load_full_cohort(store, session_id, run_id, config, **caller_versions)
    assert loaded.identity.membership.excluded_positions == (800, 801)
    assert not set(loaded.identity.membership.train).intersection((800, 801))
    assert loaded.train_rows.converted.notna().all()
    assert loaded.identity.dataset.rows == 802


@pytest.mark.parametrize(
    "kind,saved_positive,configured_positive,expected_negative",
    [
        ("integer", "1", "1.0", "0"),
        ("float", "1", "1.0", "0"),
        ("fractional", "3.5", "3.50", "2.5"),
        ("boolean", "true", "TRUE", "False"),
        ("text", "won", "won", "lost"),
        ("numeric_text", "won", "won", "0.00"),
        ("boolean_text", "won", "won", "false"),
    ],
)
@pytest.mark.parametrize("missing_target", [False, True])
def test_real_source_label_resolution_uses_existing_matching_semantics(
    store,
    caller_versions,
    kind,
    saved_positive,
    configured_positive,
    expected_negative,
    missing_target,
):
    labels = {
        "integer": [0, 1],
        "float": [0.0, 1.0],
        "fractional": [2.5, 3.5],
        "boolean": [False, True],
        "text": ["lost", "won"],
        "numeric_text": ["0.00", "won"],
        "boolean_text": ["false", "won"],
    }[kind]
    frame = pd.DataFrame({"converted": labels * 400, "amount": range(800)})
    if kind == "float":
        # CSV keeps decimal representation, and the loader verifies its parsed dtype.
        assert frame.converted.dtype == "float64"
    if missing_target:
        if kind == "boolean":
            frame["converted"] = frame.converted.astype(object)
        frame.loc[len(frame)] = {"converted": None, "amount": len(frame)}
    raw = frame.to_csv(index=False).encode()
    source = parse_csv(raw)
    session_id = store.create(raw).session_id
    run_id = new_run_id("logistic_regression")
    result = split.split_dataset(
        source, "converted", seed=42, full_level=True, positive_label=saved_positive
    )
    split_artifacts.save_split_artifact(store, session_id, run_id, result)
    config = SessionConfigRequest(
        target_column="converted",
        positive_label=configured_positive,
        prediction_moment="test",
        confirmed_features=["amount"],
    )
    loaded = load_full_cohort(store, session_id, run_id, config, **caller_versions)
    assert loaded.identity.target.positive_label == saved_positive
    assert loaded.identity.target.negative_label == expected_negative
    assert loaded.identity.membership.train == tuple(result["train"])
    original = store.resolve_in_session(session_id, f"runs/{run_id}/split.json").read_bytes()
    aliases = {
        "integer": ["0", "0.00", "-0.0", "+0e0"],
        "float": ["0", "0.00", "-0.0", "+0e0"],
        "fractional": ["2.5", "2.50", "25e-1"],
        "boolean": ["False", "false", "FALSE"],
        "text": ["lost"],
        "numeric_text": ["0.00"],
        "boolean_text": ["false"],
    }[kind]
    for alias in aliases:
        equivalent = load_full_cohort(
            store, session_id, run_id, config, **caller_versions, negative_label=alias
        )
        assert equivalent.identity.sha256 == loaded.identity.sha256
        assert equivalent.identity.target.negative_label == expected_negative
    invalid = {
        "integer": ["1", "false", "zero"],
        "float": ["1", "false", "zero"],
        "fractional": ["2", "3.5", "2.50001"],
        "boolean": ["0", "true", "false "],
        "text": ["LOST", "won", "0"],
        "numeric_text": ["0", "0.0", "won"],
        "boolean_text": ["False", "FALSE", "0"],
    }[kind]
    for different in invalid:
        with pytest.raises(ValidationFailed, match="negative-label semantics"):
            load_full_cohort(
                store, session_id, run_id, config, **caller_versions, negative_label=different
            )
    assert (
        store.resolve_in_session(session_id, f"runs/{run_id}/split.json").read_bytes() == original
    )
