"""Actual merged Full reader -> production A2 adapter with explicit caller version tags."""

from __future__ import annotations

import json
from copy import copy

import pandas as pd
import pytest
from pydantic import ValidationError

from app.config.thresholds import get_thresholds
from app.core.errors import ValidationFailed
from app.data import split, split_artifacts
from app.data.split_identity import CohortIdentity
from app.data.split_identity_adapter import load_full_cohort
from app.ml.storage import new_run_id
from app.schemas.workflow import SessionConfigRequest
from tests.test_analysis_identity import _eda
from tests.test_analysis_identity import cohort_payload as cohort_payload
from tests.test_full_train_recovery import native_full_run as native_full_run


def _config(saved):
    return SessionConfigRequest(
        target_column=saved.columns.target_column,
        positive_label=saved.columns.positive_label,
        prediction_moment="before contact (synthetic test)",
        confirmed_features=list(
            (*saved.columns.numeric_columns, *saved.columns.categorical_columns)
        ),
        personal_data_columns=list(saved.columns.personal_data_columns),
        group_column=saved.columns.group_column,
        time_column=saved.columns.time_column,
    )


def _from_saved(store, saved, **versions):
    return load_full_cohort(
        store,
        saved.session_id,
        saved.run_id,
        _config(saved),
        source_frame=saved.source,
        **versions,
    ).identity


@pytest.fixture
def caller_versions(cohort_payload):
    # Reuse explicit existing unit-test inputs; do not infer or approve production tags.
    return {
        "semantics_version": cohort_payload["target"]["semantics_version"],
        "sufficiency_policy_version": cohort_payload["policy"]["sufficiency"]["policy_version"],
    }


def _identity(store, saved, versions):
    return _from_saved(store, saved, negative_label=saved.columns.negative_label, **versions)


def test_actual_saved_full_payload_membership_policy_and_eda_link(
    store, native_full_run, caller_versions
):
    saved = native_full_run
    artifact = saved.artifact
    identity = _identity(store, saved, caller_versions)
    for name in ("train", "valid", "test", "excluded_positions", "calibration", "selection"):
        assert getattr(identity.membership, name) == tuple(getattr(artifact, name))
    assert identity.dataset.sha256 == artifact.dataset.sha256
    assert identity.dataset.source_dataframe_sha256 == artifact.source_dataframe_sha256
    assert identity.policy.seed == artifact.seed
    assert identity.policy.ratios.model_dump() == artifact.requested_ratios
    assert identity.policy.calibration_fraction_of_valid == 0.5
    assert identity.policy.missing_target_policy == "exclude"
    assert identity.policy.duplicate_policy == "reject_exact_cross_partition"
    assert (
        identity.policy.sufficiency.min_positive
        == identity.policy.sufficiency.min_negative
        == artifact.full_level_thresholds["min_split_class_count"]
    )
    assert identity.policy.sufficiency.min_groups == (
        artifact.full_level_thresholds["min_split_groups"] if artifact.group_column else None
    )
    assert identity.policy.sufficiency.min_total_rows is None
    assert identity.policy.sufficiency.min_total_positive is None
    assert identity.policy.sufficiency.min_total_negative is None
    rows = split_artifacts.load_effective_rows(store, saved.session_id, saved.run_id)
    for name, frame in rows.items():
        assert len(frame) == artifact.effective_partition_sizes[name]
        assert (
            int(frame.converted.eq(saved.columns.positive_label).sum())
            == artifact.effective_class_balance[name]["1"]
        )
        assert (
            int(frame.converted.eq(saved.columns.negative_label).sum())
            == artifact.effective_class_balance[name]["0"]
        )
    # Existing unit-test factory supplies its explicit test computation version. The saved
    # artifact does not contain an approved production computation-version decision.
    analysis_id = _eda(identity, saved.columns, saved.options)
    assert analysis_id.cohort_sha256 == identity.sha256
    assert CohortIdentity.model_validate_json(identity.canonical_json()).sha256 == identity.sha256


def test_saved_thresholds_are_not_replaced_by_current_defaults(
    store, native_full_run, caller_versions, monkeypatch
):
    saved = native_full_run
    identity = _identity(store, saved, caller_versions)
    changed = get_thresholds().model_copy(
        update={"min_split_class_count": 100_000, "min_split_groups": 100_000}
    )
    monkeypatch.setattr(split, "get_thresholds", lambda: changed)
    assert _identity(store, saved, caller_versions).sha256 == identity.sha256


def test_actual_nondefault_seed_ratios_and_positions_are_bound(
    store, native_full_run, caller_versions
):
    saved = native_full_run
    original = _identity(store, saved, caller_versions)
    changed = copy(saved)
    changed.run_id = new_run_id("logistic_regression")
    result = split.split_dataset(
        saved.source,
        "converted",
        seed=7,
        group_column=saved.artifact.group_column,
        time_column=saved.artifact.time_column,
        ratios=split.SplitRatios(0.5, 0.25, 0.25),
        full_level=True,
        positive_label=saved.columns.positive_label,
    )
    changed.reference = split_artifacts.save_split_artifact(
        store, saved.session_id, changed.run_id, result
    )
    changed.artifact = split_artifacts.load_split_artifact(store, saved.session_id, changed.run_id)
    identity = _identity(store, changed, caller_versions)
    assert identity.policy.seed == 7
    assert identity.policy.ratios.model_dump() == {"train": 0.5, "valid": 0.25, "test": 0.25}
    assert identity.sha256 != original.sha256
    assert identity.membership.train == tuple(changed.artifact.train)
    assert identity.membership.calibration == tuple(changed.artifact.calibration)


@pytest.mark.parametrize("field", ["semantics_version", "policy_version", "negative_label"])
def test_missing_caller_semantics_or_policy_tags_are_not_fabricated(
    store, native_full_run, caller_versions, field
):
    saved = native_full_run
    assert not {"semantics_version", "policy_version", "negative_label"}.intersection(
        type(saved.artifact).model_fields
    )
    payload = _identity(store, saved, caller_versions).canonical_payload()
    if field == "policy_version":
        del payload["policy"]["sufficiency"][field]
    else:
        del payload["target"][field]
    with pytest.raises(ValidationError):
        CohortIdentity.model_validate(payload)


def test_explicit_negative_label_must_match_verified_class(store, native_full_run, caller_versions):
    with pytest.raises(ValidationFailed, match="negative-label semantics"):
        _from_saved(store, native_full_run, negative_label="not-observed", **caller_versions)


def test_missing_historical_inner_membership_is_not_reconstructed(
    store, native_full_run, caller_versions, monkeypatch
):
    saved = native_full_run
    before = saved.source.copy(deep=True)
    payload = saved.artifact.model_dump(mode="json")
    for name in split_artifacts.FULL_ARTIFACT_FIELDS:
        payload.pop(name)
    store.resolve_in_session(saved.session_id, saved.reference).write_text(
        json.dumps(payload), encoding="utf-8"
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Missing saved membership must never be reconstructed.")

    monkeypatch.setattr(split, "split_dataset", forbidden)
    monkeypatch.setattr(split, "partition_validation", forbidden)
    with pytest.raises(ValidationFailed, match="saved calibration and selection membership"):
        _identity(store, saved, caller_versions)
    pd.testing.assert_frame_equal(saved.source, before)
