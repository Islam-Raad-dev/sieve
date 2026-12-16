"""Pure identity structure/serialization; these synthetic payloads confer no authority."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import subprocess
import sys
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from app.data.eda_charts import build_eda_charts
from app.data.eda_core import compute_eda
from app.data.eda_identity import EDAAnalysisIdentity
from app.data.eda_types import (
    DisclosurePolicy,
    EdaColumns,
    EdaContext,
    EdaOptions,
    disclosure_policy_digest,
    membership_digest,
)
from app.data.split import fingerprint_dataframe
from app.data.split_artifacts import load_split_artifact, load_train_rows
from app.data.split_identity import CohortIdentity, VersionedIdentity, _canonical_json
from tests.test_split_train_recovery import RUN_ID
from tests.test_split_train_recovery import saved as saved


@pytest.fixture
def cohort_payload():
    return {
        "dataset": {
            "sha256": "a" * 64,
            "source_dataframe_sha256": "b" * 64,
            "rows": 100,
            "columns": 8,
        },
        "target": {
            "target_column": "converted",
            "positive_label": "won",
            "negative_label": "lost",
            "semantics_version": "test-label-v1",
        },
        "policy": {
            "level": "outer",
            "strategy": "stratified",
            "algorithm_version": "test-split-v1",
            "seed": 42,
            "sufficiency": {
                "policy_version": "test-minimums-v1",
                "min_positive": 1,
                "min_negative": 1,
            },
        },
        "membership": {
            "train": tuple(range(60)),
            "valid": tuple(range(60, 80)),
            "test": tuple(range(80, 100)),
        },
    }


@pytest.fixture
def cohort(cohort_payload):
    return CohortIdentity.model_validate(cohort_payload)


@pytest.fixture
def columns():
    return EdaColumns(
        target_column="converted",
        positive_label="won",
        negative_label="lost",
        numeric_columns=("x", "z"),
        categorical_columns=("source",),
        personal_data_columns=("private_email",),
        excluded_columns=("notes",),
    )


@pytest.fixture
def options():
    # Explicit synthetic limits and disclosure minimum, not production policy defaults.
    return EdaOptions(
        histogram_bins=4,
        top_categories=3,
        max_rows=1000,
        max_features=10,
        max_input_cells=100_000,
        max_categories=20,
        max_correlation_pairs=10,
        max_charts=50,
        max_output_bytes=200_000,
        max_label_chars=80,
        disclosure=DisclosurePolicy(min_cell_count=2),
    )


def _eda(cohort, columns, options, version="test-eda-v1"):
    return EDAAnalysisIdentity.from_cohort(
        cohort,
        columns,
        options,
        computation_version=version,
    )


def test_signed_zero_is_normalized_recursively_without_scalar_coercion():
    negative = {"nested": [{"value": -0.0}, (1.25, -0.0)]}
    positive = {"nested": [{"value": 0.0}, (1.25, 0.0)]}
    assert _canonical_json(negative) == _canonical_json(positive)
    assert (
        hashlib.sha256(_canonical_json(negative).encode()).digest()
        == hashlib.sha256(_canonical_json(positive).encode()).digest()
    )
    assert len({_canonical_json(value) for value in (0, 0.0, False, "0.0")}) == 4
    assert _canonical_json((1.25, -1.25)) == "[1.25,-1.25]"
    # Canonicalization does not mutate a caller's original container.
    assert str(negative["nested"][0]["value"]) == "-0.0"


def test_versioned_model_signed_zero_hash_and_roundtrip_are_stable():
    class NumericIdentity(VersionedIdentity):
        values: list[float]

    first = NumericIdentity(values=[-0.0, 1.25])
    second = NumericIdentity(values=[0.0, 1.25])
    assert first.sha256 == second.sha256
    assert first.canonical_payload() == second.canonical_payload()
    assert "-0.0" not in first.canonical_json()
    assert NumericIdentity.model_validate_json(first.canonical_json()).sha256 == second.sha256


@pytest.mark.parametrize("field", ["semantic", "sufficiency", "algorithm", "analysis"])
@pytest.mark.parametrize(
    "value",
    [
        "",
        " \t\r\n",
        "\u00a0",
        "\u2003",
        None,
        True,
        1,
        1.0,
        b"v1",
        [],
        {},
        np.nan,
        np.inf,
        np.str_("test-v1"),
    ],
)
def test_all_identity_version_fields_reject_blank_or_malformed_inputs(
    cohort_payload, cohort, columns, options, field, value
):
    with pytest.raises(ValidationError):
        if field == "analysis":
            _eda(cohort, columns, options, value)
        else:
            if field == "semantic":
                cohort_payload["target"]["semantics_version"] = value
            elif field == "sufficiency":
                cohort_payload["policy"]["sufficiency"]["policy_version"] = value
            else:
                cohort_payload["policy"]["algorithm_version"] = value
            CohortIdentity.model_validate(cohort_payload)


@pytest.mark.parametrize("version", ["test-v1", "v2.0/labels", "版本-1", " v1 "])
def test_valid_version_identifiers_are_preserved(cohort_payload, columns, options, version):
    cohort_payload["target"]["semantics_version"] = version
    cohort_payload["policy"]["algorithm_version"] = version
    cohort_payload["policy"]["sufficiency"]["policy_version"] = version
    cohort = CohortIdentity.model_validate(cohort_payload)
    assert cohort.target.semantics_version == version
    assert cohort.policy.algorithm_version == version
    assert cohort.policy.sufficiency.policy_version == version
    assert _eda(cohort, columns, options, version).computation_version == version


def test_feature_selection_is_analysis_only_and_preserves_meaningful_order(
    cohort, cohort_payload, columns, options
):
    first = _eda(cohort, columns.model_copy(update={"numeric_columns": ("x",)}), options)
    second = _eda(cohort, columns.model_copy(update={"numeric_columns": ("z",)}), options)
    assert first.cohort_sha256 == second.cohort_sha256 == cohort.sha256
    assert first.sha256 != second.sha256
    # JSON arrays and Python tuples express the same ordered role selection.
    equivalent = EdaColumns.model_validate_json(columns.model_dump_json())
    assert _eda(cohort, equivalent, options).sha256 == _eda(cohort, columns, options).sha256
    reordered = columns.model_copy(update={"numeric_columns": ("z", "x")})
    assert _eda(cohort, reordered, options).sha256 != _eda(cohort, columns, options).sha256
    # Actual row membership remains a cohort-level change, independent of selected features.
    cohort_payload["membership"]["train"] = (80, *range(1, 60))
    cohort_payload["membership"]["test"] = (0, *range(81, 100))
    changed = CohortIdentity.model_validate(cohort_payload)
    assert changed.sha256 != cohort.sha256
    assert _eda(changed, columns, options).cohort_sha256 != first.cohort_sha256


def test_canonical_json_reference_order_unicode_and_domain_separation(cohort, columns, options):
    reference = '{"a":[2,1],"z":"\\u00e9"}'
    assert _canonical_json({"z": "é", "a": [2, 1]}) == reference
    assert _canonical_json({"a": [2, 1], "z": "é"}) == reference
    assert _canonical_json({"a": [1, 2], "z": "é"}) != reference
    analysis = _eda(cohort, columns, options)
    assert cohort.canonical_payload()["domain"] == "sieve.cohort-identity"
    assert analysis.canonical_payload()["domain"] == "sieve.eda-analysis-identity"
    assert analysis.sha256 != cohort.sha256
    for identity in (cohort, analysis):
        payload = identity.canonical_payload()
        assert payload["format_version"] == 1
        assert payload["hash_algorithm"] == "sha256"
        assert payload["canonicalization"] == "sieve-python-json-v1"
        assert identity.sha256 == hashlib.sha256(identity.canonical_json().encode()).hexdigest()


def test_resolved_defaults_and_json_roundtrip_are_stable(cohort, cohort_payload, columns, options):
    resolved = cohort.canonical_payload()
    assert resolved["policy"]["ratios"] == {"train": 0.6, "valid": 0.2, "test": 0.2}
    assert resolved["policy"]["group_column"] is resolved["policy"]["time_column"] is None
    assert resolved["policy"]["missing_target_policy"] == "exclude"
    assert resolved["membership"]["excluded_positions"] == ()
    assert resolved["dataset"]["dataframe_fingerprint_version"] == "sieve-frame-v1"
    assert CohortIdentity.model_validate(resolved).sha256 == cohort.sha256
    assert CohortIdentity.model_validate_json(cohort.model_dump_json()).sha256 == cohort.sha256
    assert CohortIdentity.model_validate(cohort_payload).sha256 == cohort.sha256
    analysis = _eda(cohort, columns, options)
    assert (
        EDAAnalysisIdentity.model_validate_json(analysis.model_dump_json()).sha256
        == analysis.sha256
    )


def test_hashes_are_repeatable_in_fresh_processes(cohort):
    code = (
        "import sys; from app.data.split_identity import CohortIdentity; "
        "print(CohortIdentity.model_validate_json(sys.stdin.read()).sha256)"
    )
    for seed in ("1", "999"):
        result = subprocess.run(
            [sys.executable, "-B", "-c", code],
            input=cohort.canonical_json(),
            text=True,
            capture_output=True,
            check=True,
            timeout=60,
            env={**os.environ, "PYTHONHASHSEED": seed},
        )
        assert result.stdout.strip() == cohort.sha256


@pytest.mark.parametrize(
    "field,value",
    [
        ("format_version", 2),
        ("format_version", True),
        ("hash_algorithm", "md5"),
        ("canonicalization", "other-json"),
        ("domain", "sieve.eda-analysis-identity"),
    ],
)
def test_wrong_versions_and_domains_are_rejected(cohort_payload, field, value):
    with pytest.raises(ValidationError):
        CohortIdentity.model_validate({**cohort_payload, field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("disclosure_policy_version", 2),
        ("disclosure_policy_sha256", "0" * 64),
    ],
)
def test_disclosure_fields_cannot_disagree_with_options(cohort, columns, options, field, value):
    payload = _eda(cohort, columns, options).canonical_payload()
    payload[field] = value
    with pytest.raises(ValidationError):
        EDAAnalysisIdentity.model_validate(payload)


def test_canonical_payload_roundtrips(cohort, columns, options):
    analysis = _eda(cohort, columns, options)
    assert CohortIdentity.model_validate_json(cohort.canonical_json()).sha256 == cohort.sha256
    assert (
        EDAAnalysisIdentity.model_validate_json(analysis.canonical_json()).sha256 == analysis.sha256
    )


def test_nested_object_key_order_does_not_affect_identity(cohort_payload, columns, options):
    def reverse_keys(value):
        if isinstance(value, dict):
            return {key: reverse_keys(value[key]) for key in reversed(value)}
        return value

    first = CohortIdentity.model_validate(cohort_payload)
    second = CohortIdentity.model_validate(reverse_keys(cohort_payload))
    assert first.canonical_json() == second.canonical_json()
    analysis = _eda(first, columns, options)
    assert (
        EDAAnalysisIdentity.model_validate(reverse_keys(analysis.model_dump())).sha256
        == analysis.sha256
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("sha256", "c" * 64),
        ("source_dataframe_sha256", "d" * 64),
        ("columns", 9),
    ],
)
def test_dataset_provenance_changes_cohort(cohort, cohort_payload, field, value):
    cohort_payload["dataset"][field] = value
    assert CohortIdentity.model_validate(cohort_payload).sha256 != cohort.sha256


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_column", "result"),
        ("positive_label", "yes"),
        ("negative_label", "no"),
        ("semantics_version", "test-label-v2"),
    ],
)
def test_target_semantics_changes_cohort(cohort, cohort_payload, field, value):
    cohort_payload["target"][field] = value
    assert CohortIdentity.model_validate(cohort_payload).sha256 != cohort.sha256


@pytest.mark.parametrize(
    "change",
    [
        "seed",
        "algorithm_version",
        "ratios",
        "minimums",
        "minimum_version",
        "total_rows",
        "total_positive",
        "total_negative",
        "group",
        "chronological",
        "full",
    ],
)
def test_effective_split_policy_changes_cohort(cohort, cohort_payload, change):
    policy = cohort_payload["policy"]
    if change == "seed":
        policy["seed"] = 43
    elif change == "algorithm_version":
        policy["algorithm_version"] = "test-split-v2"
    elif change == "ratios":
        policy["ratios"] = {"train": 0.5, "valid": 0.25, "test": 0.25}
    elif change == "minimums":
        policy["sufficiency"]["min_positive"] = 2
    elif change == "minimum_version":
        policy["sufficiency"]["policy_version"] = "test-minimums-v2"
    elif change.startswith("total_"):
        policy["sufficiency"]["min_" + change] = 2
    elif change == "group":
        policy.update(strategy="group", group_column="account_id")
        policy["sufficiency"]["min_groups"] = 5
    elif change == "chronological":
        policy.update(strategy="chronological", time_column="when")
    else:
        policy["level"] = "full"
        cohort_payload["membership"].update(
            calibration=tuple(range(60, 70)),
            selection=tuple(range(70, 80)),
        )
    changed = CohortIdentity.model_validate(cohort_payload)
    assert changed.sha256 != cohort.sha256
    if change == "full":
        assert changed.canonical_payload()["policy"]["calibration_fraction_of_valid"] == 0.5


@pytest.mark.parametrize("partition", ["train", "valid", "test"])
def test_saved_membership_order_changes_cohort(cohort, cohort_payload, partition):
    cohort_payload["membership"][partition] = cohort_payload["membership"][partition][::-1]
    assert CohortIdentity.model_validate(cohort_payload).sha256 != cohort.sha256


def test_saved_membership_reassignment_and_exclusion_change_cohort(cohort, cohort_payload):
    members = cohort_payload["membership"]
    members["train"] = (*members["train"][:-1], 80)
    members["test"] = (59, *members["test"][1:])
    assert CohortIdentity.model_validate(cohort_payload).sha256 != cohort.sha256
    members["train"] = members["train"][:-1]
    members["excluded_positions"] = (80,)
    assert CohortIdentity.model_validate(cohort_payload).sha256 != cohort.sha256


def test_dataset_row_count_is_bound_with_complete_membership(cohort, cohort_payload):
    cohort_payload["dataset"]["rows"] = 101
    cohort_payload["membership"]["excluded_positions"] = (100,)
    assert CohortIdentity.model_validate(cohort_payload).sha256 != cohort.sha256


@pytest.mark.parametrize("field", ["min_negative", "min_groups"])
def test_individual_group_validity_threshold_is_bound(cohort_payload, field):
    policy = cohort_payload["policy"]
    policy.update(strategy="group", group_column="account_id")
    policy["sufficiency"]["min_groups"] = 5
    first = CohortIdentity.model_validate(cohort_payload)
    policy["sufficiency"][field] += 1
    assert CohortIdentity.model_validate(cohort_payload).sha256 != first.sha256


@pytest.mark.parametrize(
    "strategy,field", [("group", "group_column"), ("chronological", "time_column")]
)
def test_selected_split_column_name_is_bound(cohort_payload, strategy, field):
    policy = cohort_payload["policy"]
    policy.update(strategy=strategy, **{field: "first"})
    if strategy == "group":
        policy["sufficiency"]["min_groups"] = 5
    first = CohortIdentity.model_validate(cohort_payload)
    policy[field] = "second"
    assert CohortIdentity.model_validate(cohort_payload).sha256 != first.sha256


def test_full_inner_membership_is_bound_without_altering_outer(cohort_payload):
    cohort_payload["policy"]["level"] = "full"
    cohort_payload["membership"].update(
        calibration=tuple(range(60, 70)),
        selection=tuple(range(70, 80)),
    )
    first = CohortIdentity.model_validate(cohort_payload)
    cohort_payload["membership"].update(
        calibration=tuple(range(70, 80)), selection=tuple(range(60, 70))
    )
    second = CohortIdentity.model_validate(cohort_payload)
    assert first.sha256 != second.sha256
    assert first.membership.valid == second.membership.valid
    assert first.membership.train == second.membership.train
    assert first.membership.test == second.membership.test
    cohort_payload["policy"]["calibration_fraction_of_valid"] = 0.4
    assert CohortIdentity.model_validate(cohort_payload).sha256 != second.sha256


@pytest.mark.parametrize(
    "field,value",
    [
        ("histogram_bins", 5),
        ("top_categories", 4),
        ("max_rows", 2000),
        ("max_features", 11),
        ("max_input_cells", 200_000),
        ("max_categories", 21),
        ("max_correlation_pairs", 11),
        ("max_charts", 51),
        ("max_output_bytes", 300_000),
        ("max_label_chars", 90),
        ("disclosure", DisclosurePolicy(min_cell_count=3)),
        ("disclosure", None),
    ],
)
def test_eda_settings_invalidate_only_analysis(cohort, columns, options, field, value):
    source_hash = cohort.sha256
    first = _eda(cohort, columns, options)
    changed = options.model_copy(update={field: value})
    second = _eda(cohort, columns, changed)
    assert second.sha256 != first.sha256
    assert first.cohort_sha256 == second.cohort_sha256 == source_hash == cohort.sha256
    disclosure = second.canonical_payload()
    assert disclosure["disclosure_policy_sha256"] == disclosure_policy_digest(changed.disclosure)
    assert disclosure["disclosure_policy_version"] == (
        1 if changed.disclosure is not None else None
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("numeric_columns", ("z", "x")),
        ("numeric_columns", ("x",)),
        ("categorical_columns", ()),
        ("personal_data_columns", ("other_pii",)),
        ("excluded_columns", ("other_exclusion",)),
    ],
)
def test_approved_feature_order_roles_and_exclusions_bind_analysis(
    cohort, columns, options, field, value
):
    first = _eda(cohort, columns, options)
    second = _eda(cohort, columns.model_copy(update={field: value}), options)
    assert first.sha256 != second.sha256
    assert first.cohort_sha256 == second.cohort_sha256 == cohort.sha256


def test_computation_version_and_new_cohort_invalidate_analysis(
    cohort, cohort_payload, columns, options
):
    first = _eda(cohort, columns, options)
    assert _eda(cohort, columns, options, "test-eda-v2").sha256 != first.sha256
    cohort_payload["policy"]["seed"] = 101
    second = _eda(CohortIdentity.model_validate(cohort_payload), columns, options)
    assert second.cohort_sha256 != first.cohort_sha256
    assert second.sha256 != first.sha256


def test_unrelated_model_and_ui_inputs_are_outside_both_interfaces(
    cohort_payload, columns, options
):
    session = {"cohort": cohort_payload, "model": {"C": 1.0}, "ui": {"theme": "light"}}
    first = CohortIdentity.model_validate(session["cohort"])
    first_analysis = _eda(first, columns, options)
    session.update(model={"C": 0.1, "n_estimators": 400}, ui={"theme": "dark", "tab": "models"})
    second = CohortIdentity.model_validate(session["cohort"])
    assert first.sha256 == second.sha256
    assert first_analysis.sha256 == _eda(second, columns, options).sha256
    with pytest.raises(ValidationError):
        CohortIdentity.model_validate({**cohort_payload, "model": session["model"]})


@pytest.mark.parametrize(
    "invalid",
    [
        float("nan"),
        float("inf"),
        -float("inf"),
        complex(1, 2),
        np.complex64(1 + 2j),
        np.int64(42),
        np.float64(0.6),
        Decimal("0.6"),
        Fraction(1, 3),
        b"42",
        {1, 2},
        Path("private"),
        object(),
    ],
)
def test_unsupported_values_are_rejected_before_hashing(cohort_payload, invalid):
    cohort_payload["policy"]["seed"] = invalid
    with pytest.raises(ValidationError):
        CohortIdentity.model_validate(cohort_payload)


@pytest.mark.parametrize("invalid", [True, "42", 42.0, -1, 2**32])
def test_seed_is_explicit_strict_and_bounded(cohort_payload, invalid):
    cohort_payload["policy"]["seed"] = invalid
    with pytest.raises(ValidationError):
        CohortIdentity.model_validate(cohort_payload)


@pytest.mark.parametrize(
    "damage",
    [
        "duplicate",
        "negative",
        "out_of_range",
        "boolean",
        "float",
        "string",
        "empty",
        "overlap",
        "missing",
        "one_inner",
        "overlapping_inner",
        "wrong_inner",
        "full_without_inner",
    ],
)
def test_invalid_membership_is_rejected(cohort_payload, damage):
    members = cohort_payload["membership"]
    if damage in {"duplicate", "negative", "out_of_range", "boolean", "float", "string", "overlap"}:
        replacement = {
            "duplicate": 1,
            "negative": -1,
            "out_of_range": 100,
            "boolean": True,
            "float": 0.0,
            "string": "0",
            "overlap": 60,
        }[damage]
        members["train"] = (replacement, *members["train"][1:])
    elif damage == "empty":
        members["train"] = ()
    elif damage == "missing":
        members["train"] = members["train"][1:]
    else:
        cohort_payload["policy"]["level"] = "full"
        if damage != "full_without_inner":
            members["calibration"] = tuple(range(60, 70))
        if damage == "overlapping_inner":
            members["selection"] = tuple(range(65, 80))
        if damage == "wrong_inner":
            members["selection"] = tuple(range(70, 79))
    with pytest.raises(ValidationError):
        CohortIdentity.model_validate(cohort_payload)


@pytest.mark.parametrize(
    "change",
    [
        "both_columns",
        "strategy",
        "group_without_minimum",
        "irrelevant_minimum",
        "basic",
        "missing_seed",
        "missing_sufficiency",
        "bad_ratios",
        "missing_target_policy",
        "inner_on_outer",
    ],
)
def test_unresolved_or_inconsistent_policy_is_rejected(cohort_payload, change):
    policy = cohort_payload["policy"]
    if change == "both_columns":
        policy.update(group_column="account", time_column="when")
    elif change == "strategy":
        policy["strategy"] = "group"
    elif change == "group_without_minimum":
        policy.update(strategy="group", group_column="account")
    elif change == "irrelevant_minimum":
        policy["sufficiency"]["min_groups"] = 5
    elif change == "basic":
        policy["level"] = "basic"
    elif change == "missing_seed":
        del policy["seed"]
    elif change == "missing_sufficiency":
        del policy["sufficiency"]
    elif change == "bad_ratios":
        policy["ratios"] = {"train": 0.6, "valid": 0.3, "test": 0.2}
    elif change == "missing_target_policy":
        policy["missing_target_policy"] = "impute"
    else:
        policy["calibration_fraction_of_valid"] = 0.5
    with pytest.raises(ValidationError):
        CohortIdentity.model_validate(cohort_payload)


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_column", "wrong"),
        ("positive_label", "yes"),
        ("negative_label", "no"),
        ("group_column", "account"),
        ("time_column", "when"),
    ],
)
def test_eda_factory_rejects_cohort_role_mismatch(cohort, columns, options, field, value):
    with pytest.raises(ValueError, match="do not match"):
        _eda(cohort, columns.model_copy(update={field: value}), options)


@pytest.mark.parametrize("value", [True, "4", float("inf"), np.int64(4)])
def test_eda_options_revalidated_without_coercion(cohort, columns, options, value):
    with pytest.raises((ValidationError, ValueError)):
        _eda(cohort, columns, options.model_copy(update={"histogram_bins": value}))


def test_identity_payloads_are_detached_immutable_and_revalidate_bypasses(cohort, columns, options):
    original = cohort.sha256
    payload = cohort.canonical_payload()
    payload["policy"]["seed"] = 99
    assert cohort.sha256 == original
    with pytest.raises(ValidationError):
        cohort.policy.seed = 99
    with pytest.raises(ValidationError):
        _ = cohort.model_copy(update={"format_version": True}).sha256
    analysis = _eda(cohort, columns, options)
    with pytest.raises(ValidationError):
        _ = analysis.model_copy(update={"cohort_format_version": 2}).sha256
    with pytest.raises(ValueError):
        _ = cohort.model_copy(update={"unknown": object()}).sha256
    with pytest.raises(ValueError):
        _ = cohort.model_copy(
            update={"policy": cohort.policy.model_copy(update={"unknown": object()})}
        ).sha256
    bad = deepcopy(payload)
    bad["policy"]["seed"] = bad
    with pytest.raises(ValidationError):
        CohortIdentity.model_validate(bad)
    with pytest.raises(ValueError):
        _canonical_json({1: "non-text-key"})


def test_existing_saved_run_to_identity_to_eda_does_not_change_recovery_or_signatures(store, saved):
    artifact = load_split_artifact(store, saved.session_id, RUN_ID)
    before = saved.path.read_bytes()
    cohort = CohortIdentity(
        dataset={
            **artifact.dataset.model_dump(),
            "source_dataframe_sha256": artifact.source_dataframe_sha256,
        },
        target={
            "target_column": artifact.target_column,
            "positive_label": "1",
            "negative_label": "0",
            "semantics_version": "test-existing-labels-v1",
        },
        policy={
            "level": "outer",
            "strategy": artifact.split_strategy,
            "algorithm_version": artifact.algorithm_version,
            "seed": artifact.seed,
            "ratios": artifact.requested_ratios,
            "sufficiency": {
                "policy_version": "test-existing-validity-v1",
                "min_positive": 1,
                "min_negative": 1,
            },
        },
        membership={
            name: tuple(getattr(artifact, name))
            for name in ("train", "valid", "test", "excluded_positions")
        },
    )
    train = load_train_rows(store, saved.session_id, RUN_ID)
    columns = EdaColumns(
        target_column="converted",
        positive_label="1",
        negative_label="0",
        numeric_columns=("signal",),
        excluded_columns=("row_id", "account_id", "when"),
    )
    options = EdaOptions(
        histogram_bins=2,
        top_categories=2,
        max_rows=100,
        max_features=5,
        max_input_cells=1000,
        max_categories=20,
        max_correlation_pairs=5,
        max_charts=15,
        max_output_bytes=100_000,
        max_label_chars=80,
        disclosure=DisclosurePolicy(min_cell_count=2),
    )
    context = EdaContext(
        session_id=saved.session_id,
        cohort="train",
        dataset_sha256=artifact.dataset.sha256,
        analyzed_dataframe_sha256=fingerprint_dataframe(train),
        membership_sha256=membership_digest(tuple(artifact.train)),
        source_rows=artifact.dataset.rows,
        original_positions=tuple(artifact.train),
        run_id=RUN_ID,
        split_artifact_ref=f"runs/{RUN_ID}/split.json",
    )
    first = compute_eda(train, columns, context, options)
    first_charts = build_eda_charts(first, options)
    identity = _eda(cohort, columns, options)
    assert identity.cohort_sha256 == cohort.sha256
    assert compute_eda(train, columns, context, options) == first
    assert build_eda_charts(compute_eda(train, columns, context, options), options) == first_charts
    assert saved.path.read_bytes() == before
    pd.testing.assert_frame_equal(train, saved.source.iloc[artifact.train])
    assert tuple(inspect.signature(compute_eda).parameters) == (
        "df",
        "columns",
        "context",
        "options",
    )
    assert tuple(inspect.signature(build_eda_charts).parameters) == (
        "analysis",
        "options",
        "presentation",
    )
    json.dumps(identity.canonical_payload(), allow_nan=False)
