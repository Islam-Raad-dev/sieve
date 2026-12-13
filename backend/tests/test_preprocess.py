"""A2 T-015 properties: train-only state, schema safety, lineage and persistence."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import warnings
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from numbers import Number
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from app.core.errors import ValidationFailed
from app.data.preprocess import build_preprocessor, describe_fitted_preprocessor
from app.data.preprocess_schema import ExcludedFeature, PreprocessingConfig
from app.ml.contracts import PreprocessorBundle

PROFILES = ("logistic_regression", "random_forest", "xgboost", "tabpfn")


def config(profile="logistic_regression", **changes):
    fields = dict(
        profile=profile,
        input_columns=("c", "n"),
        numeric_columns=("n",),
        categorical_columns=("c",),
        target_column="target",
    )
    fields.update(changes)
    return PreprocessingConfig(**fields)


@pytest.fixture
def training():
    return pd.DataFrame({"c": ["a", None, "__missing__", "b"], "n": [1.0, 3.0, np.nan, 5.0]})


@pytest.mark.parametrize("profile", PROFILES)
def test_factory_is_fresh_unfitted_cloneable_and_preserves_bundle(profile, training):
    first = build_preprocessor(profile, config(profile))
    second = build_preprocessor(profile, config(profile))
    assert isinstance(first, PreprocessorBundle)
    assert first.pipeline is not second.pipeline
    assert not hasattr(first.pipeline, "description_")
    assert first.config["source"] == "a2_t015"
    assert first.config["profile"] == profile
    json.dumps(first.config)
    with pytest.raises(NotFittedError):
        describe_fitted_preprocessor(first.pipeline)
    first.pipeline.fit(training)
    assert not hasattr(second.pipeline, "description_")
    assert not hasattr(clone(first.pipeline), "description_")
    with pytest.raises(ValidationFailed, match="already fitted"):
        first.pipeline.fit(training)


@pytest.mark.parametrize("profile", PROFILES)
def test_profile_transforms_and_metadata_match_actual_output(profile, training):
    pipeline = build_preprocessor(profile, config(profile)).pipeline
    result = pipeline.fit_transform(training)
    description = describe_fitted_preprocessor(pipeline)
    assert description.input_columns == ("c", "n")
    assert result.shape[1] == len(description.feature_names_out)
    assert tuple(description.feature_groups) == description.feature_names_out
    assert set(description.feature_groups.values()) == {"c", "n"}
    assert pipeline.get_feature_names_out().tolist() == list(description.feature_names_out)
    if profile == "tabpfn":
        assert isinstance(result, pd.DataFrame)
        assert result.columns.tolist() == ["c", "n"]
        assert isinstance(result.c.dtype, pd.CategoricalDtype)
        assert result.c.isna().sum() == 1
        assert result.n.tolist()[:2] == [1.0, 3.0]
        assert np.isnan(result.n.iloc[2])
        assert description.feature_groups == {"c": "c", "n": "n"}
        assert description.categorical_indices == (0,)
    else:
        assert isinstance(result, np.ndarray) and result.dtype == np.float64
        assert pipeline.imputer_.statistics_.tolist() == [3.0]
        if profile == "logistic_regression":
            np.testing.assert_allclose(result[:, 0].mean(), 0.0, atol=1e-12)
            np.testing.assert_allclose(result[:, 0].std(), 1.0)
        else:
            assert pipeline.scaler_ is None
            assert result[:, 0].tolist() == [1.0, 3.0, 3.0, 5.0]


@pytest.mark.parametrize("profile", PROFILES)
def test_all_heldout_cohorts_transform_without_changing_learned_state(profile, training):
    pipeline = build_preprocessor(profile, config(profile)).pipeline.fit(training)
    before = joblib.hash(pipeline)
    for cohort in ("calibration", "selection", "test", "inference"):
        heldout = pd.DataFrame({"n": [1e15], "c": [cohort]})
        _, diagnostics = pipeline.transform_with_diagnostics(heldout)
        assert diagnostics[0].code == "UNSEEN_CATEGORY"
        assert joblib.hash(pipeline) == before
    assert all("calibration" not in values for values in pipeline.categories_)


@pytest.mark.parametrize("profile", PROFILES)
def test_schema_order_extras_diagnostics_and_no_mutation(profile, training):
    pipeline = build_preprocessor(profile, config(profile)).pipeline
    before = training.copy(deep=True)
    expected = pipeline.fit_transform(training)
    source = training[["n", "c"]].assign(extra=[object()] * len(training))
    snapshot = source.copy(deep=True)
    actual, findings = pipeline.transform_with_diagnostics(source)
    if profile == "tabpfn":
        pd.testing.assert_frame_equal(actual, expected)
    else:
        np.testing.assert_array_equal(actual, expected)
    assert [(f.code, f.severity, f.column) for f in findings] == [("EXTRA_COLUMN", "INFO", "extra")]
    pd.testing.assert_frame_equal(training, before)
    pd.testing.assert_frame_equal(source, snapshot)
    with pytest.raises(ValidationFailed, match="feature order"):
        pipeline.get_feature_names_out(["n", "c"])


@pytest.mark.parametrize("kind", ["missing", "duplicate", "array", "nonstring", "wrong_name"])
def test_invalid_input_schema_is_rejected(training, kind):
    pipeline = build_preprocessor("logistic_regression", config()).pipeline.fit(training)
    invalid = {
        "missing": training[["n"]],
        "duplicate": pd.DataFrame([[1, 2, "a"]], columns=["n", "n", "c"]),
        "array": training.to_numpy(),
        "nonstring": training.rename(columns={"n": 1}),
        "wrong_name": training.rename(columns={"n": "other"}),
    }[kind]
    with pytest.raises(ValidationFailed):
        pipeline.transform(invalid)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), "sensitive-invalid", [1], 1j])
def test_invalid_numeric_values_are_rejected_without_cell_disclosure(profile, bad, training):
    pipeline = build_preprocessor(
        profile, config(profile, numeric_conversion="parse_strings")
    ).pipeline
    pipeline.fit(training)
    with pytest.raises(ValidationFailed) as caught:
        pipeline.transform(pd.DataFrame({"c": ["a"], "n": [bad]}))
    assert "Column 'n'" in str(caught.value)
    assert "sensitive-invalid" not in str(caught.value)


def test_permitted_numeric_conversion_is_explicit(training):
    strings = pd.DataFrame({"c": ["a"], "n": ["12.5"]})
    strict = build_preprocessor("random_forest", config("random_forest")).pipeline.fit(training)
    with pytest.raises(ValidationFailed, match="numeric dtype"):
        strict.transform(strings)
    parsed = build_preprocessor(
        "random_forest", config("random_forest", numeric_conversion="parse_strings")
    ).pipeline.fit(training)
    assert parsed.transform(strings)[0, 0] == 12.5


@pytest.mark.parametrize("profile", PROFILES)
def test_missing_sentinel_and_unseen_category_policies(profile, training):
    pipeline = build_preprocessor(profile, config(profile)).pipeline.fit(training)
    result = pipeline.transform(training)
    if profile == "tabpfn":
        assert pd.isna(result.c.iloc[1])
        assert not pd.isna(result.c.iloc[2])
    else:
        assert not np.array_equal(result[1, 1:], result[2, 1:])
    unknown, findings = pipeline.transform_with_diagnostics(
        pd.DataFrame({"n": [1.0], "c": ["new"]})
    )
    assert findings[0].count == 1 and findings[0].severity == "WARNING"
    if profile == "tabpfn":
        assert pd.isna(unknown.c.iloc[0])
    else:
        assert not unknown[0, 1:].any()
    rejecting = build_preprocessor(profile, config(profile, unknown_category_policy="error"))
    rejecting.pipeline.fit(training)
    with pytest.raises(ValidationFailed, match="unseen categories"):
        rejecting.pipeline.transform(pd.DataFrame({"n": [1.0], "c": ["new"]}))


@pytest.mark.parametrize("profile", PROFILES)
def test_mixed_categories_reject_by_default_or_remain_type_distinct(profile):
    frame = pd.DataFrame({"n": [1.0, 2.0], "c": [1, "1"]})
    with pytest.raises(ValidationFailed, match="category types"):
        build_preprocessor(profile, config(profile)).pipeline.fit(frame)
    pipeline = build_preprocessor(profile, config(profile, categorical_conversion="typed")).pipeline
    output = pipeline.fit_transform(frame)
    if profile == "tabpfn":
        assert output.c.iloc[0] != output.c.iloc[1]
    else:
        assert not np.array_equal(output[0, 1:], output[1, 1:])


@pytest.mark.parametrize(
    "bad", [float("inf"), object(), {"sensitive": "value"}, [1], pd.Timestamp("2025-01-01")]
)
def test_unsupported_categorical_objects_fail_safely(bad):
    with pytest.raises(ValidationFailed, match="Column 'c'"):
        build_preprocessor("tabpfn", config("tabpfn")).pipeline.fit(
            pd.DataFrame({"n": [1.0], "c": [bad]})
        )


@pytest.mark.parametrize("profile", PROFILES)
def test_all_null_and_constant_columns_are_retained(profile):
    frame = pd.DataFrame({"n": [np.nan] * 3, "c": [None] * 3, "constant": [7.0] * 3})
    cfg = config(profile, input_columns=("n", "c", "constant"), numeric_columns=("n", "constant"))
    pipeline = build_preprocessor(profile, cfg).pipeline
    matrix = pipeline.fit_transform(frame)
    description = describe_fitted_preprocessor(pipeline)
    assert set(description.feature_groups.values()) == set(frame.columns)
    assert matrix.shape == (3, 3)
    if profile == "tabpfn":
        assert matrix.n.isna().all() and matrix.c.isna().all()
        assert len(matrix.c.cat.categories) == 1
    else:
        assert pipeline.imputer_.statistics_.tolist() == [0.0, 7.0]
        assert np.isfinite(matrix).all()
        assert matrix[:, -1].tolist() == [1.0] * 3


def test_custom_all_null_numeric_fallback_is_recorded():
    cfg = config("random_forest", empty_numeric_fill_value=-2.0)
    pipeline = build_preprocessor("random_forest", cfg).pipeline.fit(
        pd.DataFrame({"c": [None, None], "n": [np.nan, np.nan]})
    )
    assert pipeline.transform(pd.DataFrame({"c": [None], "n": [np.nan]}))[0, 0] == -2.0


@pytest.mark.parametrize("profile", PROFILES)
def test_adversarial_names_have_unique_exact_lineage(profile):
    frame = pd.DataFrame({"cat__a_b_c": [1.0, 2.0], "a_b": ["c", "c"], "a": ["b_c", "b_c"]})
    cfg = config(
        profile,
        input_columns=tuple(frame.columns),
        numeric_columns=("cat__a_b_c",),
        categorical_columns=("a_b", "a"),
    )
    pipeline = build_preprocessor(profile, cfg).pipeline
    matrix = pipeline.fit_transform(frame)
    description = describe_fitted_preprocessor(pipeline)
    assert matrix.shape[1] == len(description.feature_names_out) == len(description.feature_groups)
    assert set(description.feature_groups.values()) == set(frame.columns)
    description.feature_groups.clear()
    assert describe_fitted_preprocessor(pipeline).feature_groups


@pytest.mark.parametrize(
    "change",
    [
        {"input_columns": ("c", "n", "n")},
        {"numeric_columns": ("n", "c")},
        {"categorical_columns": ()},
        {"target_column": "n"},
        {"group_column": "c"},
        {"time_column": "n"},
        {"personal_data_columns": ("c",)},
        {"excluded_columns": (ExcludedFeature(name="c", reason="approved exclusion"),)},
        {"empty_numeric_fill_value": float("inf")},
    ],
)
def test_feature_policy_and_invalid_config_are_rejected(change):
    with pytest.raises(ValidationError):
        config(**change)


def test_config_is_frozen_nested_and_warnings_are_preserved():
    cfg = config(
        acknowledged_warnings=("a1-warning",),
        excluded_columns=(ExcludedFeature(name="pii", reason="personal"),),
    )
    with pytest.raises(ValidationError):
        cfg.seed = 1
    with pytest.raises(ValidationError):
        cfg.excluded_columns[0].reason = "changed"
    bundle = build_preprocessor("logistic_regression", cfg)
    assert bundle.config["acknowledged_warnings"] == ["a1-warning"]
    assert bundle.config["excluded_columns"] == [{"name": "pii", "reason": "personal"}]
    with pytest.raises(ValidationFailed):
        build_preprocessor("random_forest", cfg)


@pytest.mark.parametrize("profile", PROFILES)
def test_joblib_reload_is_transform_only_and_deterministic(profile, training):
    pipeline = build_preprocessor(profile, config(profile)).pipeline.fit(training)
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    buffer.seek(0)
    restored = joblib.load(buffer)
    with patch.object(restored, "fit", side_effect=AssertionError("Do not refit")):
        expected, actual = pipeline.transform(training), restored.transform(training)
    if profile == "tabpfn":
        pd.testing.assert_frame_equal(expected, actual)
    else:
        np.testing.assert_array_equal(expected, actual)
    assert describe_fitted_preprocessor(pipeline) == describe_fitted_preprocessor(restored)


@pytest.mark.parametrize("profile", ["logistic_regression", "tabpfn"])
def test_fresh_process_reload_preserves_values_metadata_and_representation(
    tmp_path, training, profile
):
    pipeline = build_preprocessor(profile, config(profile)).pipeline.fit(training)
    source = pd.DataFrame(
        {"n": [7.0, np.nan, 2.0, 10.0], "c": ["a", "__missing__", None, "new"]},
        index=[14, 3, 11, 8],
    )
    expected, diagnostics = pipeline.transform_with_diagnostics(source)
    path = tmp_path / "pipeline.joblib"
    expected_path = tmp_path / "expected.joblib"
    joblib.dump(pipeline, path)
    joblib.dump(
        {
            "source": source,
            "output": expected,
            "description": describe_fitted_preprocessor(pipeline).model_dump(),
            "diagnostics": [item.model_dump() for item in diagnostics],
        },
        expected_path,
    )
    script = """
import sys, joblib, numpy as np, pandas as pd
from app.data.preprocess import describe_fitted_preprocessor
assert 'app.ml.contracts' not in sys.modules
pipeline = joblib.load(sys.argv[1])
expected = joblib.load(sys.argv[2])
pipeline.fit = lambda *args: (_ for _ in ()).throw(AssertionError('Must not refit'))
result, diagnostics = pipeline.transform_with_diagnostics(expected['source'])
if isinstance(expected['output'], pd.DataFrame):
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, expected['output'], check_categorical=True)
    assert isinstance(result.c.dtype, pd.CategoricalDtype)
    assert result.index.tolist() == [14, 3, 11, 8]
else:
    np.testing.assert_array_equal(result, expected['output'])
assert describe_fitted_preprocessor(pipeline).model_dump() == expected['description']
assert [item.model_dump() for item in diagnostics] == expected['diagnostics']
assert not any(name in sys.modules for name in ('tabpfn', 'xgboost', 'app.ml.contracts'))
print('exact values, metadata and representation reloaded without refit or model imports')
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(path), str(expected_path)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "exact values, metadata and representation" in result.stdout


def test_dense_budget_prevents_one_hot_output_allocation_and_preserves_high_cardinality():
    frame = pd.DataFrame({"n": range(200), "c": [f"category-{i}" for i in range(200)]})
    pipeline = build_preprocessor(
        "random_forest", config("random_forest", max_dense_bytes=100)
    ).pipeline
    with patch(
        "app.data.preprocess.OneHotEncoder.transform", side_effect=AssertionError("No allocation")
    ):
        with pytest.raises(ValidationFailed, match="byte budget"):
            pipeline.fit(frame)
    assert not hasattr(pipeline, "description_")
    unlimited = build_preprocessor("random_forest", config("random_forest")).pipeline.fit(frame)
    assert unlimited.transform(frame).shape == (
        200,
        202,
    )  # Numeric + reserved missing + every category.
    assert len(unlimited.categories_[0]) == 201
    bounded = build_preprocessor(
        "random_forest", config("random_forest", max_output_features=10)
    ).pipeline
    with pytest.raises(ValidationFailed, match="feature budget"):
        bounded.fit(frame)


def test_memory_failure_is_safe_and_fit_state_is_not_published(training):
    pipeline = build_preprocessor("logistic_regression", config()).pipeline
    with patch("app.data.preprocess.StandardScaler.fit", side_effect=MemoryError("sensitive")):
        with pytest.raises(ValidationFailed, match="Insufficient memory") as caught:
            pipeline.fit(training)
    assert "sensitive" not in str(caught.value)
    assert not hasattr(pipeline, "description_")


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("role", ["numeric", "categorical"])
def test_single_role_empty_transform_and_nullable_dtypes(profile, role):
    if role == "numeric":
        frame = pd.DataFrame({"value": pd.Series([1, None, 3], dtype="Int64")})
        fields = {"numeric_columns": ("value",), "categorical_columns": ()}
    else:
        frame = pd.DataFrame({"value": pd.Series([True, None, False], dtype="boolean")})
        fields = {"numeric_columns": (), "categorical_columns": ("value",)}
    cfg = config(profile, input_columns=("value",), **fields)
    pipeline = build_preprocessor(profile, cfg).pipeline.fit(frame)
    output = pipeline.transform(frame)
    empty = pipeline.transform(frame.iloc[:0])
    assert empty.shape == (0, output.shape[1])
    assert set(describe_fitted_preprocessor(pipeline).feature_groups.values()) == {"value"}


def test_numeric_category_tokens_do_not_round_large_integer_identifiers():
    first = 1234567890123456789012345678901
    second = first + 1
    frame = pd.DataFrame({"c": pd.Series([first, second], dtype=object), "n": [1.0, 1.0]})
    pipeline = build_preprocessor("random_forest", config("random_forest")).pipeline
    result = pipeline.fit_transform(frame)
    assert not np.array_equal(result[0], result[1])


def test_unused_pandas_categories_are_not_learned_from_heldout_schema():
    frame = pd.DataFrame(
        {"n": [1.0, 2.0], "c": pd.Categorical(["seen", "seen"], categories=["seen", "heldout"])}
    )
    pipeline = build_preprocessor("tabpfn", config("tabpfn")).pipeline.fit(frame)
    inference, findings = pipeline.transform_with_diagnostics(
        pd.DataFrame({"n": [1.0], "c": ["heldout"]})
    )
    assert pd.isna(inference.c.iloc[0])
    assert findings[0].code == "UNSEEN_CATEGORY"
    assert all("heldout" not in token for token in pipeline.categories_[0])


def test_fitted_parameters_cannot_be_changed_silently(training):
    pipeline = build_preprocessor("logistic_regression", config()).pipeline.fit(training)
    pipeline.set_params(model_type="tabpfn")
    with pytest.raises(ValidationFailed, match="parameters changed"):
        pipeline.transform(training)


def test_pydantic_validation_bypass_and_profile_mismatch_are_rejected():
    invalid = config().model_copy(update={"target_column": "n"})
    with pytest.raises(ValidationFailed, match="configuration is invalid"):
        build_preprocessor("logistic_regression", invalid)
    with pytest.raises(ValidationFailed):
        build_preprocessor("unknown", config())
    with pytest.raises(ValidationFailed):
        build_preprocessor("logistic_regression", {})
    restored = PreprocessingConfig.model_validate_json(config().model_dump_json())
    assert restored == config()


def test_transform_budget_is_checked_for_larger_inference_batches(training):
    cfg = config("random_forest", max_dense_bytes=200)
    pipeline = build_preprocessor("random_forest", cfg).pipeline.fit(training)
    larger = pd.concat([training] * 10, ignore_index=True)
    with (
        patch.object(pd.DataFrame, "copy", side_effect=AssertionError("No source copy")),
        patch.object(pipeline, "_numeric", side_effect=AssertionError("No numeric allocation")),
        patch.object(
            pipeline, "_categorical", side_effect=AssertionError("No category allocation")
        ),
        patch.object(
            pipeline.encoder_, "transform", side_effect=AssertionError("No OHE allocation")
        ),
    ):
        with pytest.raises(ValidationFailed, match="byte budget"):
            pipeline.transform(larger)


@pytest.mark.parametrize("value", [True, complex(1, 0)])
def test_numeric_parsing_does_not_accept_boolean_or_complex_cells(value, training):
    pipeline = build_preprocessor(
        "random_forest", config("random_forest", numeric_conversion="parse_strings")
    ).pipeline.fit(training)
    with pytest.raises(ValidationFailed, match="numeric"):
        pipeline.transform(pd.DataFrame({"n": pd.Series([value], dtype=object), "c": ["a"]}))


def test_failed_fit_can_be_retried_with_valid_training_data(training):
    pipeline = build_preprocessor("logistic_regression", config()).pipeline
    with pytest.raises(ValidationFailed):
        pipeline.fit(training.assign(n=["invalid"] * len(training)))
    assert not hasattr(pipeline, "description_")
    assert pipeline.fit(training) is pipeline


def test_numeric_overflow_cannot_publish_a_nonfinite_matrix():
    frame = pd.DataFrame({"c": ["a", "a"], "n": [1e308, 1e308]})
    pipeline = build_preprocessor("logistic_regression", config()).pipeline
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValidationFailed, match="non-finite"):
            pipeline.fit(frame)
    assert not hasattr(pipeline, "description_")


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("policy", ["strict", "parse_strings"])
@pytest.mark.parametrize("phase", ["fit", "transform"])
@pytest.mark.parametrize("storage", ["object", "complex_dtype"])
@pytest.mark.parametrize("scalar", [complex, np.complex64, np.complex128, np.clongdouble])
def test_complex_scalars_and_dtypes_are_rejected_before_numeric_conversion(
    profile, policy, phase, storage, scalar, training
):
    pipeline = build_preprocessor(profile, config(profile, numeric_conversion=policy)).pipeline
    if phase == "transform":
        pipeline.fit(training)
    values = [scalar(1 + 12345j), scalar(2 + 0j)]
    dtype = object if storage == "object" else np.dtype(scalar)
    invalid = pd.DataFrame({"c": ["a", "a"], "n": pd.Series(values, dtype=dtype)})
    with (
        warnings.catch_warnings(record=True) as captured,
        patch("app.data.preprocess.pd.to_numeric", side_effect=AssertionError("Must reject first")),
    ):
        with pytest.raises(ValidationFailed) as caught:
            getattr(pipeline, phase)(invalid)
    assert "Column 'n'" in str(caught.value)
    assert "12345" not in str(caught.value)
    assert not any("Casting complex" in str(item.message) for item in captured)
    if phase == "fit":
        assert not hasattr(pipeline, "description_")


@pytest.mark.parametrize("policy", ["strict", "parse_strings"])
@pytest.mark.parametrize("phase", ["fit", "transform"])
def test_complex_conversion_result_is_rejected_before_float_cast(policy, phase, training):
    pipeline = build_preprocessor(
        "random_forest", config("random_forest", numeric_conversion=policy)
    ).pipeline
    if phase == "transform":
        pipeline.fit(training)
    real = pd.DataFrame({"c": ["a", "a"], "n": [1.0, 2.0]})
    converted = pd.Series([np.complex64(1 + 12345j), np.complex64(2)], dtype=np.complex64)
    with (
        patch("app.data.preprocess.pd.to_numeric", return_value=converted),
        patch.object(converted, "to_numpy", side_effect=AssertionError("No lossy float cast")),
    ):
        with pytest.raises(ValidationFailed, match="Column 'n'") as caught:
            getattr(pipeline, phase)(real)
    assert "12345" not in str(caught.value)


@pytest.mark.parametrize("profile", PROFILES)
def test_real_numeric_strings_still_parse_without_losing_missingness_policy(profile, training):
    pipeline = build_preprocessor(
        profile, config(profile, numeric_conversion="parse_strings")
    ).pipeline.fit(training)
    source = pd.DataFrame({"n": ["12.5", "-3", "1e2", None], "c": ["a"] * 4})
    result = pipeline.transform(source)
    if profile == "tabpfn":
        np.testing.assert_array_equal(result.n.iloc[:3], [12.5, -3.0, 100.0])
        assert np.isnan(result.n.iloc[3])
    else:
        expected = np.array([12.5, -3.0, 100.0, 3.0])
        if profile == "logistic_regression":
            expected = (expected - pipeline.scaler_.mean_[0]) / pipeline.scaler_.scale_[0]
        np.testing.assert_array_equal(result[:, 0], expected)


class UnsupportedNumericObject(Number):
    def __str__(self):
        raise AssertionError("Unknown numeric objects must never be stringified")


@pytest.mark.parametrize(
    "value",
    [
        Fraction(1, 3),
        Decimal("0.25"),
        UnsupportedNumericObject(),
        np.datetime64("2025-01-01"),
        np.timedelta64(1, "D"),
    ],
)
@pytest.mark.parametrize("phase", ["fit", "transform"])
def test_unsupported_numeric_category_objects_have_safe_column_errors(value, phase, training):
    pipeline = build_preprocessor("random_forest", config("random_forest")).pipeline
    if phase == "transform":
        pipeline.fit(training)
    source = pd.DataFrame({"n": [1.0, 2.0], "c": pd.Series([value, value], dtype=object)})
    with pytest.raises(ValidationFailed, match="Column 'c'") as caught:
        getattr(pipeline, phase)(source)
    assert "0.25" not in str(caught.value)
    assert "1/3" not in str(caught.value)


@pytest.mark.parametrize("phase", ["fit", "transform"])
def test_supported_category_conversion_errors_are_sanitized(phase, training):
    pipeline = build_preprocessor(
        "random_forest", config("random_forest", categorical_conversion="typed")
    ).pipeline
    if phase == "transform":
        pipeline.fit(training)
    source = pd.DataFrame({"n": [1.0, 2.0], "c": [1.0, 2.0]})
    with patch("app.data.preprocess.Decimal", side_effect=InvalidOperation("sensitive-value")):
        with pytest.raises(ValidationFailed, match="Column 'c'") as caught:
            getattr(pipeline, phase)(source)
    assert "sensitive-value" not in str(caught.value)
    assert caught.value.__suppress_context__


@pytest.mark.parametrize(
    "value",
    [
        np.int8(-2),
        np.int64(9),
        np.uint64(10),
        np.float16(0.5),
        np.float32(1.25),
        np.float64(2.5),
        np.longdouble(3.5),
        np.bool_(True),
        np.str_("__missing__"),
    ],
)
def test_explicitly_supported_numpy_category_scalars_remain_usable(value):
    source = pd.DataFrame({"n": [1.0, 1.0], "c": pd.Series([value, value], dtype=object)})
    pipeline = build_preprocessor("tabpfn", config("tabpfn")).pipeline
    result = pipeline.fit_transform(source)
    assert isinstance(result.c.dtype, pd.CategoricalDtype)
    assert not result.c.isna().any()
    assert result.c.nunique() == 1
    assert len(pipeline.categories_[0]) == 2  # One observed category plus reserved missing.


@pytest.mark.parametrize("profile", PROFILES)
def test_supported_typed_categories_and_literal_sentinels_remain_distinct(profile):
    source = pd.DataFrame(
        {
            "n": [0.0] * 6,
            "c": pd.Series(
                [np.int64(1), np.str_("1"), np.bool_(True), None, "__missing__", '["null"]'],
                dtype=object,
            ),
        }
    )
    pipeline = build_preprocessor(profile, config(profile, categorical_conversion="typed")).pipeline
    result = pipeline.fit_transform(source)
    if profile == "tabpfn":
        assert result.c.cat.codes.nunique() == 6
        assert pd.isna(result.c.iloc[3])
        assert result.c.notna().sum() == 5
    else:
        assert np.unique(result[:, 1:], axis=0).shape[0] == 6


def test_one_hot_expansion_budget_rejects_before_encoder_fit_or_name_allocation():
    source = pd.DataFrame({"n": range(20), "c": [f"category-{i}" for i in range(20)]})
    initial_bytes = len(source) * len(source.columns) * np.dtype(np.float64).itemsize
    budget = initial_bytes + np.dtype(np.float64).itemsize
    expanded_bytes = len(source) * (1 + source.c.nunique() + 1) * np.dtype(np.float64).itemsize
    assert initial_bytes <= budget < expanded_bytes
    pipeline = build_preprocessor(
        "random_forest", config("random_forest", max_dense_bytes=budget)
    ).pipeline
    with (
        patch(
            "app.data.preprocess.OneHotEncoder.fit", side_effect=AssertionError("No encoder fit")
        ),
        patch(
            "app.data.preprocess.OneHotEncoder.get_feature_names_out",
            side_effect=AssertionError("No category names"),
        ),
    ):
        with pytest.raises(ValidationFailed, match="byte budget"):
            pipeline.fit(source)
    assert not hasattr(pipeline, "description_")


@pytest.mark.parametrize("shortfall", [0, 1])
def test_dense_budget_exact_output_byte_boundary(training, shortfall):
    reference = build_preprocessor("random_forest", config("random_forest")).pipeline.fit_transform(
        training
    )
    budget = reference.nbytes - shortfall
    pipeline = build_preprocessor(
        "random_forest", config("random_forest", max_dense_bytes=budget)
    ).pipeline
    if shortfall:
        with pytest.raises(ValidationFailed, match="byte budget"):
            pipeline.fit(training)
    else:
        result = pipeline.fit_transform(training)
        assert result.nbytes == budget
        np.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize("profile", PROFILES)
def test_exact_positional_lineage_and_values_survive_serialization(profile):
    source = pd.DataFrame(
        {
            "a": ["b_c", "z", "b_c"],
            "cat__a_b_c": [10.0, 20.0, 30.0],
            "second_numeric": [0.0, 4.0, 8.0],
            "a_b": ["c", "d", "c"],
        },
        index=[30, 10, 20],
    )
    cfg = config(
        profile,
        input_columns=tuple(source.columns),
        numeric_columns=("cat__a_b_c", "second_numeric"),
        categorical_columns=("a", "a_b"),
    )
    pipeline = build_preprocessor(profile, cfg).pipeline.fit(source)
    output = pipeline.transform(source)
    description = describe_fitted_preprocessor(pipeline)
    if profile == "tabpfn":
        expected_names = tuple(source.columns)
        expected_groups = {name: name for name in expected_names}
        assert description.categorical_indices == (0, 3)
        assert output.columns.tolist() == list(expected_names)
        assert isinstance(output.a.dtype, pd.CategoricalDtype)
        assert isinstance(output.a_b.dtype, pd.CategoricalDtype)
        np.testing.assert_array_equal(
            output[["cat__a_b_c", "second_numeric"]], source[["cat__a_b_c", "second_numeric"]]
        )
    else:
        expected_names = tuple(f"f{i:06d}" for i in range(8))
        expected_sources = ("cat__a_b_c", "second_numeric", "a", "a", "a", "a_b", "a_b", "a_b")
        expected_groups = dict(zip(expected_names, expected_sources, strict=True))
        numeric = source[["cat__a_b_c", "second_numeric"]].to_numpy()
        if profile == "logistic_regression":
            numeric = (numeric - numeric.mean(axis=0)) / numeric.std(axis=0)
        one_hot = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        np.testing.assert_array_equal(output, np.column_stack([numeric, one_hot, one_hot]))
    assert description.feature_names_out == expected_names
    assert description.feature_groups == expected_groups
    assert tuple(description.feature_groups.items()) == tuple(expected_groups.items())
    assert pipeline.get_feature_names_out().tolist() == list(expected_names)
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    buffer.seek(0)
    restored = joblib.load(buffer)
    saved_description = describe_fitted_preprocessor(restored)
    assert saved_description.feature_names_out == expected_names
    assert tuple(saved_description.feature_groups.items()) == tuple(expected_groups.items())
    if profile == "tabpfn":
        pd.testing.assert_frame_equal(restored.transform(source), output, check_categorical=True)
    else:
        np.testing.assert_array_equal(restored.transform(source), output)
