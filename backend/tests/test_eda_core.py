"""T-017 independent computation: exact aggregates, disclosure, provenance and bounds."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from pydantic import ValidationError

from app.core.errors import ValidationFailed
from app.data.eda_charts import build_eda_charts
from app.data.eda_core import compute_eda
from app.data.eda_types import (
    DisclosurePolicy,
    EdaAnalysis,
    EdaColumns,
    EdaContext,
    EdaOptions,
    EdaPresentationOptions,
    EdaTable,
    disclosure_policy_digest,
    membership_digest,
)
from app.data.split import fingerprint_dataframe
from app.schemas.workflow import ChartSpec, EdaReport


@pytest.fixture
def frame():
    return pd.DataFrame(
        {
            "x": np.repeat(np.arange(8, dtype=float), 10),
            "z": np.repeat(100 - 2 * np.arange(8, dtype=float), 10),
            "source": ["A"] * 40 + ["B"] * 40,
            "converted": ([0] * 5 + [1] * 5) * 8,
            "private_email": [f"person{i}@private.invalid" for i in range(80)],
        }
    )


@pytest.fixture
def columns():
    return EdaColumns(
        target_column="converted",
        positive_label="1",
        negative_label="0",
        numeric_columns=("x", "z"),
        categorical_columns=("source",),
        personal_data_columns=("private_email",),
    )


@pytest.fixture
def options():
    # Explicit test policy/limits, not proposed production defaults.
    return EdaOptions(
        histogram_bins=4,
        top_categories=2,
        max_rows=2000,
        max_features=8,
        max_input_cells=100_000,
        max_categories=20,
        max_correlation_pairs=20,
        max_charts=50,
        max_output_bytes=200_000,
        max_label_chars=64,
        disclosure=DisclosurePolicy(min_cell_count=2),
    )


def context(frame, *, positions=None, source_rows=None, **updates):
    positions = tuple(range(len(frame))) if positions is None else positions
    fields = dict(
        session_id="a" * 32,
        cohort="train",
        dataset_sha256=hashlib.sha256(b"source bytes").hexdigest(),
        analyzed_dataframe_sha256=fingerprint_dataframe(frame),
        source_rows=source_rows or len(frame),
        original_positions=positions,
        membership_sha256=membership_digest(positions),
    )
    fields.update(updates)
    return EdaContext(**fields)


def analyze(frame, columns, options):
    return compute_eda(frame, columns, context(frame), options)


def table(result, kind, feature_id=None):
    return next(
        t
        for t in result.tables
        if t.kind == kind and (feature_id is None or feature_id in t.feature_ids)
    )


def test_exact_shape_roles_target_denominators(frame, columns, options):
    result = analyze(frame, columns, options)
    assert result.shape == {"analyzed_rows": 80, "supplied_columns": 5, "approved_features": 3}
    assert result.role_counts == {
        "numeric": 2,
        "categorical": 1,
        "personal": 1,
        "excluded": 0,
        "group": 0,
        "time": 0,
        "target": 1,
        "unapproved": 0,
    }
    assert result.target_distribution == {"0": 40, "1": 40}
    assert result.conversion_rate == 0.5
    assert table(result, "target").details == {
        "denominator": "known_target_count",
        "known_target_count": 80,
        "missing_target_count": 0,
    }


def test_missing_targets_use_known_outcomes_only(frame, columns, options):
    frame["converted"] = frame.converted.astype(float)
    frame.loc[[0, 1, 2, 3], "converted"] = np.nan
    result = analyze(frame, columns, options)
    assert result.target_distribution == {"0": 36, "1": 40}
    assert result.conversion_rate == 40 / 76
    target = table(result, "target")
    assert target.rows[-1] == {"label": "Missing", "count": 4}
    assert target.details["known_target_count"] == 76
    association = table(result, "conversion_by_feature", "feature_0000")
    assert association.status == "ok"
    assert association.rows[0]["count"] == 20
    assert association.rows[0]["missing_target_count"] == 4
    assert association.rows[0]["conversion_rate"] == 10 / 16


@pytest.mark.parametrize(
    "positive,negative,values",
    [
        ("yes", "no", ["no", "yes"]),
        ("FALSE", "TRUE", [True, False]),
        ("0.0", "1.0", [1, 0]),
        ("won", "lost", ["lost", "won"]),
    ],
)
def test_explicit_target_semantics(frame, columns, options, positive, negative, values):
    frame["converted"] = [values[i] for i in ([0] * 60 + [1] * 20)]
    configured = columns.model_copy(update={"positive_label": positive, "negative_label": negative})
    result = analyze(frame, configured, options)
    assert result.target_distribution == {"0": 60, "1": 20}
    assert result.conversion_rate == 0.25


@pytest.mark.parametrize("value", ["unexpected-secret", np.inf])
def test_unapproved_target_values_fail_without_echo(frame, columns, options, value):
    frame["converted"] = frame.converted.astype(object)
    frame.loc[0, "converted"] = value
    with pytest.raises(ValidationFailed) as exc:
        analyze(frame, columns, options)
    assert str(value) not in str(exc.value)


def test_ambiguous_numeric_label_matching_is_rejected(frame, columns, options):
    configured = columns.model_copy(update={"positive_label": "1", "negative_label": "1.0"})
    with pytest.raises(ValidationFailed, match="binary labels"):
        analyze(frame, configured, options)


def test_all_missing_target_fails_but_single_class_is_descriptive(frame, columns, options):
    frame["converted"] = np.nan
    with pytest.raises(ValidationFailed, match="no known"):
        analyze(frame, columns, options)
    frame["converted"] = 0
    result = analyze(frame, columns, options)
    assert result.conversion_rate == 0
    assert result.target_distribution == {"0": 80, "1": 0}


def test_numeric_bins_and_outlier_counts_are_exact(frame, columns, options):
    result = analyze(frame, columns, options)
    hist = table(result, "numeric_distribution", "feature_0000")
    assert [row["count"] for row in hist.rows] == [20, 20, 20, 20, 0]
    assert hist.details["bin_order"] == "ascending"
    assert [row["count"] for row in table(result, "outliers", "feature_0000").rows] == [0, 80, 0]
    for row in table(result, "conversion_by_feature", "feature_0000").rows[:-1]:
        assert row["known_target_count"] == 20
        assert row["positive_count"] == row["negative_count"] == 10
        assert row["conversion_rate"] == 0.5


def test_iqr_detects_outliers_without_individual_values(frame, columns, options):
    frame.loc[frame.index[-10:], "x"] = 987654321.25
    result = analyze(frame, columns, options)
    outliers = table(result, "outliers", "feature_0000")
    assert outliers.status == "ok"
    assert [row["count"] for row in outliers.rows] == [0, 70, 10]
    assert "987654321" not in result.model_dump_json()


def test_missing_values_and_patterns(frame, columns, options):
    frame.loc[:9, "x"] = np.nan
    result = analyze(frame, columns, options)
    assert table(result, "missingness", "feature_0000").rows == (
        {"label": "Missing", "count": 10},
        {"label": "Observed", "count": 70},
    )
    patterns = table(result, "missing_per_row")
    assert patterns.rows == ({"label": "0", "count": 70}, {"label": "1", "count": 10})
    association = table(result, "conversion_by_feature", "feature_0000")
    assert association.rows[-1]["label"] == "Missing"
    assert association.rows[-1]["count"] == 10
    assert association.rows[-1]["positive_count"] == 5


def test_category_top_other_and_missing_are_distinct(frame, columns, options):
    frame["source"] = ["Missing values"] * 20 + ["Other categories"] * 20 + ["C"] * 20 + [None] * 20
    result = analyze(frame, columns, options)
    frequencies = table(result, "categorical_distribution")
    assert [row["count"] for row in frequencies.rows] == [20, 20, 20, 20]
    assert len({row["label"] for row in frequencies.rows}) == 4
    assert frequencies.rows[2]["label"] == "Other categories"
    assert frequencies.rows[3]["label"] == "Missing values"
    association = table(result, "conversion_by_feature", "feature_0002")
    assert association.status == "ok"
    assert all(row["positive_count"] == row["negative_count"] == 10 for row in association.rows)


def test_typed_categories_do_not_collapse(frame, columns, options):
    frame["source"] = pd.Series([True] * 20 + [1] * 20 + ["1"] * 20 + [1.0] * 20, dtype=object)
    result = analyze(frame, columns, options.model_copy(update={"top_categories": 4}))
    rows = table(result, "categorical_distribution").rows
    assert [row["count"] for row in rows] == [20, 20, 20, 20, 0, 0]
    assert len({row["label"] for row in rows}) == 6


def test_numeric_strings_are_not_silently_coerced(frame, columns, options):
    frame["x"] = frame.x.astype(str)
    result = analyze(frame, columns, options)
    assert (
        table(result, "numeric_distribution", "feature_0000").reason
        == "numeric_role_requires_real_numeric_dtype"
    )
    assert table(result, "correlation").status == "unavailable"


@pytest.mark.parametrize("value", [Fraction(1, 3), 1 + 9j])
def test_unsupported_scalars_fail_safely(frame, columns, options, value):
    frame["source"] = frame.source.astype(object)
    frame.loc[0, "source"] = value
    with pytest.raises(ValidationFailed) as exc:
        analyze(frame, columns, options)
    assert "1/3" not in str(exc.value)
    assert "9j" not in str(exc.value)


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_numeric_nonfinite_rejected(frame, columns, options, value):
    frame.loc[0, "x"] = value
    with pytest.raises(ValidationFailed, match="non-finite"):
        analyze(frame, columns, options)


def test_spearman_pairwise_support_and_ties(frame, columns, options):
    result = analyze(frame, columns, options)
    correlation = table(result, "correlation")
    assert correlation.status == "ok"
    assert correlation.rows[0]["count"] == 80
    assert correlation.rows[0]["spearman"] == pytest.approx(-1)
    frame.loc[:9, "x"] = np.nan
    result = analyze(frame, columns, options)
    assert table(result, "correlation").rows[0]["count"] == 70


@pytest.mark.parametrize("all_null", [False, True])
def test_constant_and_all_null_have_no_invented_correlation(frame, columns, options, all_null):
    frame["x"] = np.nan if all_null else 5.0
    result = analyze(frame, columns, options)
    correlation = table(result, "correlation")
    assert correlation.status == "unavailable"
    assert not correlation.rows
    if all_null:
        assert table(result, "numeric_distribution", "feature_0000").reason == "all_values_missing"
    else:
        assert correlation.reason == "constant_pair"
    charts = build_eda_charts(result, options)
    assert all(c.id != "numeric-correlations" for c in charts)


def test_numeric_bin_membership_does_not_use_target(frame, columns, options):
    before = analyze(frame, columns, options)
    frame["converted"] = 1 - frame.converted
    after = analyze(frame, columns, options)
    for feature in ("feature_0000", "feature_0001"):
        assert table(before, "numeric_distribution", feature) == table(
            after, "numeric_distribution", feature
        )
        assert table(before, "outliers", feature) == table(after, "outliers", feature)


def test_no_policy_releases_no_sensitive_aggregates(frame, columns, options):
    options = options.model_copy(update={"disclosure": None})
    result = analyze(frame, columns, options)
    assert result.target_distribution is result.conversion_rate is None
    assert all(t.status != "ok" and not t.rows and not t.details for t in result.tables)
    with pytest.raises(ValidationFailed, match="disclosure policy"):
        build_eda_charts(result, options)
    assert not any("40" in insight or "50.0%" in insight for insight in result.insights)
    assert "Category" not in result.model_dump_json()


def test_small_target_and_its_complement_are_withheld(frame, columns, options):
    frame["converted"] = [1] + [0] * 79
    result = analyze(frame, columns, options)
    assert result.target_distribution is result.conversion_rate is None
    target = table(result, "target")
    assert target.status == "suppressed" and not target.rows and not target.details
    assert all(t.status == "suppressed" for t in result.tables if t.kind == "conversion_by_feature")
    assert "79" not in " ".join(result.insights)


def test_rare_missing_target_prevents_subtraction(frame, columns, options):
    frame["converted"] = frame.converted.astype(float)
    frame.loc[0, "converted"] = np.nan
    result = analyze(frame, columns, options)
    assert result.conversion_rate is None
    assert not table(result, "target").details


def test_rare_feature_missingness_withholds_other_feature_tables(frame, columns, options):
    frame.loc[0, "x"] = np.nan
    result = analyze(frame, columns, options)
    for kind in ("missingness", "numeric_distribution", "outliers", "conversion_by_feature"):
        t = table(result, kind, "feature_0000")
        assert t.status == "suppressed" and not t.rows
    assert table(result, "missing_per_row").status == "suppressed"


def test_rare_category_does_not_disclose_other_counts_or_labels(frame, columns, options):
    frame["source"] = ["secret-person-identifier"] + ["common"] * 79
    result = analyze(frame, columns, options)
    frequencies = table(result, "categorical_distribution")
    assert frequencies.status == "suppressed" and not frequencies.rows
    assert "secret-person-identifier" not in result.model_dump_json()
    assert "common" not in result.model_dump_json()


def test_rare_class_within_category_suppresses_entire_rate_table(frame, columns, options):
    frame["converted"] = [1] + [0] * 39 + [1] * 39 + [0]
    result = analyze(frame, columns, options)
    assert result.conversion_rate == 0.5
    assert table(result, "categorical_distribution").status == "ok"
    association = table(result, "conversion_by_feature", "feature_0002")
    assert association.status == "suppressed" and not association.rows
    assert not association.details


def test_privacy_threshold_is_explicit_and_boundary_exact(frame, columns, options):
    frame["source"] = ["small"] * 2 + ["large"] * 78
    low = analyze(frame, columns, options)
    high = analyze(
        frame,
        columns,
        options.model_copy(update={"disclosure": DisclosurePolicy(min_cell_count=3)}),
    )
    assert table(low, "categorical_distribution").status == "ok"
    assert table(high, "categorical_distribution").status == "suppressed"


def test_escaped_labels_and_no_pii_raw_rows_or_positions(frame, columns, options):
    frame["source"] = ['<a href="javascript:attack()">text</a>'] * 40 + ["B"] * 40
    result = analyze(frame, columns, options)
    charts = build_eda_charts(result, options)
    serialized = json.dumps(
        {"result": result.model_dump(mode="json"), "charts": [c.model_dump() for c in charts]},
        allow_nan=False,
    )
    assert "<a" not in serialized and "&lt;a" in serialized
    assert "private.invalid" not in serialized and "private_email" not in serialized
    assert "original_positions" not in serialized and "sample_records" not in serialized
    assert "raw" not in {key for c in charts for trace in c.plotly["data"] for key in trace}
    assert all("customdata" not in trace for c in charts for trace in c.plotly["data"])


def test_adversarial_feature_names_keep_distinct_ids(frame, columns, options):
    frame = frame.rename(columns={"x": "<b>" + "x" * 100, "z": "<b>" + "x" * 100 + "z"})
    configured = columns.model_copy(update={"numeric_columns": tuple(frame.columns[:2])})
    result = analyze(frame, configured, options)
    assert tuple(result.features) == ("feature_0000", "feature_0001", "feature_0002")
    assert "<b>" not in json.dumps(result.model_dump(mode="json"))
    assert len({t.id for t in result.tables}) == len(result.tables)


def test_deterministic_json_serialization_and_input_immutability(frame, columns, options):
    original = frame.copy(deep=True)
    first = analyze(frame, columns, options)
    second = analyze(frame, columns, options)
    assert first.model_dump_json() == second.model_dump_json()
    assert EdaAnalysis.model_validate_json(first.model_dump_json()) == first
    assert build_eda_charts(first, options) == build_eda_charts(second, options)
    assert_frame_equal(frame, original)
    assert all("cause" not in text.lower() for text in first.insights)


@pytest.mark.parametrize("mutation", ["reorder", "value", "remove", "add"])
def test_changed_analyzed_source_rejected(frame, columns, options, mutation):
    saved = context(frame)
    changed = frame.copy()
    if mutation == "reorder":
        changed = changed.iloc[::-1]
    elif mutation == "value":
        changed.loc[0, "x"] = 123
    elif mutation == "remove":
        changed = changed.iloc[:-1]
    else:
        changed = pd.concat([changed, changed.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValidationFailed, match="fingerprint|membership"):
        compute_eda(changed, columns, saved, options)


def test_original_positions_are_not_index_labels_and_are_not_serialized(frame, columns, options):
    frame.index = ["same-index"] * len(frame)
    positions = tuple(range(10, 170, 2))
    supplied = context(frame, positions=positions, source_rows=200)
    result = compute_eda(frame, columns, supplied, options)
    assert result.provenance["membership_sha256"] == membership_digest(positions)
    assert "original_positions" not in supplied.model_dump()
    assert result.shape["analyzed_rows"] == 80


@pytest.mark.parametrize("positions", [(0, 0), (-1, 2), (0, 1000), (True, 2)])
def test_invalid_membership_fails(frame, positions):
    with pytest.raises(ValidationError):
        context(frame, positions=positions)


def test_digest_and_run_identity_checks(frame):
    with pytest.raises(ValidationError, match="digest"):
        context(frame, membership_sha256="0" * 64)
    with pytest.raises(ValidationError, match="together"):
        context(frame, run_id="run_lr_12345678")
    with pytest.raises(ValidationError, match="does not match"):
        context(
            frame, run_id="run_lr_12345678", split_artifact_ref="runs/run_lr_87654321/split.json"
        )
    valid = context(
        frame, run_id="run_lr_12345678", split_artifact_ref="runs/run_lr_12345678/split.json"
    )
    assert valid.run_id == "run_lr_12345678"


@pytest.mark.parametrize("cohort", ["test", "valid", "calibration", "selection", "full_upload"])
def test_nontraining_cohort_is_rejected(frame, cohort):
    with pytest.raises(ValidationError):
        context(frame, cohort=cohort)


def test_held_out_rows_and_labels_never_enter_training_eda(frame, columns, options):
    source = pd.concat([frame, frame], ignore_index=True)
    positions = tuple(range(0, 80))  # Caller-supplied authoritative membership; no splitter.
    training = source.iloc[list(positions)].copy()
    saved_context = context(training, positions=positions, source_rows=len(source))
    before = compute_eda(training, columns, saved_context, options)
    source.loc[80:, "converted"] = 1
    source.loc[80:, "x"] = -999999
    source.loc[80:, "source"] = "held-out-secret"
    after = compute_eda(source.iloc[list(positions)].copy(), columns, saved_context, options)
    assert before == after
    assert build_eda_charts(before, options) == build_eda_charts(after, options)
    assert "held-out-secret" not in after.model_dump_json()


@pytest.mark.parametrize(
    "field,value", [("max_rows", 79), ("max_features", 2), ("max_input_cells", 399)]
)
def test_input_work_limits_before_fingerprinting(
    frame, columns, options, monkeypatch, field, value
):
    saved = context(frame)

    def forbidden(_):
        pytest.fail("Fingerprinting happened before the resource check")

    monkeypatch.setattr("app.data.eda_core.fingerprint_dataframe", forbidden)
    with pytest.raises(ValidationFailed, match="work limits"):
        compute_eda(frame, columns, saved, options.model_copy(update={field: value}))


def test_category_and_correlation_work_limits_are_explicit(frame, columns, options):
    frame["source"] = [f"category-{i}" for i in range(len(frame))]
    result = analyze(frame, columns, options.model_copy(update={"max_correlation_pairs": 0}))
    assert table(result, "categorical_distribution").reason == "category_work_limit"
    assert table(result, "conversion_by_feature", "feature_0002").reason == "category_work_limit"
    assert table(result, "correlation").reason == "correlation_work_limit"


def test_chart_and_serialized_byte_limits(frame, columns, options):
    result = analyze(frame, columns, options)
    with pytest.raises(ValidationFailed, match="chart-count"):
        build_eda_charts(result, options.model_copy(update={"max_charts": 1}))
    with pytest.raises(ValidationFailed, match="byte limit"):
        analyze(frame, columns, options.model_copy(update={"max_output_bytes": 10}))
    analysis_bytes = len(json.dumps(result.model_dump(mode="json"), ensure_ascii=False).encode())
    with pytest.raises(ValidationFailed, match="byte limit"):
        build_eda_charts(
            result, options.model_copy(update={"max_output_bytes": analysis_bytes + 1})
        )


def test_plotly_specs_and_additive_response_contract_are_preserved(frame, columns, options):
    result = analyze(frame, columns, options)
    charts = build_eda_charts(result, options)
    assert all(isinstance(c, ChartSpec) for c in charts)
    assert {trace["type"] for c in charts for trace in c.plotly["data"]} == {"bar", "heatmap"}
    for chart in charts:
        json.dumps(chart.model_dump(mode="json"), allow_nan=False)
        for trace in chart.plotly["data"]:
            if trace["type"] == "bar":
                assert len(trace["x"]) == len(trace["y"])
            else:
                assert len(trace["x"]) == len(trace["y"]) == len(trace["z"])
                assert all(len(row) == len(trace["x"]) for row in trace["z"])
                assert trace["z"][0][0] is trace["z"][1][1] is None
    report = EdaReport(
        session_id="a" * 32,
        conversion_rate=result.conversion_rate,
        target_distribution=result.target_distribution,
        charts=list(charts),
        insights=list(result.insights),
    )
    assert report.model_dump(mode="json") == {
        "session_id": "a" * 32,
        "analysis_status": "available",
        "conversion_rate": result.conversion_rate,
        "target_distribution": result.target_distribution,
        "charts": [chart.model_dump(mode="json") for chart in charts],
        "insights": list(result.insights),
        "analyzed_cohort": None,
        "dataset_fingerprint": None,
        "provenance": None,
        "summary": None,
        "limitations": [],
    }
    assert EdaReport.model_validate_json(report.model_dump_json()) == report


def test_plotly_specs_validate_with_declared_plotly_dependency(frame, columns, options):
    import plotly.graph_objects as go

    for chart in build_eda_charts(analyze(frame, columns, options), options):
        go.Figure(chart.plotly, skip_invalid=False)


@pytest.mark.parametrize(
    "updates",
    [
        {"numeric_columns": ("x", "x")},
        {"categorical_columns": ("x",)},
        {"numeric_columns": ("converted",)},
        {"numeric_columns": ("private_email",)},
        {"group_column": "x"},
        {"time_column": "z"},
        {"excluded_columns": ("source",)},
    ],
)
def test_excluded_or_ambiguous_roles_are_rejected(columns, updates):
    with pytest.raises(ValidationError):
        EdaColumns(**{**columns.model_dump(), **updates})


def test_missing_required_columns_and_invalid_frames_fail(frame, columns, options):
    with pytest.raises(ValidationFailed, match="missing approved"):
        analyze(frame.drop(columns="x"), columns, options)
    for invalid in (frame.iloc[:0], frame.rename(columns={"z": "x"})):
        with pytest.raises(ValidationFailed, match="unique text"):
            compute_eda(invalid, columns, context(frame), options)


def test_extra_columns_are_not_profiled(frame, columns, options):
    frame["unapproved_free_text"] = "secret-observation"
    result = analyze(frame, columns, options)
    assert result.role_counts["unapproved"] == 1
    assert "secret-observation" not in result.model_dump_json()
    assert "unapproved_free_text" not in result.model_dump_json()


def test_withheld_tables_cannot_serialize_hidden_details():
    with pytest.raises(ValidationError):
        EdaTable(
            id="secret", kind="target", status="suppressed", reason="small", details={"hidden": 1}
        )


def test_public_service_requires_explicit_training_cohort(frame):
    from app.data.eda import run_eda

    with pytest.raises(
        ValidationFailed, match=r"^EDA requires an explicit training-cohort membership\.$"
    ):
    with pytest.raises(TypeError):
        run_eda("a" * 32, frame, "converted")


def test_public_eda_endpoint_remains_unwired(settings, store, frame):
    from fastapi.testclient import TestClient

    from app.main import create_app

    session = store.create(frame.to_csv(index=False).encode())
    with TestClient(create_app(settings)) as client:
        response = client.get(f"/api/v1/sessions/{session.session_id}/eda")
    assert response.status_code == 501
    assert response.json() == {
        "error": {
            "code": "NOT_IMPLEMENTED",
            "message": "This feature is not implemented yet (T-017).",
        }
    }
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_nearby_large_integers_are_not_silently_collapsed(frame, columns, options):
    frame["x"] = np.repeat(2**60 + np.arange(8, dtype=np.int64), 10)
    result = analyze(frame, columns, options)
    assert (
        table(result, "numeric_distribution", "feature_0000").reason
        == "numeric_precision_not_representable"
    )
    assert table(result, "correlation").status == "unavailable"


def test_boolean_positions_rejected_even_with_integer_membership_digest(frame):
    with pytest.raises(ValidationError):
        context(frame, positions=(True, 2), membership_sha256=membership_digest((1, 2)))


def test_bin_expansion_work_is_bounded_before_fingerprinting(frame, columns, options, monkeypatch):
    saved = context(frame)

    def forbidden(_):
        pytest.fail("Fingerprinting happened before the bin-work check")

    monkeypatch.setattr("app.data.eda_core.fingerprint_dataframe", forbidden)
    with pytest.raises(ValidationFailed, match="work limits"):
        compute_eda(
            frame,
            columns,
            saved,
            options.model_copy(update={"histogram_bins": 500, "max_input_cells": 500}),
        )


def test_rare_outlier_withholds_its_count(frame, columns, options):
    frame.loc[0, "x"] = 987654321.25
    result = analyze(frame, columns, options)
    outliers = table(result, "outliers", "feature_0000")
    assert outliers.status == "suppressed" and not outliers.rows
    assert "987654321" not in result.model_dump_json()


def test_unsupported_target_fraction_is_safe_validation(frame, columns, options):
    frame["converted"] = frame.converted.astype(object)
    frame.loc[0, "converted"] = Fraction(1, 3)
    with pytest.raises(ValidationFailed, match="unsupported values"):
        analyze(frame, columns, options)


def test_settings_and_source_provenance_are_recorded(frame, columns, options):
    saved = context(
        frame, run_id="run_lr_12345678", split_artifact_ref="runs/run_lr_12345678/split.json"
    )
    before = compute_eda(frame, columns, saved, options)
    assert before.provenance["run_id"] == "run_lr_12345678"
    assert before.provenance["split_artifact_ref"] == "runs/run_lr_12345678/split.json"
    assert before.provenance["analyzed_dataframe_sha256"] == fingerprint_dataframe(frame)
    changed = compute_eda(frame, columns, saved, options.model_copy(update={"histogram_bins": 2}))
    assert before.provenance["settings_sha256"] != changed.provenance["settings_sha256"]


def test_missing_patterns_cannot_reveal_rare_feature_by_complement(frame, columns, options):
    # A naive pattern table would publish 20 rows with one missing feature.
    # Combined with z's 19 published missing values, that reveals x's hidden count of 1.
    frame.loc[0, "x"] = np.nan
    frame.loc[1:19, "z"] = np.nan
    result = analyze(frame, columns, options)
    assert table(result, "missingness", "feature_0000").status == "suppressed"
    assert table(result, "missingness", "feature_0001").rows[0]["count"] == 19
    patterns = table(result, "missing_per_row")
    assert patterns.reason == "feature_missingness_withheld"
    assert patterns.status == "suppressed" and not patterns.rows and not patterns.details


@pytest.mark.parametrize("reverse", [False, True])
def test_correlation_joint_missingness_blocks_complementary_disclosure(
    frame, columns, options, reverse
):
    left, right = ("z", "x") if reverse else ("x", "z")
    frame.loc[:19, left] = np.nan
    frame.loc[:20, right] = np.nan
    result = analyze(frame, columns, options)
    correlation = table(result, "correlation")
    assert correlation.status == "suppressed"
    assert correlation.reason == "unsafe_joint_missingness"
    assert not correlation.rows and not correlation.details
    assert table(result, "missing_per_row").status == "suppressed"
    charts = build_eda_charts(result, options)
    assert all(chart.id != "numeric-correlations" for chart in charts)
    assert not any("spearman" in text.lower() for text in result.insights)


def test_safe_joint_missingness_keeps_correlation(frame, columns, options):
    frame.loc[:19, "x"] = np.nan
    frame.loc[:21, "z"] = np.nan
    result = analyze(frame, columns, options)
    correlation = table(result, "correlation")
    assert correlation.status == "ok" and correlation.rows[0]["count"] == 58
    assert correlation.rows[0]["spearman"] == pytest.approx(-1)


def test_heatmap_never_restores_unsafe_pair_from_other_safe_pairs(frame, columns, options):
    frame["w"] = frame.z.copy()
    frame.loc[:19, "x"] = np.nan
    frame.loc[:20, "z"] = np.nan
    configured = columns.model_copy(update={"numeric_columns": ("x", "z", "w")})
    result = analyze(frame, configured, options)
    heatmap = next(c for c in build_eda_charts(result, options) if c.id == "numeric-correlations")
    assert heatmap.plotly["data"][0]["z"][0][1] is None
    assert heatmap.plotly["layout"]["meta"]["pairwise_counts"][0][1] is None
    assert heatmap.plotly["data"][0]["z"][0][2] is not None
    assert heatmap.plotly["data"][0]["z"][1][2] is not None


@pytest.mark.parametrize("dtype", ["int64", "Int64", "UInt64", "object"])
def test_large_integer_rounding_without_cardinality_loss_is_unavailable(
    frame, columns, options, dtype
):
    m = 2**53
    frame["x"] = pd.Series(np.repeat([m, m + 3, m + 6, m + 8], 20), dtype=dtype)
    result = analyze(frame, columns, options.model_copy(update={"histogram_bins": 2}))
    for kind in ("numeric_distribution", "conversion_by_feature", "outliers"):
        affected = table(result, kind, "feature_0000")
        assert affected.status == "unavailable"
        assert affected.reason == "numeric_precision_not_representable"
        assert not affected.rows and not affected.details


@pytest.mark.parametrize("dtype", ["Int64", "UInt64", "object"])
def test_supported_nullable_and_object_numeric_columns(frame, columns, options, dtype):
    frame["x"] = pd.Series(frame.x.astype(int), dtype=dtype)
    frame.loc[:9, "x"] = pd.NA
    result = analyze(frame, columns, options)
    hist = table(result, "numeric_distribution", "feature_0000")
    assert hist.status == "ok" and sum(row["count"] for row in hist.rows) == 80
    assert hist.rows[-1]["count"] == 10
    assert table(result, "correlation").rows[0]["count"] == 70


def test_centered_statistics_preserve_exactly_representable_large_integer_bins(
    frame, columns, options
):
    m = 2**53
    frame["x"] = np.repeat(np.array([m, m + 2, m + 6, m + 8], dtype=np.int64), 20)
    result = analyze(frame, columns, options.model_copy(update={"histogram_bins": 3}))
    hist = table(result, "numeric_distribution", "feature_0000")
    assert hist.status == "ok"
    assert [row["count"] for row in hist.rows] == [40, 0, 40, 0]


@pytest.mark.parametrize(
    "policy", [None, DisclosurePolicy(min_cell_count=3), DisclosurePolicy(min_cell_count=4)]
)
def test_chart_rejects_missing_or_changed_policy(frame, columns, options, policy):
    frame["source"] = ["rare"] * 2 + ["common"] * 78
    result = analyze(frame, columns, options)
    with pytest.raises(ValidationFailed, match="disclosure policy"):
        build_eda_charts(result, options.model_copy(update={"disclosure": policy}))


def test_missing_analysis_policy_identity_fails_closed(frame, columns, options):
    result = analyze(frame, columns, options.model_copy(update={"disclosure": None}))
    with pytest.raises(ValidationFailed, match="disclosure policy"):
        build_eda_charts(result, options)


def test_policy_identity_is_canonical_immutable_and_not_source_authentication(
    frame, columns, options
):
    result = analyze(frame, columns, options)
    identity = disclosure_policy_digest(DisclosurePolicy.model_validate({"min_cell_count": 2}))
    assert result.disclosure_policy_sha256 == identity
    assert identity != disclosure_policy_digest(DisclosurePolicy(min_cell_count=3))
    assert disclosure_policy_digest(None) is None
    with pytest.raises(ValidationError):
        result.disclosure_policy_sha256 = "0" * 64
    changed = compute_eda(frame, columns, context(frame, dataset_sha256="0" * 64), options)
    assert changed.disclosure_policy_sha256 == identity  # Local consistency, not authentication.


def test_presentation_limits_can_change_without_changing_disclosure(frame, columns, options):
    result = analyze(frame, columns, options)
    presentation = EdaPresentationOptions(max_charts=50, max_output_bytes=300_000)
    assert build_eda_charts(result, options, presentation=presentation)
    with pytest.raises(ValidationFailed, match="chart-count"):
        build_eda_charts(
            result, options, presentation=presentation.model_copy(update={"max_charts": 1})
        )


@pytest.mark.parametrize(
    "container",
    [
        ["sensitive-cell-contents"],
        {"secret": "sensitive-cell-contents"},
        {"sensitive-cell-contents"},
        ("sensitive-cell-contents",),
        np.array(["sensitive-cell-contents", "another-secret"]),
    ],
)
def test_container_cells_are_safe_validation_errors(frame, columns, options, container):
    saved = context(frame)
    frame["unapproved"] = None
    frame.at[0, "unapproved"] = container
    with pytest.raises(ValidationFailed) as exc:
        compute_eda(frame, columns, saved, options)
    assert "sensitive-cell-contents" not in str(exc.value)
    assert "another-secret" not in str(exc.value)


@pytest.mark.parametrize("container", [[None], np.array([None], dtype=object)])
def test_singleton_missing_container_is_rejected_even_with_matching_fingerprint(
    frame, columns, options, container
):
    frame["unapproved"] = None
    frame.at[0, "unapproved"] = container
    supplied = context(frame)  # Existing helper treats this singleton as missing.
    with pytest.raises(ValidationFailed, match="unsupported cell types"):
        compute_eda(frame, columns, supplied, options)
