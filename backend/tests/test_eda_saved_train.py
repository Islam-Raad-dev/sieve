"""A2 saved-run recovery to descriptive EDA/charts; no production cohort authority."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from app.core.errors import ValidationFailed
from app.data import split as current_split
from app.data import split_artifacts
from app.data.eda_charts import build_eda_charts
from app.data.eda_core import compute_eda
from app.data.eda_types import (
    DisclosurePolicy,
    EdaColumns,
    EdaContext,
    EdaOptions,
    disclosure_policy_digest,
    membership_digest,
)
from app.data.split import fingerprint_dataframe
from app.data.split_artifacts import load_train_rows
from app.data.upload import parse_csv
from app.ml.storage import new_run_id
from tests.test_split_train_recovery import full_reader as full_reader
from tests.test_split_train_recovery import pr25_reader as pr25_reader
from tests.test_split_train_recovery import saved as saved


def test_source_frame_snapshot_isolated_from_post_validation_caller_edit(store, saved, monkeypatch):
    source = saved.source.copy()
    source.index = pd.Index(["duplicate"] * len(source), name="caller_owned")
    expected = source.iloc[saved.artifact.train].copy()
    validator = split_artifacts._validate_against_frame
    changed = False

    def validate_then_edit_caller(artifact, frame):
        nonlocal changed
        validated = validator(artifact, frame)
        if frame.index.name == "caller_owned":
            changed = True
            source.iloc[saved.artifact.train[0], source.columns.get_loc("signal")] = -999.0
        return validated

    monkeypatch.setattr(split_artifacts, "_validate_against_frame", validate_then_edit_caller)
    recovered = load_train_rows(store, saved.session_id, saved.artifact.run_id, source_frame=source)
    assert changed
    assert source.iloc[saved.artifact.train[0]].signal == -999.0
    pd.testing.assert_frame_equal(recovered, expected)


@pytest.fixture(params=["current_v2", "full_reader"])
def reader_backend(request):
    """Use the supported current reader or the existing read-only PR #25 test harness."""
    if request.param == "full_reader":
        split, reader = request.getfixturevalue("full_reader")
        return split, reader, True
    return current_split, split_artifacts, False


def _persist_run(store, backend, strategy, *, rare=False):
    split, reader, full = backend
    n = 800
    budget = ((np.arange(n) // 2) % 4).astype(float)
    engagement = 3.0 - budget
    budget[np.arange(n) % 16 < 2] = np.nan
    frame = pd.DataFrame(
        {
            "row_id": np.arange(n) + 7_000_000,
            "account_id": [f"account-{i // 16}" for i in range(n)],
            "when": pd.date_range("2025-01-01", periods=n, tz="UTC").astype(str),
            "converted": ["lost", "won"] * (n // 2),
            "budget": budget,
            "engagement": engagement,
            "all_null": np.nan,
            "constant": 7.25,
            "source": [("referral", "web", "<b>event</b>")[i % 3] for i in range(n)],
            "private_email": [f"private-person-{i}@sensitive.invalid" for i in range(n)],
            "deal_notes": [f"EXCLUDED_PRIVATE_RECORD_{i}" for i in range(n)],
            "unapproved_text": [f"UNAPPROVED_RECORD_{i}" for i in range(n)],
        }
    )
    if rare:
        # Chronological fixtures put this singleton in Train, without inspecting labels
        # or searching splits to choose a favorable partition.
        assert strategy == "chronological"
        frame.loc[0, "budget"] = 100.0
        frame.loc[0, "source"] = "CONFIDENTIAL_SINGLETON_CATEGORY"
    raw = frame.to_csv(index=False).encode()
    source = parse_csv(raw)
    session_id = store.create(raw).session_id
    run_id = new_run_id("logistic_regression")
    split_columns = (
        {"group_column": "account_id"}
        if strategy == "group"
        else {"time_column": "when"}
        if strategy == "chronological"
        else {}
    )
    full_options = {"full_level": True, "positive_label": "won"} if full else {}
    membership = split.split_dataset(source, "converted", seed=42, **split_columns, **full_options)
    reference = reader.save_split_artifact(store, session_id, run_id, membership)
    artifact = reader.load_split_artifact(store, session_id, run_id)
    excluded = tuple(
        name
        for name in ("row_id", "deal_notes", "account_id", "when")
        if name not in split_columns.values()
    )
    columns = EdaColumns(
        target_column="converted",
        positive_label="won",
        negative_label="lost",
        numeric_columns=("budget", "engagement", "all_null", "constant"),
        categorical_columns=("source",),
        personal_data_columns=("private_email",),
        excluded_columns=excluded,
        **split_columns,
    )
    # Explicit synthetic-test limits/disclosure policy; these are not production defaults.
    options = EdaOptions(
        histogram_bins=4,
        top_categories=3,
        max_rows=1000,
        max_features=8,
        max_input_cells=20_000,
        max_categories=20,
        max_correlation_pairs=6,
        max_charts=40,
        max_output_bytes=250_000,
        max_label_chars=80,
        disclosure=DisclosurePolicy(min_cell_count=2),
    )
    return SimpleNamespace(
        reader=reader,
        source=source,
        raw=raw,
        session_id=session_id,
        run_id=run_id,
        reference=reference,
        artifact=artifact,
        columns=columns,
        options=options,
        full=full,
    )


@pytest.fixture(params=["stratified", "group", "chronological"])
def persisted_run(store, reader_backend, request):
    return _persist_run(store, reader_backend, request.param)


def _context(saved, train):
    positions = tuple(saved.artifact.train)
    return EdaContext(
        session_id=saved.session_id,
        cohort="train",
        dataset_sha256=saved.artifact.dataset.sha256,
        analyzed_dataframe_sha256=fingerprint_dataframe(train),
        membership_sha256=membership_digest(positions),
        source_rows=saved.artifact.dataset.rows,
        original_positions=positions,
        run_id=saved.run_id,
        split_artifact_ref=saved.reference,
    )


def _pipeline(store, saved, *, options=None):
    train = saved.reader.load_train_rows(store, saved.session_id, saved.run_id)
    context = _context(saved, train)
    options = options or saved.options
    analysis = compute_eda(train, saved.columns, context, options)
    charts = build_eda_charts(analysis, options)
    return train, context, analysis, charts


def _table(analysis, kind, feature=None):
    return next(
        table
        for table in analysis.tables
        if table.kind == kind and (feature is None or feature in table.feature_ids)
    )


def _assert_charts_are_released_aggregates(analysis, charts):
    ordinary = {
        table.id: table
        for table in analysis.tables
        if table.status == "ok" and table.kind != "correlation"
    }
    assert {chart.id for chart in charts if chart.id != "numeric-correlations"} == set(ordinary)
    withheld = {table.id for table in analysis.tables if table.status != "ok"}
    assert not withheld.intersection(chart.id for chart in charts)
    for chart in charts:
        go.Figure(chart.plotly, skip_invalid=False)
        json.dumps(chart.model_dump(mode="json"), allow_nan=False)
        trace = chart.plotly["data"][0]
        if trace["type"] == "bar":
            assert set(trace) == {"type", "x", "y"}
            table = ordinary[chart.id]
            value = "conversion_rate" if table.kind == "conversion_by_feature" else "count"
            assert trace["x"] == [row["label"] for row in table.rows]
            assert trace["y"] == [row[value] for row in table.rows]
            assert len(trace["x"]) <= 6


def test_persisted_train_to_eda_and_charts_uses_exact_membership(store, persisted_run):
    saved = persisted_run
    before = saved.source.copy(deep=True)
    train, context, analysis, charts = _pipeline(store, saved)
    pd.testing.assert_frame_equal(train, saved.source.iloc[saved.artifact.train])
    pd.testing.assert_frame_equal(saved.source, before)
    assert train.row_id.tolist() == [7_000_000 + pos for pos in saved.artifact.train]
    held_out = saved.artifact.valid + saved.artifact.test
    if saved.full:
        held_out += saved.artifact.calibration + saved.artifact.selection
        assert set(saved.artifact.valid) == set(
            saved.artifact.calibration + saved.artifact.selection
        )
    assert set(train.row_id).isdisjoint(7_000_000 + pos for pos in held_out)
    assert len(train) == analysis.shape["analyzed_rows"] == 480
    assert analysis.target_distribution == {"0": 240, "1": 240}
    assert analysis.conversion_rate == 0.5
    target = _table(analysis, "target")
    assert [row["count"] for row in target.rows] == [240, 240, 0]
    assert target.details == {
        "denominator": "known_target_count",
        "known_target_count": 480,
        "missing_target_count": 0,
    }
    assert context.original_positions == tuple(saved.artifact.train)
    assert analysis.provenance["membership_sha256"] == membership_digest(context.original_positions)
    assert analysis.provenance["run_id"] == saved.run_id
    assert analysis.provenance["split_artifact_ref"] == saved.reference
    assert analysis.provenance["dataset_sha256"] == saved.artifact.dataset.sha256
    assert analysis.disclosure_policy_sha256 == disclosure_policy_digest(saved.options.disclosure)
    assert analysis.features == {
        f"feature_{i:04d}": f"Feature {i + 1}: {name}"
        for i, name in enumerate(
            (*saved.columns.numeric_columns, *saved.columns.categorical_columns)
        )
    }
    _assert_charts_are_released_aggregates(analysis, charts)
    encoded = json.dumps(
        [analysis.model_dump(mode="json"), [c.model_dump(mode="json") for c in charts]],
        allow_nan=False,
    )
    for forbidden in (
        "private_email",
        "sensitive.invalid",
        "deal_notes",
        "EXCLUDED_PRIVATE_RECORD_",
        "unapproved_text",
        "UNAPPROVED_RECORD_",
        "row_id",
        "<b>",
        "7.25",
    ):
        assert forbidden not in encoded
    chart_json = json.dumps([c.model_dump(mode="json") for c in charts])
    assert all(str(row_id) not in chart_json for row_id in saved.source.row_id)
    assert "&lt;b&gt;event&lt;/b&gt;" in encoded
    assert "original_positions" not in analysis.model_dump_json()


def test_numeric_bins_with_missing_values_have_exact_saved_train_denominators(store, persisted_run):
    train, _, analysis, charts = _pipeline(store, persisted_run)
    association = _table(analysis, "conversion_by_feature", "feature_0000")
    assert association.status == "ok"
    assert [row["label"] for row in association.rows] == [
        "Bin 1",
        "Bin 2",
        "Bin 3",
        "Bin 4",
        "Missing",
    ]
    # Fixture values are exactly 0/1/2/3, so each occupies its own requested bin.
    # This is a count oracle, not a second histogram implementation.
    masks = [train.budget.eq(value) for value in range(4)] + [train.budget.isna()]
    for row, mask in zip(association.rows, masks, strict=True):
        outcomes = train.loc[mask, "converted"]
        positive = int(outcomes.eq("won").sum())
        negative = int(outcomes.eq("lost").sum())
        assert row["count"] == row["known_target_count"] == len(outcomes)
        assert row["positive_count"] == positive
        assert row["negative_count"] == negative
        assert row["missing_target_count"] == 0
        assert row["conversion_rate"] == positive / (positive + negative)
    assert sum(row["count"] for row in association.rows) == len(train)
    assert association.rows[-1]["count"] > 0
    _assert_charts_are_released_aggregates(analysis, charts)


def test_constant_and_all_null_results_remain_honest_after_recovery(store, persisted_run):
    train, _, analysis, charts = _pipeline(store, persisted_run)
    for kind in ("numeric_distribution", "outliers", "conversion_by_feature"):
        null = _table(analysis, kind, "feature_0002")
        assert null.status == "unavailable" and null.reason == "all_values_missing"
        assert null.rows == () and null.details == {}
    constant = _table(analysis, "numeric_distribution", "feature_0003")
    assert constant.status == "ok" and constant.details["method"] == "constant"
    assert constant.rows == (
        {"label": "Constant values", "count": len(train)},
        {"label": "Missing", "count": 0},
    )
    for table in analysis.tables:
        if table.kind == "correlation" and "feature_0003" in table.feature_ids:
            assert table.status == "unavailable" and not table.rows
    heatmap = next(chart for chart in charts if chart.id == "numeric-correlations")
    matrix = heatmap.plotly["data"][0]["z"]
    assert matrix[0][0] is matrix[1][1] is None
    assert matrix[0][1] == matrix[1][0] == pytest.approx(-1)
    observed = int(train.budget.notna().sum())
    assert heatmap.plotly["layout"]["meta"]["pairwise_counts"] == [
        [None, observed],
        [observed, None],
    ]
    _assert_charts_are_released_aggregates(analysis, charts)


def test_disclosure_hides_related_target_counts_rates_and_insights(store, persisted_run):
    # A stricter explicit test policy suppresses both class cells; it is not a product default.
    policy = DisclosurePolicy(min_cell_count=241)
    options = persisted_run.options.model_copy(update={"disclosure": policy})
    _, _, analysis, charts = _pipeline(store, persisted_run, options=options)
    target = _table(analysis, "target")
    assert target.status == "suppressed" and target.rows == () and target.details == {}
    assert analysis.conversion_rate is analysis.target_distribution is None
    assert all(
        table.status != "ok" for table in analysis.tables if table.kind == "conversion_by_feature"
    )
    assert not any("240" in text or "50.0%" in text for text in analysis.insights)
    assert analysis.disclosure_policy_sha256 == disclosure_policy_digest(policy)
    _assert_charts_are_released_aggregates(analysis, charts)
    with pytest.raises(ValidationFailed, match="disclosure policy"):
        build_eda_charts(analysis, persisted_run.options)


def test_small_numeric_and_categorical_cells_are_absent_everywhere(store, reader_backend):
    saved = _persist_run(store, reader_backend, "chronological", rare=True)
    train, _, analysis, charts = _pipeline(store, saved)
    assert int(train.source.eq("CONFIDENTIAL_SINGLETON_CATEGORY").sum()) == 1
    for feature, kind in (
        ("feature_0000", "numeric_distribution"),
        ("feature_0004", "categorical_distribution"),
    ):
        table = _table(analysis, kind, feature)
        assert table.status == "suppressed" and not table.rows and not table.details
        association = _table(analysis, "conversion_by_feature", feature)
        assert association.status == "suppressed" and not association.rows
    _assert_charts_are_released_aggregates(analysis, charts)
    payload = json.dumps(
        [analysis.model_dump(mode="json"), [c.model_dump(mode="json") for c in charts]]
    )
    assert "CONFIDENTIAL_SINGLETON_CATEGORY" not in payload


@pytest.mark.parametrize("damage", ["train_value", "held_out_value", "reordered"])
def test_changed_original_dataset_fails_before_eda(store, persisted_run, monkeypatch, damage):
    saved = persisted_run
    changed = saved.source.copy()
    if damage == "reordered":
        changed = changed.iloc[::-1]
    else:
        pos = saved.artifact.train[0] if damage == "train_value" else saved.artifact.test[0]
        changed.iloc[pos, changed.columns.get_loc("budget")] = 999.0
    store.dataset_path(saved.session_id).write_bytes(changed.to_csv(index=False).encode())
    analyze = Mock(wraps=compute_eda)
    render = Mock(wraps=build_eda_charts)
    monkeypatch.setattr(sys.modules[__name__], "compute_eda", analyze)
    monkeypatch.setattr(sys.modules[__name__], "build_eda_charts", render)
    with pytest.raises(ValidationFailed, match="dataset fingerprint"):
        _pipeline(store, saved)
    analyze.assert_not_called()
    render.assert_not_called()


def test_pure_train_eda_is_independent_of_in_memory_held_out_mutations(store, persisted_run):
    saved = persisted_run
    train, context, analysis, charts = _pipeline(store, saved)
    changed_full = saved.source.copy()
    held_out = saved.artifact.valid + saved.artifact.test
    changed_full.loc[held_out, "converted"] = "won"
    changed_full.loc[held_out, "budget"] = 999.0
    changed_full.loc[held_out, "source"] = "HELD_OUT_ONLY_CATEGORY"
    unchanged_train = changed_full.iloc[saved.artifact.train]
    pd.testing.assert_frame_equal(unchanged_train, train)
    repeated = compute_eda(unchanged_train, saved.columns, context, saved.options)
    assert repeated == analysis
    assert build_eda_charts(repeated, saved.options) == charts
    assert "HELD_OUT_ONLY_CATEGORY" not in analysis.model_dump_json()
    # Nothing wrote the changed full frame: recovery still verifies the original saved source.
    assert store.dataset_path(saved.session_id).read_bytes() == saved.raw
