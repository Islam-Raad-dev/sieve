"""Property-based, unit, and integration tests for T-022 (shared Calibration Module + D2/D3 split).

Tests assert on properties (determinism, value ranges, calibration/selection isolation,
no leakage between calibration and selection sets, single-touch test evaluation,
positive class last, baselines present), never on exact model accuracy values.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import settings as h_settings
from hypothesis import strategies as st

from app.config.thresholds import get_thresholds
from app.ml.calibration import (
    DEFAULT_CALIBRATION_BINS,
    UNCALIBRATED_FALLBACK_LIMITATION,
    ProbabilityCalibrator,
    attach_calibration_plot,
    build_calibration_plot,
    compute_calibration_curve,
    fit_and_select_calibrator,
)
from app.ml.contracts import (
    PreparedSplit,
    temporary_partition_validation_split,
    temporary_prepare_split,
)
from app.ml.evaluate import SingleTouchTestEvaluator, compute_metrics
from tests.test_ml_train import _build_synthetic_leads_df


def test_thresholds_include_calibration_isotonic_min_rows():
    thresholds = get_thresholds()
    assert thresholds.calibration_isotonic_min_rows == 1000


@h_settings(max_examples=15, deadline=None)
@given(
    n_rows=st.integers(min_value=60, max_value=180),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_validation_partition_preserves_indices_disjointness_and_determinism(
    n_rows: int, seed: int
):
    df = _build_synthetic_leads_df(n_rows, seed=seed + 5, include_missing=True)
    features = ["pages_visited", "emails_opened", "lead_source", "industry"]

    split_a = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=seed,
    )
    split_b = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=seed,
    )

    # Calibration and selection splits are populated and deterministic
    assert split_a.X_cal is not None and split_a.X_sel is not None
    assert split_a.y_cal is not None and split_a.y_sel is not None
    assert split_a.cal_indices is not None and split_a.sel_indices is not None
    assert split_a.cal_indices == split_b.cal_indices
    assert split_a.sel_indices == split_b.sel_indices
    np.testing.assert_array_equal(split_a.y_cal, split_b.y_cal)
    np.testing.assert_array_equal(split_a.y_sel, split_b.y_sel)

    # Disjointness across all 4 partitions and exact union with valid_indices
    train_set = set(split_a.train_indices)
    cal_set = set(split_a.cal_indices)
    sel_set = set(split_a.sel_indices)
    valid_set = set(split_a.valid_indices)
    test_set = set(split_a.test_indices)

    assert cal_set | sel_set == valid_set
    assert cal_set.isdisjoint(sel_set)
    assert train_set.isdisjoint(cal_set)
    assert train_set.isdisjoint(sel_set)
    assert test_set.isdisjoint(cal_set)
    assert test_set.isdisjoint(sel_set)

    # Original row positions preserved and 50/50 split size balance (within 1 row)
    assert abs(len(split_a.cal_indices) - len(split_a.sel_indices)) <= 1
    pd.testing.assert_frame_equal(
        split_a.X_cal.reset_index(drop=True),
        df.loc[split_a.cal_indices, features].reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        split_a.X_sel.reset_index(drop=True),
        df.loc[split_a.sel_indices, features].reset_index(drop=True),
    )

    # Both classes present in calibration and selection splits, recorded in split_class_balance
    assert set(np.unique(split_a.y_cal).tolist()) == {0, 1}
    assert set(np.unique(split_a.y_sel).tolist()) == {0, 1}
    assert "calibration" in split_a.split_class_balance
    assert "selection" in split_a.split_class_balance
    assert split_a.split_class_balance["calibration"]["0"] == int(np.sum(split_a.y_cal == 0))
    assert split_a.split_class_balance["calibration"]["1"] == int(np.sum(split_a.y_cal == 1))
    assert split_a.split_class_balance["selection"]["0"] == int(np.sum(split_a.y_sel == 0))
    assert split_a.split_class_balance["selection"]["1"] == int(np.sum(split_a.y_sel == 1))


def test_temporary_partition_accepts_a2_style_prepared_split_and_preserves_existing_partition():
    df = _build_synthetic_leads_df(80, seed=13, include_missing=False)
    features = ["pages_visited", "lead_source"]
    full = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=42,
    )

    # Simulate an A2 PreparedSplit that only populates train/valid/test (X_cal/X_sel omitted)
    a2_style = PreparedSplit(
        X_train=full.X_train,
        X_valid=full.X_valid,
        X_test=full.X_test,
        y_train=full.y_train,
        y_valid=full.y_valid,
        y_test=full.y_test,
        train_indices=full.train_indices,
        valid_indices=full.valid_indices,
        test_indices=full.test_indices,
        split_strategy=full.split_strategy,
        split_class_balance={
            k: v for k, v in full.split_class_balance.items() if k in {"train", "valid", "test"}
        },
        input_columns=full.input_columns,
        input_dtypes=full.input_dtypes,
        excluded_columns=full.excluded_columns,
        numeric_columns=full.numeric_columns,
        categorical_columns=full.categorical_columns,
        target_column=full.target_column,
        positive_label=full.positive_label,
        classes=full.classes,
        seed=full.seed,
        warnings=full.warnings,
    )
    partitioned = temporary_partition_validation_split(a2_style)
    assert partitioned.cal_indices == full.cal_indices
    assert partitioned.sel_indices == full.sel_indices
    assert set(partitioned.cal_indices) | set(partitioned.sel_indices) == set(full.valid_indices)

    # Already-partitioned split is returned unchanged (so future A2 partition is never overwritten)
    already = temporary_partition_validation_split(partitioned)
    assert already is partitioned


# --- Calibration curve & log loss properties -----------------------------------------
@h_settings(max_examples=25, deadline=None)
@given(
    y_true=st.lists(st.integers(min_value=0, max_value=1), min_size=5, max_size=80),
    scores=st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=80,
    ),
    n_bins=st.integers(min_value=4, max_value=12),
)
def test_calibration_curve_fixed_bins_invariants_and_determinism(
    y_true: list[int], scores: list[float], n_bins: int
):
    n = min(len(y_true), len(scores))
    y = y_true[:n]
    s = scores[:n]

    curve_a = compute_calibration_curve(y, s, n_bins=n_bins)
    curve_b = compute_calibration_curve(y, s, n_bins=n_bins)
    assert curve_a == curve_b
    assert len(curve_a) == n_bins
    assert [b.bin_index for b in curve_a] == list(range(n_bins))
    assert sum(b.count for b in curve_a) == n

    for b in curve_a:
        assert 0.0 <= b.bin_lower < b.bin_upper <= 1.0
        if b.count == 0:
            assert b.mean_predicted is None
            assert b.observed_rate is None
        else:
            assert b.mean_predicted is not None and b.observed_rate is not None
            assert b.bin_lower - 1e-9 <= b.mean_predicted <= b.bin_upper + 1e-9
            assert 0.0 <= b.observed_rate <= 1.0

    metrics = compute_metrics(y, s, k=None)
    assert metrics.log_loss is not None
    assert np.isfinite(metrics.log_loss)
    assert metrics.log_loss >= 0.0


# --- Shared Calibration Module tests -------------------------------------------------
def _make_miscalibrated_scores(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate true binary outcomes paired with systematically overconfident raw scores."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.2, size=n)
    true_p = 1.0 / (1.0 + np.exp(-z))
    y = (rng.random(n) < true_p).astype(np.int64)
    # Overconfident & shifted scores: sigmoid(3.5 * z + 1.2)
    raw = 1.0 / (1.0 + np.exp(-(3.5 * z + 1.2)))
    return raw, y


def test_calibration_small_set_skips_isotonic_and_uses_platt(tmp_path):
    raw_cal, y_cal = _make_miscalibrated_scores(300, seed=101)
    raw_sel, y_sel = _make_miscalibrated_scores(300, seed=202)

    outcome = fit_and_select_calibrator(
        raw_cal,
        y_cal,
        raw_sel,
        y_sel,
        isotonic_min_rows=1000,
        seed=42,
    )
    by_method = {c.method: c for c in outcome.report.candidates}
    assert set(by_method) == {"uncalibrated", "platt", "isotonic"}
    assert by_method["uncalibrated"].status == "evaluated"
    assert by_method["platt"].status == "evaluated"
    assert by_method["isotonic"].status == "skipped"
    assert by_method["isotonic"].reason is not None and "1000" in by_method["isotonic"].reason
    assert any("1000" in w for w in outcome.report.warnings)

    # Platt fixes severe overconfidence and beats uncalibrated on selection Brier
    assert outcome.selected_method == "platt"
    assert outcome.score_type == "calibrated"
    assert outcome.calibrator is not None
    assert outcome.limitation_note is None
    assert by_method["platt"].selected is True
    assert by_method["platt"].brier is not None and by_method["uncalibrated"].brier is not None
    assert by_method["platt"].brier < by_method["uncalibrated"].brier
    assert by_method["platt"].log_loss is not None and by_method["platt"].log_loss >= 0.0
    assert len(outcome.report.curve) == DEFAULT_CALIBRATION_BINS

    # Joblib persistence round-trip for A4 consumers
    cal_path = tmp_path / "calibrator.joblib"
    joblib.dump(outcome.calibrator, cal_path)
    reloaded = joblib.load(cal_path)
    assert isinstance(reloaded, ProbabilityCalibrator)
    assert reloaded.method == "platt"
    probs_1d = reloaded.calibrate(raw_sel)
    probs_2d = reloaded.predict_proba(raw_sel)
    np.testing.assert_allclose(probs_1d, outcome.selection_scores)
    assert probs_2d.shape == (len(raw_sel), 2)
    np.testing.assert_allclose(probs_2d[:, -1], probs_1d)
    np.testing.assert_allclose(probs_2d.sum(axis=1), 1.0)
    assert np.all((probs_1d >= 0.0) & (probs_1d <= 1.0))


def test_calibration_large_set_fits_both_platt_and_isotonic_and_picks_lowest_brier():
    rng = np.random.default_rng(77)
    # Non-sigmoid piecewise distortion where isotonic clearly outperforms Platt
    n_cal, n_sel = 1200, 800
    x_cal = rng.uniform(0.0, 1.0, size=n_cal)
    x_sel = rng.uniform(0.0, 1.0, size=n_sel)
    true_cal = np.where(x_cal < 0.35, 0.05, np.where(x_cal < 0.7, 0.50, 0.95))
    true_sel = np.where(x_sel < 0.35, 0.05, np.where(x_sel < 0.7, 0.50, 0.95))
    y_cal = (rng.random(n_cal) < true_cal).astype(np.int64)
    y_sel = (rng.random(n_sel) < true_sel).astype(np.int64)
    # Distorted raw scores pushed toward middle
    raw_cal = 0.35 + 0.3 * x_cal
    raw_sel = 0.35 + 0.3 * x_sel

    outcome = fit_and_select_calibrator(
        raw_cal,
        y_cal,
        raw_sel,
        y_sel,
        isotonic_min_rows=1000,
        seed=42,
    )
    by_method = {c.method: c for c in outcome.report.candidates}
    assert by_method["uncalibrated"].status == "evaluated"
    assert by_method["platt"].status == "evaluated"
    assert by_method["isotonic"].status == "evaluated"
    assert not any("1000" in w for w in outcome.report.warnings)

    evaluated = [c for c in outcome.report.candidates if c.status == "evaluated"]
    min_brier = min(c.brier for c in evaluated if c.brier is not None)
    assert outcome.report.brier == pytest.approx(min_brier)
    assert outcome.score_type == "calibrated"
    assert outcome.calibrator is not None


def test_calibration_falls_back_to_uncalibrated_relative_when_no_candidate_improves_brier():
    # Exact true probabilities on selection set; noisy inverted/weak cal set cannot beat exact p
    rng = np.random.default_rng(55)
    raw_cal = rng.uniform(0.05, 0.95, size=100)
    # Weakly correlated noisy calibration labels
    y_cal = (rng.random(100) < 0.5).astype(np.int64)
    # Perfectly calibrated selection set (raw_sel == true probability)
    raw_sel = np.linspace(0.05, 0.95, 200)
    y_sel = (rng.random(200) < raw_sel).astype(np.int64)

    outcome = fit_and_select_calibrator(
        raw_cal,
        y_cal,
        raw_sel,
        y_sel,
        isotonic_min_rows=1000,
        seed=42,
    )
    assert outcome.selected_method == "uncalibrated"
    assert outcome.score_type == "relative"
    assert outcome.calibrator is None
    assert outcome.limitation_note == UNCALIBRATED_FALLBACK_LIMITATION
    by_method = {c.method: c for c in outcome.report.candidates}
    assert by_method["uncalibrated"].selected is True


def test_no_leakage_between_calibration_and_selection_sets():
    """Mutating selection labels/scores must NEVER change fitted calibrator parameters."""
    raw_cal, y_cal = _make_miscalibrated_scores(1100, seed=11)
    raw_sel_a, y_sel_a = _make_miscalibrated_scores(400, seed=22)
    # Completely different selection set
    raw_sel_b = 1.0 - raw_sel_a
    y_sel_b = 1 - y_sel_a

    # Fit with selection set A vs B (use same cal set)
    out_a = fit_and_select_calibrator(
        raw_cal, y_cal, raw_sel_a, y_sel_a, isotonic_min_rows=1000, seed=42
    )
    out_b = fit_and_select_calibrator(
        raw_cal, y_cal, raw_sel_b, y_sel_b, isotonic_min_rows=1000, seed=42
    )
    # Even if different methods are chosen on A vs B, evaluating the fitted Platt/isotonic
    # calibrators on a probe must depend ONLY on (raw_cal, y_cal).
    # Verify by comparing two runs where the same method wins on different selection sets:
    raw_sel_a2, y_sel_a2 = _make_miscalibrated_scores(400, seed=33)
    out_a2 = fit_and_select_calibrator(
        raw_cal, y_cal, raw_sel_a2, y_sel_a2, isotonic_min_rows=1000, seed=42
    )
    assert out_a.calibrator is not None and out_a2.calibrator is not None
    # Force Platt-only (< 1000 threshold override) to compare exact Platt coefficients
    platt_a = fit_and_select_calibrator(
        raw_cal, y_cal, raw_sel_a, y_sel_a, isotonic_min_rows=2000, seed=42
    )
    platt_a2 = fit_and_select_calibrator(
        raw_cal, y_cal, raw_sel_a2, y_sel_a2, isotonic_min_rows=2000, seed=42
    )
    assert platt_a.calibrator is not None and platt_a2.calibrator is not None
    probe = np.linspace(0.05, 0.95, 25)
    np.testing.assert_allclose(
        platt_a.calibrator.calibrate(probe),
        platt_a2.calibrator.calibrate(probe),
    )
    # Suppress unused warning on out_b while ensuring it returned a valid CalibrationReport
    assert out_b.report.selection_set_size == len(y_sel_b)


def test_build_calibration_plot_and_single_touch_evaluator_with_calibrator():
    raw_cal, y_cal = _make_miscalibrated_scores(300, seed=7)
    raw_sel, y_sel = _make_miscalibrated_scores(300, seed=8)
    outcome = fit_and_select_calibrator(
        raw_cal, y_cal, raw_sel, y_sel, isotonic_min_rows=1000, seed=42
    )
    assert outcome.report.plot is None
    plot = build_calibration_plot(outcome.report, model_name="logistic_regression")
    assert "data" in plot and "layout" in plot
    assert len(plot["data"]) >= 2
    assert plot["data"][0]["x"] == [0.0, 1.0]
    assert plot["data"][0]["y"] == [0.0, 1.0]

    attached = attach_calibration_plot(outcome.report, model_name="logistic_regression")
    assert attached.plot == plot

    # SingleTouchTestEvaluator applies calibrator once and refuses second touch
    class _DummyPipe:
        def transform(self, X):
            return np.asarray(X)

    class _DummyModel:
        def predict_proba(self, X):
            p = np.asarray(X, dtype=np.float64).ravel()
            return np.column_stack([1.0 - p, p])

    evaluator = SingleTouchTestEvaluator(raw_sel.reshape(-1, 1), y_sel)
    metrics, _ = evaluator.evaluate_once(
        _DummyModel(),
        _DummyPipe(),
        run_id="run_lr_caltest1",
        k=10,
        calibrator=outcome.calibrator,
    )
    assert evaluator.touch_count == 1
    assert metrics.brier == pytest.approx(outcome.report.brier)
    assert metrics.log_loss == pytest.approx(outcome.report.log_loss)
    with pytest.raises(RuntimeError, match="already been evaluated once"):
        evaluator.evaluate_once(
            _DummyModel(),
            _DummyPipe(),
            run_id="run_lr_caltest1",
            k=10,
            calibrator=outcome.calibrator,
        )


@h_settings(max_examples=15, deadline=None)
@given(
    n_cal=st.integers(min_value=20, max_value=80),
    n_sel=st.integers(min_value=20, max_value=80),
    seed=st.integers(min_value=0, max_value=5000),
    isotonic_min_rows=st.sampled_from([20, 1000]),
)
def test_fit_and_select_calibrator_properties_and_determinism(
    n_cal: int, n_sel: int, seed: int, isotonic_min_rows: int
):
    rng = np.random.default_rng(seed)
    # Guarantee both classes appear in calibration and selection sets
    raw_cal = np.clip(rng.uniform(0.05, 0.95, size=n_cal), 0.0, 1.0)
    y_cal = (rng.random(n_cal) < raw_cal).astype(np.int64)
    y_cal[0], y_cal[1] = 0, 1

    raw_sel = np.clip(rng.uniform(0.05, 0.95, size=n_sel), 0.0, 1.0)
    y_sel = (rng.random(n_sel) < raw_sel).astype(np.int64)
    y_sel[0], y_sel[1] = 0, 1

    out_a = fit_and_select_calibrator(
        raw_cal,
        y_cal,
        raw_sel,
        y_sel,
        isotonic_min_rows=isotonic_min_rows,
        seed=seed,
    )
    out_b = fit_and_select_calibrator(
        raw_cal,
        y_cal,
        raw_sel,
        y_sel,
        isotonic_min_rows=isotonic_min_rows,
        seed=seed,
    )

    assert out_a.report == out_b.report
    np.testing.assert_allclose(out_a.selection_scores, out_b.selection_scores)
    assert np.all((out_a.selection_scores >= 0.0) & (out_a.selection_scores <= 1.0))

    by_method = {c.method: c for c in out_a.report.candidates}
    assert set(by_method) == {"uncalibrated", "platt", "isotonic"}
    if n_cal < isotonic_min_rows:
        assert by_method["isotonic"].status == "skipped"
    else:
        assert by_method["isotonic"].status == "evaluated"

    evaluated = [c for c in out_a.report.candidates if c.status == "evaluated"]
    selected = [c for c in out_a.report.candidates if c.selected]
    assert len(selected) == 1
    assert selected[0].method == out_a.selected_method
    min_brier = min(c.brier for c in evaluated if c.brier is not None)
    assert selected[0].brier == pytest.approx(min_brier)

    uncal_brier = by_method["uncalibrated"].brier
    assert uncal_brier is not None and selected[0].brier is not None
    if out_a.score_type == "calibrated":
        assert out_a.calibrator is not None
        assert out_a.selected_method in ("platt", "isotonic")
        assert selected[0].brier < uncal_brier
    else:
        assert out_a.calibrator is None
        assert out_a.selected_method == "uncalibrated"
        assert out_a.limitation_note == UNCALIBRATED_FALLBACK_LIMITATION


