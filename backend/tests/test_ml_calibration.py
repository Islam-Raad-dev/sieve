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
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import settings as h_settings
from hypothesis import strategies as st

from app.config.thresholds import get_thresholds
from app.core.errors import InvalidSessionId, SessionCorrupted, ValidationFailed
from app.core.session_store import atomic_write_json
from app.main import create_app
from app.ml.calibration import (
    CALIBRATOR_SCHEMA_VERSION,
    DEFAULT_CALIBRATION_BINS,
    SCORE_TOLERANCE,
    UNCALIBRATED_FALLBACK_LIMITATION,
    ProbabilityCalibrator,
    _fit_isotonic_calibrator,
    _fit_platt_calibrator,
    apply_calibrator,
    attach_calibration_plot,
    build_calibration_plot,
    compute_calibration_curve,
    compute_log_loss,
    fit_and_select_calibrator,
    validate_binary_labels,
    validate_probability_scores,
)
from app.ml.contracts import (
    PreparedSplit,
    temporary_build_preprocessor,
    temporary_partition_validation_split,
    temporary_prepare_split,
)
from app.ml.evaluate import SingleTouchTestEvaluator, compute_metrics
from app.ml.storage import (
    CALIBRATOR_FILENAME,
    METADATA_FILENAME,
    RUNS_DIRNAME,
    load_calibrator,
    load_experiment_record,
    load_run_metadata,
    save_run_artifacts,
)
from app.ml.train import train_logistic_regression_run, train_xgboost_run
from app.schemas.experiment import DatasetFingerprint
from app.schemas.workflow import ModelComparison
from tests.test_ml_train import _build_synthetic_leads_df, _ForbiddenTestSplit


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


# --- D2 split strategies: group, chronological, group+time rejection -----------------
def _build_grouped_leads_df(n_groups: int, rows_per_group: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_rows = n_groups * rows_per_group
    groups = [f"acct_{g:03d}" for g in range(n_groups) for _ in range(rows_per_group)]
    # Guarantee each group has both positive and negative rows when rows_per_group >= 2
    y = np.zeros(n_rows, dtype=np.int64)
    for g in range(n_groups):
        start = g * rows_per_group
        y[start] = 1
        for offset in range(2, rows_per_group):
            y[start + offset] = int(rng.random() < 0.35)
    pages = rng.normal(loc=8.0 + 4.0 * y, scale=2.5, size=n_rows)
    sources = rng.choice(["website", "partner", "event"], size=n_rows)
    order = rng.permutation(n_rows)
    return pd.DataFrame(
        {
            "account_id": np.asarray(groups)[order],
            "pages_visited": pages[order],
            "lead_source": sources[order],
            "converted": y[order],
        }
    )


def _build_chronological_leads_df(n_rows: int, seed: int, *, with_ties: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if with_ties:
        day_offsets = np.repeat(np.arange(n_rows // 2 + 1), 2)[:n_rows]
    else:
        day_offsets = np.arange(n_rows)
    timestamps = pd.Timestamp("2025-01-01") + pd.to_timedelta(day_offsets, unit="D")
    # Alternate/mix labels across time so every chronological slice contains both classes
    y = np.array([(i % 3 == 0) for i in range(n_rows)], dtype=np.int64)
    pages = rng.normal(loc=10.0 + 3.0 * y, scale=2.0, size=n_rows)
    sources = rng.choice(["website", "partner", "referral"], size=n_rows)
    # Shuffle CSV row order to prove chronological sorting preserves original row indices
    perm = rng.permutation(n_rows)
    return pd.DataFrame(
        {
            "created_at": [timestamps[i].strftime("%Y-%m-%d") for i in perm],
            "pages_visited": pages[perm],
            "lead_source": sources[perm],
            "converted": y[perm],
        }
    )


@h_settings(max_examples=12, deadline=None)
@given(
    n_groups=st.integers(min_value=10, max_value=24),
    rows_per_group=st.integers(min_value=4, max_value=7),
    seed=st.integers(min_value=0, max_value=5000),
)
def test_group_split_isolates_groups_across_train_cal_sel_test_and_preserves_indices(
    n_groups: int, rows_per_group: int, seed: int
):
    df = _build_grouped_leads_df(n_groups, rows_per_group, seed=seed + 3)
    features = ["pages_visited", "lead_source"]

    split_a = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=seed,
        group_column="account_id",
    )
    split_b = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=seed,
        group_column="account_id",
    )

    assert split_a.split_strategy == "group"
    assert split_a.cal_indices is not None and split_a.sel_indices is not None
    assert split_a.X_cal is not None and split_a.X_sel is not None
    assert split_a.train_indices == split_b.train_indices
    assert split_a.cal_indices == split_b.cal_indices
    assert split_a.sel_indices == split_b.sel_indices
    assert split_a.test_indices == split_b.test_indices

    # Row-index disjointness and exact union of validation partition
    assert set(split_a.cal_indices) | set(split_a.sel_indices) == set(split_a.valid_indices)
    assert set(split_a.cal_indices).isdisjoint(set(split_a.sel_indices))
    pd.testing.assert_frame_equal(
        split_a.X_cal.reset_index(drop=True),
        df.loc[split_a.cal_indices, features].reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        split_a.X_sel.reset_index(drop=True),
        df.loc[split_a.sel_indices, features].reset_index(drop=True),
    )

    # No group appears in more than one part (including calibration vs selection!)
    train_groups = set(df.loc[split_a.train_indices, "account_id"])
    cal_groups = set(df.loc[split_a.cal_indices, "account_id"])
    sel_groups = set(df.loc[split_a.sel_indices, "account_id"])
    test_groups = set(df.loc[split_a.test_indices, "account_id"])

    assert cal_groups and sel_groups
    assert cal_groups.isdisjoint(sel_groups)
    assert train_groups.isdisjoint(cal_groups)
    assert train_groups.isdisjoint(sel_groups)
    assert train_groups.isdisjoint(test_groups)
    assert cal_groups.isdisjoint(test_groups)
    assert sel_groups.isdisjoint(test_groups)


@h_settings(max_examples=12, deadline=None)
@given(
    n_rows=st.integers(min_value=60, max_value=140),
    seed=st.integers(min_value=0, max_value=5000),
    with_ties=st.booleans(),
)
def test_chronological_split_orders_train_cal_sel_test_strictly_and_preserves_indices(
    n_rows: int, seed: int, with_ties: bool
):
    df = _build_chronological_leads_df(n_rows, seed=seed + 9, with_ties=with_ties)
    features = ["pages_visited", "lead_source"]

    split_a = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=seed,
        time_column="created_at",
    )
    split_b = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=seed,
        time_column="created_at",
    )

    assert split_a.split_strategy == "chronological"
    assert split_a.cal_indices is not None and split_a.sel_indices is not None
    assert split_a.X_cal is not None and split_a.X_sel is not None
    assert split_a.cal_indices == split_b.cal_indices
    assert split_a.sel_indices == split_b.sel_indices

    # Original CSV row indices preserved despite shuffled input
    assert set(split_a.cal_indices) | set(split_a.sel_indices) == set(split_a.valid_indices)
    assert set(split_a.cal_indices).isdisjoint(set(split_a.sel_indices))
    pd.testing.assert_frame_equal(
        split_a.X_cal.reset_index(drop=True),
        df.loc[split_a.cal_indices, features].reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        split_a.X_sel.reset_index(drop=True),
        df.loc[split_a.sel_indices, features].reset_index(drop=True),
    )

    # Strict chronological ordering: train < calibration < selection < test
    parsed_times = pd.to_datetime(df["created_at"])
    train_t = parsed_times.loc[split_a.train_indices]
    cal_t = parsed_times.loc[split_a.cal_indices]
    sel_t = parsed_times.loc[split_a.sel_indices]
    test_t = parsed_times.loc[split_a.test_indices]

    assert train_t.max() < cal_t.min()
    assert cal_t.max() < sel_t.min()
    assert sel_t.max() < test_t.min()


def test_group_and_time_together_rejected_with_standard_error():
    df = _build_chronological_leads_df(80, seed=17, with_ties=False)
    df["account_id"] = [f"acct_{i % 10:02d}" for i in range(len(df))]

    with pytest.raises(ValidationFailed) as exc_info:
        temporary_prepare_split(
            df,
            target_column="converted",
            positive_label="1",
            confirmed_features=["pages_visited", "lead_source"],
            seed=42,
            group_column="account_id",
            time_column="created_at",
        )
    assert exc_info.value.code == "VALIDATION_ERROR"
    assert exc_info.value.status_code == 422
    assert "group_column" in exc_info.value.message and "time_column" in exc_info.value.message

    # Also rejected in temporary_partition_validation_split when both series are passed
    base = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=["pages_visited", "lead_source"],
        seed=42,
    )
    unpartitioned = PreparedSplit(
        X_train=base.X_train,
        X_valid=base.X_valid,
        X_test=base.X_test,
        y_train=base.y_train,
        y_valid=base.y_valid,
        y_test=base.y_test,
        train_indices=base.train_indices,
        valid_indices=base.valid_indices,
        test_indices=base.test_indices,
        split_strategy="stratified",
        split_class_balance=base.split_class_balance,
        input_columns=base.input_columns,
        input_dtypes=base.input_dtypes,
        excluded_columns=base.excluded_columns,
        numeric_columns=base.numeric_columns,
        categorical_columns=base.categorical_columns,
        target_column=base.target_column,
        positive_label=base.positive_label,
        classes=base.classes,
        seed=base.seed,
        warnings=base.warnings,
    )
    with pytest.raises(ValidationFailed) as part_exc:
        temporary_partition_validation_split(
            unpartitioned,
            valid_groups=df.loc[base.valid_indices, "account_id"],
            valid_times=df.loc[base.valid_indices, "created_at"],
        )
    assert part_exc.value.code == "VALIDATION_ERROR"
    assert part_exc.value.status_code == 422


def test_fewer_than_two_groups_in_validation_raises_standard_error():
    df = _build_grouped_leads_df(n_groups=3, rows_per_group=10, seed=21)
    # 3 distinct groups -> outer 60/20/20 gives only 1 group to validation -> must fail (< 2 groups)
    with pytest.raises(ValidationFailed) as exc_info:
        temporary_prepare_split(
            df,
            target_column="converted",
            positive_label="1",
            confirmed_features=["pages_visited", "lead_source"],
            seed=42,
            group_column="account_id",
        )
    assert exc_info.value.code == "VALIDATION_ERROR"
    assert exc_info.value.status_code == 422
    assert "2" in exc_info.value.message and "group" in exc_info.value.message.lower()

    # Also test temporary_partition_validation_split directly with 1 group in validation
    base = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=["pages_visited", "lead_source"],
        seed=42,
    )
    unpartitioned = PreparedSplit(
        X_train=base.X_train,
        X_valid=base.X_valid,
        X_test=base.X_test,
        y_train=base.y_train,
        y_valid=base.y_valid,
        y_test=base.y_test,
        train_indices=base.train_indices,
        valid_indices=base.valid_indices,
        test_indices=base.test_indices,
        split_strategy="group",
        split_class_balance=base.split_class_balance,
        input_columns=base.input_columns,
        input_dtypes=base.input_dtypes,
        excluded_columns=base.excluded_columns,
        numeric_columns=base.numeric_columns,
        categorical_columns=base.categorical_columns,
        target_column=base.target_column,
        positive_label=base.positive_label,
        classes=base.classes,
        seed=base.seed,
        warnings=base.warnings,
    )
    single_group = pd.Series(["only_one_account"] * len(base.X_valid))
    with pytest.raises(ValidationFailed) as part_exc:
        temporary_partition_validation_split(unpartitioned, valid_groups=single_group)
    assert part_exc.value.code == "VALIDATION_ERROR"
    assert part_exc.value.status_code == 422


def test_train_models_job_honors_group_and_time_columns_from_session_config(
    settings, fixture_bytes
):
    small_thresholds = get_thresholds().model_copy(
        update={"min_split_class_count": 2, "min_split_groups": 2}
    )
    with TestClient(create_app(settings, small_thresholds)) as client:
        state = client.app.state.sieve

        # 1. Group split via session config on duplicate_entities.csv
        up_grp = client.post(
            "/api/v1/sessions",
            files={
                "file": (
                    "duplicate_entities.csv",
                    fixture_bytes("duplicate_entities.csv"),
                    "text/csv",
                )
            },
        )
        assert up_grp.status_code == 201
        sid_grp = up_grp.json()["session_id"]
        cfg_grp = client.put(
            f"/api/v1/sessions/{sid_grp}/config",
            json={
                "target_column": "converted",
                "positive_label": "1",
                "prediction_moment": "before demo",
                "confirmed_features": [
                    "industry",
                    "company_size",
                    "pages_visited",
                    "emails_opened",
                ],
                "primary_metric": "pr_auc",
                "group_column": "account_id",
                # Training requires accepting the fixture's real warnings (T-014).
                "acknowledged_warnings": ["DUPLICATE_IDS:lead_id", "DUPLICATE_ROWS:dataset"],
            },
        )
        assert cfg_grp.status_code == 200, cfg_grp.text
        res_grp = client.post(
            f"/api/v1/sessions/{sid_grp}/train",
            json={"models": ["logistic_regression"], "seed": 42},
        )
        assert res_grp.status_code == 202
        state.jobs.wait(res_grp.json()["job_id"], timeout=20)
        job_grp = client.get(f"/api/v1/sessions/{sid_grp}/jobs/{res_grp.json()['job_id']}").json()
        assert job_grp["status"] == "SUCCEEDED", job_grp
        assert job_grp["result"]["split_strategy"] == "group"

        # 2. Chronological split via session config on clean_leads.csv
        up_time = client.post(
            "/api/v1/sessions",
            files={"file": ("clean_leads.csv", fixture_bytes("clean_leads.csv"), "text/csv")},
        )
        assert up_time.status_code == 201
        sid_time = up_time.json()["session_id"]
        cfg_time = client.put(
            f"/api/v1/sessions/{sid_time}/config",
            json={
                "target_column": "converted",
                "positive_label": "1",
                "prediction_moment": "before demo",
                "confirmed_features": [
                    "industry",
                    "company_size",
                    "pages_visited",
                    "emails_opened",
                ],
                "primary_metric": "pr_auc",
                "time_column": "created_at",
            },
        )
        assert cfg_time.status_code == 200, cfg_time.text
        res_time = client.post(
            f"/api/v1/sessions/{sid_time}/train",
            json={"models": ["logistic_regression"], "seed": 42},
        )
        assert res_time.status_code == 202
        state.jobs.wait(res_time.json()["job_id"], timeout=20)
        job_time = client.get(
            f"/api/v1/sessions/{sid_time}/jobs/{res_time.json()['job_id']}"
        ).json()
        assert job_time["status"] == "SUCCEEDED", job_time
        assert job_time["result"]["split_strategy"] == "chronological"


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


# --- End-to-end training + calibration + comparison tests ----------------------------
def test_calibrated_training_never_touches_test_and_isolates_cal_from_sel():
    df = _build_synthetic_leads_df(160, seed=91, include_missing=True)
    features = ["pages_visited", "emails_opened", "lead_source", "industry"]
    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=42,
    )
    assert split.X_cal is not None and split.X_sel is not None
    assert split.y_cal is not None and split.y_sel is not None

    guarded = PreparedSplit(
        X_train=split.X_train,
        X_valid=split.X_valid,
        X_test=_ForbiddenTestSplit(),  # type: ignore[arg-type]
        y_train=split.y_train,
        y_valid=split.y_valid,
        y_test=_ForbiddenTestSplit(),  # type: ignore[arg-type]
        train_indices=split.train_indices,
        valid_indices=split.valid_indices,
        test_indices=split.test_indices,
        split_strategy=split.split_strategy,
        split_class_balance=split.split_class_balance,
        input_columns=split.input_columns,
        input_dtypes=split.input_dtypes,
        excluded_columns=split.excluded_columns,
        numeric_columns=split.numeric_columns,
        categorical_columns=split.categorical_columns,
        target_column=split.target_column,
        positive_label=split.positive_label,
        classes=split.classes,
        seed=split.seed,
        warnings=split.warnings,
        X_cal=split.X_cal,
        X_sel=split.X_sel,
        y_cal=split.y_cal,
        y_sel=split.y_sel,
        cal_indices=split.cal_indices,
        sel_indices=split.sel_indices,
    )
    fp = DatasetFingerprint(sha256="f" * 64, rows=len(df), columns=df.shape[1])

    lr_run = train_logistic_regression_run(
        guarded,
        temporary_build_preprocessor(
            "logistic_regression", split.numeric_columns, split.categorical_columns
        ),
        dataset=fp,
        prediction_moment="before call",
        primary_metric="pr_auc",
        k=10,
        calibrate=True,
    )
    xgb_run = train_xgboost_run(
        guarded,
        temporary_build_preprocessor("xgboost", split.numeric_columns, split.categorical_columns),
        dataset=fp,
        prediction_moment="before call",
        primary_metric="pr_auc",
        k=10,
        calibrate=True,
    )

    for run in (lr_run, xgb_run):
        rec = run.experiment_record
        assert rec.test_metrics is None
        assert rec.selection_basis == "validation_selection"
        assert rec.calibration is not None
        assert rec.calibration.calibration_set_size == len(split.y_cal)
        assert rec.calibration.selection_set_size == len(split.y_sel)
        assert rec.validation_metrics.log_loss is not None
        assert run.metadata.score_type == rec.score_type
        assert run.metadata.calibration_method == rec.calibration.selected_method
        assert (run.calibrator is not None) == (rec.score_type == "calibrated")


def test_full_api_train_and_models_include_calibration_report_and_artifacts(
    settings, fixture_bytes
):
    small_thresholds = get_thresholds().model_copy(
        update={"min_split_class_count": 2, "min_split_groups": 2}
    )
    with TestClient(create_app(settings, small_thresholds)) as client:
        state = client.app.state.sieve
        upload = client.post(
            "/api/v1/sessions",
            files={"file": ("clean_leads.csv", fixture_bytes("clean_leads.csv"), "text/csv")},
        )
        assert upload.status_code == 201
        session_id = upload.json()["session_id"]

        cfg = client.put(
            f"/api/v1/sessions/{session_id}/config",
            json={
                "target_column": "converted",
                "positive_label": "1",
                "prediction_moment": "after first contact, before demo",
                "confirmed_features": [
                    "industry",
                    "company_size",
                    "lead_source",
                    "country",
                    "pages_visited",
                    "emails_opened",
                    "days_since_first_touch",
                ],
                "primary_metric": "pr_auc",
                "k": 15,
            },
        )
        assert cfg.status_code == 200

        res = client.post(
            f"/api/v1/sessions/{session_id}/train",
            json={"models": ["logistic_regression", "xgboost"], "seed": 42},
        )
        assert res.status_code == 202
        job_id = res.json()["job_id"]
        state.jobs.wait(job_id, timeout=20)
        job = client.get(f"/api/v1/sessions/{session_id}/jobs/{job_id}").json()
        assert job["status"] == "SUCCEEDED", job
        result = job["result"]
        assert result["selection_basis"] == "validation_selection"
        assert result["test_evaluation_count"] == 1

        # Verify persisted run artifacts and calibrator.joblib consistency
        for entry in result["models"]:
            run_id = entry["run_id"]
            rec = load_experiment_record(state.store, session_id, run_id)
            meta = load_run_metadata(state.store, session_id, run_id)
            run_dir = state.store.resolve_in_session(session_id, RUNS_DIRNAME, run_id)
            cal_path = run_dir / CALIBRATOR_FILENAME

            assert rec.calibration is not None
            assert rec.selection_basis == "validation_selection"
            assert meta.score_type == rec.score_type
            assert meta.calibration_method == rec.calibration.selected_method
            assert "calibration" in rec.split_class_balance
            assert "selection" in rec.split_class_balance
            if rec.score_type == "calibrated":
                assert cal_path.is_file()
                cal = load_calibrator(state.store, session_id, run_id)
                assert isinstance(cal, ProbabilityCalibrator)
                assert cal.schema_version == CALIBRATOR_SCHEMA_VERSION
                assert cal.run_id == run_id
                assert cal.method == meta.calibration_method
                probs = cal.calibrate(np.array([0.2, 0.5, 0.8]))
                assert probs.shape == (3,)
                assert np.all((probs >= 0.0) & (probs <= 1.0))
            else:
                assert not cal_path.exists()
                assert rec.calibration.selected_method == "uncalibrated"

        # GET /models exposes calibration report, candidate metrics, and Plotly curve JSON
        cmp_res = client.get(f"/api/v1/sessions/{session_id}/models")
        assert cmp_res.status_code == 200, cmp_res.text
        cmp = ModelComparison.model_validate(cmp_res.json())
        assert cmp.selection_basis == "validation_selection"
        assert [b.name for b in cmp.baselines] == ["random_ranking", "prior_rate"]

        for m in cmp.models:
            assert m.status == "ok"
            assert m.calibration is not None
            assert m.calibrated == (m.calibration.score_type == "calibrated")
            assert m.calibration.plot is not None
            assert "data" in m.calibration.plot and "layout" in m.calibration.plot
            assert len(m.calibration.curve) == DEFAULT_CALIBRATION_BINS
            assert {c.method for c in m.calibration.candidates} == {
                "uncalibrated",
                "platt",
                "isotonic",
            }
            if not m.calibrated:
                assert any("relative rankings" in note for note in m.limitations)


def test_train_models_job_evaluates_isotonic_when_calibration_meets_threshold(store, fixture_bytes):
    from app.ml.train import train_models_job
    from app.schemas.workflow import SessionConfigResponse

    session = store.create(fixture_bytes("clean_leads.csv"))
    meta = store.load(session.session_id)
    cfg = SessionConfigResponse(
        session_id=session.session_id,
        updated_at=meta.created_at,
        target_column="converted",
        positive_label="1",
        prediction_moment="after first contact",
        confirmed_features=["industry", "company_size", "pages_visited", "emails_opened"],
        primary_metric="pr_auc",
        k=10,
    )
    store.save_metadata(meta.model_copy(update={"config": cfg.model_dump(mode="json")}))

    # clean_leads.csv has 30 calibration rows; set isotonic_min_rows=20 to exercise both
    # Platt and isotonic end-to-end inside train_models_job without a massive CSV.
    result_a = train_models_job(
        {
            "session_id": session.session_id,
            "models": ["logistic_regression", "xgboost"],
            "seed": 42,
        },
        lambda _p, _m: None,
        store=store,
        isotonic_min_rows=20,
    )
    result_b = train_models_job(
        {
            "session_id": session.session_id,
            "models": ["logistic_regression", "xgboost"],
            "seed": 42,
        },
        lambda _p, _m: None,
        store=store,
        isotonic_min_rows=20,
    )
    assert result_a["selected_model"] == result_b["selected_model"]
    assert result_a["test_evaluation_count"] == 1
    assert result_a["baselines"] == result_b["baselines"]

    for m_a, m_b in zip(result_a["models"], result_b["models"], strict=True):
        rec_a = load_experiment_record(store, session.session_id, m_a["run_id"])
        rec_b = load_experiment_record(store, session.session_id, m_b["run_id"])
        assert rec_a.calibration is not None and rec_b.calibration is not None
        assert rec_a.calibration == rec_b.calibration
        assert rec_a.validation_metrics == rec_b.validation_metrics
        assert rec_a.test_metrics == rec_b.test_metrics
        by_method = {c.method: c for c in rec_a.calibration.candidates}
        assert by_method["uncalibrated"].status == "evaluated"
        assert by_method["platt"].status == "evaluated"
        assert by_method["isotonic"].status == "evaluated"


# --- Fix 1: strict binary label validation before int64 cast -------------------------
@pytest.mark.parametrize(
    "y_valid",
    [
        [True, False, True, False],
        np.array([True, False, True, False], dtype=np.bool_),
        [0, 1, 0, 1],
        np.array([0, 1, 0, 1], dtype=np.int8),
        np.array([0, 1, 0, 1], dtype=np.uint8),
        [0.0, 1.0, 0.0, 1.0],
        np.array([0.0, 1.0, -0.0, 1.0], dtype=np.float32),
        np.array([True, 0, 1.0, False], dtype=object),
    ],
)
def test_strict_binary_label_validation_accepts_valid_inputs(y_valid):
    scores = [0.2, 0.8, 0.3, 0.7]
    validated = validate_binary_labels(y_valid)
    assert validated.dtype == np.int64
    assert set(validated.tolist()).issubset({0, 1})

    curve = compute_calibration_curve(y_valid, scores, n_bins=4)
    assert sum(b.count for b in curve) == 4
    loss = compute_log_loss(y_valid, scores)
    assert np.isfinite(loss) and loss >= 0.0
    metrics = compute_metrics(y_valid, scores, k=2)
    assert metrics.brier is not None and 0.0 <= metrics.brier <= 1.0
    outcome = fit_and_select_calibrator(
        scores, y_valid, scores, y_valid, isotonic_min_rows=100, seed=42
    )
    assert outcome.report.calibration_set_size == 4
    evaluator = SingleTouchTestEvaluator(np.zeros((4, 1)), y_valid)
    assert evaluator.y_test.dtype == np.int64


@pytest.mark.parametrize(
    "y_invalid",
    [
        [0.0, 0.5, 1.0, 0.0],
        [0.0, 1.0000000001, 0.0, 1.0],
        [0, 1, 2, 0],
        [-1, 0, 1, 0],
        [0.0, np.nan, 1.0, 0.0],
        [0.0, np.inf, 1.0, 0.0],
        [0.0, -np.inf, 1.0, 0.0],
        ["0", "1", "0", "1"],
        [0, None, 1, 0],
        np.array([0, 2**63, 1, 0], dtype=np.uint64),
    ],
)
def test_strict_binary_label_validation_rejects_invalid_inputs(y_invalid):
    valid_y = [0, 1, 0, 1]
    scores = [0.2, 0.8, 0.3, 0.7]

    with pytest.raises(ValueError):
        validate_binary_labels(y_invalid)
    with pytest.raises(ValueError):
        compute_calibration_curve(y_invalid, scores, n_bins=4)
    with pytest.raises(ValueError):
        compute_log_loss(y_invalid, scores)
    with pytest.raises(ValueError):
        fit_and_select_calibrator(scores, y_invalid, scores, valid_y, isotonic_min_rows=100)
    with pytest.raises(ValueError):
        fit_and_select_calibrator(scores, valid_y, scores, y_invalid, isotonic_min_rows=100)
    with pytest.raises(ValueError):
        compute_metrics(y_invalid, scores, k=2)
    with pytest.raises(ValueError):
        SingleTouchTestEvaluator(np.zeros((4, 1)), y_invalid)


# --- Fix 2: reject out-of-range and non-finite scores instead of silent clipping -----
@pytest.mark.parametrize(
    "bad_score",
    [-0.1, 1.1, -1e-8, 1.0 + 1e-8, float("nan"), float("inf"), float("-inf")],
)
def test_out_of_range_and_non_finite_scores_rejected_everywhere(bad_score: float):
    raw_cal, y_cal = _make_miscalibrated_scores(80, seed=31)
    platt_cal, platt_skip = _fit_platt_calibrator(raw_cal, y_cal, seed=42)
    iso_cal, iso_skip = _fit_isotonic_calibrator(raw_cal, y_cal)
    assert platt_cal is not None and platt_skip is None
    assert iso_cal is not None and iso_skip is None

    bad_batch = np.array([0.2, bad_score, 0.7, 0.8], dtype=np.float64)
    y_batch = np.array([0, 1, 0, 1], dtype=np.int64)
    valid_batch = np.array([0.2, 0.5, 0.7, 0.8], dtype=np.float64)

    with pytest.raises(ValueError):
        validate_probability_scores(bad_batch)
    with pytest.raises(ValueError):
        _fit_platt_calibrator(bad_batch, y_batch, seed=42)
    with pytest.raises(ValueError):
        _fit_isotonic_calibrator(bad_batch, y_batch)
    with pytest.raises(ValueError):
        platt_cal.calibrate(bad_batch)
    with pytest.raises(ValueError):
        platt_cal.predict_proba(bad_batch)
    with pytest.raises(ValueError):
        iso_cal.calibrate(bad_batch)
    with pytest.raises(ValueError):
        iso_cal.predict_proba(bad_batch)
    with pytest.raises(ValueError):
        apply_calibrator(bad_batch, platt_cal)
    with pytest.raises(ValueError):
        apply_calibrator(bad_batch, iso_cal)
    with pytest.raises(ValueError):
        apply_calibrator(bad_batch, None)
    with pytest.raises(ValueError):
        fit_and_select_calibrator(bad_batch, y_batch, valid_batch, y_batch, isotonic_min_rows=2)
    with pytest.raises(ValueError):
        fit_and_select_calibrator(valid_batch, y_batch, bad_batch, y_batch, isotonic_min_rows=2)
    with pytest.raises(ValueError):
        compute_calibration_curve(y_batch, bad_batch, n_bins=4)
    with pytest.raises(ValueError):
        compute_log_loss(y_batch, bad_batch)
    with pytest.raises(ValueError):
        compute_metrics(y_batch, bad_batch, k=2)


def test_score_tolerance_accepts_float_rounding_and_preserves_logit_safety():
    assert SCORE_TOLERANCE == 1e-9

    raw_cal, y_cal = _make_miscalibrated_scores(120, seed=41)
    platt_cal, _ = _fit_platt_calibrator(raw_cal, y_cal, seed=42)
    iso_cal, _ = _fit_isotonic_calibrator(raw_cal, y_cal)
    assert platt_cal is not None and iso_cal is not None

    near_boundary = np.array([-1e-10, 0.0, 0.5, 1.0, 1.0000000001], dtype=np.float64)
    y_small = np.array([0, 0, 1, 1, 1], dtype=np.int64)

    clipped = validate_probability_scores(near_boundary)
    np.testing.assert_array_equal(clipped, np.array([0.0, 0.0, 0.5, 1.0, 1.0], dtype=np.float64))

    uncal = apply_calibrator(near_boundary, None)
    np.testing.assert_array_equal(uncal, clipped)

    # Empty array still allowed on calibrate / apply_calibrator
    assert apply_calibrator([], None).shape == (0,)
    assert platt_cal.calibrate([]).shape == (0,)
    assert iso_cal.calibrate([]).shape == (0,)

    # Platt (_safe_logits) and isotonic handle boundary values 0.0, 1.0, and 1.0000000001 cleanly
    platt_out = platt_cal.calibrate(near_boundary)
    iso_out = iso_cal.calibrate(near_boundary)
    assert np.all(np.isfinite(platt_out)) and np.all((platt_out >= 0.0) & (platt_out <= 1.0))
    assert np.all(np.isfinite(iso_out)) and np.all((iso_out >= 0.0) & (iso_out <= 1.0))

    # fit_and_select_calibrator and compute_metrics accept rounding within SCORE_TOLERANCE
    raw_cal_boundary = raw_cal.copy()
    raw_cal_boundary[0] = 1.0000000001
    raw_cal_boundary[1] = -1e-10
    outcome = fit_and_select_calibrator(
        raw_cal_boundary, y_cal, near_boundary, y_small, isotonic_min_rows=100, seed=42
    )
    assert np.all((outcome.selection_scores >= 0.0) & (outcome.selection_scores <= 1.0))

    metrics = compute_metrics(y_small, near_boundary, k=3)
    assert metrics.brier is not None and 0.0 <= metrics.brier <= 1.0
    assert metrics.log_loss is not None and np.isfinite(metrics.log_loss)


# --- Fix 3: bind calibrator.joblib to run_id and validate in load_calibrator ---------
def _save_calibrated_run_fixture(store, *, run_id: str = "run_lr_calbind01"):
    """Persist a deterministic calibrated run so load_calibrator tests are self-contained."""
    df = _build_synthetic_leads_df(160, seed=91, include_missing=False)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    session = store.create(csv_bytes)
    features = ["pages_visited", "emails_opened", "lead_source", "industry"]
    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=42,
    )
    prep = temporary_build_preprocessor(
        "logistic_regression", split.numeric_columns, split.categorical_columns
    )
    fp = DatasetFingerprint(sha256="a" * 64, rows=len(df), columns=df.shape[1])
    trained = train_logistic_regression_run(
        split,
        prep,
        dataset=fp,
        prediction_moment="before call",
        primary_metric="pr_auc",
        k=10,
        run_id=run_id,
        calibrate=False,
    )
    raw_cal, y_cal = _make_miscalibrated_scores(300, seed=101)
    raw_sel, y_sel = _make_miscalibrated_scores(300, seed=202)
    outcome = fit_and_select_calibrator(
        raw_cal, y_cal, raw_sel, y_sel, isotonic_min_rows=1000, seed=42, run_id=run_id
    )
    assert outcome.calibrator is not None
    assert outcome.selected_method == "platt"
    assert outcome.calibrator.run_id == run_id

    meta = trained.metadata.model_copy(
        update={"score_type": "calibrated", "calibration_method": outcome.selected_method}
    )
    rec = trained.experiment_record.model_copy(
        update={"score_type": "calibrated", "calibration": outcome.report}
    )
    run_dir = save_run_artifacts(
        store,
        session.session_id,
        run_id,
        model=trained.model,
        pipeline=trained.pipeline,
        metadata=meta,
        experiment_record=rec,
        calibrator=outcome.calibrator,
    )
    return session.session_id, run_id, run_dir, outcome.calibrator, meta


def test_load_calibrator_accepts_valid_run_and_train_binds_run_id(store):
    session_id, run_id, _, original, meta = _save_calibrated_run_fixture(store)

    loaded = load_calibrator(store, session_id, run_id)
    assert isinstance(loaded, ProbabilityCalibrator)
    assert loaded.schema_version == CALIBRATOR_SCHEMA_VERSION
    assert loaded.method == meta.calibration_method == "platt"
    assert loaded.run_id == run_id == meta.run_id

    probe = np.array([0.1, 0.5, 0.9], dtype=np.float64)
    np.testing.assert_allclose(loaded.calibrate(probe), original.calibrate(probe))

    # Also confirm train_logistic_regression_run(..., calibrate=True) sets run_id when calibrated
    df = _build_synthetic_leads_df(160, seed=91, include_missing=True)
    features = ["pages_visited", "emails_opened", "lead_source", "industry"]
    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=42,
    )
    fp = DatasetFingerprint(sha256="b" * 64, rows=len(df), columns=df.shape[1])
    trained_lr = train_logistic_regression_run(
        split,
        temporary_build_preprocessor(
            "logistic_regression", split.numeric_columns, split.categorical_columns
        ),
        dataset=fp,
        prediction_moment="before call",
        primary_metric="pr_auc",
        k=10,
        run_id="run_lr_bound0001",
        calibrate=True,
    )
    if trained_lr.calibrator is not None:
        assert trained_lr.calibrator.run_id == "run_lr_bound0001"
        assert trained_lr.calibrator.schema_version == CALIBRATOR_SCHEMA_VERSION


def test_load_calibrator_rejects_wrong_run_id_method_schema_and_type(store):
    session_id, run_id, run_dir, valid_cal, meta = _save_calibrated_run_fixture(store)
    cal_path = run_dir / CALIBRATOR_FILENAME
    meta_path = run_dir / METADATA_FILENAME

    # 1. Wrong run_id in calibrator.joblib (different run_id and None)
    wrong_run = ProbabilityCalibrator(
        method="platt", estimator=valid_cal.estimator, run_id="run_lr_other999"
    )
    joblib.dump(wrong_run, cal_path)
    with pytest.raises(SessionCorrupted):
        load_calibrator(store, session_id, run_id)

    unbound = ProbabilityCalibrator(method="platt", estimator=valid_cal.estimator, run_id=None)
    joblib.dump(unbound, cal_path)
    with pytest.raises(SessionCorrupted):
        load_calibrator(store, session_id, run_id)

    # 2. Wrong method (isotonic object saved under platt metadata)
    raw_cal, y_cal = _make_miscalibrated_scores(100, seed=7)
    iso_cal, _ = _fit_isotonic_calibrator(raw_cal, y_cal, run_id=run_id)
    assert iso_cal is not None
    joblib.dump(iso_cal, cal_path)
    with pytest.raises(SessionCorrupted):
        load_calibrator(store, session_id, run_id)

    # 3. Wrong schema_version (integer mismatch and bool masquerading as 1)
    bad_schema = ProbabilityCalibrator(
        method="platt", estimator=valid_cal.estimator, schema_version=2, run_id=run_id
    )
    joblib.dump(bad_schema, cal_path)
    with pytest.raises(SessionCorrupted):
        load_calibrator(store, session_id, run_id)

    bool_schema = ProbabilityCalibrator(
        method="platt", estimator=valid_cal.estimator, run_id=run_id
    )
    bool_schema.schema_version = True  # type: ignore[assignment]
    joblib.dump(bool_schema, cal_path)
    with pytest.raises(SessionCorrupted):
        load_calibrator(store, session_id, run_id)

    # 4. Wrong object type (not ProbabilityCalibrator)
    joblib.dump({"method": "platt", "run_id": run_id, "schema_version": 1}, cal_path)
    with pytest.raises(SessionCorrupted):
        load_calibrator(store, session_id, run_id)

    # 5. Corrupted unreadable bytes
    cal_path.write_bytes(b"not-a-valid-joblib-payload")
    with pytest.raises(SessionCorrupted):
        load_calibrator(store, session_id, run_id)

    # 6. Metadata run_id disagrees with run folder name (even if calibrator matches metadata)
    mismatched_cal = ProbabilityCalibrator(
        method="platt", estimator=valid_cal.estimator, run_id="run_lr_other999"
    )
    joblib.dump(mismatched_cal, cal_path)
    mismatched_meta = meta.model_copy(update={"run_id": "run_lr_other999"})
    atomic_write_json(meta_path, mismatched_meta.model_dump(mode="json"))
    with pytest.raises(SessionCorrupted):
        load_calibrator(store, session_id, run_id)


def test_load_calibrator_rejects_path_outside_session_root(store, tmp_path):
    session_id, run_id, run_dir, valid_cal, _ = _save_calibrated_run_fixture(store)

    # Traversal in run_id and session_id
    with pytest.raises(ValidationFailed):
        load_calibrator(store, session_id, "../outside")
    with pytest.raises(ValidationFailed):
        load_calibrator(store, session_id, f"{run_id}/../../outside")
    with pytest.raises(InvalidSessionId):
        load_calibrator(store, "../outside", run_id)

    # Symlink escaping session root (points to a valid calibrator file outside store.root)
    outside_cal = tmp_path / "outside_calibrator.joblib"
    joblib.dump(valid_cal, outside_cal)
    cal_path = run_dir / CALIBRATOR_FILENAME
    cal_path.unlink()
    try:
        cal_path.symlink_to(outside_cal)
    except OSError:
        pytest.skip("Symlink creation is not permitted on this platform.")
    with pytest.raises(InvalidSessionId):
        load_calibrator(store, session_id, run_id)

    # Symlink pointing to another folder inside the session root is also rejected
    sibling_dir = store.resolve_in_session(session_id, RUNS_DIRNAME, "run_lr_sibling01")
    sibling_dir.mkdir(parents=True, exist_ok=True)
    sibling_cal = sibling_dir / CALIBRATOR_FILENAME
    joblib.dump(valid_cal, sibling_cal)
    cal_path.unlink()
    cal_path.symlink_to(sibling_cal)
    with pytest.raises(SessionCorrupted):
        load_calibrator(store, session_id, run_id)


@pytest.mark.parametrize("strategy", ["group", "chronological"])
def test_unpartitioned_group_and_time_splits_allowed_without_calibration_and_rejected_with_it(
    strategy: str,
):
    if strategy == "group":
        df = _build_grouped_leads_df(n_groups=12, rows_per_group=5, seed=71)
        full = temporary_prepare_split(
            df,
            target_column="converted",
            positive_label="1",
            confirmed_features=["pages_visited", "lead_source"],
            seed=42,
            group_column="account_id",
        )
    else:
        df = _build_chronological_leads_df(80, seed=73, with_ties=False)
        full = temporary_prepare_split(
            df,
            target_column="converted",
            positive_label="1",
            confirmed_features=["pages_visited", "lead_source"],
            seed=42,
            time_column="created_at",
        )

    # Simulate an unpartitioned A2 PreparedSplit (X_cal/X_sel omitted) with guarded test split
    unpartitioned = PreparedSplit(
        X_train=full.X_train,
        X_valid=full.X_valid,
        X_test=_ForbiddenTestSplit(),  # type: ignore[arg-type]
        y_train=full.y_train,
        y_valid=full.y_valid,
        y_test=_ForbiddenTestSplit(),  # type: ignore[arg-type]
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
    fp = DatasetFingerprint(sha256="c" * 64, rows=len(df), columns=df.shape[1])

    # Uncalibrated training works directly on X_valid without requiring an inner cal/sel partition
    uncal_run = train_logistic_regression_run(
        unpartitioned,
        temporary_build_preprocessor(
            "logistic_regression", full.numeric_columns, full.categorical_columns
        ),
        dataset=fp,
        prediction_moment="before call",
        primary_metric="pr_auc",
        k=5,
        run_id=f"run_lr_unpart_{strategy[:4]}",
        calibrate=False,
    )
    assert uncal_run.calibrator is None
    assert uncal_run.metadata.score_type == "relative"
    assert uncal_run.experiment_record.selection_basis == "validation"
    assert uncal_run.experiment_record.test_metrics is None

    # Calibrated training still refuses an unpartitioned group/chronological split (no leakage)
    with pytest.raises(ValidationFailed):
        train_logistic_regression_run(
            unpartitioned,
            temporary_build_preprocessor(
                "logistic_regression", full.numeric_columns, full.categorical_columns
            ),
            dataset=fp,
            prediction_moment="before call",
            primary_metric="pr_auc",
            k=5,
            run_id=f"run_lr_calfail_{strategy[:3]}",
            calibrate=True,
        )
