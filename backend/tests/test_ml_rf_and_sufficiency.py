"""Tests for T-046 (Random Forest) and T-047 (sufficiency gate + class-imbalance handling).

Tests assert on properties (schemas, determinism, ranges, train-only preprocessing & weight
calculation, per-split sufficiency error messages, calibration-size warning, and A4 reload
compatibility), never on exact metric values.
"""

from __future__ import annotations

import io
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import settings as h_settings
from hypothesis import strategies as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from app.config.thresholds import get_thresholds
from app.core.errors import ValidationFailed
from app.core.export import build_report
from app.main import create_app
from app.ml.calibration import CALIBRATOR_SCHEMA_VERSION, ProbabilityCalibrator
from app.ml.contracts import (
    ExcludedColumn,
    PreparedSplit,
    encode_binary_target,
    temporary_build_preprocessor,
    temporary_partition_validation_split,
    temporary_prepare_split,
)
from app.ml.storage import (
    CALIBRATOR_FILENAME,
    EXPERIMENT_RECORD_FILENAME,
    METADATA_FILENAME,
    MODEL_FILENAME,
    PIPELINE_FILENAME,
    RUNS_DIRNAME,
    load_calibrator,
    load_experiment_record,
    load_run_metadata,
)
from app.ml.sufficiency import SPLIT_PARTS, check_split_sufficiency
from app.ml.train import (
    DEFAULT_LR_HYPERPARAMETERS,
    DEFAULT_RF_HYPERPARAMETERS,
    DEFAULT_XGB_HYPERPARAMETERS,
    compute_class_imbalance,
    train_logistic_regression_run,
    train_models_job,
    train_random_forest_run,
    train_xgboost_run,
)
from app.schemas.experiment import DatasetFingerprint, ExperimentRecord
from app.schemas.workflow import ModelComparison
from tests.test_ml_train import (
    _assert_metrics_in_unit_range,
    _build_synthetic_leads_df,
    _ForbiddenTestSplit,
)


def _build_imbalanced_leads_df(
    n_rows: int = 2500,
    *,
    pos_rate: float = 0.10,
    seed: int = 42,
    n_groups: int | None = None,
) -> pd.DataFrame:
    """Synthetic leads fixture with configurable positive rate (~10%) and optional groups."""
    rng = np.random.default_rng(seed)

    if n_groups is not None:
        rows_per_group = n_rows // n_groups
        actual_rows = rows_per_group * n_groups
        pos_per_group = max(1, int(round(rows_per_group * pos_rate)))
        neg_per_group = rows_per_group - pos_per_group
        y_parts: list[np.ndarray] = []
        group_parts: list[list[str]] = []
        for g in range(n_groups):
            g_y = np.array([1] * pos_per_group + [0] * neg_per_group, dtype=np.int64)
            rng.shuffle(g_y)
            y_parts.append(g_y)
            group_parts.append([f"acct_{g:03d}"] * rows_per_group)
        y = np.concatenate(y_parts)
        accounts = [item for sub in group_parts for item in sub]
        n = actual_rows
    else:
        n = n_rows
        n_pos = int(round(n * pos_rate))
        y = np.array([1] * n_pos + [0] * (n - n_pos), dtype=np.int64)
        rng.shuffle(y)
        accounts = [f"acct_{i:04d}" for i in range(n)]

    pages = rng.normal(loc=8.0 + 5.0 * y, scale=2.5, size=n)
    emails = rng.normal(loc=4.0 + 3.0 * y, scale=2.0, size=n)
    days = rng.integers(1, 90, size=n).astype(float)
    sources = np.where(
        rng.random(n) < np.where(y == 1, 0.55, 0.2),
        "referral",
        rng.choice(["website", "partner", "event"], size=n),
    )
    industries = rng.choice(["software", "finance", "retail", "healthcare"], size=n)
    # Introduce a small deterministic amount of missingness
    pages[0] = np.nan
    sources = sources.astype(object)
    sources[1] = None

    return pd.DataFrame(
        {
            "lead_id": [f"lead_{i:05d}" for i in range(n)],
            "account_id": accounts,
            "pages_visited": pages,
            "emails_opened": emails,
            "days_since_first_touch": days,
            "lead_source": sources,
            "industry": industries,
            "converted": y,
        }
    )


def _make_synthetic_prepared_split(
    *,
    counts: dict[str, tuple[int, int]],
    split_strategy: str = "stratified",
    seed: int = 42,
) -> PreparedSplit:
    """Build a minimal valid PreparedSplit with exact (n_pos, n_neg) counts per part."""

    def _part(n_pos: int, n_neg: int, offset: int) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
        y = np.array([1] * n_pos + [0] * n_neg, dtype=np.int64)
        n = len(y)
        x = pd.DataFrame({"signal": np.arange(offset, offset + n, dtype=float)})
        return x, y, list(range(offset, offset + n))

    offset = 0
    X_train, y_train, train_idx = _part(*counts["train"], offset)
    offset += len(y_train)
    X_cal, y_cal, cal_idx = _part(*counts["calibration"], offset)
    offset += len(y_cal)
    X_sel, y_sel, sel_idx = _part(*counts["selection"], offset)
    offset += len(y_sel)
    X_test, y_test, test_idx = _part(*counts["test"], offset)

    X_valid = pd.concat([X_cal, X_sel], ignore_index=True)
    y_valid = np.concatenate([y_cal, y_sel])
    valid_idx = cal_idx + sel_idx

    return PreparedSplit(
        X_train=X_train,
        X_valid=X_valid,
        X_test=X_test,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        train_indices=train_idx,
        valid_indices=valid_idx,
        test_indices=test_idx,
        split_strategy=split_strategy,
        split_class_balance={
            "train": {"0": int(np.sum(y_train == 0)), "1": int(np.sum(y_train == 1))},
            "valid": {"0": int(np.sum(y_valid == 0)), "1": int(np.sum(y_valid == 1))},
            "calibration": {"0": int(np.sum(y_cal == 0)), "1": int(np.sum(y_cal == 1))},
            "selection": {"0": int(np.sum(y_sel == 0)), "1": int(np.sum(y_sel == 1))},
            "test": {"0": int(np.sum(y_test == 0)), "1": int(np.sum(y_test == 1))},
        },
        input_columns=["signal"],
        input_dtypes={"signal": "float64"},
        excluded_columns=[ExcludedColumn(name="lead_id", reason="not in confirmed_features")],
        numeric_columns=["signal"],
        categorical_columns=[],
        target_column="converted",
        positive_label="1",
        classes=[0, 1],
        seed=seed,
        X_cal=X_cal,
        X_sel=X_sel,
        y_cal=y_cal,
        y_sel=y_sel,
        cal_indices=cal_idx,
        sel_indices=sel_idx,
    )


# --- Config thresholds (T-047) -------------------------------------------------------
def test_sufficiency_thresholds_loaded_from_config():
    thresholds = get_thresholds()
    assert thresholds.min_split_class_count == 20
    assert thresholds.min_split_groups == 5
    assert thresholds.min_calibration_rows_warning == 1000


# --- T-046: Random Forest unit & property tests --------------------------------------
@h_settings(max_examples=8, deadline=None)
@given(
    n_rows=st.integers(min_value=60, max_value=110),
    seed=st.integers(min_value=0, max_value=5000),
    k=st.one_of(st.none(), st.integers(min_value=1, max_value=20)),
)
def test_random_forest_properties_unscaled_pipeline_and_determinism(
    n_rows: int, seed: int, k: int | None
):
    df = _build_synthetic_leads_df(n_rows, seed=seed + 23, include_missing=True)
    features = ["pages_visited", "emails_opened", "lead_source", "industry"]
    fp = DatasetFingerprint(sha256="r" * 64, rows=len(df), columns=df.shape[1])

    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=seed,
    )
    prep_a = temporary_build_preprocessor(
        "random_forest", split.numeric_columns, split.categorical_columns
    )
    prep_b = temporary_build_preprocessor(
        "random_forest", split.numeric_columns, split.categorical_columns
    )

    run_a = train_random_forest_run(
        split,
        prep_a,
        dataset=fp,
        prediction_moment="before first call",
        primary_metric="pr_auc",
        k=k,
        run_id="run_rf_det_aaaa1",
    )
    run_b = train_random_forest_run(
        split,
        prep_b,
        dataset=fp,
        prediction_moment="before first call",
        primary_metric="pr_auc",
        k=k,
        run_id="run_rf_det_bbbb2",
    )

    assert isinstance(run_a.model, RandomForestClassifier)
    rec = run_a.experiment_record
    meta = run_a.metadata

    assert rec.schema_version == 1
    assert rec.model_name == "random_forest"
    assert rec.preprocessing_config["numeric_scaler"] == "none"
    assert "scaler" not in run_a.pipeline.named_transformers_["num"].named_steps
    assert rec.score_type == "relative"
    assert rec.test_metrics is None
    assert rec.selected_for_test is False
    assert rec.test_evaluation_count == 0
    assert rec.seed == seed
    for param_name, param_val in DEFAULT_RF_HYPERPARAMETERS.items():
        assert rec.hyperparameters[param_name] == param_val
    assert rec.hyperparameters["random_state"] == seed
    _assert_metrics_in_unit_range(rec.validation_metrics, expect_k=k is not None)

    assert meta.schema_version == 1
    assert meta.model_type == "random_forest"
    assert meta.classes == [0, 1]
    assert meta.classes[-1] == 1
    assert list(run_a.model.classes_) == [0, 1]
    assert set(meta.feature_groups.keys()) == set(meta.feature_names_out)
    assert set(meta.feature_groups.values()).issubset(set(features))

    X_val_a = run_a.pipeline.transform(split.X_valid)
    X_val_b = run_b.pipeline.transform(split.X_valid)
    assert X_val_a.shape[1] == len(meta.feature_names_out)
    assert rec.validation_metrics == run_b.experiment_record.validation_metrics
    np.testing.assert_allclose(
        run_a.model.predict_proba(X_val_a),
        run_b.model.predict_proba(X_val_b),
    )


def test_random_forest_preprocessing_fitted_on_train_only():
    df = _build_synthetic_leads_df(80, seed=41, include_missing=False)
    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=["pages_visited", "lead_source"],
        seed=42,
    )
    split.X_valid.loc[0, "pages_visited"] = 9_999_999.0
    split.X_valid.loc[0, "lead_source"] = "unseen_rf_channel"
    assert split.X_sel is not None
    split.X_sel.loc[0, "pages_visited"] = 9_999_999.0
    split.X_sel.loc[0, "lead_source"] = "unseen_rf_channel"

    prep = temporary_build_preprocessor(
        "random_forest", split.numeric_columns, split.categorical_columns
    )
    run = train_random_forest_run(
        split,
        prep,
        dataset=DatasetFingerprint(sha256="a" * 64, rows=len(df), columns=df.shape[1]),
        prediction_moment="before call",
        primary_metric="pr_auc",
        k=5,
    )

    imputer = run.pipeline.named_transformers_["num"].named_steps["imputer"]
    expected_median = float(split.X_train["pages_visited"].median())
    np.testing.assert_allclose(imputer.statistics_[0], expected_median, rtol=1e-6)
    assert "scaler" not in run.pipeline.named_transformers_["num"].named_steps
    assert "lead_source_unseen_rf_channel" not in run.metadata.feature_names_out


@pytest.mark.parametrize("calibrate", [False, True])
def test_random_forest_never_touches_test_split_during_training(calibrate: bool):
    df = _build_synthetic_leads_df(100, seed=19, include_missing=True)
    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=["pages_visited", "lead_source"],
        seed=42,
    )
    guarded = replace(
        split,
        X_test=_ForbiddenTestSplit(),  # type: ignore[arg-type]
        y_test=_ForbiddenTestSplit(),  # type: ignore[arg-type]
    )
    prep = temporary_build_preprocessor(
        "random_forest", split.numeric_columns, split.categorical_columns
    )
    run = train_random_forest_run(
        guarded,
        prep,
        dataset=DatasetFingerprint(sha256="c" * 64, rows=len(df), columns=df.shape[1]),
        prediction_moment="before call",
        primary_metric="pr_auc",
        k=5,
        calibrate=calibrate,
    )
    assert run.experiment_record.test_metrics is None


@pytest.mark.parametrize(
    ("pos_raw", "neg_raw", "positive_label"),
    [
        ("converted", "not_converted", "converted"),
        (True, False, "True"),
    ],
)
def test_random_forest_positive_class_last_on_string_and_bool_targets(
    pos_raw: object, neg_raw: object, positive_label: str
):
    rng = np.random.default_rng(77)
    n = 120
    is_pos = np.array([1] * 60 + [0] * 60)
    rng.shuffle(is_pos)
    df = pd.DataFrame(
        {
            "signal": np.where(is_pos == 1, 10.0, -10.0) + rng.normal(0, 0.5, size=n),
            "segment": np.where(is_pos == 1, "enterprise", "smb"),
            "outcome": [pos_raw if flag else neg_raw for flag in is_pos],
        }
    )
    split = temporary_prepare_split(
        df,
        target_column="outcome",
        positive_label=positive_label,
        confirmed_features=["signal", "segment"],
        seed=42,
    )
    prep = temporary_build_preprocessor(
        "random_forest", split.numeric_columns, split.categorical_columns
    )
    run = train_random_forest_run(
        split,
        prep,
        dataset=DatasetFingerprint(sha256="d" * 64, rows=len(df), columns=df.shape[1]),
        prediction_moment="before demo",
        primary_metric="roc_auc",
        k=10,
    )
    assert list(run.model.classes_) == [0, 1]
    assert run.model.classes_[-1] == 1
    assert run.metadata.positive_label == positive_label

    probe = pd.DataFrame({"signal": [12.0, -12.0], "segment": ["enterprise", "smb"]})
    probs = run.model.predict_proba(run.pipeline.transform(probe))[:, -1]
    assert probs[0] > probs[1]


# --- T-047: Sufficiency gate unit tests (all parts, classes, groups, warning) --------
@pytest.mark.parametrize("failing_part", SPLIT_PARTS)
def test_sufficiency_gate_blocks_too_few_positives_in_each_part(failing_part: str):
    counts = {part: (25, 25) for part in SPLIT_PARTS}
    counts[failing_part] = (19, 25)
    split = _make_synthetic_prepared_split(counts=counts)

    with pytest.raises(ValidationFailed) as exc_info:
        check_split_sufficiency(split)

    assert exc_info.value.code == "VALIDATION_ERROR"
    assert exc_info.value.status_code == 422
    msg = exc_info.value.message
    assert failing_part in msg
    assert "positive" in msg
    assert "missing 1" in msg


@pytest.mark.parametrize("failing_part", SPLIT_PARTS)
def test_sufficiency_gate_blocks_too_few_negatives_in_each_part(failing_part: str):
    counts = {part: (25, 25) for part in SPLIT_PARTS}
    counts[failing_part] = (25, 17)
    split = _make_synthetic_prepared_split(counts=counts)

    with pytest.raises(ValidationFailed) as exc_info:
        check_split_sufficiency(split)

    assert exc_info.value.code == "VALIDATION_ERROR"
    assert exc_info.value.status_code == 422
    msg = exc_info.value.message
    assert failing_part in msg
    assert "negative" in msg
    assert "missing 3" in msg


@pytest.mark.parametrize("failing_part", SPLIT_PARTS)
def test_sufficiency_gate_blocks_too_few_groups_in_each_part(failing_part: str):
    counts = {part: (25, 25) for part in SPLIT_PARTS}
    split = _make_synthetic_prepared_split(counts=counts, split_strategy="group")

    split_groups: dict[str, list[str]] = {}
    for part in SPLIT_PARTS:
        n_part = sum(counts[part])
        n_groups = 4 if part == failing_part else 6
        split_groups[part] = [f"{part}_grp_{i % n_groups}" for i in range(n_part)]

    with pytest.raises(ValidationFailed) as exc_info:
        check_split_sufficiency(split, split_groups=split_groups)

    assert exc_info.value.code == "VALIDATION_ERROR"
    assert exc_info.value.status_code == 422
    msg = exc_info.value.message
    assert failing_part in msg
    assert "group" in msg
    assert "missing 1" in msg


def test_sufficiency_gate_requires_group_identifiers_for_group_split():
    counts = {part: (25, 25) for part in SPLIT_PARTS}
    split = _make_synthetic_prepared_split(counts=counts, split_strategy="group")

    with pytest.raises(ValidationFailed) as exc_info:
        check_split_sufficiency(split)
    assert exc_info.value.code == "VALIDATION_ERROR"
    assert "group" in exc_info.value.message.lower()


def test_sufficiency_gate_calibration_size_warning_uses_configured_threshold():
    # Below default min_calibration_rows_warning (1000): warning emitted, not an error
    counts_small = {
        "train": (60, 60),
        "calibration": (25, 25),
        "selection": (25, 25),
        "test": (25, 25),
    }
    split_small = _make_synthetic_prepared_split(counts=counts_small)
    result_small = check_split_sufficiency(split_small)
    assert len(result_small.warnings) == 1
    assert "50" in result_small.warnings[0]
    assert "1000" in result_small.warnings[0]

    # At or above configured threshold (injected without hardcoding): no warning
    custom_thresholds = get_thresholds().model_copy(update={"min_calibration_rows_warning": 50})
    result_ok = check_split_sufficiency(split_small, thresholds=custom_thresholds)
    assert result_ok.warnings == []

    # Exactly 1000 calibration rows with default thresholds: no warning
    counts_large = {
        "train": (100, 100),
        "calibration": (100, 900),
        "selection": (25, 25),
        "test": (25, 25),
    }
    split_large = _make_synthetic_prepared_split(counts=counts_large)
    result_large = check_split_sufficiency(split_large)
    assert result_large.warnings == []


def test_group_split_passes_default_gate_with_at_least_five_groups_per_part():
    # 60 groups * 50 rows/group = 3000 rows (~10% positives = 5 pos + 45 neg per group).
    # 60/20/20 + 50/50 -> train 36 groups, cal 6 (30 pos), sel 6 (30 pos), test 12 groups.
    df = _build_imbalanced_leads_df(n_rows=3000, pos_rate=0.10, seed=11, n_groups=60)
    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=["pages_visited", "emails_opened", "lead_source", "industry"],
        seed=42,
        group_column="account_id",
    )
    result = check_split_sufficiency(split, group_values=df["account_id"])
    assert result.part_group_counts is not None
    for part in SPLIT_PARTS:
        assert result.part_class_counts[part]["1"] >= 20
        assert result.part_class_counts[part]["0"] >= 20
        assert result.part_group_counts[part] >= 5
    # Calibration has 300 rows < 1000 -> warning present
    assert len(result.warnings) == 1


def test_outer_split_and_inner_partition_gap_is_closed():
    # 15 rows with 4 positives: outer 20% validation gets 3 rows (at most 1 positive),
    # which must be rejected cleanly with ValidationFailed rather than failing unexpectedly later.
    df_tiny = pd.DataFrame(
        {
            "signal": np.linspace(0.0, 1.0, 15),
            "converted": [1, 1, 1, 1] + [0] * 11,
        }
    )
    with pytest.raises(ValidationFailed) as exc_info:
        temporary_prepare_split(
            df_tiny,
            target_column="converted",
            positive_label="1",
            confirmed_features=["signal"],
            seed=42,
        )
    assert exc_info.value.code == "VALIDATION_ERROR"
    assert exc_info.value.status_code == 422

    # Chronological dataset where validation has >= 2 per class and distinct timestamps:
    # outer split + inner partition succeed cleanly without mismatch.
    rng = np.random.default_rng(7)
    n = 40
    df_time = pd.DataFrame(
        {
            "created_at": pd.date_range("2025-01-01", periods=n, freq="D").astype(str),
            "signal": rng.normal(size=n),
            "converted": [i % 2 for i in range(n)],
        }
    )
    time_split = temporary_prepare_split(
        df_time,
        target_column="converted",
        positive_label="1",
        confirmed_features=["signal"],
        seed=42,
        time_column="created_at",
    )
    assert time_split.y_cal is not None and time_split.y_sel is not None
    assert len(np.unique(time_split.y_cal)) == 2
    assert len(np.unique(time_split.y_sel)) == 2
    # Re-calling temporary_partition_validation_split on a passing split is a safe no-op
    assert temporary_partition_validation_split(time_split) is time_split


# --- T-047: Class-imbalance handling (no SMOTE, train-only weights) ------------------
def test_imbalance_weights_computed_from_train_only_recorded_and_applied():
    df = _build_imbalanced_leads_df(n_rows=2500, pos_rate=0.10, seed=101)
    features = [
        "pages_visited",
        "emails_opened",
        "days_since_first_touch",
        "lead_source",
        "industry",
    ]
    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=42,
    )
    fp = DatasetFingerprint(sha256="e" * 64, rows=len(df), columns=df.shape[1])

    n_train = len(split.y_train)
    n_pos_train = int(np.sum(split.y_train == 1))
    n_neg_train = int(np.sum(split.y_train == 0))
    expected_spw = float(n_neg_train / n_pos_train)
    expected_w0 = float(n_train / (2.0 * n_neg_train))
    expected_w1 = float(n_train / (2.0 * n_pos_train))

    lr_run = train_logistic_regression_run(
        split,
        temporary_build_preprocessor(
            "logistic_regression", split.numeric_columns, split.categorical_columns
        ),
        dataset=fp,
        prediction_moment="before first call",
        primary_metric="pr_auc",
        k=20,
    )
    rf_run = train_random_forest_run(
        split,
        temporary_build_preprocessor(
            "random_forest", split.numeric_columns, split.categorical_columns
        ),
        dataset=fp,
        prediction_moment="before first call",
        primary_metric="pr_auc",
        k=20,
    )
    xgb_run = train_xgboost_run(
        split,
        temporary_build_preprocessor("xgboost", split.numeric_columns, split.categorical_columns),
        dataset=fp,
        prediction_moment="before first call",
        primary_metric="pr_auc",
        k=20,
    )

    # No resampling / SMOTE: training matrix row count stays identical to original y_train
    assert lr_run.pipeline.transform(split.X_train).shape[0] == n_train

    # LR & RF: class_weight="balanced" applied and recorded
    for run in (lr_run, rf_run):
        assert run.model.get_params()["class_weight"] == "balanced"
        assert run.experiment_record.hyperparameters["class_weight"] == "balanced"
        imb = run.experiment_record.class_imbalance
        assert imb is not None
        assert imb.strategy == "class_weight_balanced"
        assert imb.computed_on == "train"
        assert imb.class_weight == "balanced"
        assert imb.scale_pos_weight is None
        assert imb.train_class_counts == {"0": n_neg_train, "1": n_pos_train}
        assert imb.train_positive_rate == pytest.approx(n_pos_train / n_train)
        assert imb.effective_weights["0"] == pytest.approx(expected_w0)
        assert imb.effective_weights["1"] == pytest.approx(expected_w1)
        # Verify strict JSON roundtrip (required by A4 loader.py)
        strict_parsed = ExperimentRecord.model_validate_json(
            run.experiment_record.model_dump_json(), strict=True
        )
        assert strict_parsed.class_imbalance == imb

    # XGBoost: scale_pos_weight computed from train only, applied and recorded
    assert xgb_run.model.get_params()["scale_pos_weight"] == pytest.approx(expected_spw)
    assert xgb_run.experiment_record.hyperparameters["scale_pos_weight"] == pytest.approx(
        expected_spw
    )
    xgb_imb = xgb_run.experiment_record.class_imbalance
    assert xgb_imb is not None
    assert xgb_imb.strategy == "scale_pos_weight"
    assert xgb_imb.computed_on == "train"
    assert xgb_imb.class_weight is None
    assert xgb_imb.scale_pos_weight == pytest.approx(expected_spw)
    assert xgb_imb.effective_weights["0"] == pytest.approx(1.0)
    assert xgb_imb.effective_weights["1"] == pytest.approx(expected_spw)
    assert xgb_imb.train_class_counts == {"0": n_neg_train, "1": n_pos_train}
    strict_xgb = ExperimentRecord.model_validate_json(
        xgb_run.experiment_record.model_dump_json(), strict=True
    )
    assert strict_xgb.class_imbalance == xgb_imb

    # Verify weights do NOT depend on validation/selection/test labels
    flipped_split = replace(
        split,
        y_valid=np.ones_like(split.y_valid),
        y_cal=np.ones_like(split.y_cal),
        y_sel=np.ones_like(split.y_sel),
        y_test=np.ones_like(split.y_test),
    )
    imb_from_flipped, params_from_flipped = compute_class_imbalance(
        flipped_split.y_train, "xgboost"
    )
    assert imb_from_flipped == xgb_imb
    assert params_from_flipped["scale_pos_weight"] == pytest.approx(expected_spw)

    # Defaults in one place include class_weight="balanced" for LR and RF
    assert DEFAULT_LR_HYPERPARAMETERS["class_weight"] == "balanced"
    assert DEFAULT_RF_HYPERPARAMETERS["class_weight"] == "balanced"
    assert "scale_pos_weight" not in DEFAULT_XGB_HYPERPARAMETERS


# --- Full runtime API tests with REAL unmodified thresholds.json ---------------------
def test_clean_leads_300_rows_blocked_by_default_runtime_gate(settings, fixture_bytes):
    """Real API/tool/job path with default thresholds.json blocks 300-row clean_leads.csv."""
    with TestClient(create_app(settings, get_thresholds())) as client:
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
                "prediction_moment": "before demo",
                "confirmed_features": ["industry", "pages_visited", "emails_opened"],
                "primary_metric": "pr_auc",
                "k": 15,
            },
        )
        assert cfg.status_code == 200

        res = client.post(
            f"/api/v1/sessions/{session_id}/train",
            json={"models": ["logistic_regression", "random_forest", "xgboost"], "seed": 42},
        )
        assert res.status_code == 202
        job_id = res.json()["job_id"]
        state.jobs.wait(job_id, timeout=15)

        job = client.get(f"/api/v1/sessions/{session_id}/jobs/{job_id}").json()
        assert job["status"] == "FAILED", job
        assert job["error"]["code"] == "VALIDATION_ERROR"
        msg = job["error"]["message"]
        assert "calibration" in msg
        assert "selection" in msg
        assert "minimum 20" in msg or "missing" in msg


def test_full_api_imbalanced_10_pct_fixture_trains_lr_rf_xgboost_under_default_thresholds(
    settings,
):
    """~10% positive synthetic dataset passes default 20-per-part gate end-to-end with LR/RF/XGB."""
    df = _build_imbalanced_leads_df(n_rows=2500, pos_rate=0.10, seed=77)
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    with TestClient(create_app(settings, get_thresholds())) as client:
        state = client.app.state.sieve
        upload = client.post(
            "/api/v1/sessions",
            files={"file": ("imbalanced_leads.csv", csv_bytes, "text/csv")},
        )
        assert upload.status_code == 201, upload.text
        session_id = upload.json()["session_id"]

        cfg = client.put(
            f"/api/v1/sessions/{session_id}/config",
            json={
                "target_column": "converted",
                "positive_label": "1",
                "prediction_moment": "after first contact, before demo",
                "confirmed_features": [
                    "pages_visited",
                    "emails_opened",
                    "days_since_first_touch",
                    "lead_source",
                    "industry",
                ],
                "primary_metric": "pr_auc",
                "k": 25,
                # Training requires accepting the dataset's real warnings (T-014).
                "acknowledged_warnings": [
                    "LEAKAGE_UNUSUALLY_STRONG:emails_opened",
                    "LEAKAGE_UNUSUALLY_STRONG:pages_visited",
                ],
            },
        )
        assert cfg.status_code == 200, cfg.text

        res = client.post(
            f"/api/v1/sessions/{session_id}/train",
            json={"models": ["logistic_regression", "random_forest", "xgboost"], "seed": 42},
        )
        assert res.status_code == 202, res.text
        job_id = res.json()["job_id"]
        state.jobs.wait(job_id, timeout=30)

        job = client.get(f"/api/v1/sessions/{session_id}/jobs/{job_id}").json()
        assert job["status"] == "SUCCEEDED", job
        result = job["result"]
        assert result["selection_basis"] == "validation_selection"
        assert result["test_evaluation_count"] == 1
        assert result["selected_model"] in ("logistic_regression", "random_forest", "xgboost")

        by_model = {m["model_name"]: m for m in result["models"]}
        assert set(by_model) == {"logistic_regression", "random_forest", "xgboost"}

        # Inspect Random Forest run folder artifacts & calibration contract
        rf_run_id = by_model["random_forest"]["run_id"]
        rf_dir = state.store.resolve_in_session(session_id, RUNS_DIRNAME, rf_run_id)
        assert (rf_dir / MODEL_FILENAME).is_file()
        assert (rf_dir / PIPELINE_FILENAME).is_file()
        assert (rf_dir / METADATA_FILENAME).is_file()
        assert (rf_dir / EXPERIMENT_RECORD_FILENAME).is_file()

        rf_meta = load_run_metadata(state.store, session_id, rf_run_id)
        rf_rec = load_experiment_record(state.store, session_id, rf_run_id)
        assert rf_meta.schema_version == 1
        assert rf_meta.model_type == "random_forest"
        assert rf_meta.classes == [0, 1]
        assert rf_meta.classes[-1] == 1
        assert rf_rec.preprocessing_config["source"] == "a2_t015"
        assert rf_rec.preprocessing_config["profile"] == "random_forest"
        assert joblib.load(rf_dir / PIPELINE_FILENAME).scaler_ is None
        assert rf_rec.calibration is not None
        assert rf_rec.class_imbalance is not None
        assert rf_rec.class_imbalance.class_weight == "balanced"
        # Calibration split has 250 rows (< 1000) -> warning recorded in ExperimentRecord
        assert any("250 rows" in w and "1000" in w for w in rf_rec.warnings)

        cal_path = rf_dir / CALIBRATOR_FILENAME
        assert cal_path.is_file() == (rf_rec.score_type == "calibrated")
        if rf_rec.score_type == "calibrated":
            cal = load_calibrator(state.store, session_id, rf_run_id)
            assert isinstance(cal, ProbabilityCalibrator)
            assert cal.schema_version == CALIBRATOR_SCHEMA_VERSION
            assert cal.run_id == rf_run_id

        # Reload Random Forest artifacts as A4 will
        reloaded_pipe = joblib.load(rf_dir / PIPELINE_FILENAME)
        reloaded_model = joblib.load(rf_dir / MODEL_FILENAME)
        X_sample = reloaded_pipe.transform(df[rf_meta.input_columns].head(10))
        assert X_sample.shape == (10, len(rf_meta.feature_names_out))
        probs = reloaded_model.predict_proba(X_sample)[:, -1]
        assert probs.shape == (10,)
        assert np.all((probs >= 0.0) & (probs <= 1.0))

        # Compare endpoint returns all 3 models + both baselines, test metrics only on winner
        cmp_res = client.get(f"/api/v1/sessions/{session_id}/models")
        assert cmp_res.status_code == 200, cmp_res.text
        cmp = ModelComparison.model_validate(cmp_res.json())
        assert {m.model_name for m in cmp.models} == {
            "logistic_regression",
            "random_forest",
            "xgboost",
        }
        assert [b.name for b in cmp.baselines] == ["random_ranking", "prior_rate"]
        tested = [m for m in cmp.models if m.test_metrics is not None]
        assert len(tested) == 1
        assert tested[0].model_name == cmp.selected_model

        report = build_report(state.store, session_id, [])
        assert report.model_comparison is not None
        assert report.model_comparison.selected_model == cmp.selected_model
        assert report.model_comparison.selection_basis == cmp.selection_basis


def test_direct_train_models_job_enforces_injected_thresholds(store, fixture_bytes):
    from app.schemas.workflow import SessionConfigResponse

    session = store.create(fixture_bytes("clean_leads.csv"))
    meta = store.load(session.session_id)
    cfg = SessionConfigResponse(
        session_id=session.session_id,
        updated_at=meta.created_at,
        target_column="converted",
        positive_label="1",
        prediction_moment="before demo",
        confirmed_features=["industry", "pages_visited", "emails_opened"],
        primary_metric="pr_auc",
        k=10,
    )
    store.save_metadata(meta.model_copy(update={"config": cfg.model_dump(mode="json")}))

    # Injecting default thresholds blocks 300-row clean_leads.csv
    with pytest.raises(ValidationFailed) as exc_info:
        train_models_job(
            {"session_id": session.session_id, "models": ["random_forest"], "seed": 42},
            lambda *_: None,
            store=store,
            thresholds=get_thresholds(),
        )
    assert exc_info.value.code == "VALIDATION_ERROR"
    assert "calibration" in exc_info.value.message

    # Injecting relaxed thresholds lets the same fixture succeed
    small = get_thresholds().model_copy(update={"min_split_class_count": 2, "min_split_groups": 2})
    result = train_models_job(
        {"session_id": session.session_id, "models": ["random_forest"], "seed": 42},
        lambda *_: None,
        store=store,
        thresholds=small,
    )
    assert result["selected_model"] == "random_forest"
    assert result["models"][0]["status"] == "ok"


def test_tool_registry_train_models_enforces_default_sufficiency_gate(
    store, jobs, settings, fixture_bytes
):
    from app.core.jobs import JobStatus
    from app.tools.builtin import build_registry
    from app.tools.registry import ToolContext

    ctx = ToolContext(store, jobs, get_thresholds(), settings)
    registry = build_registry()
    meta = store.create(fixture_bytes("clean_leads.csv"))

    registry.dispatch(
        "set_session_config",
        {
            "session_id": meta.session_id,
            "config": {
                "target_column": "converted",
                "positive_label": "1",
                "prediction_moment": "before first call",
                "confirmed_features": ["industry", "pages_visited"],
                "primary_metric": "pr_auc",
                "k": 10,
            },
        },
        ctx,
    )
    job_resp = registry.dispatch(
        "train_models",
        {
            "session_id": meta.session_id,
            "request": {"models": ["random_forest"], "seed": 42},
        },
        ctx,
    )
    jobs.wait(job_resp.job_id, timeout=15)
    done = jobs.get(meta.session_id, job_resp.job_id)
    assert done.status == JobStatus.FAILED
    assert done.error is not None
    assert done.error.code == "VALIDATION_ERROR"
    assert "calibration" in done.error.message


# --- Group-split old-first replay stability regression tests (PR-5 follow-up) --------
def _make_skewed_group_df(
    *,
    n_huge_neg: int,
    huge_neg_size: int,
    n_huge_pos: int,
    huge_pos_size: int,
    n_mixed: int,
    mixed_pos: int,
    mixed_neg: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    rid = 0
    for i in range(n_huge_neg):
        for _ in range(huge_neg_size):
            rows.append(
                {"row_id": rid, "account_id": f"huge_n_{i}", "f1": rid * 0.1, "converted": 0}
            )
            rid += 1
    for i in range(n_huge_pos):
        for _ in range(huge_pos_size):
            rows.append(
                {"row_id": rid, "account_id": f"huge_p_{i}", "f1": rid * 0.1, "converted": 1}
            )
            rid += 1
    for i in range(n_mixed):
        for _ in range(mixed_pos):
            rows.append(
                {"row_id": rid, "account_id": f"mix_{i:02d}", "f1": rid * 0.1, "converted": 1}
            )
            rid += 1
        for _ in range(mixed_neg):
            rows.append(
                {"row_id": rid, "account_id": f"mix_{i:02d}", "f1": rid * 0.1, "converted": 0}
            )
            rid += 1
    return pd.DataFrame(rows)


def _origin_main_prepare_group_split(
    df: pd.DataFrame,
    *,
    target_column: str,
    positive_label: str,
    confirmed_features: list[str],
    seed: int,
    group_column: str,
) -> PreparedSplit:
    """Reference copy of origin/main outer group split + inner 50/50 partition logic."""
    features = list(dict.fromkeys(confirmed_features))
    y, valid_index, _ = encode_binary_target(df[target_column], positive_label)
    X_all = df.loc[valid_index, features].copy()
    positions = np.arange(len(X_all))
    group_series = df.loc[valid_index, group_column].reset_index(drop=True)
    group_arr = group_series.astype(str).to_numpy()
    unique_groups = pd.unique(group_arr)
    if len(unique_groups) < 3:
        raise ValidationFailed("At least 3 distinct groups are required.")

    outer: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if len(unique_groups) >= 5:
        try:
            sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            folds = [test_idx for _, test_idx in sgkf.split(positions, y, group_arr)]
            if len(folds) == 5 and all(len(f) > 0 for f in folds):
                tr = np.concatenate([folds[0], folds[1], folds[2]])
                va = folds[3]
                te = folds[4]
                if (
                    len(np.unique(y[tr])) == 2
                    and len(np.unique(y[va])) == 2
                    and len(np.unique(y[te])) == 2
                ):
                    outer = (tr, va, te)
        except ValueError:
            pass

    if outer is None:
        gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=seed)
        tr, tmp = next(gss_outer.split(positions, y, group_arr))
        tmp_groups = group_arr[tmp]
        if len(pd.unique(tmp_groups)) < 2:
            raise ValidationFailed("Not enough distinct groups remain for valid/test.")
        gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 1)
        va_rel, te_rel = next(gss_inner.split(tmp, y[tmp], tmp_groups))
        outer = (tr, tmp[va_rel], tmp[te_rel])

    train_pos, valid_pos, test_pos = outer
    y_train, y_valid, y_test = y[train_pos], y[valid_pos], y[test_pos]
    for part_y in (y_train, y_valid, y_test):
        if len(np.unique(part_y)) < 2:
            raise ValidationFailed("Each split must contain both classes.")

    def _bal(arr: np.ndarray) -> dict[str, int]:
        return {"0": int(np.sum(arr == 0)), "1": int(np.sum(arr == 1))}

    base = PreparedSplit(
        X_train=X_all.iloc[train_pos].reset_index(drop=True),
        X_valid=X_all.iloc[valid_pos].reset_index(drop=True),
        X_test=X_all.iloc[test_pos].reset_index(drop=True),
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        train_indices=[int(valid_index[i]) for i in train_pos],
        valid_indices=[int(valid_index[i]) for i in valid_pos],
        test_indices=[int(valid_index[i]) for i in test_pos],
        split_strategy="group",
        split_class_balance={
            "train": _bal(y_train),
            "valid": _bal(y_valid),
            "test": _bal(y_test),
        },
        input_columns=features,
        input_dtypes={c: str(X_all[c].dtype) for c in features},
        excluded_columns=[],
        numeric_columns=[c for c in features if pd.api.types.is_numeric_dtype(X_all[c])],
        categorical_columns=[c for c in features if not pd.api.types.is_numeric_dtype(X_all[c])],
        target_column=target_column,
        positive_label=positive_label,
        classes=[0, 1],
        seed=seed,
        warnings=[],
    )
    return temporary_partition_validation_split(
        base,
        seed=seed,
        valid_groups=group_series.iloc[valid_pos].reset_index(drop=True),
    )


def test_group_split_old_first_replays_identical_to_origin_main_on_seed_7():
    df = _make_skewed_group_df(
        n_huge_neg=4,
        huge_neg_size=1000,
        n_huge_pos=1,
        huge_pos_size=1000,
        n_mixed=50,
        mixed_pos=10,
        mixed_neg=5,
    )
    expected = _origin_main_prepare_group_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=["row_id", "f1"],
        seed=7,
        group_column="account_id",
    )
    actual = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=["row_id", "f1"],
        seed=7,
        group_column="account_id",
    )

    assert actual.train_indices == expected.train_indices
    assert actual.valid_indices == expected.valid_indices
    assert actual.cal_indices == expected.cal_indices
    assert actual.sel_indices == expected.sel_indices
    assert actual.test_indices == expected.test_indices
    assert actual.split_class_balance == expected.split_class_balance

    gate = check_split_sufficiency(actual, group_values=df["account_id"])
    assert gate.part_group_counts == {"train": 33, "calibration": 5, "selection": 6, "test": 11}


def test_group_split_old_first_succeeds_on_seed_11_skewed_groups():
    df = _make_skewed_group_df(
        n_huge_neg=5,
        huge_neg_size=500,
        n_huge_pos=0,
        huge_pos_size=0,
        n_mixed=4,
        mixed_pos=5,
        mixed_neg=5,
    )
    for seed in (11, 18, 19):
        expected = _origin_main_prepare_group_split(
            df,
            target_column="converted",
            positive_label="1",
            confirmed_features=["row_id", "f1"],
            seed=seed,
            group_column="account_id",
        )
        actual = temporary_prepare_split(
            df,
            target_column="converted",
            positive_label="1",
            confirmed_features=["row_id", "f1"],
            seed=seed,
            group_column="account_id",
        )
        assert actual.train_indices == expected.train_indices
        assert actual.valid_indices == expected.valid_indices
        assert actual.cal_indices == expected.cal_indices
        assert actual.sel_indices == expected.sel_indices
        assert actual.test_indices == expected.test_indices
        assert actual.split_class_balance == expected.split_class_balance
        for part_y in (actual.y_train, actual.y_cal, actual.y_sel, actual.y_test):
            assert part_y is not None
            assert len(np.unique(part_y)) == 2

        part_groups = [
            set(df.loc[idx, "account_id"])
            for idx in (
                actual.train_indices,
                actual.cal_indices,
                actual.sel_indices,
                actual.test_indices,
            )
        ]
        for i in range(len(part_groups)):
            for j in range(i + 1, len(part_groups)):
                assert part_groups[i].isdisjoint(part_groups[j])


def test_group_split_duplicate_entities_fixture_replays_identical_across_seeds(fixture_bytes):
    df = pd.read_csv(io.BytesIO(fixture_bytes("duplicate_entities.csv")))
    features = [c for c in df.columns if c not in ("converted", "account_id")]

    for seed in (0, 1, 7, 11, 42, 99):
        expected = _origin_main_prepare_group_split(
            df,
            target_column="converted",
            positive_label="1",
            confirmed_features=features,
            seed=seed,
            group_column="account_id",
        )
        actual = temporary_prepare_split(
            df,
            target_column="converted",
            positive_label="1",
            confirmed_features=features,
            seed=seed,
            group_column="account_id",
        )
        assert actual.train_indices == expected.train_indices
        assert actual.valid_indices == expected.valid_indices
        assert actual.cal_indices == expected.cal_indices
        assert actual.sel_indices == expected.sel_indices
        assert actual.test_indices == expected.test_indices
        assert actual.split_class_balance == expected.split_class_balance


def test_group_split_fallback_recovers_when_origin_main_fails_inner_partition():
    df = _make_skewed_group_df(
        n_huge_neg=5,
        huge_neg_size=500,
        n_huge_pos=0,
        huge_pos_size=0,
        n_mixed=4,
        mixed_pos=5,
        mixed_neg=5,
    )
    with pytest.raises(ValidationFailed):
        _origin_main_prepare_group_split(
            df,
            target_column="converted",
            positive_label="1",
            confirmed_features=["row_id", "f1"],
            seed=1,
            group_column="account_id",
        )

    actual = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=["row_id", "f1"],
        seed=1,
        group_column="account_id",
    )
    for part_y in (actual.y_train, actual.y_cal, actual.y_sel, actual.y_test):
        assert part_y is not None
        assert len(np.unique(part_y)) == 2
    part_groups = [
        set(df.loc[idx, "account_id"])
        for idx in (
            actual.train_indices,
            actual.cal_indices,
            actual.sel_indices,
            actual.test_indices,
        )
    ]
    for i in range(len(part_groups)):
        for j in range(i + 1, len(part_groups)):
            assert part_groups[i].isdisjoint(part_groups[j])
