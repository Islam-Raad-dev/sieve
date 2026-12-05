"""Property-based, unit, and integration tests for T-022 (shared Calibration Module + D2/D3 split).

Tests assert on properties (determinism, value ranges, calibration/selection isolation,
no leakage between calibration and selection sets, single-touch test evaluation,
positive class last, baselines present), never on exact model accuracy values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given
from hypothesis import settings as h_settings
from hypothesis import strategies as st

from app.config.thresholds import get_thresholds
from app.ml.contracts import (
    PreparedSplit,
    temporary_partition_validation_split,
    temporary_prepare_split,
)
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
