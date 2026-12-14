"""Deprecated legacy A2 split/preprocessing compatibility helpers (A3/A4 transition).

Production A3 training (`app.ml.train`) now uses A2's merged T-015 (`app.data.preprocess`)
and T-016 Full Level (`app.data.split_prepared` with `full_level=True`) exclusively.

What remains here ONLY for backward compatibility (re-exported from `app.ml.contracts`):
- `StringCategoryCaster`, `extract_feature_metadata`, `temporary_prepare_split`:
  retained solely for A4 Legacy LR Replay of older runs without persisted `split.json`
  or T-015 `ModelPreprocessor` artifacts (`app/scoring/loader.py`,
  `tests/helpers/model_fixture.py`, and historical `pipeline.joblib` pickles).
  Removal must be coordinated with A4 (Kareem) once legacy runs are retired.
- `temporary_build_preprocessor`, `temporary_partition_validation_split`:
  retired from production `train.py`, retained only for historical unit tests and
  backward-compatibility regression checks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.core.errors import ValidationFailed
from app.schemas.workflow import ModelName

if TYPE_CHECKING:
    from app.ml.contracts import PreparedSplit, PreprocessorBundle


class StringCategoryCaster(BaseEstimator, TransformerMixin):
    """DEPRECATED legacy helper for older `ColumnTransformer` LR pickles.

    Normalize categorical columns to object strings while preserving missingness as np.nan.
    Kept importable via `app.ml.contracts.StringCategoryCaster` for joblib reload compatibility.
    """

    def fit(self, X: Any, y: Any = None) -> StringCategoryCaster:
        return self

    def transform(self, X: Any) -> np.ndarray:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        out = np.empty(frame.shape, dtype=object)
        for col_idx in range(frame.shape[1]):
            col = frame.iloc[:, col_idx]
            out[:, col_idx] = [np.nan if pd.isna(v) else str(v) for v in col]
        return out


# Preserve the pre-relocation class module path so legacy `pipeline.joblib`
# round-trips and strict unpickler allowlists see `app.ml.contracts.StringCategoryCaster`,
# while old pickles referencing either `app.ml.contracts` or `app.ml.legacy_compat`
# continue to resolve to this exact class object.
StringCategoryCaster.__module__ = "app.ml.contracts"


def _class_balance(y: np.ndarray) -> dict[str, int]:
    return {"0": int(np.sum(y == 0)), "1": int(np.sum(y == 1))}


def _parse_time_keys(series: pd.Series) -> np.ndarray:
    """Convert a time column into deterministic sortable numeric keys."""
    if series.isna().any():
        raise ValidationFailed("The configured time_column contains missing values.")
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        values = series.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValidationFailed("The configured time_column contains non-finite values.")
        return values
    parsed = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
    if parsed.isna().any():
        raise ValidationFailed("The configured time_column contains unparseable timestamps.")
    return parsed.astype("int64").to_numpy()


def _validate_group_series(series: pd.Series) -> np.ndarray:
    if series.isna().any() or series.astype(str).str.strip().eq("").any():
        raise ValidationFailed("The configured group_column contains missing values.")
    return series.astype(str).to_numpy()


def _partition_validation_group(
    val_positions: np.ndarray,
    y_valid: np.ndarray,
    group_arr: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    unique_groups = pd.unique(group_arr)
    if len(unique_groups) < 2:
        raise ValidationFailed(
            "The validation split contains fewer than 2 distinct groups and cannot be divided "
            "into disjoint calibration and selection sets."
        )

    cal_pos: np.ndarray | None = None
    sel_pos: np.ndarray | None = None

    try:
        sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed + 2)
        fold_a, fold_b = next(sgkf.split(val_positions, y_valid, group_arr))
        if (
            len(fold_a) > 0
            and len(fold_b) > 0
            and len(np.unique(y_valid[fold_a])) == 2
            and len(np.unique(y_valid[fold_b])) == 2
        ):
            cal_pos, sel_pos = fold_a, fold_b
    except ValueError:
        cal_pos = None

    if cal_pos is None or sel_pos is None:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 2)
        cal_pos, sel_pos = next(gss.split(val_positions, y_valid, group_arr))

    if not set(group_arr[cal_pos]).isdisjoint(set(group_arr[sel_pos])):
        raise ValidationFailed("Group isolation failed between calibration and selection splits.")
    return cal_pos, sel_pos


def _partition_validation_chronological(
    y_valid: np.ndarray,
    time_keys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_valid = len(y_valid)
    order = np.argsort(time_keys, kind="mergesort")
    sorted_keys = time_keys[order]
    cuts = [i for i in range(1, n_valid) if sorted_keys[i] > sorted_keys[i - 1]]
    if not cuts:
        raise ValidationFailed(
            "The validation split has fewer than 2 distinct timestamps and cannot be ordered "
            "into an earlier calibration set and a later selection set."
        )

    ranked_cuts = sorted(cuts, key=lambda idx: (abs(idx - n_valid / 2.0), idx))
    chosen_cut = ranked_cuts[0]
    for candidate in ranked_cuts:
        if (
            len(np.unique(y_valid[order[:candidate]])) == 2
            and len(np.unique(y_valid[order[candidate:]])) == 2
        ):
            chosen_cut = candidate
            break
    return order[:chosen_cut], order[chosen_cut:]


def temporary_partition_validation_split(
    prepared: PreparedSplit,
    *,
    seed: int | None = None,
    valid_groups: Sequence[Any] | pd.Series | None = None,
    valid_times: Sequence[Any] | pd.Series | None = None,
) -> PreparedSplit:
    """DEPRECATED: retired from production A3 training (`train.py` uses A2 `full_level=True`).

    Retained only for historical unit tests and Legacy LR Replay compatibility.
    """
    if valid_groups is not None and valid_times is not None:
        raise ValidationFailed(
            "group_column and time_column cannot be combined in the MVP; choose one."
        )

    if (
        prepared.X_cal is not None
        and prepared.X_sel is not None
        and prepared.y_cal is not None
        and prepared.y_sel is not None
        and prepared.cal_indices is not None
        and prepared.sel_indices is not None
    ):
        return prepared

    y_valid = np.asarray(prepared.y_valid, dtype=np.int64)
    n_valid = len(prepared.X_valid)
    if (
        n_valid != len(y_valid)
        or n_valid != len(prepared.valid_indices)
        or n_valid < 4
        or min(int(np.sum(y_valid == 0)), int(np.sum(y_valid == 1))) < 2
    ):
        raise ValidationFailed(
            "Not enough examples of both classes in the validation split to create "
            "calibration and selection sets."
        )

    effective_seed = prepared.seed if seed is None else seed
    val_positions = np.arange(n_valid)

    if valid_groups is not None:
        group_series = (
            valid_groups.reset_index(drop=True)
            if isinstance(valid_groups, pd.Series)
            else pd.Series(list(valid_groups))
        )
        if len(group_series) != n_valid:
            raise ValidationFailed("Validation group values must match the validation row count.")
        group_arr = _validate_group_series(group_series)
        cal_pos, sel_pos = _partition_validation_group(
            val_positions, y_valid, group_arr, seed=effective_seed
        )
        y_cal = y_valid[cal_pos]
        y_sel = y_valid[sel_pos]
    elif valid_times is not None:
        time_series = (
            valid_times.reset_index(drop=True)
            if isinstance(valid_times, pd.Series)
            else pd.Series(list(valid_times))
        )
        if len(time_series) != n_valid:
            raise ValidationFailed("Validation timestamps must match the validation row count.")
        time_keys = _parse_time_keys(time_series)
        cal_pos, sel_pos = _partition_validation_chronological(y_valid, time_keys)
        y_cal = y_valid[cal_pos]
        y_sel = y_valid[sel_pos]
    else:
        if prepared.split_strategy == "group":
            raise ValidationFailed(
                "Validation group values are required to partition a group split into "
                "calibration and selection sets."
            )
        if prepared.split_strategy == "chronological":
            raise ValidationFailed(
                "Validation timestamps are required to partition a chronological split into "
                "calibration and selection sets."
            )
        try:
            cal_pos, sel_pos, y_cal, y_sel = train_test_split(
                val_positions,
                y_valid,
                test_size=0.5,
                random_state=effective_seed + 2,
                stratify=y_valid,
            )
        except ValueError as exc:
            raise ValidationFailed(
                "Could not stratify the validation set into calibration and selection splits."
            ) from exc

    for part_y in (y_cal, y_sel):
        if len(np.unique(part_y)) < 2:
            raise ValidationFailed(
                "Both calibration and selection splits must contain positive and negative examples."
            )

    X_cal = prepared.X_valid.iloc[cal_pos].reset_index(drop=True)
    X_sel = prepared.X_valid.iloc[sel_pos].reset_index(drop=True)
    cal_indices = [int(prepared.valid_indices[i]) for i in cal_pos]
    sel_indices = [int(prepared.valid_indices[i]) for i in sel_pos]

    updated_balance = dict(prepared.split_class_balance)
    updated_balance["calibration"] = _class_balance(y_cal)
    updated_balance["selection"] = _class_balance(y_sel)

    return replace(
        prepared,
        X_cal=X_cal,
        X_sel=X_sel,
        y_cal=np.asarray(y_cal, dtype=np.int64),
        y_sel=np.asarray(y_sel, dtype=np.int64),
        cal_indices=cal_indices,
        sel_indices=sel_indices,
        split_class_balance=updated_balance,
    )


def _split_outer_group(
    positions: np.ndarray,
    y: np.ndarray,
    group_arr: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique_groups = pd.unique(group_arr)
    if len(unique_groups) < 4:
        raise ValidationFailed(
            "At least 4 distinct groups are required so train, test, and validation "
            "(with at least 2 distinct groups for calibration and selection) stay group-disjoint."
        )

    def _valid_outer_group_parts(
        train_p: np.ndarray, valid_p: np.ndarray, test_p: np.ndarray
    ) -> bool:
        y_tr, y_va, y_te = y[train_p], y[valid_p], y[test_p]
        if not (
            len(np.unique(y_tr)) == 2
            and len(np.unique(y_te)) == 2
            and len(y_va) >= 4
            and min(int(np.sum(y_va == 0)), int(np.sum(y_va == 1))) >= 2
        ):
            return False
        g_va = group_arr[valid_p]
        if (
            len(pd.unique(g_va)) < 2
            or len(pd.unique(g_va[y_va == 0])) < 2
            or len(pd.unique(g_va[y_va == 1])) < 2
        ):
            return False
        try:
            cal_pos, sel_pos = _partition_validation_group(
                np.arange(len(y_va)), y_va, g_va, seed=seed
            )
        except ValidationFailed:
            return False
        return len(np.unique(y_va[cal_pos])) == 2 and len(np.unique(y_va[sel_pos])) == 2

    def _compute_gss_candidate() -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, int]:
        gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=seed)
        tr_pos, tmp_pos = next(gss_outer.split(positions, y, group_arr))
        tmp_groups = group_arr[tmp_pos]
        tmp_group_count = len(pd.unique(tmp_groups))
        if tmp_group_count < 2:
            return None, tmp_group_count
        gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 1)
        va_rel, te_rel = next(gss_inner.split(tmp_pos, y[tmp_pos], tmp_groups))
        return (tr_pos, tmp_pos[va_rel], tmp_pos[te_rel]), tmp_group_count

    folds: list[np.ndarray] | None = None
    old_candidate: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    gss_candidate: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    gss_temp_group_count: int | None = None

    if len(unique_groups) >= 5:
        try:
            sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            candidate_folds = [test_idx for _, test_idx in sgkf.split(positions, y, group_arr)]
            if len(candidate_folds) == 5 and all(len(f) > 0 for f in candidate_folds):
                folds = candidate_folds
                train_pos = np.concatenate([folds[0], folds[1], folds[2]])
                valid_pos = folds[3]
                test_pos = folds[4]
                if (
                    len(np.unique(y[train_pos])) == 2
                    and len(np.unique(y[valid_pos])) == 2
                    and len(np.unique(y[test_pos])) == 2
                ):
                    old_candidate = (train_pos, valid_pos, test_pos)
        except ValueError:
            folds = None

    if old_candidate is None:
        gss_candidate, gss_temp_group_count = _compute_gss_candidate()
        old_candidate = gss_candidate

    if old_candidate is not None and _valid_outer_group_parts(*old_candidate):
        return old_candidate

    if folds is not None:
        pair_order = [(4, 3)] + [
            (v_idx, t_idx)
            for v_idx in range(5)
            for t_idx in range(5)
            if v_idx != t_idx and (v_idx, t_idx) not in ((3, 4), (4, 3))
        ]
        for v_idx, t_idx in pair_order:
            train_pos = np.concatenate([folds[i] for i in range(5) if i not in (v_idx, t_idx)])
            valid_pos = folds[v_idx]
            test_pos = folds[t_idx]
            if _valid_outer_group_parts(train_pos, valid_pos, test_pos):
                return train_pos, valid_pos, test_pos

    if gss_temp_group_count is None:
        gss_candidate, gss_temp_group_count = _compute_gss_candidate()
    if gss_temp_group_count < 3 or gss_candidate is None:
        raise ValidationFailed(
            "Not enough distinct groups remain for test and validation "
            "(validation requires at least 2 distinct groups for calibration and selection)."
        )

    train_pos, valid_pos, test_pos = gss_candidate
    if _valid_outer_group_parts(train_pos, valid_pos, test_pos):
        return train_pos, valid_pos, test_pos
    if _valid_outer_group_parts(train_pos, test_pos, valid_pos):
        return train_pos, test_pos, valid_pos
    return train_pos, valid_pos, test_pos


def _split_outer_chronological(
    y: np.ndarray,
    time_keys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(y)
    order = np.argsort(time_keys, kind="mergesort")
    sorted_keys = time_keys[order]
    cuts = [i for i in range(1, n) if sorted_keys[i] > sorted_keys[i - 1]]
    if len(cuts) < 3:
        raise ValidationFailed(
            "At least 4 distinct timestamps are required for a chronological split with "
            "ordered calibration and selection sets."
        )

    target_train = 0.6 * n
    target_valid_end = 0.8 * n

    y_sorted = y[order]
    pos_prefix = np.concatenate(([0], np.cumsum(y_sorted)))

    def _has_min_per_class(start: int, end: int, minimum: int) -> bool:
        total = end - start
        if total < 2 * minimum:
            return False
        positives = int(pos_prefix[end] - pos_prefix[start])
        negatives = total - positives
        return positives >= minimum and negatives >= minimum

    def _valid_can_partition(start: int, end: int) -> bool:
        if not _has_min_per_class(start, end, 2):
            return False
        if sorted_keys[end - 1] <= sorted_keys[start]:
            return False
        return any(
            _has_min_per_class(start, mid, 1) and _has_min_per_class(mid, end, 1)
            for mid in cuts
            if start < mid < end
        )

    c1_candidates = sorted(cuts[:-1], key=lambda c: (abs(c - target_train), c))[:25]
    c2_candidates = sorted(cuts[1:], key=lambda c: (abs(c - target_valid_end), c))[:25]

    best_partitionable: tuple[float, int, int] | None = None
    best_valid: tuple[float, int, int] | None = None
    best_fallback: tuple[float, int, int] | None = None
    for c1 in c1_candidates:
        for c2 in c2_candidates:
            if c2 <= c1:
                continue
            cost = abs(c1 - target_train) + abs(c2 - target_valid_end)
            item = (cost, c1, c2)
            if best_fallback is None or item < best_fallback:
                best_fallback = item
            if _has_min_per_class(0, c1, 1) and _has_min_per_class(c2, n, 1):
                if _valid_can_partition(c1, c2):
                    if best_partitionable is None or item < best_partitionable:
                        best_partitionable = item
                elif _has_min_per_class(c1, c2, 2):
                    if best_valid is None or item < best_valid:
                        best_valid = item

    chosen = best_partitionable or best_valid or best_fallback or (0.0, cuts[0], cuts[-1])
    _, best_c1, best_c2 = chosen
    return order[:best_c1], order[best_c1:best_c2], order[best_c2:]


def temporary_prepare_split(
    df: pd.DataFrame,
    *,
    target_column: str,
    positive_label: str,
    confirmed_features: list[str],
    seed: int,
    group_column: str | None = None,
    time_column: str | None = None,
) -> PreparedSplit:
    """DEPRECATED: retired from production A3 training (`train.py` uses A2 T-016).

    Retained ONLY for A4 Legacy LR Replay of older runs without persisted `split.json`
    (`app/scoring/loader.py`, `tests/helpers/model_fixture.py`) and legacy unit tests.
    Removal to be coordinated with A4 later.
    """
    from app.ml.contracts import ExcludedColumn, PreparedSplit, encode_binary_target

    if group_column is not None and time_column is not None:
        raise ValidationFailed(
            "group_column and time_column cannot be combined in the MVP; choose one."
        )
    if target_column not in df.columns:
        raise ValidationFailed("The configured target_column is not present in the dataset.")

    features = list(dict.fromkeys(confirmed_features))
    if not features:
        raise ValidationFailed("At least one feature must be confirmed before training.")
    if target_column in features:
        raise ValidationFailed("Confirmed features must not include the target column.")
    missing_cols = [c for c in features if c not in df.columns]
    if missing_cols:
        raise ValidationFailed("Confirmed features must name columns in the dataset.")

    for field_name, split_col in (("group_column", group_column), ("time_column", time_column)):
        if split_col is None:
            continue
        if split_col not in df.columns:
            raise ValidationFailed(f"The configured {field_name} is not present in the dataset.")
        if split_col == target_column:
            raise ValidationFailed(f"The configured {field_name} must not be the target column.")
        if split_col in features:
            raise ValidationFailed(
                f"The configured {field_name} must not be included in confirmed_features."
            )

    def _exclusion_reason(col: str) -> str:
        if col == group_column:
            return "split column (group_column)"
        if col == time_column:
            return "split column (time_column)"
        return "not in confirmed_features"

    excluded = [
        ExcludedColumn(name=str(col), reason=_exclusion_reason(str(col)))
        for col in df.columns
        if col != target_column and col not in features
    ]

    y, valid_index, dropped_missing = encode_binary_target(df[target_column], positive_label)
    split_strategy = (
        "group"
        if group_column is not None
        else "chronological"
        if time_column is not None
        else "stratified"
    )
    warnings: list[str] = [
        f"Using deprecated legacy {split_strategy} 60/20/20 split adapter (with 50/50 "
        "calibration/selection validation partition) for legacy compatibility."
    ]
    if dropped_missing > 0:
        warnings.append(f"Dropped {dropped_missing} row(s) with missing target values.")

    X_all = df.loc[valid_index, features].copy()
    positions = np.arange(len(X_all))

    if len(positions) < 8 or min(int(np.sum(y == 0)), int(np.sum(y == 1))) < 4:
        raise ValidationFailed(
            "Not enough examples of both classes to create train, validation (calibration and "
            "selection), and test splits."
        )

    valid_groups: pd.Series | None = None
    valid_times: pd.Series | None = None

    if group_column is not None:
        group_series = df.loc[valid_index, group_column].reset_index(drop=True)
        group_arr = _validate_group_series(group_series)
        train_pos, valid_pos, test_pos = _split_outer_group(positions, y, group_arr, seed=seed)
        y_train, y_valid, y_test = y[train_pos], y[valid_pos], y[test_pos]
        valid_groups = group_series.iloc[valid_pos].reset_index(drop=True)
    elif time_column is not None:
        time_series = df.loc[valid_index, time_column].reset_index(drop=True)
        time_keys = _parse_time_keys(time_series)
        train_pos, valid_pos, test_pos = _split_outer_chronological(y, time_keys)
        y_train, y_valid, y_test = y[train_pos], y[valid_pos], y[test_pos]
        valid_times = time_series.iloc[valid_pos].reset_index(drop=True)
    else:
        try:
            train_pos, temp_pos, y_train, y_temp = train_test_split(
                positions, y, test_size=0.4, random_state=seed, stratify=y
            )
            valid_pos, test_pos, y_valid, y_test = train_test_split(
                temp_pos, y_temp, test_size=0.5, random_state=seed + 1, stratify=y_temp
            )
        except ValueError as exc:
            raise ValidationFailed(
                "Could not stratify the dataset into train, validation, and test splits."
            ) from exc

    for split_y in (y_train, y_test):
        if len(np.unique(split_y)) < 2:
            raise ValidationFailed(
                "Each split must contain both classes; dataset has too few minority examples."
            )
    if len(y_valid) < 4 or min(int(np.sum(y_valid == 0)), int(np.sum(y_valid == 1))) < 2:
        raise ValidationFailed(
            "The validation split must contain at least 2 positive and 2 negative examples "
            "to create calibration and selection sets."
        )

    X_train = X_all.iloc[train_pos].reset_index(drop=True)
    X_valid = X_all.iloc[valid_pos].reset_index(drop=True)
    X_test = X_all.iloc[test_pos].reset_index(drop=True)

    numeric_cols = [
        c
        for c in features
        if pd.api.types.is_numeric_dtype(X_all[c]) and not pd.api.types.is_bool_dtype(X_all[c])
    ]
    categorical_cols = [c for c in features if c not in numeric_cols]

    base_split = PreparedSplit(
        X_train=X_train,
        X_valid=X_valid,
        X_test=X_test,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        train_indices=[int(valid_index[i]) for i in train_pos],
        valid_indices=[int(valid_index[i]) for i in valid_pos],
        test_indices=[int(valid_index[i]) for i in test_pos],
        split_strategy=split_strategy,
        split_class_balance={
            "train": _class_balance(y_train),
            "valid": _class_balance(y_valid),
            "test": _class_balance(y_test),
        },
        input_columns=features,
        input_dtypes={c: str(X_all[c].dtype) for c in features},
        excluded_columns=excluded,
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        target_column=target_column,
        positive_label=positive_label,
        classes=[0, 1],
        seed=seed,
        warnings=warnings,
    )
    return temporary_partition_validation_split(
        base_split,
        seed=seed,
        valid_groups=valid_groups,
        valid_times=valid_times,
    )


def temporary_build_preprocessor(
    model_type: ModelName,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> PreprocessorBundle:
    """DEPRECATED: retired from production A3 training (`train.py` uses A2 T-015).

    Retained only for Legacy LR Replay test fixtures and historical unit tests.
    """
    from app.ml.contracts import PreprocessorBundle

    transformers: list[tuple[str, Any, list[str]]] = []
    scale_numeric = model_type == "logistic_regression"

    if numeric_columns:
        num_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
        ]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), list(numeric_columns)))

    if categorical_columns:
        cat_steps: list[tuple[str, Any]] = [
            ("cast", StringCategoryCaster()),
            ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        transformers.append(("cat", Pipeline(cat_steps), list(categorical_columns)))

    if not transformers:
        raise ValidationFailed("At least one numeric or categorical feature is required.")

    pipeline = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    config: dict[str, Any] = {
        "source": "temporary_a3_adapter_until_T015",
        "model_type": model_type,
        "numeric_columns": list(numeric_columns),
        "categorical_columns": list(categorical_columns),
        "numeric_imputer": "median",
        "numeric_scaler": "standard" if scale_numeric else "none",
        "categorical_imputer": "constant(__missing__)",
        "categorical_encoder": "one_hot(handle_unknown=ignore)",
    }
    return PreprocessorBundle(
        pipeline=pipeline,
        config=config,
        numeric_columns=list(numeric_columns),
        categorical_columns=list(categorical_columns),
    )


def extract_feature_metadata(
    fitted_pipeline: ColumnTransformer,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> tuple[list[str], dict[str, str]]:
    """DEPRECATED legacy helper for older `ColumnTransformer` pipelines (Legacy LR Replay)."""
    feature_names_out: list[str] = []
    feature_groups: dict[str, str] = {}

    for col in numeric_columns:
        feature_names_out.append(col)
        feature_groups[col] = col

    if categorical_columns:
        cat_pipe = fitted_pipeline.named_transformers_["cat"]
        encoder: OneHotEncoder = cat_pipe.named_steps["encoder"]
        raw_names = [str(name) for name in encoder.get_feature_names_out(categorical_columns)]
        offset = 0
        for orig_col, categories in zip(categorical_columns, encoder.categories_, strict=True):
            count = len(categories)
            for encoded in raw_names[offset : offset + count]:
                unique_name = encoded if encoded not in feature_groups else f"cat__{encoded}"
                feature_names_out.append(unique_name)
                feature_groups[unique_name] = orig_col
            offset += count

    return feature_names_out, feature_groups


__all__ = [
    "StringCategoryCaster",
    "extract_feature_metadata",
    "temporary_build_preprocessor",
    "temporary_partition_validation_split",
    "temporary_prepare_split",
]
