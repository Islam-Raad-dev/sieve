"""Explainability (A4, T-025): global importance and local explanations across all 4 models.

- Logistic Regression: exact `shap.LinearExplainer` (log-odds margin, additive).
- Random Forest & XGBoost: exact `shap.TreeExplainer` (class-1 contributions, grouped back
  to original input columns via `feature_groups`).
- TabPFN v2: deterministic leave-one-feature-out marginal impact against the validation
  background reference (`method="feature_importance"`), preserving the DataFrame contract.

Explanations describe model behavior, never cause and effect (CAUSAL_DISCLAIMER is always
attached). Background rows and explained rows come from the validation split, never test.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any, Literal

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from app.core.errors import AppError, SessionCorrupted, ValidationFailed
from app.core.session_store import SessionStore
from app.ml.calibration import apply_calibrator
from app.schemas.workflow import (
    CAUSAL_DISCLAIMER,
    FeatureContribution,
    FeatureImportance,
    GlobalExplanation,
    LocalExplanation,
)
from app.scoring.loader import RunBundle, load_run, load_validation_dataframe

MAX_BACKGROUND_ROWS = 100  # [ASSUMPTION] move to thresholds.json (A6)
MAX_EXPLAIN_ROWS = 500  # [ASSUMPTION] move to thresholds.json (A6)
MAX_TABPFN_BACKGROUND_ROWS = 24  # bounded CPU cost for TabPFN perturbation attributions
MAX_TABPFN_EXPLAIN_ROWS = 16
LOCAL_TOP_N = 10
PLOT_TOP_N = 10


@dataclass(frozen=True)
class GroupedShap:
    values: np.ndarray  # (n_rows, n_original_columns)
    columns: list[str]  # original column names
    base_value: float


def _sample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return frame if len(frame) <= n else frame.sample(n=n, random_state=seed)


def _validate_explained_rows(bundle: RunBundle, rows: pd.DataFrame) -> None:
    if (
        rows.empty
        or not rows.columns.is_unique
        or not set(bundle.metadata.input_columns) <= set(rows.columns)
    ):
        raise ValidationFailed("Explanation rows must contain the saved model's input features.")


def _transform_for_shap(bundle: RunBundle, rows: pd.DataFrame) -> Any:
    meta = bundle.metadata
    try:
        matrix = bundle.pipeline.transform(rows[meta.input_columns])
    except AppError:
        raise
    except Exception:  # noqa: BLE001 - isolate fitted preprocessing error details
        raise SessionCorrupted("The saved pipeline could not prepare explanation rows.") from None
    if getattr(matrix, "shape", None) != (len(rows), len(meta.feature_names_out)):
        raise SessionCorrupted("The saved pipeline returned an incompatible explanation matrix.")
    return matrix


def _normalize_tree_shap(
    raw_values: Any, raw_base: Any, expected_shape: tuple[int, int]
) -> tuple[np.ndarray, float]:
    """Extract class-1 2D SHAP array and scalar float base value from TreeExplainer outputs."""
    if isinstance(raw_values, list):
        if len(raw_values) != 2:
            raise SessionCorrupted("SHAP returned invalid feature contributions.")
        values = np.asarray(raw_values[1], dtype=np.float64)
    else:
        arr = np.asarray(raw_values)
        if arr.ndim == 3 and arr.shape == (*expected_shape, 2):
            values = arr[:, :, 1].astype(np.float64, copy=False)
        else:
            values = arr

    base_arr = np.asarray(raw_base)
    if base_arr.ndim == 1 and len(base_arr) == 2:
        base_scalar = base_arr[1]
    elif base_arr.ndim == 1 and len(base_arr) == 1:
        base_scalar = base_arr[0]
    elif base_arr.ndim == 0:
        base_scalar = base_arr
    else:
        raise SessionCorrupted("SHAP returned an invalid base value.")

    if np.asarray(base_scalar).dtype.kind != "f":
        raise SessionCorrupted("SHAP returned an invalid base value.")
    base_value = float(base_scalar)
    if not np.isfinite(base_value):
        raise SessionCorrupted("SHAP returned an invalid base value.")
    return values, base_value


def _tabpfn_attributions(
    bundle: RunBundle, background: pd.DataFrame, rows: pd.DataFrame
) -> GroupedShap:
    """Deterministic leave-one-feature-out marginal impact for TabPFN v2 on original columns."""
    meta = bundle.metadata
    cols = list(meta.input_columns)
    bg_sample = _sample(background[cols], MAX_TABPFN_BACKGROUND_ROWS, meta.seed).reset_index(
        drop=True
    )
    rows_clean = rows[cols].reset_index(drop=True)

    # Reference baseline values strictly from the validation background (median / mode).
    ref_values: dict[str, Any] = {}
    for col in cols:
        series = bg_sample[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            med = series.median()
            ref_values[col] = 0.0 if pd.isna(med) else float(med)
        else:
            modes = series.dropna().mode()
            ref_values[col] = None if modes.empty else modes.iloc[0]

    try:
        bg_probs = np.asarray(
            bundle.model.predict_proba(_transform_for_shap(bundle, bg_sample)), dtype=np.float64
        )[:, 1]
        base_probs = np.asarray(
            bundle.model.predict_proba(_transform_for_shap(bundle, rows_clean)), dtype=np.float64
        )[:, 1]
    except AppError:
        raise
    except Exception:  # noqa: BLE001 - isolate model inference details
        raise SessionCorrupted("Model attribution failed for the saved TabPFN run.") from None

    if not np.isfinite(bg_probs).all() or not np.isfinite(base_probs).all():
        raise SessionCorrupted("The saved model returned invalid attribution scores.")

    values = np.zeros((len(rows_clean), len(cols)), dtype=np.float64)
    for j, col in enumerate(cols):
        perturbed = rows_clean.copy()
        perturbed[col] = ref_values[col]
        try:
            pert_probs = np.asarray(
                bundle.model.predict_proba(_transform_for_shap(bundle, perturbed)), dtype=np.float64
            )[:, 1]
        except AppError:
            raise
        except Exception:  # noqa: BLE001
            raise SessionCorrupted("Model attribution failed for the saved TabPFN run.") from None
        if not np.isfinite(pert_probs).all():
            raise SessionCorrupted("The saved model returned invalid attribution scores.")
        values[:, j] = base_probs - pert_probs

    return GroupedShap(values=values, columns=cols, base_value=float(np.mean(bg_probs)))


def _grouped_shap(
    bundle: RunBundle,
    background: pd.DataFrame,
    matrix: Any,
    *,
    raw_rows: pd.DataFrame | None = None,
) -> GroupedShap:
    meta = bundle.metadata
    if (
        background.empty
        or not background.columns.is_unique
        or not set(meta.input_columns) <= set(background.columns)
    ):
        raise SessionCorrupted("The saved run has an invalid explanation background.")

    if meta.model_type == "tabpfn":
        if raw_rows is None:
            raise SessionCorrupted("TabPFN explanations require named input rows.")
        return _tabpfn_attributions(bundle, background, raw_rows)

    is_lr = isinstance(bundle.model, LogisticRegression)
    is_tree = isinstance(bundle.model, RandomForestClassifier) or (
        type(bundle.model).__name__ == "XGBClassifier"
    )
    if not (is_lr or is_tree):
        raise SessionCorrupted("The saved model is incompatible with SHAP explanations.")

    if is_lr:
        background_matrix = _transform_for_shap(
            bundle, _sample(background, MAX_BACKGROUND_ROWS, meta.seed)
        )
        try:
            explainer = shap.LinearExplainer(bundle.model, background_matrix)
            values = np.asarray(explainer.shap_values(matrix))
            base = np.asarray(explainer.expected_value)
        except AppError:
            raise
        except Exception:  # noqa: BLE001 - isolate SHAP library error details
            raise SessionCorrupted("SHAP could not explain the saved model.") from None
        if base.ndim != 0 or base.dtype.kind != "f":
            raise SessionCorrupted("SHAP returned an invalid base value.")
        base_value = float(base)
        if not np.isfinite(base_value):
            raise SessionCorrupted("SHAP returned an invalid base value.")
    else:
        try:
            explainer = shap.TreeExplainer(bundle.model)
            raw_values = explainer.shap_values(matrix)
            raw_base = explainer.expected_value
        except AppError:
            raise
        except Exception:  # noqa: BLE001 - isolate SHAP library error details
            raise SessionCorrupted("SHAP could not explain the saved model.") from None
        values, base_value = _normalize_tree_shap(raw_values, raw_base, matrix.shape)

    if values.shape != matrix.shape or values.dtype.kind != "f" or not np.isfinite(values).all():
        raise SessionCorrupted("SHAP returned invalid feature contributions.")

    columns: list[str] = []
    for name in meta.feature_names_out:
        group = meta.feature_groups[name]
        if group not in columns:
            columns.append(group)
    grouped = np.zeros((values.shape[0], len(columns)))
    # Bound rounding error using the input scale, including rows with cancelling contributions.
    width = values.shape[1]
    with np.errstate(over="ignore", invalid="ignore"):
        for j, name in enumerate(meta.feature_names_out):
            grouped[:, columns.index(meta.feature_groups[name])] += values[:, j]
        original_sums = values.sum(axis=1, dtype=np.float64)
        grouped_sums = grouped.sum(axis=1)
        scale = np.maximum(1.0, np.abs(values).max(axis=1))
        rounding_budget = (2 * width**2 * np.finfo(np.float64).eps) * scale
        difference = np.abs(original_sums - grouped_sums)
    if not np.isfinite(difference).all() or (difference > rounding_budget).any():
        raise SessionCorrupted("Grouped SHAP contributions do not preserve the explanation sum.")
    return GroupedShap(values=grouped, columns=columns, base_value=base_value)


def compute_grouped_shap(
    bundle: RunBundle, background: pd.DataFrame, rows: pd.DataFrame
) -> GroupedShap:
    """Compute feature contributions grouped by original input feature."""
    _validate_explained_rows(bundle, rows)
    if bundle.metadata.model_type == "tabpfn":
        return _grouped_shap(bundle, background, None, raw_rows=rows)
    return _grouped_shap(bundle, background, _transform_for_shap(bundle, rows), raw_rows=rows)


def global_importance(
    bundle: RunBundle, background: pd.DataFrame, rows: pd.DataFrame
) -> list[tuple[str, float]]:
    """Mean absolute contribution per original column, biggest first (ties: column name)."""
    row_cap = (
        MAX_TABPFN_EXPLAIN_ROWS if bundle.metadata.model_type == "tabpfn" else MAX_EXPLAIN_ROWS
    )
    sampled = _sample(rows, row_cap, bundle.metadata.seed)
    result = compute_grouped_shap(bundle, background, sampled)
    with np.errstate(over="ignore"):
        importance = np.abs(result.values).mean(axis=0)
    if not np.isfinite(importance).all():
        raise SessionCorrupted("SHAP returned invalid global feature importance.")
    pairs = [(col, float(value)) for col, value in zip(result.columns, importance, strict=True)]
    return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))


def local_contributions(
    bundle: RunBundle, background: pd.DataFrame, row: pd.DataFrame, *, top_n: int = LOCAL_TOP_N
) -> dict:
    """Return one class-1 score with a base value and signed per-feature contributions."""
    if len(row) != 1:
        raise ValidationFailed("A local explanation requires exactly one row.")
    _validate_explained_rows(bundle, row)
    matrix = _transform_for_shap(bundle, row)
    result = _grouped_shap(bundle, background, matrix, raw_rows=row)
    contributions = result.values[0]
    order = sorted(
        range(len(contributions)), key=lambda i: (-abs(contributions[i]), result.columns[i])
    )[:top_n]
    raw = row.iloc[0]
    try:
        probabilities = np.asarray(bundle.model.predict_proba(matrix))
    except AppError:
        raise
    except Exception:  # noqa: BLE001 - isolate model inference error details
        raise SessionCorrupted("The saved model could not score the explanation row.") from None
    if (
        probabilities.shape != (1, 2)
        or probabilities.dtype.kind != "f"
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        # Match score_frame's absolute tolerance for binary probability sums.
        or not np.isclose(probabilities.sum(dtype=np.float64), 1.0, rtol=0, atol=1e-7)
    ):
        raise SessionCorrupted("The saved model returned an invalid explanation score.")

    raw_score = float(probabilities[0, 1])
    if bundle.metadata.score_type == "calibrated" and bundle.calibrator is not None:
        final_score = float(apply_calibrator(np.array([raw_score]), bundle.calibrator)[0])
    else:
        final_score = raw_score
    return {
        "base_value": result.base_value,
        "score": final_score,
        "contribution_sum": float(contributions.sum()),
        "contributions": [
            {
                "feature": result.columns[i],
                "value": None if pd.isna(raw[result.columns[i]]) else str(raw[result.columns[i]]),
                "contribution": float(contributions[i]),
            }
            for i in order
        ],
    }


def _bar_plot(
    pairs: list[tuple[str, float]],
    *,
    method: Literal["shap", "coefficients", "feature_importance"] = "shap",
) -> dict:
    shown = list(reversed(pairs[:PLOT_TOP_N]))  # horizontal bars draw bottom-up
    x_title = (
        "Mean absolute feature impact"
        if method == "feature_importance"
        else "Mean absolute contribution (SHAP)"
    )
    return {
        "data": [
            {
                "type": "bar",
                "orientation": "h",
                "x": [value for _, value in shown],
                "y": [name for name, _ in shown],
            }
        ],
        "layout": {
            "xaxis": {"title": {"text": x_title}},
            "margin": {"l": 160, "r": 20, "t": 20, "b": 50},
        },
    }


def explain_global(
    store: SessionStore, session_id: str, *, run_id: str | None = None
) -> GlobalExplanation:
    bundle, record = load_run(store, session_id, run_id)
    val_features = load_validation_dataframe(store, session_id, bundle, record)
    ranking = global_importance(bundle, val_features, val_features)
    method: Literal["shap", "coefficients", "feature_importance"] = (
        "feature_importance" if bundle.metadata.model_type == "tabpfn" else "shap"
    )
    return GlobalExplanation(
        session_id=session_id,
        model_name=bundle.metadata.model_type,
        method=method,
        features=[FeatureImportance(feature=f, mean_abs_contribution=v) for f, v in ranking],
        plot=_bar_plot(ranking, method=method),
        disclaimer=CAUSAL_DISCLAIMER,
    )


def explain_local(
    store: SessionStore, session_id: str, row_index: int, *, run_id: str | None = None
) -> LocalExplanation:
    """Explain the positional row_index in the saved validation set."""
    bundle, record = load_run(store, session_id, run_id)
    val_features = load_validation_dataframe(store, session_id, bundle, record)
    if (
        not isinstance(row_index, Integral)
        or isinstance(row_index, bool)
        or not 0 <= row_index < len(val_features)
    ):
        raise ValidationFailed("The row_index is outside the validation set.")
    result = local_contributions(bundle, val_features, val_features.iloc[[row_index]])
    return LocalExplanation(
        session_id=session_id,
        model_name=bundle.metadata.model_type,
        row_index=row_index,
        score=result["score"],
        base_value=result["base_value"],
        contributions=[FeatureContribution(**item) for item in result["contributions"]],
        disclaimer=CAUSAL_DISCLAIMER,
    )
