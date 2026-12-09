"""Explainability (A4, T-025): SHAP global importance and local explanations.

For LR, the base value and SHAP contributions are in log-odds (the model margin).
`LocalExplanation.score` is the raw class-1 model score and has no calibration guarantee.
Explanations describe model behavior, never cause and effect (CAUSAL_DISCLAIMER is always attached).

Historical LR explanations use the validation split, never the test split. Tree scoring
factors use the fitted trees' path statistics and explain the base model output.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

from app.core.errors import AppError, SessionCorrupted, ValidationFailed
from app.core.session_store import SessionStore
from app.ml.contracts import RunMetadata
from app.schemas.workflow import (
    CAUSAL_DISCLAIMER,
    FeatureContribution,
    FeatureImportance,
    GlobalExplanation,
    LocalExplanation,
)
from app.scoring.loader import RunBundle, load_run, rebuild_split

MAX_BACKGROUND_ROWS = 100  # [ASSUMPTION] move to thresholds.json (A6)
MAX_EXPLAIN_ROWS = 500  # [ASSUMPTION] move to thresholds.json (A6)
LOCAL_TOP_N = 10
PLOT_TOP_N = 10


@dataclass(frozen=True)
class GroupedShap:
    values: np.ndarray  # (n_rows, n_original_columns), in the base model's units
    columns: list[str]  # original column names
    base_value: float


def _sample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return frame if len(frame) <= n else frame.sample(n=n, random_state=seed)


def _validate_explained_rows(bundle: RunBundle, rows: pd.DataFrame) -> None:
    if rows.empty or not rows.columns.is_unique or not set(bundle.metadata.input_columns) <= set(
        rows.columns
    ):
        raise ValidationFailed("Explanation rows must contain the saved model's input features.")


def _transform_for_shap(bundle: RunBundle, rows: pd.DataFrame) -> np.ndarray:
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


def _grouped_shap(
    bundle: RunBundle, background: pd.DataFrame, matrix: np.ndarray
) -> GroupedShap:
    meta = bundle.metadata
    if not isinstance(bundle.model, LogisticRegression):
        raise SessionCorrupted("The saved model is incompatible with SHAP explanations.")
    if background.empty or not background.columns.is_unique or not set(meta.input_columns) <= set(
        background.columns
    ):
        raise SessionCorrupted("The saved run has an invalid explanation background.")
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
    return _validate_and_group_shap(meta, matrix.shape, values, base)


def _validate_and_group_shap(
    meta: RunMetadata, shape: tuple[int, int], values: np.ndarray, base: np.ndarray
) -> GroupedShap:
    if values.shape != shape or values.dtype.kind != "f" or not np.isfinite(values).all():
        raise SessionCorrupted("SHAP returned invalid feature contributions.")
    if base.ndim != 0 or base.dtype.kind != "f":
        raise SessionCorrupted("SHAP returned an invalid base value.")
    base_value = float(base)
    if not np.isfinite(base_value):
        raise SessionCorrupted("SHAP returned an invalid base value.")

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
    """Compute LR SHAP values in log-odds, grouped by the original input feature."""
    _validate_explained_rows(bundle, rows)
    return _grouped_shap(bundle, background, _transform_for_shap(bundle, rows))


def compute_tree_grouped_shap(bundle: RunBundle, rows: pd.DataFrame) -> GroupedShap:
    """Explain XGBoost log-odds or RF class-1 base-model probability using tree paths."""
    model_type = bundle.metadata.model_type
    if model_type not in {"xgboost", "random_forest"}:
        raise SessionCorrupted("The saved model is incompatible with tree explanations.")
    _validate_explained_rows(bundle, rows)
    matrix = _transform_for_shap(bundle, rows)
    forest = model_type == "random_forest"
    try:
        explainer = shap.TreeExplainer(
            bundle.model, model_output="raw", feature_perturbation="tree_path_dependent"
        )
        values = np.asarray(explainer.shap_values(matrix, approximate=False, check_additivity=True))
        base = np.asarray(explainer.expected_value)
        if forest:
            outputs = np.asarray(bundle.model.predict_proba(matrix))
        else:
            outputs = np.asarray(bundle.model.predict(matrix, output_margin=True))
    except Exception:  # noqa: BLE001 - isolate SHAP and fitted prediction error details
        raise SessionCorrupted("SHAP could not explain the saved tree model.") from None

    if forest:
        if (
            values.shape != (*matrix.shape, 2)
            or values.dtype.kind != "f"
            or not np.isfinite(values).all()
        ):
            raise SessionCorrupted("SHAP returned invalid feature contributions.")
        if base.shape != (2,) or base.dtype.kind != "f" or not np.isfinite(base).all():
            raise SessionCorrupted("SHAP returned an invalid base value.")
        if outputs.shape != (len(rows), 2):
            raise SessionCorrupted("The saved tree model returned invalid explanation scores.")
        # A4 validates the fitted classes as [0, 1] before calling the explainer.
        values, base, outputs = values[:, :, 1], np.asarray(base[1]), outputs[:, 1]
        atol, rtol = 1e-10, 0.0  # RF Tree SHAP and predict_proba both accumulate in float64.
    else:
        atol, rtol = 1e-5, 1e-6  # XGBoost's native margin and contributions are float32.

    grouped = _validate_and_group_shap(bundle.metadata, matrix.shape, values, base)
    if outputs.shape != (len(rows),) or outputs.dtype.kind != "f" or not np.isfinite(outputs).all():
        raise SessionCorrupted("The saved tree model returned invalid explanation scores.")
    for contributions in (values, grouped.values):
        explained = grouped.base_value + contributions.sum(axis=1, dtype=np.float64)
        if not np.allclose(explained, outputs, atol=atol, rtol=rtol):
            raise SessionCorrupted("Tree SHAP contributions do not match the base model output.")
    return grouped


def global_importance(
    bundle: RunBundle, background: pd.DataFrame, rows: pd.DataFrame
) -> list[tuple[str, float]]:
    """Mean absolute contribution per original column, biggest first (ties: column name)."""
    sampled = _sample(rows, MAX_EXPLAIN_ROWS, bundle.metadata.seed)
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
    """Return one raw class-1 score with a log-odds base value and signed contributions."""
    if len(row) != 1:
        raise ValidationFailed("A local explanation requires exactly one row.")
    _validate_explained_rows(bundle, row)
    matrix = _transform_for_shap(bundle, row)
    result = _grouped_shap(bundle, background, matrix)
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
    return {
        "base_value": result.base_value,
        "score": float(probabilities[0, 1]),
        "contribution_sum": float(contributions.sum()),  # log-odds; base + sum = model margin
        "contributions": [
            {
                "feature": result.columns[i],
                "value": None if pd.isna(raw[result.columns[i]]) else str(raw[result.columns[i]]),
                "contribution": float(contributions[i]),
            }
            for i in order
        ],
    }


def _bar_plot(pairs: list[tuple[str, float]]) -> dict:
    shown = list(reversed(pairs[:PLOT_TOP_N]))  # horizontal bars draw bottom-up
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
            "xaxis": {"title": {"text": "Mean absolute contribution (log-odds)"}},
            "margin": {"l": 160, "r": 20, "t": 20, "b": 50},
        },
    }


def _require_explanation_support(bundle: RunBundle) -> None:
    if bundle.metadata.model_type == "xgboost":
        raise ValidationFailed("XGBoost explanations are not supported yet.")
    if bundle.metadata.model_type == "random_forest":
        raise ValidationFailed("Random Forest explanations are not supported yet.")


def explain_global(
    store: SessionStore, session_id: str, *, run_id: str | None = None
) -> GlobalExplanation:
    bundle, record = load_run(store, session_id, run_id)
    _require_explanation_support(bundle)
    split = rebuild_split(store, session_id, bundle, record)
    ranking = global_importance(bundle, split.X_valid, split.X_valid)
    return GlobalExplanation(
        session_id=session_id,
        model_name=bundle.metadata.model_type,
        method="shap",
        features=[FeatureImportance(feature=f, mean_abs_contribution=v) for f, v in ranking],
        plot=_bar_plot(ranking),
        disclaimer=CAUSAL_DISCLAIMER,
    )


def explain_local(
    store: SessionStore, session_id: str, row_index: int, *, run_id: str | None = None
) -> LocalExplanation:
    """Explain the positional row_index in the reconstructed validation set."""
    bundle, record = load_run(store, session_id, run_id)
    _require_explanation_support(bundle)
    if bundle.metadata.score_type == "calibrated":
        raise ValidationFailed(
            "Local explanations for calibrated runs require separate base and calibrated scores."
        )
    split = rebuild_split(store, session_id, bundle, record)
    if (
        not isinstance(row_index, Integral)
        or isinstance(row_index, bool)
        or not 0 <= row_index < len(split.X_valid)
    ):
        raise ValidationFailed("The row_index is outside the validation set.")
    result = local_contributions(bundle, split.X_valid, split.X_valid.iloc[[row_index]])
    return LocalExplanation(
        session_id=session_id,
        model_name=bundle.metadata.model_type,
        row_index=row_index,
        score=result["score"],
        base_value=result["base_value"],
        contributions=[FeatureContribution(**item) for item in result["contributions"]],
        disclaimer=CAUSAL_DISCLAIMER,
    )
