"""Explainability (A4, T-025): SHAP global importance and local explanations.

Historical explanations use the full outer validation partition and describe base-model outputs.
The saved calibrator supplies a separate probability when the run uses calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from numbers import Integral

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

from app.core.errors import AppError, SessionCorrupted, ValidationFailed
from app.core.session_store import SessionStore
from app.explain.history import ValidationProvenance, historical_validation
from app.ml.contracts import RunMetadata
from app.schemas.workflow import (
    CAUSAL_DISCLAIMER,
    AttributionUnit,
    ExplanationContext,
    FeatureContribution,
    FeatureImportance,
    GlobalExplanation,
    LocalExplanation,
)
from app.scoring.inference import calibrate_scores, predict_positive_scores
from app.scoring.loader import RunBundle, load_run, require_current_features

MAX_BACKGROUND_ROWS = 100  # [ASSUMPTION] move to thresholds.json (A6)
MAX_EXPLAIN_ROWS = 500  # [ASSUMPTION] move to thresholds.json (A6)
LOCAL_TOP_N = 10
PLOT_TOP_N = 10
TREE_MODELS = {"xgboost", "random_forest"}
SHAP_UNITS: dict[str, AttributionUnit] = {
    "logistic_regression": "log_odds",
    "xgboost": "log_odds",
    "random_forest": "class_1_probability",
}


@dataclass(frozen=True)
class GroupedShap:
    values: np.ndarray  # (n_rows, n_original_columns), in the base model's units
    columns: list[str]  # original column names
    base_value: float
    model_outputs: np.ndarray | None = None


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


def _grouped_shap(bundle: RunBundle, background: pd.DataFrame, matrix: np.ndarray) -> GroupedShap:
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
    if model_type not in TREE_MODELS:
        raise SessionCorrupted("The saved model is incompatible with tree explanations.")
    _validate_explained_rows(bundle, rows)
    return _tree_grouped_shap(bundle, _transform_for_shap(bundle, rows))


def _tree_grouped_shap(bundle: RunBundle, matrix: np.ndarray) -> GroupedShap:
    forest = bundle.metadata.model_type == "random_forest"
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
        if outputs.shape != (matrix.shape[0], 2):
            raise SessionCorrupted("The saved tree model returned invalid explanation scores.")
        # A4 validates the fitted classes as [0, 1] before calling the explainer.
        values, base, outputs = values[:, :, 1], np.asarray(base[1]), outputs[:, 1]
        atol, rtol = 1e-10, 0.0  # RF Tree SHAP and predict_proba both accumulate in float64.
    else:
        atol, rtol = 1e-5, 1e-6  # XGBoost's native margin and contributions are float32.

    grouped = _validate_and_group_shap(bundle.metadata, matrix.shape, values, base)
    if (
        outputs.shape != (matrix.shape[0],)
        or outputs.dtype.kind != "f"
        or not np.isfinite(outputs).all()
    ):
        raise SessionCorrupted("The saved tree model returned invalid explanation scores.")
    for contributions in (values, grouped.values):
        explained = grouped.base_value + contributions.sum(axis=1, dtype=np.float64)
        if not np.allclose(explained, outputs, atol=atol, rtol=rtol):
            raise SessionCorrupted("Tree SHAP contributions do not match the base model output.")
    return GroupedShap(grouped.values, grouped.columns, grouped.base_value, outputs)


def _historical_shap(
    bundle: RunBundle, background: pd.DataFrame, matrix: np.ndarray
) -> GroupedShap:
    if bundle.metadata.model_type == "logistic_regression":
        return _grouped_shap(bundle, background, matrix)
    if bundle.metadata.model_type in TREE_MODELS:
        return _tree_grouped_shap(bundle, matrix)
    raise ValidationFailed("Historical explanations are unavailable for this model type.")


def global_importance(
    bundle: RunBundle, background: pd.DataFrame, rows: pd.DataFrame
) -> list[tuple[str, float]]:
    """Mean absolute contribution per original column, biggest first (ties: column name)."""
    sampled = _sample(rows, MAX_EXPLAIN_ROWS, bundle.metadata.seed)
    _validate_explained_rows(bundle, sampled)
    result = _historical_shap(bundle, background, _transform_for_shap(bundle, sampled))
    with np.errstate(over="ignore"):
        importance = np.abs(result.values).mean(axis=0)
    if not np.isfinite(importance).all():
        raise SessionCorrupted("SHAP returned invalid global feature importance.")
    pairs = [(col, float(value)) for col, value in zip(result.columns, importance, strict=True)]
    return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))


def local_contributions(
    bundle: RunBundle, background: pd.DataFrame, row: pd.DataFrame, *, top_n: int = LOCAL_TOP_N
) -> dict:
    """Explain one base-model output and report calibration separately when present."""
    if len(row) != 1:
        raise ValidationFailed("A local explanation requires exactly one row.")
    _validate_explained_rows(bundle, row)
    matrix = _transform_for_shap(bundle, row)
    result = _historical_shap(bundle, background, matrix)
    contributions = result.values[0]
    order = sorted(
        range(len(contributions)), key=lambda i: (-abs(contributions[i]), result.columns[i])
    )[:top_n]
    raw = row.iloc[0]
    scores = predict_positive_scores(bundle, matrix, 1, for_explanation=True)
    contribution_sum = float(contributions.sum(dtype=np.float64))
    outputs = result.model_outputs
    if bundle.metadata.model_type == "logistic_regression":
        try:
            outputs = np.asarray(bundle.model.decision_function(matrix))
        except Exception:  # noqa: BLE001 - isolate model inference errors
            raise SessionCorrupted(
                "The saved model could not compute an explanation margin."
            ) from None
        if (
            outputs.shape != (1,)
            or outputs.dtype.kind != "f"
            or not np.isfinite(outputs).all()
            or not np.isclose(result.base_value + contribution_sum, outputs[0], rtol=0, atol=1e-6)
        ):
            raise SessionCorrupted("SHAP contributions do not match the base model output.")
    if outputs is None:
        raise SessionCorrupted("The explanation has no base model output.")
    final_scores = calibrate_scores(bundle, scores)
    return {
        "base_value": result.base_value,
        "score": float(scores[0]),
        "base_model_output": float(outputs[0]),
        "calibrated_probability": (
            float(final_scores[0]) if bundle.metadata.score_type == "calibrated" else None
        ),
        "contribution_sum": contribution_sum,
        "contributions": [
            {
                "feature": result.columns[i],
                "value": None if pd.isna(raw[result.columns[i]]) else str(raw[result.columns[i]]),
                "contribution": float(contributions[i]),
            }
            for i in order
        ],
    }


def _bar_plot(pairs: list[tuple[str, float]], unit: AttributionUnit) -> dict:
    shown = list(reversed(pairs[:PLOT_TOP_N]))  # horizontal bars draw bottom-up
    label = "log-odds" if unit == "log_odds" else "class-1 probability"
    return {
        "data": [
            {
                "type": "bar",
                "orientation": "h",
                "x": [value for _, value in shown],
                "y": [escape(name) for name, _ in shown],
            }
        ],
        "layout": {
            "xaxis": {"title": {"text": f"Mean absolute contribution ({label})"}},
            "margin": {"l": 160, "r": 20, "t": 20, "b": 50},
        },
    }


def _explanation_context(
    bundle: RunBundle, rows: pd.DataFrame, provenance: ValidationProvenance
) -> ExplanationContext:
    meta = bundle.metadata
    score_kind = "calibrated_probability" if meta.score_type == "calibrated" else "relative_score"
    return ExplanationContext(
        run_id=meta.run_id,
        attribution_unit=SHAP_UNITS[meta.model_type],
        score_kind=score_kind,
        validation_row_count=len(rows),
        provenance=provenance,
    )


def explain_global(
    store: SessionStore, session_id: str, *, run_id: str | None = None
) -> GlobalExplanation:
    bundle, record = load_run(store, session_id, run_id, for_explanation=True)
    require_current_features(store, session_id, bundle, action="explaining")
    rows, provenance = historical_validation(store, session_id, bundle, record)
    ranking = global_importance(bundle, rows, rows)
    context = _explanation_context(bundle, rows, provenance)
    return GlobalExplanation(
        session_id=session_id,
        model_name=bundle.metadata.model_type,
        method="shap",
        features=[FeatureImportance(feature=f, mean_abs_contribution=v) for f, v in ranking],
        plot=_bar_plot(ranking, context.attribution_unit),
        disclaimer=CAUSAL_DISCLAIMER,
        context=context,
        explained_row_count=min(len(rows), MAX_EXPLAIN_ROWS),
    )


def explain_local(
    store: SessionStore, session_id: str, row_index: int, *, run_id: str | None = None
) -> LocalExplanation:
    """Explain the positional row_index in the reconstructed validation set."""
    bundle, record = load_run(store, session_id, run_id, for_explanation=True)
    require_current_features(store, session_id, bundle, action="explaining")
    rows, provenance = historical_validation(store, session_id, bundle, record)
    if (
        not isinstance(row_index, Integral)
        or isinstance(row_index, bool)
        or not 0 <= row_index < len(rows)
    ):
        raise ValidationFailed("The row_index is outside the validation set.")
    result = local_contributions(bundle, rows, rows.iloc[[row_index]])
    return LocalExplanation(
        session_id=session_id,
        model_name=bundle.metadata.model_type,
        row_index=row_index,
        score=result["score"],
        base_value=result["base_value"],
        contributions=[FeatureContribution(**item) for item in result["contributions"]],
        disclaimer=CAUSAL_DISCLAIMER,
        context=_explanation_context(bundle, rows, provenance),
        base_model_output=result["base_model_output"],
        calibrated_probability=result["calibrated_probability"],
    )
