"""Evaluation protocol and metrics (A3, T-021, T-022).

Implements:
- `compute_metrics`: deterministic precision, recall, F1, ROC-AUC, PR-AUC, Precision@K, Brier,
  and log loss.
- `select_best_model`: selection-set-only model selection using the pre-declared primary metric.
- `SingleTouchTestEvaluator`: enforces that the test split is evaluated at most once, for the
  single selection-set winner, without refitting preprocessing or calibration.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.core.errors import ValidationFailed
from app.ml.calibration import (
    apply_calibrator,
    compute_log_loss,
    validate_binary_labels,
    validate_probability_scores,
)
from app.schemas.workflow import Metrics, ModelName, PrimaryMetric

_VALID_PRIMARY_METRICS = {m.value for m in PrimaryMetric}
_MODEL_TIE_ORDER: dict[ModelName, int] = {
    "logistic_regression": 0,
    "random_forest": 1,
    "xgboost": 2,
    "tabpfn": 3,
}


@dataclass(frozen=True)
class SelectionCandidate:
    """Validation-only view of one trained model candidate (never contains test metrics)."""

    run_id: str
    model_name: ModelName
    validation_metrics: Metrics


@dataclass(frozen=True)
class SelectionDecision:
    """Outcome of validation-only model selection using the pre-declared primary metric."""

    selected_run_id: str
    selected_model: ModelName
    primary_metric: str
    selection_basis: str
    candidate_scores: dict[str, float | None]


def validate_metric_config(primary_metric: str, k: int | None) -> None:
    """Verify primary_metric and K before training starts (FR-013)."""
    if primary_metric not in _VALID_PRIMARY_METRICS:
        raise ValidationFailed("The configured primary_metric is not supported.")
    if primary_metric == PrimaryMetric.PRECISION_AT_K.value and k is None:
        raise ValidationFailed("The request is invalid: k is required for precision_at_k.")
    if k is not None and k < 1:
        raise ValidationFailed("The request is invalid: k must be at least 1.")


def k_clamp_warning(k: int | None, split_size: int, split_name: str) -> str | None:
    """Return a user-safe warning when requested K exceeds the split row count."""
    if k is not None and k > split_size:
        return (
            f"Requested K={k} exceeds the {split_name} split size ({split_size}); "
            f"Precision@K was computed at K={split_size}."
        )
    return None


def compute_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    k: int | None,
    threshold: float = 0.5,
) -> Metrics:
    """Compute deterministic binary-classification metrics for scores in [0, 1]."""
    y = validate_binary_labels(y_true)
    scores = validate_probability_scores(y_score, allow_empty=False, name="y_score")

    if len(y) != len(scores):
        raise ValueError("y_true and y_score must be non-empty 1D sequences of equal length.")
    if k is not None and k < 1:
        raise ValueError("k must be >= 1 when provided.")

    y_pred = (scores >= threshold).astype(np.int64)
    has_both_classes = len(np.unique(y)) == 2

    roc_auc = float(roc_auc_score(y, scores)) if has_both_classes else None
    pr_auc = float(average_precision_score(y, scores)) if has_both_classes else None

    precision_at_k: float | None = None
    if k is not None:
        eff_k = min(int(k), len(y))
        top_indices = np.argsort(-scores, kind="mergesort")[:eff_k]
        precision_at_k = float(np.mean(y[top_indices]))

    return Metrics(
        precision=float(precision_score(y, y_pred, zero_division=0)),
        recall=float(recall_score(y, y_pred, zero_division=0)),
        f1=float(f1_score(y, y_pred, zero_division=0)),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        precision_at_k=precision_at_k,
        brier=float(brier_score_loss(y, scores)),
        log_loss=compute_log_loss(y, scores),
    )


def select_best_model(
    candidates: Sequence[SelectionCandidate],
    primary_metric: str,
    *,
    selection_basis: str = "validation_selection",
) -> SelectionDecision:
    """Select the winning model strictly from selection-set metrics using primary_metric.

    Deterministic tie-breaking: primary_metric -> pr_auc -> roc_auc -> fixed model order.
    """
    if primary_metric not in _VALID_PRIMARY_METRICS:
        raise ValidationFailed("The configured primary_metric is not supported.")
    if not candidates:
        raise ValidationFailed("No trained candidate models are available for selection.")

    candidate_scores: dict[str, float | None] = {}
    scored: list[tuple[tuple[float, float, float, int], SelectionCandidate]] = []

    for cand in candidates:
        primary_val = getattr(cand.validation_metrics, primary_metric)
        candidate_scores[cand.model_name] = primary_val
        if primary_val is None or not np.isfinite(primary_val):
            raise ValidationFailed(
                f"Validation metric '{primary_metric}' is unavailable for model selection."
            )
        pr_auc = cand.validation_metrics.pr_auc
        roc_auc = cand.validation_metrics.roc_auc
        key = (
            float(primary_val),
            float(pr_auc) if pr_auc is not None else -1.0,
            float(roc_auc) if roc_auc is not None else -1.0,
            -_MODEL_TIE_ORDER.get(cand.model_name, 99),
        )
        scored.append((key, cand))

    _, winner = max(scored, key=lambda item: item[0])
    return SelectionDecision(
        selected_run_id=winner.run_id,
        selected_model=winner.model_name,
        primary_metric=primary_metric,
        selection_basis=selection_basis,
        candidate_scores=candidate_scores,
    )


class SingleTouchTestEvaluator:
    """Guard guaranteeing the holdout test split is evaluated at most once (FR-013)."""

    def __init__(self, X_test: Any, y_test: Sequence[int]) -> None:
        self._X_test = X_test
        self._y_test = validate_binary_labels(y_test)
        self._touch_count = 0
        self._evaluated_run_id: str | None = None

    @property
    def touch_count(self) -> int:
        return self._touch_count

    @property
    def evaluated_run_id(self) -> str | None:
        return self._evaluated_run_id

    @property
    def y_test(self) -> np.ndarray:
        return self._y_test

    def evaluate_once(
        self,
        model: Any,
        pipeline: Any,
        *,
        run_id: str,
        k: int | None,
        threshold: float = 0.5,
        calibrator: Any | None = None,
    ) -> tuple[Metrics, list[str]]:
        """Score the selected model on the test set once without refitting anything."""
        if self._touch_count >= 1:
            raise RuntimeError(
                "Test set has already been evaluated once; refusing a second test-set evaluation."
            )
        self._touch_count += 1
        self._evaluated_run_id = run_id

        warnings: list[str] = []
        if hasattr(pipeline, "transform_with_diagnostics"):
            X_test_t, diagnostics = pipeline.transform_with_diagnostics(self._X_test)
            for diag in diagnostics:
                if getattr(diag, "code", None) == "UNSEEN_CATEGORY":
                    warnings.append(
                        f"Column '{diag.column}' had {diag.count} row(s) with unseen category "
                        "value(s) in the test split."
                    )
        else:
            X_test_t = pipeline.transform(self._X_test)
        y_test_raw = model.predict_proba(X_test_t)[:, -1]
        y_test_score = apply_calibrator(y_test_raw, calibrator)
        metrics = compute_metrics(self._y_test, y_test_score, k=k, threshold=threshold)

        clamp_warn = k_clamp_warning(k, len(self._y_test), "test")
        if clamp_warn:
            warnings.append(clamp_warn)
        return metrics, warnings
