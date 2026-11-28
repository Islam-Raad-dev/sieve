"""Evaluation metrics (A3).

T-019 uses `compute_metrics` for validation metrics and baselines.
TODO(T-021): full evaluation protocol (validation-only model selection, single-touch test-set
evaluation guard). TODO(T-022): calibration curve and Brier calibration reporting.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.schemas.workflow import Metrics


def compute_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    k: int | None,
    threshold: float = 0.5,
) -> Metrics:
    """Compute deterministic binary-classification metrics for scores in [0, 1]."""
    y = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(y_score, dtype=np.float64)

    if y.ndim != 1 or scores.ndim != 1 or len(y) != len(scores) or len(y) == 0:
        raise ValueError("y_true and y_score must be non-empty 1D sequences of equal length.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("y_score must contain only finite numbers.")
    if not set(np.unique(y).tolist()).issubset({0, 1}):
        raise ValueError("y_true must contain binary labels {0, 1}.")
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

    clipped_scores = np.clip(scores, 0.0, 1.0)
    return Metrics(
        precision=float(precision_score(y, y_pred, zero_division=0)),
        recall=float(recall_score(y, y_pred, zero_division=0)),
        f1=float(f1_score(y, y_pred, zero_division=0)),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        precision_at_k=precision_at_k,
        brier=float(brier_score_loss(y, clipped_scores)),
    )
