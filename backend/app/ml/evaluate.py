"""Evaluation protocol (A3). STUB.

TODO(T-021): precision, recall, F1, ROC-AUC, PR-AUC, Precision@K (K from the user).
Select on validation/CV only; touch the test set once. TODO(T-022): calibration curve and
Brier score; if calibration is poor, scores are shown as relative rankings only.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.schemas.workflow import Metrics


def compute_metrics(
    y_true: Sequence[int], y_score: Sequence[float], *, k: int | None, threshold: float = 0.5
) -> Metrics:
    raise NotImplementedError("TODO(T-021)")
