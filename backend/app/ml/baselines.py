"""Deterministic baselines required for every model comparison (A3, T-019, AC-007).

Both baselines are always computed on validation data without touching the test split:
- `random_ranking`: uniform random scores drawn from a seeded RNG (no feature signal).
- `prior_rate`: constant prediction equal to the training-set positive rate.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from app.ml.evaluate import compute_metrics
from app.schemas.workflow import BaselineResult


def evaluate_baselines(
    y_train: Sequence[int],
    y_valid: Sequence[int],
    *,
    seed: int,
    k: int | None,
    threshold: float = 0.5,
) -> list[BaselineResult]:
    """Compute deterministic random-ranking and prior-rate baselines on validation labels."""
    y_tr = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_valid, dtype=np.int64)
    if len(y_tr) == 0 or len(y_val) == 0:
        raise ValueError("y_train and y_valid must be non-empty.")

    rng = np.random.default_rng(seed)
    random_scores = rng.uniform(0.0, 1.0, size=len(y_val))
    random_metrics = compute_metrics(y_val, random_scores, k=k, threshold=threshold)

    prior_p = float(np.mean(y_tr))
    prior_scores = np.full(len(y_val), prior_p, dtype=np.float64)
    prior_metrics = compute_metrics(y_val, prior_scores, k=k, threshold=threshold)
    if k is not None:
        # Constant score leaves all leads tied; expected Precision@K equals validation base rate
        # and stays invariant to input row order.
        prior_metrics = prior_metrics.model_copy(update={"precision_at_k": float(np.mean(y_val))})

    return [
        BaselineResult(
            name="random_ranking",
            validation_metrics=random_metrics,
            test_metrics=None,
        ),
        BaselineResult(
            name="prior_rate",
            validation_metrics=prior_metrics,
            test_metrics=None,
        ),
    ]
