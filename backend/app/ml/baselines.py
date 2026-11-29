"""Deterministic baselines required for every model comparison (A3, T-019, T-021, AC-007).

Both baselines are always computed from training labels without leaking evaluation labels:
- `random_ranking`: uniform random scores drawn from a seeded RNG (no feature signal).
- `prior_rate`: constant prediction equal to the training-set positive rate.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from app.ml.evaluate import compute_metrics
from app.schemas.workflow import BaselineResult, Metrics

_TEST_SEED_OFFSET = 100_003


def evaluate_baselines_on_split(
    y_train: Sequence[int],
    y_eval: Sequence[int],
    *,
    seed: int,
    k: int | None,
    threshold: float = 0.5,
) -> dict[str, Metrics]:
    """Compute random-ranking and prior-rate Metrics on a single evaluation split."""
    y_tr = np.asarray(y_train, dtype=np.int64)
    y_ev = np.asarray(y_eval, dtype=np.int64)
    if len(y_tr) == 0 or len(y_ev) == 0:
        raise ValueError("y_train and y_eval must be non-empty.")

    rng = np.random.default_rng(seed)
    random_scores = rng.uniform(0.0, 1.0, size=len(y_ev))
    random_metrics = compute_metrics(y_ev, random_scores, k=k, threshold=threshold)

    prior_p = float(np.mean(y_tr))
    prior_scores = np.full(len(y_ev), prior_p, dtype=np.float64)
    prior_metrics = compute_metrics(y_ev, prior_scores, k=k, threshold=threshold)
    if k is not None:
        # Constant score leaves all leads tied; expected Precision@K equals split base rate
        # and stays invariant to input row order.
        prior_metrics = prior_metrics.model_copy(update={"precision_at_k": float(np.mean(y_ev))})

    return {
        "random_ranking": random_metrics,
        "prior_rate": prior_metrics,
    }


def evaluate_baselines(
    y_train: Sequence[int],
    y_valid: Sequence[int],
    *,
    seed: int,
    k: int | None,
    threshold: float = 0.5,
) -> list[BaselineResult]:
    """Compute deterministic random-ranking and prior-rate baselines on validation labels."""
    val_metrics = evaluate_baselines_on_split(y_train, y_valid, seed=seed, k=k, threshold=threshold)
    return [
        BaselineResult(
            name="random_ranking",
            validation_metrics=val_metrics["random_ranking"],
            test_metrics=None,
        ),
        BaselineResult(
            name="prior_rate",
            validation_metrics=val_metrics["prior_rate"],
            test_metrics=None,
        ),
    ]


def attach_baseline_test_metrics(
    validation_baselines: Sequence[BaselineResult],
    y_train: Sequence[int],
    y_test: Sequence[int],
    *,
    seed: int,
    k: int | None,
    threshold: float = 0.5,
) -> list[BaselineResult]:
    """Attach single-touch test-split metrics to validation BaselineResult records."""
    test_metrics = evaluate_baselines_on_split(
        y_train,
        y_test,
        seed=seed + _TEST_SEED_OFFSET,
        k=k,
        threshold=threshold,
    )
    return [
        baseline.model_copy(update={"test_metrics": test_metrics[baseline.name]})
        for baseline in validation_baselines
    ]
