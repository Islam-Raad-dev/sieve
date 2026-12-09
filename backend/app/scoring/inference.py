"""Shared inference checks for the fitted binary model and its saved calibrator."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.core.errors import AppError, SessionCorrupted
from app.ml.calibration import apply_calibrator
from app.scoring.loader import RunBundle

PROBABILITY_SUM_TOLERANCE = 1e-7


def predict_positive_scores(
    bundle: RunBundle, matrix: Any, row_count: int, *, for_explanation: bool = False
) -> np.ndarray:
    try:
        probabilities = np.asarray(bundle.model.predict_proba(matrix))
    except AppError:
        raise
    except Exception:  # noqa: BLE001 - isolate fitted prediction errors
        subject = "the explanation row" if for_explanation else "the leads"
        raise SessionCorrupted(f"The saved model could not score {subject}.") from None

    if (
        probabilities.shape != (row_count, 2)
        or probabilities.dtype.kind != "f"
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(
            probabilities.sum(axis=1, dtype=np.float64),
            1.0,
            rtol=0,
            atol=PROBABILITY_SUM_TOLERANCE,
        )
    ):
        output = (
            "an invalid explanation score" if for_explanation else "invalid binary probabilities"
        )
        raise SessionCorrupted(f"The saved model returned {output}.")
    # The loader verifies fitted class order [0, 1].
    return probabilities[:, 1]


def calibrate_scores(bundle: RunBundle, scores: np.ndarray) -> np.ndarray:
    calibrated = bundle.metadata.score_type == "calibrated"
    if calibrated != (bundle.calibrator is not None):
        raise SessionCorrupted("This training run has inconsistent calibration artifacts.")
    if not calibrated:
        return scores
    try:
        result = np.asarray(apply_calibrator(scores, bundle.calibrator))
    except Exception:  # noqa: BLE001 - isolate fitted calibrator errors
        raise SessionCorrupted("The saved calibrator could not score the leads.") from None
    if (
        result.shape != scores.shape
        or result.dtype.kind != "f"
        or not np.isfinite(result).all()
        or (result < 0).any()
        or (result > 1).any()
    ):
        raise SessionCorrupted("The saved calibrator returned invalid probabilities.")
    return result
