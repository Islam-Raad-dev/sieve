"""Shared inference checks for the fitted binary model and its saved calibrator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import issparse, sparray, spmatrix

from app.core.errors import AppError, SessionCorrupted
from app.data.preprocess import ModelPreprocessor
from app.data.preprocess_schema import PreprocessingDiagnostic
from app.ml.calibration import apply_calibrator
from app.scoring.loader import RunBundle
from app.scoring.preprocessing import validate_a2_preprocessor

PROBABILITY_SUM_TOLERANCE = 1e-7


def transform_features(
    bundle: RunBundle, frame: pd.DataFrame, *, for_explanation: bool = False
) -> tuple[np.ndarray | pd.DataFrame | sparray | spmatrix, tuple[PreprocessingDiagnostic, ...]]:
    """Transform once using the fitted policy and validate the representation for inference."""
    pipeline = bundle.pipeline
    description = (
        validate_a2_preprocessor(pipeline, bundle.metadata)
        if isinstance(pipeline, ModelPreprocessor)
        else None
    )
    diagnostics = ()
    try:
        if description is None:
            matrix = pipeline.transform(frame)
        else:
            matrix, diagnostics = pipeline.transform_with_diagnostics(frame)
    except AppError:
        raise
    except Exception:  # noqa: BLE001 - isolate fitted preprocessing error details
        if for_explanation:
            raise SessionCorrupted(
                "The saved pipeline could not prepare explanation rows."
            ) from None
        raise SessionCorrupted(
            "The saved preprocessing pipeline could not transform the leads."
        ) from None

    output = "an incompatible explanation matrix" if for_explanation else "an incompatible matrix"
    error = f"The saved preprocessing pipeline returned {output}."
    if getattr(matrix, "shape", None) != (len(frame), len(bundle.metadata.feature_names_out)):
        raise SessionCorrupted(error)
    if description is None:
        if not isinstance(matrix, np.ndarray) and not issparse(matrix):
            raise SessionCorrupted(error)
    elif description.output_representation == "pandas_dataframe":
        if (
            not isinstance(matrix, pd.DataFrame)
            or tuple(matrix.columns) != description.feature_names_out
            or not matrix.index.equals(frame.index)
            or tuple(
                i for i, dtype in enumerate(matrix.dtypes) if isinstance(dtype, pd.CategoricalDtype)
            )
            != description.categorical_indices
            or any(
                dtype != np.dtype("float64") or np.isinf(matrix.iloc[:, i]).any()
                for i, dtype in enumerate(matrix.dtypes)
                if i not in description.categorical_indices
            )
        ):
            raise SessionCorrupted(error)
    elif (
        not isinstance(matrix, np.ndarray)
        or matrix.dtype != np.dtype("float64")
        or not np.isfinite(matrix).all()
    ):
        raise SessionCorrupted(error)
    return matrix, diagnostics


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
