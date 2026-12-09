"""New-lead scoring and ranking (A4, T-027).

Rules (AGENTS.md): transform only (never fit), reject bad input with a clear message,
deterministic ranking, uncalibrated scores are `relative_score`, never real probabilities.
Never promise that a lead will convert.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from app.core.errors import AppError, SessionCorrupted, ValidationFailed
from app.core.session_store import SessionStore
from app.explain.shap_explain import compute_grouped_shap, compute_tree_grouped_shap
from app.ml.calibration import apply_calibrator
from app.schemas.common import Finding, Severity
from app.schemas.workflow import RankedLead, ScoringResult
from app.scoring.loader import RunBundle, load_run, rebuild_split
from app.scoring.uploads import parse_new_leads, read_new_leads

logger = logging.getLogger(__name__)

MAX_MISSING_SHARE = 0.5  # [ASSUMPTION] move to thresholds.json (A6)
TOP_FACTOR_ROWS = 20  # [ASSUMPTION] SHAP only for the best-ranked leads (cost)
FACTORS_PER_LEAD = 3
PROBABILITY_SUM_TOLERANCE = 1e-7


def _finding(
    code: str, severity: Severity, title: str, message: str, column: str | None = None
) -> Finding:
    suffix = f"-{column}" if column else ""
    return Finding(
        id=f"scoring-{code.lower().replace('_', '-')}{suffix}",
        severity=severity,
        code=code,
        title=title,
        message=message,  # user-safe: never contains cell values
        column=column,
        details={"stage": "scoring"},
    )


def known_categories(pipeline) -> dict[str, set[str]]:
    """Categories seen in training per categorical input column, read from the fitted encoder.

    Relies on the temporary adapter layout (a step named "encoder"); returns {} if it differs.
    """
    out: dict[str, set[str]] = {}
    for _name, transformer, columns in getattr(pipeline, "transformers_", []):
        encoder = getattr(transformer, "named_steps", {}).get("encoder")
        if encoder is None or not hasattr(encoder, "categories_"):
            continue
        for column, categories in zip(columns, encoder.categories_, strict=True):
            out[column] = {str(c) for c in categories}
    return out


def _is_numeric_dtype(name: str) -> bool:
    dtype = pd.api.types.pandas_dtype(name)  # also understands "str", "category", "string"
    return pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)


def validate_scoring_frame(
    df: pd.DataFrame, bundle: RunBundle
) -> tuple[pd.DataFrame, list[Finding]]:
    """Check a new-leads frame against the run. Returns (model_input, findings) or raises."""
    meta = bundle.metadata
    if len(df) == 0:
        raise ValidationFailed("The new-leads file has no rows.")

    missing = [c for c in meta.input_columns if c not in df.columns]
    if missing:
        raise ValidationFailed("Required columns are missing: " + ", ".join(missing) + ".")

    findings: list[Finding] = []
    for column in (c for c in df.columns if c not in meta.input_columns):
        findings.append(
            _finding(
                "EXTRA_COLUMN",
                Severity.INFO,
                "Column not used",
                "This column is not used by the model and was ignored.",
                str(column),
            )
        )

    frame = df[meta.input_columns].copy()

    not_numeric: list[str] = []
    infinite: list[str] = []
    for column, dtype in meta.input_dtypes.items():
        if _is_numeric_dtype(dtype):
            converted = pd.to_numeric(frame[column], errors="coerce")
            if int(converted.isna().sum()) > int(frame[column].isna().sum()):
                not_numeric.append(column)
            if np.isinf(converted).any():
                infinite.append(column)
            frame[column] = converted
    if not_numeric:
        raise ValidationFailed("These columns must be numeric: " + ", ".join(not_numeric) + ".")
    if infinite:
        columns = ", ".join(infinite)
        raise ValidationFailed(f"These columns must contain finite numbers: {columns}.")

    for column, seen in known_categories(bundle.pipeline).items():
        if set(frame[column].dropna().astype(str)) - seen:
            findings.append(
                _finding(
                    "UNSEEN_CATEGORY",
                    Severity.WARNING,
                    "New category values",
                    "This column has values the model did not see in training. "
                    "Scores for those leads are less reliable.",
                    column,
                )
            )

    for column in frame.columns:
        if frame[column].isna().mean() > MAX_MISSING_SHARE:
            findings.append(
                _finding(
                    "HIGH_MISSING",
                    Severity.WARNING,
                    "Many missing values",
                    "Many values are missing in this column, so scores are less reliable.",
                    column,
                )
            )
    return frame, findings


@dataclass(frozen=True)
class ScoredFrame:
    scores: np.ndarray  # same order as the uploaded rows
    order: np.ndarray  # row positions, best first (deterministic)
    score_kind: Literal["calibrated_probability", "relative_score"]


def score_frame(frame: pd.DataFrame, bundle: RunBundle) -> ScoredFrame:
    """Rank the emitted scores, using input position for exact ties."""
    calibrated = bundle.metadata.score_type == "calibrated"
    if calibrated != (bundle.calibrator is not None):
        raise SessionCorrupted("This training run has inconsistent calibration artifacts.")
    try:
        matrix = bundle.pipeline.transform(frame)
    except AppError:
        raise
    except Exception:  # noqa: BLE001 - isolate the fitted pipeline's error details
        raise SessionCorrupted(
            "The saved preprocessing pipeline could not transform the leads."
        ) from None

    row_count = len(frame)
    if getattr(matrix, "shape", None) != (row_count, len(bundle.metadata.feature_names_out)):
        raise SessionCorrupted("The saved preprocessing pipeline returned an incompatible matrix.")

    try:
        probabilities = np.asarray(bundle.model.predict_proba(matrix))
    except AppError:
        raise
    except Exception:  # noqa: BLE001 - isolate the fitted model's error details
        raise SessionCorrupted("The saved model could not score the leads.") from None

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
        raise SessionCorrupted("The saved model returned invalid binary probabilities.")

    # The loader verifies that the fitted classes are ordered [0, 1].
    scores = probabilities[:, 1]
    if calibrated:
        try:
            scores = np.asarray(apply_calibrator(scores, bundle.calibrator))
        except Exception:  # noqa: BLE001 - isolate fitted calibrator errors
            raise SessionCorrupted("The saved calibrator could not score the leads.") from None
        if (
            scores.shape != (row_count,)
            or scores.dtype.kind != "f"
            or not np.isfinite(scores).all()
            or (scores < 0).any()
            or (scores > 1).any()
        ):
            raise SessionCorrupted("The saved calibrator returned invalid probabilities.")
    order = np.lexsort((np.arange(row_count), -scores))
    score_kind = "calibrated_probability" if calibrated else "relative_score"
    return ScoredFrame(scores=scores, order=order, score_kind=score_kind)


def _factor_labels(contributions: np.ndarray, columns: list[str]) -> list[str]:
    ranked = sorted(range(len(columns)), key=lambda i: (-abs(contributions[i]), columns[i]))
    return [
        f"{columns[i]}: {'raises' if contributions[i] > 0 else 'lowers'} score"
        for i in ranked[:FACTORS_PER_LEAD]
        if abs(contributions[i]) > 1e-9
    ]


def score_leads(
    store: SessionStore,
    session_id: str,
    new_leads: pd.DataFrame,
    *,
    run_id: str | None = None,
    factor_rows: int = TOP_FACTOR_ROWS,
) -> ScoringResult:
    """Score and rank a new-leads frame with the latest (or the given) training run."""
    bundle, record = load_run(store, session_id, run_id)
    config = store.load(session_id).config or {}
    personal = config.get("personal_data_columns", [])
    if not isinstance(personal, list) or not all(isinstance(column, str) for column in personal):
        raise SessionCorrupted("The session's saved personal-data settings are invalid.")
    if set(personal).intersection(bundle.metadata.input_columns):
        raise ValidationFailed(
            "The saved model uses a column now marked as personal data. "
            "Retrain with the current features before scoring."
        )
    frame, findings = validate_scoring_frame(new_leads, bundle)
    scored = score_frame(frame, bundle)

    factors: dict[int, list[str]] = {}
    factor_unavailability = None
    if factor_rows:
        top_positions = [int(p) for p in scored.order[:factor_rows]]
        rows = frame.iloc[top_positions]
        try:
            if bundle.metadata.model_type == "logistic_regression":
                split = rebuild_split(store, session_id, bundle, record)
                grouped = compute_grouped_shap(bundle, split.X_valid, rows)
            else:
                grouped = compute_tree_grouped_shap(bundle, rows)
            factors = {
                position: _factor_labels(values, grouped.columns)
                for position, values in zip(top_positions, grouped.values, strict=True)
            }
        except Exception:  # noqa: BLE001 - optional explanations must not discard a valid ranking
            logger.warning("Scoring top factors are unavailable.")
            factor_unavailability = "The ranking is shown without the top factors for each lead."

    if factor_unavailability is not None:
        findings.append(
            _finding(
                "TOP_FACTORS_UNAVAILABLE",
                Severity.INFO,
                "Top factors unavailable",
                factor_unavailability,
            )
        )

    leads = [
        RankedLead(
            rank=rank,
            row_index=int(position),
            score=float(scored.scores[position]),
            top_factors=factors.get(int(position), []),
        )
        for rank, position in enumerate(scored.order, start=1)
    ]
    return ScoringResult(
        session_id=session_id,
        model_name=bundle.metadata.model_type,
        model_version=f"{bundle.metadata.run_id} (v{record.model_version})",
        score_kind=scored.score_kind,
        scored_count=len(leads),
        leads=leads,
        warnings=findings,
    )


def score_uploaded_leads(store: SessionStore, session_id: str, upload_id: str) -> ScoringResult:
    """Score a validated, session-local CSV using the published run and default factors."""
    data = read_new_leads(store, session_id, upload_id)
    return score_leads(store, session_id, parse_new_leads(data))
