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
from app.data.preprocess import ModelPreprocessor
from app.explain.shap_explain import compute_grouped_shap
from app.ml.calibration import apply_calibrator
from app.schemas.common import Finding, Severity
from app.schemas.workflow import RankedLead, ScoringResult
from app.scoring.loader import RunBundle, load_run, load_validation_dataframe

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

    if isinstance(bundle.pipeline, ModelPreprocessor):
        _, diagnostics = bundle.pipeline.transform_with_diagnostics(frame)
        seen_unseen: set[str] = set()
        for diag in diagnostics:
            if diag.code == "UNSEEN_CATEGORY" and diag.column not in seen_unseen:
                seen_unseen.add(diag.column)
                findings.append(
                    _finding(
                        "UNSEEN_CATEGORY",
                        Severity.WARNING,
                        "New category values",
                        "This column has values the model did not see in training. "
                        "Scores for those leads are less reliable.",
                        diag.column,
                    )
                )
    else:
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
    """Score validated rows and rank descending, using input position for exact ties."""
    is_calibrated = bundle.metadata.score_type == "calibrated"
    if is_calibrated and bundle.calibrator is None:
        raise SessionCorrupted("This calibrated run is missing its calibrator.")
    if not is_calibrated and bundle.calibrator is not None:
        raise SessionCorrupted("This relative-score run has an unexpected calibrator.")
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
    raw_scores = probabilities[:, 1]
    if is_calibrated:
        try:
            scores = apply_calibrator(raw_scores, bundle.calibrator)
        except Exception:  # noqa: BLE001 - isolate calibrator inference errors
            raise SessionCorrupted("The saved calibrator could not calibrate the scores.") from None
        score_kind: Literal["calibrated_probability", "relative_score"] = "calibrated_probability"
    else:
        scores = raw_scores
        score_kind = "relative_score"
    order = np.lexsort((np.arange(row_count), -scores))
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
    frame, findings = validate_scoring_frame(new_leads, bundle)
    scored = score_frame(frame, bundle)

    factors: dict[int, list[str]] = {}
    top_positions = [int(p) for p in scored.order[:factor_rows]]
    try:
        val_features = load_validation_dataframe(store, session_id, bundle, record)
        grouped = compute_grouped_shap(bundle, val_features, frame.iloc[top_positions])
        for row, position in enumerate(top_positions):
            factors[position] = _factor_labels(grouped.values[row], grouped.columns)
    except Exception:  # noqa: BLE001 - optional explanations must not discard a valid ranking
        logger.warning("Scoring top factors are unavailable.")
        findings.append(
            _finding(
                "TOP_FACTORS_UNAVAILABLE",
                Severity.INFO,
                "Top factors unavailable",
                "The ranking is shown without the top factors for each lead.",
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
    result = ScoringResult(
        session_id=session_id,
        model_name=bundle.metadata.model_type,
        model_version=f"{bundle.metadata.run_id} (v{record.model_version})",
        score_kind=scored.score_kind,
        scored_count=len(leads),
        leads=leads,
        warnings=findings,
    )
    _save_scoring_summary(store, session_id, result)
    return result


SCORING_SUMMARY_FILENAME = "scoring_summary.json"


def _save_scoring_summary(store: SessionStore, session_id: str, result: ScoringResult) -> None:
    """Persist an aggregate, PII-free summary of the latest scoring run for export."""
    from datetime import UTC, datetime

    from app.core.session_store import atomic_write_json
    from app.schemas.workflow import ScoringSummary

    summary = ScoringSummary(
        model_name=result.model_name,
        model_version=result.model_version,
        score_kind=result.score_kind,
        scored_count=result.scored_count,
        warning_count=sum(1 for w in result.warnings if w.severity == Severity.WARNING),
        top_score=result.leads[0].score if result.leads else None,
        scored_at=datetime.now(UTC),
    )
    try:
        path = store.resolve_in_session(session_id, SCORING_SUMMARY_FILENAME)
        atomic_write_json(path, summary.model_dump(mode="json"))
    except Exception:  # noqa: BLE001 - optional export summary must not fail scoring
        logger.warning("Could not persist latest scoring summary.")
