"""New-lead scoring and ranking (A4, T-027).

Rules (AGENTS.md): transform only (never fit), reject bad input with a clear message,
deterministic ranking, uncalibrated scores are `relative_score`, never real probabilities.
Never promise that a lead will convert.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import groupby
from typing import Literal

import numpy as np
import pandas as pd

from app.core.errors import ValidationFailed
from app.core.session_store import SessionStore
from app.data.preprocess import ModelPreprocessor
from app.data.preprocess_schema import PreprocessingDiagnostic
from app.explain.history import historical_validation
from app.explain.shap_explain import compute_grouped_shap, compute_tree_grouped_shap
from app.schemas.common import Finding, Severity
from app.schemas.workflow import RankedLead, ScoringResult
from app.scoring.inference import PROBABILITY_SUM_TOLERANCE as PROBABILITY_SUM_TOLERANCE
from app.scoring.inference import calibrate_scores, predict_positive_scores, transform_features
from app.scoring.loader import RunBundle, load_run, require_current_features
from app.scoring.uploads import parse_new_leads, read_new_leads

logger = logging.getLogger(__name__)

MAX_MISSING_SHARE = 0.5  # [ASSUMPTION] move to thresholds.json (A6)
TOP_FACTOR_ROWS = 20  # [ASSUMPTION] SHAP only for the best-ranked leads (cost)
FACTORS_PER_LEAD = 3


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


def _unseen_category_finding(column: str) -> Finding:
    return _finding(
        "UNSEEN_CATEGORY",
        Severity.WARNING,
        "New category values",
        "This column has values the model did not see in training. "
        "Scores for those leads are less reliable.",
        column,
    )


def _validate_legacy_scoring_features(frame: pd.DataFrame, bundle: RunBundle) -> list[Finding]:
    not_numeric: list[str] = []
    infinite: list[str] = []
    for column, dtype in bundle.metadata.input_dtypes.items():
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

    return [
        _unseen_category_finding(column)
        for column, seen in known_categories(bundle.pipeline).items()
        if set(frame[column].dropna().astype(str)) - seen
    ]


def validate_scoring_frame(
    df: pd.DataFrame, bundle: RunBundle
) -> tuple[pd.DataFrame, list[Finding]]:
    """Check a new-leads frame against the run. Returns (model_input, findings) or raises."""
    meta = bundle.metadata
    if len(df) == 0:
        raise ValidationFailed("The new-leads file has no rows.")
    if not df.columns.is_unique:
        raise ValidationFailed("The new-leads data must have unique column names.")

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

    if not isinstance(bundle.pipeline, ModelPreprocessor):
        findings.extend(_validate_legacy_scoring_features(frame, bundle))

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
    diagnostics: tuple[PreprocessingDiagnostic, ...] = ()


def _dense_score_representatives(matrix: np.ndarray) -> np.ndarray | None:
    """Map byte-identical numeric rows to their first input position without copying the matrix."""
    if len(matrix) < 2 or matrix.dtype.kind not in "biuf":
        return None

    hashes = np.fromiter((hash(row.tobytes()) for row in matrix), dtype=np.intp, count=len(matrix))
    by_hash = np.argsort(hashes, kind="stable")
    sorted_hashes = hashes[by_hash]
    matching = sorted_hashes[:-1] == sorted_hashes[1:]
    if not matching.any():
        return None

    candidates = np.zeros(len(matrix), dtype=bool)
    candidates[:-1] |= matching
    candidates[1:] |= matching
    representatives = np.arange(len(matrix))
    for _, positions in groupby(by_hash[candidates], key=hashes.__getitem__):
        first_positions: list[int] = []
        for position in positions:
            row_bytes = matrix[position].tobytes()
            for first in first_positions:
                if row_bytes == matrix[first].tobytes():
                    representatives[position] = first
                    break
            else:
                first_positions.append(position)
    return representatives


def score_frame(frame: pd.DataFrame, bundle: RunBundle) -> ScoredFrame:
    """Rank the emitted scores, using input position for exact ties."""
    calibrated = bundle.metadata.score_type == "calibrated"
    matrix, diagnostics = transform_features(bundle, frame)
    row_count = len(frame)
    raw_scores = predict_positive_scores(bundle, matrix, row_count)
    representatives = (
        _dense_score_representatives(matrix) if isinstance(matrix, np.ndarray) else None
    )
    # Keep prediction and calibration in the original batch shape. Either can round equal
    # inputs differently by position, so reuse the first row's validated output at each stage.
    if representatives is not None:
        raw_scores = raw_scores[representatives]
    scores = calibrate_scores(bundle, raw_scores)
    if calibrated and representatives is not None:
        scores = scores[representatives]
    order = np.lexsort((np.arange(row_count), -scores))
    score_kind = "calibrated_probability" if calibrated else "relative_score"
    return ScoredFrame(scores=scores, order=order, score_kind=score_kind, diagnostics=diagnostics)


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
    require_current_features(store, session_id, bundle, action="scoring")
    frame, findings = validate_scoring_frame(new_leads, bundle)
    scored = score_frame(frame, bundle)
    findings.extend(
        _unseen_category_finding(diagnostic.column)
        for diagnostic in scored.diagnostics
        if diagnostic.code == "UNSEEN_CATEGORY"
    )

    factors: dict[int, list[str]] = {}
    factor_unavailability = None
    if factor_rows and bundle.metadata.model_type == "tabpfn":
        factor_unavailability = "SHAP factors are unavailable for the TabPFN v2 model."
    elif factor_rows:
        top_positions = [int(p) for p in scored.order[:factor_rows]]
        rows = frame.iloc[top_positions]
        try:
            if bundle.metadata.model_type == "logistic_regression":
                background, _ = historical_validation(store, session_id, bundle, record)
                grouped = compute_grouped_shap(bundle, background, rows)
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
    version = (
        record.model_version
        if bundle.metadata.model_type == "tabpfn"
        else f"v{record.model_version}"
    )
    return ScoringResult(
        session_id=session_id,
        model_name=bundle.metadata.model_type,
        model_version=f"{bundle.metadata.run_id} ({version})",
        score_kind=scored.score_kind,
        scored_count=len(leads),
        leads=leads,
        warnings=findings,
    )


def score_uploaded_leads(store: SessionStore, session_id: str, upload_id: str) -> ScoringResult:
    """Score a validated, session-local CSV using the published run and default factors."""
    data = read_new_leads(store, session_id, upload_id)
    return score_leads(store, session_id, parse_new_leads(data))
