"""Shared probability calibration module for all A3 models (T-022, D5).

Design & consumer contract (A3 <-> A4):
- Calibrators are fitted STRICTLY on the held-out calibration split (`raw_cal_scores`, `y_cal`)
  and evaluated/selected STRICTLY on the disjoint selection split (`raw_sel_scores`, `y_sel`).
- Candidates:
  - `uncalibrated`: validated raw class-1 scores in [0, 1] (identity baseline).
  - `platt`: 1D logistic regression on clipped log-odds (`logit(clip(p, 1e-6, 1 - 1e-6))`),
    preserving positive rank ordering (`slope > 0`).
  - `isotonic`: `IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip", increasing=True)`,
    fitted ONLY when `len(y_cal) >= isotonic_min_rows` (default 1000 from `thresholds.json`).
- Method selection picks the evaluated calibrator with the strictly lowest Brier score on the
  selection set (tie-break: `platt` before `isotonic`). If no calibrator beats `uncalibrated`,
  the run stays `score_type = "relative"`, no `calibrator.joblib` is saved, and an explicit
  limitation note is recorded.
- Consumer contract for `<session>/runs/<run_id>/calibrator.joblib` (A4 scoring, Q5):
  Use `load_calibrator(store, session_id, run_id)` from `app.ml.storage` to load and verify a
  persisted `ProbabilityCalibrator` (path safety inside session root, object type,
  `schema_version == 1`, `method == metadata.calibration_method`, and
  `run_id == run_dir.name == metadata.run_id`). Pass the base model's raw positive-class scores
  `raw = model.predict_proba(X_transformed)[:, -1]` to:
  - `calibrator.calibrate(raw)` -> 1D float64 array of calibrated probabilities in [0, 1]
  - `calibrator.predict_proba(raw)` -> 2D (n, 2) float64 array `[1 - p, p]` (positive class last)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from app.schemas.workflow import (
    CalibrationCandidateMetrics,
    CalibrationCurveBin,
    CalibrationMethod,
    CalibrationReport,
)

CALIBRATOR_SCHEMA_VERSION = 1
DEFAULT_CALIBRATION_BINS = 10
SCORE_TOLERANCE = 1e-9
_LOGIT_EPS = 1e-6
_LOG_LOSS_EPS = 1e-15
_CANDIDATE_TIE_ORDER: dict[CalibrationMethod, int] = {
    "uncalibrated": 0,
    "platt": 1,
    "isotonic": 2,
}

UNCALIBRATED_FALLBACK_LIMITATION = (
    "Calibration did not improve Brier score on the selection set; "
    "scores remain relative rankings, not calibrated conversion probabilities."
)


def validate_binary_labels(y_true: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Validate 1D binary labels {0, 1} before casting to int64.

    Accepts booleans, integer values in {0, 1}, and finite floats equal to 0.0 or 1.0.
    Rejects fractional values, values outside {0, 1}, NaN/inf, and non-numeric values.
    """
    try:
        raw = np.asarray(y_true)
    except ValueError as exc:
        raise ValueError("y_true must be a non-empty 1D sequence of binary labels {0, 1}.") from exc

    if raw.ndim != 1 or len(raw) == 0:
        raise ValueError("y_true must be a non-empty 1D sequence of binary labels {0, 1}.")

    if raw.dtype == np.bool_:
        return raw.astype(np.int64)

    if np.issubdtype(raw.dtype, np.integer):
        if not np.all((raw == 0) | (raw == 1)):
            raise ValueError(
                "y_true must contain only binary labels {0, 1}; "
                "values outside {0, 1} are not allowed."
            )
        return raw.astype(np.int64)

    if np.issubdtype(raw.dtype, np.floating):
        if not np.all(np.isfinite(raw)):
            raise ValueError("y_true must contain only finite binary labels {0, 1}.")
        if not np.all((raw == 0.0) | (raw == 1.0)):
            raise ValueError(
                "y_true must contain only binary labels {0, 1}; "
                "fractional or out-of-range labels are not allowed."
            )
        return raw.astype(np.int64)

    if raw.dtype == object:
        parsed: list[int] = []
        for item in raw.tolist():
            if isinstance(item, (bool, np.bool_)):
                parsed.append(int(item))
            elif isinstance(item, (int, np.integer)):
                if item not in (0, 1):
                    raise ValueError(
                        "y_true must contain only binary labels {0, 1}; "
                        "values outside {0, 1} are not allowed."
                    )
                parsed.append(int(item))
            elif isinstance(item, (float, np.floating)):
                if not np.isfinite(item) or (item != 0.0 and item != 1.0):
                    raise ValueError(
                        "y_true must contain only finite binary labels {0, 1}; "
                        "fractional or out-of-range labels are not allowed."
                    )
                parsed.append(int(item))
            else:
                raise ValueError(
                    "y_true must contain only binary labels {0, 1} "
                    "(bool or exact 0/1 numeric values)."
                )
        return np.asarray(parsed, dtype=np.int64)

    raise ValueError(
        "y_true must contain only binary labels {0, 1} (bool or exact 0/1 numeric values)."
    )


def validate_probability_scores(
    y_score: Sequence[Any] | np.ndarray,
    *,
    allow_empty: bool = False,
    name: str = "y_score",
) -> np.ndarray:
    """Validate 1D finite probability scores in [0, 1] within SCORE_TOLERANCE.

    Values within [-SCORE_TOLERANCE, 1 + SCORE_TOLERANCE] are clipped to [0, 1]
    to absorb floating-point rounding only; anything further outside [0, 1], NaN,
    or +/-inf raises ValueError.
    """
    try:
        raw = np.asarray(y_score)
    except ValueError as exc:
        raise ValueError(f"{name} must be a 1D sequence of finite scores in [0, 1].") from exc

    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real finite scores in [0, 1].")

    try:
        scores = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numeric scores in [0, 1].") from exc

    if scores.ndim != 1:
        raise ValueError(f"{name} must be a 1D sequence of finite scores in [0, 1].")
    if len(scores) == 0:
        if allow_empty:
            return np.empty((0,), dtype=np.float64)
        raise ValueError(f"{name} must be a non-empty 1D sequence of finite scores in [0, 1].")
    if not np.all(np.isfinite(scores)):
        raise ValueError(f"{name} must contain only finite numbers.")
    if np.any(scores < -SCORE_TOLERANCE) or np.any(scores > 1.0 + SCORE_TOLERANCE):
        raise ValueError(f"{name} must be within [0, 1] (tolerance {SCORE_TOLERANCE:g}).")
    return np.clip(scores, 0.0, 1.0).astype(np.float64)


def _validate_binary_inputs(
    y_true: Sequence[Any] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y = validate_binary_labels(y_true)
    scores = validate_probability_scores(y_score, allow_empty=False, name="y_score")
    if len(y) != len(scores):
        raise ValueError("y_true and y_score must be non-empty 1D sequences of equal length.")
    return y, scores


def _safe_logits(scores: np.ndarray, eps: float = _LOGIT_EPS) -> np.ndarray:
    clipped = np.clip(scores, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def compute_log_loss(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
) -> float:
    """Compute deterministic binary log loss with safe probability clipping."""
    y, scores = _validate_binary_inputs(y_true, y_score)
    clipped = np.clip(scores, _LOG_LOSS_EPS, 1.0 - _LOG_LOSS_EPS)
    return float(log_loss(y, clipped, labels=[0, 1]))


def compute_calibration_curve(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    *,
    n_bins: int = DEFAULT_CALIBRATION_BINS,
) -> list[CalibrationCurveBin]:
    """Compute a deterministic fixed-bin calibration curve on uniform [0, 1] bins."""
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    y, scores = _validate_binary_inputs(y_true, y_score)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    bins: list[CalibrationCurveBin] = []
    for idx in range(n_bins):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        if idx == n_bins - 1:
            mask = (scores >= lo) & (scores <= hi)
        else:
            mask = (scores >= lo) & (scores < hi)
        count = int(np.sum(mask))
        mean_pred = float(np.mean(scores[mask])) if count > 0 else None
        obs_rate = float(np.mean(y[mask])) if count > 0 else None
        bins.append(
            CalibrationCurveBin(
                bin_index=idx,
                bin_lower=round(lo, 6),
                bin_upper=round(hi, 6),
                count=count,
                mean_predicted=mean_pred,
                observed_rate=obs_rate,
            )
        )
    return bins


class ProbabilityCalibrator:
    """Serializable post-hoc binary probability calibrator saved as `calibrator.joblib`."""

    def __init__(
        self,
        *,
        method: Literal["platt", "isotonic"],
        estimator: Any,
        eps: float = _LOGIT_EPS,
        schema_version: int = CALIBRATOR_SCHEMA_VERSION,
        run_id: str | None = None,
    ) -> None:
        if method not in ("platt", "isotonic"):
            raise ValueError("ProbabilityCalibrator method must be 'platt' or 'isotonic'.")
        if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
            raise ValueError(
                "ProbabilityCalibrator run_id must be a non-empty string when provided."
            )
        self.schema_version = int(schema_version)
        self.method: Literal["platt", "isotonic"] = method
        self.estimator = estimator
        self.eps = float(eps)
        self.run_id: str | None = run_id

    def calibrate(self, raw_scores: Sequence[float] | np.ndarray) -> np.ndarray:
        """Map 1D raw class-1 scores in [0, 1] to 1D calibrated probabilities in [0, 1]."""
        scores = validate_probability_scores(raw_scores, allow_empty=True, name="raw_scores")
        if len(scores) == 0:
            return scores

        if self.method == "platt":
            logits = _safe_logits(scores, eps=self.eps)
            calibrated = np.asarray(self.estimator.predict_proba(logits)[:, -1], dtype=np.float64)
        else:
            calibrated = np.asarray(self.estimator.predict(scores), dtype=np.float64)

        return validate_probability_scores(calibrated, allow_empty=True, name="calibrated_scores")

    def predict_proba(self, raw_scores: Sequence[float] | np.ndarray) -> np.ndarray:
        """Return 2D (n, 2) calibrated probabilities `[1 - p, p]` with positive class last."""
        pos = self.calibrate(raw_scores)
        return np.column_stack([1.0 - pos, pos]).astype(np.float64)


def apply_calibrator(
    raw_scores: Sequence[float] | np.ndarray,
    calibrator: ProbabilityCalibrator | None,
) -> np.ndarray:
    """Apply `calibrator` when present; otherwise return validated raw scores in [0, 1]."""
    if calibrator is not None:
        return calibrator.calibrate(raw_scores)
    return validate_probability_scores(raw_scores, allow_empty=True, name="raw_scores")


@dataclass(frozen=True)
class CalibrationOutcome:
    """Result of fitting calibrators on `cal` and selecting the best method on `sel`."""

    calibrator: ProbabilityCalibrator | None
    score_type: Literal["relative", "calibrated"]
    selected_method: CalibrationMethod
    selection_scores: np.ndarray
    report: CalibrationReport
    limitation_note: str | None


def _fit_platt_calibrator(
    raw_cal: Sequence[float] | np.ndarray,
    y_cal: Sequence[Any] | np.ndarray,
    *,
    seed: int,
    run_id: str | None = None,
) -> tuple[ProbabilityCalibrator | None, str | None]:
    y_arr, scores_arr = _validate_binary_inputs(y_cal, raw_cal)
    if len(np.unique(y_arr)) < 2:
        return None, "Calibration set must contain both classes to fit Platt scaling."
    logits_cal = _safe_logits(scores_arr, eps=_LOGIT_EPS)
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=seed)
    lr.fit(logits_cal, y_arr)
    classes = [int(c) for c in lr.classes_]
    if classes != [0, 1] or float(lr.coef_[0, 0]) <= 0.0:
        return (
            None,
            "Platt scaling produced a non-positive slope on the calibration set and was skipped "
            "to preserve lead ranking order.",
        )
    return ProbabilityCalibrator(method="platt", estimator=lr, eps=_LOGIT_EPS, run_id=run_id), None


def _fit_isotonic_calibrator(
    raw_cal: Sequence[float] | np.ndarray,
    y_cal: Sequence[Any] | np.ndarray,
    *,
    run_id: str | None = None,
) -> tuple[ProbabilityCalibrator | None, str | None]:
    y_arr, scores_arr = _validate_binary_inputs(y_cal, raw_cal)
    if len(np.unique(y_arr)) < 2:
        return None, "Calibration set must contain both classes to fit isotonic regression."
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip", increasing=True)
    iso.fit(scores_arr, y_arr)
    return (
        ProbabilityCalibrator(method="isotonic", estimator=iso, eps=_LOGIT_EPS, run_id=run_id),
        None,
    )


def _evaluate_candidate(
    method: CalibrationMethod,
    y_sel: np.ndarray,
    sel_scores: np.ndarray,
    *,
    n_bins: int,
) -> CalibrationCandidateMetrics:
    y_arr, scores_arr = _validate_binary_inputs(y_sel, sel_scores)
    return CalibrationCandidateMetrics(
        method=method,
        status="evaluated",
        reason=None,
        brier=float(brier_score_loss(y_arr, scores_arr)),
        log_loss=compute_log_loss(y_arr, scores_arr),
        selected=False,
        curve=compute_calibration_curve(y_arr, scores_arr, n_bins=n_bins),
    )


def fit_and_select_calibrator(
    raw_cal_scores: Sequence[float] | np.ndarray,
    y_cal: Sequence[int] | np.ndarray,
    raw_sel_scores: Sequence[float] | np.ndarray,
    y_sel: Sequence[int] | np.ndarray,
    *,
    isotonic_min_rows: int = 1000,
    n_bins: int = DEFAULT_CALIBRATION_BINS,
    seed: int = 42,
    run_id: str | None = None,
) -> CalibrationOutcome:
    """Fit calibration candidates on calibration split only; select lowest Brier on selection split.

    Never reads selection labels or selection scores while fitting calibrators.
    """
    if isotonic_min_rows < 2:
        raise ValueError("isotonic_min_rows must be at least 2.")

    y_cal_arr, raw_cal_arr = _validate_binary_inputs(y_cal, raw_cal_scores)
    y_sel_arr, raw_sel_arr = _validate_binary_inputs(y_sel, raw_sel_scores)

    warnings: list[str] = []
    fitted_calibrators: dict[CalibrationMethod, ProbabilityCalibrator] = {}
    candidate_scores: dict[CalibrationMethod, np.ndarray] = {}
    candidates: list[CalibrationCandidateMetrics] = []

    # 1. Uncalibrated baseline evaluated on selection split
    uncal_scores = raw_sel_arr
    uncal_metrics = _evaluate_candidate("uncalibrated", y_sel_arr, uncal_scores, n_bins=n_bins)
    candidate_scores["uncalibrated"] = uncal_scores
    candidates.append(uncal_metrics)

    # 2. Platt scaling (always attempted; fitted strictly on cal split)
    platt_cal, platt_skip = _fit_platt_calibrator(raw_cal_arr, y_cal_arr, seed=seed, run_id=run_id)
    if platt_cal is not None:
        platt_scores = platt_cal.calibrate(raw_sel_arr)
        fitted_calibrators["platt"] = platt_cal
        candidate_scores["platt"] = platt_scores
        candidates.append(_evaluate_candidate("platt", y_sel_arr, platt_scores, n_bins=n_bins))
    else:
        candidates.append(
            CalibrationCandidateMetrics(
                method="platt",
                status="skipped",
                reason=platt_skip,
            )
        )

    # 3. Isotonic regression (fitted strictly on cal split ONLY when n_cal >= isotonic_min_rows)
    if len(y_cal_arr) < isotonic_min_rows:
        warnings.append(
            f"Calibration set has {len(y_cal_arr)} rows (fewer than {isotonic_min_rows}); "
            "isotonic calibration was skipped and only Platt scaling was evaluated."
        )
        candidates.append(
            CalibrationCandidateMetrics(
                method="isotonic",
                status="skipped",
                reason=(
                    f"Calibration set has {len(y_cal_arr)} rows; isotonic calibration requires "
                    f"at least {isotonic_min_rows} rows."
                ),
            )
        )
    else:
        iso_cal, iso_skip = _fit_isotonic_calibrator(raw_cal_arr, y_cal_arr, run_id=run_id)
        if iso_cal is not None:
            iso_scores = iso_cal.calibrate(raw_sel_arr)
            fitted_calibrators["isotonic"] = iso_cal
            candidate_scores["isotonic"] = iso_scores
            candidates.append(_evaluate_candidate("isotonic", y_sel_arr, iso_scores, n_bins=n_bins))
        else:
            candidates.append(
                CalibrationCandidateMetrics(
                    method="isotonic",
                    status="skipped",
                    reason=iso_skip,
                )
            )

    # 4. Choose lowest selection-set Brier; require strict improvement over uncalibrated
    assert uncal_metrics.brier is not None
    best_method: CalibrationMethod = "uncalibrated"
    best_brier = uncal_metrics.brier
    for cand in candidates:
        if cand.method == "uncalibrated" or cand.status != "evaluated" or cand.brier is None:
            continue
        if cand.brier < best_brier or (
            cand.brier == best_brier
            and best_method != "uncalibrated"
            and _CANDIDATE_TIE_ORDER[cand.method] < _CANDIDATE_TIE_ORDER[best_method]
        ):
            best_brier = cand.brier
            best_method = cand.method

    marked_candidates = [
        cand.model_copy(update={"selected": cand.method == best_method}) for cand in candidates
    ]
    selected_entry = next(c for c in marked_candidates if c.selected)

    if best_method == "uncalibrated":
        score_type: Literal["relative", "calibrated"] = "relative"
        chosen_calibrator = None
        limitation_note: str | None = UNCALIBRATED_FALLBACK_LIMITATION
    else:
        score_type = "calibrated"
        chosen_calibrator = fitted_calibrators[best_method]
        limitation_note = None

    report = CalibrationReport(
        selected_method=best_method,
        score_type=score_type,
        calibration_set_size=int(len(y_cal_arr)),
        selection_set_size=int(len(y_sel_arr)),
        isotonic_min_rows=int(isotonic_min_rows),
        n_bins=int(n_bins),
        brier=selected_entry.brier,
        log_loss=selected_entry.log_loss,
        candidates=marked_candidates,
        curve=selected_entry.curve,
        plot=None,
        warnings=warnings,
    )
    return CalibrationOutcome(
        calibrator=chosen_calibrator,
        score_type=score_type,
        selected_method=best_method,
        selection_scores=candidate_scores[best_method],
        report=report,
        limitation_note=limitation_note,
    )


def _curve_xy(bins: Sequence[CalibrationCurveBin]) -> tuple[list[float], list[float], list[int]]:
    xs: list[float] = []
    ys: list[float] = []
    counts: list[int] = []
    for b in bins:
        if b.count > 0 and b.mean_predicted is not None and b.observed_rate is not None:
            xs.append(b.mean_predicted)
            ys.append(b.observed_rate)
            counts.append(b.count)
    return xs, ys, counts


def build_calibration_plot(
    report: CalibrationReport,
    *,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Build deterministic Plotly JSON for the reliability curve (rendered directly by UI)."""
    traces: list[dict[str, Any]] = [
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Perfect calibration",
            "x": [0.0, 1.0],
            "y": [0.0, 1.0],
            "line": {"dash": "dash", "color": "#64748b"},
        }
    ]

    by_method = {c.method: c for c in report.candidates}
    uncal = by_method.get("uncalibrated")
    if uncal is not None and uncal.status == "evaluated":
        ux, uy, ucounts = _curve_xy(uncal.curve)
        brier_label = f" (Brier {uncal.brier:.3f})" if uncal.brier is not None else ""
        traces.append(
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": f"Uncalibrated{brier_label}",
                "x": ux,
                "y": uy,
                "customdata": ucounts,
                "hovertemplate": (
                    "Predicted: %{x:.3f}<br>Observed: %{y:.3f}<br>Leads in bin: %{customdata}"
                    "<extra></extra>"
                ),
            }
        )

    if report.selected_method != "uncalibrated":
        sel = by_method.get(report.selected_method)
        if sel is not None and sel.status == "evaluated":
            sx, sy, scounts = _curve_xy(sel.curve)
            brier_label = f" (Brier {sel.brier:.3f})" if sel.brier is not None else ""
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines+markers",
                    "name": f"Selected: {report.selected_method}{brier_label}",
                    "x": sx,
                    "y": sy,
                    "customdata": scounts,
                    "hovertemplate": (
                        "Predicted: %{x:.3f}<br>Observed: %{y:.3f}<br>Leads in bin: %{customdata}"
                        "<extra></extra>"
                    ),
                }
            )

    title_prefix = f"{model_name}: " if model_name else ""
    return {
        "data": traces,
        "layout": {
            "title": {"text": f"{title_prefix}Calibration curve (selection split)"},
            "xaxis": {
                "title": {"text": "Mean predicted conversion score"},
                "range": [0.0, 1.0],
            },
            "yaxis": {
                "title": {"text": "Observed conversion rate"},
                "range": [0.0, 1.0],
            },
            "legend": {"orientation": "h", "y": -0.22},
            "margin": {"l": 60, "r": 20, "t": 45, "b": 70},
        },
    }


def attach_calibration_plot(
    report: CalibrationReport,
    *,
    model_name: str | None = None,
) -> CalibrationReport:
    """Return a copy of `CalibrationReport` with deterministic Plotly JSON populated."""
    return report.model_copy(update={"plot": build_calibration_plot(report, model_name=model_name)})
