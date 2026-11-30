"""Leakage detection (A1, T-013, FR-005, AC-005).

Flags columns that may not be known at the declared prediction moment. One WARNING per
column, for the strongest reason found:
1. the column alone predicts the target almost perfectly (ROC-AUC at or above
   `leakage_single_feature_auc`);
2. its name suggests it is filled in after the outcome (stage, won/lost, closed date,
   opportunity fields, or the target's own name);
3. it records contact activity (e.g. call `duration`) while the prediction moment is
   "before contacting".

Pure functions: `df` is never modified. Findings carry no cell values. Leakage is a suspicion,
not a proof, so the user decides (WARNING, acknowledged under FR-007).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from app.config.thresholds import Thresholds, get_thresholds
from app.data import finding_codes as codes
from app.data.quality import classify_column, make_finding, name_tokens, sort_findings
from app.schemas.common import Finding, Severity

# Name words that usually describe what happened after the lead was won or lost.
POST_OUTCOME_TOKENS = frozenset(
    {
        "stage",
        "status",
        "won",
        "lost",
        "closed",
        "close",
        "outcome",
        "result",
        "opportunity",
        "opp",
        "deal",
        "contract",
        "signed",
        "churn",
        "churned",
        "revenue",
        "acv",
        "invoice",
        "invoiced",
        "payment",
        "paid",
        "renewal",
    }
)

# Name words for activity that only exists once the sales team has contacted the lead.
CONTACT_ACTIVITY_TOKENS = frozenset(
    {
        "duration",
        "call",
        "calls",
        "called",
        "contact",
        "contacts",
        "contacted",
        "meeting",
        "meetings",
        "demo",
        "demos",
    }
)

# Words in the prediction moment that mean "before the first contact".
_CONTACT_WORDS = ("contact", "call", "meeting", "demo", "touch", "outreach", "reach out", "speak")


def is_before_contact(prediction_moment: str) -> bool:
    """True if the prediction moment says the prediction is made before contacting the lead."""
    text = prediction_moment.casefold()
    return "before" in text and any(word in text for word in _CONTACT_WORDS)


def single_feature_auc(
    feature: pd.Series, target: pd.Series, thresholds: Thresholds
) -> float | None:
    """How well one column alone separates the two classes (0.5 = not at all, 1 = perfectly).

    `target` must hold 0/1. Returns None when the column cannot be scored: constant, text
    with too many distinct values, or only one class among its rows.
    """
    kind = classify_column(feature)
    if kind == "numeric":
        values = feature.astype(float)
        mask = values.notna() & np.isfinite(values.fillna(0))
        score, y = values[mask], target[mask]
    elif kind in ("boolean", "categorical"):
        n_unique = feature.nunique(dropna=True)
        if n_unique > thresholds.high_cardinality_max_unique or (
            n_unique / len(feature) > thresholds.high_cardinality_unique_ratio
        ):
            return None
        groups = feature.astype(object).where(feature.notna(), "\x00missing")
        # In-sample conversion rate per value; a leaky column has rates of 0 or 1.
        score, y = target.groupby(groups).transform("mean"), target
    else:
        return None
    if y.nunique() < 2:
        return None
    auc = float(roc_auc_score(y, score))
    return max(auc, 1 - auc)


def _reason(
    column: str,
    auc: float | None,
    target_tokens: set[str],
    before_contact: bool,
    t: Thresholds,
) -> Finding | None:
    tokens = name_tokens(column)
    if auc is not None and auc >= t.leakage_single_feature_auc:
        return make_finding(
            codes.LEAKAGE_STRONG_PREDICTOR,
            Severity.WARNING,
            "Suspiciously perfect predictor",
            "This column alone predicts the outcome almost perfectly. That usually means it was "
            "filled in after the outcome was known. Leave it out unless you are sure it is known "
            "at the prediction moment.",
            column,
            threshold=t.leakage_single_feature_auc,
        )
    if tokens & POST_OUTCOME_TOKENS or (target_tokens and target_tokens <= tokens):
        return make_finding(
            codes.LEAKAGE_POST_OUTCOME_NAME,
            Severity.WARNING,
            "May be known only after the outcome",
            "The name of this column suggests it is updated after a lead is won or lost. Check "
            "that it is known at the prediction moment.",
            column,
        )
    if before_contact and tokens & CONTACT_ACTIVITY_TOKENS:
        return make_finding(
            codes.LEAKAGE_AFTER_PREDICTION_MOMENT,
            Severity.WARNING,
            "Not known before contact",
            "This column describes contact with the lead, but the prediction is made before "
            "contacting. Leave it out of the model.",
            column,
        )
    return None


def detect_leakage(
    df: pd.DataFrame,
    target_column: str,
    prediction_moment: str,
    thresholds: Thresholds | None = None,
    features: list[str] | None = None,
) -> list[Finding]:
    """WARNING findings for suspected leakage columns.

    `features`: only check these columns (the confirmed features); None checks every column
    except the target.
    """
    t = thresholds or get_thresholds()
    if target_column not in df.columns:
        return []  # reported as TARGET_NOT_FOUND by the quality report
    columns = [c for c in (features if features is not None else df.columns) if c in df.columns]
    columns = [str(c) for c in columns if c != target_column]

    target = df[target_column]
    labelled = target.notna()
    classes = sorted(target[labelled].astype(str).unique())
    binary = len(classes) == 2
    y = (target[labelled].astype(str) == classes[-1]).astype(int) if binary else None

    target_tokens = name_tokens(target_column)
    before_contact = is_before_contact(prediction_moment)
    findings: list[Finding] = []
    for column in columns:
        auc = single_feature_auc(df.loc[labelled, column], y, t) if binary else None
        finding = _reason(column, auc, target_tokens, before_contact, t)
        if finding is not None:
            findings.append(finding)
    return sort_findings(findings)
