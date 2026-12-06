"""Leakage detection (A1, T-013, FR-005, AC-005).

Flags columns that may not be known at the declared prediction moment. Recall comes first: a
missed leaky column makes a model look good and fail in real use, while a wrongly flagged
column only costs the user a review. So every rule adds flags, no rule removes one, and each
flagged column gets a risk level from the strongest evidence found:

- high (WARNING): the column alone predicts the outcome almost perfectly
  (`leakage_single_feature_auc`); whether it is filled in predicts the outcome strongly
  (`leakage_fill_pattern_high_auc`); its name is the outcome's or says won, lost, closed, the
  lead or deal status or stage; or it records contact activity (call `duration`, meetings)
  while the prediction is made before contacting.
- medium (WARNING): an unusually strong single predictor (`leakage_unusual_auc`); a weaker fill
  pattern (`leakage_fill_pattern_auc`); names that point to a customer or deal (tier, contract,
  purchase, onboarding, revenue), update or last-activity times; follow-up, touch or reply
  counts, or a numeric `campaign` count, before contacting.
- low (INFO, listed for review): names that only might mean leakage, such as `employment_status`
  or company revenue bands, or contact, demo-request and month or weekday columns before
  contacting.

Pure functions: `df` is never modified. Findings carry no cell values. Leakage is a suspicion,
not a proof, so the user decides (WARNING, acknowledged under FR-007).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from app.config.thresholds import Thresholds, get_thresholds
from app.data import finding_codes as codes
from app.data.quality import classify_column, make_finding, name_tokens, sort_findings
from app.schemas.common import Finding, Severity

Risk = Literal["high", "medium", "low"]
_LEVEL: dict[Risk, int] = {"high": 3, "medium": 2, "low": 1}

# Name words, matched against whole words of the column name. Every word that flagged a column
# before the risk levels were added still flags it (at least as low risk).
OUTCOME_TOKENS = frozenset(
    {
        "won",
        "lost",
        "closed",
        "close",
        "outcome",
        "result",
        "signed",
        "churn",
        "churned",
        "invoice",
        "invoiced",
        "payment",
        "paid",
        "renewal",
        "refund",
        "cancelled",
        "canceled",
    }
)
STATUS_TOKENS = frozenset({"status", "stage"})
# A status or stage is the lead's own when every other word says so (`deal_stage`, `LeadStatus`).
STATUS_OWNER_TOKENS = frozenset(
    {"lead", "deal", "opportunity", "opp", "sales", "pipeline", "crm", "current"}
)
CUSTOMER_TOKENS = frozenset(
    {
        "opportunity",
        "opp",
        "deal",
        "contract",
        "acv",
        "conversion",
        "converted",
        "customer",
        "purchase",
        "purchased",
        "order",
        "subscription",
        "subscribed",
        "onboarding",
        "onboarded",
        "activated",
        "tier",
    }
)
COMPANY_TOKENS = frozenset({"company", "annual", "yearly", "band", "range", "size", "estimated"})
UPDATE_TOKENS = frozenset({"updated", "modified", "edited", "ended"})
LAST_ACTIVITY_TOKENS = frozenset({"activity", "touch", "contact", "interaction"})

CONTACT_ACTIVITY_TOKENS = frozenset(
    {"duration", "call", "calls", "called", "contacted", "meeting", "meetings", "demo", "demos"}
)
CONTACT_TOKENS = frozenset({"contact", "contacts"})
ACTIVITY_TOKENS = frozenset(
    {
        "count",
        "number",
        "num",
        "n",
        "date",
        "last",
        "first",
        "made",
        "attempt",
        "attempts",
        "total",
        "times",
    }
)
FOLLOW_UP_TOKENS = frozenset(
    {
        "followup",
        "followups",
        "follow",
        "touches",
        "touchpoint",
        "touchpoints",
        "attempt",
        "attempts",
        "outreach",
        "reply",
        "replies",
        "replied",
        "sequence",
        "cadence",
    }
)
REQUEST_TOKENS = frozenset({"requested", "request", "interest", "interested", "preferred"})
DATE_PART_TOKENS = frozenset({"month", "day", "weekday", "hour", "dow"})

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


def fill_pattern_auc(feature: pd.Series, target: pd.Series) -> float | None:
    """How well "is this column filled in?" separates the classes (None if nearly always or
    never filled in). Fields filled in only after a win are a common, quiet leak."""
    missing = feature.isna()
    share = float(missing.mean())
    if not 0.05 < share < 0.95 or target.nunique() < 2:
        return None
    auc = float(roc_auc_score(target, missing.astype(int)))
    return max(auc, 1 - auc)


@dataclass(frozen=True)
class _Evidence:
    risk: Risk
    code: str
    title: str
    message: str
    threshold: float | None = None


_CHECK = "Check that it is known at the prediction moment."
_STRONG = _Evidence(
    "high",
    codes.LEAKAGE_STRONG_PREDICTOR,
    "Suspiciously perfect predictor",
    "This column alone predicts the outcome almost perfectly. That usually means it was filled in "
    "after the outcome was known. Leave it out unless you are sure it is known at the prediction "
    "moment.",
)
_UNUSUAL = _Evidence(
    "medium",
    codes.LEAKAGE_UNUSUALLY_STRONG,
    "Unusually strong predictor",
    "This column alone predicts the outcome unusually well. Strong, legitimate columns exist, but "
    "so do scores built from later activity. " + _CHECK,
)
_FILL = (
    codes.LEAKAGE_FILL_PATTERN,
    "Filled in mostly for one outcome",
    "Whether this column is filled in predicts the outcome. Fields that are only filled in once a "
    "lead is won or lost cause leakage. Check when it gets filled in.",
)
_NAME_HIGH = _Evidence(
    "high",
    codes.LEAKAGE_POST_OUTCOME_NAME,
    "May be known only after the outcome",
    "The name of this column suggests it is updated after a lead is won or lost. " + _CHECK,
)
_NAME_MEDIUM = _Evidence(
    "medium",
    codes.LEAKAGE_POST_OUTCOME_NAME,
    "May be filled in once the lead becomes a customer",
    "The name of this column points to a customer, deal or contract detail, which is often filled "
    "in after conversion. " + _CHECK,
)
_NAME_LOW = _Evidence(
    "low",
    codes.LEAKAGE_POST_OUTCOME_NAME,
    "Name sometimes used for outcomes",
    "The name of this column contains a word often used for outcomes (such as status, stage or "
    "revenue), but it may describe something else. Please confirm it is known at the prediction "
    "moment.",
)
_UPDATED = _Evidence(
    "medium",
    codes.LEAKAGE_UPDATED_LATER,
    "May change after the outcome",
    "This column looks like an update time or a last-activity field, which usually changes after "
    "the outcome is known. " + _CHECK,
)
_CONTACT_HIGH = _Evidence(
    "high",
    codes.LEAKAGE_AFTER_PREDICTION_MOMENT,
    "Not known before contact",
    "This column describes contact with the lead, but the prediction is made before contacting. "
    "Leave it out of the model.",
)
_CONTACT_MEDIUM = _Evidence(
    "medium",
    codes.LEAKAGE_AFTER_PREDICTION_MOMENT,
    "Probably not known before contact",
    "This column looks like a count of sales follow-ups, touches or replies, which only exist "
    "after the lead is contacted. The prediction is made before contacting.",
)
_CONTACT_LOW = _Evidence(
    "low",
    codes.LEAKAGE_AFTER_PREDICTION_MOMENT,
    "May describe contact with the lead",
    "This column may describe contact with the lead (for example its date, month or method). The "
    "prediction is made before contacting, so please confirm it is known then.",
)


def _evidence(
    column: str,
    feature: pd.Series,
    auc: float | None,
    fill_auc: float | None,
    target_tokens: set[str],
    before_contact: bool,
    t: Thresholds,
) -> list[_Evidence]:
    """Every rule that fires for this column, in order of how they are reported on ties."""
    tokens = name_tokens(column)
    found: list[_Evidence] = []
    if auc is not None and auc >= t.leakage_single_feature_auc:
        found.append(_Evidence(**{**_STRONG.__dict__, "threshold": t.leakage_single_feature_auc}))
    elif auc is not None and auc >= t.leakage_unusual_auc:
        found.append(_Evidence(**{**_UNUSUAL.__dict__, "threshold": t.leakage_unusual_auc}))
    if fill_auc is not None and fill_auc >= t.leakage_fill_pattern_high_auc:
        found.append(_Evidence("high", *_FILL, threshold=t.leakage_fill_pattern_high_auc))
    elif fill_auc is not None and fill_auc >= t.leakage_fill_pattern_auc:
        found.append(_Evidence("medium", *_FILL, threshold=t.leakage_fill_pattern_auc))

    if tokens & OUTCOME_TOKENS or (target_tokens and target_tokens <= tokens):
        found.append(_NAME_HIGH)
    if tokens & STATUS_TOKENS:
        found.append(_NAME_HIGH if tokens <= STATUS_TOKENS | STATUS_OWNER_TOKENS else _NAME_LOW)
    if tokens & CUSTOMER_TOKENS:
        found.append(_NAME_MEDIUM)
    if "revenue" in tokens:
        found.append(_NAME_LOW if tokens & COMPANY_TOKENS else _NAME_MEDIUM)
    if tokens & UPDATE_TOKENS or ("last" in tokens and tokens & LAST_ACTIVITY_TOKENS):
        found.append(_UPDATED)

    if before_contact:
        if tokens & CONTACT_ACTIVITY_TOKENS:
            found.append(_CONTACT_LOW if tokens & REQUEST_TOKENS else _CONTACT_HIGH)
        if tokens & CONTACT_TOKENS:
            found.append(_CONTACT_HIGH if tokens & ACTIVITY_TOKENS else _CONTACT_LOW)
        if tokens & FOLLOW_UP_TOKENS or (
            "campaign" in tokens and pd.api.types.is_numeric_dtype(feature)
        ):
            found.append(_CONTACT_MEDIUM)
        if tokens & DATE_PART_TOKENS or "touch" in tokens:
            # "touch" alone is often marketing ("first touch"), so it is only listed for review.
            found.append(_CONTACT_LOW)
    return found


def detect_leakage(
    df: pd.DataFrame,
    target_column: str,
    prediction_moment: str,
    thresholds: Thresholds | None = None,
    features: list[str] | None = None,
) -> list[Finding]:
    """Leakage findings with a risk level: high and medium are WARNINGs, low is INFO.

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
        feature = df.loc[labelled, column]
        auc = single_feature_auc(feature, y, t) if binary else None
        fill_auc = fill_pattern_auc(feature, y) if binary else None
        found = _evidence(column, feature, auc, fill_auc, target_tokens, before_contact, t)
        if not found:
            continue
        best = max(found, key=lambda e: _LEVEL[e.risk])  # first one wins on ties
        details = {} if best.threshold is None else {"threshold": best.threshold}
        findings.append(
            make_finding(
                best.code,
                Severity.INFO if best.risk == "low" else Severity.WARNING,
                best.title,
                best.message,
                column,
                risk=best.risk,
                **details,
            )
        )
    return sort_findings(findings)
