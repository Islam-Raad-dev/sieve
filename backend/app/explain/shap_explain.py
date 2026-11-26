"""Explainability (A4). STUB.

TODO(T-025): global importance (SHAP, or coefficients for Logistic Regression) and local
explanations, returned as data/Plotly JSON. Always attach CAUSAL_DISCLAIMER: explanations
describe model behaviour, not cause and effect.
"""

from __future__ import annotations

from app.schemas.workflow import GlobalExplanation, LocalExplanation


def explain_global(session_id: str) -> GlobalExplanation:
    raise NotImplementedError("TODO(T-025)")


def explain_local(session_id: str, row_index: int) -> LocalExplanation:
    raise NotImplementedError("TODO(T-025)")
