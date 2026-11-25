"""New-lead scoring and ranking (A4). STUB.

TODO(T-027): load the saved pipeline + selected model, verify model version and feature
schema, score new leads, rank them. Uncalibrated scores are `relative_score`, never
presented as probabilities. Never promise that a lead will convert.
"""

from __future__ import annotations

import pandas as pd

from app.schemas.workflow import ScoringResult


def score_leads(session_id: str, new_leads: pd.DataFrame) -> ScoringResult:
    raise NotImplementedError("TODO(T-027)")
