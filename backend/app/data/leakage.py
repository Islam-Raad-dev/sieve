"""Leakage detection (A1). STUB.

TODO(T-013): implement. Flag columns that may not be known at the declared prediction moment:
near-perfect single-feature predictors of the target, post-outcome names (stage, close date,
won/lost, opportunity fields), and columns the user marks as unavailable.
Must flag `converted_flag_copy` in tests/fixtures/leaky_leads.csv and `duration` in
UCI Bank Marketing for the moment "before contacting".
"""

from __future__ import annotations

import pandas as pd

from app.schemas.common import Finding


def detect_leakage(df: pd.DataFrame, target_column: str, prediction_moment: str) -> list[Finding]:
    """Return WARNING findings for suspected leakage columns."""
    raise NotImplementedError("TODO(T-013)")
