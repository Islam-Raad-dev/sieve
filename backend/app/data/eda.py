"""Exploratory data analysis (A2). STUB.

TODO(T-017): conversion rate, target distribution, feature distributions, missingness,
conversion rate by feature, correlations. Return Plotly JSON specs (app.schemas.workflow.
ChartSpec). Insights are descriptive, never causal.
"""

from __future__ import annotations

import pandas as pd

from app.schemas.workflow import EdaReport


def run_eda(session_id: str, df: pd.DataFrame, target_column: str) -> EdaReport:
    raise NotImplementedError("TODO(T-017)")
