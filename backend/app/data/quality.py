"""Data-quality report (A1). STUB.

TODO(T-012): implement. Must produce Findings (BLOCKER/WARNING/INFO) using thresholds from
app.config.thresholds for: missing values, duplicate rows and IDs, inconsistent types,
invalid values, high cardinality, class imbalance, sample size, target validity.
Example: `single_class.csv` must yield a BLOCKER; `tiny.csv` must yield a BLOCKER (min_rows).
"""

from __future__ import annotations

import pandas as pd

from app.config.thresholds import Thresholds
from app.schemas.common import Finding


def assess_quality(df: pd.DataFrame, target_column: str, thresholds: Thresholds) -> list[Finding]:
    """Return every quality finding for `df` with `target_column` as the label."""
    raise NotImplementedError("TODO(T-012)")
