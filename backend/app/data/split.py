"""Leakage-aware splitting (A2). STUB.

TODO(T-016): chronological split if a timestamp matches the prediction moment; group split
when entities repeat (e.g. account_id); otherwise stratified. Fixed seed. Detect duplicates
across splits. `duplicate_entities.csv` must never have an account in both train and test.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def split_dataset(
    df: pd.DataFrame,
    target_column: str,
    *,
    seed: int,
    group_column: str | None = None,
    time_column: str | None = None,
) -> dict[str, Any]:
    """Return train/validation/test indices plus the strategy and class balance per split."""
    raise NotImplementedError("TODO(T-016)")
