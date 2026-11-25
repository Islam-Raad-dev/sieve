"""Preprocessing (A2). STUB.

TODO(T-015): build a scikit-learn ColumnTransformer/Pipeline (imputation, categorical
encoding, numeric scaling) that is fitted on training data ONLY and saved with the model.
"""

from __future__ import annotations

from typing import Any


def build_preprocessor(numeric: list[str], categorical: list[str], config: dict[str, Any]) -> Any:
    """Return an unfitted preprocessing pipeline."""
    raise NotImplementedError("TODO(T-015)")
