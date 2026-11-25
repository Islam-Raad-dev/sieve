"""Model training (A3). STUB.

TODO(T-019): Logistic Regression + random-ranking and prior-rate baselines, ExperimentRecord
saved per run (app.schemas.experiment). TODO(T-020): XGBoost. TODO(T-024): TabPFN, optional:
if `tabpfn` is not installed or limits are exceeded, return status "skipped" with a reason.
Runs inside a background job (app.core.jobs). Same split, preprocessing, and seed for all.
"""

from __future__ import annotations

from typing import Any

from app.core.jobs import ProgressFn


def train_models_job(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
    """Job function registered as kind 'train'. Returns run IDs of saved experiment records."""
    raise NotImplementedError("TODO(T-019)")
