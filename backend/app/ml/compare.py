"""Model comparison (A3). STUB.

TODO(T-023): build ModelComparison from saved experiment records, always including the
random-ranking and prior-rate baselines. Report a model that does not beat them as such.
"""

from __future__ import annotations

from app.schemas.workflow import ModelComparison


def compare_models(session_id: str) -> ModelComparison:
    raise NotImplementedError("TODO(T-023)")
