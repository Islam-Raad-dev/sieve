"""PII detection (A1). STUB.

TODO(T-013): implement. Detect likely PII columns (names, emails, phone numbers, free-text
notes, identifiers) by name and value patterns. PII columns are excluded from features by
default and must never reach the cloud LLM. Must flag `email`, `phone`, `full_name`, and
`notes` in tests/fixtures/pii_leads.csv.
"""

from __future__ import annotations

import pandas as pd

from app.schemas.common import Finding


def detect_pii(df: pd.DataFrame) -> list[Finding]:
    """Return findings for columns that probably contain personal data."""
    raise NotImplementedError("TODO(T-013)")
