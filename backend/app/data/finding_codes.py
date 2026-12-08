"""Stable codes for data-quality findings (A1, T-012).

A finding's `id` is `f"{code}:{column or 'dataset'}"`, so it stays the same between runs and
can be used to acknowledge a WARNING (FR-007). Do not rename a code once released: stored
acknowledgements refer to it.

`Finding.details` may only use the keys in `DETAIL_KEYS`, all numeric aggregates:
- `count`: number of rows (or values, lines, sequences) affected
- `pct`: `count` as a percentage of the dataset rows (0-100)
- `threshold`: the configured limit that was crossed, in the units of `thresholds.json`
- `n_unique`: number of distinct values involved
"""

from __future__ import annotations

DETAIL_KEYS = frozenset({"count", "pct", "threshold", "n_unique"})

# --- file reading ----------------------------------------------------------------------
UNDECODABLE_BYTES = "UNDECODABLE_BYTES"
BAD_LINES_SKIPPED = "BAD_LINES_SKIPPED"

# --- dataset level ---------------------------------------------------------------------
TOO_FEW_ROWS = "TOO_FEW_ROWS"
DUPLICATE_ROWS = "DUPLICATE_ROWS"
DUPLICATE_IDS = "DUPLICATE_IDS"

# --- target (needs the session config) -------------------------------------------------
TARGET_NOT_FOUND = "TARGET_NOT_FOUND"
SINGLE_CLASS_TARGET = "SINGLE_CLASS_TARGET"
TARGET_NOT_BINARY = "TARGET_NOT_BINARY"
MINORITY_CLASS_TOO_SMALL = "MINORITY_CLASS_TOO_SMALL"
SEVERE_CLASS_IMBALANCE = "SEVERE_CLASS_IMBALANCE"

# --- column level ----------------------------------------------------------------------
MISSING_VALUES = "MISSING_VALUES"
EMPTY_COLUMN = "EMPTY_COLUMN"
CONSTANT_COLUMN = "CONSTANT_COLUMN"
HIDDEN_MISSING_TOKENS = "HIDDEN_MISSING_TOKENS"
NUMBER_STORED_AS_TEXT = "NUMBER_STORED_AS_TEXT"
DATE_STORED_AS_TEXT = "DATE_STORED_AS_TEXT"
INFINITE_VALUES = "INFINITE_VALUES"
LABEL_VARIANTS = "LABEL_VARIANTS"
HIGH_CARDINALITY = "HIGH_CARDINALITY"

# --- leakage (T-013, needs the session config) -----------------------------------------
LEAKAGE_STRONG_PREDICTOR = "LEAKAGE_STRONG_PREDICTOR"
LEAKAGE_POST_OUTCOME_NAME = "LEAKAGE_POST_OUTCOME_NAME"
LEAKAGE_AFTER_PREDICTION_MOMENT = "LEAKAGE_AFTER_PREDICTION_MOMENT"
LEAKAGE_UNUSUALLY_STRONG = "LEAKAGE_UNUSUALLY_STRONG"
LEAKAGE_FILL_PATTERN = "LEAKAGE_FILL_PATTERN"
LEAKAGE_UPDATED_LATER = "LEAKAGE_UPDATED_LATER"

# --- personal data (T-013) -------------------------------------------------------------
LIKELY_PII = "LIKELY_PII"
