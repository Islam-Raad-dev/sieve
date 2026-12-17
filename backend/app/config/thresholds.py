"""Load the single thresholds file (`thresholds.json`).

Thresholds are documented in docs/BRD.md. Change values there and here together.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

THRESHOLDS_PATH = Path(__file__).with_name("thresholds.json")


class Thresholds(BaseModel):
    """Data-quality and upload limits. All values are configurable defaults."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    schema_version: int = 1
    min_rows: int = Field(ge=1)
    min_minority_class_count: int = Field(ge=1)
    missing_fraction_warning: float = Field(ge=0, le=1)
    missing_fraction_blocker: float = Field(ge=0, le=1)
    high_cardinality_unique_ratio: float = Field(gt=0, le=1)
    high_cardinality_max_unique: int = Field(ge=1)
    severe_imbalance_minority_ratio: float = Field(gt=0, lt=0.5)
    leakage_single_feature_auc: float = Field(gt=0.5, le=1)
    leakage_unusual_auc: float = Field(gt=0.5, le=1)
    leakage_fill_pattern_auc: float = Field(gt=0.5, le=1)
    leakage_fill_pattern_high_auc: float = Field(gt=0.5, le=1)
    pii_value_match_fraction: float = Field(gt=0, le=1)
    # [ASSUMPTION] Use Platt only below this calibration-set size; fit Platt + isotonic at/above.
    calibration_isotonic_min_rows: int = Field(default=1000, ge=2)
    # [ASSUMPTION] Minimum positive and negative rows required in each of train, calibration,
    # selection, and test splits before training is allowed (D4, T-047).
    min_split_class_count: int = Field(default=20, ge=1)
    # [ASSUMPTION] Minimum distinct groups required in each split part for group splits (D4, T-047).
    min_split_groups: int = Field(default=5, ge=1)
    # [ASSUMPTION] Warn in ExperimentRecord when calibration split has fewer rows (D4, T-047).
    min_calibration_rows_warning: int = Field(default=1000, ge=1)
    # Synthetic demo EDA only; uploaded datasets remain suppressed pending privacy approval.
    eda_demo_min_cell_count: int = Field(default=5, ge=5)
    pii_email_match_fraction: float = Field(gt=0, le=1)
    pii_email_min_count: int = Field(ge=1)
    max_upload_mb: float = Field(gt=0)
    session_expiry_hours: float = Field(gt=0)

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


def load_thresholds(path: Path = THRESHOLDS_PATH) -> Thresholds:
    with path.open(encoding="utf-8") as fh:
        return Thresholds.model_validate(json.load(fh))


@lru_cache(maxsize=1)
def get_thresholds() -> Thresholds:
    return load_thresholds()
