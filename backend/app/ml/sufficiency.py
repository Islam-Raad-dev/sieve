"""Training-data sufficiency gate (A3, T-047, D4).

Pure validation helper verifying that each split part (`train`, `calibration`, `selection`,
`test`) meets the configured per-class and (for group splits) per-group minimums from
`backend/app/config/thresholds.json` before training proceeds, and emitting a non-blocking
warning when the calibration split has fewer rows than configured.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.config.thresholds import Thresholds, get_thresholds
from app.core.errors import ValidationFailed
from app.ml.calibration import validate_binary_labels
from app.ml.contracts import PreparedSplit

SPLIT_PARTS: tuple[str, str, str, str] = ("train", "calibration", "selection", "test")


@dataclass(frozen=True)
class SufficiencyCheckResult:
    """Outcome of checking per-split class counts, group counts, and calibration size."""

    warnings: list[str]
    part_class_counts: dict[str, dict[str, int]]
    part_group_counts: dict[str, int] | None = None


def calibration_size_warning(
    calibration_rows: int,
    *,
    thresholds: Thresholds | None = None,
) -> str | None:
    """Return a non-blocking warning when the calibration split is below the configured size."""
    resolved = thresholds if thresholds is not None else get_thresholds()
    min_rows = resolved.min_calibration_rows_warning
    if calibration_rows < min_rows:
        return (
            f"Calibration split has {calibration_rows} rows (fewer than {min_rows}); "
            "probability calibration estimates may be noisy."
        )
    return None


def _extract_part_groups(
    part: str,
    indices: Sequence[int] | None,
    expected_len: int,
    *,
    group_series: pd.Series | None,
    split_groups: Mapping[str, Sequence[Any] | pd.Series] | None,
) -> pd.Series:
    if split_groups is not None:
        if part not in split_groups:
            raise ValidationFailed(
                f"Group identifiers for the {part} split are required to check group sufficiency."
            )
        raw = split_groups[part]
        part_series = (
            raw.reset_index(drop=True) if isinstance(raw, pd.Series) else pd.Series(list(raw))
        )
        if len(part_series) != expected_len:
            raise ValidationFailed(
                f"Group identifiers for the {part} split do not match its row count."
            )
        return part_series

    if group_series is None or indices is None:
        raise ValidationFailed(
            "Group identifiers are required to check per-split group counts for a group split."
        )
    if len(indices) != expected_len:
        raise ValidationFailed(f"Row indices for the {part} split do not match its row count.")
    try:
        return group_series.iloc[list(indices)].reset_index(drop=True)
    except (IndexError, ValueError, TypeError) as exc:
        raise ValidationFailed(
            f"Could not resolve group identifiers for the {part} split."
        ) from exc


def check_split_sufficiency(
    prepared: PreparedSplit,
    *,
    thresholds: Thresholds | None = None,
    group_values: Sequence[Any] | pd.Series | None = None,
    split_groups: Mapping[str, Sequence[Any] | pd.Series] | None = None,
) -> SufficiencyCheckResult:
    """Verify train/calibration/selection/test minimums and return calibration-size warnings.

    Raises `ValidationFailed` naming every failing split part and exact missing count when any
    part falls short of `min_split_class_count` positives or negatives, or `min_split_groups`
    distinct groups on a group split. Never hardcodes threshold numbers.
    """
    resolved = thresholds if thresholds is not None else get_thresholds()
    min_class = resolved.min_split_class_count
    min_groups = resolved.min_split_groups

    if prepared.y_cal is None or prepared.y_sel is None:
        raise ValidationFailed(
            "The validation split must be partitioned into calibration and selection sets "
            "before checking training-data sufficiency."
        )

    part_targets: dict[str, np.ndarray] = {}
    raw_targets: dict[str, Any] = {
        "train": prepared.y_train,
        "calibration": prepared.y_cal,
        "selection": prepared.y_sel,
        "test": prepared.y_test,
    }
    part_indices: dict[str, Sequence[int] | None] = {
        "train": prepared.train_indices,
        "calibration": prepared.cal_indices,
        "selection": prepared.sel_indices,
        "test": prepared.test_indices,
    }

    part_class_counts: dict[str, dict[str, int]] = {}
    failures: list[str] = []

    for part in SPLIT_PARTS:
        try:
            y_arr = validate_binary_labels(raw_targets[part])
        except ValueError as exc:
            raise ValidationFailed(
                f"The {part} split does not contain valid binary target labels."
            ) from exc
        part_targets[part] = y_arr
        n_neg = int(np.sum(y_arr == 0))
        n_pos = int(np.sum(y_arr == 1))
        part_class_counts[part] = {"0": n_neg, "1": n_pos}

        if n_pos < min_class:
            missing_pos = min_class - n_pos
            failures.append(
                f"{part} split has {n_pos} positive(s) (minimum {min_class}, missing {missing_pos})"
            )
        if n_neg < min_class:
            missing_neg = min_class - n_neg
            failures.append(
                f"{part} split has {n_neg} negative(s) (minimum {min_class}, missing {missing_neg})"
            )

    part_group_counts: dict[str, int] | None = None
    if prepared.split_strategy == "group":
        group_series: pd.Series | None = None
        if group_values is not None:
            group_series = (
                group_values.reset_index(drop=True)
                if isinstance(group_values, pd.Series)
                else pd.Series(list(group_values))
            )
        part_group_counts = {}
        for part in SPLIT_PARTS:
            part_grp = _extract_part_groups(
                part,
                part_indices[part],
                len(part_targets[part]),
                group_series=group_series,
                split_groups=split_groups,
            )
            if part_grp.isna().any() or part_grp.astype(str).str.strip().eq("").any():
                raise ValidationFailed(f"The {part} split contains missing group identifiers.")
            n_groups = int(part_grp.astype(str).nunique(dropna=True))
            part_group_counts[part] = n_groups
            if n_groups < min_groups:
                missing_groups = min_groups - n_groups
                failures.append(
                    f"{part} split has {n_groups} distinct group(s) "
                    f"(minimum {min_groups}, missing {missing_groups})"
                )

    if failures:
        raise ValidationFailed("Insufficient data for training: " + "; ".join(failures) + ".")

    warnings: list[str] = []
    cal_warn = calibration_size_warning(len(part_targets["calibration"]), thresholds=resolved)
    if cal_warn is not None:
        warnings.append(cal_warn)

    return SufficiencyCheckResult(
        warnings=warnings,
        part_class_counts=part_class_counts,
        part_group_counts=part_group_counts,
    )
