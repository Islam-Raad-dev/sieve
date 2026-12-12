"""Deterministic partitioning of original dataset row positions (A2, T-016).

Only explicitly selected group/time columns influence strategy. Results use zero-based
positions in the input frame, never its index labels; consumers must select with ``iloc``.
No transformation is fitted here. Missing targets are excluded and recorded, as in A3's
existing target encoder. Other invalid split inputs raise user-safe ValidationFailed.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from itertools import combinations
from numbers import Integral, Number, Real
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from app.config.thresholds import Thresholds, get_thresholds
from app.core.errors import ValidationFailed
from app.ml.contracts import encode_binary_target

PARTITIONS = ("train", "valid", "test")
EFFECTIVE_PARTITIONS = ("train", "calibration", "selection", "test")


@dataclass(frozen=True)
class SplitRatios:
    """Internal settings; not a user-facing API. Fractions must be positive and sum to one."""

    train: float = 0.6
    valid: float = 0.2
    test: float = 0.2

    def __post_init__(self) -> None:
        values = (self.train, self.valid, self.test)
        if any(not math.isfinite(v) or v <= 0 or v >= 1 for v in values) or not math.isclose(
            sum(values), 1.0, rel_tol=0, abs_tol=1e-12
        ):
            raise ValidationFailed("Split ratios must be positive fractions that sum to one.")


DEFAULT_RATIOS = SplitRatios()


def fingerprint_dataframe(frame: pd.DataFrame) -> str:
    """SHA-256 of ordered columns, dtypes, and exact scalar values (frame format v1).

    Index labels are excluded because splits reference zero-based row positions. Missing
    sentinels are equivalent within a dtype. Values are type tagged, floats use their exact
    hexadecimal representation, and rows are streamed to avoid a second full serialized
    copy. This fingerprints the original parsed CSV frame, not a CSV reserialization that
    could lose precision or silently convert datetime/numeric columns into strings.
    """
    if any(not isinstance(column, str) for column in frame.columns):
        raise ValidationFailed("Split dataframe columns must have text names.")
    digest = hashlib.sha256()

    def append(value: Any) -> None:
        digest.update(
            json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(
                "utf-8"
            )
        )
        digest.update(b"\n")

    def scalar(value: Any) -> list[Any]:
        if pd.isna(value):
            return ["missing"]
        if isinstance(value, (bool, np.bool_)):
            return ["bool", bool(value)]
        if isinstance(value, Integral):
            return ["int", str(value)]
        if isinstance(value, Real):
            return ["float", float(value).hex()]
        if isinstance(value, str):
            return ["str", value]
        if isinstance(value, (datetime, np.datetime64)):
            return ["datetime", pd.Timestamp(value).isoformat()]
        if isinstance(value, date):
            return ["date", value.isoformat()]
        if isinstance(value, (timedelta, np.timedelta64)):
            return ["timedelta", str(pd.Timedelta(value).value)]
        raise ValidationFailed("The split dataframe contains unsupported cell types.")

    append(["sieve-frame-v1", list(frame.columns), [str(dtype) for dtype in frame.dtypes]])
    for row in frame.itertuples(index=False, name=None):
        append([scalar(value) for value in row])
    return digest.hexdigest()


def _ordered_time_positions(
    frame: pd.DataFrame, positions: np.ndarray, column: str
) -> tuple[np.ndarray, np.ndarray]:
    """Order positions by UTC timestamps without consulting outcomes."""
    raw = frame.iloc[positions][column]
    # Numeric values have ambiguous units and must not silently become nanoseconds.
    if (
        pd.api.types.is_numeric_dtype(raw)
        or pd.api.types.is_bool_dtype(raw)
        or raw.map(lambda value: isinstance(value, Number)).any()
    ):
        raise ValidationFailed("The time column must contain valid date/time values.")
    times = pd.to_datetime(raw, errors="coerce", utc=True, format="mixed")
    if times.isna().any():
        raise ValidationFailed("The time column contains missing or invalid date/time values.")
    order = np.argsort(times.to_numpy(), kind="stable")
    return positions[order], times.iloc[order].to_numpy()


def _chronological_positions(
    frame: pd.DataFrame, positions: np.ndarray, column: str, ratios: SplitRatios
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ordered, ordered_times = _ordered_time_positions(frame, positions, column)
    # Equal timestamps stay together. Choose boundaries without consulting target labels.
    boundaries = np.flatnonzero(ordered_times[1:] != ordered_times[:-1]) + 1
    if len(boundaries) < 2:
        raise ValidationFailed("At least three distinct time values are required for splitting.")
    first = int(boundaries[:-1][np.argmin(abs(boundaries[:-1] - len(positions) * ratios.train))])
    candidates = boundaries[boundaries > first]
    second = int(
        candidates[np.argmin(abs(candidates - len(positions) * (ratios.train + ratios.valid)))]
    )
    return ordered[:first], ordered[first:second], ordered[second:]


def duplicate_overlap_counts(df: pd.DataFrame, partitions: dict[str, list[int]]) -> dict[str, int]:
    """Count exact raw-row signatures shared by partition pairs (no row values returned).

    This matches A1's whole-row duplicate definition, including missing values, and ignores
    DataFrame index labels. Identical feature vectors alone do not establish duplicate leads.
    """
    hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
    # Keep the historical three-part diagnostic key order even if a caller's mapping
    # was inserted in a different order. Full callers supply EFFECTIVE_PARTITIONS order.
    names = PARTITIONS if set(partitions) == set(PARTITIONS) else tuple(partitions)
    return {
        f"{left}_{right}": len(set(hashes[partitions[left]]) & set(hashes[partitions[right]]))
        for left, right in combinations(names, 2)
    }


def split_dataset(
    df: pd.DataFrame,
    target_column: str,
    *,
    seed: int,
    group_column: str | None = None,
    time_column: str | None = None,
    ratios: SplitRatios = DEFAULT_RATIOS,
    full_level: bool = False,
    positive_label: str | None = None,
    thresholds: Thresholds | None = None,
) -> dict[str, Any]:
    """Return train/valid/test positions, strategy, raw-label counts, and split diagnostics.

    Timestamps are normalized to UTC (naive timestamps are interpreted as UTC). Group/time
    ratios may be approximate. Both classes must occur in every partition, matching the
    existing A3 adapter; unsuitable data is rejected without retries or a strategy fallback.
    Exact duplicate rows across partitions are detected and rejected before training.
    full_level=True also partitions outer validation and enforces the configured per-class
    and per-group operational minimums, preserving the outer positions and provenance.
    """
    if group_column is not None and time_column is not None:
        raise ValidationFailed("Select either group_column or time_column, not both, for the MVP.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValidationFailed("The split seed must be an integer between 0 and 4294967295.")
    if not df.columns.is_unique:
        raise ValidationFailed("Dataset columns must have unique names for splitting.")
    for field, column in (
        ("target_column", target_column),
        ("group_column", group_column),
        ("time_column", time_column),
    ):
        if column is not None and (not column or column not in df.columns):
            raise ValidationFailed(f"The {field} must name a dataset column.")
    if target_column is None or target_column in (group_column, time_column):
        raise ValidationFailed("The target must be separate from the selected split column.")

    source_dataframe_sha256 = fingerprint_dataframe(df)
    target = df[target_column]
    positions = np.flatnonzero(target.notna().to_numpy())
    excluded = np.flatnonzero(target.isna().to_numpy()).tolist()
    labels = target.iloc[positions]
    if labels.nunique() != 2:
        raise ValidationFailed("The target column must contain exactly two classes for splitting.")
    if len({str(value) for value in labels.unique()}) != 2:
        raise ValidationFailed("The two target classes must have distinct text representations.")
    # Integer class codes avoid ordering or mixed-type comparisons inside sklearn.
    codes, _ = pd.factorize(labels, sort=False)
    sizes = {
        "train": int(len(positions) * ratios.train),
        "valid": int(len(positions) * ratios.valid),
    }
    sizes["test"] = len(positions) - sizes["train"] - sizes["valid"]
    if min(sizes.values()) < 2:
        raise ValidationFailed("Not enough rows to create three partitions with both classes.")
    second_seed = (seed + 1) % 2**32

    try:
        if time_column is not None:
            strategy = "chronological"
            train, valid, test = _chronological_positions(df, positions, time_column, ratios)
        elif group_column is not None:
            strategy = "group"
            groups = df.iloc[positions][group_column]
            if groups.isna().any() or groups.astype(str).str.strip().eq("").any():
                raise ValidationFailed("The group column contains missing group identifiers.")
            group_codes, unique_groups = pd.factorize(groups, sort=False)
            if len(unique_groups) < 3:
                raise ValidationFailed("At least three distinct groups are required for splitting.")
            first = GroupShuffleSplit(n_splits=1, train_size=ratios.train, random_state=seed)
            train_local, rest_local = next(first.split(positions, groups=group_codes))
            second = GroupShuffleSplit(
                n_splits=1,
                test_size=ratios.test / (ratios.valid + ratios.test),
                random_state=second_seed,
            )
            valid_local, test_local = next(second.split(rest_local, groups=group_codes[rest_local]))
            train = positions[train_local]
            valid = positions[rest_local[valid_local]]
            test = positions[rest_local[test_local]]
        else:
            strategy = "stratified"
            train, rest = train_test_split(
                positions, train_size=sizes["train"], random_state=seed, stratify=codes
            )
            rest_codes = pd.factorize(target.iloc[rest], sort=False)[0]
            valid, test = train_test_split(
                rest, train_size=sizes["valid"], random_state=second_seed, stratify=rest_codes
            )
    except ValueError as exc:
        raise ValidationFailed(
            "The dataset cannot be split with the selected strategy and ratios."
        ) from exc

    partitions = {
        name: rows.tolist() for name, rows in zip(PARTITIONS, (train, valid, test), strict=True)
    }
    balance = {
        name: {str(label): int(count) for label, count in target.iloc[rows].value_counts().items()}
        for name, rows in partitions.items()
    }
    if any(target.iloc[rows].nunique() != 2 for rows in partitions.values()):
        raise ValidationFailed(
            "Each partition must contain both classes; the selected split cannot preserve this."
        )
    overlap = duplicate_overlap_counts(df, partitions)
    if any(overlap.values()):
        raise ValidationFailed(
            "Exact duplicate rows occur across partitions. Remove duplicate rows or select "
            "an appropriate group column before training."
        )
    result = {
        **partitions,
        "source_dataframe_sha256": source_dataframe_sha256,
        "split_strategy": strategy,
        "seed": seed,
        "target_column": target_column,
        "group_column": group_column,
        "time_column": time_column,
        "requested_ratios": asdict(ratios),
        "partition_sizes": {name: len(rows) for name, rows in partitions.items()},
        "split_class_balance": balance,
        "excluded_positions": excluded,
        "duplicate_overlap_counts": overlap,
    }
    if full_level:
        return partition_validation(
            df, result, positive_label=positive_label, thresholds=thresholds
        )
    return result


def partition_validation(
    df: pd.DataFrame,
    result: dict[str, Any],
    *,
    positive_label: str | None,
    thresholds: Thresholds | None = None,
) -> dict[str, Any]:
    """Divide an existing outer validation set once, preserving every outer position.

    Full Level defaults are 60/10/10/20. Group/time ratios are approximate: no group or
    timestamp tie is divided to improve ratios or class counts. There is no label-driven
    search or fallback. Operational minimums are checked only after membership is fixed.
    The returned source-bound result is accepted by the existing split artifact writer.
    """
    if result.get("source_dataframe_sha256") != fingerprint_dataframe(df):
        raise ValidationFailed("The outer split source dataframe fingerprint does not match.")
    if any(result.get(name) is not None for name in ("calibration", "selection")):
        raise ValidationFailed("This split already has inner membership; do not repartition it.")
    if not isinstance(positive_label, str) or not positive_label:
        raise ValidationFailed("Full Level splitting requires the configured positive_label.")
    policy = thresholds if thresholds is not None else get_thresholds()
    positions = np.asarray(result["valid"], dtype=np.int64)
    inner_seed = (result["seed"] + 2) % 2**32
    try:
        if result["time_column"] is not None:
            ordered, times = _ordered_time_positions(df, positions, result["time_column"])
            cuts = np.flatnonzero(times[1:] != times[:-1]) + 1
            if not len(cuts):
                raise ValidationFailed(
                    "The outer validation partition needs at least two distinct timestamps "
                    "for chronological calibration and selection."
                )
            cut = int(cuts[np.argmin(abs(cuts - len(positions) / 2))])
            calibration, selection = ordered[:cut], ordered[cut:]
        elif result["group_column"] is not None:
            codes, groups = pd.factorize(df.iloc[positions][result["group_column"]], sort=False)
            if len(groups) < 2:
                raise ValidationFailed(
                    "The outer validation partition needs at least two distinct groups "
                    "for isolated calibration and selection."
                )
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=inner_seed)
            left, right = next(splitter.split(positions, groups=codes))
            calibration, selection = positions[left], positions[right]
        else:
            codes, _ = pd.factorize(df.iloc[positions][result["target_column"]], sort=False)
            calibration, selection = train_test_split(
                positions, test_size=0.5, random_state=inner_seed, stratify=codes
            )
    except ValueError as exc:
        raise ValidationFailed(
            "The fixed outer validation partition cannot be divided into calibration and "
            "selection with the selected strategy. No alternative split was searched."
        ) from exc
    full = {
        **result,
        "calibration": calibration.tolist(),
        "selection": selection.tolist(),
        "positive_label": positive_label,
        "full_level_thresholds": {
            "min_split_class_count": policy.min_split_class_count,
            "min_split_groups": policy.min_split_groups,
        },
    }
    return {**full, **_full_partition_metadata(df, full)}


def _full_partition_metadata(df: pd.DataFrame, result: dict[str, Any]) -> dict[str, Any]:
    """Validate fixed Full membership and calculate diagnostics, also used on artifact load.

    Historical Full artifacts are checked against their saved operational minimums, never
    today's thresholds. Raw outer class counts remain unchanged; effective counts use the
    configured positive_label -> 1 and the other class -> 0, matching PreparedSplit.
    """
    policy = result.get("full_level_thresholds")
    if (
        not isinstance(policy, dict)
        or set(policy) != {"min_split_class_count", "min_split_groups"}
        or any(type(value) is not int or value < 1 for value in policy.values())
    ):
        raise ValidationFailed("Full Level split thresholds must be positive configured counts.")
    parts = {name: result[name] for name in EFFECTIVE_PARTITIONS}
    inner = parts["calibration"] + parts["selection"]
    if (
        len(inner) != len(set(inner))
        or set(inner) != set(result["valid"])
        or any(not rows for rows in parts.values())
    ):
        raise ValidationFailed(
            "Calibration and selection must be disjoint and exactly cover outer validation."
        )
    encoded, eligible, _ = encode_binary_target(
        df[result["target_column"]].reset_index(drop=True), result["positive_label"]
    )
    targets = pd.Series(encoded, index=eligible)
    counts = {
        name: {str(label): int((targets.loc[rows] == label).sum()) for label in (0, 1)}
        for name, rows in parts.items()
    }
    overlap = duplicate_overlap_counts(df, parts)
    if any(overlap.values()):
        pairs = ", ".join(name for name, count in overlap.items() if count)
        raise ValidationFailed(f"Exact duplicate rows cross effective partitions: {pairs}.")
    group_counts = None
    if result["group_column"] is not None:
        groups = df[result["group_column"]]
        values = {name: set(groups.iloc[rows]) for name, rows in parts.items()}
        if any(left & right for left, right in combinations(values.values(), 2)):
            raise ValidationFailed("Full Level partitions must isolate every group.")
        group_counts = {name: len(value) for name, value in values.items()}
    if result["time_column"] is not None:
        times = []
        for rows in parts.values():
            ordered, values = _ordered_time_positions(
                df, np.asarray(rows, dtype=np.int64), result["time_column"]
            )
            if ordered.tolist() != rows:
                raise ValidationFailed("Chronological partition positions must remain ordered.")
            times.append(values)
        if any(left[-1] >= right[0] for left, right in zip(times, times[1:], strict=False)):
            raise ValidationFailed(
                "Full Level partitions must preserve strict chronological order."
            )
    failures = []
    for name, count in counts.items():
        for label, description in (("1", "positive"), ("0", "negative")):
            if count[label] < policy["min_split_class_count"]:
                failures.append(
                    f"{name} has {count[label]} {description}(s), "
                    f"minimum {policy['min_split_class_count']}"
                )
        if group_counts is not None and group_counts[name] < policy["min_split_groups"]:
            failures.append(
                f"{name} has {group_counts[name]} distinct groups, "
                f"minimum {policy['min_split_groups']}"
            )
    if failures:
        raise ValidationFailed(
            "Full Level split is insufficient after fixing membership: "
            + "; ".join(failures)
            + ". Membership was not changed to improve class counts."
        )
    return {
        "effective_partition_sizes": {name: len(rows) for name, rows in parts.items()},
        "effective_class_balance": counts,
        "effective_group_counts": group_counts,
        "effective_duplicate_overlap_counts": overlap,
    }
