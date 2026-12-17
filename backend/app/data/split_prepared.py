"""A2 entry points for A3's existing PreparedSplit contract (T-016).

``prepare_split`` remains the non-persisting injectable SplitBuilder. A3 can call
``prepare_run_split(df, config, store=store, session_id=..., run_id=..., seed=...)``
to receive ``(PreparedSplit, session_relative_artifact_reference)``. The caller supplies
the existing run ID; A2 never generates one. Both entry points reuse one implementation.
``prepare_split_with_provenance`` exposes that same implementation for A3 to prepare
once, train several models, and persist the unchanged result under each supplied run ID.

Configuration may be the existing SessionConfigRequest/Response or a mapping of its
fields, including optional group_column/time_column. Both selected is rejected by A2,
not by a replacement configuration schema. Production orchestration remains with A3.
Use full_level=True to populate the existing calibration/selection contract and persist
both memberships. Outer-only defaults remain for historical callers. Full Level uses the
configured operational minimums; preprocessing and product readiness remain outside T-016.

``_prepared_from_membership`` is an internal, non-authoritative materializer for a
stable source snapshot and previously validated membership. It never loads artifacts,
authenticates provenance, locks a cohort or invokes a splitter.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from app.config.thresholds import Thresholds
from app.core.errors import ValidationFailed
from app.core.session_store import SessionStore
from app.data.split import DEFAULT_RATIOS, PARTITIONS, SplitRatios, split_dataset
from app.data.split_artifacts import save_split_artifact
from app.ml.contracts import ExcludedColumn, PreparedSplit, encode_binary_target, label_matches
from app.schemas.workflow import SessionConfigRequest


def prepare_split(
    df: pd.DataFrame,
    *,
    target_column: str,
    positive_label: str,
    confirmed_features: list[str],
    seed: int,
    group_column: str | None = None,
    time_column: str | None = None,
    ratios: SplitRatios = DEFAULT_RATIOS,
    full_level: bool = False,
    thresholds: Thresholds | None = None,
) -> PreparedSplit:
    """Produce the existing A3 data shape while keeping original CSV row positions."""
    prepared, _ = prepare_split_with_provenance(
        df,
        target_column=target_column,
        positive_label=positive_label,
        confirmed_features=confirmed_features,
        seed=seed,
        group_column=group_column,
        time_column=time_column,
        ratios=ratios,
        full_level=full_level,
        thresholds=thresholds,
    )
    return prepared


def prepare_run_split(
    df: pd.DataFrame,
    config: SessionConfigRequest | Mapping[str, Any],
    *,
    store: SessionStore,
    session_id: str,
    run_id: str,
    seed: int,
    ratios: SplitRatios = DEFAULT_RATIOS,
    full_level: bool = False,
    thresholds: Thresholds | None = None,
) -> tuple[PreparedSplit, str]:
    """Prepare once and persist that exact split under A3's provided run ID.

    Pass the original frame parsed from this session's dataset.csv, before filtering or
    preprocessing. Missing-target rows are excluded internally with original positions
    retained. V2 provenance checks reject altered/reordered input before any artifact is
    written. A3 must use the returned PreparedSplit for training with the same run_id.

    Returns (prepared, reference), where reference is runs/<run_id>/split.json. The
    configuration's primary metric, K, and warning acknowledgements stay with A3. Existing
    quality blockers must still be enforced by training orchestration. full_level=True
    fixes and validates all four partitions using the provided operational thresholds
    (or existing configured defaults). Persistence includes both inner memberships.
    """
    if isinstance(config, SessionConfigRequest):
        fields = config.model_dump()
    elif isinstance(config, Mapping):
        fields = dict(config)
    else:
        raise ValidationFailed("A saved session configuration is required for splitting.")
    if "session_id" in fields and fields["session_id"] != session_id:
        raise ValidationFailed("The split configuration belongs to a different session.")
    for name in ("target_column", "positive_label"):
        if not isinstance(fields.get(name), str) or not fields[name]:
            raise ValidationFailed(f"The split configuration requires {name}.")
    features = fields.get("confirmed_features")
    if not isinstance(features, list) or any(not isinstance(column, str) for column in features):
        raise ValidationFailed("The split configuration requires confirmed_features as text names.")
    for name in ("group_column", "time_column"):
        if fields.get(name) is not None and not isinstance(fields[name], str):
            raise ValidationFailed(f"The {name} must be a dataset column name or null.")

    prepared, result = prepare_split_with_provenance(
        df,
        target_column=fields["target_column"],
        positive_label=fields["positive_label"],
        confirmed_features=features,
        seed=seed,
        group_column=fields.get("group_column"),
        time_column=fields.get("time_column"),
        ratios=ratios,
        full_level=full_level,
        thresholds=thresholds,
    )
    reference = save_split_artifact(store, session_id, run_id, result)
    return prepared, reference


def prepare_split_with_provenance(
    df: pd.DataFrame,
    *,
    target_column: str,
    positive_label: str,
    confirmed_features: list[str],
    seed: int,
    group_column: str | None = None,
    time_column: str | None = None,
    ratios: SplitRatios = DEFAULT_RATIOS,
    full_level: bool = False,
    thresholds: Thresholds | None = None,
) -> tuple[PreparedSplit, dict[str, Any]]:
    """Return (PreparedSplit, source-bound result) after exactly one split operation.

    Set full_level=True for train/calibration/selection/test and retain this result for
    save_split_artifact(store, session_id, run_id, result) after successful training. Each
    model must train on the returned prepared data. Reuse the result for every A3-allocated
    run ID; do not mutate its source, positions, or metadata, or regenerate it at save time.
    """
    features = list(dict.fromkeys(confirmed_features))
    if not features:
        raise ValidationFailed("At least one feature must be confirmed before training.")
    if target_column in features or any(feature not in df.columns for feature in features):
        raise ValidationFailed("Confirmed features must name dataset columns excluding the target.")
    result = split_dataset(
        df,
        target_column,
        seed=seed,
        group_column=group_column,
        time_column=time_column,
        ratios=ratios,
        full_level=full_level,
        positive_label=positive_label,
        thresholds=thresholds,
    )
    return _prepared_from_membership(df, result, features=features, positive_label=positive_label)


def prepare_saved_split(
    df: pd.DataFrame,
    *,
    target_column: str,
    positive_label: str,
    confirmed_features: list[str],
    seed: int,
    split_result: Mapping[str, Any],
) -> PreparedSplit:
    """Build A3's data contract from verified saved memberships without splitting again."""
    features = list(dict.fromkeys(confirmed_features))
    if not features:
        raise ValidationFailed("At least one feature must be confirmed before training.")
    if target_column not in df.columns or target_column in features:
        raise ValidationFailed("The saved split target does not match the session configuration.")
    if any(feature not in df.columns for feature in features):
        raise ValidationFailed("Confirmed features must name dataset columns excluding the target.")
    if not isinstance(split_result, Mapping) or any(
        name not in split_result for name in (*PARTITIONS, "split_strategy")
    ):
        raise ValidationFailed("The saved split artifact is incomplete.")
    result = dict(split_result)
    if "target_column" in result and result["target_column"] != target_column:
        raise ValidationFailed("The saved split target does not match the session configuration.")
    if "seed" in result and (isinstance(result["seed"], bool) or result["seed"] != seed):
        raise ValidationFailed("The saved split seed does not match the session configuration.")
    result.setdefault("target_column", target_column)
    result.setdefault("seed", seed)
    prepared, _ = _prepared_from_membership(
        df, result, features=features, positive_label=positive_label
    )
    return prepared


def _prepared_from_membership(
    df: pd.DataFrame, result: dict[str, Any], *, features: list[str], positive_label: str
) -> tuple[PreparedSplit, dict[str, Any]]:
    """Materialize saved positional order using the existing A3 representation.

    The caller must supply a stable source snapshot and membership validated by the
    splitter or supported artifact reader. Checks here cover construction compatibility,
    not fingerprints, partition disjointness/coverage, group/time isolation, duplicate
    leakage or sufficiency. This creates no authority, storage or lifecycle state.
    Outer-only membership remains supported for existing preparation callers.

    Return (prepared, the original unmodified result), matching the preparation path.
    Prepared feature/index lists are detached from caller-owned input containers.
    """
    if not isinstance(df, pd.DataFrame) or not df.columns.is_unique:
        raise ValidationFailed("Split materialization requires an unambiguous source dataframe.")
    if not isinstance(result, dict):
        raise ValidationFailed("Split materialization requires validated membership metadata.")
    if not {"target_column", "seed", "split_strategy", *PARTITIONS}.issubset(result):
        raise ValidationFailed("Split materialization membership metadata is incomplete.")
    target_column, seed = result["target_column"], result["seed"]
    if not isinstance(target_column, str) or target_column not in df.columns:
        raise ValidationFailed("The membership target column does not match the source.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValidationFailed("The membership seed is invalid.")
    if not isinstance(result["split_strategy"], str) or result["split_strategy"] not in (
        "stratified",
        "group",
        "chronological",
    ):
        raise ValidationFailed("The membership split strategy is invalid.")
    if (
        not isinstance(features, list)
        or not features
        or any(not isinstance(name, str) or name not in df.columns for name in features)
        or len(features) != len(set(features))
        or target_column in features
    ):
        raise ValidationFailed("Materialization requires unique, compatible feature columns.")
    features = features.copy()
    if not isinstance(positive_label, str) or not positive_label:
        raise ValidationFailed("Materialization requires an explicit positive label.")
    full_level = result.get("calibration") is not None
    if full_level != (result.get("selection") is not None):
        raise ValidationFailed("Calibration and selection membership must be supplied together.")
    names = (*PARTITIONS, "calibration", "selection") if full_level else PARTITIONS
    positions = {}
    for name in names:
        rows = result[name]
        if (
            not isinstance(rows, (list, tuple))
            or not rows
            or any(type(row) is not int or not 0 <= row < len(df) for row in rows)
        ):
            raise ValidationFailed("Membership positions are incompatible with the source.")
        positions[name] = list(rows)
    # Reset ONLY the target's labels so the existing encoder's valid_index means original
    # positions even when the caller uses non-default, duplicate, or string index labels.
    encoded, valid_positions, dropped = encode_binary_target(
        df[target_column].reset_index(drop=True), positive_label
    )
    saved_positive = result.get("positive_label")
    if saved_positive is not None and (
        not isinstance(saved_positive, str)
        or any(
            label_matches(value, saved_positive) != label_matches(value, positive_label)
            for value in df[target_column].dropna().unique()
        )
    ):
        raise ValidationFailed("The positive label conflicts with the validated membership.")
    target_by_position = pd.Series(encoded, index=valid_positions)
    try:
        targets = {name: target_by_position.loc[positions[name]].to_numpy() for name in names}
    except KeyError:
        raise ValidationFailed(
            "Membership positions include rows without a target outcome."
        ) from None
    numeric = [
        column
        for column in features
        if pd.api.types.is_numeric_dtype(df[column]) and not pd.api.types.is_bool_dtype(df[column])
    ]
    categorical = [column for column in features if column not in numeric]
    warnings = [f"Dropped {dropped} row(s) with missing target values."] if dropped else []
    inner = {}
    if full_level:
        inner = {
            "X_cal": df.iloc[positions["calibration"]][features].reset_index(drop=True),
            "X_sel": df.iloc[positions["selection"]][features].reset_index(drop=True),
            "y_cal": targets["calibration"],
            "y_sel": targets["selection"],
            "cal_indices": positions["calibration"],
            "sel_indices": positions["selection"],
        }
    prepared = PreparedSplit(
        X_train=df.iloc[positions["train"]][features].reset_index(drop=True),
        X_valid=df.iloc[positions["valid"]][features].reset_index(drop=True),
        X_test=df.iloc[positions["test"]][features].reset_index(drop=True),
        y_train=targets["train"],
        y_valid=targets["valid"],
        y_test=targets["test"],
        train_indices=positions["train"],
        valid_indices=positions["valid"],
        test_indices=positions["test"],
        split_strategy=result["split_strategy"],
        split_class_balance={
            name: {"0": int((values == 0).sum()), "1": int((values == 1).sum())}
            for name, values in targets.items()
        },
        input_columns=features,
        input_dtypes={column: str(df[column].dtype) for column in features},
        excluded_columns=[
            ExcludedColumn(name=str(column), reason="not in confirmed_features")
            for column in df.columns
            if column != target_column and column not in features
        ],
        numeric_columns=numeric,
        categorical_columns=categorical,
        target_column=target_column,
        positive_label=positive_label,
        classes=[0, 1],
        seed=seed,
        warnings=warnings,
        **inner,
    )
    return prepared, result
