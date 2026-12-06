"""A2 entry points for A3's existing PreparedSplit contract (T-016).

``prepare_split`` remains the non-persisting injectable SplitBuilder. A3 can call
``prepare_run_split(df, config, store=store, session_id=..., run_id=..., seed=...)``
to receive ``(PreparedSplit, session_relative_artifact_reference)``. The caller supplies
the existing run ID; A2 never generates one. Both entry points reuse one implementation.

Configuration may be the existing SessionConfigRequest/Response or a mapping of its
fields, including optional group_column/time_column. Both selected is rejected by A2,
not by a replacement configuration schema. Production A1/A3 wiring remains external.
Preprocessing and business minimum thresholds are outside T-016.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from app.core.errors import ValidationFailed
from app.core.session_store import SessionStore
from app.data.split import DEFAULT_RATIOS, PARTITIONS, SplitRatios, split_dataset
from app.data.split_artifacts import save_split_artifact
from app.ml.contracts import ExcludedColumn, PreparedSplit, encode_binary_target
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
) -> PreparedSplit:
    """Produce the existing A3 data shape while keeping original CSV row positions."""
    prepared, _ = _prepare_split(
        df,
        target_column=target_column,
        positive_label=positive_label,
        confirmed_features=confirmed_features,
        seed=seed,
        group_column=group_column,
        time_column=time_column,
        ratios=ratios,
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
) -> tuple[PreparedSplit, str]:
    """Prepare once and persist that exact split under A3's provided run ID.

    Pass the original frame parsed from this session's dataset.csv, before filtering or
    preprocessing. Missing-target rows are excluded internally with original positions
    retained. V2 provenance checks reject altered/reordered input before any artifact is
    written. A3 must use the returned PreparedSplit for training with the same run_id.

    Returns (prepared, reference), where reference is runs/<run_id>/split.json. The
    configuration's primary metric, K, and warning acknowledgements stay with A3. Existing
    quality blockers must still be enforced by training orchestration, not by this helper.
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

    prepared, result = _prepare_split(
        df,
        target_column=fields["target_column"],
        positive_label=fields["positive_label"],
        confirmed_features=features,
        seed=seed,
        group_column=fields.get("group_column"),
        time_column=fields.get("time_column"),
        ratios=ratios,
    )
    reference = save_split_artifact(store, session_id, run_id, result)
    return prepared, reference


def _prepare_split(
    df: pd.DataFrame,
    *,
    target_column: str,
    positive_label: str,
    confirmed_features: list[str],
    seed: int,
    group_column: str | None,
    time_column: str | None,
    ratios: SplitRatios,
) -> tuple[PreparedSplit, dict[str, Any]]:
    """Apply one split and build A3's contract from those same positions and provenance."""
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
    )
    # Reset ONLY the target's labels so the existing encoder's valid_index means original
    # positions even when the caller uses non-default, duplicate, or string index labels.
    encoded, valid_positions, dropped = encode_binary_target(
        df[target_column].reset_index(drop=True), positive_label
    )
    target_by_position = pd.Series(encoded, index=valid_positions)
    targets = {name: target_by_position.loc[result[name]].to_numpy() for name in PARTITIONS}
    numeric = [
        column
        for column in features
        if pd.api.types.is_numeric_dtype(df[column]) and not pd.api.types.is_bool_dtype(df[column])
    ]
    categorical = [column for column in features if column not in numeric]
    warnings = [f"Dropped {dropped} row(s) with missing target values."] if dropped else []
    prepared = PreparedSplit(
        X_train=df.iloc[result["train"]][features].reset_index(drop=True),
        X_valid=df.iloc[result["valid"]][features].reset_index(drop=True),
        X_test=df.iloc[result["test"]][features].reset_index(drop=True),
        y_train=targets["train"],
        y_valid=targets["valid"],
        y_test=targets["test"],
        train_indices=result["train"],
        valid_indices=result["valid"],
        test_indices=result["test"],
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
    )
    return prepared, result
