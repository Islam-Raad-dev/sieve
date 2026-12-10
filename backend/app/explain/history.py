"""Recover the full historical validation cohort for a loaded run."""

from __future__ import annotations

import stat
from typing import Literal

import pandas as pd

from app.core.errors import AppError, SessionCorrupted, ValidationFailed
from app.core.session_store import SessionStore
from app.data.split import PARTITIONS
from app.data.split_artifacts import SPLIT_FILENAME, load_split_artifact, load_validation_rows
from app.ml.contracts import encode_binary_target
from app.ml.storage import RUNS_DIRNAME
from app.schemas.experiment import ExperimentRecord
from app.scoring.loader import RunBundle, rebuild_split

ValidationProvenance = Literal["persisted", "stratified_replay"]


def historical_validation(
    store: SessionStore, session_id: str, bundle: RunBundle, record: ExperimentRecord
) -> tuple[pd.DataFrame, ValidationProvenance]:
    """Recover persisted rows or replay eligible markerless LR runs with no split file."""
    meta = bundle.metadata
    error = "The saved split does not match the fitted run. Retrain to recreate it."
    try:
        path = store.session_dir(session_id) / RUNS_DIRNAME / meta.run_id / SPLIT_FILENAME
        if store.resolve_in_session(session_id, RUNS_DIRNAME, meta.run_id, SPLIT_FILENAME) != path:
            raise SessionCorrupted(error)
        mode = path.lstat().st_mode
    except FileNotFoundError:
        if meta.split_artifact_ref is not None:
            raise SessionCorrupted(
                "The required saved validation split is missing. Retrain to recreate it."
            ) from None
        if meta.model_type == "logistic_regression":
            return rebuild_split(store, session_id, bundle, record).X_valid, "stratified_replay"
        raise ValidationFailed(
            "Historical explanations for this model require a verified saved validation split. "
            "This run does not have one."
        ) from None
    except (AppError, OSError, RuntimeError):
        raise SessionCorrupted("The saved validation split could not be located safely.") from None
    if not stat.S_ISREG(mode):
        raise SessionCorrupted("The saved validation split is damaged.")

    try:
        artifact = load_split_artifact(store, session_id, meta.run_id)
        if artifact.schema_version != 2:
            raise SessionCorrupted("The saved validation split needs version 2 row provenance.")
        if (
            artifact.dataset != record.dataset
            or artifact.target_column != meta.target
            or artifact.seed != meta.seed
            or artifact.split_strategy != record.split_strategy
        ):
            raise SessionCorrupted(error)
        rows = load_validation_rows(store, session_id, meta.run_id)
        if rows.index.tolist() != artifact.valid or not set(meta.input_columns) <= set(rows):
            raise SessionCorrupted(error)

        # A2 records raw class labels. Use A3's exact label encoding before comparing totals.
        labels = rows[meta.target].unique()
        encoded, _, _ = encode_binary_target(pd.Series(labels), meta.positive_label)
        label_map = {str(label): str(code) for label, code in zip(labels, encoded, strict=True)}
        for part in PARTITIONS:
            raw_counts = artifact.split_class_balance[part]
            counts = {label_map[label]: count for label, count in raw_counts.items()}
            if counts != record.split_class_balance.get(part):
                raise SessionCorrupted(error)
        balance = record.split_class_balance
        if record.selection_basis == "validation_selection":
            if balance.keys() != set(PARTITIONS) | {"calibration", "selection"} or any(
                balance["calibration"].get(label, 0) < 1
                or balance["selection"].get(label, 0) < 1
                or balance["calibration"][label] + balance["selection"][label] != count
                for label, count in balance["valid"].items()
            ):
                raise SessionCorrupted(error)
        elif record.selection_basis != "validation" or balance.keys() != set(PARTITIONS):
            raise SessionCorrupted(error)
    except SessionCorrupted as exc:
        raise exc from None
    except (AppError, OSError, ValueError, TypeError, KeyError, RuntimeError):
        raise SessionCorrupted("The saved validation split is damaged or incompatible.") from None
    return rows[meta.input_columns], "persisted"
