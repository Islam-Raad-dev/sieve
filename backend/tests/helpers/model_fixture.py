"""Write real models with the historical A3 preprocessing and split contracts for A4 tests."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.data.split_prepared import prepare_run_split
from app.data.upload import parse_csv
from app.ml.contracts import (
    PreparedSplit,
    RunMetadata,
    temporary_build_preprocessor,
    temporary_partition_validation_split,
    temporary_prepare_split,
)
from app.ml.storage import save_run_artifacts
from app.ml.train import (
    train_logistic_regression_run,
    train_random_forest_run,
    train_xgboost_run,
)
from app.schemas.experiment import DatasetFingerprint


@dataclass(frozen=True)
class FixtureRun:
    run_id: str
    run_dir: Path
    metadata: RunMetadata
    split: PreparedSplit


def build_model_run(
    store,
    session_id: str,
    *,
    target: str = "converted",
    positive_label: str = "1",
    features: list[str] | None = None,
    seed: int = 42,
    run_id: str = "run_lr_fixture0001",
    model_name: Literal["logistic_regression", "random_forest", "xgboost"] = "logistic_regression",
    calibrate: bool = False,
    isotonic_min_rows: int = 1000,
    persist_split: bool = False,
) -> FixtureRun:
    data = store.dataset_path(session_id).read_bytes()
    frame = parse_csv(data)
    features = features or [c for c in frame.columns if c != target]

    config = {
        "target_column": target,
        "positive_label": positive_label,
        "confirmed_features": features,
    }
    if persist_split:
        split, _ = prepare_run_split(
            frame, config, store=store, session_id=session_id, run_id=run_id, seed=seed
        )
        # The historical producer saved only the outer membership, then partitioned it for A3.
        split = temporary_partition_validation_split(split)
    else:
        split = temporary_prepare_split(frame, seed=seed, **config)
    preprocessor = temporary_build_preprocessor(
        model_name, split.numeric_columns, split.categorical_columns
    )
    trainer = {
        "logistic_regression": train_logistic_regression_run,
        "random_forest": train_random_forest_run,
        "xgboost": train_xgboost_run,
    }[model_name]
    trained = trainer(
        split,
        preprocessor,
        dataset=DatasetFingerprint(
            sha256=hashlib.sha256(data).hexdigest(), rows=len(frame), columns=frame.shape[1]
        ),
        prediction_moment="before first demo",
        primary_metric="pr_auc",
        k=None,
        run_id=run_id,
        calibrate=calibrate,
        isotonic_min_rows=isotonic_min_rows,
    )
    run_dir = save_run_artifacts(
        store,
        session_id,
        trained.run_id,
        model=trained.model,
        pipeline=trained.pipeline,
        metadata=trained.metadata,
        experiment_record=trained.experiment_record,
        calibrator=trained.calibrator,
    )
    return FixtureRun(
        run_id=trained.run_id, run_dir=run_dir, metadata=trained.metadata, split=split
    )
