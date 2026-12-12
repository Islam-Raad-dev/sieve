"""Tests for the A3 persisted artifact contract and legacy_compat guarantees."""

from __future__ import annotations

import io
import json
import pickle
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

import app.ml.train as train_mod
from app.core.session_store import SessionStore
from app.data.preprocess import describe_fitted_preprocessor
from app.ml import contracts, legacy_compat
from app.ml.contracts import (
    DEFAULT_TABPFN_FIT_MODE,
    RunMetadata,
    StringCategoryCaster,
    effective_tabpfn_fit_mode,
    extract_feature_metadata,
    temporary_build_preprocessor,
    temporary_prepare_split,
)
from app.ml.storage import (
    CALIBRATOR_FILENAME,
    EVALUATION_FILENAME,
    EXPERIMENT_RECORD_FILENAME,
    METADATA_FILENAME,
    PIPELINE_FILENAME,
    RUNS_DIRNAME,
)
from app.ml.train import train_logistic_regression_run, train_models_job, train_tabpfn_run
from app.schemas.experiment import DatasetFingerprint, ExperimentRecord

FIXTURE_CSV = Path(__file__).parent / "fixtures" / "clean_leads.csv"


def _configured_session(tmp_path: Path) -> tuple[SessionStore, str, bytes]:
    store = SessionStore(tmp_path, expiry_hours=24)
    csv_bytes = FIXTURE_CSV.read_bytes()
    meta = store.create(csv_bytes)
    df = pd.read_csv(io.BytesIO(csv_bytes))
    feats = [c for c in df.columns if c not in ("converted", "lead_id")]
    meta.config = {
        "session_id": meta.session_id,
        "target_column": "converted",
        "positive_label": "1",
        "prediction_moment": "lead_created",
        "confirmed_features": feats,
        "primary_metric": "pr_auc",
        "k": 20,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    store.save_metadata(meta)
    return store, meta.session_id, csv_bytes


def test_legacy_compat_reexports_and_pickle_identity(tmp_path: Path) -> None:
    """Legacy LR Replay helpers stay importable from app.ml.contracts with original module path."""
    assert contracts.StringCategoryCaster is legacy_compat.StringCategoryCaster
    assert contracts.extract_feature_metadata is legacy_compat.extract_feature_metadata
    assert contracts.temporary_prepare_split is legacy_compat.temporary_prepare_split
    assert contracts.temporary_build_preprocessor is legacy_compat.temporary_build_preprocessor
    assert (
        contracts.temporary_partition_validation_split
        is legacy_compat.temporary_partition_validation_split
    )
    assert StringCategoryCaster.__module__ == "app.ml.contracts"

    # Dumping emits app.ml.contracts.StringCategoryCaster (pre-relocation class path).
    dumped_p2 = pickle.dumps(StringCategoryCaster(), protocol=2)
    assert b"app.ml.contracts" in dumped_p2
    assert b"app.ml.legacy_compat" not in dumped_p2

    # Unpickling works for both pre-relocation (app.ml.contracts) and legacy_compat paths.
    loaded_contracts = pickle.loads(dumped_p2)
    loaded_legacy = pickle.loads(dumped_p2.replace(b"app.ml.contracts", b"app.ml.legacy_compat"))
    assert isinstance(loaded_contracts, StringCategoryCaster)
    assert isinstance(loaded_legacy, StringCategoryCaster)

    sample = pd.DataFrame({"num": [1.0, 2.0, np.nan], "cat": ["a", "b", None]})
    bundle = temporary_build_preprocessor("logistic_regression", ["num"], ["cat"])
    bundle.pipeline.fit(sample)
    cloned = clone(bundle.pipeline)
    cloned.fit(sample)

    pipeline_path = tmp_path / PIPELINE_FILENAME
    joblib.dump(bundle.pipeline, pipeline_path)
    reloaded = joblib.load(pipeline_path)
    names, groups = extract_feature_metadata(reloaded, ["num"], ["cat"])
    assert names == ["num", "cat___missing__", "cat_a", "cat_b"]
    assert groups == {
        "num": "num",
        "cat___missing__": "cat",
        "cat_a": "cat",
        "cat_b": "cat",
    }

    # Older RunMetadata JSON without newly added optional fields still validates strictly.
    legacy_meta_payload = {
        "schema_version": 1,
        "run_id": "run_lr_legacy0001",
        "model_type": "logistic_regression",
        "score_type": "relative",
        "calibration_method": "uncalibrated",
        "target": "converted",
        "positive_label": "1",
        "classes": [0, 1],
        "input_columns": ["num", "cat"],
        "input_dtypes": {"num": "float64", "cat": "object"},
        "excluded_columns": [],
        "feature_names_out": names,
        "feature_groups": groups,
        "seed": 42,
    }
    parsed = RunMetadata.model_validate_json(json.dumps(legacy_meta_payload), strict=True)
    assert parsed.dataset_fingerprint is None
    assert parsed.split_class_balance is None
    assert parsed.preprocessing_version is None
    assert parsed.fit_mode is None


def test_run_metadata_experiment_record_and_evaluation_contract(tmp_path: Path) -> None:
    """A3 persists split, class counts, fingerprint, preprocessing, calibration, and selection."""
    store, session_id, _ = _configured_session(tmp_path)
    result = train_models_job(
        {
            "session_id": session_id,
            "models": ["logistic_regression", "random_forest", "xgboost"],
        },
        lambda _p, _m: None,
        store=store,
    )

    eval_path = store.resolve_in_session(session_id, RUNS_DIRNAME, EVALUATION_FILENAME)
    assert eval_path.is_file()
    evaluation = json.loads(eval_path.read_text(encoding="utf-8"))

    ok_entries = [m for m in evaluation["models"] if m["status"] == "ok"]
    ok_run_ids = {m["run_id"] for m in ok_entries}
    selected_run_id = evaluation["selected_run_id"]
    selected_model = evaluation["selected_model"]
    assert selected_run_id in ok_run_ids
    assert selected_run_id in evaluation["run_ids"]
    assert selected_run_id == result["selected_run_id"]
    selected_entry = next(m for m in ok_entries if m["run_id"] == selected_run_id)
    assert selected_entry["model_name"] == selected_model

    for entry in ok_entries:
        rid = entry["run_id"]
        run_dir = store.resolve_in_session(session_id, RUNS_DIRNAME, rid)
        meta = RunMetadata.model_validate_json(
            (run_dir / METADATA_FILENAME).read_bytes(), strict=True
        )
        record = ExperimentRecord.model_validate_json(
            (run_dir / EXPERIMENT_RECORD_FILENAME).read_bytes(), strict=True
        )

        # Split ref, positive_label, effective class counts, dataset fingerprint in metadata.json
        assert meta.split_artifact_ref == f"runs/{rid}/split.json"
        assert record.split_artifact_ref == meta.split_artifact_ref
        split_doc = json.loads(
            store.resolve_in_session(session_id, meta.split_artifact_ref).read_text(
                encoding="utf-8"
            )
        )
        assert meta.positive_label == "1"
        assert split_doc["positive_label"] == meta.positive_label
        assert meta.dataset_fingerprint is not None
        assert meta.dataset_fingerprint == record.dataset
        assert meta.dataset_fingerprint.model_dump() == split_doc["dataset"]

        assert meta.split_class_balance is not None
        assert meta.split_class_balance == record.split_class_balance
        for part in ("train", "calibration", "selection", "test"):
            assert meta.split_class_balance[part] == split_doc["effective_class_balance"][part]

        # Preprocessing version & describe_fitted_preprocessor metadata
        assert meta.preprocessing_version == "a2_t015-v1"
        assert record.preprocessing_version == meta.preprocessing_version
        fitted_pipeline = joblib.load(run_dir / PIPELINE_FILENAME)
        expected_desc = describe_fitted_preprocessor(fitted_pipeline).model_dump(mode="json")
        assert meta.preprocessing_metadata == expected_desc
        assert record.preprocessing_metadata == expected_desc

        # fit_mode is None for non-TabPFN models
        assert meta.fit_mode is None
        assert record.fit_mode is None
        assert effective_tabpfn_fit_mode(meta) is None

        # Calibration report for calibrated runs
        if meta.score_type == "calibrated":
            assert meta.calibration_method in ("platt", "isotonic")
            assert (run_dir / CALIBRATOR_FILENAME).is_file()
            assert record.calibration is not None
            assert record.calibration.score_type == "calibrated"
            assert record.calibration.selected_method == meta.calibration_method
        else:
            assert not (run_dir / CALIBRATOR_FILENAME).exists()

        # Selection consistency across experiment_record.json and evaluation.json
        if rid == selected_run_id:
            assert record.selected_for_test is True
            assert record.test_evaluation_count == 1
            assert record.test_metrics is not None
            assert record.test_confidence_intervals is not None
        else:
            assert record.selected_for_test is False
            assert record.test_evaluation_count == 0
            assert record.test_metrics is None


class _FakeTabPFN:
    def __init__(self, *, fit_mode: str = "fit_preprocessors") -> None:
        self.fit_mode = fit_mode
        self.classes_ = np.array([0, 1])

    def fit(self, X: Any, y: np.ndarray) -> _FakeTabPFN:
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        n = len(X)
        probs = np.linspace(0.1, 0.9, n)
        return np.column_stack([1.0 - probs, probs])


@pytest.mark.parametrize("fit_mode", ["fit_preprocessors", "fit_with_cache"])
def test_tabpfn_fit_mode_persisted_in_metadata_and_record(fit_mode: str) -> None:
    """TabPFN runs record fit_mode in both RunMetadata and ExperimentRecord."""
    df = pd.read_csv(FIXTURE_CSV)
    feats = [c for c in df.columns if c not in ("converted", "lead_id")]
    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=feats,
        seed=42,
    )
    fingerprint = DatasetFingerprint(sha256="a" * 64, rows=len(df), columns=len(df.columns))
    preprocessor = train_mod.build_preprocessor(
        "tabpfn", train_mod.build_preprocessing_config("tabpfn", split)
    )

    def fake_factory(*, seed: int, device: str) -> tuple[_FakeTabPFN, dict[str, Any]]:
        return (
            _FakeTabPFN(fit_mode=fit_mode),
            {"model_version": "v2", "fit_mode": fit_mode, "device": device, "random_state": seed},
        )

    run = train_tabpfn_run(
        split,
        preprocessor,
        dataset=fingerprint,
        prediction_moment="lead_created",
        primary_metric="pr_auc",
        k=20,
        calibrate=True,
        model_factory=fake_factory,
    )
    assert run.metadata.fit_mode == fit_mode
    assert run.experiment_record.fit_mode == fit_mode
    assert effective_tabpfn_fit_mode(run.metadata) == fit_mode
    legacy_tabpfn_meta = run.metadata.model_copy(update={"fit_mode": None})
    assert effective_tabpfn_fit_mode(legacy_tabpfn_meta) == DEFAULT_TABPFN_FIT_MODE


def test_nothing_marked_selected_without_evaluation_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Standalone runs and failed evaluation.json writes never leave a selected run behind."""
    # 1. Standalone helper never marks selected_for_test.
    df = pd.read_csv(FIXTURE_CSV)
    feats = [c for c in df.columns if c not in ("converted", "lead_id")]
    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=feats,
        seed=42,
    )
    fingerprint = DatasetFingerprint(sha256="b" * 64, rows=len(df), columns=len(df.columns))
    lr_preprocessor = train_mod.build_preprocessor(
        "logistic_regression", train_mod.build_preprocessing_config("logistic_regression", split)
    )
    standalone = train_logistic_regression_run(
        split,
        lr_preprocessor,
        dataset=fingerprint,
        prediction_moment="lead_created",
        primary_metric="pr_auc",
        k=20,
        calibrate=True,
    )
    assert standalone.experiment_record.selected_for_test is False
    assert standalone.experiment_record.test_metrics is None

    # 2. Failed evaluation.json write rolls back so no run stays marked selected.
    store, session_id, _ = _configured_session(tmp_path)

    def fail_eval_write(*args: Any, **kwargs: Any) -> None:
        raise OSError("simulated disk failure while writing evaluation.json")

    monkeypatch.setattr(train_mod, "save_evaluation_record", fail_eval_write)
    with pytest.raises(OSError, match="simulated disk failure"):
        train_models_job(
            {"session_id": session_id, "models": ["logistic_regression", "random_forest"]},
            lambda _p, _m: None,
            store=store,
        )

    eval_path = store.resolve_in_session(session_id, RUNS_DIRNAME, EVALUATION_FILENAME)
    assert not eval_path.exists()
    runs_root = store.resolve_in_session(session_id, RUNS_DIRNAME)
    if runs_root.is_dir():
        for rec_path in runs_root.glob(f"*/{EXPERIMENT_RECORD_FILENAME}"):
            rec = ExperimentRecord.model_validate_json(rec_path.read_bytes(), strict=True)
            assert rec.selected_for_test is False
