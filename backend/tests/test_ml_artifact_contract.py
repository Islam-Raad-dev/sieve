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
from app.core.errors import SessionCorrupted, ValidationFailed
from app.core.session_store import SessionStore
from app.data.preprocess import describe_fitted_preprocessor
from app.data.split_artifacts import FULL_ARTIFACT_FIELDS, SPLIT_FILENAME, load_split_artifact
from app.ml import contracts, legacy_compat
from app.ml.compare import compare_models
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
    save_run_artifacts,
    verify_run_split_level,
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
    assert parsed.split_level is None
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

        # Split ref, split_level, positive_label, effective class counts, dataset fingerprint
        assert meta.split_artifact_ref == f"runs/{rid}/split.json"
        assert record.split_artifact_ref == meta.split_artifact_ref
        assert meta.split_level == "full"
        assert record.split_level == "full"
        assert verify_run_split_level(store, session_id, rid) == "full"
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


def test_new_full_runs_persist_split_level_full_in_both_documents(tmp_path: Path) -> None:
    """New Full runs write split_level='full' in metadata.json and experiment_record.json."""
    store, session_id, _ = _configured_session(tmp_path)
    result = train_models_job(
        {"session_id": session_id, "models": ["logistic_regression", "random_forest"]},
        lambda _p, _m: None,
        store=store,
    )
    assert len(result["run_ids"]) == 2
    for rid in result["run_ids"]:
        run_dir = store.resolve_in_session(session_id, RUNS_DIRNAME, rid)
        raw_meta = json.loads((run_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
        raw_rec = json.loads((run_dir / EXPERIMENT_RECORD_FILENAME).read_text(encoding="utf-8"))
        assert raw_meta["split_level"] == "full"
        assert raw_rec["split_level"] == "full"
        assert verify_run_split_level(store, session_id, rid) == "full"

    comparison = compare_models(store, session_id)
    assert comparison.selected_model == result["selected_model"]

    # Non-Full standalone run leaves split_level as None (historical-compatible).
    df = pd.read_csv(FIXTURE_CSV)
    feats = [c for c in df.columns if c not in ("converted", "lead_id")]
    split = temporary_prepare_split(
        df, target_column="converted", positive_label="1", confirmed_features=feats, seed=42
    )
    fp = DatasetFingerprint(sha256="c" * 64, rows=len(df), columns=len(df.columns))
    lr_prep = train_mod.build_preprocessor(
        "logistic_regression", train_mod.build_preprocessing_config("logistic_regression", split)
    )
    standalone = train_logistic_regression_run(
        split,
        lr_prep,
        dataset=fp,
        prediction_moment="lead_created",
        primary_metric="pr_auc",
        k=20,
        calibrate=True,
    )
    assert standalone.metadata.split_level is None
    assert standalone.experiment_record.split_level is None


def test_declared_full_run_with_missing_full_split_fields_is_rejected(tmp_path: Path) -> None:
    """A run declared split_level='full' must never be accepted if Full split fields are missing."""
    store, session_id, _ = _configured_session(tmp_path)
    result = train_models_job(
        {"session_id": session_id, "models": ["logistic_regression"]},
        lambda _p, _m: None,
        store=store,
    )
    rid = result["run_ids"][0]
    run_dir = store.resolve_in_session(session_id, RUNS_DIRNAME, rid)
    split_path = run_dir / SPLIT_FILENAME
    meta_path = run_dir / METADATA_FILENAME
    original_split = split_path.read_text(encoding="utf-8")
    original_meta = meta_path.read_text(encoding="utf-8")

    # 1. Strip all Full-only fields from split.json so it parses as a valid outer-only v2 split.
    outer_only_split = json.loads(original_split)
    for field in FULL_ARTIFACT_FIELDS:
        outer_only_split.pop(field, None)
    split_path.write_text(json.dumps(outer_only_split), encoding="utf-8")
    loaded_split = load_split_artifact(store, session_id, rid)
    assert loaded_split.calibration is None and loaded_split.effective_partition_sizes is None
    with pytest.raises(SessionCorrupted, match="split_level='full'"):
        verify_run_split_level(store, session_id, rid)
    with pytest.raises(SessionCorrupted, match="split_level='full'"):
        compare_models(store, session_id)

    # 2. Remove effective_partition_sizes alone from split.json -> rejected.
    partial_split = json.loads(original_split)
    partial_split.pop("effective_partition_sizes", None)
    split_path.write_text(json.dumps(partial_split), encoding="utf-8")
    with pytest.raises(SessionCorrupted):
        verify_run_split_level(store, session_id, rid)
    with pytest.raises(SessionCorrupted):
        compare_models(store, session_id)

    # 3. Restore split.json, but strip calibration/selection counts from metadata.json -> rejected.
    split_path.write_text(original_split, encoding="utf-8")
    degraded_meta = json.loads(original_meta)
    degraded_meta["split_class_balance"] = {
        k: v
        for k, v in degraded_meta["split_class_balance"].items()
        if k not in ("calibration", "selection")
    }
    meta_path.write_text(json.dumps(degraded_meta), encoding="utf-8")
    with pytest.raises(SessionCorrupted, match="split_level='full'"):
        verify_run_split_level(store, session_id, rid)
    with pytest.raises(SessionCorrupted, match="split_level='full'"):
        compare_models(store, session_id)


def test_historical_outer_only_control_without_split_level_still_passes(tmp_path: Path) -> None:
    """A valid historical outer-only run (split_level absent, no Full fields) still loads."""
    store, session_id, _ = _configured_session(tmp_path)
    result = train_models_job(
        {"session_id": session_id, "models": ["logistic_regression"]},
        lambda _p, _m: None,
        store=store,
    )
    rid = result["run_ids"][0]
    run_dir = store.resolve_in_session(session_id, RUNS_DIRNAME, rid)

    # Convert persisted run to historical outer-only format: omit split_level & Full fields.
    meta_doc = json.loads((run_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    meta_doc.pop("split_level", None)
    meta_doc["split_class_balance"] = {
        k: v
        for k, v in meta_doc["split_class_balance"].items()
        if k not in ("calibration", "selection")
    }
    (run_dir / METADATA_FILENAME).write_text(json.dumps(meta_doc), encoding="utf-8")

    rec_doc = json.loads((run_dir / EXPERIMENT_RECORD_FILENAME).read_text(encoding="utf-8"))
    rec_doc.pop("split_level", None)
    rec_doc["split_class_balance"] = {
        k: v
        for k, v in rec_doc["split_class_balance"].items()
        if k not in ("calibration", "selection")
    }
    (run_dir / EXPERIMENT_RECORD_FILENAME).write_text(json.dumps(rec_doc), encoding="utf-8")

    split_doc = json.loads((run_dir / SPLIT_FILENAME).read_text(encoding="utf-8"))
    for field in FULL_ARTIFACT_FIELDS:
        split_doc.pop(field, None)
    (run_dir / SPLIT_FILENAME).write_text(json.dumps(split_doc), encoding="utf-8")

    parsed_meta = RunMetadata.model_validate_json(
        (run_dir / METADATA_FILENAME).read_bytes(), strict=True
    )
    parsed_rec = ExperimentRecord.model_validate_json(
        (run_dir / EXPERIMENT_RECORD_FILENAME).read_bytes(), strict=True
    )
    assert parsed_meta.split_level is None
    assert parsed_rec.split_level is None
    assert verify_run_split_level(store, session_id, rid) is None
    comparison = compare_models(store, session_id)
    assert comparison.selected_model == "logistic_regression"


@pytest.mark.parametrize(
    ("meta_level", "rec_level"),
    [("full", "outer"), ("outer", "full"), ("full", None), (None, "full")],
)
def test_split_level_mismatch_between_metadata_and_experiment_record_rejected(
    tmp_path: Path, meta_level: str | None, rec_level: str | None
) -> None:
    """Any split_level disagreement between metadata.json and experiment_record.json is rejected."""
    store, session_id, _ = _configured_session(tmp_path)
    result = train_models_job(
        {"session_id": session_id, "models": ["logistic_regression"]},
        lambda _p, _m: None,
        store=store,
    )
    rid = result["run_ids"][0]
    run_dir = store.resolve_in_session(session_id, RUNS_DIRNAME, rid)

    meta_doc = json.loads((run_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    rec_doc = json.loads((run_dir / EXPERIMENT_RECORD_FILENAME).read_text(encoding="utf-8"))
    meta_doc["split_level"] = meta_level
    rec_doc["split_level"] = rec_level
    (run_dir / METADATA_FILENAME).write_text(json.dumps(meta_doc), encoding="utf-8")
    (run_dir / EXPERIMENT_RECORD_FILENAME).write_text(json.dumps(rec_doc), encoding="utf-8")

    with pytest.raises(SessionCorrupted, match="mismatched split_level"):
        verify_run_split_level(store, session_id, rid)
    with pytest.raises(SessionCorrupted, match="mismatched split_level"):
        compare_models(store, session_id)

    # save_run_artifacts also refuses writing mismatched split_level values.
    parsed_meta = RunMetadata.model_validate(meta_doc)
    parsed_rec = ExperimentRecord.model_validate(rec_doc)
    model = joblib.load(run_dir / "model.joblib")
    pipeline = joblib.load(run_dir / PIPELINE_FILENAME)
    with pytest.raises(ValidationFailed, match="agree on split_level"):
        save_run_artifacts(
            store,
            session_id,
            rid,
            model=model,
            pipeline=pipeline,
            metadata=parsed_meta,
            experiment_record=parsed_rec,
        )
