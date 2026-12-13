"""Regression tests for wiring A3 training to A2's T-016 split (T-019, T-020, T-024, T-046).

Verifies that production `train_models_job` and `POST /api/v1/sessions/{id}/train`:
- use A2's `prepare_split` / `prepare_run_split` (never `temporary_prepare_split`),
- pass the exact same shared split (including 50/50 calibration/selection partition) to every model,
- persist v2 `runs/<run_id>/split.json` provenance for every trained run so A4 can recover
  exact validation rows via A2's `load_validation_rows`,
- leave zero orphan `runs/<run_id>/split.json` artifacts on failed gates, skipped models, or
  cross-partition duplicates, and
- connect end to end with A2's `load_validation_rows` and A4's scoring and SHAP services.
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from app.config.thresholds import get_thresholds
from app.core.errors import ValidationFailed
from app.core.export import build_report
from app.data.eda import run_eda
from app.data.split import SplitRatios, fingerprint_dataframe
from app.data.split_artifacts import (
    SPLIT_FILENAME,
    load_effective_rows,
    load_split_artifact,
    load_validation_rows,
    save_split_artifact,
)
from app.data.split_prepared import prepare_run_split, prepare_split
from app.data.upload import parse_csv
from app.explain.shap_explain import compute_grouped_shap, global_importance, local_contributions
from app.main import create_app
from app.ml.compare import compare_models
from app.ml.contracts import (
    DEFAULT_TABPFN_FIT_MODE,
    PreparedSplit,
    RunMetadata,
    effective_tabpfn_fit_mode,
    temporary_build_preprocessor,
    temporary_prepare_split,
)
from app.ml.storage import (
    BASELINES_FILENAME,
    EVALUATION_FILENAME,
    EXPERIMENT_RECORD_FILENAME,
    METADATA_FILENAME,
    MODEL_FILENAME,
    PIPELINE_FILENAME,
    RUNS_DIRNAME,
    atomic_write_joblib,
    list_run_ids,
    load_baselines_record,
    load_calibrator,
    load_experiment_record,
    load_run_metadata,
    save_run_artifacts,
)
from app.ml.train import (
    train_logistic_regression_run,
    train_models_job,
    train_random_forest_run,
    train_tabpfn_run,
    train_xgboost_run,
)
from app.schemas.experiment import DatasetFingerprint, ExperimentRecord
from app.schemas.workflow import SessionConfigResponse, TrainRequest
from app.scoring.loader import RunBundle
from app.scoring.score import score_frame, validate_scoring_frame

_SMALL_THRESHOLDS = get_thresholds().model_copy(
    update={"min_split_class_count": 2, "min_split_groups": 2}
)


class _DataFrameAwareFakeTabPFN:
    """Deterministic fake classifier accepting A2 T-015 TabPFN DataFrames with categoricals."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.fit_mode = DEFAULT_TABPFN_FIT_MODE
        self._lr = LogisticRegression(C=0.5, max_iter=500, random_state=seed)
        self.classes_ = np.array([0, 1], dtype=np.int64)

    @staticmethod
    def _encode(X: object) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            cols = []
            for name in X.columns:
                series = X[name]
                if isinstance(series.dtype, pd.CategoricalDtype):
                    cols.append(series.cat.codes.to_numpy(dtype=np.float64))
                else:
                    cols.append(
                        np.nan_to_num(
                            pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64),
                            nan=0.0,
                        )
                    )
            return np.column_stack(cols)
        return np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0)

    def fit(self, X: object, y: np.ndarray) -> _DataFrameAwareFakeTabPFN:
        self._lr.fit(self._encode(X), y)
        self.classes_ = self._lr.classes_
        return self

    def predict_proba(self, X: object) -> np.ndarray:
        return self._lr.predict_proba(self._encode(X))


def _fake_tabpfn_factory(*, seed: int, device: str):
    return (
        _DataFrameAwareFakeTabPFN(seed=seed),
        {
            "model_version": "v2",
            "device": device,
            "fit_mode": DEFAULT_TABPFN_FIT_MODE,
            "random_state": seed,
        },
    )


def _configure_session(
    store,
    csv_bytes: bytes,
    features: list[str],
    *,
    group_column: str | None = None,
    time_column: str | None = None,
) -> str:
    session = store.create(csv_bytes)
    meta = store.load(session.session_id)
    cfg = SessionConfigResponse(
        session_id=session.session_id,
        updated_at=meta.created_at,
        target_column="converted",
        positive_label="1",
        prediction_moment="after first contact, before demo",
        confirmed_features=features,
        primary_metric="pr_auc",
        k=10,
        group_column=group_column,
        time_column=time_column,
    )
    store.save_metadata(meta.model_copy(update={"config": cfg.model_dump(mode="json")}))
    return session.session_id


def test_successful_training_persists_active_eda_cohort(store, fixture_bytes):
    session_id = _configure_session(
        store,
        fixture_bytes("clean_leads.csv"),
        ["industry", "pages_visited", "emails_opened"],
    )

    result = train_models_job(
        {"session_id": session_id, "models": ["logistic_regression"], "seed": 42},
        lambda _progress, _message: None,
        store=store,
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
    )

    active = store.load(session_id).active_eda_cohort
    assert active is not None
    assert active["run_id"] == result["selected_run_id"]
    assert active["split_artifact_ref"] == (
        f"runs/{result['selected_run_id']}/{SPLIT_FILENAME}"
    )
    assert active["dataset_sha256"]

    report = run_eda(store, session_id)
    assert report.session_id == session_id
    assert report.analysis_status == "suppressed"
    assert report.provenance["run_id"] == result["selected_run_id"]


def test_production_training_uses_a2_shared_split_for_every_model_and_never_calls_temporary_split(
    store, fixture_bytes, monkeypatch
):
    raw = fixture_bytes("clean_leads.csv")
    original = parse_csv(raw)
    features = [
        "industry",
        "company_size",
        "lead_source",
        "country",
        "pages_visited",
        "emails_opened",
        "days_since_first_touch",
    ]
    session_id = _configure_session(store, raw, features)

    def _forbidden_temp_split(*args, **kwargs):
        pytest.fail("Production training must use A2 split, not temporary_prepare_split.")

    monkeypatch.setattr("app.ml.contracts.temporary_prepare_split", _forbidden_temp_split)

    seen_splits: dict[str, PreparedSplit] = {}

    def _wrap(model_name: str, fn):
        def _wrapped(prepared: PreparedSplit, *args, **kwargs):
            seen_splits[model_name] = prepared
            return fn(prepared, *args, **kwargs)

        return _wrapped

    monkeypatch.setattr(
        "app.ml.train._MODEL_TRAINERS",
        {
            "logistic_regression": _wrap("logistic_regression", train_logistic_regression_run),
            "random_forest": _wrap("random_forest", train_random_forest_run),
            "xgboost": _wrap("xgboost", train_xgboost_run),
        },
    )
    monkeypatch.setattr("app.ml.train.train_tabpfn_run", _wrap("tabpfn", train_tabpfn_run))

    result = train_models_job(
        {"session_id": session_id, "models": TrainRequest().models, "seed": 42},
        lambda _p, _m: None,
        store=store,
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
        tabpfn_factory=_fake_tabpfn_factory,
    )

    assert len(result["run_ids"]) == 4
    assert set(seen_splits) == {"logistic_regression", "random_forest", "xgboost", "tabpfn"}

    # Regression check: every model received the exact same shared split instance & indices.
    ref_split = seen_splits["logistic_regression"]
    for model_name, model_split in seen_splits.items():
        assert model_split is ref_split, f"{model_name} did not share the same PreparedSplit"

    expected_fp = fingerprint_dataframe(original)
    artifacts = []
    for entry in result["models"]:
        assert entry["status"] == "ok"
        run_id = entry["run_id"]
        assert entry["split_artifact_ref"] == f"runs/{run_id}/{SPLIT_FILENAME}"

        run_dir = store.resolve_in_session(session_id, RUNS_DIRNAME, run_id)
        assert (run_dir / SPLIT_FILENAME).is_file()

        # Durable per-run provenance marker in both metadata.json and experiment_record.json.
        expected_ref = f"runs/{run_id}/{SPLIT_FILENAME}"
        strict_meta = RunMetadata.model_validate_json(
            (run_dir / METADATA_FILENAME).read_bytes(), strict=True
        )
        strict_record = ExperimentRecord.model_validate_json(
            (run_dir / EXPERIMENT_RECORD_FILENAME).read_bytes(), strict=True
        )
        assert strict_meta.split_artifact_ref == expected_ref
        assert strict_record.split_artifact_ref == expected_ref

        artifact = load_split_artifact(store, session_id, run_id)
        assert artifact.schema_version == 2
        assert artifact.run_id == run_id
        assert artifact.dataset == strict_record.dataset
        assert artifact.source_dataframe_sha256 == expected_fp
        assert artifact.split_strategy == "stratified"
        assert artifact.seed == 42
        assert artifact.train == ref_split.train_indices
        assert artifact.valid == ref_split.valid_indices
        assert artifact.test == ref_split.test_indices
        assert ref_split.cal_indices is not None and ref_split.sel_indices is not None
        assert set(ref_split.cal_indices) | set(ref_split.sel_indices) == set(artifact.valid)
        assert set(ref_split.cal_indices).isdisjoint(set(ref_split.sel_indices))
        assert set(artifact.valid).isdisjoint(set(artifact.test))
        assert set(artifact.valid).isdisjoint(set(artifact.train))
        artifacts.append(artifact)

        # A4 recovery via A2 load_validation_rows returns the exact original validation rows.
        recovered = load_validation_rows(store, session_id, run_id)
        pd.testing.assert_frame_equal(recovered, original.iloc[artifact.valid])
        pd.testing.assert_frame_equal(recovered[features].reset_index(drop=True), ref_split.X_valid)
        pipe = joblib.load(run_dir / PIPELINE_FILENAME)
        model = joblib.load(run_dir / MODEL_FILENAME)
        probs = model.predict_proba(pipe.transform(recovered[features]))[:, -1]
        assert probs.shape == (len(recovered),)
        assert np.all((probs >= 0.0) & (probs <= 1.0))

    # All 4 models share identical persisted split row indices.
    for art in artifacts[1:]:
        assert art.train == artifacts[0].train
        assert art.valid == artifacts[0].valid
        assert art.test == artifacts[0].test
        assert art.excluded_positions == artifacts[0].excluded_positions


@pytest.mark.parametrize(
    ("fixture_name", "extra_cfg", "expected_strategy"),
    [
        ("clean_leads.csv", {}, "stratified"),
        (
            "duplicate_entities.csv",
            {
                "group_column": "account_id",
                "acknowledged_warnings": ["DUPLICATE_IDS:lead_id", "DUPLICATE_ROWS:dataset"],
            },
            "group",
        ),
        ("clean_leads.csv", {"time_column": "created_at"}, "chronological"),
    ],
)
def test_train_api_persists_v2_split_artifacts_across_strategies(
    settings, fixture_bytes, fixture_name: str, extra_cfg: dict, expected_strategy: str
):
    raw = fixture_bytes(fixture_name)
    original = parse_csv(raw)
    features = ["industry", "company_size", "pages_visited", "emails_opened"]

    with TestClient(create_app(settings, _SMALL_THRESHOLDS)) as client:
        state = client.app.state.sieve
        up = client.post("/api/v1/sessions", files={"file": (fixture_name, raw, "text/csv")})
        assert up.status_code == 201, up.text
        sid = up.json()["session_id"]

        cfg = client.put(
            f"/api/v1/sessions/{sid}/config",
            json={
                "target_column": "converted",
                "positive_label": "1",
                "prediction_moment": "before demo",
                "confirmed_features": features,
                "primary_metric": "pr_auc",
                **extra_cfg,
            },
        )
        assert cfg.status_code == 200, cfg.text

        res = client.post(
            f"/api/v1/sessions/{sid}/train",
            json={"models": ["logistic_regression", "random_forest"], "seed": 42},
        )
        assert res.status_code == 202, res.text
        job_id = res.json()["job_id"]
        state.jobs.wait(job_id, timeout=20)
        job = client.get(f"/api/v1/sessions/{sid}/jobs/{job_id}").json()
        assert job["status"] == "SUCCEEDED", job
        assert job["result"]["split_strategy"] == expected_strategy

        artifacts = []
        for entry in job["result"]["models"]:
            run_id = entry["run_id"]
            assert entry["split_artifact_ref"] == f"runs/{run_id}/{SPLIT_FILENAME}"
            artifact = load_split_artifact(state.store, sid, run_id)
            assert artifact.schema_version == 2
            assert artifact.split_strategy == expected_strategy
            assert artifact.group_column == extra_cfg.get("group_column")
            assert artifact.time_column == extra_cfg.get("time_column")
            recovered = load_validation_rows(state.store, sid, run_id)
            pd.testing.assert_frame_equal(recovered, original.iloc[artifact.valid])
            artifacts.append(artifact)

        assert artifacts[0].train == artifacts[1].train
        assert artifacts[0].valid == artifacts[1].valid
        assert artifacts[0].test == artifacts[1].test

        if expected_strategy == "group":
            train_g = set(original.iloc[artifacts[0].train]["account_id"])
            valid_g = set(original.iloc[artifacts[0].valid]["account_id"])
            test_g = set(original.iloc[artifacts[0].test]["account_id"])
            assert train_g.isdisjoint(valid_g)
            assert train_g.isdisjoint(test_g)
            assert valid_g.isdisjoint(test_g)
        elif expected_strategy == "chronological":
            times = pd.to_datetime(original["created_at"], utc=True)
            assert times.iloc[artifacts[0].train].max() < times.iloc[artifacts[0].valid].min()
            assert times.iloc[artifacts[0].valid].max() < times.iloc[artifacts[0].test].min()


def test_chronological_split_normalizes_mixed_timezone_offsets_with_a2(store):
    rng = np.random.default_rng(19)
    n = 120
    dates = pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")
    mixed_ts = [
        d.tz_convert("Etc/GMT-3" if i % 2 else "UTC").isoformat() for i, d in enumerate(dates)
    ]
    y = np.array([i % 2 for i in range(n)], dtype=np.int64)
    df = pd.DataFrame(
        {
            "lead_id": [f"lead_{i:04d}" for i in range(n)],
            "created_at": mixed_ts,
            "signal": y * 4.0 + rng.normal(0.0, 1.0, size=n),
            "converted": y,
        }
    )
    raw = df.to_csv(index=False).encode("utf-8")
    session_id = _configure_session(store, raw, ["signal"], time_column="created_at")

    result = train_models_job(
        {"session_id": session_id, "models": ["logistic_regression"], "seed": 42},
        lambda _p, _m: None,
        store=store,
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
    )
    run_id = result["run_ids"][0]
    artifact = load_split_artifact(store, session_id, run_id)
    assert artifact.split_strategy == "chronological"
    assert artifact.time_column == "created_at"
    assert len(load_validation_rows(store, session_id, run_id)) == len(artifact.valid)


def test_failed_gate_skipped_models_and_duplicates_leave_no_orphan_split_artifacts(
    store, fixture_bytes, monkeypatch
):
    # 1. Default sufficiency gate failure leaves zero run directories or split.json files.
    sid_gate = _configure_session(
        store,
        fixture_bytes("clean_leads.csv"),
        ["industry", "pages_visited", "emails_opened"],
    )
    with pytest.raises(ValidationFailed, match="Insufficient data|insufficient"):
        train_models_job(
            {"session_id": sid_gate, "models": ["logistic_regression"], "seed": 42},
            lambda _p, _m: None,
            store=store,
            thresholds=get_thresholds(),
            enforce_sufficiency_gate=True,
        )
    assert list_run_ids(store, sid_gate) == []
    runs_dir_gate = store.resolve_in_session(sid_gate, RUNS_DIRNAME)
    assert not list(runs_dir_gate.glob(f"*/{SPLIT_FILENAME}"))

    # 2. Skipped TabPFN leaves no split.json for TabPFN while trained LR gets split.json.
    monkeypatch.setattr(
        "app.ml.train.tabpfn_status",
        lambda: (False, "TabPFN v2 weights are not cached locally."),
    )
    sid_skip = _configure_session(
        store,
        fixture_bytes("clean_leads.csv"),
        ["industry", "pages_visited", "emails_opened"],
    )
    res_skip = train_models_job(
        {"session_id": sid_skip, "models": ["logistic_regression", "tabpfn"], "seed": 42},
        lambda _p, _m: None,
        store=store,
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
    )
    assert len(res_skip["run_ids"]) == 1
    assert list_run_ids(store, sid_skip) == res_skip["run_ids"]
    tabpfn_entry = next(m for m in res_skip["models"] if m["model_name"] == "tabpfn")
    assert tabpfn_entry["status"] == "skipped"
    assert "split_artifact_ref" not in tabpfn_entry

    # 3. TabPFN-only skipped job leaves zero run folders and zero split.json files.
    sid_only = _configure_session(
        store,
        fixture_bytes("clean_leads.csv"),
        ["industry", "pages_visited", "emails_opened"],
    )
    res_only = train_models_job(
        {"session_id": sid_only, "models": ["tabpfn"], "seed": 42},
        lambda _p, _m: None,
        store=store,
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
    )
    assert res_only["run_ids"] == []
    assert list_run_ids(store, sid_only) == []

    # 4. Exact duplicate rows across partitions under stratified split rejected by A2 cleanly.
    dup_df = pd.DataFrame(
        {
            "signal": [1.0, 2.0] * 40,
            "converted": [0, 1] * 40,
        }
    )
    sid_dup = _configure_session(store, dup_df.to_csv(index=False).encode("utf-8"), ["signal"])
    with pytest.raises(ValidationFailed, match="duplicate rows"):
        train_models_job(
            {"session_id": sid_dup, "models": ["logistic_regression"], "seed": 42},
            lambda _p, _m: None,
            store=store,
            thresholds=_SMALL_THRESHOLDS,
            enforce_sufficiency_gate=True,
        )
    assert list_run_ids(store, sid_dup) == []


def test_end_to_end_a3_train_to_a2_validation_rows_to_a4_scoring_and_shap(settings, fixture_bytes):
    """Smoke-check training -> persisted A2 split -> A4 scoring & grouped SHAP."""
    raw = fixture_bytes("clean_leads.csv")
    features = [
        "industry",
        "company_size",
        "lead_source",
        "pages_visited",
        "emails_opened",
        "days_since_first_touch",
    ]
    with TestClient(create_app(settings, _SMALL_THRESHOLDS)) as client:
        state = client.app.state.sieve
        up = client.post("/api/v1/sessions", files={"file": ("clean_leads.csv", raw, "text/csv")})
        assert up.status_code == 201
        sid = up.json()["session_id"]

        cfg = client.put(
            f"/api/v1/sessions/{sid}/config",
            json={
                "target_column": "converted",
                "positive_label": "1",
                "prediction_moment": "after first contact, before demo",
                "confirmed_features": features,
                "primary_metric": "pr_auc",
                "k": 10,
            },
        )
        assert cfg.status_code == 200

        res = client.post(
            f"/api/v1/sessions/{sid}/train",
            json={"models": ["logistic_regression"], "seed": 42},
        )
        assert res.status_code == 202
        job_id = res.json()["job_id"]
        state.jobs.wait(job_id, timeout=20)
        job = client.get(f"/api/v1/sessions/{sid}/jobs/{job_id}").json()
        assert job["status"] == "SUCCEEDED", job
        run_id = job["result"]["run_ids"][0]

        # Recover exact validation rows strictly through A2's saved v2 split artifact.
        val_rows = load_validation_rows(state.store, sid, run_id)
        val_features = val_rows[features].reset_index(drop=True)

        run_dir = state.store.resolve_in_session(sid, RUNS_DIRNAME, run_id)
        metadata = load_run_metadata(state.store, sid, run_id)
        record = load_experiment_record(state.store, sid, run_id)
        calibrator = (
            load_calibrator(state.store, sid, run_id)
            if metadata.score_type == "calibrated"
            else None
        )
        bundle = RunBundle(
            model=joblib.load(run_dir / MODEL_FILENAME),
            pipeline=joblib.load(run_dir / PIPELINE_FILENAME),
            calibrator=calibrator,
            metadata=metadata,
        )

        # A4 SHAP global + local + grouped additivity on A2-recovered validation rows.
        ranking = global_importance(bundle, val_features, val_features)
        assert len(ranking) == len(features)
        assert {name for name, _ in ranking} == set(features)

        grouped = compute_grouped_shap(bundle, val_features, val_features.iloc[:5])
        transformed = bundle.pipeline.transform(val_features.iloc[:5])
        np.testing.assert_allclose(
            grouped.base_value + grouped.values.sum(axis=1),
            bundle.model.decision_function(transformed),
            atol=1e-6,
            rtol=0,
        )

        local = local_contributions(bundle, val_features, val_features.iloc[[0]])
        assert 0.0 <= local["score"] <= 1.0
        assert len(local["contributions"]) == len(features)

        # A4 scoring on new leads (using validation rows without target as unseen-style sample).
        scoring_bundle = (
            bundle
            if metadata.score_type == "relative"
            else RunBundle(
                model=bundle.model,
                pipeline=bundle.pipeline,
                calibrator=None,
                metadata=metadata.model_copy(
                    update={"score_type": "relative", "calibration_method": "uncalibrated"}
                ),
            )
        )
        validated, findings = validate_scoring_frame(val_features.head(5), scoring_bundle)
        scored = score_frame(validated, scoring_bundle)
        assert len(scored.scores) == 5
        assert len(scored.order) == 5
        assert np.all((scored.scores >= 0.0) & (scored.scores <= 1.0))
        assert scored.score_kind == "relative_score"
        assert record.run_id == run_id
        assert metadata.split_artifact_ref == f"runs/{run_id}/{SPLIT_FILENAME}"
        assert record.split_artifact_ref == f"runs/{run_id}/{SPLIT_FILENAME}"
        assert all(f.severity != "BLOCKER" for f in findings)


def test_split_artifact_ref_marker_legacy_compat_and_save_run_artifacts_guards(
    store, fixture_bytes
):
    raw = fixture_bytes("clean_leads.csv")
    df = parse_csv(raw)
    features = ["industry", "pages_visited", "emails_opened"]
    session_id = _configure_session(store, raw, features)

    split = prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=42,
    )
    run_id = "run_lr_marker_test01"
    trained = train_logistic_regression_run(
        split,
        temporary_build_preprocessor(
            "logistic_regression", split.numeric_columns, split.categorical_columns
        ),
        dataset=DatasetFingerprint(sha256="a" * 64, rows=len(df), columns=df.shape[1]),
        prediction_moment="before demo",
        primary_metric="pr_auc",
        k=5,
        run_id=run_id,
    )

    # Legacy JSON omitting split_artifact_ref validates under strict=True with None.
    meta_dict = trained.metadata.model_dump(mode="json")
    rec_dict = trained.experiment_record.model_dump(mode="json")
    meta_dict.pop("split_artifact_ref", None)
    rec_dict.pop("split_artifact_ref", None)
    assert (
        RunMetadata.model_validate_json(json.dumps(meta_dict), strict=True).split_artifact_ref
        is None
    )
    assert (
        ExperimentRecord.model_validate_json(json.dumps(rec_dict), strict=True).split_artifact_ref
        is None
    )

    expected_ref = f"{RUNS_DIRNAME}/{run_id}/{SPLIT_FILENAME}"
    # Mismatched metadata vs experiment_record marker is rejected before writing binaries.
    with pytest.raises(ValidationFailed, match="agree on split_artifact_ref"):
        save_run_artifacts(
            store,
            session_id,
            run_id,
            model=trained.model,
            pipeline=trained.pipeline,
            metadata=trained.metadata.model_copy(update={"split_artifact_ref": expected_ref}),
            experiment_record=trained.experiment_record,
        )
    assert not store.resolve_in_session(session_id, RUNS_DIRNAME, run_id, MODEL_FILENAME).exists()

    # Wrong run reference path is rejected before writing binaries.
    wrong_ref = f"{RUNS_DIRNAME}/run_lr_other_run001/{SPLIT_FILENAME}"
    with pytest.raises(ValidationFailed, match="this run's persisted split.json"):
        save_run_artifacts(
            store,
            session_id,
            run_id,
            model=trained.model,
            pipeline=trained.pipeline,
            metadata=trained.metadata.model_copy(update={"split_artifact_ref": wrong_ref}),
            experiment_record=trained.experiment_record.model_copy(
                update={"split_artifact_ref": wrong_ref}
            ),
        )
    assert not store.resolve_in_session(session_id, RUNS_DIRNAME, run_id, MODEL_FILENAME).exists()

    # Declaring split_artifact_ref when split.json is absent on disk is rejected.
    with pytest.raises(ValidationFailed, match="must exist before saving"):
        save_run_artifacts(
            store,
            session_id,
            run_id,
            model=trained.model,
            pipeline=trained.pipeline,
            metadata=trained.metadata.model_copy(update={"split_artifact_ref": expected_ref}),
            experiment_record=trained.experiment_record.model_copy(
                update={"split_artifact_ref": expected_ref}
            ),
        )
    assert not store.resolve_in_session(session_id, RUNS_DIRNAME, run_id, MODEL_FILENAME).exists()


@pytest.mark.parametrize("inject_at", ["during_fit", "inside_prepare_run_split_toctou"])
def test_blank_line_csv_modification_during_training_rejects_and_leaves_no_artifacts(
    store, fixture_bytes, monkeypatch, inject_at: str
):
    """Appending a blank line preserves parsed-frame hash but changes raw-byte SHA-256."""
    raw = fixture_bytes("clean_leads.csv")
    features = ["industry", "pages_visited", "emails_opened"]
    session_id = _configure_session(store, raw, features)
    dataset_path = store.dataset_path(session_id)

    # Confirm the exact probe premise: appending a blank line leaves parsed-frame hash identical.
    assert fingerprint_dataframe(parse_csv(raw)) == fingerprint_dataframe(parse_csv(raw + b"\n"))

    if inject_at == "during_fit":
        orig_lr = train_logistic_regression_run

        def _mutating_lr(*args, **kwargs):
            out = orig_lr(*args, **kwargs)
            dataset_path.write_bytes(raw + b"\n")
            return out

        monkeypatch.setattr(
            "app.ml.train._MODEL_TRAINERS",
            {"logistic_regression": _mutating_lr},
        )
    else:
        mutated = False

        def _racy_save_split_artifact(*args, **kwargs):
            nonlocal mutated
            if not mutated:
                # Simulates a TOCTOU edit right after the pre-check and before split persistence.
                dataset_path.write_bytes(raw + b"\n")
                mutated = True
            return save_split_artifact(*args, **kwargs)

        monkeypatch.setattr("app.ml.train.save_split_artifact", _racy_save_split_artifact)

    with pytest.raises(ValidationFailed, match="changed during training|fingerprint"):
        train_models_job(
            {"session_id": session_id, "models": ["logistic_regression"], "seed": 42},
            lambda _p, _m: None,
            store=store,
            thresholds=_SMALL_THRESHOLDS,
            enforce_sufficiency_gate=True,
        )

    assert list_run_ids(store, session_id) == []
    runs_dir = store.resolve_in_session(session_id, RUNS_DIRNAME)
    assert not list(runs_dir.glob(f"*/{SPLIT_FILENAME}"))
    assert not (runs_dir / EVALUATION_FILENAME).exists()
    assert not (runs_dir / BASELINES_FILENAME).exists()


def test_infeasible_inner_validation_partition_rejected_safely_without_artifacts(store):
    """When A2's outer split yields a validation set that cannot split 50/50, fail safely."""
    # 3 distinct groups -> A2 outer split gives 1 group to valid -> inner 50/50 must reject.
    df_group = pd.DataFrame(
        {
            "lead_id": [f"lead_{i:03d}" for i in range(60)],
            "account_id": [f"g{i // 20}" for i in range(60)],
            "signal": [float(i) for i in range(60)],
            "converted": [i % 2 for i in range(60)],
        }
    )
    sid_group = _configure_session(
        store,
        df_group.to_csv(index=False).encode("utf-8"),
        ["signal"],
        group_column="account_id",
    )
    with pytest.raises(ValidationFailed) as grp_exc:
        train_models_job(
            {"session_id": sid_group, "models": ["logistic_regression"], "seed": 42},
            lambda _p, _m: None,
            store=store,
            thresholds=_SMALL_THRESHOLDS,
            enforce_sufficiency_gate=True,
        )
    assert grp_exc.value.code == "VALIDATION_ERROR"
    assert grp_exc.value.status_code == 422
    assert list_run_ids(store, sid_group) == []

    # 3 distinct timestamps -> A2 outer split puts 1 timestamp in valid -> inner 50/50 must reject.
    df_time = pd.DataFrame(
        {
            "lead_id": [f"lead_{i:03d}" for i in range(60)],
            "created_at": ["2025-01-01"] * 36 + ["2025-01-02"] * 12 + ["2025-01-03"] * 12,
            "signal": [float(i) for i in range(60)],
            "converted": [i % 2 for i in range(60)],
        }
    )
    sid_time = _configure_session(
        store,
        df_time.to_csv(index=False).encode("utf-8"),
        ["signal"],
        time_column="created_at",
    )
    with pytest.raises(ValidationFailed) as time_exc:
        train_models_job(
            {"session_id": sid_time, "models": ["logistic_regression"], "seed": 42},
            lambda _p, _m: None,
            store=store,
            thresholds=_SMALL_THRESHOLDS,
            enforce_sufficiency_gate=True,
        )
    assert time_exc.value.code == "VALIDATION_ERROR"
    assert time_exc.value.status_code == 422
    assert list_run_ids(store, sid_time) == []


@pytest.mark.parametrize(
    ("case_name", "expected_ratios"),
    [
        ("partial_plain", {"train": 0.6, "valid": 0.2, "test": 0.2}),
        ("partial_with_ratios", {"train": 0.5, "valid": 0.3, "test": 0.2}),
        ("functools_wraps", {"train": 0.6, "valid": 0.2, "test": 0.2}),
        ("mock_wraps", {"train": 0.6, "valid": 0.2, "test": 0.2}),
    ],
)
def test_wrapped_a2_split_builder_persists_split_and_sets_reference(
    store, fixture_bytes, case_name: str, expected_ratios: dict[str, float]
):
    """partial() and wrapped A2 split builders must still save split.json and set references."""
    raw = fixture_bytes("clean_leads.csv")
    original = parse_csv(raw)
    features = ["industry", "company_size", "pages_visited", "emails_opened"]
    session_id = _configure_session(store, raw, features)

    if case_name == "partial_plain":
        builder = functools.partial(prepare_split)
    elif case_name == "partial_with_ratios":
        builder = functools.partial(prepare_split, ratios=SplitRatios(0.5, 0.3, 0.2))
    elif case_name == "functools_wraps":

        @functools.wraps(prepare_split)
        def _wrapped(*args, **kwargs):
            return prepare_split(*args, **kwargs)

        builder = _wrapped
    else:
        builder = Mock(wraps=prepare_split)

    result = train_models_job(
        {"session_id": session_id, "models": ["logistic_regression"], "seed": 42},
        lambda _p, _m: None,
        store=store,
        split_builder=builder,
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
    )

    assert len(result["run_ids"]) == 1
    run_id = result["run_ids"][0]
    expected_ref = f"{RUNS_DIRNAME}/{run_id}/{SPLIT_FILENAME}"

    entry = result["models"][0]
    assert entry["status"] == "ok"
    assert entry["split_artifact_ref"] == expected_ref

    run_dir = store.resolve_in_session(session_id, RUNS_DIRNAME, run_id)
    assert (run_dir / SPLIT_FILENAME).is_file()
    assert load_run_metadata(store, session_id, run_id).split_artifact_ref == expected_ref
    assert load_experiment_record(store, session_id, run_id).split_artifact_ref == expected_ref

    artifact = load_split_artifact(store, session_id, run_id)
    assert artifact.schema_version == 2
    assert artifact.run_id == run_id
    assert artifact.requested_ratios == expected_ratios
    pd.testing.assert_frame_equal(
        load_validation_rows(store, session_id, run_id), original.iloc[artifact.valid]
    )


def test_partial_non_a2_split_builder_does_not_persist_a2_split_artifact(store, fixture_bytes):
    """Wrapping a non-A2 split builder with partial() must keep legacy non-persisting behavior."""
    raw = fixture_bytes("clean_leads.csv")
    features = ["industry", "pages_visited", "emails_opened"]
    session_id = _configure_session(store, raw, features)

    result = train_models_job(
        {"session_id": session_id, "models": ["logistic_regression"], "seed": 42},
        lambda _p, _m: None,
        store=store,
        split_builder=functools.partial(temporary_prepare_split),
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
    )

    run_id = result["run_ids"][0]
    run_dir = store.resolve_in_session(session_id, RUNS_DIRNAME, run_id)
    assert not (run_dir / SPLIT_FILENAME).exists()
    assert load_run_metadata(store, session_id, run_id).split_artifact_ref is None
    assert load_experiment_record(store, session_id, run_id).split_artifact_ref is None
    assert "split_artifact_ref" not in result["models"][0]


def test_final_fingerprint_recheck_after_serialization_rejects_and_preserves_prior_runs(
    store, fixture_bytes, monkeypatch
):
    """Dataset changes after model serialization and before evaluation publish must roll back."""
    raw = fixture_bytes("clean_leads.csv")
    features = ["industry", "pages_visited", "emails_opened"]
    session_id = _configure_session(store, raw, features)
    dataset_path = store.dataset_path(session_id)
    runs_dir = store.resolve_in_session(session_id, RUNS_DIRNAME)

    prior = train_models_job(
        {"session_id": session_id, "models": ["logistic_regression"], "seed": 42},
        lambda _p, _m: None,
        store=store,
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
    )
    prior_run_id = prior["run_ids"][0]
    prior_baselines_bytes = (runs_dir / BASELINES_FILENAME).read_bytes()
    prior_eval_bytes = (runs_dir / EVALUATION_FILENAME).read_bytes()

    mutated = False

    def _mutate_after_serialization(*args, **kwargs):
        nonlocal mutated
        out = save_run_artifacts(*args, **kwargs)
        if not mutated:
            dataset_path.write_bytes(raw + b"\n")
            mutated = True
        return out

    monkeypatch.setattr("app.ml.train.save_run_artifacts", _mutate_after_serialization)

    with pytest.raises(ValidationFailed, match="changed during training"):
        train_models_job(
            {"session_id": session_id, "models": ["logistic_regression"], "seed": 42},
            lambda _p, _m: None,
            store=store,
            thresholds=_SMALL_THRESHOLDS,
            enforce_sufficiency_gate=True,
        )

    assert mutated is True
    assert list_run_ids(store, session_id) == [prior_run_id]
    assert (runs_dir / prior_run_id / SPLIT_FILENAME).is_file()
    assert (runs_dir / BASELINES_FILENAME).read_bytes() == prior_baselines_bytes
    assert (runs_dir / EVALUATION_FILENAME).read_bytes() == prior_eval_bytes


def test_publish_write_failures_clean_new_artifacts_and_preserve_prior_runs(
    store, fixture_bytes, monkeypatch
):
    """Binary or evaluation write failures remove orphan split.json and new runs only."""
    raw = fixture_bytes("clean_leads.csv")
    features = ["industry", "pages_visited", "emails_opened"]
    session_id = _configure_session(store, raw, features)
    runs_dir = store.resolve_in_session(session_id, RUNS_DIRNAME)

    prior = train_models_job(
        {"session_id": session_id, "models": ["logistic_regression"], "seed": 42},
        lambda _p, _m: None,
        store=store,
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
    )
    prior_run_id = prior["run_ids"][0]
    prior_baselines_bytes = (runs_dir / BASELINES_FILENAME).read_bytes()
    prior_eval_bytes = (runs_dir / EVALUATION_FILENAME).read_bytes()

    # Fail during the second model's pipeline.joblib write after both split.json files and
    # the first model's artifacts have already been written.
    pipeline_writes = 0

    def _fail_second_pipeline(path: Path, obj):
        nonlocal pipeline_writes
        if path.name == PIPELINE_FILENAME:
            pipeline_writes += 1
            if pipeline_writes == 2:
                raise OSError("simulated disk full")
        return atomic_write_joblib(path, obj)

    monkeypatch.setattr("app.ml.storage.atomic_write_joblib", _fail_second_pipeline)

    with pytest.raises(OSError, match="simulated disk full"):
        train_models_job(
            {
                "session_id": session_id,
                "models": ["logistic_regression", "random_forest"],
                "seed": 42,
            },
            lambda _p, _m: None,
            store=store,
            thresholds=_SMALL_THRESHOLDS,
            enforce_sufficiency_gate=True,
        )

    assert list_run_ids(store, session_id) == [prior_run_id]
    assert list(runs_dir.glob(f"*/{SPLIT_FILENAME}")) == [runs_dir / prior_run_id / SPLIT_FILENAME]
    assert (runs_dir / BASELINES_FILENAME).read_bytes() == prior_baselines_bytes
    assert (runs_dir / EVALUATION_FILENAME).read_bytes() == prior_eval_bytes

    # On a fresh session, failing while writing evaluation.json also removes newly written
    # baselines.json, run artifacts, and split.json.
    monkeypatch.undo()
    fresh_sid = _configure_session(store, raw, features)

    def _fail_eval(*args, **kwargs):
        raise OSError("evaluation write failed")

    monkeypatch.setattr("app.ml.train.save_evaluation_record", _fail_eval)
    with pytest.raises(OSError, match="evaluation write failed"):
        train_models_job(
            {"session_id": fresh_sid, "models": ["logistic_regression"], "seed": 42},
            lambda _p, _m: None,
            store=store,
            thresholds=_SMALL_THRESHOLDS,
            enforce_sufficiency_gate=True,
        )

    fresh_runs_dir = store.resolve_in_session(fresh_sid, RUNS_DIRNAME)
    assert list_run_ids(store, fresh_sid) == []
    assert not list(fresh_runs_dir.glob(f"*/{SPLIT_FILENAME}"))
    assert not (fresh_runs_dir / BASELINES_FILENAME).exists()
    assert not (fresh_runs_dir / EVALUATION_FILENAME).exists()


def test_save_run_artifacts_prevalidates_calibrator_and_cleans_new_files_on_failure(
    store, fixture_bytes, monkeypatch
):
    """save_run_artifacts validates calibrator pre-write and rolls back only new files."""
    raw = fixture_bytes("clean_leads.csv")
    df = parse_csv(raw)
    features = ["industry", "pages_visited", "emails_opened"]
    session_id = _configure_session(store, raw, features)
    run_id = "run_lr_cleanup_test01"

    split, split_ref = prepare_run_split(
        df,
        store.load(session_id).config,
        store=store,
        session_id=session_id,
        run_id=run_id,
        seed=42,
    )
    trained = train_logistic_regression_run(
        split,
        temporary_build_preprocessor(
            "logistic_regression", split.numeric_columns, split.categorical_columns
        ),
        dataset=DatasetFingerprint(sha256="a" * 64, rows=len(df), columns=df.shape[1]),
        prediction_moment="before demo",
        primary_metric="pr_auc",
        k=5,
        run_id=run_id,
    )
    meta = trained.metadata.model_copy(update={"split_artifact_ref": split_ref})
    record = trained.experiment_record.model_copy(update={"split_artifact_ref": split_ref})
    run_dir = store.resolve_in_session(session_id, RUNS_DIRNAME, run_id)
    split_bytes = (run_dir / SPLIT_FILENAME).read_bytes()

    # 1. Invalid calibrator fails before writing model.joblib or pipeline.joblib.
    with pytest.raises(ValidationFailed, match="ProbabilityCalibrator"):
        save_run_artifacts(
            store,
            session_id,
            run_id,
            model=trained.model,
            pipeline=trained.pipeline,
            metadata=meta,
            experiment_record=record,
            calibrator="not-a-calibrator",
        )
    assert not (run_dir / MODEL_FILENAME).exists()
    assert not (run_dir / PIPELINE_FILENAME).exists()
    assert (run_dir / SPLIT_FILENAME).read_bytes() == split_bytes

    # 2. Failure writing pipeline.joblib removes newly written model.joblib while keeping
    # pre-existing split.json untouched.
    def _fail_pipeline(path: Path, obj):
        if path.name == PIPELINE_FILENAME:
            raise OSError("pipeline write failed")
        return atomic_write_joblib(path, obj)

    monkeypatch.setattr("app.ml.storage.atomic_write_joblib", _fail_pipeline)
    with pytest.raises(OSError, match="pipeline write failed"):
        save_run_artifacts(
            store,
            session_id,
            run_id,
            model=trained.model,
            pipeline=trained.pipeline,
            metadata=meta,
            experiment_record=record,
        )
    assert not (run_dir / MODEL_FILENAME).exists()
    assert not (run_dir / PIPELINE_FILENAME).exists()
    assert (run_dir / SPLIT_FILENAME).read_bytes() == split_bytes


def test_cleanup_oserror_does_not_mask_original_publish_exception(
    store, fixture_bytes, monkeypatch
):
    """If best-effort cleanup raises OSError, the original publish failure still propagates."""
    raw = fixture_bytes("clean_leads.csv")
    features = ["industry", "pages_visited", "emails_opened"]
    session_id = _configure_session(store, raw, features)

    def _fail_pipeline(path: Path, obj):
        if path.name == PIPELINE_FILENAME:
            raise OSError("primary disk failure")
        return atomic_write_joblib(path, obj)

    orig_unlink = Path.unlink

    def _failing_unlink(self: Path, *args, **kwargs):
        if self.name in {SPLIT_FILENAME, MODEL_FILENAME}:
            raise PermissionError("simulated cleanup permission error")
        return orig_unlink(self, *args, **kwargs)

    monkeypatch.setattr("app.ml.storage.atomic_write_joblib", _fail_pipeline)
    monkeypatch.setattr(Path, "unlink", _failing_unlink)

    with pytest.raises(OSError, match="primary disk failure"):
        train_models_job(
            {"session_id": session_id, "models": ["logistic_regression"], "seed": 42},
            lambda _p, _m: None,
            store=store,
            thresholds=_SMALL_THRESHOLDS,
            enforce_sufficiency_gate=True,
        )


def test_failed_retrain_evaluation_publish_restores_prior_baselines_and_runs(
    store, fixture_bytes, monkeypatch
):
    """If evaluation.json write fails after replacing baselines.json, restore prior baselines."""
    raw = fixture_bytes("clean_leads.csv")
    features = ["industry", "pages_visited", "emails_opened"]
    session_id = _configure_session(store, raw, features)
    runs_dir = store.resolve_in_session(session_id, RUNS_DIRNAME)

    first = train_models_job(
        {"session_id": session_id, "models": ["logistic_regression"], "seed": 42},
        lambda _p, _m: None,
        store=store,
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
    )
    first_run_id = first["run_ids"][0]
    first_baselines_bytes = (runs_dir / BASELINES_FILENAME).read_bytes()
    first_eval_bytes = (runs_dir / EVALUATION_FILENAME).read_bytes()
    first_model_bytes = (runs_dir / first_run_id / MODEL_FILENAME).read_bytes()
    assert load_baselines_record(store, session_id)["seed"] == 42

    replaced_before_failure = False

    def _fail_eval_after_baselines(*args, **kwargs):
        nonlocal replaced_before_failure
        # Confirm baselines.json was indeed replaced with the second retraining's seed first.
        replaced_before_failure = load_baselines_record(store, session_id)["seed"] == 99
        raise OSError("evaluation publish failed")

    monkeypatch.setattr("app.ml.train.save_evaluation_record", _fail_eval_after_baselines)

    with pytest.raises(OSError, match="evaluation publish failed"):
        train_models_job(
            {"session_id": session_id, "models": ["logistic_regression"], "seed": 99},
            lambda _p, _m: None,
            store=store,
            thresholds=_SMALL_THRESHOLDS,
            enforce_sufficiency_gate=True,
        )

    assert replaced_before_failure is True
    assert (runs_dir / BASELINES_FILENAME).read_bytes() == first_baselines_bytes
    assert load_baselines_record(store, session_id)["seed"] == 42
    assert (runs_dir / EVALUATION_FILENAME).read_bytes() == first_eval_bytes
    assert list_run_ids(store, session_id) == [first_run_id]
    assert (runs_dir / first_run_id / MODEL_FILENAME).read_bytes() == first_model_bytes
    assert compare_models(store, session_id).selected_model == "logistic_regression"
    report = build_report(store, session_id, [])
    assert report.model_comparison is not None
    assert report.model_comparison.selected_model == "logistic_regression"

    # If restoring baselines.json itself raises OSError, do not mask the primary failure.
    def _fail_restore(*args, **kwargs):
        raise PermissionError("simulated restore failure")

    monkeypatch.setattr("app.ml.storage.atomic_write_bytes", _fail_restore)
    with pytest.raises(OSError, match="evaluation publish failed"):
        train_models_job(
            {"session_id": session_id, "models": ["logistic_regression"], "seed": 101},
            lambda _p, _m: None,
            store=store,
            thresholds=_SMALL_THRESHOLDS,
            enforce_sufficiency_gate=True,
        )


def test_failed_first_split_replace_removes_empty_run_dir_and_keeps_export_healthy(
    store, fixture_bytes, monkeypatch
):
    """Failing on the first split.json replace removes the newly created empty run directory."""
    raw = fixture_bytes("clean_leads.csv")
    features = ["industry", "pages_visited", "emails_opened"]
    session_id = _configure_session(store, raw, features)
    runs_dir = store.resolve_in_session(session_id, RUNS_DIRNAME)

    first = train_models_job(
        {"session_id": session_id, "models": ["logistic_regression"], "seed": 42},
        lambda _p, _m: None,
        store=store,
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
    )
    first_run_id = first["run_ids"][0]
    first_baselines_bytes = (runs_dir / BASELINES_FILENAME).read_bytes()
    first_eval_bytes = (runs_dir / EVALUATION_FILENAME).read_bytes()

    orig_replace = os.replace
    attempted_run_dirs: list[Path] = []

    def _fail_first_split_replace(src, dst):
        dst_path = Path(dst)
        if dst_path.name == SPLIT_FILENAME:
            # atomic_write_bytes has already created dst_path.parent at this point.
            assert dst_path.parent.is_dir()
            attempted_run_dirs.append(dst_path.parent)
            raise OSError("simulated split atomic replace failure")
        return orig_replace(src, dst)

    monkeypatch.setattr("app.core.session_store.os.replace", _fail_first_split_replace)

    with pytest.raises(OSError, match="simulated split atomic replace failure"):
        train_models_job(
            {"session_id": session_id, "models": ["logistic_regression"], "seed": 77},
            lambda _p, _m: None,
            store=store,
            thresholds=_SMALL_THRESHOLDS,
            enforce_sufficiency_gate=True,
        )

    assert len(attempted_run_dirs) == 1
    failed_run_dir = attempted_run_dirs[0]
    assert failed_run_dir.name != first_run_id
    assert not failed_run_dir.exists()
    assert list_run_ids(store, session_id) == [first_run_id]
    assert (runs_dir / BASELINES_FILENAME).read_bytes() == first_baselines_bytes
    assert (runs_dir / EVALUATION_FILENAME).read_bytes() == first_eval_bytes

    # Previous successful run, comparison, and report export remain healthy (no SESSION_CORRUPTED).
    assert compare_models(store, session_id).selected_model == "logistic_regression"
    report = build_report(store, session_id, [])
    assert report.model_comparison is not None
    assert report.model_comparison.selected_model == "logistic_regression"
    assert len(report.model_comparison.models) == 1

    # Also verify a fresh session with no prior run leaves zero empty run directories.
    fresh_sid = _configure_session(store, raw, features)
    attempted_run_dirs.clear()
    with pytest.raises(OSError, match="simulated split atomic replace failure"):
        train_models_job(
            {"session_id": fresh_sid, "models": ["logistic_regression"], "seed": 42},
            lambda _p, _m: None,
            store=store,
            thresholds=_SMALL_THRESHOLDS,
            enforce_sufficiency_gate=True,
        )
    assert len(attempted_run_dirs) == 1
    assert not attempted_run_dirs[0].exists()
    assert list_run_ids(store, fresh_sid) == []


def test_atomic_write_joblib_preserves_original_error_when_temp_unlink_fails(tmp_path, monkeypatch):
    """If temp-file cleanup fails inside atomic_write_joblib, re-raise the original write error."""
    target = tmp_path / "run_dir" / MODEL_FILENAME

    def _fail_replace(src, dst):
        raise OSError("primary joblib replace error")

    def _fail_unlink(path):
        raise PermissionError("simulated temp unlink error")

    monkeypatch.setattr("app.ml.storage.os.replace", _fail_replace)
    monkeypatch.setattr("app.ml.storage.os.unlink", _fail_unlink)

    with pytest.raises(OSError, match="primary joblib replace error"):
        atomic_write_joblib(target, {"key": "value"})

    assert not target.exists()


def test_production_training_wires_a2_t015_and_full_level_split_without_temporary_adapters(
    store, fixture_bytes, monkeypatch
):
    """Production training uses A2 T-015 + PR #25 full_level=True with zero temporary adapters."""
    raw = fixture_bytes("clean_leads.csv")
    features = [
        "industry",
        "company_size",
        "lead_source",
        "pages_visited",
        "emails_opened",
    ]
    session_id = _configure_session(store, raw, features)

    for forbidden in (
        "app.ml.contracts.temporary_prepare_split",
        "app.ml.contracts.temporary_partition_validation_split",
        "app.ml.contracts.temporary_build_preprocessor",
        "app.ml.legacy_compat.temporary_prepare_split",
        "app.ml.legacy_compat.temporary_partition_validation_split",
        "app.ml.legacy_compat.temporary_build_preprocessor",
    ):
        monkeypatch.setattr(
            forbidden,
            lambda *a, _f=forbidden, **kw: pytest.fail(f"Production training called {_f}"),
        )

    result = train_models_job(
        {"session_id": session_id, "models": TrainRequest().models, "seed": 42},
        lambda _p, _m: None,
        store=store,
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
        tabpfn_factory=_fake_tabpfn_factory,
    )
    assert len(result["run_ids"]) == 4

    for entry in result["models"]:
        run_id = entry["run_id"]
        meta = load_run_metadata(store, session_id, run_id)
        rec = load_experiment_record(store, session_id, run_id)
        artifact = load_split_artifact(store, session_id, run_id)

        # PR #25 Full Level split persisted with all 4 partitions
        assert artifact.schema_version == 2
        assert artifact.calibration is not None and artifact.selection is not None
        assert artifact.positive_label == "1"
        assert artifact.full_level_thresholds == {
            "min_split_class_count": _SMALL_THRESHOLDS.min_split_class_count,
            "min_split_groups": _SMALL_THRESHOLDS.min_split_groups,
        }
        effective = load_effective_rows(store, session_id, run_id)
        assert set(effective) == {"train", "calibration", "selection", "test"}

        # A2 T-015 preprocessing metadata recorded in both metadata.json and experiment_record.json
        assert rec.preprocessing_config["source"] == "a2_t015"
        assert rec.preprocessing_config["profile"] == entry["model_name"]
        assert meta.preprocessing_version == "a2_t015-v1"
        assert rec.preprocessing_version == "a2_t015-v1"
        assert meta.preprocessing_metadata is not None
        assert rec.preprocessing_metadata == meta.preprocessing_metadata
        assert meta.preprocessing_metadata["feature_names_out"] == meta.feature_names_out

        if entry["model_name"] == "tabpfn":
            assert meta.output_representation == "pandas_dataframe"
            assert rec.output_representation == "pandas_dataframe"
            assert meta.categorical_indices == [0, 1, 2]
            assert rec.categorical_indices == [0, 1, 2]
            assert meta.fit_mode == DEFAULT_TABPFN_FIT_MODE
            assert rec.fit_mode == DEFAULT_TABPFN_FIT_MODE
            assert effective_tabpfn_fit_mode(meta) == DEFAULT_TABPFN_FIT_MODE
            # Legacy TabPFN metadata with fit_mode=None resolves to fit_preprocessors
            legacy_tabpfn_meta = meta.model_copy(update={"fit_mode": None})
            assert effective_tabpfn_fit_mode(legacy_tabpfn_meta) == DEFAULT_TABPFN_FIT_MODE
        else:
            assert meta.output_representation == "dense_float64"
            assert rec.output_representation == "dense_float64"
            assert meta.categorical_indices == []
            assert rec.categorical_indices == []
            assert meta.fit_mode is None
            assert rec.fit_mode is None
            assert effective_tabpfn_fit_mode(meta) is None


def test_unseen_category_warnings_preserved_without_leaking_cell_values(store):
    """Unseen categories in calibration/selection/test produce safe summary warnings only."""
    rng = np.random.default_rng(7)
    n = 160
    y = np.array([i % 2 for i in range(n)], dtype=np.int64)
    secret_category = "SECRET_UNSEEN_VAL_9981"
    cats = ["alpha", "beta", "gamma"] * (n // 3) + ["alpha"] * (n % 3)
    # Chronological split guarantees the final rows land in selection/test, never train.
    cats[-2] = secret_category
    cats[-25] = secret_category
    df = pd.DataFrame(
        {
            "created_at": pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC").astype(str),
            "segment": cats,
            "score_signal": y * 2.0 + rng.normal(0.0, 0.5, size=n),
            "converted": y,
        }
    )
    session_id = _configure_session(
        store,
        df.to_csv(index=False).encode("utf-8"),
        ["segment", "score_signal"],
        time_column="created_at",
    )
    result = train_models_job(
        {"session_id": session_id, "models": ["logistic_regression"], "seed": 42},
        lambda _p, _m: None,
        store=store,
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
    )
    rec = load_experiment_record(store, session_id, result["run_ids"][0])
    assert any("unseen category" in w and "segment" in w for w in rec.warnings)
    assert all(secret_category not in w for w in rec.warnings)


@pytest.mark.parametrize(
    "model_name",
    ["logistic_regression", "random_forest", "xgboost", "tabpfn"],
)
def test_a2_resource_budget_errors_surface_as_validation_failed_for_all_models(
    store, fixture_bytes, model_name: str
):
    """A2 T-015 resource-budget violations propagate as ValidationFailed (never TabPFN skips)."""
    raw = fixture_bytes("clean_leads.csv")
    features = ["industry", "company_size", "pages_visited", "emails_opened"]
    session_id = _configure_session(store, raw, features)

    with pytest.raises(ValidationFailed, match="budget"):
        train_models_job(
            {"session_id": session_id, "models": [model_name], "seed": 42},
            lambda _p, _m: None,
            store=store,
            thresholds=_SMALL_THRESHOLDS,
            enforce_sufficiency_gate=True,
            tabpfn_factory=_fake_tabpfn_factory,
            max_output_features=1,
        )
    assert list_run_ids(store, session_id) == []
