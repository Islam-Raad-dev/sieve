"""Tests for T-024: TabPFN v2 core model integration, limits, license, and graceful skip.

CI runs completely weights-free (no network download): all core paths are verified with
deterministic fakes and skip-path tests, plus a guarded real-model smoke test that skips
automatically when local TabPFN v2 weights are not cached.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config.thresholds import get_thresholds
from app.core.errors import SessionCorrupted, SessionExpired
from app.main import create_app
from app.ml.compare import compare_models
from app.ml.contracts import temporary_build_preprocessor, temporary_prepare_split
from app.ml.storage import (
    MODEL_FILENAME,
    PIPELINE_FILENAME,
    RUNS_DIRNAME,
    load_experiment_record,
    load_run_metadata,
    save_run_artifacts,
)
from app.ml.sufficiency import check_split_sufficiency
from app.ml.tabpfn_support import (
    TABPFN_ATTRIBUTION,
    TABPFN_DEFAULT_CHECKPOINT,
    TABPFN_LICENSE_NAME,
    TABPFN_LICENSE_URL,
    TABPFN_MODEL_VERSION,
    TABPFN_V2_MAX_CLASSES,
    TABPFN_V2_MAX_FEATURES,
    TABPFN_V2_MAX_SAMPLES_CPU,
    TABPFN_V2_MAX_SAMPLES_GPU,
    TabPFNSkippedError,
    check_tabpfn_limits,
    create_tabpfn_v2_classifier,
    find_local_v2_checkpoint,
    has_local_tabpfn_v2_weights,
    tabpfn_status,
)
from app.ml.train import (
    TABPFN_IMBALANCE_NOTE,
    train_models_job,
    train_tabpfn_run,
)
from app.schemas.experiment import DatasetFingerprint
from app.schemas.workflow import TrainRequest
from tests.test_ml_rf_and_sufficiency import _build_imbalanced_leads_df
from tests.test_ml_train import _assert_metrics_in_unit_range, _ForbiddenTestSplit

_SMALL_THRESHOLDS = get_thresholds().model_copy(
    update={"min_split_class_count": 2, "min_split_groups": 2}
)


class _DeterministicFakeTabPFN:
    """Lightweight deterministic binary classifier mimicking TabPFN for weights-free CI."""

    def __init__(self, *, seed: int = 42, fail_with: BaseException | None = None) -> None:
        self.seed = seed
        self.fail_with = fail_with
        self.classes_ = np.array([0, 1], dtype=np.int64)
        self._weights: np.ndarray | None = None
        self._bias: float = 0.0

    def _to_numeric(self, X: object) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            cols = []
            for name in X.columns:
                series = X[name]
                if isinstance(series.dtype, pd.CategoricalDtype):
                    cols.append(series.cat.codes.to_numpy(dtype=np.float64))
                else:
                    cols.append(pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64))
            return np.column_stack(cols) if cols else np.empty((len(X), 0), dtype=np.float64)
        return np.asarray(X, dtype=np.float64)

    def fit(self, X: object, y: np.ndarray) -> _DeterministicFakeTabPFN:
        if self.fail_with is not None:
            raise self.fail_with
        arr = self._to_numeric(X)
        rng = np.random.default_rng(self.seed)
        pos_mean = np.nanmean(arr[y == 1], axis=0)
        neg_mean = np.nanmean(arr[y == 0], axis=0)
        direction = np.nan_to_num(pos_mean - neg_mean, nan=0.0)
        norm = float(np.linalg.norm(direction)) or 1.0
        self._weights = direction / norm + rng.normal(0.0, 1e-4, size=arr.shape[1])
        self._bias = float(np.log((y.mean() + 1e-6) / (1.0 - y.mean() + 1e-6)))
        self.classes_ = np.array([0, 1], dtype=np.int64)
        return self

    def predict_proba(self, X: object) -> np.ndarray:
        assert self._weights is not None
        arr = np.nan_to_num(self._to_numeric(X), nan=0.0)
        logits = np.clip(arr @ self._weights + self._bias, -20.0, 20.0)
        p1 = 1.0 / (1.0 + np.exp(-logits))
        return np.column_stack([1.0 - p1, p1])


def _fake_factory(*, seed: int, device: str = "cpu"):
    return _DeterministicFakeTabPFN(seed=seed), {
        "model_version": TABPFN_MODEL_VERSION,
        "checkpoint": TABPFN_DEFAULT_CHECKPOINT,
        "device": device,
        "n_estimators": "auto",
        "ignore_pretraining_limits": False,
        "n_preprocessing_jobs": 1,
        "random_state": seed,
    }


def _configure_session(store, csv_bytes: bytes, features: list[str]) -> str:
    meta = store.create(csv_bytes)
    store.save_metadata(
        meta.model_copy(
            update={
                "config": {
                    "session_id": meta.session_id,
                    "target_column": "converted",
                    "positive_label": "1",
                    "prediction_moment": "before first call",
                    "confirmed_features": features,
                    "acknowledged_warnings": [],
                    "primary_metric": "pr_auc",
                    "k": 15,
                    "updated_at": meta.created_at.isoformat(),
                }
            }
        )
    )
    return meta.session_id


def test_train_request_default_includes_all_four_core_models():
    req = TrainRequest()
    assert req.models == ["logistic_regression", "random_forest", "xgboost", "tabpfn"]


def test_tabpfn_status_checks_install_and_local_cache_without_importing_torch(
    tmp_path, monkeypatch
):
    # Package missing
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    ok, reason = tabpfn_status(env={"TABPFN_MODEL_CACHE_DIR": str(tmp_path)})
    assert ok is False
    assert reason and "not installed" in reason

    # Package installed, weights missing in cache dir -> skipped cleanly without downloading
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    ok, reason = tabpfn_status(env={"TABPFN_MODEL_CACHE_DIR": str(tmp_path)})
    assert ok is False
    assert reason and TABPFN_DEFAULT_CHECKPOINT in reason

    # Non-empty v2 checkpoint present in cache dir -> available
    ckpt = tmp_path / TABPFN_DEFAULT_CHECKPOINT
    ckpt.write_bytes(b"v2-checkpoint-stub")
    ok, reason = tabpfn_status(env={"TABPFN_MODEL_CACHE_DIR": str(tmp_path)})
    assert ok is True
    assert reason is None


def test_check_tabpfn_limits_enforces_real_v2_cpu_gpu_feature_and_class_bounds():
    assert check_tabpfn_limits(n_train_rows=1000, n_features=500, n_classes=2, device="cpu") is None
    cpu_msg = check_tabpfn_limits(
        n_train_rows=TABPFN_V2_MAX_SAMPLES_CPU + 1, n_features=10, n_classes=2, device="cpu"
    )
    assert cpu_msg and "1000" in cpu_msg and "not overridden" in cpu_msg

    assert (
        check_tabpfn_limits(
            n_train_rows=TABPFN_V2_MAX_SAMPLES_GPU, n_features=10, n_classes=2, device="cuda"
        )
        is None
    )
    gpu_msg = check_tabpfn_limits(
        n_train_rows=TABPFN_V2_MAX_SAMPLES_GPU + 1, n_features=10, n_classes=2, device="cuda"
    )
    assert gpu_msg and "10000" in gpu_msg

    feat_msg = check_tabpfn_limits(
        n_train_rows=100, n_features=TABPFN_V2_MAX_FEATURES + 1, n_classes=2, device="cpu"
    )
    assert feat_msg and "500" in feat_msg

    cls_msg = check_tabpfn_limits(
        n_train_rows=100, n_features=10, n_classes=TABPFN_V2_MAX_CLASSES + 1, device="cpu"
    )
    assert cls_msg and "10" in cls_msg


def test_create_tabpfn_v2_classifier_pins_v2_and_never_overrides_cpu_limits(tmp_path, monkeypatch):
    ckpt = tmp_path / TABPFN_DEFAULT_CHECKPOINT
    ckpt.write_bytes(b"stub-weights")
    captured: dict[str, object] = {}

    class _FakeModelVersion:
        V2 = "v2"
        V3_5 = "v3.5"

    class _FakeClassifier:
        @classmethod
        def create_default_for_version(cls, version, **kwargs):
            captured["version"] = version
            captured["kwargs"] = kwargs
            return _DeterministicFakeTabPFN(seed=kwargs["random_state"])

    fake_torch = types.SimpleNamespace(manual_seed=lambda s: captured.setdefault("torch_seed", s))
    fake_tabpfn = types.SimpleNamespace(TabPFNClassifier=_FakeClassifier)
    fake_constants = types.SimpleNamespace(ModelVersion=_FakeModelVersion)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "tabpfn", fake_tabpfn)
    monkeypatch.setitem(sys.modules, "tabpfn.constants", fake_constants)

    _, params = create_tabpfn_v2_classifier(seed=77, device="cpu", model_path=ckpt)
    assert captured["version"] == "v2"
    assert captured["torch_seed"] == 77
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["model_path"] == str(ckpt)
    assert kwargs["device"] == "cpu"
    assert kwargs["random_state"] == 77
    assert kwargs["ignore_pretraining_limits"] is False
    assert params["model_version"] == TABPFN_MODEL_VERSION
    assert params["ignore_pretraining_limits"] is False


def test_train_tabpfn_run_contract_license_limits_imbalance_calibration_and_determinism(store):
    df = _build_imbalanced_leads_df(n_rows=400, pos_rate=0.10, seed=42)
    features = [
        "pages_visited",
        "emails_opened",
        "days_since_first_touch",
        "lead_source",
        "industry",
    ]
    split = temporary_prepare_split(
        df, target_column="converted", positive_label="1", confirmed_features=features, seed=42
    )
    guarded_split = replace(
        split,
        X_test=_ForbiddenTestSplit(),  # type: ignore[arg-type]
        y_test=_ForbiddenTestSplit(),  # type: ignore[arg-type]
    )
    fp = DatasetFingerprint(sha256="a" * 64, rows=len(df), columns=df.shape[1])

    run_a = train_tabpfn_run(
        guarded_split,  # type: ignore[arg-type]
        temporary_build_preprocessor("tabpfn", split.numeric_columns, split.categorical_columns),
        dataset=fp,
        prediction_moment="before first call",
        primary_metric="pr_auc",
        k=15,
        calibrate=True,
        model_factory=_fake_factory,
        device="cpu",
    )
    run_b = train_tabpfn_run(
        guarded_split,  # type: ignore[arg-type]
        temporary_build_preprocessor("tabpfn", split.numeric_columns, split.categorical_columns),
        dataset=fp,
        prediction_moment="before first call",
        primary_metric="pr_auc",
        k=15,
        calibrate=True,
        model_factory=_fake_factory,
        device="cpu",
    )

    rec = run_a.experiment_record
    assert rec.model_name == "tabpfn"
    assert rec.model_version == TABPFN_MODEL_VERSION
    assert rec.model_license is not None
    assert TABPFN_LICENSE_NAME in rec.model_license
    assert TABPFN_ATTRIBUTION in rec.model_license
    assert TABPFN_LICENSE_URL in rec.model_license
    assert rec.model_limits is not None
    assert rec.model_limits["max_train_rows_cpu"] == TABPFN_V2_MAX_SAMPLES_CPU
    assert rec.model_limits["max_features"] == TABPFN_V2_MAX_FEATURES
    assert rec.model_limits["max_classes"] == TABPFN_V2_MAX_CLASSES
    assert rec.model_limits["cpu_limit_overridden"] is False
    assert rec.class_imbalance is not None
    assert rec.class_imbalance.strategy == "none_unsupported"
    assert rec.class_imbalance.class_weight is None
    assert TABPFN_IMBALANCE_NOTE in rec.warnings
    assert rec.calibration is not None
    assert rec.test_metrics is None and rec.test_evaluation_count == 0
    assert run_a.metadata.schema_version == 1
    assert run_a.metadata.classes == [0, 1]
    _assert_metrics_in_unit_range(rec.validation_metrics, expect_k=True)
    assert rec.validation_metrics == run_b.experiment_record.validation_metrics

    # Atomic run-folder persistence & reload round-trip
    session = store.create(df.to_csv(index=False).encode("utf-8"))
    save_run_artifacts(
        store,
        session.session_id,
        run_a.run_id,
        model=run_a.model,
        pipeline=run_a.pipeline,
        metadata=run_a.metadata,
        experiment_record=rec,
        calibrator=run_a.calibrator,
    )
    reloaded_rec = load_experiment_record(store, session.session_id, run_a.run_id)
    reloaded_meta = load_run_metadata(store, session.session_id, run_a.run_id)
    assert reloaded_rec.model_license == rec.model_license
    assert reloaded_meta.model_type == "tabpfn"
    run_dir = store.resolve_in_session(session.session_id, RUNS_DIRNAME, run_a.run_id)
    reloaded_pipe = joblib.load(run_dir / PIPELINE_FILENAME)
    reloaded_model = joblib.load(run_dir / MODEL_FILENAME)
    probs = reloaded_model.predict_proba(reloaded_pipe.transform(split.X_sel))[:, -1]
    assert probs.shape == (len(split.X_sel),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_train_models_job_runs_all_four_core_models_and_compares_with_baselines(
    store, fixture_bytes
):
    features = [
        "industry",
        "company_size",
        "lead_source",
        "country",
        "pages_visited",
        "emails_opened",
        "days_since_first_touch",
    ]
    session_id = _configure_session(store, fixture_bytes("clean_leads.csv"), features)
    result = train_models_job(
        {"session_id": session_id, "models": TrainRequest().models, "seed": 42},
        lambda _p, _m: None,
        store=store,
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
        tabpfn_factory=_fake_factory,
    )
    assert len(result["run_ids"]) == 4
    assert result["test_evaluation_count"] == 1
    cmp = compare_models(store, session_id)
    by_name = {m.model_name: m for m in cmp.models}
    assert set(by_name) == {"logistic_regression", "random_forest", "xgboost", "tabpfn"}
    assert all(m.status == "ok" for m in cmp.models)
    assert [b.name for b in cmp.baselines] == ["random_ranking", "prior_rate"]


def test_train_models_job_skips_tabpfn_on_missing_weights_and_records_in_experiment_record(
    store, fixture_bytes, monkeypatch
):
    monkeypatch.setattr(
        "app.ml.train.tabpfn_status",
        lambda: (False, "TabPFN v2 model weights are not cached locally."),
    )
    features = ["industry", "pages_visited", "emails_opened"]
    session_id = _configure_session(store, fixture_bytes("clean_leads.csv"), features)
    result = train_models_job(
        {
            "session_id": session_id,
            "models": ["logistic_regression", "tabpfn"],
            "seed": 42,
        },
        lambda _p, _m: None,
        store=store,
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
    )
    assert len(result["run_ids"]) == 1
    lr_rec = load_experiment_record(store, session_id, result["run_ids"][0])
    assert "tabpfn" in lr_rec.skipped_models
    assert "not cached locally" in lr_rec.skipped_models["tabpfn"]

    cmp = compare_models(store, session_id)
    by_name = {m.model_name: m for m in cmp.models}
    assert by_name["logistic_regression"].status == "ok"
    assert by_name["tabpfn"].status == "skipped"
    assert by_name["tabpfn"].reason == lr_rec.skipped_models["tabpfn"]


def test_train_models_job_skips_tabpfn_on_cpu_row_limit_or_oom_without_blocking_other_models(store):
    # 1,700 rows -> 1,020 train rows (> 1,000 CPU limit); LR trains cleanly, TabPFN skips.
    df = _build_imbalanced_leads_df(n_rows=1700, pos_rate=0.20, seed=42)
    features = ["pages_visited", "emails_opened", "days_since_first_touch", "lead_source"]
    session_id = _configure_session(store, df.to_csv(index=False).encode("utf-8"), features)

    result = train_models_job(
        {"session_id": session_id, "models": ["logistic_regression", "tabpfn"], "seed": 42},
        lambda _p, _m: None,
        store=store,
        thresholds=_SMALL_THRESHOLDS,
        enforce_sufficiency_gate=True,
        tabpfn_factory=_fake_factory,
    )
    assert len(result["run_ids"]) == 1
    lr_rec = load_experiment_record(store, session_id, result["run_ids"][0])
    assert "tabpfn" in lr_rec.skipped_models
    assert "1000" in lr_rec.skipped_models["tabpfn"]

    # Also verify MemoryError during TabPFN fit skips cleanly with a user-safe reason
    small_df = _build_imbalanced_leads_df(n_rows=200, pos_rate=0.30, seed=7)
    split = temporary_prepare_split(
        small_df, target_column="converted", positive_label="1", confirmed_features=features, seed=7
    )
    with pytest.raises(TabPFNSkippedError, match="insufficient memory"):
        train_tabpfn_run(
            split,
            temporary_build_preprocessor(
                "tabpfn", split.numeric_columns, split.categorical_columns
            ),
            dataset=DatasetFingerprint(sha256="b" * 64, rows=len(small_df), columns=6),
            prediction_moment="before first call",
            primary_metric="pr_auc",
            k=10,
            model_factory=lambda *, seed, device="cpu": (
                _DeterministicFakeTabPFN(seed=seed, fail_with=MemoryError("oom")),
                {"model_version": "v2", "device": device, "random_state": seed},
            ),
            device="cpu",
        )

    # Encoded feature count exceeding 500 after one-hot encoding also skips cleanly
    wide_cat = pd.DataFrame(
        {
            "high_card": [f"cat_{i}" for i in range(600)],
            "num": np.arange(600, dtype=float),
            "converted": [i % 2 for i in range(600)],
        }
    )
    wide_split = temporary_prepare_split(
        wide_cat,
        target_column="converted",
        positive_label="1",
        confirmed_features=["high_card", "num"],
        seed=42,
    )
    # Force >= 501 unique categories in train split by duplicating distinct values
    wide_train = pd.DataFrame(
        {"high_card": [f"c_{i}" for i in range(510)], "num": np.arange(510, dtype=float)}
    )
    wide_y = np.array([i % 2 for i in range(510)], dtype=np.int64)
    wide_split = replace(wide_split, X_train=wide_train, y_train=wide_y)
    with pytest.raises(TabPFNSkippedError, match="500"):
        train_tabpfn_run(
            wide_split,
            temporary_build_preprocessor("tabpfn", ["num"], ["high_card"]),
            dataset=DatasetFingerprint(sha256="c" * 64, rows=600, columns=3),
            prediction_moment="before first call",
            primary_metric="pr_auc",
            k=10,
            model_factory=_fake_factory,
            device="cpu",
        )


def test_api_default_train_request_attempts_all_four_core_models_and_skips_tabpfn_cleanly(
    settings, fixture_bytes, monkeypatch
):
    monkeypatch.setattr(
        "app.ml.train.tabpfn_status",
        lambda: (False, "TabPFN v2 model weights are not cached locally."),
    )
    with TestClient(create_app(settings, _SMALL_THRESHOLDS)) as client:
        upload = client.post(
            "/api/v1/sessions",
            files={"file": ("clean_leads.csv", fixture_bytes("clean_leads.csv"), "text/csv")},
        )
        assert upload.status_code == 201
        sid = upload.json()["session_id"]
        cfg = client.put(
            f"/api/v1/sessions/{sid}/config",
            json={
                "target_column": "converted",
                "positive_label": "1",
                "prediction_moment": "before first call",
                "confirmed_features": ["industry", "pages_visited", "emails_opened"],
                "primary_metric": "pr_auc",
                "k": 15,
            },
        )
        assert cfg.status_code == 200
        res = client.post(f"/api/v1/sessions/{sid}/train", json={})
        assert res.status_code == 202
        job_id = res.json()["job_id"]
        client.app.state.sieve.jobs.wait(job_id, timeout=20)
        job = client.get(f"/api/v1/sessions/{sid}/jobs/{job_id}").json()
        assert job["status"] == "SUCCEEDED"
        by_name = {m["model_name"]: m for m in job["result"]["models"]}
        assert set(by_name) == {"logistic_regression", "random_forest", "xgboost", "tabpfn"}
        assert by_name["tabpfn"]["status"] == "skipped"
        assert "not cached locally" in by_name["tabpfn"]["reason"]
        for name in ("logistic_regression", "random_forest", "xgboost"):
            assert by_name[name]["status"] == "ok"
            rec = load_experiment_record(client.app.state.sieve.store, sid, by_name[name]["run_id"])
            assert rec.skipped_models["tabpfn"] == by_name["tabpfn"]["reason"]


def test_api_tabpfn_honors_warning_acknowledgement_gate_and_filters_user_overrides(
    settings, fixture_bytes, monkeypatch
):
    """TabPFN API training passes through T-014's gate and records only validated warnings."""
    leak_warning = "LEAKAGE_STRONG_PREDICTOR:converted_flag_copy"
    monkeypatch.setattr("app.ml.train.tabpfn_status", lambda: (True, None))
    monkeypatch.setattr("app.ml.train.resolve_tabpfn_device", lambda: "cpu")
    monkeypatch.setattr("app.ml.train.create_tabpfn_v2_classifier", _fake_factory)

    with TestClient(create_app(settings, _SMALL_THRESHOLDS)) as client:
        upload = client.post(
            "/api/v1/sessions",
            files={"file": ("leaky_leads.csv", fixture_bytes("leaky_leads.csv"), "text/csv")},
        )
        assert upload.status_code == 201
        sid = upload.json()["session_id"]

        base_cfg = {
            "target_column": "converted",
            "positive_label": "1",
            "prediction_moment": "after first contact, before demo",
            "confirmed_features": ["industry", "pages_visited", "converted_flag_copy"],
            "primary_metric": "pr_auc",
            "k": 15,
            "acknowledged_warnings": [],
        }
        assert client.put(f"/api/v1/sessions/{sid}/config", json=base_cfg).status_code == 200

        blocked = client.post(f"/api/v1/sessions/{sid}/train", json={"models": ["tabpfn"]})
        assert blocked.status_code == 422
        assert blocked.json()["error"]["code"] == "WARNINGS_NOT_ACKNOWLEDGED"

        accepted_cfg = {**base_cfg, "acknowledged_warnings": [leak_warning, "UNKNOWN:dataset"]}
        assert client.put(f"/api/v1/sessions/{sid}/config", json=accepted_cfg).status_code == 200

        res = client.post(f"/api/v1/sessions/{sid}/train", json={"models": ["tabpfn"], "seed": 42})
        assert res.status_code == 202, res.text
        job_id = res.json()["job_id"]
        client.app.state.sieve.jobs.wait(job_id, timeout=20)
        job = client.get(f"/api/v1/sessions/{sid}/jobs/{job_id}").json()
        assert job["status"] == "SUCCEEDED", job
        tabpfn_summary = job["result"]["models"][0]
        assert tabpfn_summary["model_name"] == "tabpfn"
        assert tabpfn_summary["status"] == "ok"

        record = load_experiment_record(client.app.state.sieve.store, sid, tabpfn_summary["run_id"])
        assert record.user_overrides == [leak_warning]


def test_cpu_limit_vs_default_sufficiency_gate_feasibility_envelope():
    """Verify CPU row-limit vs default sufficiency-gate math (60/10/10/20 split, min 20/part)."""
    defaults = get_thresholds()
    features = [
        "pages_visited",
        "emails_opened",
        "days_since_first_touch",
        "lead_source",
        "industry",
    ]

    # ~10% positive data passing default gate needs >=2,000 rows -> 1,200 train (>1,000 CPU).
    df_10pct = _build_imbalanced_leads_df(n_rows=2000, pos_rate=0.10, seed=42)
    sp_10pct = temporary_prepare_split(
        df_10pct,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=42,
    )
    check_split_sufficiency(sp_10pct, thresholds=defaults)
    assert len(sp_10pct.y_train) == 1200
    skip_10pct = check_tabpfn_limits(
        n_train_rows=len(sp_10pct.y_train), n_features=len(features), n_classes=2, device="cpu"
    )
    assert skip_10pct is not None and "1000" in skip_10pct

    # Feasible CPU demo configurations: total rows <= ~1,666 and positive rate >= ~12%.
    for n_rows, pos_rate in ((1666, 0.125), (800, 0.30)):
        df_ok = _build_imbalanced_leads_df(n_rows=n_rows, pos_rate=pos_rate, seed=42)
        sp_ok = temporary_prepare_split(
            df_ok,
            target_column="converted",
            positive_label="1",
            confirmed_features=features,
            seed=42,
        )
        check_split_sufficiency(sp_ok, thresholds=defaults)
        assert len(sp_ok.y_train) <= TABPFN_V2_MAX_SAMPLES_CPU
        assert (
            check_tabpfn_limits(
                n_train_rows=len(sp_ok.y_train),
                n_features=len(features),
                n_classes=2,
                device="cpu",
            )
            is None
        )


def test_train_tabpfn_run_propagates_app_error_subclasses_instead_of_skipping():
    """AppError subclasses (e.g. SessionCorrupted, SessionExpired) propagate rather than skip."""
    df = _build_imbalanced_leads_df(n_rows=200, pos_rate=0.30, seed=11)
    features = ["pages_visited", "emails_opened", "lead_source"]
    split = temporary_prepare_split(
        df, target_column="converted", positive_label="1", confirmed_features=features, seed=11
    )
    fp = DatasetFingerprint(sha256="f" * 64, rows=len(df), columns=df.shape[1])

    for err_cls, message in (
        (SessionCorrupted, "session artifacts are damaged"),
        (SessionExpired, "session has expired"),
    ):
        with pytest.raises(err_cls, match=message):
            train_tabpfn_run(
                split,
                temporary_build_preprocessor(
                    "tabpfn", split.numeric_columns, split.categorical_columns
                ),
                dataset=fp,
                prediction_moment="before first call",
                primary_metric="pr_auc",
                k=10,
                model_factory=lambda *, seed, device="cpu", _cls=err_cls, _msg=message: (
                    _DeterministicFakeTabPFN(seed=seed, fail_with=_cls(_msg)),
                    {"model_version": "v2", "device": device, "random_state": seed},
                ),
                device="cpu",
            )


@pytest.mark.skipif(
    not has_local_tabpfn_v2_weights(),
    reason="TabPFN v2 weights are not cached locally (CI runs weights-free).",
)
def test_real_tabpfn_v2_guarded_smoke_run_on_cpu(store):
    """Guarded real-model smoke test: runs only when v2 weights exist locally (skipped in CI)."""
    df = _build_imbalanced_leads_df(n_rows=40, pos_rate=0.40, seed=42)
    features = ["pages_visited", "emails_opened", "lead_source"]
    split = temporary_prepare_split(
        df, target_column="converted", positive_label="1", confirmed_features=features, seed=42
    )
    run = train_tabpfn_run(
        split,
        temporary_build_preprocessor("tabpfn", split.numeric_columns, split.categorical_columns),
        dataset=DatasetFingerprint(sha256="d" * 64, rows=len(df), columns=df.shape[1]),
        prediction_moment="before first call",
        primary_metric="pr_auc",
        k=4,
        calibrate=True,
        device="cpu",
    )
    assert run.metadata.model_type == "tabpfn"
    assert run.metadata.classes == [0, 1]
    assert run.experiment_record.model_version == TABPFN_MODEL_VERSION
    assert run.experiment_record.model_license is not None
    assert "tabpfn" in run.experiment_record.library_versions
    assert "torch" in run.experiment_record.library_versions
    _assert_metrics_in_unit_range(run.experiment_record.validation_metrics, expect_k=True)

    session = store.create(df.to_csv(index=False).encode("utf-8"))
    save_run_artifacts(
        store,
        session.session_id,
        run.run_id,
        model=run.model,
        pipeline=run.pipeline,
        metadata=run.metadata,
        experiment_record=run.experiment_record,
        calibrator=run.calibrator,
    )
    run_dir = store.resolve_in_session(session.session_id, RUNS_DIRNAME, run.run_id)
    reloaded = joblib.load(run_dir / MODEL_FILENAME)
    reloaded_pipe = joblib.load(run_dir / PIPELINE_FILENAME)
    probs = reloaded.predict_proba(reloaded_pipe.transform(split.X_sel))[:, -1]
    assert probs.shape == (len(split.X_sel),)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))


@pytest.mark.skipif(
    not has_local_tabpfn_v2_weights(),
    reason="TabPFN v2 weights are not cached locally (CI runs weights-free).",
)
def test_real_tabpfn_v2_subprocess_reload_without_cache_or_network(store, tmp_path):
    """Saved model.joblib runs predict_proba without refit, network, or original checkpoint."""
    cached_ckpt = find_local_v2_checkpoint()
    assert cached_ckpt is not None

    ephemeral_dir = tmp_path / "ephemeral_ckpt"
    ephemeral_dir.mkdir()
    ephemeral_ckpt = ephemeral_dir / cached_ckpt.name
    shutil.copy2(cached_ckpt, ephemeral_ckpt)

    df = _build_imbalanced_leads_df(n_rows=40, pos_rate=0.40, seed=42)
    features = ["pages_visited", "emails_opened", "lead_source"]
    split = temporary_prepare_split(
        df, target_column="converted", positive_label="1", confirmed_features=features, seed=42
    )
    run = train_tabpfn_run(
        split,
        temporary_build_preprocessor("tabpfn", split.numeric_columns, split.categorical_columns),
        dataset=DatasetFingerprint(sha256="e" * 64, rows=len(df), columns=df.shape[1]),
        prediction_moment="before first call",
        primary_metric="pr_auc",
        k=4,
        calibrate=True,
        device="cpu",
        model_factory=lambda *, seed, device="cpu": create_tabpfn_v2_classifier(
            seed=seed, device=device, model_path=ephemeral_ckpt
        ),
    )
    expected_probs = run.model.predict_proba(run.pipeline.transform(split.X_sel))[:, -1]

    session = store.create(df.to_csv(index=False).encode("utf-8"))
    save_run_artifacts(
        store,
        session.session_id,
        run.run_id,
        model=run.model,
        pipeline=run.pipeline,
        metadata=run.metadata,
        experiment_record=run.experiment_record,
        calibrator=run.calibrator,
    )
    run_dir = store.resolve_in_session(session.session_id, RUNS_DIRNAME, run.run_id)
    x_sel_path = tmp_path / "x_sel.joblib"
    joblib.dump(split.X_sel, x_sel_path)

    # Remove the ephemeral checkpoint completely before spawning the isolated subprocess.
    shutil.rmtree(ephemeral_dir)
    assert not ephemeral_ckpt.exists()

    empty_cache = tmp_path / "empty_tabpfn_cache"
    empty_cache.mkdir()
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()

    child_script = """
import json, os, socket, sys
import joblib

def _forbid_network(*args, **kwargs):
    raise RuntimeError("Network access is disabled in offline artifact reload test.")

socket.socket = _forbid_network

model = joblib.load(sys.argv[1])
pipe = joblib.load(sys.argv[2])
X_sel = joblib.load(sys.argv[3])
orig_model_path = str(getattr(model, "model_path", ""))
probs = model.predict_proba(pipe.transform(X_sel))[:, -1]
print(json.dumps({
    "probs": [float(p) for p in probs],
    "orig_model_path_exists": os.path.exists(orig_model_path),
}))
"""
    env = {
        **os.environ,
        "TABPFN_MODEL_CACHE_DIR": str(empty_cache),
        "XDG_CACHE_HOME": str(empty_cache),
        "HOME": str(empty_home),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            child_script,
            str(run_dir / MODEL_FILENAME),
            str(run_dir / PIPELINE_FILENAME),
            str(x_sel_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["orig_model_path_exists"] is False
    sub_probs = np.asarray(payload["probs"], dtype=np.float64)
    assert sub_probs.shape == expected_probs.shape
    assert np.all(np.isfinite(sub_probs))
    assert np.all((sub_probs >= 0.0) & (sub_probs <= 1.0))
    assert np.allclose(sub_probs, expected_probs, atol=1e-7)
