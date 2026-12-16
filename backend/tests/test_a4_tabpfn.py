"""A4 consumption of PR #20 TabPFN runs, with separate real and weights-free cases."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from copy import copy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from app.core.errors import SessionCorrupted
from app.core.session_store import SessionStore
from app.main import create_app
from app.ml.calibration import _fit_isotonic_calibrator, _fit_platt_calibrator
from app.ml.contracts import temporary_build_preprocessor, temporary_prepare_split
from app.ml.storage import (
    CALIBRATOR_FILENAME,
    EXPERIMENT_RECORD_FILENAME,
    METADATA_FILENAME,
    save_evaluation_record,
    save_run_artifacts,
)
from app.ml.tabpfn_support import (
    TABPFN_DEFAULT_CHECKPOINT,
    find_local_v2_checkpoint,
    has_local_tabpfn_v2_weights,
    tabpfn_limits_metadata,
)
from app.ml.train import train_tabpfn_run
from app.schemas.experiment import DatasetFingerprint
from app.schemas.workflow import CalibrationReport
from app.scoring.loader import load_run
from app.scoring.score import score_leads
from app.scoring.tabpfn import validate_fitted_tabpfn
from tests.helpers.model_fixture import build_model_run

FEATURES = ["activity", "visits", "channel"]


def _frame():
    rng = np.random.default_rng(42)
    activity, signal = rng.normal(size=(2, 80))
    return pd.DataFrame(
        {
            "activity": activity,
            "visits": rng.integers(0, 20, len(activity)),
            "channel": rng.choice(["direct", "web"], len(activity)),
            "converted": (activity + 0.3 * signal > 0).astype(int),
        }
    )


def _stub_factory(*, seed, device):
    """Deliberately wrong model identity, used only with explicit test doubles or rejection."""
    return LogisticRegression(random_state=seed), {
        "device": device,
        "model_version": "v2",
        "checkpoint": TABPFN_DEFAULT_CHECKPOINT,
        "ignore_pretraining_limits": False,
        "random_state": seed,
    }


def _train(frame, *, factory=None):
    split = temporary_prepare_split(
        frame,
        target_column="converted",
        positive_label="1",
        confirmed_features=FEATURES,
        seed=42,
    )
    run = train_tabpfn_run(
        split,
        temporary_build_preprocessor("tabpfn", split.numeric_columns, split.categorical_columns),
        dataset=DatasetFingerprint(
            sha256=hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest(),
            rows=len(frame),
            columns=frame.shape[1],
        ),
        prediction_moment="before first contact",
        primary_metric="pr_auc",
        k=8,
        model_factory=factory,
        device="cpu",
    )
    return run


def _publish(store, session, run, *, alternate=None):
    # Controlled winner fixture. The production selector is exercised by the API smoke run.
    record = run.experiment_record.model_copy(
        update={
            "selected_for_test": True,
            "test_evaluation_count": 1,
            "test_metrics": run.experiment_record.validation_metrics,
        }
    )
    directory = save_run_artifacts(
        store,
        session,
        run.run_id,
        model=run.model,
        pipeline=run.pipeline,
        metadata=run.metadata,
        experiment_record=record,
        calibrator=run.calibrator,
    )
    models = [{"model_name": "tabpfn", "status": "ok", "run_id": run.run_id}]
    if alternate:
        models.append(
            {"model_name": "logistic_regression", "status": "ok", "run_id": alternate.run_id}
        )
    save_evaluation_record(
        store,
        session,
        {
            "schema_version": 1,
            "selection_basis": record.selection_basis,
            "selected_run_id": run.run_id,
            "selected_model": record.model_name,
            "run_ids": [model["run_id"] for model in models],
            "models": models,
            "seed": record.seed,
            "primary_metric": record.primary_metric,
            "split_strategy": record.split_strategy,
            "test_evaluation_count": record.test_evaluation_count,
        },
    )
    return directory


def _calibrated(run, method):
    # Controlled run-bound artifacts built by A3's calibrator writers.
    p = np.linspace(0.05, 0.95, 10)
    labels = [0, 0, 0, 1, 0, 1, 1, 0, 1, 1]
    if method == "platt":
        calibrator, _ = _fit_platt_calibrator(p, labels, seed=42, run_id=run.run_id)
    else:
        calibrator, _ = _fit_isotonic_calibrator(p, labels, run_id=run.run_id)
    assert calibrator is not None
    metadata = run.metadata.model_copy(
        update={"score_type": "calibrated", "calibration_method": method}
    )
    record = run.experiment_record.model_copy(
        update={
            "score_type": "calibrated",
            "calibration": CalibrationReport(
                selected_method=method,
                score_type="calibrated",
                calibration_set_size=len(p),
                selection_set_size=8,
                isotonic_min_rows=2,
                n_bins=10,
            ),
        }
    )
    return replace(run, metadata=metadata, experiment_record=record, calibrator=calibrator)


def _fail_if_called(monkeypatch, *locations):
    forbidden = Mock(side_effect=AssertionError("unexpected call"))
    for location in locations:
        monkeypatch.setattr(location, forbidden)
    return forbidden


@pytest.mark.parametrize("method", [None, "platt", "isotonic"])
def test_tabpfn_score_api_uses_selected_run_and_saved_calibration(settings, monkeypatch, method):
    app = create_app(settings)
    frame = _frame()
    store = app.state.sieve.store
    sid = store.create(frame.to_csv(index=False).encode()).session_id
    alternate = build_model_run(store, sid, features=FEATURES)
    run = _train(frame, factory=_stub_factory)
    if method:
        run = _calibrated(run, method)
    _publish(store, sid, run, alternate=alternate)
    # The artifact and calibration loaders remain active; the stub identity is bypassed here only.
    monkeypatch.setattr("app.scoring.loader.require_tabpfn_device", lambda _: None)
    monkeypatch.setattr("app.scoring.loader.validate_fitted_tabpfn", lambda *_: None)
    forbidden = _fail_if_called(
        monkeypatch,
        "app.scoring.score.compute_grouped_shap",
        "app.scoring.score.compute_tree_grouped_shap",
        "app.scoring.score.historical_validation",
    )
    leads = frame.iloc[:3][FEATURES].copy()
    leads = pd.concat([leads, leads.iloc[[0]]], ignore_index=True)
    raw = run.model.predict_proba(run.pipeline.transform(leads))[:, 1]
    expected = raw if method is None else run.calibrator.calibrate(raw)
    with TestClient(app) as client:
        for upload in (leads, leads.iloc[[1, 0, 2, 3]]):
            res = client.post(
                f"/api/v1/sessions/{sid}/score",
                files={"file": ("leads.csv", upload.to_csv(index=False), "text/csv")},
            )
            assert res.status_code == 200, res.text
            result = res.json()
            assert result["model_version"] == f"{run.run_id} (v2)"
            assert result["score_kind"] == (
                "relative_score" if method is None else "calibrated_probability"
            )
            lookup = dict(zip(leads.itertuples(index=False, name=None), expected, strict=True))
            scores = np.array([lookup[row] for row in upload.itertuples(index=False, name=None)])
            order = np.lexsort((np.arange(len(upload)), -scores))
            assert [lead["row_index"] for lead in result["leads"]] == list(order)
            assert [lead["rank"] for lead in result["leads"]] == list(range(1, len(upload) + 1))
            np.testing.assert_allclose([lead["score"] for lead in result["leads"]], scores[order])
            assert all(not lead["top_factors"] for lead in result["leads"])
            assert [item["code"] for item in result["warnings"]] == ["TOP_FACTORS_UNAVAILABLE"]
    assert score_leads(store, sid, leads, factor_rows=0).warnings == []
    assert load_run(store, sid, alternate.run_id)[0].metadata.model_type == "logistic_regression"
    forbidden.assert_not_called()


def test_tabpfn_explain_api_declines_selected_model_before_unpickling(settings, monkeypatch):
    app = create_app(settings)
    frame = _frame()
    store = app.state.sieve.store
    sid = store.create(frame.to_csv(index=False).encode()).session_id
    alternate = build_model_run(store, sid, features=FEATURES)
    _publish(store, sid, _train(frame, factory=_stub_factory), alternate=alternate)
    forbidden = _fail_if_called(
        monkeypatch,
        "app.scoring.loader._load_binary",
        "app.scoring.loader.require_tabpfn_device",
        "app.explain.shap_explain.historical_validation",
        "app.explain.shap_explain._historical_shap",
    )
    with TestClient(app) as client:
        url = f"/api/v1/sessions/{sid}/explain"
        for res in (
            client.get(url + "/global"),
            client.post(url + "/local", json={"row_index": 0}),
        ):
            assert res.status_code == 422, res.text
            assert res.json()["error"]["code"] == "EXPLANATION_UNAVAILABLE"
            assert "TabPFN v2" in res.json()["error"]["message"]
    forbidden.assert_not_called()


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("version", "model version is unsupported"),
        ("checkpoint", "incompatible checkpoint or limits metadata"),
        ("limits", "incompatible checkpoint or limits metadata"),
        ("classes", "unexpected class order"),
        ("schema", "invalid feature mapping"),
        ("dependency", "runtime is unavailable"),
        ("device", "requires an unavailable device"),
        ("calibrator", "does not belong to this training run"),
    ],
)
def test_tabpfn_selected_run_fails_closed_before_binary_model_load(
    store, monkeypatch, fault, message
):
    frame = _frame()
    sid = store.create(frame.to_csv(index=False).encode()).session_id
    alternate = build_model_run(store, sid, features=FEATURES)
    run = _train(frame, factory=_stub_factory)
    if fault == "calibrator":
        run = _calibrated(run, "platt")
    directory = _publish(store, sid, run, alternate=alternate)
    path = directory / EXPERIMENT_RECORD_FILENAME
    record = json.loads(path.read_text(encoding="utf-8"))
    metadata_path = directory / METADATA_FILENAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if fault == "version":
        record["model_version"] = "v3"
    elif fault == "checkpoint":
        record["hyperparameters"]["checkpoint"] = "different.ckpt"
    elif fault == "limits":
        record["model_limits"]["cpu_limit_overridden"] = True
    elif fault == "classes":
        metadata["classes"] = [1, 0]
    elif fault == "schema":
        metadata["feature_groups"] = {}
    elif fault == "dependency":
        monkeypatch.setitem(sys.modules, "tabpfn", None)
    elif fault == "device":
        record["hyperparameters"]["device"] = "cuda"
        record["model_limits"] = tabpfn_limits_metadata(device="cuda")
        monkeypatch.setitem(
            sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        )
        monkeypatch.setitem(sys.modules, "tabpfn", SimpleNamespace(TabPFNClassifier=object))
    else:
        monkeypatch.setattr("app.scoring.loader.require_tabpfn_device", lambda _: None)
        wrong_calibrator = copy(run.calibrator)
        wrong_calibrator.run_id = alternate.run_id
        joblib.dump(wrong_calibrator, directory / CALIBRATOR_FILENAME)
    path.write_text(json.dumps(record), encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    forbidden = _fail_if_called(monkeypatch, "app.scoring.loader._load_binary")
    with pytest.raises(SessionCorrupted, match=message):
        load_run(store, sid)
    forbidden.assert_not_called()


@pytest.fixture(scope="module")
def genuine_tabpfn(tmp_path_factory):
    path = tmp_path_factory.mktemp("tp")
    frame = _frame()
    # Fit using a private copy whose original path can be made absent for reload verification.
    cache = path / "weights"
    cache.mkdir()
    checkpoint = find_local_v2_checkpoint()
    assert checkpoint is not None
    shutil.copyfile(checkpoint, cache / checkpoint.name)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("TABPFN_MODEL_CACHE_DIR", str(cache))
        run = _train(frame)
    (cache / checkpoint.name).unlink()
    store = SessionStore(path / "s", 24)
    session = store.create(frame.to_csv(index=False).encode()).session_id
    _publish(store, session, run)
    return path, frame, store, session, run


@pytest.mark.skipif(not has_local_tabpfn_v2_weights(), reason="TabPFN v2 weights are absent.")
def test_genuine_tabpfn_artifacts_score_offline_in_a_fresh_process(genuine_tabpfn):
    path, frame, store, sid, run = genuine_tabpfn
    empty = path / "empty"
    empty.mkdir()
    leads = frame.iloc[np.resize(np.arange(len(frame)), 129)][FEATURES]
    csv = path / "leads.csv"
    leads.to_csv(csv, index=False)
    expected = run.model.predict_proba(run.pipeline.transform(pd.read_csv(csv)))[:, 1]
    child = r"""
import json, os, sys
from pathlib import Path
def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname"):
        raise AssertionError("This scoring process must be offline")
sys.addaudithook(offline)
import pandas as pd
from tabpfn import TabPFNClassifier
from sklearn.compose import ColumnTransformer
from app.core.session_store import SessionStore
from app.scoring.score import score_leads
def forbidden(*args, **kwargs):
    raise AssertionError("Cannot fit, reconstruct, or download during scoring")
TabPFNClassifier.fit = forbidden
TabPFNClassifier._initialize_model_variables = forbidden
ColumnTransformer.fit = ColumnTransformer.fit_transform = forbidden
store = SessionStore(Path(sys.argv[1]), 24)
leads = pd.read_csv(sys.argv[3])
score = score_leads(store, sys.argv[2], leads)
assert not list(Path(os.environ["TABPFN_MODEL_CACHE_DIR"]).iterdir())
print(score.model_dump_json())
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", child, str(path / "s"), sid, str(csv)],
        env=dict(os.environ, TABPFN_MODEL_CACHE_DIR=str(empty), HF_HUB_OFFLINE="1"),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    scored = json.loads(proc.stdout.strip().splitlines()[-1])
    assert scored["score_kind"] == "relative_score"
    assert scored["model_version"] == f"{run.run_id} (v2)"
    assert scored["scored_count"] == len(leads)
    assert scored["warnings"][0]["code"] == "TOP_FACTORS_UNAVAILABLE"
    positions = [item["row_index"] for item in scored["leads"]]
    assert sorted(positions) == list(range(len(leads)))
    np.testing.assert_allclose(
        [item["score"] for item in scored["leads"]], expected[positions], atol=1e-6, rtol=0
    )


@pytest.mark.skipif(not has_local_tabpfn_v2_weights(), reason="TabPFN v2 weights are absent.")
def test_genuine_tabpfn_fitted_contract_rejects_artifact_mismatches(genuine_tabpfn):
    from tabpfn import TabPFNClassifier

    _, _, store, sid, run = genuine_tabpfn
    bundle, record = load_run(store, sid)
    for model, error in (
        (LogisticRegression(), "does not match"),
        (TabPFNClassifier(), "not fitted"),
    ):
        with pytest.raises((SessionCorrupted, ValueError), match=error):
            validate_fitted_tabpfn(model, run.metadata, record)
    for attr, value, error in (
        ("classes_", [1, 0], "class contract"),
        ("n_features_in_", 1, "feature schema"),
        ("fit_mode", "low_memory", "fitted context"),
        ("model_path", "different.ckpt", "v2 checkpoint contract"),
        ("devices_", (), "device metadata"),
    ):
        model = copy(bundle.model)
        setattr(model, attr, value)
        with pytest.raises(SessionCorrupted, match=error):
            validate_fitted_tabpfn(model, run.metadata, record)


@pytest.mark.skipif(not has_local_tabpfn_v2_weights(), reason="TabPFN v2 weights are absent.")
@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_genuine_tabpfn_applies_the_saved_calibrator(genuine_tabpfn, store, monkeypatch, method):
    path, frame, _, _, fitted = genuine_tabpfn
    run = _calibrated(fitted, method)
    sid = store.create(frame.to_csv(index=False).encode()).session_id
    _publish(store, sid, run)
    monkeypatch.setenv("TABPFN_MODEL_CACHE_DIR", str(path / "weights"))
    leads = frame.iloc[:4][FEATURES].copy()
    leads = pd.concat([leads, leads.iloc[[0]]], ignore_index=True)
    expected = run.calibrator.calibrate(
        run.model.predict_proba(run.pipeline.transform(leads))[:, 1]
    )
    output = score_leads(store, sid, leads, factor_rows=0)
    order = np.lexsort((np.arange(len(leads)), -expected))
    assert output.score_kind == "calibrated_probability"
    assert [row.row_index for row in output.leads] == list(order)
    np.testing.assert_array_equal([row.score for row in output.leads], expected[order])
