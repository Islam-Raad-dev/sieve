from __future__ import annotations

import threading

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config.thresholds import get_thresholds
from app.data.cohort_manifest import (
    CohortManifest,
    load_locked_split,
    lock_cohort,
    recover_interrupted_cohorts,
    update_manifest_status,
)
from app.data.split_artifacts import load_split_artifact
from app.main import create_app
from app.ml.train import make_train_job
from app.schemas.workflow import SessionConfigResponse


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, get_thresholds())) as test_client:
        yield test_client


def _configured_session(client):
    rng = np.random.default_rng(42)
    labels = np.array(["won", "lost"] * 400)
    frame = pd.DataFrame(
        {
            "converted": labels,
            "signal": rng.normal(np.where(labels == "won", 1.0, -1.0), 0.8),
            "channel": rng.choice(["web", "referral", "partner"], size=len(labels)),
        }
    )
    response = client.post(
        "/api/v1/sessions",
        files={"file": ("synthetic.csv", frame.to_csv(index=False).encode(), "text/csv")},
    )
    assert response.status_code == 201, response.text
    session_id = response.json()["session_id"]
    config = client.put(
        f"/api/v1/sessions/{session_id}/config",
        json={
            "target_column": "converted",
            "positive_label": "won",
            "prediction_moment": "before demo",
            "confirmed_features": ["signal", "channel"],
            "acknowledged_warnings": ["LEAKAGE_STRONG_PREDICTOR:signal"],
        },
    )
    assert config.status_code == 200, config.text
    return session_id


def test_pretraining_eda_uses_persisted_manifest_and_disclosure_defaults(client, monkeypatch):
    session_id = _configured_session(client)

    locked = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": 42})

    assert locked.status_code == 200, locked.text
    manifest = locked.json()
    assert manifest["revision"] == 1
    assert manifest["seed"] == 42
    assert manifest["status"] == "LOCKED"
    assert manifest["algorithm_version"] == "cohort-lock-v1"
    assert manifest["demo_min_cell_count"] == 5
    assert manifest["charts_available"] is False
    assert manifest["disclosure_status"] == "suppressed_until_privacy_approval"

    session = client.get(f"/api/v1/sessions/{session_id}").json()
    assert session["cohort_manifest"] == manifest

    def fail_if_resplit(*args, **kwargs):
        pytest.fail("GET EDA must consume the persisted split")

    monkeypatch.setattr("app.data.cohort_manifest.prepare_split_with_provenance", fail_if_resplit)
    report_response = client.get(f"/api/v1/sessions/{session_id}/eda")
    assert report_response.status_code == 200, report_response.text
    report = report_response.json()
    assert report["analysis_status"] == "suppressed"
    assert report["charts"] == []
    assert report["conversion_rate"] is None
    assert report["target_distribution"] is None
    assert report["provenance"]["cohort_revision"] == manifest["revision"]
    assert report["provenance"]["split_artifact_ref"] == manifest["split_artifact_ref"]
    assert any("at least 5" in limitation for limitation in report["limitations"])

    repeated = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": 42})
    assert repeated.status_code == 200, repeated.text
    assert repeated.json()["revision"] == manifest["revision"]
    assert repeated.json()["split_artifact_ref"] == manifest["split_artifact_ref"]


def test_training_reloads_and_reuses_locked_membership_without_resplitting(client, monkeypatch):
    session_id = _configured_session(client)
    response = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": 42})
    assert response.status_code == 200, response.text
    state = client.app.state.sieve
    locked = CohortManifest.model_validate(state.store.load(session_id).cohort_manifest)
    config = state.store.load(session_id).config
    _, original = load_locked_split(
        state.store, session_id, SessionConfigResponse.model_validate(config)
    )

    def fail_if_resplit(*args, **kwargs):
        pytest.fail("training must not generate a replacement split")

    import app.ml.train as train_module

    monkeypatch.setattr(train_module, "prepare_split_with_provenance", fail_if_resplit)
    job = make_train_job(state.store, state.thresholds)
    result = job(
        {
            "session_id": session_id,
            "models": ["logistic_regression"],
            "seed": 42,
            "cohort_revision": locked.revision,
        },
        lambda progress, message="": None,
    )

    assert result is not None
    assert result["run_ids"]
    run_artifact = load_split_artifact(state.store, session_id, result["run_ids"][0])
    assert run_artifact.train == original.train
    assert run_artifact.calibration == original.calibration
    assert run_artifact.selection == original.selection
    assert run_artifact.test == original.test
    saved = CohortManifest.model_validate(state.store.load(session_id).cohort_manifest)
    assert saved.status == "TRAINED"
    assert saved.selected_run_id == result["selected_run_id"]


def test_duplicate_train_rejection_keeps_active_manifest_training(client, monkeypatch):
    session_id = _configured_session(client)
    locked = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": 42})
    assert locked.status_code == 200, locked.text

    started = threading.Event()
    release = threading.Event()

    def wait_for_release(*args, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return {"selected_run_id": None}

    monkeypatch.setattr("app.ml.train.train_models_job", wait_for_release)
    state = client.app.state.sieve
    first = client.post(
        f"/api/v1/sessions/{session_id}/train",
        json={"models": ["logistic_regression"]},
    )
    assert first.status_code == 202, first.text
    try:
        assert started.wait(timeout=5)
        active = CohortManifest.model_validate(state.store.load(session_id).cohort_manifest)
        assert active.status == "TRAINING"

        duplicate = client.post(
            f"/api/v1/sessions/{session_id}/train",
            json={"models": ["logistic_regression"]},
        )
        assert duplicate.status_code == 409, duplicate.text
        unchanged = CohortManifest.model_validate(state.store.load(session_id).cohort_manifest)
        assert unchanged.status == "TRAINING"
        assert unchanged.revision == active.revision

        config = client.put(
            f"/api/v1/sessions/{session_id}/config",
            json={
                "target_column": "converted",
                "positive_label": "won",
                "prediction_moment": "before qualification call",
                "confirmed_features": ["signal"],
            },
        )
        assert config.status_code == 422, config.text
        assert config.json()["error"]["code"] == "VALIDATION_ERROR"
    finally:
        release.set()

    state.jobs.wait(first.json()["job_id"], timeout=5)
    assert state.jobs.get(session_id, first.json()["job_id"]).status == "SUCCEEDED"


def test_train_job_is_created_before_heavy_operation_lock_is_available(client):
    session_id = _configured_session(client)
    state = client.app.state.sieve

    with state.jobs.heavy_operation():
        response = client.post(
            f"/api/v1/sessions/{session_id}/train",
            json={"models": ["logistic_regression"]},
        )
        assert response.status_code == 202, response.text
        job = state.jobs.get(session_id, response.json()["job_id"])
        assert job.status == "QUEUED"

    state.jobs.wait(response.json()["job_id"], timeout=20)
    finished = state.jobs.get(session_id, response.json()["job_id"])
    assert finished.status == "SUCCEEDED", finished.model_dump()


def test_train_without_seed_reuses_nondefault_locked_cohort(client):
    session_id = _configured_session(client)
    state = client.app.state.sieve
    locked = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": 7})
    assert locked.status_code == 200, locked.text
    manifest = CohortManifest.model_validate(state.store.load(session_id).cohort_manifest)
    _, original = load_locked_split(
        state.store,
        session_id,
        SessionConfigResponse.model_validate(state.store.load(session_id).config),
    )

    response = client.post(
        f"/api/v1/sessions/{session_id}/train",
        json={"models": ["logistic_regression"]},
    )
    assert response.status_code == 202, response.text
    state.jobs.wait(response.json()["job_id"], timeout=20)
    job = state.jobs.get(session_id, response.json()["job_id"])
    assert job.status == "SUCCEEDED", job.model_dump()

    active = CohortManifest.model_validate(state.store.load(session_id).cohort_manifest)
    trained = load_split_artifact(state.store, session_id, job.result["run_ids"][0])
    assert active.revision == manifest.revision
    assert active.seed == 7
    assert trained.seed == 7
    assert trained.train == original.train
    assert trained.calibration == original.calibration
    assert trained.selection == original.selection
    assert trained.test == original.test


def test_config_update_invalidates_manifest_and_next_lock_creates_revision(client):
    session_id = _configured_session(client)
    first = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": 42})
    assert first.status_code == 200, first.text

    changed = client.put(
        f"/api/v1/sessions/{session_id}/config",
        json={
            "target_column": "converted",
            "positive_label": "won",
            "prediction_moment": "before qualification call",
            "confirmed_features": ["signal"],
        },
    )
    assert changed.status_code == 200, changed.text
    assert client.get(f"/api/v1/sessions/{session_id}").json()["cohort_manifest"] is None

    second = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": 42})
    assert second.status_code == 200, second.text
    assert second.json()["revision"] == 2
    assert second.json()["split_artifact_ref"] != first.json()["split_artifact_ref"]


def test_restart_recovery_keeps_saved_split_and_allows_retry(client):
    session_id = _configured_session(client)
    first = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": 42})
    assert first.status_code == 200, first.text
    store = client.app.state.sieve.store
    manifest = CohortManifest.model_validate(store.load(session_id).cohort_manifest)
    update_manifest_status(store, session_id, manifest.revision, "TRAINING")

    assert recover_interrupted_cohorts(store) == 1
    failed = CohortManifest.model_validate(store.load(session_id).cohort_manifest)
    assert failed.status == "FAILED"
    assert failed.split_artifact_ref == manifest.split_artifact_ref

    retry = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": 42})
    assert retry.status_code == 200, retry.text
    assert retry.json()["revision"] == manifest.revision
    assert retry.json()["split_artifact_ref"] == manifest.split_artifact_ref


def test_manifest_publication_failure_does_not_activate_partial_lock(client, monkeypatch):
    session_id = _configured_session(client)
    state = client.app.state.sieve
    import app.data.cohort_manifest as manifest_module

    original_write = manifest_module.atomic_write_json

    def fail_revision_write(path, payload):
        if "revisions" in path.parts:
            raise OSError("test publication failure")
        original_write(path, payload)

    monkeypatch.setattr(manifest_module, "atomic_write_json", fail_revision_write)
    with pytest.raises(OSError, match="test publication failure"):
        lock_cohort(
            state.store,
            session_id,
            seed=42,
            thresholds=state.thresholds,
        )

    metadata = state.store.load(session_id)
    assert metadata.cohort_manifest is None
    assert metadata.cohort_revision == 0


def test_eda_fails_closed_when_locked_split_digest_changes(client):
    session_id = _configured_session(client)
    response = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": 42})
    assert response.status_code == 200, response.text
    state = client.app.state.sieve
    manifest = CohortManifest.model_validate(state.store.load(session_id).cohort_manifest)
    split_path = state.store.resolve_in_session(
        session_id, "runs", manifest.split_run_id, "split.json"
    )
    split_path.write_bytes(split_path.read_bytes() + b"\n")

    report = client.get(f"/api/v1/sessions/{session_id}/eda")
    assert report.status_code == 409
    assert report.json()["error"]["code"] == "SESSION_CORRUPTED"


def test_queued_train_job_rejected_when_locked_cohort_relocked_before_worker_starts(
    client, monkeypatch
):
    session_id = _configured_session(client)
    state = client.app.state.sieve
    first_lock = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": 7})
    assert first_lock.status_code == 200, first_lock.text
    assert first_lock.json()["revision"] == 1

    worker_ready = threading.Event()
    allow_worker = threading.Event()
    original_run = state.jobs._run

    def paused_run(record, params):
        if record.kind == "train":
            worker_ready.set()
            assert allow_worker.wait(timeout=5)
        return original_run(record, params)

    monkeypatch.setattr(state.jobs, "_run", paused_run)
    queued = client.post(
        f"/api/v1/sessions/{session_id}/train",
        json={"models": ["logistic_regression"], "seed": 7},
    )
    assert queued.status_code == 202, queued.text
    job_id = queued.json()["job_id"]
    try:
        assert worker_ready.wait(timeout=5)
        assert state.jobs.get(session_id, job_id).status == "QUEUED"

        relocked = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": 19})
        assert relocked.status_code == 200, relocked.text
        rev2_manifest = relocked.json()
        assert rev2_manifest["revision"] == 2
        assert rev2_manifest["seed"] == 19

        eda = client.get(f"/api/v1/sessions/{session_id}/eda")
        assert eda.status_code == 200, eda.text
        assert eda.json()["provenance"]["cohort_revision"] == 2

        config = SessionConfigResponse.model_validate(state.store.load(session_id).config)
        _, rev2_split = load_locked_split(state.store, session_id, config, expected_revision=2)
    finally:
        allow_worker.set()

    state.jobs.wait(job_id, timeout=20)
    finished = state.jobs.get(session_id, job_id)
    assert finished.status == "FAILED", finished.model_dump()
    assert finished.error is not None
    assert finished.error.code == "VALIDATION_ERROR"

    metadata = state.store.load(session_id)
    assert metadata.cohort_revision == 2
    active = CohortManifest.model_validate(metadata.cohort_manifest)
    assert active.revision == 2
    assert active.status == "LOCKED"
    assert active.seed == 19
    assert active.split_artifact_ref == rev2_manifest["split_artifact_ref"]
    _, after_split = load_locked_split(state.store, session_id, config, expected_revision=2)
    assert after_split.train == rev2_split.train
    assert after_split.test == rev2_split.test


def test_queued_unlocked_train_job_rejected_when_cohort_locked_before_worker_starts(
    client, monkeypatch
):
    session_id = _configured_session(client)
    state = client.app.state.sieve

    worker_ready = threading.Event()
    allow_worker = threading.Event()
    original_run = state.jobs._run

    def paused_run(record, params):
        if record.kind == "train":
            worker_ready.set()
            assert allow_worker.wait(timeout=5)
        return original_run(record, params)

    monkeypatch.setattr(state.jobs, "_run", paused_run)
    queued = client.post(
        f"/api/v1/sessions/{session_id}/train",
        json={"models": ["logistic_regression"], "seed": 7},
    )
    assert queued.status_code == 202, queued.text
    job_id = queued.json()["job_id"]
    try:
        assert worker_ready.wait(timeout=5)
        assert state.jobs.get(session_id, job_id).status == "QUEUED"

        locked = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": 19})
        assert locked.status_code == 200, locked.text
        rev1_manifest = locked.json()
        assert rev1_manifest["revision"] == 1
        assert rev1_manifest["seed"] == 19

        eda = client.get(f"/api/v1/sessions/{session_id}/eda")
        assert eda.status_code == 200, eda.text
        assert eda.json()["provenance"]["cohort_revision"] == 1

        config = SessionConfigResponse.model_validate(state.store.load(session_id).config)
        _, rev1_split = load_locked_split(state.store, session_id, config, expected_revision=1)
    finally:
        allow_worker.set()

    state.jobs.wait(job_id, timeout=20)
    finished = state.jobs.get(session_id, job_id)
    assert finished.status == "FAILED", finished.model_dump()
    assert finished.error is not None
    assert finished.error.code == "VALIDATION_ERROR"

    metadata = state.store.load(session_id)
    assert metadata.cohort_revision == 1
    active = CohortManifest.model_validate(metadata.cohort_manifest)
    assert active.revision == 1
    assert active.status == "LOCKED"
    assert active.seed == 19
    assert active.split_artifact_ref == rev1_manifest["split_artifact_ref"]
    _, after_split = load_locked_split(state.store, session_id, config, expected_revision=1)
    assert after_split.train == rev1_split.train
    assert after_split.test == rev1_split.test


def test_explicit_conflicting_train_seed_rejected_without_modifying_locked_cohort(client):
    session_id = _configured_session(client)
    state = client.app.state.sieve
    locked = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": 19})
    assert locked.status_code == 200, locked.text
    config = SessionConfigResponse.model_validate(state.store.load(session_id).config)
    _, original = load_locked_split(state.store, session_id, config, expected_revision=1)

    conflict = client.post(
        f"/api/v1/sessions/{session_id}/train",
        json={"models": ["logistic_regression"], "seed": 7},
    )
    assert conflict.status_code == 422, conflict.text
    assert conflict.json()["error"]["code"] == "VALIDATION_ERROR"

    metadata = state.store.load(session_id)
    assert metadata.cohort_revision == 1
    active = CohortManifest.model_validate(metadata.cohort_manifest)
    assert active.revision == 1
    assert active.status == "LOCKED"
    assert active.seed == 19
    assert active.split_artifact_ref == locked.json()["split_artifact_ref"]
    _, after_split = load_locked_split(state.store, session_id, config, expected_revision=1)
    assert after_split.train == original.train
    assert after_split.test == original.test


def test_explicit_matching_train_seed_succeeds_and_preserves_locked_cohort(client):
    session_id = _configured_session(client)
    state = client.app.state.sieve
    locked = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": 19})
    assert locked.status_code == 200, locked.text
    config = SessionConfigResponse.model_validate(state.store.load(session_id).config)
    _, original = load_locked_split(state.store, session_id, config, expected_revision=1)

    response = client.post(
        f"/api/v1/sessions/{session_id}/train",
        json={"models": ["logistic_regression"], "seed": 19},
    )
    assert response.status_code == 202, response.text
    state.jobs.wait(response.json()["job_id"], timeout=20)
    finished = state.jobs.get(session_id, response.json()["job_id"])
    assert finished.status == "SUCCEEDED", finished.model_dump()

    metadata = state.store.load(session_id)
    assert metadata.cohort_revision == 1
    active = CohortManifest.model_validate(metadata.cohort_manifest)
    assert active.revision == 1
    assert active.status == "TRAINED"
    assert active.seed == 19
    trained = load_split_artifact(state.store, session_id, finished.result["run_ids"][0])
    assert trained.seed == 19
    assert trained.train == original.train
    assert trained.calibration == original.calibration
    assert trained.selection == original.selection
    assert trained.test == original.test


def test_pretraining_cohort_locks_do_not_break_explain_or_score(client):
    session_id = _configured_session(client)
    new_leads = b"signal,channel\n0.5,web\n"

    for seed in (7, 19):
        locked = client.post(f"/api/v1/sessions/{session_id}/cohort/lock", json={"seed": seed})
        assert locked.status_code == 200, locked.text

        global_res = client.get(f"/api/v1/sessions/{session_id}/explain/global")
        assert global_res.status_code == 422, global_res.text
        assert global_res.json()["error"]["code"] == "VALIDATION_ERROR"
        assert (
            global_res.json()["error"]["message"]
            == "No trained model was found. Train a model first."
        )

        local_res = client.post(
            f"/api/v1/sessions/{session_id}/explain/local",
            json={"row_index": 0},
        )
        assert local_res.status_code == 422, local_res.text
        assert local_res.json()["error"]["code"] == "VALIDATION_ERROR"
        assert (
            local_res.json()["error"]["message"]
            == "No trained model was found. Train a model first."
        )

        score_res = client.post(
            f"/api/v1/sessions/{session_id}/score",
            files={"file": ("new_leads.csv", new_leads, "text/csv")},
        )
        assert score_res.status_code == 422, score_res.text
        assert score_res.json()["error"]["code"] == "VALIDATION_ERROR"
        assert (
            score_res.json()["error"]["message"]
            == "No trained model was found. Train a model first."
        )
