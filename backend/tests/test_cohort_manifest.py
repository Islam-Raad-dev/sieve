from __future__ import annotations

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
