"""Warning acknowledgement and override recording (A1, T-014, FR-007)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config.thresholds import get_thresholds
from app.main import create_app
from app.ml.storage import load_experiment_record

LEAK = "LEAKAGE_STRONG_PREDICTOR:converted_flag_copy"


@pytest.fixture
def client(settings):
    # The fixtures are small; the per-split size gate (T-047) has its own tests.
    thresholds = get_thresholds().model_copy(update={"min_split_class_count": 2})
    with TestClient(create_app(settings, thresholds)) as test_client:
        yield test_client


def _config(features, acknowledged):
    return {
        "target_column": "converted",
        "positive_label": "1",
        "prediction_moment": "after first contact, before demo",
        "confirmed_features": features,
        "acknowledged_warnings": acknowledged,
    }


@pytest.fixture
def leaky_session(client, fixture_bytes):
    """A session whose only WARNING is the leaky column."""
    session_id = _upload(client, fixture_bytes, "leaky_leads.csv")
    _save(client, session_id, [])
    quality = client.get(f"/api/v1/sessions/{session_id}/quality").json()
    assert [f["id"] for f in quality["findings"] if f["severity"] == "WARNING"] == [LEAK]
    return session_id


def _upload(client, fixture_bytes, name):
    res = client.post("/api/v1/sessions", files={"file": (name, fixture_bytes(name), "text/csv")})
    assert res.status_code == 201, res.text
    return res.json()["session_id"]


def _save(client, session_id, acknowledged):
    res = client.put(
        f"/api/v1/sessions/{session_id}/config",
        json=_config(["industry", "pages_visited", "converted_flag_copy"], acknowledged),
    )
    assert res.status_code == 200, res.text


def _train(client, session_id):
    return client.post(
        f"/api/v1/sessions/{session_id}/train", json={"models": ["logistic_regression"]}
    )


def _trained_run(client, session_id):
    res = _train(client, session_id)
    assert res.status_code == 202, res.text
    jobs = client.app.state.sieve.jobs
    jobs.wait(res.json()["job_id"], timeout=20)
    job = jobs.get(session_id, res.json()["job_id"])
    assert job.status == "SUCCEEDED", job
    return job.result["run_ids"][0]


def _export_overrides(client, session_id):
    return client.get(f"/api/v1/sessions/{session_id}/export").json()["user_overrides"]


@pytest.mark.parametrize("acknowledged", [[], ["SOMETHING_ELSE:dataset"]])
def test_training_is_refused_until_warnings_are_accepted(client, leaky_session, acknowledged):
    _save(client, leaky_session, acknowledged)
    res = _train(client, leaky_session)
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "WARNINGS_NOT_ACKNOWLEDGED"
    assert "converted_flag_copy" not in res.text  # no dataset content in errors


def test_accepted_warnings_are_recorded_and_unknown_ids_are_not(client, leaky_session):
    _save(client, leaky_session, [LEAK, "UNKNOWN:dataset"])
    run_id = _trained_run(client, leaky_session)
    record = load_experiment_record(client.app.state.sieve.store, leaky_session, run_id)
    assert record.user_overrides == [LEAK]
    assert _export_overrides(client, leaky_session) == [LEAK]


def test_unticking_later_keeps_what_the_run_recorded(client, leaky_session):
    _save(client, leaky_session, [LEAK])
    _trained_run(client, leaky_session)
    _save(client, leaky_session, [])
    assert _export_overrides(client, leaky_session) == [LEAK]
    assert _train(client, leaky_session).status_code == 422


def test_blockers_cannot_be_overridden(client, fixture_bytes):
    session_id = _upload(client, fixture_bytes, "tiny.csv")
    url = f"/api/v1/sessions/{session_id}"
    config = _config(["industry"], [])
    assert client.put(f"{url}/config", json=config).status_code == 200
    findings = client.get(f"{url}/quality").json()["findings"]
    assert any(f["severity"] == "BLOCKER" for f in findings)

    config["acknowledged_warnings"] = [f["id"] for f in findings]
    assert client.put(f"{url}/config", json=config).status_code == 200
    res = _train(client, session_id)
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "QUALITY_BLOCKED"
