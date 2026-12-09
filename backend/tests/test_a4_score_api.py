"""Multipart Score API tests for the A4 integration."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config.thresholds import get_thresholds
from app.main import create_app
from app.ml.storage import load_evaluation_record
from app.scoring.score import score_leads
from tests.helpers.leads import make_leads, to_csv_bytes
from tests.helpers.model_fixture import build_model_run


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, get_thresholds())) as client:
        yield client


def upload(client, path, data, name="leads.csv"):
    return client.post(path, files={"file": (name, data, "text/csv")})


def assert_error(response, status, code):
    assert response.status_code == status, response.text
    assert set(response.json()) == {"error"}
    assert response.json()["error"]["code"] == code


@pytest.mark.parametrize(
    ("model", "seed", "calibrate", "kind"),
    [
        ("logistic_regression", 1, False, "relative_score"),
        ("xgboost", 2, True, "calibrated_probability"),
        ("random_forest", 2, True, "calibrated_probability"),
    ],
)
def test_multipart_score_matches_direct_inference(client, model, seed, calibrate, kind):
    state = client.app.state.sieve
    historical = to_csv_bytes(make_leads(seed=seed))
    session_id = state.store.create(historical).session_id
    run = build_model_run(state.store, session_id, model_name=model, calibrate=calibrate)
    leads = make_leads(8).drop(columns=["converted"])
    leads = pd.concat([leads, leads.iloc[[0]]], ignore_index=True)
    path = f"/api/v1/sessions/{session_id}/score"
    response = upload(client, path, to_csv_bytes(leads))
    assert response.status_code == 200, response.text
    result = response.json()
    assert result == score_leads(state.store, session_id, leads).model_dump(mode="json")
    assert result["score_kind"] == kind
    assert result["model_version"] == f"{run.run_id} (v1.0)"
    twins = [row for row in result["leads"] if row["row_index"] in (0, len(leads) - 1)]
    assert [row["row_index"] for row in twins] == [0, len(leads) - 1]
    assert twins[0]["score"] == twins[1]["score"]
    assert any(row["top_factors"] for row in result["leads"])
    registry = state.registry
    assert not registry.get("score_leads").llm_allowed
    assert "score_leads" not in {tool["name"] for tool in registry.describe_for_llm()}

    if calibrate:
        (run.run_dir / "calibrator.joblib").unlink()
        failure = upload(client, path, to_csv_bytes(leads))
        assert_error(failure, 409, "SESSION_CORRUPTED")
        assert "calibrator file is missing" in failure.json()["error"]["message"]


def test_score_validation_uses_existing_http_errors(client, monkeypatch):
    state = client.app.state.sieve
    session_id = state.store.create(to_csv_bytes(make_leads())).session_id
    path = f"/api/v1/sessions/{session_id}/score"
    assert_error(client.post(path), 422, "VALIDATION_ERROR")
    assert_error(upload(client, path, b'age\n"broken row\n'), 400, "MALFORMED_CSV")
    wrong_type = upload(client, path, b"age\n19\n", name="leads.xlsx")
    assert_error(wrong_type, 415, "UNSUPPORTED_FILE_TYPE")
    assert_error(upload(client, path, b"age\n19\n"), 422, "VALIDATION_ERROR")
    build_model_run(state.store, session_id, features=["company_size"])
    missing = upload(client, path, b"age\n19\n")
    assert_error(missing, 422, "VALIDATION_ERROR")
    assert "Required columns are missing" in missing.json()["error"]["message"]
    assert_error(
        upload(client, f"/api/v1/sessions/{'0' * 32}/score", b"age\n19\n"),
        404,
        "SESSION_NOT_FOUND",
    )
    monkeypatch.setattr(
        state, "thresholds", state.thresholds.model_copy(update={"max_upload_mb": 0.00001})
    )
    assert_error(upload(client, path, b"company_size\n30\n"), 413, "FILE_TOO_LARGE")


def test_supported_workflow_trains_once_then_scores_two_unlabeled_files(client):
    state = client.app.state.sieve
    historical = to_csv_bytes(make_leads(1200, seed=2))
    created = upload(client, "/api/v1/sessions", historical, "historical.csv")
    assert created.status_code == 201, created.text
    session_id = created.json()["session_id"]
    path = f"/api/v1/sessions/{session_id}"
    columns = ["industry", "lead_source", "company_size", "noise"]
    config = {
        "target_column": "converted",
        "positive_label": "1",
        "confirmed_features": columns,
        "prediction_moment": "before first demo",
    }
    configured = client.put(f"{path}/config", json=config)
    assert configured.status_code == 200, configured.text
    quality = client.get(f"{path}/quality")
    assert quality.status_code == 200 and quality.json()["can_continue"], quality.text
    warnings = [f["id"] for f in quality.json()["findings"] if f["severity"] == "WARNING"]
    request = {"models": ["logistic_regression"], "seed": 42}
    if warnings:
        assert_error(
            client.post(f"{path}/train", json=request), 422, "WARNINGS_NOT_ACKNOWLEDGED"
        )
        config["acknowledged_warnings"] = warnings
        acknowledged = client.put(f"{path}/config", json=config)
        assert acknowledged.status_code == 200, acknowledged.text

    job = client.post(f"{path}/train", json=request)
    assert job.status_code == 202, job.text
    job_id = job.json()["job_id"]
    state.jobs.wait(job_id, timeout=30)
    progress = client.get(f"{path}/jobs/{job_id}")
    assert progress.status_code == 200, progress.text
    assert progress.json()["status"] == "SUCCEEDED", progress.text
    publication = load_evaluation_record(state.store, session_id)
    winner = publication["selected_run_id"]
    assert winner
    alternate = build_model_run(state.store, session_id, features=columns)
    assert winner != alternate.run_id
    runs = state.store.resolve_in_session(session_id, "runs")
    jobs = state.store.resolve_in_session(session_id, "jobs")
    before = {p.relative_to(runs): p.read_bytes() for p in runs.rglob("*") if p.is_file()}
    job_files = sorted(p.name for p in jobs.iterdir())
    metadata = state.store.load(session_id)

    for seed in (3, 5):
        new = make_leads(12, seed=seed)[columns]
        scored = upload(client, f"{path}/score", to_csv_bytes(new), f"new-{seed}.csv")
        assert scored.status_code == 200, scored.text
        ranked = scored.json()
        assert ranked == score_leads(state.store, session_id, new).model_dump(mode="json")
        assert ranked["model_version"] == f"{winner} (v1.0)"
        assert any(row["top_factors"] for row in ranked["leads"])

    assert {p.relative_to(runs): p.read_bytes() for p in runs.rglob("*") if p.is_file()} == before
    assert sorted(p.name for p in jobs.iterdir()) == job_files
    assert state.store.load(session_id) == metadata
    assert state.store.dataset_path(session_id).read_bytes() == historical
    (runs / winner / "model.joblib").write_bytes(b"damaged")
    assert_error(upload(client, f"{path}/score", to_csv_bytes(new)), 409, "SESSION_CORRUPTED")
