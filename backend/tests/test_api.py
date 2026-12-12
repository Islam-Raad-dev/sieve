"""API tests through FastAPI's TestClient (needs fastapi + httpx from requirements-dev.txt)."""

from __future__ import annotations

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from app.config.thresholds import get_thresholds
from app.main import create_app

UNTRAINED_CALLS = [
    ("get", "/eda", {}),
    ("get", "/explain/global", {}),
    ("post", "/explain/local", {"json": {"row_index": 0}}),
    ("post", "/score", {"files": {"file": ("new.csv", b"a,b\n1,2\n", "text/csv")}}),
]


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, get_thresholds())) as c:
        yield c


@pytest.fixture
def session_id(client, fixture_bytes):
    files = {"file": ("clean_leads.csv", fixture_bytes("clean_leads.csv"), "text/csv")}
    res = client.post("/api/v1/sessions", files=files)
    assert res.status_code == 201, res.text
    return res.json()["session_id"]


def assert_error(res, status, code=None):
    assert res.status_code == status, res.text
    body = res.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message"}
    if code:
        assert body["error"]["code"] == code


def test_startup_deletes_expired_sessions(settings):
    app = create_app(settings, get_thresholds())
    store = app.state.sieve.store
    meta = store.create(b"expired\n1\n")
    store.save_metadata(meta.model_copy(update={"expires_at": meta.created_at - timedelta(1)}))

    with TestClient(app):
        assert not store.session_dir(meta.session_id).exists()


def test_health_works_without_llm_or_tabpfn(client):
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["llm"]["available"] is False
    assert body["llm"]["reason"]


def test_upload_clean_returns_inspection(client, fixture_bytes):
    files = {"file": ("clean_leads.csv", fixture_bytes("clean_leads.csv"), "text/csv")}
    res = client.post("/api/v1/sessions", files=files)
    assert res.status_code == 201
    body = res.json()
    assert body["inspection"]["rows"] == 300
    assert "stored only on this computer" in body["storage_note"]


@pytest.mark.parametrize(
    ("name", "content", "status", "code"),
    [
        ("empty.csv", None, 400, "EMPTY_FILE"),
        ("malformed.csv", None, 400, "MALFORMED_CSV"),
        ("leads.xlsx", b"PK\x03\x04", 415, "UNSUPPORTED_FILE_TYPE"),
        ("notes.txt", b"hello", 415, "UNSUPPORTED_FILE_TYPE"),
    ],
)
def test_bad_uploads_use_error_format(client, fixture_bytes, name, content, status, code):
    data = content if content is not None else fixture_bytes(name)
    res = client.post("/api/v1/sessions", files={"file": (name, data, "text/csv")})
    assert_error(res, status, code)


def test_oversized_upload(settings, fixture_bytes):
    tiny_limit = get_thresholds().model_copy(update={"max_upload_mb": 0.001})
    with TestClient(create_app(settings, tiny_limit)) as c:
        files = {"file": ("clean_leads.csv", fixture_bytes("clean_leads.csv"), "text/csv")}
        assert_error(c.post("/api/v1/sessions", files=files), 413, "FILE_TOO_LARGE")


def test_get_and_delete_session(client, session_id):
    res = client.get(f"/api/v1/sessions/{session_id}")
    assert res.status_code == 200
    assert res.json()["inspection"]["columns"] == 11
    assert client.delete(f"/api/v1/sessions/{session_id}").json()["deleted"] is True
    assert_error(client.get(f"/api/v1/sessions/{session_id}"), 404, "SESSION_NOT_FOUND")


@pytest.mark.parametrize("bad", ["..x", "abc", "0" * 31, "..%5Cx", "A" * 32])
def test_bad_session_ids_rejected(client, bad):
    assert_error(client.get(f"/api/v1/sessions/{bad}"), 400, "INVALID_SESSION_ID")


def test_traversal_path_never_reaches_storage(client):
    res = client.get("/api/v1/sessions/..%2Fx")
    assert res.status_code in (400, 404)
    assert set(res.json()) == {"error"}


@pytest.mark.parametrize(
    ("data", "status", "code"),
    [
        (b"\x89PNG\r\n\x1a\n\x00\x00\x00", 415, "UNSUPPORTED_FILE_TYPE"),
        ("name,city\nJos\xe9,Z\xfcrich\n".encode("cp1252"), 400, "UNSUPPORTED_ENCODING"),
        (b"<html><body>leads</body></html>\n<p>x</p>\n", 400, "TOO_FEW_COLUMNS"),
        (b"converted\n1\n0\n", 400, "TOO_FEW_COLUMNS"),
    ],
    ids=["binary", "not_utf8", "html_text", "one_column"],
)
def test_files_that_are_not_lead_csvs_are_rejected(client, settings, data, status, code):
    res = client.post("/api/v1/sessions", files={"file": ("leads.csv", data, "text/csv")})
    assert_error(res, status, code)
    assert not any(settings.storage_root.iterdir())  # nothing was stored


def _store(client):
    return client.app.state.sieve.store


def _expire(client, session_id):
    store = _store(client)
    meta = store.load(session_id)
    store.save_metadata(meta.model_copy(update={"expires_at": meta.created_at - timedelta(1)}))


def test_expired_session_is_gone_but_can_be_deleted(client, session_id):
    _expire(client, session_id)
    assert_error(client.get(f"/api/v1/sessions/{session_id}"), 410, "SESSION_EXPIRED")
    assert client.delete(f"/api/v1/sessions/{session_id}").status_code == 200
    assert_error(client.get(f"/api/v1/sessions/{session_id}"), 404, "SESSION_NOT_FOUND")


def test_delete_missing_session_is_not_found(client):
    assert_error(client.delete(f"/api/v1/sessions/{'0' * 32}"), 404, "SESSION_NOT_FOUND")


@pytest.mark.parametrize(
    ("file_name", "content"),
    [("session.json", b"{not json"), ("dataset.csv", b""), ("dataset.csv", b"\xff\xfe\x00")],
    ids=["metadata", "empty_dataset", "binary_dataset"],
)
@pytest.mark.parametrize("path", ["", "/quality"])
def test_damaged_session_is_reported_and_can_be_deleted(
    client, settings, session_id, file_name, content, path
):
    (settings.storage_root / session_id / file_name).write_bytes(content)
    res = client.get(f"/api/v1/sessions/{session_id}{path}")
    assert_error(res, 409, "SESSION_CORRUPTED")
    assert str(settings.storage_root) not in res.text and session_id not in res.text
    assert client.delete(f"/api/v1/sessions/{session_id}").status_code == 200


def test_export_report_contains_local_summary_without_raw_data(client, session_id):
    res = client.get(f"/api/v1/sessions/{session_id}/export")
    assert res.status_code == 200
    report = res.json()
    assert report["session_id"] == session_id
    assert report["dataset"] == {"rows": 300, "columns": 11}
    assert (
        report["quality_findings"]
        == client.get(f"/api/v1/sessions/{session_id}/quality").json()["findings"]
    )
    assert isinstance(report["user_overrides"], list)
    assert report["model_comparison"] is None
    assert report["limitations"]


def test_export_report_includes_quality_findings(client, fixture_bytes):
    files = {"file": ("tiny.csv", fixture_bytes("tiny.csv"), "text/csv")}
    session_id = client.post("/api/v1/sessions", files=files).json()["session_id"]

    quality = client.get(f"/api/v1/sessions/{session_id}/quality").json()
    report = client.get(f"/api/v1/sessions/{session_id}/export").json()

    assert report["quality_findings"] == quality["findings"]
    assert any(finding["code"] == "TOO_FEW_ROWS" for finding in report["quality_findings"])


def test_export_report_rejects_invalid_evaluation(client, settings, session_id):
    runs_dir = settings.storage_root / session_id / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "evaluation.json").write_text("{not-json", encoding="utf-8")

    res = client.get(f"/api/v1/sessions/{session_id}/export")

    assert res.status_code == 409


def test_quality_report_without_config_runs_target_free_checks(client, session_id):
    res = client.get(f"/api/v1/sessions/{session_id}/quality")
    assert res.status_code == 200, res.text
    report = res.json()
    assert report["session_id"] == session_id
    assert report["can_continue"] is True
    assert report["thresholds"]["min_rows"] == get_thresholds().min_rows
    assert all(f["column"] != "converted" for f in report["findings"])


def test_quality_report_uses_session_target(client, session_id):
    config = {"target_column": "converted", "prediction_moment": "after first contact"}
    assert client.put(f"/api/v1/sessions/{session_id}/config", json=config).status_code == 200
    report = client.get(f"/api/v1/sessions/{session_id}/quality").json()
    assert report["can_continue"] is True
    assert not [f for f in report["findings"] if f["severity"] == "BLOCKER"]


def test_quality_report_blocks_tiny_dataset(client, fixture_bytes):
    files = {"file": ("tiny.csv", fixture_bytes("tiny.csv"), "text/csv")}
    session_id = client.post("/api/v1/sessions", files=files).json()["session_id"]
    report = client.get(f"/api/v1/sessions/{session_id}/quality").json()
    assert report["can_continue"] is False
    assert "TOO_FEW_ROWS:dataset" in {f["id"] for f in report["findings"]}


def _upload(client, fixture_bytes, name):
    files = {"file": (name, fixture_bytes(name), "text/csv")}
    return client.post("/api/v1/sessions", files=files).json()["session_id"]


def test_quality_report_flags_pii_without_config(client, fixture_bytes):
    session_id = _upload(client, fixture_bytes, "pii_leads.csv")
    res = client.get(f"/api/v1/sessions/{session_id}/quality")
    assert res.status_code == 200, res.text
    pii = {f["column"] for f in res.json()["findings"] if f["code"] == "LIKELY_PII"}
    assert pii == {"full_name", "email", "phone", "notes"}
    assert "example.com" not in res.text


def test_quality_report_flags_leakage_after_setup(client, fixture_bytes):
    session_id = _upload(client, fixture_bytes, "leaky_leads.csv")
    report = client.get(f"/api/v1/sessions/{session_id}/quality").json()
    assert not [f for f in report["findings"] if f["code"].startswith("LEAKAGE_")]

    config = {"target_column": "converted", "prediction_moment": "before the first sales call"}
    assert client.put(f"/api/v1/sessions/{session_id}/config", json=config).status_code == 200
    report = client.get(f"/api/v1/sessions/{session_id}/quality").json()
    leakage = {f["column"]: f for f in report["findings"] if f["code"].startswith("LEAKAGE_")}
    warned = {c for c, f in leakage.items() if f["severity"] == "WARNING"}
    assert warned == {"converted_flag_copy", "deal_stage"}
    assert {leakage[c]["risk"] for c in warned} == {"high"}
    # Uncertain columns stay listed for review as low-risk INFO (recall first).
    assert all(f["risk"] == "low" for c, f in leakage.items() if c not in warned)
    assert report["can_continue"] is True  # leakage is a WARNING, never a silent pass or block
    assert (
        report["thresholds"]["leakage_single_feature_auc"]
        == get_thresholds().leakage_single_feature_auc
    )
    assert report["thresholds"]["leakage_unusual_auc"] == get_thresholds().leakage_unusual_auc


@pytest.mark.parametrize(("method", "path", "kwargs"), UNTRAINED_CALLS)
def test_workflow_endpoints_require_prerequisites_and_return_zero_501(
    client, session_id, method, path, kwargs
):
    res = getattr(client, method)(f"/api/v1/sessions/{session_id}{path}", **kwargs)
    assert_error(res, 422, "VALIDATION_ERROR")


def test_eda_endpoint_returns_aggregate_report_after_setup(client, session_id):
    config = {
        "target_column": "converted",
        "positive_label": "1",
        "prediction_moment": "before contacting the client",
        "confirmed_features": ["company_size", "industry", "lead_source", "pages_visited"],
    }
    assert client.put(f"/api/v1/sessions/{session_id}/config", json=config).status_code == 200
    res = client.get(f"/api/v1/sessions/{session_id}/eda")
    assert res.status_code == 200, res.text
    report = res.json()
    assert report["session_id"] == session_id
    assert 0.0 < report["conversion_rate"] < 1.0
    assert report["analyzed_cohort"]["rows"] == 180  # 60% train split of 300 rows
    assert report["charts"]
    assert report["insights"]


def test_job_status_endpoint(client, session_id):
    state = client.app.state.sieve
    record = state.jobs.submit(session_id, "demo_noop", {"echo": 1})
    state.jobs.wait(record.job_id, timeout=5)
    res = client.get(f"/api/v1/sessions/{session_id}/jobs/{record.job_id}")
    assert res.status_code == 200
    assert res.json()["status"] == "SUCCEEDED"
    assert_error(client.get(f"/api/v1/sessions/{session_id}/jobs/{'0' * 32}"), 404, "JOB_NOT_FOUND")


def test_chat_streams_unavailable_state(client, session_id):
    res = client.post(f"/api/v1/sessions/{session_id}/chat", json={"message": "hello"})
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")
    assert "event: status" in res.text
    assert '"llm_available": false' in res.text
    assert "event: done" in res.text


def test_validation_errors_do_not_echo_values(client, session_id):
    secret = "<script>alert(1)</script>"
    res = client.post(f"/api/v1/sessions/{session_id}/explain/local", json={"row_index": secret})
    assert_error(res, 422, "VALIDATION_ERROR")
    assert secret not in res.text


def test_unknown_route_uses_error_format(client):
    assert_error(client.get("/api/v1/nope"), 404, "NOT_FOUND")


def test_offline_demo_session_full_workflow_e2e(client):
    """T-039 API E2E: demo session -> quality -> eda -> train -> explain -> score -> export."""
    demo = client.post("/api/v1/sessions/demo")
    assert demo.status_code == 201, demo.text
    payload = demo.json()
    sid = payload["session_id"]
    assert payload["inspection"]["rows"] == 1200
    assert payload["config"]["target_column"] == "converted"
    assert payload["config"]["k"] == 30

    quality = client.get(f"/api/v1/sessions/{sid}/quality")
    assert quality.status_code == 200, quality.text
    assert quality.json()["can_continue"] is True

    eda = client.get(f"/api/v1/sessions/{sid}/eda")
    assert eda.status_code == 200, eda.text
    assert eda.json()["analyzed_cohort"]["rows"] == 720  # 60% train split of 1,200 rows

    train = client.post(
        f"/api/v1/sessions/{sid}/train",
        json={"models": ["logistic_regression", "random_forest", "xgboost"], "seed": 42},
    )
    assert train.status_code == 202, train.text
    job_id = train.json()["job_id"]
    client.app.state.sieve.jobs.wait(job_id, timeout=90)
    job = client.get(f"/api/v1/sessions/{sid}/jobs/{job_id}").json()
    assert job["status"] == "SUCCEEDED", job

    models = client.get(f"/api/v1/sessions/{sid}/models")
    assert models.status_code == 200, models.text
    comp = models.json()
    assert comp["selected_model"] in {"logistic_regression", "random_forest", "xgboost"}
    assert len(comp["baselines"]) == 2
    selected = next(m for m in comp["models"] if m["model_name"] == comp["selected_model"])
    assert selected["test_metrics"] is not None
    assert selected["test_confidence_intervals"] is not None

    g_exp = client.get(f"/api/v1/sessions/{sid}/explain/global")
    assert g_exp.status_code == 200, g_exp.text
    assert g_exp.json()["features"]

    l_exp = client.post(f"/api/v1/sessions/{sid}/explain/local", json={"row_index": 0})
    assert l_exp.status_code == 200, l_exp.text
    assert len(l_exp.json()["contributions"]) == 7

    new_csv = (
        b"industry,company_size,lead_source,country,pages_visited,emails_opened,days_since_first_touch\n"
        b"software,51-200,referral,AE,18,7,10\n"
        b"retail,1-10,cold_outreach,EG,1,0,90\n"
    )
    scored = client.post(
        f"/api/v1/sessions/{sid}/score",
        files={"file": ("new_leads.csv", new_csv, "text/csv")},
    )
    assert scored.status_code == 200, scored.text
    assert scored.json()["scored_count"] == 2

    exported = client.get(f"/api/v1/sessions/{sid}/export")
    assert exported.status_code == 200, exported.text
    rep = exported.json()
    assert rep["model_comparison"]["selected_model"] == comp["selected_model"]
    assert rep["global_explanation"]["model_name"] == comp["selected_model"]
    assert rep["scoring_summary"]["scored_count"] == 2
