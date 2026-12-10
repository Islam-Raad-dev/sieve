"""Tests for T-023 backend: model comparison service, tool registry, and GET /models endpoint."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.config.thresholds import get_thresholds
from app.core.errors import SessionCorrupted
from app.core.session_store import atomic_write_json
from app.main import create_app
from app.ml.compare import UNCALIBRATED_LIMITATION, ModelsNotTrainedError, compare_models
from app.ml.storage import (
    EVALUATION_FILENAME,
    EXPERIMENT_RECORD_FILENAME,
    RUNS_DIRNAME,
    load_experiment_record,
)
from app.schemas.workflow import ModelComparison
from app.tools.builtin import build_registry
from app.tools.registry import ToolContext

# Small per-split minimums for existing 300-row clean_leads.csv integration tests;
# default 20-per-part enforcement is tested directly in test_ml_rf_and_sufficiency.py.
_SMALL_FIXTURE_THRESHOLDS = get_thresholds().model_copy(
    update={"min_split_class_count": 2, "min_split_groups": 2}
)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, _SMALL_FIXTURE_THRESHOLDS)) as test_client:
        yield test_client


@pytest.fixture
def configured_session(client, fixture_bytes):
    upload = client.post(
        "/api/v1/sessions",
        files={"file": ("clean_leads.csv", fixture_bytes("clean_leads.csv"), "text/csv")},
    )
    assert upload.status_code == 201, upload.text
    session_id = upload.json()["session_id"]

    cfg = client.put(
        f"/api/v1/sessions/{session_id}/config",
        json={
            "target_column": "converted",
            "positive_label": "1",
            "prediction_moment": "after first contact, before demo",
            "confirmed_features": [
                "industry",
                "company_size",
                "lead_source",
                "country",
                "pages_visited",
                "emails_opened",
                "days_since_first_touch",
            ],
            "primary_metric": "pr_auc",
            "k": 15,
        },
    )
    assert cfg.status_code == 200, cfg.text
    return session_id


def _run_training(client, session_id: str, payload: dict | None = None) -> dict:
    state = client.app.state.sieve
    res = client.post(f"/api/v1/sessions/{session_id}/train", json=payload or {})
    assert res.status_code == 202, res.text
    job_id = res.json()["job_id"]
    state.jobs.wait(job_id, timeout=20)
    job = client.get(f"/api/v1/sessions/{session_id}/jobs/{job_id}").json()
    assert job["status"] == "SUCCEEDED", job
    return job["result"]


def test_get_models_before_training_returns_404_standard_error(client, configured_session):
    res = client.get(f"/api/v1/sessions/{configured_session}/models")
    assert res.status_code == 404, res.text
    body = res.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == "NO_TRAINED_MODELS"
    assert body["error"]["message"]


def test_get_models_returns_models_baselines_timings_and_single_test_winner(
    client, configured_session, monkeypatch
):
    monkeypatch.setattr(
        "app.ml.train.tabpfn_status",
        lambda: (False, "TabPFN v2 weights are not cached locally."),
    )
    train_result = _run_training(
        client,
        configured_session,
        {"models": ["logistic_regression", "xgboost", "tabpfn"], "seed": 42},
    )

    res = client.get(f"/api/v1/sessions/{configured_session}/models")
    assert res.status_code == 200, res.text
    cmp = ModelComparison.model_validate(res.json())

    assert cmp.session_id == configured_session
    assert cmp.primary_metric.value == "pr_auc"
    assert cmp.k == 15
    assert cmp.selection_basis == "validation_selection"
    assert cmp.selected_model == train_result["selected_model"]

    # AC-007: both required baselines are always present
    assert [b.name for b in cmp.baselines] == ["random_ranking", "prior_rate"]
    for baseline in cmp.baselines:
        assert baseline.validation_metrics is not None
        assert baseline.test_metrics is not None

    by_name = {m.model_name: m for m in cmp.models}
    assert set(by_name) == {"logistic_regression", "xgboost", "tabpfn"}

    for name in ("logistic_regression", "xgboost"):
        m = by_name[name]
        assert m.status == "ok"
        assert m.validation_metrics is not None
        assert m.validation_metrics.log_loss is not None
        assert m.training_time_s is not None and m.training_time_s >= 0.0
        assert m.inference_time_s is not None and m.inference_time_s >= 0.0
        assert m.calibration is not None
        assert m.calibrated == (m.calibration.score_type == "calibrated")
        if m.calibrated:
            assert UNCALIBRATED_LIMITATION not in m.limitations
        else:
            assert any("relative rankings" in note for note in m.limitations)

    # Single-touch test-set rule: only the selected model has test_metrics
    winner = by_name[cmp.selected_model]
    loser_name = "xgboost" if cmp.selected_model == "logistic_regression" else "logistic_regression"
    loser = by_name[loser_name]
    assert winner.test_metrics is not None
    assert loser.test_metrics is None

    # TabPFN skipped cleanly with reason
    assert by_name["tabpfn"].status == "skipped"
    assert by_name["tabpfn"].reason


def test_compare_models_honestly_flags_model_that_does_not_beat_baselines(
    client, configured_session
):
    state = client.app.state.sieve
    train_result = _run_training(
        client, configured_session, {"models": ["logistic_regression"], "seed": 42}
    )
    run_id = train_result["run_ids"][0]

    # Lower the saved model's validation PR-AUC below baselines to simulate a weak model
    record = load_experiment_record(state.store, configured_session, run_id)
    weak_record = record.model_copy(
        update={
            "validation_metrics": record.validation_metrics.model_copy(update={"pr_auc": 0.01}),
        }
    )
    record_path = state.store.resolve_in_session(
        configured_session, RUNS_DIRNAME, run_id, EXPERIMENT_RECORD_FILENAME
    )
    atomic_write_json(record_path, weak_record.model_dump(mode="json"))

    cmp = compare_models(state.store, configured_session)
    lr = cmp.models[0]
    assert any("Did not beat the baselines on validation pr_auc" in note for note in lr.limitations)


def test_compare_models_fallback_without_evaluation_json(client, configured_session):
    state = client.app.state.sieve
    _run_training(client, configured_session, {"models": ["logistic_regression", "xgboost"]})

    eval_path = state.store.resolve_in_session(
        configured_session, RUNS_DIRNAME, EVALUATION_FILENAME
    )
    eval_path.unlink()

    cmp = compare_models(state.store, configured_session)
    assert [b.name for b in cmp.baselines] == ["random_ranking", "prior_rate"]
    assert {m.model_name for m in cmp.models} == {"logistic_regression", "xgboost"}
    assert cmp.selected_model in ("logistic_regression", "xgboost")
    assert cmp.selection_basis == "validation_selection"


def test_compare_models_rejects_missing_required_baselines(client, configured_session):
    state = client.app.state.sieve
    _run_training(client, configured_session, {"models": ["logistic_regression"]})

    eval_path = state.store.resolve_in_session(
        configured_session, RUNS_DIRNAME, EVALUATION_FILENAME
    )
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    data["baselines"] = [b for b in data["baselines"] if b["name"] != "prior_rate"]
    atomic_write_json(eval_path, data)

    with pytest.raises(SessionCorrupted):
        compare_models(state.store, configured_session)


def test_compare_models_tool_registry_and_llm_allowlist(client, configured_session):
    state = client.app.state.sieve
    _run_training(client, configured_session, {"models": ["logistic_regression"]})

    registry = build_registry()
    llm_tools = {t["name"] for t in registry.describe_for_llm()}
    assert "compare_models" in llm_tools

    ctx = ToolContext(state.store, state.jobs, state.thresholds, state.settings)
    out = registry.dispatch("compare_models", {"session_id": configured_session}, ctx)
    assert isinstance(out, ModelComparison)
    assert [b.name for b in out.baselines] == ["random_ranking", "prior_rate"]


def test_compare_models_service_raises_when_untrained(store):
    session = store.create(b"a,converted\n1,0\n2,1\n")
    with pytest.raises(ModelsNotTrainedError):
        compare_models(store, session.session_id)


def test_compare_models_handles_all_skipped_models_with_baselines(
    client, configured_session, monkeypatch
):
    monkeypatch.setattr(
        "app.ml.train.tabpfn_status",
        lambda: (False, "TabPFN v2 weights are not cached locally."),
    )
    _run_training(client, configured_session, {"models": ["tabpfn"], "seed": 42})

    res = client.get(f"/api/v1/sessions/{configured_session}/models")
    assert res.status_code == 200, res.text
    cmp = ModelComparison.model_validate(res.json())
    assert cmp.selected_model is None
    assert [b.name for b in cmp.baselines] == ["random_ranking", "prior_rate"]
    assert len(cmp.models) == 1
    assert cmp.models[0].model_name == "tabpfn"
    assert cmp.models[0].status == "skipped"
    assert cmp.models[0].reason


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("schema_version", 99),
        ("k", True),
        ("selected_model", "not_a_real_model"),
    ],
)
def test_compare_models_rejects_corrupted_evaluation_fields(
    client, configured_session, field, bad_value
):
    state = client.app.state.sieve
    _run_training(client, configured_session, {"models": ["logistic_regression"]})

    eval_path = state.store.resolve_in_session(
        configured_session, RUNS_DIRNAME, EVALUATION_FILENAME
    )
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    data[field] = bad_value
    atomic_write_json(eval_path, data)

    res = client.get(f"/api/v1/sessions/{configured_session}/models")
    assert res.status_code == 409, res.text
    assert res.json()["error"]["code"] == "SESSION_CORRUPTED"
