from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.config.thresholds import get_thresholds
from app.main import create_app


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, get_thresholds())) as test_client:
        yield test_client


@pytest.fixture
def session_id(client, fixture_bytes):
    response = client.post(
        "/api/v1/sessions",
        files={"file": ("clean_leads.csv", fixture_bytes("clean_leads.csv"), "text/csv")},
    )
    assert response.status_code == 201, response.text
    return response.json()["session_id"]


def _config(**updates):
    config = {
        "target_column": "converted",
        "positive_label": "1",
        "prediction_moment": "before first demo",
        "confirmed_features": ["industry", "lead_source"],
        "primary_metric": "pr_auc",
        "k": 10,
    }
    config.update(updates)
    return config


def _put_config(client, session_id, config):
    return client.put(f"/api/v1/sessions/{session_id}/config", json=config)


def _assert_error(response):
    assert response.status_code == 422, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message"}
    assert body["error"]["code"] in {"VALIDATION_ERROR", "TOOL_INPUT_INVALID"}


def test_config_is_validated_and_persisted(client, session_id):
    response = _put_config(
        client,
        session_id,
        _config(positive_label=None, primary_metric="pr_auc", k=None),
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["positive_label"] == "1"
    assert result["primary_metric"] == "pr_auc"
    assert result["session_id"] == session_id
    assert result["updated_at"]

    metadata = client.app.state.sieve.store.load(session_id)
    assert metadata.schema_version == 1
    assert metadata.config == result

    raw = json.loads(
        client.app.state.sieve.store.resolve_in_session(session_id, "session.json").read_text()
    )
    assert raw["schema_version"] == metadata.schema_version
    assert raw["config"]["target_column"] == "converted"


@pytest.mark.parametrize(
    "updates",
    [
        {"target_column": "not_a_column"},
        {"positive_label": "missing"},
        {"confirmed_features": ["converted"]},
        {"confirmed_features": ["not_a_column"]},
        {"k": 301},
        {"primary_metric": "precision_at_k", "k": None},
    ],
)
def test_invalid_config_is_rejected(client, session_id, updates):
    response = _put_config(client, session_id, _config(**updates))
    _assert_error(response)


def test_k_must_be_positive(client, session_id):
    response = _put_config(client, session_id, _config(k=0))
    _assert_error(response)


def test_primary_metric_must_be_supported(client, session_id):
    response = _put_config(client, session_id, _config(primary_metric="accuracy"))
    _assert_error(response)


def test_single_class_target_is_rejected(client):
    store = client.app.state.sieve.store
    metadata = store.create(b"target\n1\n1\n")

    response = _put_config(
        client,
        metadata.session_id,
        {
            "target_column": "target",
            "positive_label": "1",
            "prediction_moment": "before first demo",
            "primary_metric": "pr_auc",
        },
    )

    _assert_error(response)


def test_nonstandard_binary_target_requires_existing_positive_label(client):
    store = client.app.state.sieve.store
    metadata = store.create(b"target\nconverted\nnot_converted\n")
    config = {
        "target_column": "target",
        "prediction_moment": "before first demo",
        "primary_metric": "pr_auc",
    }

    _assert_error(_put_config(client, metadata.session_id, config))

    config["positive_label"] = "converted"
    response = _put_config(client, metadata.session_id, config)
    assert response.status_code == 200, response.text
    assert response.json()["positive_label"] == "converted"


def test_boolean_target_infers_true_as_positive_label(client):
    store = client.app.state.sieve.store
    metadata = store.create(b"target\nTrue\nFalse\nTrue\n")
    config = {
        "target_column": "target",
        "prediction_moment": "before first demo",
        "primary_metric": "pr_auc",
    }

    response = _put_config(client, metadata.session_id, config)

    assert response.status_code == 200, response.text
    assert response.json()["positive_label"] == "True"
