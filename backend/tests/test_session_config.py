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


# --- optional split columns (group_column, time_column) ---------------------------------
def test_split_columns_default_to_none(client, session_id):
    response = _put_config(client, session_id, _config())

    assert response.status_code == 200, response.text
    assert response.json()["group_column"] is None
    assert response.json()["time_column"] is None
    assert client.app.state.sieve.store.load(session_id).config["group_column"] is None


def test_request_without_split_fields_matches_old_shape(client, session_id):
    config = _config()
    assert "group_column" not in config and "time_column" not in config

    response = _put_config(client, session_id, config)

    assert response.status_code == 200, response.text
    assert set(response.json()) == set(config) | {
        "acknowledged_warnings",
        "group_column",
        "time_column",
        "personal_data_columns",
        "session_id",
        "updated_at",
    }


@pytest.mark.parametrize(
    "updates",
    [{"group_column": "account_id"}, {"time_column": "created_at"}],
)
def test_valid_split_column_is_saved_and_returned(client, session_id, updates):
    response = _put_config(client, session_id, _config(**updates))

    assert response.status_code == 200, response.text
    field, column = next(iter(updates.items()))
    assert response.json()[field] == column
    other = ({"group_column", "time_column"} - {field}).pop()
    assert response.json()[other] is None

    raw = json.loads(
        client.app.state.sieve.store.resolve_in_session(session_id, "session.json").read_text()
    )
    assert raw["config"][field] == column
    assert raw["config"] == response.json()


@pytest.mark.parametrize("field", ["group_column", "time_column"])
@pytest.mark.parametrize(
    "value",
    ["not_a_column", "converted", "industry", "", "x" * 257],
    ids=["unknown", "target", "confirmed_feature", "empty", "too_long"],
)
def test_invalid_split_column_is_rejected(client, session_id, field, value):
    response = _put_config(client, session_id, _config(**{field: value}))

    _assert_error(response)
    assert client.app.state.sieve.store.load(session_id).config is None


def test_group_and_time_columns_cannot_be_combined(client, session_id):
    response = _put_config(
        client, session_id, _config(group_column="account_id", time_column="created_at")
    )

    _assert_error(response)
    assert "cannot be combined" in response.json()["error"]["message"]


# --- personal-data review (T-013, FR-006) ----------------------------------------------
def test_personal_data_columns_default_to_empty(client, session_id):
    response = _put_config(client, session_id, _config())

    assert response.status_code == 200, response.text
    assert response.json()["personal_data_columns"] == []


def test_personal_data_columns_are_saved_and_returned(client, session_id):
    columns = ["account_id", "country"]
    response = _put_config(client, session_id, _config(personal_data_columns=columns))

    assert response.status_code == 200, response.text
    assert response.json()["personal_data_columns"] == columns
    raw = json.loads(
        client.app.state.sieve.store.resolve_in_session(session_id, "session.json").read_text()
    )
    assert raw["config"]["personal_data_columns"] == columns


@pytest.mark.parametrize(
    "columns",
    [["not_a_column"], ["converted"], ["industry"], ["country", "lead_source"]],
    ids=["unknown", "target", "confirmed_feature", "one_confirmed"],
)
def test_invalid_personal_data_columns_are_rejected(client, session_id, columns):
    response = _put_config(client, session_id, _config(personal_data_columns=columns))

    _assert_error(response)
    assert client.app.state.sieve.store.load(session_id).config is None


# --- the saved setup is returned with the session (T-011) ------------------------------
def test_session_returns_the_saved_config(client, session_id):
    url = f"/api/v1/sessions/{session_id}"
    assert client.get(url).json()["config"] is None

    saved = _put_config(client, session_id, _config()).json()

    response = client.get(url)
    assert response.status_code == 200, response.text
    assert response.json()["config"] == saved


def test_damaged_saved_config_is_reported(client, session_id):
    store = client.app.state.sieve.store
    metadata = store.load(session_id)
    store.save_metadata(metadata.model_copy(update={"config": {"target_column": 5}}))

    response = client.get(f"/api/v1/sessions/{session_id}")

    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "SESSION_CORRUPTED"


# --- the quality report follows the confirmed features (T-012) -------------------------
def _quality(client, session_id):
    response = client.get(f"/api/v1/sessions/{session_id}/quality")
    assert response.status_code == 200, response.text
    return response.json()["findings"]


def test_unticked_columns_have_no_quality_findings(client, session_id):
    before = {f["column"] for f in _quality(client, session_id)}
    assert "lead_id" in before  # too many different values

    _put_config(client, session_id, _config(confirmed_features=["industry", "lead_source"]))
    columns = {f["column"] for f in _quality(client, session_id) if f["code"] != "LIKELY_PII"}
    assert columns <= {None, "converted", "industry", "lead_source"}

    _put_config(client, session_id, _config(confirmed_features=["industry", "lead_id"]))
    assert "lead_id" in {f["column"] for f in _quality(client, session_id)}

    _put_config(client, session_id, _config(confirmed_features=[]))
    assert before <= {f["column"] for f in _quality(client, session_id)}


def test_repeated_ids_and_personal_data_stay_for_unticked_columns(client):
    rows = [f"L{i},p{i}@x.com,web,{i % 2}" for i in range(200)] + ["L0,p0@x.com,ads,0"]
    data = "\n".join(["lead_id,email,source,converted", *rows]).encode()
    session_id = client.app.state.sieve.store.create(data).session_id

    _put_config(client, session_id, _config(confirmed_features=["source"]))

    found = {(f["code"], f["column"]) for f in _quality(client, session_id)}
    assert ("DUPLICATE_IDS", "lead_id") in found
    assert ("LIKELY_PII", "email") in found  # the Setup page needs it
    assert ("HIGH_CARDINALITY", "lead_id") not in found
