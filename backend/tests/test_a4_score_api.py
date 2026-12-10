"""Multipart Score and production training integration tests for A4."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config.thresholds import get_thresholds
from app.data.split_artifacts import SPLIT_FILENAME, load_split_artifact
from app.data.upload import parse_csv
from app.explain.history import historical_validation
from app.main import create_app
from app.ml.storage import RUNS_DIRNAME, load_evaluation_record
from app.ml.tabpfn_support import has_local_tabpfn_v2_weights
from app.scoring.loader import load_run, select_run_id
from app.scoring.score import score_leads
from app.scoring.uploads import parse_new_leads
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


def _train_public_run(client, historical, columns, model_name, *, timeout=30):
    state = client.app.state.sieve
    created = upload(client, "/api/v1/sessions", historical, "historical.csv")
    assert created.status_code == 201, created.text
    session_id = created.json()["session_id"]
    path = f"/api/v1/sessions/{session_id}"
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
    request = {"models": [model_name], "seed": 42}
    if warnings:
        assert_error(client.post(f"{path}/train", json=request), 422, "WARNINGS_NOT_ACKNOWLEDGED")
        config["acknowledged_warnings"] = warnings
        acknowledged = client.put(f"{path}/config", json=config)
        assert acknowledged.status_code == 200, acknowledged.text

    job = client.post(f"{path}/train", json=request)
    assert job.status_code == 202, job.text
    job_id = job.json()["job_id"]
    state.jobs.wait(job_id, timeout=timeout)
    progress = client.get(f"{path}/jobs/{job_id}")
    assert progress.status_code == 200, progress.text
    assert progress.json()["status"] == "SUCCEEDED", progress.text
    publication = load_evaluation_record(state.store, session_id)
    assert publication["selected_model"] == model_name, publication
    return session_id, publication


def _assert_published_run(store, session_id, publication):
    winner = publication["selected_run_id"]
    assert winner
    assert select_run_id(store, session_id) == winner
    selected = next(entry for entry in publication["models"] if entry["run_id"] == winner)
    bundle, record = load_run(store, session_id)
    expected_ref = f"{RUNS_DIRNAME}/{winner}/{SPLIT_FILENAME}"
    assert selected["split_artifact_ref"] == bundle.metadata.split_artifact_ref == expected_ref
    assert record.split_artifact_ref == expected_ref
    assert selected["calibration_method"] == bundle.metadata.calibration_method
    assert selected["score_type"] == bundle.metadata.score_type == record.score_type
    return bundle, record


def _assert_saved_score_parity(result, bundle, leads):
    features = bundle.metadata.input_columns
    raw = bundle.model.predict_proba(bundle.pipeline.transform(leads[features]))[:, 1]
    if bundle.calibrator is not None:
        expected = bundle.calibrator.calibrate(raw)
        assert result["score_kind"] == "calibrated_probability"
    else:
        expected = raw
        assert result["score_kind"] == "relative_score"
    order = np.lexsort((np.arange(len(leads)), -expected))
    assert [row["row_index"] for row in result["leads"]] == list(order)
    assert [row["rank"] for row in result["leads"]] == list(range(1, len(leads) + 1))
    np.testing.assert_array_equal([row["score"] for row in result["leads"]], expected[order])


@pytest.mark.parametrize("model_name", ["logistic_regression", "xgboost", "random_forest"])
def test_supported_workflow_trains_once_then_scores_two_unlabeled_files(client, model_name):
    store = client.app.state.sieve.store
    historical = to_csv_bytes(make_leads(1200, seed=2))
    columns = ["industry", "lead_source", "company_size", "noise"]
    session_id, publication = _train_public_run(client, historical, columns, model_name)
    path = f"/api/v1/sessions/{session_id}"
    winner = publication["selected_run_id"]
    alternate = build_model_run(store, session_id, features=columns)
    assert winner != alternate.run_id
    bundle, record = _assert_published_run(store, session_id, publication)
    runs = store.resolve_in_session(session_id, RUNS_DIRNAME)
    jobs = store.resolve_in_session(session_id, "jobs")
    before = {p.relative_to(runs): p.read_bytes() for p in runs.rglob("*") if p.is_file()}
    job_files = sorted(p.name for p in jobs.iterdir())
    metadata = store.load(session_id)

    split = load_split_artifact(store, session_id, winner)
    rows, provenance = historical_validation(store, session_id, bundle, record)
    assert provenance == "persisted"
    assert split.schema_version == 2
    assert rows.index.tolist() == split.valid
    assert set(rows.index).isdisjoint(split.train + split.test)
    assert len(rows) == sum(
        sum(record.split_class_balance[part].values()) for part in ("calibration", "selection")
    )
    pd.testing.assert_frame_equal(rows, parse_csv(historical).iloc[split.valid][columns])

    global_response = client.get(f"{path}/explain/global")
    index = len(rows) - 1
    local_response = client.post(f"{path}/explain/local", json={"row_index": index})
    assert global_response.status_code == 200, global_response.text
    assert local_response.status_code == 200, local_response.text
    global_data, local = global_response.json(), local_response.json()
    assert global_data["model_name"] == local["model_name"] == model_name
    unit = "class_1_probability" if model_name == "random_forest" else "log_odds"
    kind = "relative_score" if bundle.calibrator is None else "calibrated_probability"
    assert (
        global_data["context"]
        == local["context"]
        == {
            "run_id": winner,
            "provenance": "persisted",
            "validation_row_count": len(rows),
            "attribution_unit": unit,
            "score_kind": kind,
        }
    )
    assert global_data["explained_row_count"] == len(rows)
    assert {item["feature"] for item in global_data["features"]} == set(columns)
    assert {item["feature"]: item["value"] for item in local["contributions"]} == (
        rows.iloc[index].astype(str).to_dict()
    )
    matrix = bundle.pipeline.transform(rows.iloc[[index]])
    raw = bundle.model.predict_proba(matrix)[0, 1]
    if model_name == "xgboost":
        base_output = bundle.model.predict(matrix, output_margin=True)[0]
    elif model_name == "logistic_regression":
        base_output = bundle.model.decision_function(matrix)[0]
    else:
        base_output = raw
    assert local["score"] == pytest.approx(raw)
    assert local["base_model_output"] == pytest.approx(base_output)
    explained = local["base_value"] + sum(item["contribution"] for item in local["contributions"])
    assert explained == pytest.approx(base_output, abs=1e-5)
    if bundle.calibrator is None:
        assert local["calibrated_probability"] is None
    else:
        assert local["calibrated_probability"] == pytest.approx(
            bundle.calibrator.calibrate(np.array([raw]))[0]
        )

    for seed in (3, 5):
        new = make_leads(12, seed=seed)[columns]
        upload_bytes = to_csv_bytes(pd.concat([new, new.iloc[[0]]], ignore_index=True))
        uploaded = parse_new_leads(upload_bytes)
        scored = upload(client, f"{path}/score", upload_bytes, f"new-{seed}.csv")
        assert scored.status_code == 200, scored.text
        ranked = scored.json()
        assert ranked == score_leads(store, session_id, uploaded).model_dump(mode="json")
        assert ranked["model_version"] == f"{winner} (v1.0)"
        assert any(row["top_factors"] for row in ranked["leads"])
        _assert_saved_score_parity(ranked, bundle, uploaded)
        twins = [item for item in ranked["leads"] if item["row_index"] in (0, len(new))]
        assert [item["row_index"] for item in twins] == [0, len(new)]
        assert twins[0]["score"] == twins[1]["score"]

    assert {p.relative_to(runs): p.read_bytes() for p in runs.rglob("*") if p.is_file()} == before
    assert sorted(p.name for p in jobs.iterdir()) == job_files
    assert store.load(session_id) == metadata
    assert store.dataset_path(session_id).read_bytes() == historical
    split_path = runs / winner / SPLIT_FILENAME
    original_split = split_path.read_bytes()
    split_path.unlink()
    for damage in ("missing", "corrupt"):
        if damage == "corrupt":
            split_path.write_bytes(b"{")
        assert_error(client.get(f"{path}/explain/global"), 409, "SESSION_CORRUPTED")
        assert_error(
            client.post(f"{path}/explain/local", json={"row_index": index}),
            409,
            "SESSION_CORRUPTED",
        )
        response = upload(client, f"{path}/score", upload_bytes)
        assert response.status_code == 200, response.text
        result = response.json()
        if model_name == "logistic_regression":
            assert result["leads"] == [dict(row, top_factors=[]) for row in ranked["leads"]]
            assert [item["code"] for item in result["warnings"]] == [
                *[item["code"] for item in ranked["warnings"]],
                "TOP_FACTORS_UNAVAILABLE",
            ]
            _assert_saved_score_parity(result, bundle, uploaded)
        else:
            assert result == ranked
    split_path.write_bytes(original_split)
    (runs / winner / "model.joblib").write_bytes(b"damaged")
    assert_error(upload(client, f"{path}/score", upload_bytes), 409, "SESSION_CORRUPTED")


@pytest.mark.skipif(not has_local_tabpfn_v2_weights(), reason="TabPFN v2 weights are absent.")
def test_production_tabpfn_scores_a_published_marked_run_with_an_empty_cache(
    client, tmp_path, monkeypatch
):
    # A controlled single-candidate production job exercises publication without forcing ranking.
    rng = np.random.default_rng(42)
    activity, visits, engagement, variation = rng.normal(size=(4, 560))
    columns = ["activity", "visits", "engagement", "channel"]
    frame = pd.DataFrame(
        {
            "activity": activity,
            "visits": visits,
            "engagement": engagement,
            "channel": rng.choice(["web", "partner", "direct"], len(activity)),
            "converted": (activity * visits + 0.38 * engagement + 0.35 * variation > 0).astype(int),
        }
    )
    store = client.app.state.sieve.store
    session_id, publication = _train_public_run(
        client, to_csv_bytes(frame), columns, "tabpfn", timeout=240
    )
    assert len(publication["run_ids"]) == 1
    winner = publication["selected_run_id"]
    assert load_split_artifact(store, session_id, winner).schema_version == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("TABPFN_MODEL_CACHE_DIR", str(empty))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    forbidden = Mock(side_effect=AssertionError("Scoring must use the saved fitted artifacts"))
    for target in (
        "tabpfn.TabPFNClassifier.fit",
        "tabpfn.TabPFNClassifier._initialize_model_variables",
        "tabpfn.model_loading.download_model",
        "sklearn.compose.ColumnTransformer.fit",
        "sklearn.compose.ColumnTransformer.fit_transform",
        "app.scoring.score.historical_validation",
        "app.explain.shap_explain.historical_validation",
    ):
        monkeypatch.setattr(target, forbidden)

    bundle, record = _assert_published_run(store, session_id, publication)
    explicit, explicit_record = load_run(store, session_id, winner)
    assert explicit_record == record
    assert explicit.metadata == bundle.metadata
    leads = frame.iloc[:8][columns]
    upload_bytes = to_csv_bytes(leads)
    path = f"/api/v1/sessions/{session_id}"
    response = upload(client, f"{path}/score", upload_bytes)
    assert response.status_code == 200, response.text
    scored = response.json()
    assert scored["model_name"] == "tabpfn"
    assert scored["model_version"] == f"{winner} (v2)"
    assert [item["code"] for item in scored["warnings"]] == ["TOP_FACTORS_UNAVAILABLE"]
    assert all(not row["top_factors"] for row in scored["leads"])
    _assert_saved_score_parity(scored, bundle, parse_new_leads(upload_bytes))
    assert_error(client.get(f"{path}/explain/global"), 422, "EXPLANATION_UNAVAILABLE")
    assert_error(
        client.post(f"{path}/explain/local", json={"row_index": 0}),
        422,
        "EXPLANATION_UNAVAILABLE",
    )
    assert not list(empty.iterdir())
    forbidden.assert_not_called()
