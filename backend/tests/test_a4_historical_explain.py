"""Historical Explain coverage using real fitted artifacts and A2's persisted positions."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.errors import SessionCorrupted, ValidationFailed
from app.data.split_artifacts import load_split_artifact
from app.data.upload import parse_csv
from app.explain.history import historical_validation
from app.explain.shap_explain import (
    compute_grouped_shap,
    compute_tree_grouped_shap,
    explain_global,
    explain_local,
)
from app.main import create_app
from app.schemas.workflow import CAUSAL_DISCLAIMER
from app.scoring.loader import load_run
from tests.helpers.leads import make_leads, to_csv_bytes
from tests.helpers.model_fixture import build_model_run


@pytest.mark.parametrize(
    ("model", "unit", "method"),
    [
        ("logistic_regression", "log_odds", "uncalibrated"),
        ("logistic_regression", "log_odds", "platt"),
        ("xgboost", "log_odds", "uncalibrated"),
        ("xgboost", "log_odds", "isotonic"),
        ("random_forest", "class_1_probability", "uncalibrated"),
        ("random_forest", "class_1_probability", "isotonic"),
    ],
)
def test_persisted_explanations_use_the_fitted_validation_rows(settings, model, unit, method):
    with TestClient(create_app(settings)) as client:
        state = client.app.state.sieve
        store = state.store
        original = make_leads(seed=1)
        original["converted"] = original["converted"].map({1: "won", 0: "lost"})
        data = to_csv_bytes(original)
        session_id = store.create(data).session_id
        # A2 prepares and saves the same split consumed by the real A3 trainer. Lowering
        # the test-only threshold lets A3 fit and select a real isotonic calibrator.
        run = build_model_run(
            store,
            session_id,
            model_name=model,
            positive_label="won",
            persist_split=True,
            calibrate=method != "uncalibrated",
            isotonic_min_rows=2 if method == "isotonic" else 1000,
        )
        assert run.metadata.calibration_method == method
        bundle, record = load_run(store, session_id, run.run_id)
        rows, provenance = historical_validation(store, session_id, bundle, record)
        saved = load_split_artifact(store, session_id, run.run_id)
        assert provenance == "persisted"
        assert saved.valid == run.split.valid_indices == rows.index.tolist()
        assert rows.index.tolist() != sorted(rows.index)
        assert set(rows.index).isdisjoint(saved.test)
        expected = parse_csv(data).iloc[run.split.valid_indices][run.metadata.input_columns]
        pd.testing.assert_frame_equal(rows, expected)
        pd.testing.assert_frame_equal(rows.reset_index(drop=True), run.split.X_valid)

        url = f"/api/v1/sessions/{session_id}/explain"
        global_response = client.get(f"{url}/global")
        row_index = len(expected) - 1
        local_response = client.post(f"{url}/local", json={"row_index": row_index})
        assert global_response.status_code == local_response.status_code == 200
        global_data, local = global_response.json(), local_response.json()
        assert global_data == explain_global(store, session_id, run_id=run.run_id).model_dump()
        assert local == explain_local(store, session_id, row_index, run_id=run.run_id).model_dump()
        assert global_data["disclaimer"] == local["disclaimer"] == CAUSAL_DISCLAIMER
        assert global_data["context"] == local["context"] == {
            "run_id": run.run_id,
            "attribution_unit": unit,
            "score_kind": (
                "relative_score" if method == "uncalibrated" else "calibrated_probability"
            ),
            "provenance": "persisted",
            "validation_row_count": len(expected),
        }
        assert global_data["explained_row_count"] == len(expected)
        grouped = (
            compute_grouped_shap(bundle, expected, expected)
            if model == "logistic_regression"
            else compute_tree_grouped_shap(bundle, expected)
        )
        magnitudes = np.abs(grouped.values).mean(axis=0)
        expected_importance = dict(zip(grouped.columns, magnitudes, strict=True))
        importance = [
            (item["feature"], item["mean_abs_contribution"]) for item in global_data["features"]
        ]
        assert importance == sorted(importance, key=lambda pair: (-pair[1], pair[0]))
        assert dict(importance) == pytest.approx(expected_importance)
        assert len(local["contributions"]) == len(expected.columns)
        matrix = bundle.pipeline.transform(expected.iloc[[row_index]])
        raw = bundle.model.predict_proba(matrix)[0, 1]
        if model == "xgboost":
            margin = bundle.model.predict(matrix, output_margin=True)[0]
        elif model == "logistic_regression":
            margin = bundle.model.decision_function(matrix)[0]
        else:
            margin = raw
        atol, rtol = {"logistic_regression": (1e-6, 0), "xgboost": (1e-5, 1e-6)}.get(
            model, (1e-10, 0)
        )
        assert local["score"] == pytest.approx(raw)
        assert local["base_model_output"] == pytest.approx(margin)
        total = local["base_value"] + sum(item["contribution"] for item in local["contributions"])
        np.testing.assert_allclose(total, margin, atol=atol, rtol=rtol)
        if bundle.calibrator is None:
            assert local["calibrated_probability"] is None
        else:
            expected_probability = bundle.calibrator.calibrate(np.array([raw]))[0]
            assert local["calibrated_probability"] == pytest.approx(expected_probability)
        assert {item["value"] for item in local["contributions"]} == set(
            expected.iloc[row_index].astype(str)
        )


@pytest.mark.parametrize(
    "damage",
    ["json", "v1", "version", "run", "positions", "dataset", "seed", "record", "positive"],
)
def test_bad_present_split_never_uses_lr_replay(store, monkeypatch, damage):
    session_id = store.create(to_csv_bytes(make_leads())).session_id
    run = build_model_run(store, session_id, persist_split=True)
    path = run.run_dir / "split.json"
    document = json.loads(path.read_bytes())
    if damage == "json":
        path.write_text("{broken", encoding="utf-8")
    elif damage == "dataset":
        dataset = store.dataset_path(session_id)
        dataset.write_bytes(dataset.read_bytes() + b"\n")
    elif damage == "record":
        record_path = run.run_dir / "experiment_record.json"
        record = json.loads(record_path.read_bytes())
        record["split_class_balance"]["valid"]["1"] += 1
        record_path.write_text(json.dumps(record), encoding="utf-8")
    elif damage == "positive":
        meta_path = run.run_dir / "metadata.json"
        meta = json.loads(meta_path.read_bytes())
        meta["positive_label"] = "0"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        record_path = run.run_dir / "experiment_record.json"
        record = json.loads(record_path.read_bytes())
        record["target_definition"] = "converted == 0"
        record_path.write_text(json.dumps(record), encoding="utf-8")
    else:
        document.update(
            {
                "v1": {"schema_version": 1},
                "version": {"schema_version": 99},
                "run": {"run_id": "run_lr_other0001"},
                "positions": {"valid": [document["test"][0], *document["valid"][1:]]},
                "seed": {"seed": 43},
            }[damage]
        )
        path.write_text(json.dumps(document), encoding="utf-8")

    def unexpected_replay(*_args):
        pytest.fail("A present persisted artifact must never trigger replay.")

    monkeypatch.setattr("app.explain.history.rebuild_split", unexpected_replay)
    with pytest.raises(SessionCorrupted, match=r"\bsplit\b"):
        explain_global(store, session_id)


def test_explain_routes_protect_personal_data_and_require_valid_indices(settings, monkeypatch):
    data = to_csv_bytes(make_leads())
    with TestClient(create_app(settings)) as client:
        state = client.app.state.sieve
        store = state.store
        session_id = store.create(data).session_id
        global_url = f"/api/v1/sessions/{session_id}/explain/global"
        local_url = f"/api/v1/sessions/{session_id}/explain/local"
        assert client.get(global_url).status_code == 422
        run = build_model_run(store, session_id, persist_split=True)
        for invalid in (-1, True, 0.1, "0", len(run.split.X_valid)):
            response = client.post(local_url, json={"row_index": invalid})
            assert response.status_code == 422
            assert response.json()["error"]["code"] == "VALIDATION_ERROR"

        def unexpected_recovery(*_args):
            pytest.fail("Prohibited inputs reached historical row recovery.")

        monkeypatch.setattr("app.explain.shap_explain.historical_validation", unexpected_recovery)
        meta = store.load(session_id)
        store.save_metadata(
            meta.model_copy(update={"config": {"personal_data_columns": ["company_size"]}})
        )
        for response in (
            client.get(global_url),
            client.post(local_url, json={"row_index": 0}),
        ):
            assert response.status_code == 422
            assert "now marked as personal data" in response.json()["error"]["message"]
        with pytest.raises(ValidationFailed, match="now marked as personal data"):
            explain_local(store, session_id, 0, run_id=run.run_id)
