"""Historical Explain coverage using real fitted artifacts and A2's persisted positions."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config.thresholds import get_thresholds
from app.core.errors import SessionCorrupted, ValidationFailed
from app.data.preprocess import ModelPreprocessor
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
from app.ml.calibration import (
    DEFAULT_CALIBRATION_BINS,
    CalibrationOutcome,
    _evaluate_candidate,
    _fit_isotonic_calibrator,
)
from app.ml.storage import load_evaluation_record
from app.ml.train import train_models_job
from app.schemas.workflow import CAUSAL_DISCLAIMER, CalibrationReport, SessionConfigResponse
from app.scoring.loader import load_run
from tests.helpers.leads import make_leads, to_csv_bytes
from tests.helpers.model_fixture import build_model_run


def _assert_historical_explanations(client, session_id, bundle, unit, expected):
    store = client.app.state.sieve.store
    run_id = bundle.metadata.run_id
    model = bundle.metadata.model_type
    url = f"/api/v1/sessions/{session_id}/explain"
    global_response = client.get(f"{url}/global")
    row_index = len(expected) - 1
    local_response = client.post(f"{url}/local", json={"row_index": row_index})
    assert global_response.status_code == local_response.status_code == 200
    global_data, local = global_response.json(), local_response.json()
    assert global_data == explain_global(store, session_id, run_id=run_id).model_dump()
    assert local == explain_local(store, session_id, row_index, run_id=run_id).model_dump()
    assert global_data["model_name"] == local["model_name"] == model
    assert global_data["disclaimer"] == local["disclaimer"] == CAUSAL_DISCLAIMER
    assert (
        global_data["context"]
        == local["context"]
        == {
            "run_id": run_id,
            "attribution_unit": unit,
            "score_kind": (
                "relative_score" if bundle.calibrator is None else "calibrated_probability"
            ),
            "provenance": "persisted",
            "validation_row_count": len(expected),
        }
    )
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
    atol, rtol = {"logistic_regression": (1e-6, 0), "xgboost": (1e-5, 1e-6)}.get(model, (1e-10, 0))
    assert local["score"] == pytest.approx(raw)
    assert local["base_model_output"] == pytest.approx(margin)
    total = local["base_value"] + sum(item["contribution"] for item in local["contributions"])
    np.testing.assert_allclose(total, margin, atol=atol, rtol=rtol)
    if bundle.calibrator is None:
        assert local["calibrated_probability"] is None
    else:
        expected_probability = (
            bundle.calibrator.estimator.predict([raw])[0]
            if bundle.calibrator.method == "isotonic"
            else bundle.calibrator.calibrate(np.array([raw]))[0]
        )
        assert local["calibrated_probability"] == pytest.approx(expected_probability)
    assert {item["value"] for item in local["contributions"]} == set(
        expected.iloc[row_index].astype(str)
    )


@pytest.mark.parametrize(
    ("model", "unit"),
    [
        ("logistic_regression", "log_odds"),
        ("xgboost", "log_odds"),
        ("random_forest", "class_1_probability"),
    ],
)
@pytest.mark.parametrize("calibrate", [False, True], ids=["relative", "select-calibrator"])
def test_persisted_explanations_use_the_fitted_validation_rows(settings, model, unit, calibrate):
    with TestClient(create_app(settings)) as client:
        store = client.app.state.sieve.store
        original = make_leads(seed=1)
        original["converted"] = original["converted"].map({1: "won", 0: "lost"})
        data = to_csv_bytes(original)
        session_id = store.create(data).session_id
        run = build_model_run(
            store,
            session_id,
            model_name=model,
            positive_label="won",
            persist_split=True,
            calibrate=calibrate,
            isotonic_min_rows=2,
        )
        # A3 selects the method. A4 must explain the persisted result regardless of the winner.
        bundle, record = load_run(store, session_id, run.run_id)
        assert bundle.metadata.model_type == model
        if calibrate:
            assert record.calibration is not None
            assert {candidate.method for candidate in record.calibration.candidates} == {
                "uncalibrated",
                "platt",
                "isotonic",
            }
        else:
            assert bundle.metadata.calibration_method == "uncalibrated"
        rows, provenance = historical_validation(store, session_id, bundle, record)
        saved = load_split_artifact(store, session_id, run.run_id)
        assert provenance == "persisted"
        assert saved.valid == run.split.valid_indices == rows.index.tolist()
        assert rows.index.tolist() != sorted(rows.index)
        assert set(rows.index).isdisjoint(saved.test)
        expected = parse_csv(data).iloc[run.split.valid_indices][run.metadata.input_columns]
        pd.testing.assert_frame_equal(rows, expected)
        pd.testing.assert_frame_equal(rows.reset_index(drop=True), run.split.X_valid)
        _assert_historical_explanations(client, session_id, bundle, unit, expected)


def _isotonic_fixture_outcome(raw_cal, y_cal, raw_sel, y_sel, *, isotonic_min_rows, seed, run_id):
    """Select isotonic in this consumer fixture and fit it only on the genuine calibration rows."""
    assert len(y_cal) >= isotonic_min_rows
    calibrator, reason = _fit_isotonic_calibrator(raw_cal, y_cal, run_id=run_id)
    assert calibrator is not None, reason
    scores = calibrator.calibrate(raw_sel)
    candidate = _evaluate_candidate(
        "isotonic", y_sel, scores, n_bins=DEFAULT_CALIBRATION_BINS
    ).model_copy(update={"selected": True})
    return CalibrationOutcome(
        calibrator=calibrator,
        score_type="calibrated",
        selected_method="isotonic",
        selection_scores=scores,
        report=CalibrationReport(
            selected_method="isotonic",
            score_type="calibrated",
            calibration_set_size=len(y_cal),
            selection_set_size=len(y_sel),
            isotonic_min_rows=isotonic_min_rows,
            n_bins=DEFAULT_CALIBRATION_BINS,
            brier=candidate.brier,
            log_loss=candidate.log_loss,
            candidates=[candidate],
            curve=candidate.curve,
        ),
        limitation_note=None,
    )


@pytest.mark.parametrize(
    ("model", "unit"), [("xgboost", "log_odds"), ("random_forest", "class_1_probability")]
)
def test_explain_consumes_published_isotonic_calibrator(settings, monkeypatch, model, unit):
    with TestClient(create_app(settings)) as client:
        store = client.app.state.sieve.store
        original = make_leads(1200, seed=1)
        original["converted"] = original["converted"].map({1: "won", 0: "lost"})
        data = to_csv_bytes(original)
        session = store.create(data)
        config = SessionConfigResponse(
            session_id=session.session_id,
            updated_at=session.created_at,
            target_column="converted",
            positive_label="won",
            prediction_moment="before first demo",
            confirmed_features=original.columns.drop("converted").tolist(),
        )
        store.save_metadata(session.model_copy(update={"config": config.model_dump(mode="json")}))
        with monkeypatch.context() as patch:
            patch.setattr("app.ml.train.fit_and_select_calibrator", _isotonic_fixture_outcome)
            train_models_job(
                {"session_id": session.session_id, "models": [model]},
                lambda *_: None,
                store=store,
                thresholds=get_thresholds(),
                isotonic_min_rows=2,
            )

        bundle, record = load_run(store, session.session_id)
        run_id = bundle.metadata.run_id
        publication = load_evaluation_record(store, session.session_id)
        assert publication["selected_run_id"] == run_id
        assert publication["selected_model"] == bundle.metadata.model_type == model
        assert publication["models"][0]["calibration_method"] == "isotonic"
        assert publication["test_evaluation_count"] == record.test_evaluation_count == 1
        assert record.selected_for_test and record.test_metrics is not None
        assert bundle.metadata.split_level == record.split_level == "full"
        assert isinstance(bundle.pipeline, ModelPreprocessor)
        assert (
            bundle.metadata.calibration_method == record.calibration.selected_method == "isotonic"
        )
        assert bundle.calibrator.method == "isotonic"
        assert bundle.calibrator.run_id == run_id
        saved = load_split_artifact(store, session.session_id, run_id)
        assert record.calibration.calibration_set_size == len(saved.calibration)
        assert record.calibration.selection_set_size == len(saved.selection)
        rows, provenance = historical_validation(store, session.session_id, bundle, record)
        assert provenance == "persisted"
        assert set(saved.valid) == set(saved.calibration) | set(saved.selection)
        assert set(saved.valid).isdisjoint(saved.test)
        expected = parse_csv(data).iloc[saved.valid][bundle.metadata.input_columns]
        pd.testing.assert_frame_equal(rows, expected)
        _assert_historical_explanations(client, session.session_id, bundle, unit, expected)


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
