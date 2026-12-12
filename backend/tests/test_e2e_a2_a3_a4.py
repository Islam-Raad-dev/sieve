"""Full A2 -> A3 -> A4 end-to-end integration tests across all 4 core models.

Verifies the complete production contract for Logistic Regression, Random Forest, XGBoost,
and real TabPFN v2 (when local v2 weights are cached):
  upload -> config -> A2 full_level=True split -> A2 T-015 preprocessing -> train ->
  calibrate -> selection-only model selection -> single-touch test + bootstrap CIs ->
  atomic artifacts -> A4 load_run (authoritative evaluation.json) ->
  POST /score (calibrated or relative) -> GET /explain/global -> POST /explain/local ->
  GET /export.
"""

from __future__ import annotations

import io
import threading

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config.thresholds import get_thresholds
from app.data.preprocess import ModelPreprocessor
from app.data.split_artifacts import load_effective_rows, load_split_artifact
from app.main import create_app
from app.ml.tabpfn_support import has_local_tabpfn_v2_weights
from app.schemas.workflow import CAUSAL_DISCLAIMER
from app.scoring.loader import load_run

_SMALL_THRESHOLDS = get_thresholds().model_copy(
    update={"min_split_class_count": 2, "min_split_groups": 2}
)
FEATURES = [
    "industry",
    "company_size",
    "lead_source",
    "pages_visited",
    "emails_opened",
    "days_since_first_touch",
]


def _setup_and_train(client: TestClient, csv_bytes: bytes, models: list[str]) -> tuple[str, dict]:
    up = client.post("/api/v1/sessions", files={"file": ("clean_leads.csv", csv_bytes, "text/csv")})
    assert up.status_code == 201, up.text
    sid = up.json()["session_id"]

    cfg = client.put(
        f"/api/v1/sessions/{sid}/config",
        json={
            "target_column": "converted",
            "positive_label": "1",
            "prediction_moment": "after first contact, before demo",
            "confirmed_features": FEATURES,
            "primary_metric": "pr_auc",
            "k": 10,
        },
    )
    assert cfg.status_code == 200, cfg.text

    res = client.post(f"/api/v1/sessions/{sid}/train", json={"models": models, "seed": 42})
    assert res.status_code == 202, res.text
    job_id = res.json()["job_id"]
    client.app.state.sieve.jobs.wait(job_id, timeout=60)
    job = client.get(f"/api/v1/sessions/{sid}/jobs/{job_id}").json()
    assert job["status"] == "SUCCEEDED", job
    return sid, job["result"]


@pytest.mark.parametrize(
    "model_name",
    ["logistic_regression", "random_forest", "xgboost"],
)
def test_e2e_a2_a3_a4_contract_per_model_via_http_api(settings, fixture_bytes, model_name: str):
    raw = fixture_bytes("clean_leads.csv")
    df = pd.read_csv(io.BytesIO(raw))
    new_leads = df.drop(columns=["converted"]).head(12).copy()
    # Add an unseen category to prove safe UNSEEN_CATEGORY warning with zero cell leak
    secret_cat = "UNSEEN_SECRET_SECTOR_77"
    new_leads.loc[0, "industry"] = secret_cat
    new_leads_bytes = new_leads.to_csv(index=False).encode("utf-8")

    with TestClient(create_app(settings, _SMALL_THRESHOLDS)) as client:
        sid, train_res = _setup_and_train(client, raw, [model_name])
        state = client.app.state.sieve
        run_id = train_res["run_ids"][0]

        # A2 Full Level artifact + A2 T-015 pipeline loaded through A4 loader
        artifact = load_split_artifact(state.store, sid, run_id)
        assert artifact.calibration is not None and artifact.selection is not None
        assert set(load_effective_rows(state.store, sid, run_id)) == {
            "train",
            "calibration",
            "selection",
            "test",
        }
        bundle, record = load_run(state.store, sid)
        assert bundle.metadata.run_id == run_id
        assert bundle.metadata.model_type == model_name
        assert isinstance(bundle.pipeline, ModelPreprocessor)
        assert record.test_evaluation_count == 1
        assert record.test_confidence_intervals is not None

        # GET /models
        cmp_res = client.get(f"/api/v1/sessions/{sid}/models")
        assert cmp_res.status_code == 200, cmp_res.text
        cmp = cmp_res.json()
        assert cmp["selected_model"] == model_name
        assert [b["name"] for b in cmp["baselines"]] == ["random_ranking", "prior_rate"]

        # POST /score (supports both calibrated and relative runs)
        score_res = client.post(
            f"/api/v1/sessions/{sid}/score",
            files={"file": ("new_leads.csv", new_leads_bytes, "text/csv")},
        )
        assert score_res.status_code == 200, score_res.text
        scored = score_res.json()
        assert scored["model_name"] == model_name
        assert scored["scored_count"] == 12
        expected_kind = (
            "calibrated_probability"
            if bundle.metadata.score_type == "calibrated"
            else "relative_score"
        )
        assert scored["score_kind"] == expected_kind
        scores = [lead["score"] for lead in scored["leads"]]
        assert scores == sorted(scores, reverse=True)
        assert all(0.0 <= s <= 1.0 for s in scores)
        assert any(w["code"] == "UNSEEN_CATEGORY" for w in scored["warnings"])
        assert secret_cat not in score_res.text

        # GET /explain/global
        g_res = client.get(f"/api/v1/sessions/{sid}/explain/global")
        assert g_res.status_code == 200, g_res.text
        g_data = g_res.json()
        assert g_data["model_name"] == model_name
        assert g_data["method"] == "shap"
        assert g_data["disclaimer"] == CAUSAL_DISCLAIMER
        assert {f["feature"] for f in g_data["features"]} == set(FEATURES)
        assert g_data["plot"] is not None

        # POST /explain/local
        l_res = client.post(f"/api/v1/sessions/{sid}/explain/local", json={"row_index": 0})
        assert l_res.status_code == 200, l_res.text
        l_data = l_res.json()
        assert l_data["model_name"] == model_name
        assert l_data["row_index"] == 0
        assert 0.0 <= l_data["score"] <= 1.0
        assert l_data["disclaimer"] == CAUSAL_DISCLAIMER
        assert len(l_data["contributions"]) == len(FEATURES)

        # GET /export
        exp_res = client.get(f"/api/v1/sessions/{sid}/export")
        assert exp_res.status_code == 200, exp_res.text
        assert exp_res.json()["model_comparison"]["selected_model"] == model_name


@pytest.mark.skipif(
    not has_local_tabpfn_v2_weights(),
    reason="TabPFN v2 weights are not cached locally (CI runs weights-free).",
)
def test_e2e_real_tabpfn_v2_a2_a3_a4_contract_on_cpu(settings):
    """Real TabPFN v2 on CPU end-to-end: A2 split -> A2 DataFrame preprocess -> A3 -> A4."""
    rng = np.random.default_rng(23)
    n = 120
    y = np.array([i % 2 for i in range(n)], dtype=np.int64)
    df = pd.DataFrame(
        {
            "industry": rng.choice(["software", "finance", "retail"], size=n),
            "pages_visited": y * 6.0 + rng.normal(5.0, 2.0, size=n),
            "emails_opened": rng.integers(0, 10, size=n).astype(float),
            "converted": y,
        }
    )
    raw = df.to_csv(index=False).encode("utf-8")
    new_leads_bytes = df.drop(columns=["converted"]).head(5).to_csv(index=False).encode("utf-8")

    with TestClient(create_app(settings, _SMALL_THRESHOLDS)) as client:
        up = client.post("/api/v1/sessions", files={"file": ("small.csv", raw, "text/csv")})
        assert up.status_code == 201
        sid = up.json()["session_id"]

        base_cfg = {
            "target_column": "converted",
            "positive_label": "1",
            "prediction_moment": "before call",
            "confirmed_features": ["industry", "pages_visited", "emails_opened"],
            "primary_metric": "pr_auc",
            "k": 4,
        }
        assert client.put(f"/api/v1/sessions/{sid}/config", json=base_cfg).status_code == 200
        qual = client.get(f"/api/v1/sessions/{sid}/quality").json()
        warning_ids = [f["id"] for f in qual["findings"] if f["severity"] == "WARNING"]
        if warning_ids:
            assert (
                client.put(
                    f"/api/v1/sessions/{sid}/config",
                    json={**base_cfg, "acknowledged_warnings": warning_ids},
                ).status_code
                == 200
            )

        res = client.post(
            f"/api/v1/sessions/{sid}/train",
            json={"models": ["tabpfn"], "seed": 42},
        )
        assert res.status_code == 202, res.text
        job_id = res.json()["job_id"]
        client.app.state.sieve.jobs.wait(job_id, timeout=120)
        job = client.get(f"/api/v1/sessions/{sid}/jobs/{job_id}").json()
        assert job["status"] == "SUCCEEDED", job

        state = client.app.state.sieve
        bundle, _ = load_run(state.store, sid)
        assert bundle.metadata.model_type == "tabpfn"
        assert bundle.metadata.output_representation == "pandas_dataframe"
        assert bundle.metadata.categorical_indices == [0]
        assert bundle.metadata.fit_mode == "fit_preprocessors"

        score_res = client.post(
            f"/api/v1/sessions/{sid}/score",
            files={"file": ("new.csv", new_leads_bytes, "text/csv")},
        )
        assert score_res.status_code == 200, score_res.text
        assert score_res.json()["scored_count"] == 5

        g_res = client.get(f"/api/v1/sessions/{sid}/explain/global")
        assert g_res.status_code == 200, g_res.text
        assert g_res.json()["method"] == "feature_importance"
        assert g_res.json()["disclaimer"] == CAUSAL_DISCLAIMER

        l_res = client.post(f"/api/v1/sessions/{sid}/explain/local", json={"row_index": 0})
        assert l_res.status_code == 200, l_res.text
        assert len(l_res.json()["contributions"]) == 3


def test_explain_and_score_tools_acquire_t048_heavy_operation_guard(
    settings, fixture_bytes, monkeypatch
):
    """T-048: explain_global, explain_local, and score_leads serialize via heavy_operation()."""
    raw = fixture_bytes("clean_leads.csv")
    with TestClient(create_app(settings, _SMALL_THRESHOLDS)) as client:
        sid, _ = _setup_and_train(client, raw, ["logistic_regression"])
        state = client.app.state.sieve

        lock_events: list[str] = []
        orig_heavy = state.jobs.heavy_operation

        from contextlib import contextmanager

        @contextmanager
        def tracked_heavy():
            lock_events.append(f"enter:{threading.get_ident()}")
            with orig_heavy():
                yield
            lock_events.append(f"exit:{threading.get_ident()}")

        monkeypatch.setattr(state.jobs, "heavy_operation", tracked_heavy)

        assert client.get(f"/api/v1/sessions/{sid}/explain/global").status_code == 200
        assert (
            client.post(f"/api/v1/sessions/{sid}/explain/local", json={"row_index": 0}).status_code
            == 200
        )
        new_bytes = (
            pd.read_csv(io.BytesIO(raw)).drop(columns=["converted"]).head(3).to_csv(index=False)
        ).encode("utf-8")
        assert (
            client.post(
                f"/api/v1/sessions/{sid}/score",
                files={"file": ("new.csv", new_bytes, "text/csv")},
            ).status_code
            == 200
        )
        assert len(lock_events) == 6
