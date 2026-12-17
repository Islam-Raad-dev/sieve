"""Current merged application workflow, not approval of the pre-training prototype.

Real upload/config/quality/train APIs and LR fit; no statistical/model mocks. A caller-
selected synthetic-only disclosure policy verifies the internal EDA/chart boundary.
The production endpoint must remain suppressed. No lifecycle or A4 loader is bypassed
and presented as production-ready by these tests.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from fastapi.testclient import TestClient

from app.core.errors import ValidationFailed
from app.data import split, split_prepared
from app.data.eda_charts import build_eda_charts
from app.data.eda_core import compute_eda
from app.data.eda_types import DisclosurePolicy, EdaColumns, EdaOptions
from app.data.preprocess_metadata import describe_fitted_preprocessor
from app.data.split_artifacts import load_split_artifact, load_validation_rows
from app.data.split_identity_adapter import load_full_cohort
from app.data.upload import parse_csv
from app.main import create_app
from app.ml.storage import load_experiment_record, load_run_metadata
from app.schemas.workflow import EdaReport, SessionConfigResponse

FEATURES = ["engagement", "budget", "source"]
# Explicit test-only identity metadata; not production policy approvals.
VERSIONS = {
    "semantics_version": "demo-synthetic-binary-v1",
    "sufficiency_policy_version": "demo-synthetic-full-v1",
}


def _synthetic_csv():
    rng = np.random.default_rng(2026)
    n = 800  # No invented 1000-row A2 requirement; use actual configured thresholds.
    frame = pd.DataFrame(
        {
            "account_id": [f"account-{i // 8}" for i in range(n)],
            "created_at": pd.date_range("2025-01-01", periods=n, tz="UTC").astype(str),
            "engagement": rng.normal(10, 3, n),
            "budget": rng.uniform(20, 500, n),
            "source": rng.choice(["web", "referral", "event"], n),
            "private_email": [f"person-{i}@synthetic.invalid" for i in range(n)],
            "converted": [0, 1] * (n // 2),
        }
    )
    frame.loc[np.arange(n) % 13 == 0, "budget"] = np.nan
    return frame.to_csv(index=False).encode()


def _demo_options():
    # A synthetic demonstration policy, not an arbitrary real-upload privacy default.
    return EdaOptions(
        histogram_bins=5,
        top_categories=5,
        max_rows=1000,
        max_features=5,
        max_input_cells=10000,
        max_categories=20,
        max_correlation_pairs=3,
        max_charts=30,
        max_output_bytes=250000,
        max_label_chars=64,
        disclosure=DisclosurePolicy(min_cell_count=5),
    )


def _train(client, state, sid):
    response = client.post(
        f"/api/v1/sessions/{sid}/train",
        json={"models": ["logistic_regression"], "seed": 42},
    )
    assert response.status_code == 202, response.text
    state.jobs.wait(response.json()["job_id"], timeout=60)
    job = client.get(f"/api/v1/sessions/{sid}/jobs/{response.json()['job_id']}").json()
    assert job["status"] == "SUCCEEDED", job
    return job["result"]["selected_run_id"]


@pytest.mark.parametrize("strategy", ["stratified", "group", "chronological"])
def test_real_api_train_saved_membership_preprocessing_eda_and_artifacts(
    settings, strategy, monkeypatch
):
    raw = _synthetic_csv()
    original = parse_csv(raw)
    roles = (
        {"group_column": "account_id"}
        if strategy == "group"
        else {"time_column": "created_at"}
        if strategy == "chronological"
        else {}
    )
    with TestClient(create_app(settings)) as client:
        state = client.app.state.sieve
        upload = client.post(
            "/api/v1/sessions", files={"file": ("synthetic-demo.csv", raw, "text/csv")}
        )
        assert upload.status_code == 201, upload.text
        sid = upload.json()["session_id"]
        config_body = {
            "target_column": "converted",
            "positive_label": "1",
            "prediction_moment": "before contacting the lead",
            "confirmed_features": FEATURES,
            "personal_data_columns": ["private_email"],
            "primary_metric": "pr_auc",
            "k": 20,
            **roles,
        }
        configured = client.put(f"/api/v1/sessions/{sid}/config", json=config_body)
        assert configured.status_code == 200, configured.text
        quality = client.get(f"/api/v1/sessions/{sid}/quality")
        assert quality.status_code == 200 and quality.json()["can_continue"], quality.text
        warnings = [
            item["id"] for item in quality.json()["findings"] if item["severity"] == "WARNING"
        ]
        config_body["acknowledged_warnings"] = warnings
        configured = client.put(f"/api/v1/sessions/{sid}/config", json=config_body)
        assert configured.status_code == 200, configured.text
        config = SessionConfigResponse.model_validate(configured.json())
        before = client.get(f"/api/v1/sessions/{sid}/eda")
        assert before.status_code == 422  # GET never creates a split or fake run.
        assert not list(state.store.session_dir(sid).glob("runs/*/split.json"))

        run_id = _train(client, state, sid)
        artifact = load_split_artifact(state.store, sid, run_id)
        assert artifact.split_strategy == strategy
        assert artifact.full_level_thresholds == {
            "min_split_class_count": 20,
            "min_split_groups": 5,
        }
        run_path = state.store.resolve_in_session(sid, "runs", run_id)
        metadata = load_run_metadata(state.store, sid, run_id)
        record = load_experiment_record(state.store, sid, run_id)
        assert (
            metadata.split_artifact_ref == record.split_artifact_ref == f"runs/{run_id}/split.json"
        )
        pipeline = joblib.load(run_path / "pipeline.joblib")
        model = joblib.load(run_path / "model.joblib")
        description = describe_fitted_preprocessor(pipeline)
        assert metadata.preprocessing_version == "a2_t015-v1"
        assert list(description.feature_names_out) == metadata.feature_names_out
        assert dict(description.feature_groups) == metadata.feature_groups
        assert "private_email" not in metadata.input_columns

        train = original.iloc[artifact.train]
        numeric = list(pipeline.config.numeric_columns)
        np.testing.assert_allclose(
            pipeline.imputer_.statistics_, train[numeric].median().to_numpy()
        )
        assert pipeline.scaler_.n_samples_seen_ == len(train)
        learned = pipeline.imputer_.statistics_.copy()
        categories = pipeline.categories_
        expected_train_matrix = pipeline.transform(train[FEATURES])

        second_run_id = _train(client, state, sid)
        repeated = load_split_artifact(state.store, sid, second_run_id)
        for name in ("train", "valid", "calibration", "selection", "test", "excluded_positions"):
            assert getattr(repeated, name) == getattr(artifact, name)
        second_pipeline = joblib.load(
            state.store.resolve_in_session(sid, "runs", second_run_id, "pipeline.joblib")
        )
        np.testing.assert_array_equal(
            second_pipeline.transform(train[FEATURES]), expected_train_matrix
        )

        def forbidden(*args, **kwargs):
            pytest.fail("Saved EDA recovery and inference must never split or refit.")

        monkeypatch.setattr(split, "split_dataset", forbidden)
        monkeypatch.setattr(split_prepared, "split_dataset", forbidden)
        monkeypatch.setattr(type(pipeline), "fit", forbidden)
        loaded = load_full_cohort(state.store, sid, run_id, config, **VERSIONS)
        pd.testing.assert_frame_equal(loaded.train_rows, train)
        assert loaded.identity.membership.train == tuple(artifact.train)
        for part in (artifact.valid, artifact.calibration, artifact.selection, artifact.test):
            assert set(artifact.train).isdisjoint(part)
        columns = EdaColumns(
            target_column="converted",
            positive_label="1",
            negative_label="0",
            numeric_columns=("engagement", "budget"),
            categorical_columns=("source",),
            personal_data_columns=("private_email",),
            excluded_columns=tuple(
                name for name in ("account_id", "created_at") if name not in roles.values()
            ),
            **roles,
        )
        options = _demo_options()
        identity = loaded.analysis_identity(columns, options, computation_version="demo-eda-v1")
        analysis = compute_eda(
            loaded.train_rows, identity.columns, loaded.context, identity.options
        )
        charts = build_eda_charts(analysis, identity.options)
        assert charts and identity.cohort_sha256 == loaded.identity.sha256
        assert analysis.target_distribution == {
            "0": int(train.converted.eq(0).sum()),
            "1": int(train.converted.eq(1).sum()),
        }
        assert analysis.conversion_rate == train.converted.mean()
        serialized = json.dumps(
            [analysis.model_dump(mode="json"), [c.model_dump(mode="json") for c in charts]],
            allow_nan=False,
        )
        assert "private_email" not in serialized and "synthetic.invalid" not in serialized
        for chart in charts:
            go.Figure(chart.plotly, skip_invalid=False)
        # A4's supported A2 row-recovery boundary consumes the same persisted outer valid.
        valid = load_validation_rows(state.store, sid, run_id)
        pd.testing.assert_frame_equal(valid, original.iloc[artifact.valid])
        inference = valid[FEATURES].copy()
        inference.loc[:, "source"] = "never-seen-during-fit"
        matrix = pipeline.transform(inference)
        assert matrix.shape == (len(valid), len(description.feature_names_out))
        probabilities = model.predict_proba(matrix)
        assert probabilities.shape == (len(valid), 2) and np.isfinite(probabilities).all()
        np.testing.assert_array_equal(pipeline.imputer_.statistics_, learned)
        assert pipeline.categories_ == categories
        # Public API stays fail-closed; demo disclosure is never injected into its service.
        report_response = client.get(f"/api/v1/sessions/{sid}/eda")
        assert report_response.status_code == 200, report_response.text
        report = EdaReport.model_validate(report_response.json())
        assert report.analysis_status == "suppressed" and report.charts == []
        assert report.conversion_rate is None and report.target_distribution is None
        assert report.provenance["run_id"] == second_run_id
        assert state.store.dataset_path(sid).read_bytes() == raw
        # Even a held-out-only dataset mutation invalidates the persisted source.
        changed = original.copy()
        changed.iloc[artifact.test[0], changed.columns.get_loc("budget")] = -999
        state.store.dataset_path(sid).write_bytes(changed.to_csv(index=False).encode())
        with pytest.raises(ValidationFailed, match="fingerprint"):
            load_full_cohort(state.store, sid, run_id, config, **VERSIONS)
        assert client.get(f"/api/v1/sessions/{sid}/eda").status_code == 422
