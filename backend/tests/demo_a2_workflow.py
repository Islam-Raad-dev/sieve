"""Offline synthetic saved-run demo: python -m tests.demo_a2_workflow --output DIR.

Developer/test harness only: creates isolated sessions and uses actual FastAPI tools.
It never changes production settings, sends network requests or invents a cohort lock.
The internal demo disclosure policy is distinct from the fail-closed public EDA API.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import plotly.graph_objects as go
from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.data.eda_charts import build_eda_charts
from app.data.eda_core import compute_eda
from app.data.eda_types import EdaColumns
from app.data.split_artifacts import load_split_artifact, load_validation_rows
from app.data.split_identity_adapter import load_full_cohort
from app.data.upload import parse_csv
from app.main import create_app
from app.schemas.workflow import SessionConfigResponse
from tests.test_a2_submission_workflow import FEATURES, VERSIONS, _demo_options, _synthetic_csv


def run_demo(output_root: Path, *, strategy: str = "stratified", seed: int = 42) -> dict:
    if strategy not in {"stratified", "group", "chronological"}:
        raise ValueError("Choose an existing split strategy.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer.")
    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="sieve-synthetic-demo-", dir=output_root))
    raw = _synthetic_csv()
    (output / "synthetic_leads.csv").write_bytes(raw)
    roles = (
        {"group_column": "account_id"}
        if strategy == "group"
        else ({"time_column": "created_at"} if strategy == "chronological" else {})
    )
    with TestClient(create_app(Settings(storage_root=output / "sessions"))) as client:
        uploaded = client.post(
            "/api/v1/sessions", files={"file": ("synthetic_leads.csv", raw, "text/csv")}
        )
        assert uploaded.status_code == 201, uploaded.text
        sid = uploaded.json()["session_id"]
        base = f"/api/v1/sessions/{sid}"
        setup = {
            "target_column": "converted",
            "positive_label": "1",
            "prediction_moment": "before contacting the lead (synthetic demo)",
            "confirmed_features": FEATURES,
            "personal_data_columns": ["private_email"],
            "primary_metric": "pr_auc",
            "k": 20,
            **roles,
        }
        response = client.put(base + "/config", json=setup)
        assert response.status_code == 200, response.text
        quality = client.get(base + "/quality")
        assert quality.status_code == 200 and quality.json()["can_continue"], quality.text
        setup["acknowledged_warnings"] = [
            item["id"] for item in quality.json()["findings"] if item["severity"] == "WARNING"
        ]
        response = client.put(base + "/config", json=setup)
        assert response.status_code == 200, response.text
        config = SessionConfigResponse.model_validate(response.json())
        assert client.get(base + "/eda").status_code == 422
        response = client.post(
            base + "/train", json={"models": ["logistic_regression"], "seed": seed}
        )
        assert response.status_code == 202, response.text
        state = client.app.state.sieve
        state.jobs.wait(response.json()["job_id"], timeout=60)
        job = client.get(base + "/jobs/" + response.json()["job_id"]).json()
        assert job["status"] == "SUCCEEDED", job
        run_id = job["result"]["selected_run_id"]
        artifact = load_split_artifact(state.store, sid, run_id)
        loaded = load_full_cohort(state.store, sid, run_id, config, **VERSIONS)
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
        for chart in charts:
            go.Figure(chart.plotly, skip_invalid=False)
        (output / "charts.json").write_text(
            json.dumps([c.model_dump(mode="json") for c in charts], allow_nan=False, indent=2),
            encoding="utf-8",
        )
        html = [
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<title>Sieve synthetic A2 demo</title></head><body>",
            "<h1>Sieve synthetic demonstration</h1><p>Internal test policy only. "
            "Public EDA remains suppressed; no production cohort lock is claimed.</p>",
        ]
        for index, chart in enumerate(charts):
            html.append(
                go.Figure(chart.plotly).to_html(
                    full_html=False,
                    include_plotlyjs=index == 0,
                    include_mathjax=False,
                    config={"displaylogo": False, "responsive": True},
                )
            )
        (output / "charts.html").write_text("\n".join([*html, "</body></html>"]), encoding="utf-8")
        public = client.get(base + "/eda")
        assert public.status_code == 200 and public.json()["analysis_status"] == "suppressed"
        assert public.json()["charts"] == []
        valid = load_validation_rows(state.store, sid, run_id)
        run_path = state.store.resolve_in_session(sid, "runs", run_id)
        pipeline = joblib.load(run_path / "pipeline.joblib")
        model = joblib.load(run_path / "model.joblib")
        probability = model.predict_proba(pipeline.transform(valid[FEATURES]))
        assert np.isfinite(probability).all() and probability.shape == (len(valid), 2)
        new_leads = parse_csv(raw).iloc[:12][FEATURES].to_csv(index=False).encode()
        scoring = client.post(base + "/score", files={"file": ("new.csv", new_leads, "text/csv")})
        explanation = client.get(base + "/explain/global")
        for result in (scoring, explanation):
            assert result.status_code in (200, 501), result.text
        report = {
            "scope": "synthetic_test_only",
            "lifecycle": "post_training_saved_run",
            "output_directory": str(output),
            "session_id": sid,
            "run_id": run_id,
            "strategy": artifact.split_strategy,
            "seed": seed,
            "partition_sizes": artifact.effective_partition_sizes,
            "cohort_identity_sha256": loaded.identity.sha256,
            "analysis_identity_sha256": identity.sha256,
            "public_eda_status": public.json()["analysis_status"],
            "internal_demo_chart_count": len(charts),
            "model_inference_rows": len(valid),
            "score_api_status": scoring.status_code,
            "explain_api_status": explanation.status_code,
            "policy": options.model_dump(mode="json"),
            "versions": VERSIONS,
            "production_approval": False,
        }
        (output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--strategy", choices=["stratified", "group", "chronological"], default="stratified"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run_demo(args.output, strategy=args.strategy, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
