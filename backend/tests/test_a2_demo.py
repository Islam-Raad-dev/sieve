"""Reproducible synthetic demonstration; never changes production policy/settings."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.demo_a2_workflow import run_demo


@pytest.mark.parametrize("strategy", ["stratified", "group", "chronological"])
def test_demo_uses_real_workflow_and_exports_only_internal_aggregates(tmp_path, strategy):
    report = run_demo(tmp_path, strategy=strategy)
    output = Path(report["output_directory"])
    assert report["scope"] == "synthetic_test_only" and not report["production_approval"]
    assert report["strategy"] == strategy and report["public_eda_status"] == "suppressed"
    assert report["internal_demo_chart_count"] > 0
    assert sum(report["partition_sizes"].values()) == 800
    assert (output / "synthetic_leads.csv").is_file()
    html = (output / "charts.html").read_text(encoding="utf-8")
    assert "Public EDA remains suppressed" in html and "synthetic.invalid" not in html
    assert '<script src="http' not in html
    assert "synthetic.invalid" not in (output / "charts.json").read_text(encoding="utf-8")
    assert json.loads((output / "report.json").read_text())["run_id"] == report["run_id"]
    assert report["model_inference_rows"] == 160


def test_demo_command_runs_in_a_fresh_offline_process_without_overwriting(tmp_path):
    sentinel = tmp_path / "keep.txt"
    sentinel.write_text("preserve")
    result = subprocess.run(
        [sys.executable, "-B", "-m", "tests.demo_a2_workflow", "--output", str(tmp_path)],
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "LLM_API_KEY": ""},
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert Path(report["output_directory"]).parent == tmp_path
    assert sentinel.read_text() == "preserve" and report["production_approval"] is False
