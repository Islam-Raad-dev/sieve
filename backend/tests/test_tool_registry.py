from __future__ import annotations

import pytest

from app.config.thresholds import get_thresholds
from app.core.errors import NotImplementedFeature, ToolInputInvalid, ToolNotFound
from app.schemas.session import DatasetInspection
from app.tools.builtin import build_registry
from app.tools.registry import ToolContext


@pytest.fixture
def ctx(store, jobs, settings):
    return ToolContext(store, jobs, get_thresholds(), settings)


@pytest.fixture
def registry():
    return build_registry()


def test_inspect_dataset_is_real(registry, ctx, store, fixture_bytes):
    meta = store.create(fixture_bytes("clean_leads.csv"))
    out = registry.dispatch("inspect_dataset", {"session_id": meta.session_id}, ctx)
    assert isinstance(out, DatasetInspection)
    assert out.rows == 300


def test_unknown_tool_rejected(registry, ctx):
    with pytest.raises(ToolNotFound):
        registry.dispatch("run_python", {"code": "import os"}, ctx)


@pytest.mark.parametrize(
    "bad_input",
    [
        {},
        {"session_id": "../etc"},
        {"session_id": "0" * 32, "extra": "field"},
        {"session_id": 123},
        "not a dict",
    ],
)
def test_invalid_input_rejected_not_corrected(registry, ctx, bad_input):
    with pytest.raises(ToolInputInvalid):
        registry.dispatch("inspect_dataset", bad_input, ctx)


def test_stub_tools_report_not_implemented_with_task_id(registry, ctx, store):
    meta = store.create(b"a\n1\n")
    with pytest.raises(NotImplementedFeature) as exc:
        registry.dispatch("run_eda", {"session_id": meta.session_id}, ctx)
    assert "T-017" in exc.value.message
    assert exc.value.status_code == 501


def test_allowlist_contents(registry):
    assert registry.names() == sorted(
        [
            "inspect_dataset",
            "get_job_status",
            "set_session_config",
            "assess_quality",
            "run_eda",
            "train_models",
            "compare_models",
            "explain_global",
            "explain_local",
            "score_leads",
            "export_report",
        ]
    )
    llm_tools = {t["name"] for t in registry.describe_for_llm()}
    assert {"score_leads", "explain_global", "explain_local"}.isdisjoint(llm_tools)
    assert all("input_schema" in t for t in registry.describe_for_llm())
