from __future__ import annotations

from contextlib import contextmanager

import pytest

from app.config.thresholds import get_thresholds
from app.core.errors import (
    ToolInputInvalid,
    ToolNotFound,
    ValidationFailed,
)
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


def test_eda_without_a_training_cohort_is_rejected(registry, ctx, store):
    meta = store.create(b"a\n1\n")
    with pytest.raises(ValidationFailed, match="active training cohort"):
        registry.dispatch("run_eda", {"session_id": meta.session_id}, ctx)


def test_allowlist_contents(registry):
    assert registry.names() == sorted(
        [
            "inspect_dataset",
            "get_job_status",
            "set_session_config",
            "assess_quality",
            "lock_training_cohort",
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
    assert "run_eda" in llm_tools
    assert {"score_leads", "explain_global", "explain_local"}.isdisjoint(llm_tools)
    assert all("input_schema" in t for t in registry.describe_for_llm())


@pytest.mark.parametrize(
    ("name", "handler", "arguments"),
    [
        ("score_leads", "score_uploaded_leads", {"upload_id": "1" * 32}),
        ("explain_global", "explain_global", {}),
        ("explain_local", "explain_local", {"row_index": 0}),
    ],
)
def test_a4_dispatch_acquires_shared_guard_once_and_releases_on_error(
    registry, ctx, monkeypatch, name, handler, arguments
):
    events = []
    real_guard = ctx.jobs.heavy_operation

    @contextmanager
    def observed_guard():
        with real_guard():
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

    def fail_inside_guard(*_args):
        assert events == ["enter"]
        events.append("compute")
        raise ValidationFailed("Synthetic explanation or scoring failure.")

    monkeypatch.setattr(ctx.jobs, "heavy_operation", observed_guard)
    monkeypatch.setattr(f"app.tools.builtin.{handler}", fail_inside_guard)
    with pytest.raises(ValidationFailed, match="Synthetic"):
        registry.dispatch(name, {"session_id": "0" * 32, **arguments}, ctx)
    assert events == ["enter", "compute", "exit"]
