"""Application state shared by routers (store, job manager, tool registry)."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from app.config.settings import Settings
from app.config.thresholds import Thresholds
from app.core.jobs import JobManager
from app.core.session_store import SessionStore
from app.ml.train import register_train_job
from app.tools.builtin import build_registry
from app.tools.registry import ToolContext, ToolRegistry


@dataclass
class AppState:
    settings: Settings
    thresholds: Thresholds
    store: SessionStore
    jobs: JobManager
    registry: ToolRegistry

    @property
    def tool_context(self) -> ToolContext:
        return ToolContext(self.store, self.jobs, self.thresholds, self.settings)


def build_state(settings: Settings, thresholds: Thresholds) -> AppState:
    store = SessionStore(settings.storage_root, thresholds.session_expiry_hours)
    jobs = JobManager(store)
    register_train_job(jobs, store, thresholds=thresholds)
    return AppState(settings, thresholds, store, jobs, build_registry())


def get_state(request: Request) -> AppState:
    return request.app.state.sieve
