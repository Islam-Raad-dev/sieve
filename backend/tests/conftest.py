from __future__ import annotations

from pathlib import Path

import pytest

from app.config.settings import Settings
from app.config.thresholds import get_thresholds
from app.core.jobs import JobManager
from app.core.session_store import SessionStore

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_bytes():
    def _read(name: str) -> bytes:
        return (FIXTURES / name).read_bytes()

    return _read


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings with a temporary storage root and NO LLM key (the default state)."""
    return Settings(storage_root=tmp_path / "sessions")


@pytest.fixture
def store(settings: Settings) -> SessionStore:
    return SessionStore(settings.storage_root, get_thresholds().session_expiry_hours)


@pytest.fixture
def jobs(store: SessionStore) -> JobManager:
    return JobManager(store)
