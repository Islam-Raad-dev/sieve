from __future__ import annotations

from app.agent.llm_status import llm_status
from app.config.settings import Settings, load_settings
from app.config.thresholds import get_thresholds
from app.ml.tabpfn_support import tabpfn_status


def test_thresholds_load_and_are_consistent():
    t = get_thresholds()
    assert t.missing_fraction_warning < t.missing_fraction_blocker
    assert t.max_upload_bytes > 0


def test_env_file_and_environment_precedence(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text('OLLAMA_MODEL="qwen-file"\nSIEVE_LOG_LEVEL=debug\n# comment\n')
    s = load_settings(env={"OLLAMA_MODEL": "qwen-env"}, env_file=env_file)
    assert s.ollama_model == "qwen-env"
    assert s.log_level == "DEBUG"


def test_api_key_is_secret(tmp_path):
    s = load_settings(env={"OLLAMA_API_KEY": "sk-test-123"}, env_file=tmp_path / "missing.env")
    assert "sk-test-123" not in repr(s)
    assert "sk-test-123" not in s.model_dump_json()


def test_llm_unavailable_without_key_gives_reason():
    available, reason = llm_status(Settings())
    assert available is False
    assert reason and "not configured" in reason


def test_tabpfn_status_has_reason_when_missing():
    available, reason = tabpfn_status()
    assert available or reason
