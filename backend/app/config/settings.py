"""Environment configuration.

Values come from the process environment, then from `backend/.env` (never committed).
`.env.example` in the repo root lists every variable. Secrets (LLM_API_KEY) are never
logged and never returned by the API.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, SecretStr

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent
ENV_FILE = BACKEND_DIR / ".env"
DEFAULT_STORAGE_ROOT = REPO_ROOT / "storage" / "sessions"


def read_env_file(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE file. Lines starting with # and blank lines are ignored."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    storage_root: Path = DEFAULT_STORAGE_ROOT
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    log_level: str = "INFO"
    # Cloud LLM (Qwen on Groq, OpenAI-compatible API). Empty means the chat is unavailable.
    llm_base_url: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = ""

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_base_url and self.llm_model and self.llm_api_key.get_secret_value())


def load_settings(env: dict[str, str] | None = None, env_file: Path = ENV_FILE) -> Settings:
    """Build settings. Process environment wins over the .env file."""
    merged = read_env_file(env_file)
    merged.update(os.environ if env is None else env)

    kwargs: dict[str, object] = {}
    if merged.get("SIEVE_STORAGE_ROOT"):
        root = Path(merged["SIEVE_STORAGE_ROOT"])
        kwargs["storage_root"] = root if root.is_absolute() else (REPO_ROOT / root)
    if merged.get("SIEVE_CORS_ORIGINS"):
        kwargs["cors_origins"] = [
            o.strip() for o in merged["SIEVE_CORS_ORIGINS"].split(",") if o.strip()
        ]
    if merged.get("SIEVE_LOG_LEVEL"):
        kwargs["log_level"] = merged["SIEVE_LOG_LEVEL"].upper()
    kwargs["llm_base_url"] = merged.get("LLM_BASE_URL", "")
    kwargs["llm_api_key"] = SecretStr(merged.get("LLM_API_KEY", ""))
    kwargs["llm_model"] = merged.get("LLM_MODEL", "")
    return Settings(**kwargs)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
