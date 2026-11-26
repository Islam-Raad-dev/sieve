"""Is the cloud LLM usable? Used by /health and the chat endpoint. Makes no network calls."""

from __future__ import annotations

from app.config.settings import Settings

CHAT_IMPLEMENTED = False  # flip in T-031 when the LangGraph agent exists


def llm_status(settings: Settings) -> tuple[bool, str | None]:
    """Return (available, reason shown to the user)."""
    if not settings.llm_configured:
        return False, (
            "The chat assistant is not configured: no Ollama Cloud API key, URL, or model is "
            "set on the backend. Everything else works without it."
        )
    if not CHAT_IMPLEMENTED:
        return False, "The chat assistant is not implemented yet (T-031)."
    return True, None
