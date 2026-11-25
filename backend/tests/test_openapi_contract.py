"""docs/openapi.json must match the running app. Regenerate: python scripts/export_openapi.py"""

from __future__ import annotations

import json
from pathlib import Path

from app.main import create_app

OPENAPI_PATH = Path(__file__).resolve().parents[2] / "docs" / "openapi.json"

REQUIRED = {
    ("get", "/api/v1/health"),
    ("post", "/api/v1/sessions"),
    ("get", "/api/v1/sessions/{session_id}"),
    ("delete", "/api/v1/sessions/{session_id}"),
    ("put", "/api/v1/sessions/{session_id}/config"),
    ("get", "/api/v1/sessions/{session_id}/quality"),
    ("get", "/api/v1/sessions/{session_id}/eda"),
    ("post", "/api/v1/sessions/{session_id}/train"),
    ("get", "/api/v1/sessions/{session_id}/jobs/{job_id}"),
    ("get", "/api/v1/sessions/{session_id}/models"),
    ("get", "/api/v1/sessions/{session_id}/explain/global"),
    ("post", "/api/v1/sessions/{session_id}/explain/local"),
    ("post", "/api/v1/sessions/{session_id}/score"),
    ("get", "/api/v1/sessions/{session_id}/export"),
    ("post", "/api/v1/sessions/{session_id}/chat"),
}


def test_openapi_file_is_up_to_date(settings):
    live = create_app(settings).openapi()
    assert OPENAPI_PATH.is_file(), (
        "docs/openapi.json is missing. Run: python scripts/export_openapi.py"
    )
    saved = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(live)), "Run: python scripts/export_openapi.py"


def test_every_contract_endpoint_exists(settings):
    paths = create_app(settings).openapi()["paths"]
    present = {(m, p) for p, ops in paths.items() for m in ops}
    assert REQUIRED <= present
