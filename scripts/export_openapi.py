"""Write the FastAPI OpenAPI contract to docs/openapi.json.

Usage (from the repo root): python scripts/export_openapi.py
Runs inside backend/.venv automatically if the current Python lacks FastAPI.
A test (backend/tests/test_openapi_contract.py) fails when the file is out of date.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

from _common import BACKEND, REPO, venv_python

OUT = REPO / "docs" / "openapi.json"


def main() -> None:
    try:
        import fastapi  # noqa: F401
    except ImportError:
        py = venv_python()
        if not py.exists() or os.environ.get("SIEVE_EXPORT_REEXEC"):
            sys.exit("FastAPI is not installed. Run: python scripts/setup.py")
        env = {**os.environ, "SIEVE_EXPORT_REEXEC": "1"}
        sys.exit(subprocess.call([str(py), __file__], env=env))

    sys.path.insert(0, str(BACKEND))
    from app.main import create_app

    spec = create_app().openapi()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {OUT.relative_to(REPO)} ({len(spec.get('paths', {}))} paths)")


if __name__ == "__main__":
    main()
