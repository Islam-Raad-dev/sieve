"""Storage for new-leads files uploaded for scoring (A4, T-027).

Layout: <session>/uploads/<upload_id>.csv with a server-generated 32-hex upload_id.
[ASSUMPTION] until A6 confirms where uploads live (open question Q4).
"""

from __future__ import annotations

import os
import re
import secrets
import tempfile

from app.core.errors import ValidationFailed
from app.core.session_store import SessionStore

UPLOADS_DIRNAME = "uploads"
UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def new_upload_id() -> str:
    return secrets.token_hex(16)


def save_new_leads(store: SessionStore, session_id: str, data: bytes) -> str:
    """Write the already-validated file atomically and return its upload_id."""
    store.load(session_id)
    upload_id = new_upload_id()
    path = store.resolve_in_session(session_id, UPLOADS_DIRNAME, f"{upload_id}.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return upload_id


def read_new_leads(store: SessionStore, session_id: str, upload_id: str) -> bytes:
    """Read a stored new-leads file. The ID is validated before it touches the filesystem."""
    if not isinstance(upload_id, str) or not UPLOAD_ID_RE.fullmatch(upload_id):
        raise ValidationFailed("The upload ID is not valid.")
    store.load(session_id)
    path = store.resolve_in_session(session_id, UPLOADS_DIRNAME, f"{upload_id}.csv")
    if not path.is_file():
        raise ValidationFailed("The new-leads file was not found. Upload it again.")
    return path.read_bytes()
