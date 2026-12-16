"""Background job manager.

Long work (training, SHAP, large scoring) runs as a job in a background thread.
Each job record is stored atomically at `<session>/jobs/<job_id>.json`.

Lifecycle: QUEUED -> RUNNING -> SUCCEEDED | FAILED.
On backend start, `mark_interrupted()` turns every QUEUED/RUNNING record into INTERRUPTED.
Interrupted jobs are never resumed silently; the user must start them again.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.errors import (
    AppError,
    HeavyJobInProgress,
    InvalidJobId,
    JobNotFound,
    SessionCorrupted,
)
from app.core.logging import get_logger
from app.core.session_store import SessionStore, atomic_write_json, now_utc

JOB_SCHEMA_VERSION = 1
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
log = get_logger("jobs")
_HEAVY_OPERATION_LOCK = threading.Lock()


class JobStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"


ACTIVE_STATUSES = {JobStatus.QUEUED, JobStatus.RUNNING}


class JobError(BaseModel):
    code: str
    message: str


class JobRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = JOB_SCHEMA_VERSION
    job_id: str
    session_id: str
    kind: str
    status: JobStatus
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    message: str = ""
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: JobError | None = None
    result: dict[str, Any] | None = None


ProgressFn = Callable[[float, str], None]
JobFn = Callable[[dict[str, Any], ProgressFn], dict[str, Any] | None]


def demo_noop_job(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
    """Reference job: does nothing useful, used by tests and as a template."""
    progress(0.5, "Halfway")
    return {"echo": params.get("echo")}


class JobManager:
    def __init__(self, store: SessionStore) -> None:
        self.store = store
        self._kinds: dict[str, JobFn] = {"demo_noop": demo_noop_job}
        self._heavy_kinds: set[str] = set()
        self._active_heavy: dict[tuple[str, str, str], str] = {}
        self._lock = threading.RLock()
        self._threads: dict[str, threading.Thread] = {}

    def register_kind(self, kind: str, fn: JobFn, *, heavy: bool = False) -> None:
        self._kinds[kind] = fn
        if heavy:
            self._heavy_kinds.add(kind)
        else:
            self._heavy_kinds.discard(kind)

    @contextmanager
    def heavy_operation(self) -> Iterator[None]:
        """Serialize direct heavy work with registered heavy jobs in this process."""
        with _HEAVY_OPERATION_LOCK:
            yield

    # --- persistence -----------------------------------------------------------------
    def _path(self, session_id: str, job_id: str):
        if not JOB_ID_RE.fullmatch(job_id or ""):
            raise InvalidJobId()
        return self.store.resolve_in_session(session_id, "jobs", f"{job_id}.json")

    def _save(self, record: JobRecord) -> None:
        with self._lock:
            atomic_write_json(
                self._path(record.session_id, record.job_id), record.model_dump(mode="json")
            )

    def get(self, session_id: str, job_id: str) -> JobRecord:
        self.store.load(session_id)
        path = self._path(session_id, job_id)
        if not path.is_file():
            raise JobNotFound()
        try:
            return JobRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise SessionCorrupted("This job record is damaged.") from exc

    # --- execution -------------------------------------------------------------------
    def submit(self, session_id: str, kind: str, params: dict[str, Any] | None = None) -> JobRecord:
        if kind not in self._kinds:
            raise ValueError(f"Unknown job kind: {kind}")
        self.store.load(session_id)
        normalized_params = dict(params or {})
        heavy_key: tuple[str, str, str] | None = None
        if kind in self._heavy_kinds:
            try:
                canonical_params = json.dumps(
                    normalized_params,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("Job parameters must be JSON-serializable.") from exc
            heavy_key = (session_id, kind, canonical_params)
        record = JobRecord(
            job_id=secrets.token_hex(16),
            session_id=session_id,
            kind=kind,
            status=JobStatus.QUEUED,
            created_at=now_utc(),
        )
        with self._lock:
            if heavy_key is not None:
                active_job_id = self._active_heavy.get(heavy_key)
                if active_job_id is not None:
                    raise HeavyJobInProgress()
            self._save(record)
            if heavy_key is not None:
                self._active_heavy[heavy_key] = record.job_id
            thread = threading.Thread(
                target=self._run,
                args=(record, normalized_params),
                daemon=True,
                name=f"job-{record.job_id[:8]}",
            )
            self._threads[record.job_id] = thread
        thread.start()
        return record

    def wait(self, job_id: str, timeout: float | None = None) -> None:
        """Test helper: block until a job thread finishes."""
        thread = self._threads.get(job_id)
        if thread:
            thread.join(timeout)

    def _run(self, record: JobRecord, params: dict[str, Any]) -> None:
        try:
            if record.kind in self._heavy_kinds:
                with self.heavy_operation():
                    self._execute(record, params)
                return
            self._execute(record, params)
        finally:
            if record.kind in self._heavy_kinds:
                canonical_params = json.dumps(
                    params,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                heavy_key = (record.session_id, record.kind, canonical_params)
                with self._lock:
                    if self._active_heavy.get(heavy_key) == record.job_id:
                        del self._active_heavy[heavy_key]

    def _execute(self, record: JobRecord, params: dict[str, Any]) -> None:
        fn = self._kinds[record.kind]
        record = record.model_copy(update={"status": JobStatus.RUNNING, "started_at": now_utc()})
        self._save(record)

        def progress(value: float, message: str = "") -> None:
            nonlocal record
            record = record.model_copy(
                update={"progress": max(0.0, min(1.0, value)), "message": message}
            )
            self._save(record)

        try:
            result = fn(params, progress)
            record = record.model_copy(
                update={
                    "status": JobStatus.SUCCEEDED,
                    "progress": 1.0,
                    "finished_at": now_utc(),
                    "result": result,
                }
            )
        except AppError as exc:
            record = record.model_copy(
                update={
                    "status": JobStatus.FAILED,
                    "finished_at": now_utc(),
                    "error": JobError(code=exc.code, message=exc.message),
                }
            )
        except Exception:  # noqa: BLE001 - a job must never crash the server
            log.exception("Job %s (%s) failed", record.job_id, record.kind)
            record = record.model_copy(
                update={
                    "status": JobStatus.FAILED,
                    "finished_at": now_utc(),
                    "error": JobError(code="JOB_FAILED", message="The job failed unexpectedly."),
                }
            )
        self._save(record)

    # --- startup recovery ------------------------------------------------------------
    def mark_interrupted(self) -> int:
        """Mark QUEUED/RUNNING jobs from a previous process as INTERRUPTED. Returns the count."""
        count = 0
        for session_id in self.store.list_ids():
            jobs_dir = self.store.resolve_in_session(session_id, "jobs")
            if not jobs_dir.is_dir():
                continue
            for path in jobs_dir.glob("*.json"):
                try:
                    record = JobRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))
                except (json.JSONDecodeError, ValidationError):
                    log.warning("Skipping damaged job record in session %s", session_id)
                    continue
                if record.status in ACTIVE_STATUSES:
                    record = record.model_copy(
                        update={
                            "status": JobStatus.INTERRUPTED,
                            "finished_at": now_utc(),
                            "message": "Interrupted by a backend restart. Start it again.",
                        }
                    )
                    self._save(record)
                    count += 1
        return count
