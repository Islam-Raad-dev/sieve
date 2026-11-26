from __future__ import annotations

import secrets

import pytest

from app.core.errors import InvalidJobId, JobNotFound
from app.core.jobs import JobRecord, JobStatus
from app.core.session_store import atomic_write_json, now_utc


def test_demo_job_succeeds_and_is_persisted(store, jobs):
    session = store.create(b"a\n1\n")
    record = jobs.submit(session.session_id, "demo_noop", {"echo": "hi"})
    jobs.wait(record.job_id, timeout=5)
    done = jobs.get(session.session_id, record.job_id)
    assert done.status == JobStatus.SUCCEEDED
    assert done.progress == 1.0
    assert done.result == {"echo": "hi"}
    assert done.finished_at is not None


def test_failing_job_is_marked_failed_with_safe_message(store, jobs):
    def boom(params, progress):
        raise RuntimeError("secret internal detail")

    jobs.register_kind("boom", boom)
    session = store.create(b"a\n1\n")
    record = jobs.submit(session.session_id, "boom")
    jobs.wait(record.job_id, timeout=5)
    failed = jobs.get(session.session_id, record.job_id)
    assert failed.status == JobStatus.FAILED
    assert failed.error and failed.error.code == "JOB_FAILED"
    assert "secret" not in failed.error.message


def test_running_jobs_marked_interrupted_on_restart(store, jobs):
    session = store.create(b"a\n1\n")
    for status in (JobStatus.RUNNING, JobStatus.QUEUED, JobStatus.SUCCEEDED):
        rec = JobRecord(
            job_id=secrets.token_hex(16),
            session_id=session.session_id,
            kind="demo_noop",
            status=status,
            created_at=now_utc(),
        )
        path = store.resolve_in_session(session.session_id, "jobs", f"{rec.job_id}.json")
        atomic_write_json(path, rec.model_dump(mode="json"))

    assert jobs.mark_interrupted() == 2
    statuses = sorted(
        JobRecord.model_validate_json(p.read_text()).status
        for p in store.resolve_in_session(session.session_id, "jobs").glob("*.json")
    )
    assert statuses == sorted([JobStatus.INTERRUPTED, JobStatus.INTERRUPTED, JobStatus.SUCCEEDED])


def test_job_id_validation(store, jobs):
    session = store.create(b"a\n1\n")
    with pytest.raises(InvalidJobId):
        jobs.get(session.session_id, "../../x")
    with pytest.raises(JobNotFound):
        jobs.get(session.session_id, "0" * 32)
