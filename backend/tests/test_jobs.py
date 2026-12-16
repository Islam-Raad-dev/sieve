from __future__ import annotations

import secrets
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.config.thresholds import get_thresholds
from app.core.errors import HeavyJobInProgress, InvalidJobId, JobNotFound
from app.core.jobs import JobManager, JobRecord, JobStatus
from app.core.session_store import atomic_write_json, now_utc
from app.ml.train import TRAIN_JOB_KIND, register_train_job
from app.schemas.workflow import EdaReport
from app.tools.builtin import build_registry
from app.tools.registry import ToolContext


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


def test_heavy_jobs_run_one_at_a_time(store, jobs):
    session = store.create(b"a\n1\n")
    first_entered = threading.Event()
    second_entered = threading.Event()
    release_first = threading.Event()
    active = 0
    peak_active = 0
    active_lock = threading.Lock()

    def heavy_job(params, progress):
        nonlocal active, peak_active
        with active_lock:
            active += 1
            peak_active = max(peak_active, active)
        if params["first"]:
            first_entered.set()
            assert release_first.wait(timeout=5)
        else:
            second_entered.set()
        with active_lock:
            active -= 1
        return None

    jobs.register_kind("heavy", heavy_job, heavy=True)
    first = jobs.submit(session.session_id, "heavy", {"first": True})
    assert first_entered.wait(timeout=5)
    second = jobs.submit(session.session_id, "heavy", {"first": False})

    try:
        assert not second_entered.wait(timeout=0.1)
    finally:
        release_first.set()

    jobs.wait(first.job_id, timeout=5)
    jobs.wait(second.job_id, timeout=5)
    assert jobs.get(session.session_id, first.job_id).status == JobStatus.SUCCEEDED
    assert jobs.get(session.session_id, second.job_id).status == JobStatus.SUCCEEDED
    assert peak_active == 1


def test_direct_heavy_operation_serializes_with_heavy_jobs(store, jobs):
    session = store.create(b"a\n1\n")
    job_entered = threading.Event()
    other_jobs = JobManager(store)

    def heavy_job(params, progress):
        job_entered.set()
        return None

    other_jobs.register_kind("heavy", heavy_job, heavy=True)
    with jobs.heavy_operation():
        record = other_jobs.submit(session.session_id, "heavy")
        assert not job_entered.wait(timeout=0.1)

    other_jobs.wait(record.job_id, timeout=5)
    assert job_entered.is_set()
    assert other_jobs.get(session.session_id, record.job_id).status == JobStatus.SUCCEEDED


def test_training_job_waits_for_direct_heavy_operation(store, jobs):
    session = store.create(b"a\n1\n")
    register_train_job(jobs, store)

    with jobs.heavy_operation():
        record = jobs.submit(session.session_id, TRAIN_JOB_KIND)
        jobs.wait(record.job_id, timeout=0.1)
        assert jobs.get(session.session_id, record.job_id).status == JobStatus.QUEUED

    jobs.wait(record.job_id, timeout=5)
    assert jobs.get(session.session_id, record.job_id).status == JobStatus.FAILED


def test_eda_tool_serializes_with_heavy_jobs(store, jobs, settings, monkeypatch):
    session = store.create(b"a\n1\n")
    eda_entered = threading.Event()
    release_eda = threading.Event()
    job_entered = threading.Event()

    def blocked_eda(store, session_id):
        eda_entered.set()
        assert release_eda.wait(timeout=5)
        return EdaReport(session_id=session_id, charts=[], insights=[])

    def heavy_job(params, progress):
        job_entered.set()
        return None

    monkeypatch.setattr("app.tools.builtin.run_eda", blocked_eda)
    jobs.register_kind("heavy", heavy_job, heavy=True)
    registry = build_registry()
    context = ToolContext(store, jobs, get_thresholds(), settings)
    with ThreadPoolExecutor(max_workers=1) as executor:
        eda_future = executor.submit(
            registry.dispatch, "run_eda", {"session_id": session.session_id}, context
        )
        assert eda_entered.wait(timeout=5)
        record = jobs.submit(session.session_id, "heavy")
        try:
            assert not job_entered.wait(timeout=0.1)
        finally:
            release_eda.set()
        assert eda_future.result(timeout=5).session_id == session.session_id

    jobs.wait(record.job_id, timeout=5)
    assert job_entered.is_set()
    assert jobs.get(session.session_id, record.job_id).status == JobStatus.SUCCEEDED


def test_duplicate_heavy_submission_is_rejected(store, jobs):
    session = store.create(b"a\n1\n")

    def heavy_job(params, progress):
        progress(0.5)
        import time

        time.sleep(0.2)
        return None

    jobs.register_kind("heavy", heavy_job, heavy=True)
    first = jobs.submit(session.session_id, "heavy", {"seed": 42})

    with pytest.raises(HeavyJobInProgress):
        jobs.submit(session.session_id, "heavy", {"seed": 42})

    jobs.wait(first.job_id, timeout=5)
    replacement = jobs.submit(session.session_id, "heavy", {"seed": 42})
    jobs.wait(replacement.job_id, timeout=5)
    assert jobs.get(session.session_id, replacement.job_id).status == JobStatus.SUCCEEDED


def test_concurrent_duplicate_heavy_submissions_reserve_only_one_job(store, jobs):
    session = store.create(b"a\n1\n")
    started = threading.Event()
    release = threading.Event()
    barrier = threading.Barrier(8)

    def heavy_job(params, progress):
        started.set()
        assert release.wait(timeout=5)
        return None

    jobs.register_kind("heavy", heavy_job, heavy=True)

    def submit():
        barrier.wait(timeout=5)
        try:
            return jobs.submit(session.session_id, "heavy", {"seed": 42})
        except HeavyJobInProgress:
            return None

    try:
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(lambda _: submit(), range(8)))
        accepted = [record for record in results if record is not None]
        assert len(accepted) == 1
        assert started.wait(timeout=5)
        assert sum(result is None for result in results) == 7
    finally:
        release.set()

    jobs.wait(accepted[0].job_id, timeout=5)
    assert jobs.get(session.session_id, accepted[0].job_id).status == JobStatus.SUCCEEDED
