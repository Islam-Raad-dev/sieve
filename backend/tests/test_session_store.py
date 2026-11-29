from __future__ import annotations

import json
from datetime import timedelta

import pytest

from app.core.errors import InvalidSessionId, SessionCorrupted, SessionExpired, SessionNotFound
from app.core.session_store import (
    METADATA_FILE,
    SESSION_SCHEMA_VERSION,
    atomic_write_bytes,
    validate_session_id,
)


def test_create_and_load_roundtrip(store, fixture_bytes):
    data = fixture_bytes("clean_leads.csv")
    meta = store.create(data)
    loaded = store.load(meta.session_id)
    assert loaded.schema_version == SESSION_SCHEMA_VERSION
    assert loaded.dataset_bytes == len(data)
    assert store.dataset_path(meta.session_id).read_bytes() == data


def test_session_ids_are_random_hex(store):
    a, b = store.create(b"x\n1\n"), store.create(b"x\n1\n")
    assert a.session_id != b.session_id
    validate_session_id(a.session_id)


@pytest.mark.parametrize(
    "bad",
    [
        "../x",
        "..",
        "x",
        "",
        "ABCDEF" * 6,
        "0" * 31,
        "0" * 33,
        "../" + "0" * 32,
        "0" * 31 + "/",
        "..\\" + "0" * 29,
    ],
)
def test_invalid_session_ids_rejected(store, bad):
    with pytest.raises(InvalidSessionId):
        store.load(bad)


def test_resolve_in_session_blocks_traversal(store):
    meta = store.create(b"a\n1\n")
    with pytest.raises(InvalidSessionId):
        store.resolve_in_session(meta.session_id, "..", "..", "etc", "passwd")
    inside = store.resolve_in_session(meta.session_id, "jobs", "x.json")
    assert inside.is_relative_to(store.root)


def test_missing_session_is_not_found(store):
    with pytest.raises(SessionNotFound):
        store.load("0" * 32)


def test_corrupted_metadata_is_reported_not_rebuilt(store):
    meta = store.create(b"a\n1\n")
    path = store.resolve_in_session(meta.session_id, METADATA_FILE)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(SessionCorrupted):
        store.load(meta.session_id)
    assert path.read_text(encoding="utf-8") == "{not json"  # untouched


def test_wrong_schema_version_is_corrupted(store):
    meta = store.create(b"a\n1\n")
    path = store.resolve_in_session(meta.session_id, METADATA_FILE)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["schema_version"] = 999
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SessionCorrupted):
        store.load(meta.session_id)


def test_missing_dataset_is_corrupted(store):
    meta = store.create(b"a\n1\n")
    store.resolve_in_session(meta.session_id, "dataset.csv").unlink()
    with pytest.raises(SessionCorrupted):
        store.load(meta.session_id)


def test_expired_session(store):
    meta = store.create(b"a\n1\n")
    store.save_metadata(meta.model_copy(update={"expires_at": meta.created_at - timedelta(1)}))
    with pytest.raises(SessionExpired):
        store.load(meta.session_id)
    assert store.load(meta.session_id, allow_expired=True)


def test_cleanup_expired_deletes_only_expired_sessions(store):
    expired = store.create(b"expired\n1\n")
    active = store.create(b"active\n1\n")
    expired = expired.model_copy(update={"expires_at": expired.created_at - timedelta(1)})
    store.save_metadata(expired)

    assert store.cleanup_expired() == 1
    with pytest.raises(SessionNotFound):
        store.load(expired.session_id)
    assert store.load(active.session_id).session_id == active.session_id


def test_delete_removes_everything(store):
    meta = store.create(b"a\n1\n")
    store.delete(meta.session_id)
    with pytest.raises(SessionNotFound):
        store.load(meta.session_id)
    with pytest.raises(SessionNotFound):
        store.delete(meta.session_id)


def test_atomic_write_leaves_no_temp_files(tmp_path):
    target = tmp_path / "f.json"
    atomic_write_bytes(target, b"one")
    atomic_write_bytes(target, b"two")
    assert target.read_bytes() == b"two"
    assert [p.name for p in tmp_path.iterdir()] == ["f.json"]
