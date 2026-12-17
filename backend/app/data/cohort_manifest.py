"""Versioned session-level lock for the Full split shared by EDA and training."""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config.thresholds import Thresholds
from app.core.errors import AppError, SessionCorrupted, ValidationFailed
from app.core.logging import get_logger
from app.core.session_store import SessionStore, atomic_write_json
from app.data.split_artifacts import SplitArtifact, load_split_artifact, save_split_artifact
from app.data.split_prepared import prepare_split_with_provenance
from app.data.upload import parse_csv
from app.ml.storage import RUNS_DIRNAME
from app.schemas.experiment import DatasetFingerprint
from app.schemas.workflow import CohortManifestResponse, SessionConfigResponse

SCHEMA_VERSION = 1
ALGORITHM_VERSION = "cohort-lock-v1"
DEMO_DISCLOSURE_POLICY_VERSION = "demo-cell-count-v1"
DEMO_DISCLOSURE_MIN_CELL_COUNT = 5
_SESSION_LOCKS: dict[str, threading.RLock] = {}
_SESSION_LOCKS_GUARD = threading.Lock()
log = get_logger("cohort_manifest")


class CohortManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = SCHEMA_VERSION
    algorithm_version: Literal["cohort-lock-v1"] = ALGORITHM_VERSION
    revision: int = Field(ge=1, strict=True)
    session_id: str
    status: Literal["LOCKED", "TRAINING", "TRAINED", "FAILED"]
    seed: int = Field(ge=0, lt=2**32, strict=True)
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset: DatasetFingerprint
    split_run_id: str
    split_artifact_ref: str
    split_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split_algorithm_version: str
    disclosure_policy_version: str = DEMO_DISCLOSURE_POLICY_VERSION
    demo_min_cell_count: int = DEMO_DISCLOSURE_MIN_CELL_COUNT
    created_at: datetime
    selected_run_id: str | None = None

    def public(self) -> CohortManifestResponse:
        return CohortManifestResponse(
            schema_version=self.schema_version,
            algorithm_version=self.algorithm_version,
            revision=self.revision,
            session_id=self.session_id,
            status=self.status,
            seed=self.seed,
            dataset_sha256=self.dataset.sha256,
            dataset_rows=self.dataset.rows,
            dataset_columns=self.dataset.columns,
            split_artifact_ref=self.split_artifact_ref,
            split_sha256=self.split_sha256,
            split_algorithm_version=self.split_algorithm_version,
            disclosure_policy_version=self.disclosure_policy_version,
            demo_min_cell_count=self.demo_min_cell_count,
            charts_available=False,
            disclosure_status="suppressed_until_privacy_approval",
            created_at=self.created_at,
            selected_run_id=self.selected_run_id,
        )


@contextmanager
def cohort_session_lock(store: SessionStore, session_id: str) -> Iterator[None]:
    """Serialize config and cohort-manifest publication within this backend process."""
    directory = str(store.session_dir(session_id))
    with _SESSION_LOCKS_GUARD:
        lock = _SESSION_LOCKS.setdefault(directory, threading.RLock())
    with lock:
        yield


def _config_digest(config: SessionConfigResponse) -> str:
    payload = json.dumps(
        config.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _manifest_path(store: SessionStore, session_id: str, revision: int) -> Path:
    return store.resolve_in_session(session_id, "cohorts", "revisions", f"{revision:08d}.json")


def _read_manifest(value: object, *, session_id: str) -> CohortManifest:
    try:
        manifest = CohortManifest.model_validate(value)
    except ValidationError as exc:
        raise SessionCorrupted("The saved cohort manifest is damaged.") from exc
    if manifest.session_id != session_id:
        raise SessionCorrupted("The saved cohort manifest belongs to another session.")
    return manifest


def load_active_manifest(store: SessionStore, session_id: str) -> CohortManifest:
    metadata = store.load(session_id)
    if metadata.cohort_manifest is None:
        raise ValidationFailed("Lock a cohort before requesting EDA or starting training.")
    manifest = _read_manifest(metadata.cohort_manifest, session_id=session_id)
    path = _manifest_path(store, session_id, manifest.revision)
    try:
        saved = CohortManifest.model_validate_json(path.read_bytes())
    except (OSError, ValidationError, ValueError) as exc:
        raise SessionCorrupted("The saved cohort revision is missing or damaged.") from exc
    if (
        saved.model_copy(
            update={"status": manifest.status, "selected_run_id": manifest.selected_run_id}
        )
        != manifest
    ):
        raise SessionCorrupted("The active cohort manifest does not match its saved revision.")
    if metadata.cohort_revision != manifest.revision:
        raise SessionCorrupted("The active cohort revision is inconsistent.")
    return manifest


def load_locked_split(
    store: SessionStore,
    session_id: str,
    config: SessionConfigResponse,
    *,
    expected_revision: int | None = None,
) -> tuple[CohortManifest, SplitArtifact]:
    manifest = load_active_manifest(store, session_id)
    if expected_revision is not None and manifest.revision != expected_revision:
        raise ValidationFailed("The active cohort revision changed; lock it again before training.")
    metadata = store.load(session_id)
    if metadata.config is None:
        raise ValidationFailed("Session configuration must be saved before cohort locking.")
    if _config_digest(config) != manifest.config_sha256:
        raise ValidationFailed("The saved cohort no longer matches the session configuration.")
    saved_config_digest = _config_digest(SessionConfigResponse.model_validate(metadata.config))
    if saved_config_digest != manifest.config_sha256:
        raise ValidationFailed("The session configuration changed after the cohort was locked.")
    if manifest.split_artifact_ref != f"{RUNS_DIRNAME}/{manifest.split_run_id}/split.json":
        raise SessionCorrupted("The cohort manifest split reference is invalid.")
    split_path = store.resolve_in_session(
        session_id, RUNS_DIRNAME, manifest.split_run_id, "split.json"
    )
    try:
        split_digest = hashlib.sha256(split_path.read_bytes()).hexdigest()
    except OSError as exc:
        raise SessionCorrupted("The locked split artifact is missing.") from exc
    if split_digest != manifest.split_sha256:
        raise SessionCorrupted("The locked split artifact changed after publication.")
    artifact = load_split_artifact(store, session_id, manifest.split_run_id)
    data = store.dataset_path(session_id).read_bytes()
    if (
        artifact.dataset != manifest.dataset
        or artifact.seed != manifest.seed
        or artifact.algorithm_version != manifest.split_algorithm_version
        or artifact.calibration is None
        or artifact.selection is None
        or hashlib.sha256(data).hexdigest() != manifest.dataset.sha256
    ):
        raise ValidationFailed("The saved cohort split no longer matches its manifest.")
    return manifest, artifact


def lock_cohort(
    store: SessionStore,
    session_id: str,
    *,
    seed: int,
    thresholds: Thresholds,
) -> CohortManifest:
    with cohort_session_lock(store, session_id):
        metadata = store.load(session_id)
        if metadata.config is None:
            raise ValidationFailed("Session configuration must be saved before cohort locking.")
        if metadata.cohort_manifest is not None:
            active = load_active_manifest(store, session_id)
            if active.status == "TRAINING":
                raise ValidationFailed("The cohort is locked by an active training job.")
            if (
                active.status in {"LOCKED", "TRAINED", "FAILED"}
                and active.seed == seed
                and active.config_sha256
                == _config_digest(SessionConfigResponse.model_validate(metadata.config))
            ):
                config = SessionConfigResponse.model_validate(metadata.config)
                load_locked_split(store, session_id, config, expected_revision=active.revision)
                if active.status == "FAILED":
                    active = update_manifest_status(store, session_id, active.revision, "LOCKED")
                return active

        config = SessionConfigResponse.model_validate(metadata.config)
        raw = store.dataset_path(session_id).read_bytes()
        frame = parse_csv(raw)
        if not config.confirmed_features:
            raise ValidationFailed("At least one feature must be confirmed before cohort locking.")
        prepared, split_result = prepare_split_with_provenance(
            frame,
            target_column=config.target_column,
            positive_label=config.positive_label,
            confirmed_features=list(config.confirmed_features),
            seed=seed,
            group_column=config.group_column,
            time_column=config.time_column,
            full_level=True,
            thresholds=thresholds,
        )
        del prepared
        revision = metadata.cohort_revision + 1
        split_run_id = f"cohort_{secrets.token_hex(8)}"
        split_ref = save_split_artifact(store, session_id, split_run_id, split_result)
        split_path = store.resolve_in_session(session_id, RUNS_DIRNAME, split_run_id, "split.json")
        artifact = load_split_artifact(store, session_id, split_run_id)
        manifest = CohortManifest(
            revision=revision,
            session_id=session_id,
            status="LOCKED",
            seed=seed,
            config_sha256=_config_digest(config),
            dataset=artifact.dataset,
            split_run_id=split_run_id,
            split_artifact_ref=split_ref,
            split_sha256=hashlib.sha256(split_path.read_bytes()).hexdigest(),
            split_algorithm_version=artifact.algorithm_version,
            demo_min_cell_count=thresholds.eda_demo_min_cell_count,
            created_at=datetime.now(UTC),
        )
        atomic_write_json(
            _manifest_path(store, session_id, revision), manifest.model_dump(mode="json")
        )
        store.save_metadata(
            metadata.model_copy(
                update={
                    "cohort_revision": revision,
                    "cohort_manifest": manifest.model_dump(mode="json"),
                    "active_eda_cohort": None,
                }
            )
        )
        return manifest


def update_manifest_status(
    store: SessionStore,
    session_id: str,
    revision: int,
    status: Literal["LOCKED", "TRAINING", "TRAINED", "FAILED"],
    *,
    selected_run_id: str | None = None,
) -> CohortManifest:
    with cohort_session_lock(store, session_id):
        manifest = load_active_manifest(store, session_id)
        if manifest.revision != revision:
            raise ValidationFailed("The active cohort revision changed during training.")
        updated = manifest.model_copy(update={"status": status, "selected_run_id": selected_run_id})
        metadata = store.load(session_id)
        store.save_metadata(
            metadata.model_copy(update={"cohort_manifest": updated.model_dump(mode="json")})
        )
        return updated


def recover_interrupted_cohorts(store: SessionStore) -> int:
    """Make locks left TRAINING by a process restart retryable without changing their split."""
    recovered = 0
    for session_id in store.list_ids():
        try:
            manifest = load_active_manifest(store, session_id)
        except AppError as exc:
            if not isinstance(exc, ValidationFailed):
                log.warning("Could not inspect cohort state for session %s: %s", session_id, exc)
            continue
        if manifest.status == "TRAINING":
            update_manifest_status(store, session_id, manifest.revision, "FAILED")
            recovered += 1
    return recovered
