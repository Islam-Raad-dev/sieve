"""Provisional A2 snapshot verification; no manifest, locking, discovery or writes.

The lifecycle owner supplies the authentic current reference at every operation and
holds/rechecks its state lock around use/publication. Equality here is consistency,
not proof that a caller-supplied revision is currently active. No session fields or
public schemas are added. Sources remain inside the existing session store.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.core.errors import SessionCorrupted, ValidationFailed
from app.core.session_store import SessionStore, validate_session_id
from app.data.split_artifacts import (
    SplitArtifactContent,
    _validate_against_dataset,
    _validate_against_frame,
    _validate_dataset_bytes,
)
from app.data.split_identity import Sha256
from app.data.split_identity_adapter import LoadedFullCohort, _bind_full_snapshot, _validated_inputs
from app.data.split_prepared import _prepared_from_membership
from app.ml.contracts import PreparedSplit
from app.schemas.workflow import SessionConfigRequest


class FullSnapshotReference(BaseModel):
    """Provisional local reference v1, supplied by the trusted lifecycle owner.

    Revision is deliberately outside CohortIdentity. This is not a storage manifest
    or an approved API response. Counter allocation/invalidation belongs to A6.
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    session_id: str
    revision: int = Field(ge=1, le=2**53 - 1)
    identity_sha256: Sha256

    @field_validator("session_id")
    @classmethod
    def check_session(cls, value: str) -> str:
        validate_session_id(value)
        return value


def _reference(value: FullSnapshotReference) -> FullSnapshotReference:
    if not isinstance(value, FullSnapshotReference):
        raise ValidationFailed("An explicit current cohort reference is required.")
    try:
        return FullSnapshotReference.model_validate(value.model_dump(), strict=True)
    except ValidationError:
        raise ValidationFailed("The supplied cohort reference is invalid.") from None


def _source_bytes(store: SessionStore, session_id: str) -> bytes:
    store.load(session_id)
    try:
        return store.dataset_path(session_id).read_bytes()
    except OSError:
        raise SessionCorrupted("The source dataset is missing or damaged.") from None


@dataclass(frozen=True)
class FullSnapshot:
    """Defensive read-time source/content snapshot, never active-cohort authority."""

    reference: FullSnapshotReference
    _content: bytes = field(repr=False)
    _frame: pd.DataFrame = field(repr=False, compare=False)
    _store: SessionStore = field(repr=False, compare=False)
    _semantics_version: str = field(repr=False)
    _sufficiency_policy_version: str = field(repr=False)
    _negative_label: str | None = field(repr=False)

    def _checked(
        self, current_reference: FullSnapshotReference
    ) -> tuple[SplitArtifactContent, pd.DataFrame]:
        current = _reference(current_reference)
        if current != self.reference:
            raise ValidationFailed("The cohort session, revision or identity changed. Reload it.")
        content = SplitArtifactContent.model_validate_json(self._content)
        _validate_dataset_bytes(content, _source_bytes(self._store, current.session_id))
        # Copy before validating: selection/materialization uses exactly this snapshot.
        return content, _validate_against_frame(content, self._frame.copy(deep=True))

    def _loaded(
        self, config: SessionConfigRequest, content: SplitArtifactContent, frame: pd.DataFrame
    ) -> LoadedFullCohort:
        loaded = _bind_full_snapshot(
            self._store,
            self.reference.session_id,
            None,
            config,
            artifact=content,
            train=frame.iloc[content.train].copy(),
            semantics_version=self._semantics_version,
            sufficiency_policy_version=self._sufficiency_policy_version,
            negative_label=self._negative_label,
        )
        if loaded.identity.sha256 != self.reference.identity_sha256:
            raise ValidationFailed("The cohort identity does not match its verified snapshot.")
        return loaded

    def recover(
        self, config: SessionConfigRequest, *, current_reference: FullSnapshotReference
    ) -> LoadedFullCohort:
        content, frame = self._checked(current_reference)
        return self._loaded(config, content, frame)

    def split_result(
        self, config: SessionConfigRequest, *, current_reference: FullSnapshotReference
    ) -> dict:
        """Detached source-bound result for A3's existing per-run saver.

        A3 supplies its real run ID to save_split_artifact; this method allocates no
        run, writes nothing and does not authorize publication of a stale revision.
        """
        content, frame = self._checked(current_reference)
        self._loaded(config, content, frame)
        result = content.model_dump(mode="python", exclude={"dataset"})
        _validate_dataset_bytes(content, _source_bytes(self._store, self.reference.session_id))
        return result

    def prepared(
        self, config: SessionConfigRequest, *, current_reference: FullSnapshotReference
    ) -> PreparedSplit:
        config, _, _ = _validated_inputs(
            self.reference.session_id,
            config,
            self._semantics_version,
            self._sufficiency_policy_version,
            self._negative_label,
        )
        content, frame = self._checked(current_reference)
        self._loaded(config, content, frame)
        excluded = {
            config.target_column,
            config.group_column,
            config.time_column,
            *config.personal_data_columns,
        }
        if excluded.intersection(config.confirmed_features):
            raise ValidationFailed("Approved features overlap target, split or personal columns.")
        prepared, _ = _prepared_from_membership(
            frame,
            content.model_dump(mode="python", exclude={"dataset"}),
            features=list(dict.fromkeys(config.confirmed_features)),
            positive_label=config.positive_label,
        )
        _validate_dataset_bytes(content, _source_bytes(self._store, self.reference.session_id))
        return prepared


def verify_full_snapshot(
    store: SessionStore,
    session_id: str,
    content: SplitArtifactContent,
    config: SessionConfigRequest,
    *,
    reference: FullSnapshotReference,
    semantics_version: str,
    sufficiency_policy_version: str,
    negative_label: str | None = None,
    source_frame: pd.DataFrame | None = None,
) -> FullSnapshot:
    """Verify existing content against session bytes and an owner-provided expected ID.

    No membership is created. Content has no fabricated run ID or persisted path.
    The owner must obtain authentic content/reference, maintain revision authority and
    revalidate after this returns; callers can otherwise self-attest consistent inputs.
    """
    reference = _reference(reference)
    if reference.session_id != session_id:
        raise ValidationFailed("The cohort reference belongs to another session.")
    config, semantics_version, sufficiency_policy_version = _validated_inputs(
        session_id, config, semantics_version, sufficiency_policy_version, negative_label
    )
    if type(content) is not SplitArtifactContent:
        raise ValidationFailed("Explicit run-independent Full split content is required.")
    try:
        content = SplitArtifactContent.model_validate(content.model_dump(), strict=True)
    except ValidationError:
        raise ValidationFailed("The supplied Full split content is invalid.") from None
    if content.calibration is None or content.selection is None:
        raise ValidationFailed("The cohort requires both saved inner memberships.")
    if source_frame is not None and not isinstance(source_frame, pd.DataFrame):
        raise ValidationFailed("The source snapshot must be a dataframe.")
    snapshot = source_frame.copy(deep=True) if source_frame is not None else None
    store.load(session_id)
    frame = _validate_against_dataset(content, _source_bytes(store, session_id))
    if snapshot is not None:
        frame = _validate_against_frame(content, snapshot)
    loaded = _bind_full_snapshot(
        store,
        session_id,
        None,
        config,
        artifact=content,
        train=frame.iloc[content.train].copy(),
        semantics_version=semantics_version,
        sufficiency_policy_version=sufficiency_policy_version,
        negative_label=negative_label,
    )
    if loaded.identity.sha256 != reference.identity_sha256:
        raise ValidationFailed("The expected cohort identity does not match saved membership.")
    return FullSnapshot(
        reference,
        content.model_dump_json().encode(),
        frame,
        store,
        semantics_version,
        sufficiency_policy_version,
        negative_label,
    )
