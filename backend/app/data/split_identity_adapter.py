"""Verified saved Full run -> identity, Train snapshot and existing EDA context.

This adapter reads existing artifacts only. It is not an active-cohort lock, manifest,
API service, training orchestration or authorization mechanism. Version tags are supplied
explicitly by the caller because current Full artifacts do not record them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from numbers import Real

import pandas as pd
from pydantic import TypeAdapter, ValidationError

from app.core.errors import ValidationFailed
from app.core.session_store import SessionStore
from app.data.eda_identity import EDAAnalysisIdentity
from app.data.eda_types import EdaColumns, EdaContext, EdaOptions, membership_digest
from app.data.split import fingerprint_dataframe
from app.data.split_artifacts import (
    SplitArtifactContent,
    _load_train_snapshot,
    _validate_dataset_bytes,
)
from app.data.split_identity import CohortIdentity, Version
from app.ml.contracts import label_matches
from app.schemas.workflow import SessionConfigRequest, SessionConfigResponse

_VERSION_ADAPTER = TypeAdapter(Version)


def _canonical_negative_label(value: object) -> str:
    """Use the observed class after label_matches has validated any caller spelling.

    Numeric cells use the same Decimal semantics as A3's matcher, without Decimal
    context rounding. Text is exact and booleans retain their separate label semantics.
    """
    if isinstance(value, Real) and not isinstance(value, bool):
        number = Decimal(str(value))
        if number.is_zero():
            return "0"
        label = format(number, "f")
        return label.rstrip("0").rstrip(".") if "." in label else label
    return str(value)


@dataclass(frozen=True)
class LoadedFullCohort:
    """One read-time Full snapshot; mutable Train data is bound by context fingerprint.

    Train rows include original columns, including PII. Only approved EdaColumns may be
    analyzed; neither this object nor its identity is automatically safe for cloud use.
    """

    identity: CohortIdentity
    train_rows: pd.DataFrame = field(repr=False, compare=False)
    context: EdaContext
    _approved_features: tuple[str, ...] = field(repr=False)
    _personal_data_columns: tuple[str, ...] = field(repr=False)

    def analysis_identity(
        self,
        columns: EdaColumns,
        options: EdaOptions,
        *,
        computation_version: str,
    ) -> EDAAnalysisIdentity:
        """Bind ordered EDA roles, independently of the approval list's incidental order."""
        try:
            result = EDAAnalysisIdentity.from_cohort(
                self.identity, columns, options, computation_version=computation_version
            )
        except (ValidationError, ValueError, TypeError):
            raise ValidationFailed("The Full EDA identity inputs are invalid.") from None
        roles = result.columns
        features = set((*roles.numeric_columns, *roles.categorical_columns))
        if (
            not features.issubset(self._approved_features)
            or features.intersection(self._personal_data_columns)
            or not set(self._personal_data_columns).issubset(roles.personal_data_columns)
        ):
            raise ValidationFailed(
                "EDA feature roles do not match the trusted feature/PII approval."
            )
        return result


def load_full_cohort(
    store: SessionStore,
    session_id: str,
    run_id: str,
    config: SessionConfigRequest,
    *,
    semantics_version: str,
    sufficiency_policy_version: str,
    negative_label: str | None = None,
    source_frame: pd.DataFrame | None = None,
) -> LoadedFullCohort:
    """Load a verified Full identity and its exact ordered Train copy without replay.

    config is an explicitly trusted caller input, not proof of a locked session. Match
    target/group/time and actual positive-class semantics against the saved artifact.
    Preserve the artifact's positive-label spelling. Canonicalize the observed negative
    class only after any explicit spelling matches it under existing label semantics.
    Both version tags are mandatory caller-owned metadata, never inferred/backfilled.
    """
    config, semantics_version, sufficiency_policy_version = _validated_inputs(
        session_id, config, semantics_version, sufficiency_policy_version, negative_label
    )
    artifact, train = _load_train_snapshot(store, session_id, run_id, source_frame=source_frame)
    return _bind_full_snapshot(
        store,
        session_id,
        run_id,
        config,
        artifact=artifact,
        train=train,
        semantics_version=semantics_version,
        sufficiency_policy_version=sufficiency_policy_version,
        negative_label=negative_label,
    )


def _validated_inputs(
    session_id: str,
    config: SessionConfigRequest,
    semantics_version: str,
    sufficiency_policy_version: str,
    negative_label: str | None,
) -> tuple[SessionConfigRequest, str, str]:
    if not isinstance(config, SessionConfigRequest):
        raise ValidationFailed("Full identity loading requires a trusted session configuration.")
    try:
        config = type(config).model_validate(config.model_dump(mode="python"), strict=True)
    except ValidationError:
        raise ValidationFailed("The trusted Full identity configuration is invalid.") from None
    if isinstance(config, SessionConfigResponse) and config.session_id != session_id:
        raise ValidationFailed("The Full identity configuration belongs to another session.")
    if not config.positive_label:
        raise ValidationFailed("Full identity loading requires resolved positive-label semantics.")
    try:
        semantics_version = _VERSION_ADAPTER.validate_python(semantics_version, strict=True)
        sufficiency_policy_version = _VERSION_ADAPTER.validate_python(
            sufficiency_policy_version, strict=True
        )
    except ValidationError:
        raise ValidationFailed(
            "Explicit semantic and sufficiency policy versions are required."
        ) from None
    if negative_label is not None and (type(negative_label) is not str or not negative_label):
        raise ValidationFailed("The negative label must be explicit text when supplied.")

    return config, semantics_version, sufficiency_policy_version


def _bind_full_snapshot(
    store: SessionStore,
    session_id: str,
    run_id: str | None,
    config: SessionConfigRequest,
    *,
    artifact: SplitArtifactContent,
    train: pd.DataFrame,
    semantics_version: str,
    sufficiency_policy_version: str,
    negative_label: str | None = None,
) -> LoadedFullCohort:
    """Bind an already verified Full/Train snapshot; never establish active authority.

    Callers must validate source bytes, the full frame and saved membership with the
    supported reader before this internal seam. None run_id means no saved-run claim;
    it does not authenticate a pre-training cohort or invent missing version metadata.
    """
    config, semantics_version, sufficiency_policy_version = _validated_inputs(
        session_id, config, semantics_version, sufficiency_policy_version, negative_label
    )
    if artifact.calibration is None or artifact.selection is None:
        raise ValidationFailed(
            "Full identity loading requires saved calibration and selection membership."
        )
    if (
        config.target_column != artifact.target_column
        or config.group_column != artifact.group_column
        or config.time_column != artifact.time_column
    ):
        raise ValidationFailed(
            "The trusted configuration does not match the saved Full split policy."
        )
    labels = train[artifact.target_column].dropna().unique().tolist()
    if any(
        label_matches(value, config.positive_label) != label_matches(value, artifact.positive_label)
        for value in labels
    ):
        raise ValidationFailed("The trusted positive label does not match the saved Full split.")
    negatives = [value for value in labels if not label_matches(value, artifact.positive_label)]
    if len(negatives) != 1:
        raise ValidationFailed("The saved Full target has ambiguous negative-label semantics.")
    resolved_negative = str(negatives[0]) if negative_label is None else negative_label
    if any(
        label_matches(value, resolved_negative) == label_matches(value, artifact.positive_label)
        for value in labels
    ):
        raise ValidationFailed(
            "The negative-label semantics do not match the verified Full target."
        )
    resolved_negative = _canonical_negative_label(negatives[0])

    try:
        identity = CohortIdentity(
            dataset={
                **artifact.dataset.model_dump(),
                "source_dataframe_sha256": artifact.source_dataframe_sha256,
            },
            target={
                "target_column": artifact.target_column,
                "positive_label": artifact.positive_label,
                "negative_label": resolved_negative,
                "semantics_version": semantics_version,
            },
            policy={
                "level": "full",
                "strategy": artifact.split_strategy,
                "algorithm_version": artifact.algorithm_version,
                "seed": artifact.seed,
                "ratios": artifact.requested_ratios,
                "group_column": artifact.group_column,
                "time_column": artifact.time_column,
                # These are fixed t016-v1 rules, established by the strict Full reader,
                # not inferred from counts or selected from current runtime defaults.
                "missing_target_policy": "exclude",
                "duplicate_policy": "reject_exact_cross_partition",
                "calibration_fraction_of_valid": 0.5,
                "sufficiency": {
                    "policy_version": sufficiency_policy_version,
                    "min_positive": artifact.full_level_thresholds["min_split_class_count"],
                    "min_negative": artifact.full_level_thresholds["min_split_class_count"],
                    "min_groups": artifact.full_level_thresholds["min_split_groups"]
                    if artifact.group_column is not None
                    else None,
                },
            },
            membership={
                name: tuple(getattr(artifact, name))
                for name in (
                    "train",
                    "valid",
                    "calibration",
                    "selection",
                    "test",
                    "excluded_positions",
                )
            },
        )
        context = EdaContext(
            session_id=session_id,
            cohort="train",
            dataset_sha256=artifact.dataset.sha256,
            analyzed_dataframe_sha256=fingerprint_dataframe(train),
            membership_sha256=membership_digest(identity.membership.train),
            source_rows=artifact.dataset.rows,
            original_positions=identity.membership.train,
            run_id=run_id,
            split_artifact_ref=f"runs/{run_id}/split.json" if run_id is not None else None,
        )
    except (ValidationError, ValueError, TypeError):
        raise ValidationFailed("The saved Full run cannot form a valid cohort identity.") from None
    _validate_dataset_bytes(artifact, store.dataset_path(session_id).read_bytes())
    return LoadedFullCohort(
        identity=identity,
        train_rows=train,
        context=context,
        _approved_features=tuple(config.confirmed_features),
        _personal_data_columns=tuple(config.personal_data_columns),
    )
