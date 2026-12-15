"""Provisional A2 identity primitives, not a cohort manifest or authority boundary.

Callers must first verify the source and saved split with the supported reader. These
types validate payload structure, not group/time values, class counts or authenticity.
No seed, sufficiency threshold or production lifecycle is selected here. See the T-017
identity handoff in PROJECT_CONTEXT.md before adopting this payload in A3/A6.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

from app.core.errors import ValidationFailed
from app.data.split import DEFAULT_RATIOS, SplitRatios


def _nonblank_version(value: object) -> str:
    """Reject missing version content without rewriting caller-owned version identifiers."""
    if type(value) is not str or not value.strip():
        raise ValueError("Identity versions must contain non-whitespace native text.")
    return value


Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Version = Annotated[str, Field(strict=True, min_length=1), BeforeValidator(_nonblank_version)]
Position = Annotated[int, Field(ge=0)]


def _plain(value: object, active: set[int] | None = None) -> Any:
    """Allow only explicit JSON scalars/containers; never stringify unknown objects."""
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is str:
        try:
            value.encode("utf-8")
        except UnicodeError:
            raise ValueError("Identity text must contain valid Unicode.") from None
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Identity numbers must be finite.")
        # Signed zero is one float value; retain the float/int/bool/text distinctions.
        return 0.0 if value == 0.0 else value
    if isinstance(value, BaseModel):
        if set(value.__dict__) - set(type(value).model_fields) or value.model_extra:
            raise ValueError("Identity models cannot contain undeclared fields.")
        active = set() if active is None else active
        if id(value) in active:
            raise ValueError("Identity containers cannot contain cycles.")
        active.add(id(value))
        try:
            # Inspect raw declared fields, so nested model_copy/construct bypasses cannot
            # discard undeclared values through Pydantic serialization before validation.
            fields = {
                name: item
                for name, item in value.__dict__.items()
                if name in type(value).model_fields
            }
            return _plain(fields, active)
        finally:
            active.remove(id(value))
    if type(value) not in (dict, list, tuple):
        raise ValueError("Identity input contains an unsupported value type.")
    active = set() if active is None else active
    if id(value) in active:
        raise ValueError("Identity containers cannot contain cycles.")
    active.add(id(value))
    try:
        if type(value) is dict:
            if any(type(key) is not str for key in value):
                raise ValueError("Identity object keys must be text.")
            return {_plain(key, active): _plain(item, active) for key, item in value.items()}
        items = [_plain(item, active) for item in value]
        return tuple(items) if type(value) is tuple else items
    finally:
        active.remove(id(value))


def _canonical_json(value: object) -> str:
    """sieve-python-json-v1: sorted keys, compact ASCII JSON, finite scalars, ordered arrays.

    This is an explicit Python JSON format, not a claim of RFC 8785 compatibility.
    Float signed zero is normalized. Unicode and numeric strings are not rewritten.
    """
    return json.dumps(
        _plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


class IdentityPayload(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False, revalidate_instances="always"
    )

    @model_validator(mode="before")
    @classmethod
    def supported_values(cls, value: object) -> Any:
        return _plain(value)


class VersionedIdentity(IdentityPayload):
    format_version: int = Field(default=1, ge=1, le=1)
    canonicalization: Literal["sieve-python-json-v1"] = "sieve-python-json-v1"
    hash_algorithm: Literal["sha256"] = "sha256"

    def _payload(self) -> dict[str, Any]:
        return self.model_dump(mode="python")

    def canonical_payload(self) -> dict[str, Any]:
        """Detached resolved payload; revalidate even model_copy/model_construct inputs."""
        checked = type(self).model_validate(_plain(self))
        return checked._payload()

    def canonical_json(self) -> str:
        return _canonical_json(self.canonical_payload())

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


class DatasetProvenance(IdentityPayload):
    sha256: Sha256
    source_dataframe_sha256: Sha256
    rows: int = Field(ge=1)
    columns: int = Field(ge=1)
    dataframe_fingerprint_version: Literal["sieve-frame-v1"] = "sieve-frame-v1"


class TargetSemantics(IdentityPayload):
    target_column: str = Field(min_length=1)
    positive_label: str = Field(min_length=1)
    negative_label: str = Field(min_length=1)
    semantics_version: Version

    @model_validator(mode="after")
    def distinct_labels(self) -> Self:
        if self.positive_label == self.negative_label:
            raise ValueError("Identity target labels must differ.")
        return self


class IdentityRatios(IdentityPayload):
    train: float = DEFAULT_RATIOS.train
    valid: float = DEFAULT_RATIOS.valid
    test: float = DEFAULT_RATIOS.test

    @model_validator(mode="after")
    def valid_ratios(self) -> Self:
        try:
            SplitRatios(self.train, self.valid, self.test)
        except ValidationFailed:
            raise ValueError("Identity ratios must be positive fractions summing to one.") from None
        return self


class SufficiencyRules(IdentityPayload):
    """Resolved validity rules, not an eligibility check or new project-wide defaults."""

    policy_version: Version
    min_positive: int = Field(ge=1)
    min_negative: int = Field(ge=1)
    min_groups: int | None = Field(default=None, ge=1)
    min_total_rows: int | None = Field(default=None, ge=1)
    min_total_positive: int | None = Field(default=None, ge=1)
    min_total_negative: int | None = Field(default=None, ge=1)


class ResolvedSplitPolicy(IdentityPayload):
    # "outer" describes the existing three-way split, NOT the unimplemented Basic level.
    level: Literal["outer", "full"]
    strategy: Literal["stratified", "group", "chronological"]
    algorithm_version: Version
    seed: int = Field(ge=0, lt=2**32)
    sufficiency: SufficiencyRules
    ratios: IdentityRatios = Field(default_factory=IdentityRatios)
    group_column: str | None = Field(default=None, min_length=1)
    time_column: str | None = Field(default=None, min_length=1)
    missing_target_policy: Literal["exclude"] = "exclude"
    duplicate_policy: Literal["reject_exact_cross_partition"] = "reject_exact_cross_partition"
    calibration_fraction_of_valid: float | None = Field(default=None, gt=0, lt=1)

    @model_validator(mode="before")
    @classmethod
    def resolve_inner_default(cls, value: object) -> Any:
        value = _plain(value)
        if type(value) is dict and value.get("level") == "full":
            value = {"calibration_fraction_of_valid": 0.5, **value}
        return value

    @model_validator(mode="after")
    def consistent_strategy(self) -> Self:
        expected = (
            "chronological"
            if self.time_column is not None
            else "group"
            if self.group_column is not None
            else "stratified"
        )
        if self.group_column is not None and self.time_column is not None:
            raise ValueError("Identity split policy cannot combine group and time columns.")
        if self.strategy != expected:
            raise ValueError("Identity strategy does not match group/time configuration.")
        if (self.strategy == "group") != (self.sufficiency.min_groups is not None):
            raise ValueError("A group minimum is required only for group splitting.")
        if (self.level == "full") != (self.calibration_fraction_of_valid is not None):
            raise ValueError("An inner split fraction is required only for Full membership.")
        return self


class PartitionMembership(IdentityPayload):
    train: tuple[Position, ...] = Field(min_length=1)
    valid: tuple[Position, ...] = Field(min_length=1)
    test: tuple[Position, ...] = Field(min_length=1)
    excluded_positions: tuple[Position, ...] = ()
    calibration: tuple[Position, ...] | None = Field(default=None, min_length=1)
    selection: tuple[Position, ...] | None = Field(default=None, min_length=1)

    @field_validator(
        "train", "valid", "test", "excluded_positions", "calibration", "selection", mode="before"
    )
    @classmethod
    def ordered_arrays(cls, value: object) -> object:
        # JSON arrays and saved-artifact lists become immutable tuples, without item coercion.
        return tuple(value) if type(value) is list else value

    @model_validator(mode="after")
    def disjoint_positions(self) -> Self:
        outer = (*self.train, *self.valid, *self.test, *self.excluded_positions)
        if len(outer) != len(set(outer)):
            raise ValueError("Identity outer membership must be disjoint and unique.")
        if (self.calibration is None) != (self.selection is None):
            raise ValueError("Identity inner memberships must be supplied together.")
        if self.calibration is not None and self.selection is not None:
            inner = (*self.calibration, *self.selection)
            if len(inner) != len(set(inner)) or set(inner) != set(self.valid):
                raise ValueError("Identity inner membership must partition outer validation.")
        return self


class CohortIdentity(VersionedIdentity):
    domain: Literal["sieve.cohort-identity"] = "sieve.cohort-identity"
    dataset: DatasetProvenance
    target: TargetSemantics
    policy: ResolvedSplitPolicy
    membership: PartitionMembership

    @model_validator(mode="after")
    def complete_membership(self) -> Self:
        members = (
            *self.membership.train,
            *self.membership.valid,
            *self.membership.test,
            *self.membership.excluded_positions,
        )
        if len(members) != self.dataset.rows or any(p >= self.dataset.rows for p in members):
            raise ValueError("Identity membership must cover the source positions exactly.")
        if (self.policy.level == "full") != (self.membership.calibration is not None):
            raise ValueError("Identity split level does not match saved inner membership.")
        if self.target.target_column in (self.policy.group_column, self.policy.time_column):
            raise ValueError("The target cannot be an identity group/time column.")
        return self
