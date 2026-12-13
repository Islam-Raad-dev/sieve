"""Internal A2 EDA contracts; these do not alter the public workflow schemas.

All operational bounds and disclosure minimums are supplied by the caller. There is
no implicit privacy threshold or default memory budget. A caller is responsible for
obtaining the authoritative training membership; this module never creates membership.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from app.core.session_store import validate_session_id
from app.ml.storage import validate_run_id

Scalar = str | int | float | bool | None


def membership_digest(positions: tuple[int, ...]) -> str:
    """Digest ordered original positions, not DataFrame index labels."""
    return hashlib.sha256(json.dumps(positions, separators=(",", ":")).encode()).hexdigest()


class EdaModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class EdaContext(EdaModel):
    """Caller attestation, bound to an exact analyzed frame and ordered membership.

    The core can verify these digests, dimensions and bounds, but cannot prove that a
    supplied frame is a subset of an unavailable source. A3/A6 must verify the source
    dataset and saved artifact before constructing this context. No paths are read here.
    Original positions remain internal and are never part of an analysis response.
    """

    session_id: str
    cohort: Literal["train"]
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    analyzed_dataframe_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    membership_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_rows: int = Field(ge=1, strict=True)
    original_positions: tuple[StrictInt, ...] = Field(exclude=True)
    run_id: str | None = None
    split_artifact_ref: str | None = None

    @model_validator(mode="after")
    def check_membership(self) -> Self:
        validate_session_id(self.session_id)
        if not self.original_positions or any(
            type(p) is not int or not 0 <= p < self.source_rows for p in self.original_positions
        ):
            raise ValueError("Original training positions are invalid.")
        if len(set(self.original_positions)) != len(self.original_positions):
            raise ValueError("Original training positions must be unique.")
        if membership_digest(self.original_positions) != self.membership_sha256:
            raise ValueError("The training membership digest does not match.")
        if (self.run_id is None) != (self.split_artifact_ref is None):
            raise ValueError("Run identity and split artifact reference must be supplied together.")
        if self.run_id is not None:
            validate_run_id(self.run_id)
            if self.split_artifact_ref != f"runs/{self.run_id}/split.json":
                raise ValueError("The split artifact reference does not match the run.")
        return self


class EdaColumns(EdaModel):
    """Explicit approved roles; no dtype inference, PII detection or feature selection.

    Numeric/categorical columns must already be approved for aggregated EDA, including
    a privacy review. Personal, split and otherwise excluded columns cannot be features.
    Target labels are never included in the returned aggregates; outcomes use 0 and 1.
    """

    target_column: str = Field(min_length=1)
    positive_label: str = Field(min_length=1)
    negative_label: str = Field(min_length=1)
    numeric_columns: tuple[str, ...] = ()
    categorical_columns: tuple[str, ...] = ()
    personal_data_columns: tuple[str, ...] = ()
    excluded_columns: tuple[str, ...] = ()
    group_column: str | None = None
    time_column: str | None = None

    @model_validator(mode="after")
    def check_roles(self) -> Self:
        numeric, categorical = set(self.numeric_columns), set(self.categorical_columns)
        if len(numeric) != len(self.numeric_columns) or len(categorical) != len(
            self.categorical_columns
        ):
            raise ValueError("Approved feature roles must be unique.")
        excluded = {
            self.target_column,
            *self.personal_data_columns,
            *self.excluded_columns,
            self.group_column,
            self.time_column,
        }
        if numeric & categorical or (numeric | categorical) & excluded:
            raise ValueError("Approved feature roles overlap excluded roles.")
        if self.positive_label == self.negative_label:
            raise ValueError("The two target labels must differ.")
        if any(not name for name in numeric | categorical):
            raise ValueError("Approved features must have nonempty names.")
        return self


class DisclosurePolicy(EdaModel):
    """Explicit caller-approved minimum, not a project-wide privacy guarantee.

    Whole-table suppression prevents subtraction within the supplied tables. It does
    not provide differential privacy or protect arbitrary repeated/cohort-differencing
    queries. The production owner must constrain cohort selection and approve the policy.
    """

    min_cell_count: int = Field(ge=2, strict=True)


def disclosure_policy_digest(policy: DisclosurePolicy | None) -> str | None:
    """Canonical disclosure identity only; authenticates neither cohort nor dataset."""
    if policy is None:
        return None
    payload = {"policy_version": 1, **policy.model_dump(mode="json")}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class EdaPresentationOptions(EdaModel):
    """Rendering-only limits; changing these cannot authorize disclosure."""

    max_charts: int = Field(ge=1, strict=True)
    max_output_bytes: int = Field(ge=1, strict=True)


class EdaOptions(EdaModel):
    """Required caller-selected work/output limits; estimates do not bound peak RSS."""

    histogram_bins: int = Field(ge=1, strict=True)
    top_categories: int = Field(ge=1, strict=True)
    max_rows: int = Field(ge=1, strict=True)
    max_features: int = Field(ge=1, strict=True)
    max_input_cells: int = Field(ge=1, strict=True)
    max_categories: int = Field(ge=1, strict=True)
    max_correlation_pairs: int = Field(ge=0, strict=True)
    max_charts: int = Field(ge=1, strict=True)
    max_output_bytes: int = Field(ge=1, strict=True)
    max_label_chars: int = Field(ge=16, strict=True)
    disclosure: DisclosurePolicy | None = None

    @model_validator(mode="after")
    def check_limits(self) -> Self:
        if self.top_categories > self.max_categories:
            raise ValueError("Displayed categories exceed the category-work limit.")
        if self.histogram_bins > self.max_input_cells:
            raise ValueError("Histogram bins exceed the configured work limit.")
        return self


class EdaTable(EdaModel):
    """JSON-safe aggregates only. Withheld/unavailable tables contain no rows or details."""

    id: str
    kind: Literal[
        "target",
        "missingness",
        "missing_per_row",
        "numeric_distribution",
        "categorical_distribution",
        "outliers",
        "conversion_by_feature",
        "correlation",
    ]
    status: Literal["ok", "suppressed", "unavailable"]
    feature_ids: tuple[str, ...] = ()
    reason: str | None = None
    rows: tuple[dict[str, Scalar], ...] = ()
    details: dict[str, Scalar] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_withheld(self) -> Self:
        if self.status != "ok" and (self.rows or self.details or self.reason is None):
            raise ValueError("Withheld analyses require a reason and cannot disclose cells.")
        return self


class EdaAnalysis(EdaModel):
    """Internal result; not a replacement for the shared EdaReport response."""

    schema_version: Literal[1] = 1
    disclosure_policy_sha256: str | None = Field(pattern=r"^[0-9a-f]{64}$")
    provenance: dict[str, str | int | None]
    shape: dict[str, int]
    role_counts: dict[str, int]
    features: dict[str, str]
    conversion_rate: float | None
    target_distribution: dict[str, int] | None
    tables: tuple[EdaTable, ...]
    insights: tuple[str, ...]
