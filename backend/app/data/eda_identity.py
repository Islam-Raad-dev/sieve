"""Pure provisional EDA identity; does not authorize a cohort, disclosure or storage.

Existing computation/context/disclosure digests remain unchanged. Callers must verify
the source and cohort externally; an identity hash is not authentication or a lock.
"""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import Field, ValidationInfo, field_validator, model_validator

from app.data.eda_types import EdaColumns, EdaOptions, disclosure_policy_digest
from app.data.split_identity import (
    CohortIdentity,
    Sha256,
    Version,
    VersionedIdentity,
    _canonical_json,
    _plain,
)


class EDAAnalysisIdentity(VersionedIdentity):
    domain: Literal["sieve.eda-analysis-identity"] = "sieve.eda-analysis-identity"
    cohort_sha256: Sha256
    cohort_format_version: int = Field(default=1, ge=1, le=1)
    computation_version: Version
    columns: EdaColumns
    options: EdaOptions
    disclosure_policy_version: int | None = Field(default=None, ge=1, le=1)
    disclosure_policy_sha256: Sha256 | None = None

    @model_validator(mode="before")
    @classmethod
    def bind_disclosure(cls, value: object) -> Any:
        value = _plain(value)
        if type(value) is not dict or "options" not in value:
            return value
        options = EdaOptions.model_validate_json(_canonical_json(value["options"]), strict=True)
        expected = {
            "disclosure_policy_version": 1 if options.disclosure is not None else None,
            "disclosure_policy_sha256": disclosure_policy_digest(options.disclosure),
        }
        if any(key in value and value[key] != item for key, item in expected.items()):
            raise ValueError("EDA identity disclosure fields do not match its options.")
        return {**value, **expected}

    @field_validator("columns", "options", mode="before")
    @classmethod
    def strict_existing_inputs(cls, value: object, info: ValidationInfo) -> EdaColumns | EdaOptions:
        # Existing EDA models remain unchanged; revalidate their dumped fields strictly here.
        model = EdaColumns if info.field_name == "columns" else EdaOptions
        # Strict JSON permits ordered arrays for tuple fields, without scalar coercion.
        return model.model_validate_json(_canonical_json(value), strict=True)

    @classmethod
    def from_cohort(
        cls,
        cohort: CohortIdentity,
        columns: EdaColumns,
        options: EdaOptions,
        *,
        computation_version: str,
    ) -> Self:
        """Link a caller-verified cohort, rejecting inconsistent EDA target/split roles.

        Only structural consistency can be checked here; verified source authority must
        come from the saved reader/lifecycle, never from constructing these objects.
        """
        if not isinstance(cohort, CohortIdentity) or not isinstance(columns, EdaColumns):
            raise ValueError("EDA identity requires cohort and approved-column identity inputs.")
        if not isinstance(options, EdaOptions):
            raise ValueError("EDA identity requires explicit computation options.")
        cohort = CohortIdentity.model_validate(cohort)
        columns = EdaColumns.model_validate_json(_canonical_json(columns), strict=True)
        if (
            columns.target_column != cohort.target.target_column
            or columns.positive_label != cohort.target.positive_label
            or columns.negative_label != cohort.target.negative_label
            or columns.group_column != cohort.policy.group_column
            or columns.time_column != cohort.policy.time_column
        ):
            raise ValueError("EDA roles do not match the supplied cohort identity.")
        return cls(
            cohort_sha256=cohort.sha256,
            cohort_format_version=cohort.format_version,
            computation_version=computation_version,
            columns=columns,
            options=options,
        )
