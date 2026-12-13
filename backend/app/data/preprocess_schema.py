"""A2-owned immutable preprocessing policy; not a session or API schema (T-015)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelProfile = Literal["logistic_regression", "random_forest", "xgboost", "tabpfn"]


class ExcludedFeature(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    name: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class PreprocessingConfig(BaseModel):
    """Resolved policy, containing no learned vocabulary or holdout-derived statistics.

    Tuples keep nested configuration immutable. The caller supplies the approved feature
    roles and A1 decisions; this module neither reruns detectors nor overrides warnings.
    Optional resource budgets have no invented defaults: upload size is not a matrix limit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    format_version: Literal[1] = 1
    profile: ModelProfile
    input_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...] = ()
    categorical_columns: tuple[str, ...] = ()
    target_column: str = Field(min_length=1)
    group_column: str | None = None
    time_column: str | None = None
    personal_data_columns: tuple[str, ...] = ()
    excluded_columns: tuple[ExcludedFeature, ...] = ()
    acknowledged_warnings: tuple[str, ...] = ()
    numeric_conversion: Literal["strict", "parse_strings"] = "strict"
    categorical_conversion: Literal["strict", "typed"] = "strict"
    missing_category_policy: Literal["separate"] = "separate"
    unknown_category_policy: Literal["profile_default", "error"] = "profile_default"
    empty_numeric_fill_value: float = 0.0
    seed: int = Field(default=42, ge=0, lt=2**32)
    max_dense_bytes: int | None = Field(default=None, ge=1)
    max_output_features: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_features(self) -> PreprocessingConfig:
        import math

        roles = self.numeric_columns + self.categorical_columns
        names = self.input_columns
        if (
            not names
            or any(not name for name in (*names, *roles))
            or len(names) != len(set(names))
            or len(roles) != len(set(roles))
            or set(names) != set(roles)
        ):
            raise ValueError("Required features must be unique and have exactly one feature role.")
        excluded = [item.name for item in self.excluded_columns]
        if len(excluded) != len(set(excluded)):
            raise ValueError("Excluded feature names must be unique.")
        prohibited = {
            self.target_column,
            self.group_column,
            self.time_column,
            *self.personal_data_columns,
            *excluded,
        }
        if set(names) & prohibited:
            raise ValueError(
                "Approved features contain a target, split, personal or excluded column."
            )
        if not math.isfinite(self.empty_numeric_fill_value):
            raise ValueError("The empty numeric fallback must be finite.")
        return self


class PreprocessingDiagnostic(BaseModel):
    """Per-call summaries only: never contain category or numeric cell values."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    code: Literal["EXTRA_COLUMN", "UNSEEN_CATEGORY"]
    severity: Literal["INFO", "WARNING"]
    column: str
    count: int = Field(ge=0)
