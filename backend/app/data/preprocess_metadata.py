"""Fitted A2 preprocessing description, independent of A3's strict run schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator
from sklearn.utils.validation import check_is_fitted

from app.data.preprocess_schema import ModelProfile


class PreprocessingMetadata(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    format_version: Literal[1] = 1
    profile: ModelProfile
    input_columns: tuple[str, ...]
    input_dtypes: tuple[str, ...]
    feature_names_out: tuple[str, ...]
    feature_groups: dict[str, str]
    output_representation: Literal["dense_float64", "pandas_dataframe"]
    categorical_indices: tuple[int, ...]

    @model_validator(mode="after")
    def validate_lineage(self) -> PreprocessingMetadata:
        names = self.feature_names_out
        if (
            len(self.input_columns) != len(set(self.input_columns))
            or len(self.input_dtypes) != len(self.input_columns)
            or len(names) != len(set(names))
            or tuple(self.feature_groups) != names
            or set(self.feature_groups.values()) != set(self.input_columns)
            or len(self.categorical_indices) != len(set(self.categorical_indices))
            or any(i < 0 or i >= len(names) for i in self.categorical_indices)
        ):
            raise ValueError("Fitted preprocessing metadata has inconsistent output lineage.")
        return self


def describe_fitted_preprocessor(pipeline: Any) -> PreprocessingMetadata:
    """Return a fresh description; mutating its mapping cannot alter the fitted artifact."""
    check_is_fitted(pipeline, "description_")
    return PreprocessingMetadata.model_validate(pipeline.description_.model_dump())
