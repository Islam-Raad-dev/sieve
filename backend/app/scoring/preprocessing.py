"""Validate the released T-015 fitted pipeline independently of artifact dispatch."""

from __future__ import annotations

import json

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from app.core.errors import SessionCorrupted
from app.data.preprocess import ModelPreprocessor, describe_fitted_preprocessor
from app.data.preprocess_metadata import PreprocessingMetadata
from app.data.preprocess_schema import PreprocessingConfig
from app.ml.contracts import RunMetadata
from app.schemas.experiment import ExperimentRecord

T015_PREPROCESSING_VERSION = "a2_t015-v1"


def validate_saved_a2_preprocessor(
    pipeline: ModelPreprocessor, metadata: RunMetadata, record: ExperimentRecord
) -> None:
    """Bind both persisted descriptions and the released JSON policy to the fitted pipeline."""
    fitted = validate_a2_preprocessor(pipeline, metadata)
    error = "The saved T-015 preprocessing contract does not match the fitted pipeline."
    try:
        config = dict(record.preprocessing_config)
        if config.pop("source", None) != "a2_t015":
            raise ValueError("Unexpected T-015 policy source.")
        policy = PreprocessingConfig.model_validate_json(json.dumps(config))
        descriptions = tuple(
            PreprocessingMetadata.model_validate_json(json.dumps(document.preprocessing_metadata))
            for document in (metadata, record)
        )
    except (TypeError, ValueError):
        raise SessionCorrupted(error) from None
    if (
        policy != pipeline.config_
        or any(description != fitted for description in descriptions)
        or metadata.output_representation != fitted.output_representation
        or tuple(metadata.categorical_indices) != fitted.categorical_indices
    ):
        raise SessionCorrupted(error)


def _dense_feature_sources(
    pipeline: ModelPreprocessor, policy: PreprocessingConfig
) -> tuple[str, ...]:
    numeric = policy.numeric_columns
    expected_components = (
        (pipeline.imputer_, SimpleImputer, len(numeric), "statistics_"),
        (
            pipeline.scaler_,
            StandardScaler,
            len(numeric) if policy.profile == "logistic_regression" else 0,
            "scale_",
        ),
        (pipeline.encoder_, OneHotEncoder, len(policy.categorical_columns), "categories_"),
    )
    for component, kind, width, learned_attribute in expected_components:
        if width:
            if type(component) is not kind:
                raise ValueError("Unexpected fitted preprocessing component.")
            check_is_fitted(component, ("n_features_in_", learned_attribute))
            if component.n_features_in_ != width:
                raise ValueError("Unexpected fitted preprocessing component width.")
        elif component is not None:
            raise ValueError("Unexpected preprocessing component for this profile.")

    if pipeline.encoder_ is None:
        return numeric
    vocabulary = tuple(tuple(values) for values in pipeline.encoder_.categories_)
    if vocabulary != pipeline.categories_:
        raise ValueError("The fitted encoder and diagnostics disagree on categories.")
    return numeric + tuple(
        name
        for name, categories in zip(policy.categorical_columns, vocabulary, strict=True)
        for _ in categories
    )


def validate_a2_preprocessor(
    pipeline: ModelPreprocessor, metadata: RunMetadata
) -> PreprocessingMetadata:
    """Reconcile the fitted T-015 policy and description with common run metadata."""
    error = "The fitted T-015 preprocessor does not match the saved run."
    if type(pipeline) is not ModelPreprocessor:
        raise SessionCorrupted(error)
    try:
        description = describe_fitted_preprocessor(pipeline)
        if type(pipeline.config_) is not PreprocessingConfig:
            raise ValueError("Unexpected fitted policy type.")
        policy = PreprocessingConfig.model_validate(pipeline.config_.model_dump())
        if (
            type(pipeline.config) is not PreprocessingConfig
            or pipeline.config != policy
            or pipeline.model_type != pipeline.model_type_
            or pipeline.model_type != policy.profile
            or description.profile != policy.profile
            or metadata.model_type != policy.profile
            or metadata.target != policy.target_column
            or metadata.seed != policy.seed
            or description.input_columns != policy.input_columns
            or policy.input_columns != tuple(metadata.input_columns)
            or pipeline.n_features_in_ != len(policy.input_columns)
            or not np.array_equal(pipeline.feature_names_in_, policy.input_columns)
            or dict(zip(description.input_columns, description.input_dtypes, strict=True))
            != metadata.input_dtypes
            or description.feature_names_out != tuple(metadata.feature_names_out)
            or description.feature_groups != metadata.feature_groups
            or len(pipeline.categories_) != len(policy.categorical_columns)
            or len(pipeline.category_families_) != len(policy.categorical_columns)
        ):
            raise ValueError("Inconsistent fitted preprocessing metadata.")

        if policy.profile == "tabpfn":
            indices = tuple(
                i
                for i, name in enumerate(policy.input_columns)
                if name in policy.categorical_columns
            )
            if (
                description.output_representation != "pandas_dataframe"
                or description.feature_names_out != policy.input_columns
                or description.categorical_indices != indices
                or tuple(description.feature_groups.values()) != policy.input_columns
                or any(
                    step is not None
                    for step in (pipeline.imputer_, pipeline.scaler_, pipeline.encoder_)
                )
            ):
                raise ValueError("Invalid native DataFrame contract.")
        elif (
            description.output_representation != "dense_float64"
            or description.categorical_indices
            or tuple(description.feature_groups.values())
            != _dense_feature_sources(pipeline, policy)
        ):
            raise ValueError("Invalid dense preprocessing contract.")
    except (AttributeError, TypeError, ValueError):
        raise SessionCorrupted(error) from None
    return description
