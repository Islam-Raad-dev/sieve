"""Model-specific, source-feature-preserving preprocessing (A2, T-015).

Integration contract (production adoption is NOT implemented here):
* A3 resolves PreprocessingConfig from approved features/A1 decisions, builds one fresh
  bundle per model, and calls fit_transform ONLY on PreparedSplit.X_train. Calibration,
  selection, test and inference use transform, never fit. The factory cannot prove which
  cohort a caller supplies; the orchestrator must preserve T-016's saved memberships.
* Replace A3's layout-specific extract_feature_metadata with describe_fitted_preprocessor.
  Save the fitted bundle.pipeline unchanged as pipeline.joblib and record bundle.config in
  ExperimentRecord.preprocessing_config. Keep model.joblib, run IDs and shared schemas.
  The current three-argument PreprocessorBuilder needs an A3-owned adapter or call update.
  Require config.input_columns to match PreparedSplit.input_columns exactly and keep
  recorded roles/exclusions consistent. Do not change approved features between models.
* A4 must add version-aware validation for this wrapper, retain historical pipeline/class
  import paths, and consume the saved feature order/groups rather than inspecting blocks.
  transform_with_diagnostics returns INFO extra-column and WARNING unseen-category counts;
  sklearn transform returns only the matrix, without mutable per-request diagnostic state.
* LR/RF/XGB output dense float64; TabPFN outputs an ordered DataFrame with categorical
  dtypes declared to the pinned 10.3.0 API. No external TabPFN imputation, scaling, OHE,
  weights, date/text expansion or model construction. A3 resource/model gates stay in A3.
* A4 owns calibrated scoring and model-specific explainers, and must recover the full
  saved outer validation cohort for SHAP. Never replay saved splits. PR #25's Full
  partitions must be adopted separately after merge; this module never splits rows.


TabPFN fit-mode verification (pending A3/A4 integration):
A4's benchmark used the existing preprocessing pipeline; it does not establish behavior
or performance after final T-015 adoption. A2 preprocessing preserves its DataFrame,
categorical dtypes, feature order and training-derived vocabulary through joblib reload.
It does not accept/select a TabPFN fit_mode, construct a model, or manage model caches;
fit_with_cache and fit_preprocessors remain A3/A4 model-execution decisions.
After final adoption, A3/A4 must rebenchmark BOTH modes using the final preprocessing:
* Validate real TabPFN v2 output equivalence.
* Measure warm and cold inference latency.
* Verify SHAP correctness and additivity.
* Measure peak process memory and serialized artifact size.
* Verify fresh-process OFFLINE model-and-pipeline reload without refitting.
* Agree resource limits and concurrent-job policy before production enablement.
Weight-free A2 preprocessing reload tests do not verify full-model offline recovery,
fit-mode equivalence, performance, SHAP, or model-cache behavior.

Frozen config is a policy, not a fitted transformer. It does not turn A1 warnings into
blockers or rerun leakage/PII detectors. No columns or records are silently removed.
Existing project config has no general dense-matrix budget. Optional explicit caller
budgets are supported; max_upload_mb/high-cardinality warnings are not repurposed as caps.
The configured dense-output byte estimate bounds only the final float64 matrix; it does
not guarantee bounded peak process memory. Encoder workspaces, model/cache state and
concurrent jobs require separate measurement and an agreed operational resource policy.
The teammate-approved model-specific representations deliberately differ; common approved
source features and partitions remain the comparison contract. T-015 stays IN_PROGRESS
until A3/A4 production adoption and exact-pinned integration verification are complete.
"""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from app.core.errors import ValidationFailed
from app.data.preprocess_metadata import PreprocessingMetadata, describe_fitted_preprocessor
from app.data.preprocess_schema import (
    ModelProfile,
    PreprocessingConfig,
    PreprocessingDiagnostic,
)

if TYPE_CHECKING:
    from app.ml.contracts import PreprocessorBundle

__all__ = ["build_preprocessor", "describe_fitted_preprocessor", "ModelPreprocessor"]

_MISSING = '["null"]'


def _category_token(value: Any, column: str) -> tuple[str, str | None]:
    """Support Python str/bool/int/float and NumPy string/bool/integer/floating scalars.

    None, pandas NA/NaT and supported floating NaNs are missing. Fraction, Decimal,
    complex, temporal and other object scalars are unsupported; never stringify them.
    JSON type tags distinguish literal strings from nulls, booleans and numbers.
    """
    message = f"Column '{column}' contains an unsupported categorical value or infinity."
    if value is None or value is pd.NA or value is pd.NaT:
        return _MISSING, None
    try:
        if type(value) is str or isinstance(value, np.str_):
            return json.dumps(["str", str(value)], ensure_ascii=True, separators=(",", ":")), "str"
        if type(value) is bool or isinstance(value, np.bool_):
            return json.dumps(["bool", bool(value)], separators=(",", ":")), "bool"
        if not isinstance(value, (np.datetime64, np.timedelta64)) and (
            type(value) in (int, float) or isinstance(value, (np.integer, np.floating))
        ):
            number = Decimal(str(value))
            if number.is_nan():
                return _MISSING, None
            if number.is_finite():
                # Do not use Decimal.normalize(): its context can round large integer IDs.
                canonical = format(number, "f")
                if "." in canonical:
                    canonical = canonical.rstrip("0").rstrip(".")
                if canonical == "-0":
                    canonical = "0"
                return json.dumps(["number", canonical], separators=(",", ":")), "number"
    except (InvalidOperation, TypeError, ValueError, OverflowError):
        raise ValidationFailed(message) from None
    raise ValidationFailed(message)


class ModelPreprocessor(TransformerMixin, BaseEstimator):
    """Fresh sklearn-compatible transformer. Refitting a fitted instance is rejected.

    All learned state is committed after successful fit. Transforms are read-only with
    respect to fitted state and source data, allowing independent concurrent diagnostics.
    """

    def __init__(self, model_type: ModelProfile, config: PreprocessingConfig):
        self.model_type = model_type
        self.config = config

    def _input(
        self, X: Any, *, output_width: int
    ) -> tuple[pd.DataFrame, tuple[PreprocessingDiagnostic, ...]]:
        if not isinstance(X, pd.DataFrame):
            raise ValidationFailed("Preprocessing requires a DataFrame with named feature columns.")
        if not X.columns.is_unique or any(not isinstance(c, str) for c in X.columns):
            raise ValidationFailed("Input feature columns must have unique string names.")
        missing = [name for name in self.config.input_columns if name not in X.columns]
        if missing:
            raise ValidationFailed("Required feature columns are missing: " + ", ".join(missing))
        # Known output size is checked before copying or normalizing any source columns.
        self._budget(len(X), output_width)
        diagnostics = tuple(
            PreprocessingDiagnostic(code="EXTRA_COLUMN", severity="INFO", column=name, count=len(X))
            for name in X.columns
            if name not in self.config.input_columns
        )
        try:
            frame = X.loc[:, list(self.config.input_columns)].copy()
        except MemoryError:
            raise ValidationFailed(
                "Insufficient memory to validate preprocessing inputs."
            ) from None
        return frame, diagnostics

    def _numeric(self, frame: pd.DataFrame) -> np.ndarray:
        columns = []
        for name in self.config.numeric_columns:
            series = frame[name]
            if (
                pd.api.types.is_bool_dtype(series.dtype)
                or pd.api.types.is_complex_dtype(series.dtype)
                or pd.api.types.is_datetime64_any_dtype(series.dtype)
                or pd.api.types.is_timedelta64_dtype(series.dtype)
            ):
                raise ValidationFailed(f"Column '{name}' has an incompatible numeric dtype.")
            if (
                self.config.numeric_conversion == "strict"
                and not pd.api.types.is_numeric_dtype(series.dtype)
                and series.notna().any()
            ):
                raise ValidationFailed(f"Column '{name}' must have a numeric dtype.")
            if series.map(
                lambda value: isinstance(value, (bool, np.bool_, complex, np.complexfloating))
            ).any():
                raise ValidationFailed(f"Column '{name}' has an incompatible numeric value.")
            try:
                converted = pd.to_numeric(series, errors="coerce")
                # Check the result before a float cast can discard an imaginary component.
                if (
                    not pd.api.types.is_numeric_dtype(converted.dtype)
                    or pd.api.types.is_complex_dtype(converted.dtype)
                    or pd.api.types.is_bool_dtype(converted.dtype)
                    or (converted.isna() & series.notna()).any()
                ):
                    raise ValidationFailed(f"Column '{name}' contains invalid real numeric values.")
                values = converted.to_numpy(dtype=np.float64, na_value=np.nan)
            except (TypeError, ValueError, OverflowError):
                raise ValidationFailed(
                    f"Column '{name}' contains invalid numeric values."
                ) from None
            if (converted.isna() & series.notna()).any() or np.isinf(values).any():
                raise ValidationFailed(
                    f"Column '{name}' contains invalid numeric values or infinity."
                )
            columns.append(values)
        return np.column_stack(columns) if columns else np.empty((len(frame), 0))

    def _categorical(
        self, frame: pd.DataFrame, expected: tuple[str | None, ...] | None = None
    ) -> tuple[np.ndarray, tuple[str | None, ...]]:
        columns, families = [], []
        for index, name in enumerate(self.config.categorical_columns):
            tokens, observed = [], set()
            for value in frame[name]:
                token, family = _category_token(value, name)
                tokens.append(token)
                if family is not None:
                    observed.add(family)
            if self.config.categorical_conversion == "strict" and (
                len(observed) > 1
                or (
                    expected is not None
                    and expected[index] is not None
                    and observed - {expected[index]}
                )
            ):
                raise ValidationFailed(
                    f"Column '{name}' has ambiguous or incompatible category types."
                )
            columns.append(np.asarray(tokens, dtype=object))
            families.append(next(iter(observed)) if len(observed) == 1 else None)
        matrix = np.column_stack(columns) if columns else np.empty((len(frame), 0), dtype=object)
        return matrix, tuple(families)

    def _budget(self, rows: int, width: int) -> None:
        if self.config.max_output_features is not None and width > self.config.max_output_features:
            raise ValidationFailed("Preprocessing output exceeds the configured feature budget.")
        if self.model_type != "tabpfn":
            size = rows * width * np.dtype(np.float64).itemsize
            if self.config.max_dense_bytes is not None and size > self.config.max_dense_bytes:
                raise ValidationFailed(
                    "Dense preprocessing output exceeds the configured byte budget."
                )

    def fit(self, X: Any, y: Any = None) -> ModelPreprocessor:
        if hasattr(self, "description_"):
            raise ValidationFailed(
                "This preprocessor is already fitted; build a fresh training bundle."
            )
        _validate_config(self.model_type, self.config)
        frame, diagnostics = self._input(X, output_width=len(self.config.input_columns))
        if not len(frame):
            raise ValidationFailed("Training features must contain at least one row.")
        try:
            numeric = self._numeric(frame)
            categorical, families = self._categorical(frame)
            vocabulary = tuple(
                tuple(sorted(set(categorical[:, i]) | {_MISSING}))
                for i in range(categorical.shape[1])
            )
            if self.model_type != "tabpfn":
                # Estimate from learned counts before fitting an encoder or expanding names.
                # Metadata below still derives and validates the actual fitted output width.
                planned_width = len(self.config.numeric_columns) + sum(map(len, vocabulary))
                self._budget(len(frame), planned_width)
            if self.model_type == "tabpfn":
                names = self.config.input_columns
                sources = names
                categorical_indices = tuple(
                    i for i, name in enumerate(names) if name in self.config.categorical_columns
                )
                imputer = scaler = encoder = None
            else:
                imputer = scaler = encoder = None
                sources = list(self.config.numeric_columns)
                if vocabulary:
                    encoder = OneHotEncoder(
                        categories=[list(values) for values in vocabulary],
                        handle_unknown="ignore",
                        sparse_output=False,
                        dtype=np.float64,
                    ).fit(categorical)
                    # Derive actual fitted output width from the public encoder API.
                    cat_width = len(encoder.get_feature_names_out())
                    for column, values in zip(
                        self.config.categorical_columns, encoder.categories_, strict=True
                    ):
                        sources.extend([column] * len(values))
                    if cat_width != len(sources) - len(self.config.numeric_columns):
                        raise ValidationFailed("Fitted categorical output lineage is inconsistent.")
                names = tuple(f"f{i:06d}" for i in range(len(sources)))
                categorical_indices = ()
                self._budget(len(frame), len(names))
                if numeric.shape[1]:
                    empty = np.isnan(numeric).all(axis=0)
                    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(
                        numeric
                    )
                    imputer.statistics_[empty] = self.config.empty_numeric_fill_value
                    if not np.isfinite(imputer.statistics_).all():
                        raise ValidationFailed(
                            "Training numeric imputation produced non-finite values."
                        )
                    if self.model_type == "logistic_regression":
                        scaler = StandardScaler().fit(imputer.transform(numeric))
                        if any(
                            not np.isfinite(values).all()
                            for values in (scaler.mean_, scaler.var_, scaler.scale_)
                        ):
                            raise ValidationFailed(
                                "Training numeric scaling produced non-finite values."
                            )
            self._budget(len(frame), len(names))
            description = PreprocessingMetadata(
                profile=self.model_type,
                input_columns=self.config.input_columns,
                input_dtypes=tuple(str(frame[name].dtype) for name in self.config.input_columns),
                feature_names_out=tuple(names),
                feature_groups=dict(zip(names, sources, strict=True)),
                output_representation=(
                    "pandas_dataframe" if self.model_type == "tabpfn" else "dense_float64"
                ),
                categorical_indices=categorical_indices,
            )
        except MemoryError:
            raise ValidationFailed(
                "Insufficient memory to fit preprocessing; no features removed."
            ) from None
        self.config_ = self.config
        self.model_type_ = self.model_type
        self.imputer_ = imputer
        self.scaler_ = scaler
        self.encoder_ = encoder
        self.categories_ = vocabulary
        self.category_families_ = families
        self.n_features_in_ = len(self.config.input_columns)
        self.feature_names_in_ = np.asarray(self.config.input_columns, dtype=object)
        self.fit_diagnostics_ = diagnostics
        self.description_ = description
        return self

    def transform_with_diagnostics(
        self, X: Any
    ) -> tuple[np.ndarray | pd.DataFrame, tuple[PreprocessingDiagnostic, ...]]:
        check_is_fitted(self, "description_")
        if self.config != self.config_ or self.model_type != self.model_type_:
            raise ValidationFailed("Fitted preprocessing parameters changed; build a fresh bundle.")
        width = len(self.description_.feature_names_out)
        frame, initial = self._input(X, output_width=width)
        diagnostics = list(initial)
        try:
            numeric = self._numeric(frame)
            categorical, _ = self._categorical(frame, self.category_families_)
            for i, name in enumerate(self.config.categorical_columns):
                unseen = ~np.isin(categorical[:, i], self.categories_[i])
                count = int(unseen.sum())
                if count:
                    if self.config.unknown_category_policy == "error":
                        raise ValidationFailed(f"Column '{name}' contains unseen categories.")
                    diagnostics.append(
                        PreprocessingDiagnostic(
                            code="UNSEEN_CATEGORY", severity="WARNING", column=name, count=count
                        )
                    )
            if self.model_type == "tabpfn":
                output = pd.DataFrame(index=frame.index)
                for i, name in enumerate(self.config.numeric_columns):
                    output[name] = numeric[:, i]
                for i, name in enumerate(self.config.categorical_columns):
                    vocabulary = set(self.categories_[i])
                    values = [
                        value if value != _MISSING and value in vocabulary else np.nan
                        for value in categorical[:, i]
                    ]
                    output[name] = pd.Categorical(values, categories=self.categories_[i])
                return output.loc[:, list(self.config.input_columns)], tuple(diagnostics)
            # Preallocate final output rather than concatenate several dense OHE matrices.
            output = np.empty((len(frame), width), dtype=np.float64)
            n_numeric = len(self.config.numeric_columns)
            if len(frame):
                if n_numeric:
                    values = self.imputer_.transform(numeric)
                    values = self.scaler_.transform(values) if self.scaler_ is not None else values
                    bad = ~np.isfinite(values).all(axis=0)
                    if bad.any():
                        columns = ", ".join(
                            name
                            for name, invalid in zip(self.config.numeric_columns, bad, strict=True)
                            if invalid
                        )
                        raise ValidationFailed(
                            "Numeric preprocessing produced non-finite values in: " + columns
                        )
                    output[:, :n_numeric] = values
                if self.encoder_ is not None:
                    output[:, n_numeric:] = self.encoder_.transform(categorical)
            return output, tuple(diagnostics)
        except MemoryError:
            raise ValidationFailed(
                "Insufficient memory for dense preprocessing; no features removed."
            ) from None

    def transform(self, X: Any) -> np.ndarray | pd.DataFrame:
        return self.transform_with_diagnostics(X)[0]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, "description_")
        if input_features is not None and tuple(input_features) != self.config.input_columns:
            raise ValidationFailed("Input feature order does not match the fitted preprocessor.")
        return np.asarray(self.description_.feature_names_out, dtype=object)


def _validate_config(model_type: str, config: PreprocessingConfig) -> None:
    if not isinstance(config, PreprocessingConfig) or model_type != config.profile:
        raise ValidationFailed("Use a validated preprocessing config matching the model profile.")
    try:
        # model_copy(update=...) and model_construct bypass Pydantic validation.
        PreprocessingConfig.model_validate(config.model_dump())
    except ValidationError:
        raise ValidationFailed("The preprocessing configuration is invalid.") from None


def build_preprocessor(model_type: ModelProfile, config: PreprocessingConfig) -> PreprocessorBundle:
    """Return a fresh unfitted existing PreprocessorBundle without a module import cycle."""
    _validate_config(model_type, config)
    # Import only when called, after A3's contracts have been defined. No A3 module is
    # imported when A2 preprocessing is imported, so A3 can safely import the factory.
    from app.ml.contracts import PreprocessorBundle

    return PreprocessorBundle(
        pipeline=ModelPreprocessor(model_type, config),
        config={"source": "a2_t015", **config.model_dump(mode="json")},
        numeric_columns=list(config.numeric_columns),
        categorical_columns=list(config.categorical_columns),
    )
