"""Compatibility checks for the self-contained TabPFN v2 artifacts written by A3."""

from pathlib import PureWindowsPath
from typing import Any

import numpy as np
from sklearn.utils.validation import check_is_fitted

from app.core.errors import SessionCorrupted
from app.ml.contracts import DEFAULT_TABPFN_FIT_MODE, RunMetadata, effective_tabpfn_fit_mode
from app.ml.tabpfn_support import (
    TABPFN_DEFAULT_CHECKPOINT,
    TABPFN_LICENSE_NOTE,
    TABPFN_MODEL_VERSION,
    check_tabpfn_limits,
    tabpfn_limits_metadata,
)
from app.schemas.experiment import ExperimentRecord

TABPFN_DEVICE_UNAVAILABLE = (
    "This saved TabPFN model requires an unavailable device. Retrain on this machine."
)


def validate_tabpfn_record(metadata: RunMetadata, record: ExperimentRecord) -> str:
    params = record.hyperparameters
    mode = effective_tabpfn_fit_mode(metadata)
    saved_mode = params.get("fit_mode")
    if (
        mode != DEFAULT_TABPFN_FIT_MODE
        or ("fit_mode" in params and saved_mode != mode)
        or (
            metadata.preprocessing_version is not None
            and (metadata.fit_mode != mode or saved_mode != mode)
        )
    ):
        raise SessionCorrupted("This saved TabPFN model has an unsupported fit mode.")
    device = params.get("device")
    if device not in ("cpu", "cuda", "mps"):
        raise SessionCorrupted("This saved TabPFN model has invalid device metadata.")
    expected_limits = tabpfn_limits_metadata(device=device)
    if (
        record.model_limits != expected_limits
        or any(
            type(record.model_limits[key]) is not type(value)
            for key, value in expected_limits.items()
        )
        or record.model_license != TABPFN_LICENSE_NOTE
        or params.get("checkpoint") != TABPFN_DEFAULT_CHECKPOINT
        or params.get("model_version") != TABPFN_MODEL_VERSION
        or params.get("ignore_pretraining_limits") is not False
        or type(params.get("random_state")) is not int
        or params.get("random_state") != record.seed
    ):
        raise SessionCorrupted(
            "This saved TabPFN model has incompatible checkpoint or limits metadata."
        )

    counts = record.split_class_balance.get("train", {})
    if (
        counts.keys() != {"0", "1"}
        or any(type(count) is not int or count < 1 for count in counts.values())
        or check_tabpfn_limits(
            n_train_rows=sum(counts.values()),
            n_features=max(len(metadata.input_columns), len(metadata.feature_names_out)),
            n_classes=2,
            device=device,
        )
    ):
        raise SessionCorrupted("This saved TabPFN training context exceeds the supported limits.")
    return device


def require_tabpfn_device(device: str) -> None:
    """Check the runtime before unpickling any tensors saved on that device."""
    try:
        import torch
        from tabpfn import TabPFNClassifier  # noqa: F401 - probe the full import

        unavailable = (device == "cuda" and not torch.cuda.is_available()) or (
            device == "mps" and not torch.backends.mps.is_available()
        )
    except Exception:  # noqa: BLE001 - binary/runtime import failures vary by platform
        raise SessionCorrupted("The TabPFN runtime is unavailable on this machine.") from None
    if unavailable:
        raise SessionCorrupted(TABPFN_DEVICE_UNAVAILABLE)


def validate_fitted_tabpfn(model: Any, metadata: RunMetadata, record: ExperimentRecord) -> None:
    from tabpfn import TabPFNClassifier
    from tabpfn.architectures.tabpfn_v2 import TabPFNV2, TabPFNV2Config
    from tabpfn.inference import InferenceEngineCachePreprocessing
    from torch import cuda
    from torch import device as TorchDevice

    if type(model) is not TabPFNClassifier:
        raise SessionCorrupted("This fitted model does not match the saved TabPFN run.")
    check_is_fitted(
        model,
        (
            "executor_",
            "models_",
            "configs_",
            "n_features_in_",
            "n_train_samples_",
            "classes_",
            "n_classes_",
            "devices_",
        ),
    )
    classes = np.asarray(model.classes_)
    if (
        model.n_classes_ != 2
        or classes.dtype.kind not in "iu"
        or not np.array_equal(classes, metadata.classes)
    ):
        raise SessionCorrupted("This fitted TabPFN model has an unexpected class contract.")
    width = len(metadata.feature_names_out)
    rows = sum(record.split_class_balance["train"].values())
    if metadata.output_representation == "pandas_dataframe":
        names_match = np.array_equal(model.feature_names_in_, metadata.feature_names_out)
        categories_match = (
            list(model.categorical_features_indices_ or []) == metadata.categorical_indices
        )
    else:
        names_match = model.feature_names_in_ is None
        categories_match = not model.categorical_features_indices_
    if model.n_features_in_ != width or not names_match or not categories_match:
        raise SessionCorrupted("This fitted TabPFN model has an unexpected feature schema.")
    if (
        model.fit_mode != effective_tabpfn_fit_mode(metadata)
        or not isinstance(model.executor_, InferenceEngineCachePreprocessing)
        or not model.executor_.ensemble_members
        or model.n_train_samples_ != rows
        or model.executor_.X_train_shape_before_preprocessing != (rows, width)
    ):
        raise SessionCorrupted("This saved TabPFN model has an incompatible fitted context.")
    if (
        not isinstance(model.model_path, str)
        or PureWindowsPath(model.model_path).name != TABPFN_DEFAULT_CHECKPOINT
        or model.ignore_pretraining_limits is not False
        or model.random_state != record.seed
        or len(model.models_) != 1
        or not isinstance(model.models_[0], TabPFNV2)
        or len(model.configs_) != 1
        or not isinstance(model.configs_[0], TabPFNV2Config)
    ):
        raise SessionCorrupted(
            "This fitted TabPFN model does not match the v2 checkpoint contract."
        )

    saved_device = record.hyperparameters["device"]
    if (
        model.device != saved_device
        or len(model.devices_) != 1
        or not isinstance(model.devices_[0], TorchDevice)
        or model.devices_[0].type != saved_device
    ):
        raise SessionCorrupted("This fitted TabPFN model has inconsistent device metadata.")
    device_index = model.devices_[0].index
    if saved_device == "cuda" and device_index is not None and device_index >= cuda.device_count():
        raise SessionCorrupted(TABPFN_DEVICE_UNAVAILABLE)
