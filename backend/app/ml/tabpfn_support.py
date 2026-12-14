"""TabPFN v2 core-model support, limits, license metadata, and status checks (A3, T-024).

Pins `ModelVersion.V2` (`Prior-Labs/TabPFN-v2-clf`, 27.7 MiB, Prior Labs License v1.1 =
Apache 2.0 + Section 10 attribution "Built with PriorLabs-TabPFN") so library defaults
(e.g. non-commercial gated v3.5) are never selected accidentally. Never imports `tabpfn`
or `torch` inside `tabpfn_status()` so `/health` stays lightweight and CI stays weights-free.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

TABPFN_MODEL_VERSION = "v2"
TABPFN_DEFAULT_FIT_MODE: Literal["fit_preprocessors", "fit_with_cache"] = "fit_preprocessors"
TABPFN_CHECKPOINT_REPO = "Prior-Labs/TabPFN-v2-clf"
TABPFN_DEFAULT_CHECKPOINT = "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"

TABPFN_PACKAGE_LICENSE = "Apache-2.0"
TABPFN_PACKAGE_LICENSE_URL = "https://github.com/PriorLabs/TabPFN/blob/main/LICENSE"
TABPFN_LICENSE_NAME = "Prior Labs License v1.1 (Apache 2.0 + Section 10 attribution)"
TABPFN_LICENSE_URL = "https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt"
TABPFN_ATTRIBUTION = "Built with PriorLabs-TabPFN"
TABPFN_LICENSE_NOTE = (
    f"{TABPFN_LICENSE_NAME}; attribution: '{TABPFN_ATTRIBUTION}'; "
    f"package: {TABPFN_PACKAGE_LICENSE} ({TABPFN_PACKAGE_LICENSE_URL}); "
    f"weights license: {TABPFN_LICENSE_URL}"
)

# Real TabPFN v2 limits from tabpfn.inference_config (CPU limit is never overridden).
TABPFN_V2_MAX_SAMPLES_CPU = 1_000
TABPFN_V2_MAX_SAMPLES_GPU = 10_000
TABPFN_V2_MAX_FEATURES = 500
TABPFN_V2_MAX_CLASSES = 10


class TabPFNSkippedError(Exception):
    """Raised when TabPFN cannot safely run and should be skipped with a user-safe reason."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def tabpfn_limits_metadata(*, device: str = "cpu") -> dict[str, Any]:
    """Return structured TabPFN v2 limit and checkpoint metadata for ExperimentRecord."""
    return {
        "model_version": TABPFN_MODEL_VERSION,
        "checkpoint": TABPFN_DEFAULT_CHECKPOINT,
        "checkpoint_repo": TABPFN_CHECKPOINT_REPO,
        "device": device,
        "max_train_rows_cpu": TABPFN_V2_MAX_SAMPLES_CPU,
        "max_train_rows_gpu": TABPFN_V2_MAX_SAMPLES_GPU,
        "max_features": TABPFN_V2_MAX_FEATURES,
        "max_classes": TABPFN_V2_MAX_CLASSES,
        "cpu_limit_overridden": False,
        "attribution": TABPFN_ATTRIBUTION,
    }


def tabpfn_cache_dir(
    env: Mapping[str, str] | None = None,
    *,
    platform_name: str | None = None,
) -> Path:
    """Resolve TabPFN's local checkpoint cache directory without importing `tabpfn`."""
    source_env = os.environ if env is None else env
    override = source_env.get("TABPFN_MODEL_CACHE_DIR", "").strip()
    if override:
        return Path(override)

    plat = sys.platform if platform_name is None else platform_name
    if plat == "win32":
        appdata = source_env.get("APPDATA", "").strip()
        return Path(appdata) / "tabpfn" if appdata else (Path.cwd() / ".tabpfn_models").resolve()
    if plat == "darwin":
        return Path.home() / "Library" / "Caches" / "tabpfn"
    if any(plat.startswith(name) for name in ("linux", "freebsd", "netbsd", "openbsd")):
        xdg = source_env.get("XDG_CACHE_HOME", "").strip()
        return Path(xdg) / "tabpfn" if xdg else Path.home() / ".cache" / "tabpfn"
    return (Path.cwd() / ".tabpfn_models").resolve()


def find_local_v2_checkpoint(env: Mapping[str, str] | None = None) -> Path | None:
    """Return the cached TabPFN v2 classifier checkpoint path if present and non-empty."""
    candidate = tabpfn_cache_dir(env) / TABPFN_DEFAULT_CHECKPOINT
    try:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    except OSError:
        return None
    return None


def _is_tabpfn_installed() -> bool:
    try:
        return importlib.util.find_spec("tabpfn") is not None
    except ValueError:
        return "tabpfn" in sys.modules


def has_local_tabpfn_v2_weights(env: Mapping[str, str] | None = None) -> bool:
    """Return True only when `tabpfn` is installed AND v2 weights exist on disk."""
    return _is_tabpfn_installed() and find_local_v2_checkpoint(env) is not None


def tabpfn_status(env: Mapping[str, str] | None = None) -> tuple[bool, str | None]:
    """Return (available, reason) without importing `tabpfn` or `torch` or hitting the network."""
    if not _is_tabpfn_installed():
        return False, "TabPFN is not installed (required in backend/requirements.txt)."
    if find_local_v2_checkpoint(env) is None:
        return (
            False,
            f"TabPFN v2 model weights ({TABPFN_DEFAULT_CHECKPOINT}) are not cached locally; "
            "skipping without downloading weights. Cache the v2 checkpoint or set "
            "TABPFN_MODEL_CACHE_DIR to enable TabPFN.",
        )
    return True, None


def resolve_tabpfn_device(env: Mapping[str, str] | None = None) -> str:
    """Resolve the compute device (`cuda`, `mps`, or `cpu`) for TabPFN execution."""
    source_env = os.environ if env is None else env
    override = source_env.get("SIEVE_TABPFN_DEVICE", "").strip().lower()
    if override in ("cpu", "cuda", "mps"):
        return override
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001 - fall back safely to CPU if torch probe fails
        return "cpu"
    return "cpu"


def check_tabpfn_limits(
    *,
    n_train_rows: int,
    n_features: int,
    n_classes: int,
    device: str = "cpu",
) -> str | None:
    """Return a user-safe skip reason if dataset dimensions exceed TabPFN v2 limits."""
    if n_classes > TABPFN_V2_MAX_CLASSES:
        return (
            f"TabPFN v2 skipped: target has {n_classes} classes, exceeding the limit of "
            f"{TABPFN_V2_MAX_CLASSES} classes."
        )
    if n_features > TABPFN_V2_MAX_FEATURES:
        return (
            f"TabPFN v2 skipped: preprocessed matrix has {n_features} features, exceeding the "
            f"limit of {TABPFN_V2_MAX_FEATURES} features."
        )
    if device == "cpu" and n_train_rows > TABPFN_V2_MAX_SAMPLES_CPU:
        return (
            f"TabPFN v2 skipped on CPU: training split has {n_train_rows} rows, exceeding the "
            f"CPU limit of {TABPFN_V2_MAX_SAMPLES_CPU} rows (CPU limit is not overridden)."
        )
    if device != "cpu" and n_train_rows > TABPFN_V2_MAX_SAMPLES_GPU:
        return (
            f"TabPFN v2 skipped: training split has {n_train_rows} rows, exceeding the "
            f"TabPFN v2 limit of {TABPFN_V2_MAX_SAMPLES_GPU} rows."
        )
    return None


def create_tabpfn_v2_classifier(
    *,
    seed: int,
    device: str | None = None,
    model_path: Path | str | None = None,
    fit_mode: Literal["fit_preprocessors", "fit_with_cache"] = TABPFN_DEFAULT_FIT_MODE,
) -> tuple[Any, dict[str, Any]]:
    """Construct a TabPFNClassifier explicitly pinned to `ModelVersion.V2` with local weights."""
    if model_path is None:
        available, reason = tabpfn_status()
        if not available:
            raise TabPFNSkippedError(reason or "TabPFN v2 is not available.")
        resolved_path = find_local_v2_checkpoint()
        if resolved_path is None:
            raise TabPFNSkippedError(
                f"TabPFN v2 model weights ({TABPFN_DEFAULT_CHECKPOINT}) are not cached locally."
            )
    else:
        resolved_path = Path(model_path)
        if not resolved_path.is_file():
            raise TabPFNSkippedError("Configured TabPFN v2 model weights file was not found.")

    resolved_device = device or resolve_tabpfn_device()
    try:
        import torch
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        torch.manual_seed(seed)
        model = TabPFNClassifier.create_default_for_version(
            ModelVersion.V2,
            model_path=str(resolved_path),
            device=resolved_device,
            random_state=seed,
            fit_mode=fit_mode,
            ignore_pretraining_limits=False,
            n_preprocessing_jobs=1,
        )
    except TabPFNSkippedError:
        raise
    except Exception as exc:  # noqa: BLE001 - isolate library/install/device errors safely
        raise TabPFNSkippedError("TabPFN v2 could not be initialized in this environment.") from exc

    hyperparameters: dict[str, Any] = {
        "model_version": TABPFN_MODEL_VERSION,
        "checkpoint": resolved_path.name,
        "device": resolved_device,
        "fit_mode": fit_mode,
        "n_estimators": "auto",
        "ignore_pretraining_limits": False,
        "n_preprocessing_jobs": 1,
        "random_state": seed,
    }
    return model, hyperparameters
