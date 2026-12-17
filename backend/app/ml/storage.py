"""Atomic run-folder persistence inside a session root (A3, T-019).

Layout per training run (agreed A3/A4 contract):
    <session>/runs/<run_id>/
        model.joblib
        pipeline.joblib
        calibrator.joblib         (only written when a calibrator is fitted)
        metadata.json             (schema_version = 1)
        experiment_record.json    (ExperimentRecord)

Baselines for the latest training job are persisted atomically at:
    <session>/runs/baselines.json
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
from pydantic import ValidationError

from app.core.errors import SessionCorrupted, ValidationFailed
from app.core.session_store import SessionStore, atomic_write_bytes, atomic_write_json
from app.ml.calibration import CALIBRATOR_SCHEMA_VERSION, ProbabilityCalibrator
from app.ml.contracts import RUN_METADATA_SCHEMA_VERSION, RunMetadata, SplitLevel
from app.schemas.experiment import ExperimentRecord
from app.schemas.workflow import ModelName

if TYPE_CHECKING:
    from app.data.split_artifacts import SplitArtifact

logger = logging.getLogger(__name__)

RUN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{7,63}$")
RUNS_DIRNAME = "runs"
MODEL_FILENAME = "model.joblib"
PIPELINE_FILENAME = "pipeline.joblib"
CALIBRATOR_FILENAME = "calibrator.joblib"
METADATA_FILENAME = "metadata.json"
EXPERIMENT_RECORD_FILENAME = "experiment_record.json"
SPLIT_FILENAME = "split.json"
BASELINES_FILENAME = "baselines.json"
EVALUATION_FILENAME = "evaluation.json"

_MODEL_PREFIX: dict[ModelName, str] = {
    "logistic_regression": "lr",
    "random_forest": "rf",
    "xgboost": "xgb",
    "tabpfn": "tabpfn",
}


def new_run_id(model_name: ModelName) -> str:
    prefix = _MODEL_PREFIX[model_name]
    return f"run_{prefix}_{secrets.token_hex(8)}"


def validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        raise ValidationFailed("The run ID is not valid.")
    return run_id


def atomic_write_joblib(path: Path, obj: Any) -> None:
    """Write a joblib object atomically (temp file in same folder, fsync, os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            joblib.dump(obj, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            logger.warning("Best-effort cleanup could not remove a temporary artifact file.")
        raise


def best_effort_remove_paths(
    paths: list[Path],
    *,
    empty_dirs: list[Path] | None = None,
    remove_empty_parents: bool = True,
) -> None:
    """Remove newly created artifact files and empty directories without masking errors."""
    parents: list[Path] = []
    for path in reversed(paths):
        try:
            if path.exists():
                path.unlink()
        except OSError:
            logger.warning("Best-effort artifact cleanup could not remove a newly created file.")
            continue
        if remove_empty_parents and path.parent not in parents:
            parents.append(path.parent)
    for directory in reversed(empty_dirs or []):
        if directory not in parents:
            parents.append(directory)
    for parent in parents:
        try:
            parent.rmdir()
        except OSError:
            pass


def best_effort_restore_bytes(path: Path, data: bytes) -> None:
    """Restore previous file bytes atomically without masking the triggering exception."""
    try:
        atomic_write_bytes(path, data)
    except OSError:
        logger.warning("Best-effort artifact rollback could not restore a previous file.")


def save_run_artifacts(
    store: SessionStore,
    session_id: str,
    run_id: str,
    *,
    model: Any,
    pipeline: Any,
    metadata: RunMetadata,
    experiment_record: ExperimentRecord,
    calibrator: Any | None = None,
) -> Path:
    """Persist one training run atomically inside `<session>/runs/<run_id>/`."""
    validate_run_id(run_id)
    store.load(session_id)
    run_dir = store.resolve_in_session(session_id, RUNS_DIRNAME, run_id)

    if metadata.split_artifact_ref != experiment_record.split_artifact_ref:
        raise ValidationFailed(
            "Run metadata and experiment record must agree on split_artifact_ref."
        )
    if metadata.split_artifact_ref is not None:
        expected_ref = f"{RUNS_DIRNAME}/{run_id}/{SPLIT_FILENAME}"
        if metadata.split_artifact_ref != expected_ref:
            raise ValidationFailed(
                "split_artifact_ref must reference this run's persisted split.json."
            )
        split_path = store.resolve_in_session(session_id, RUNS_DIRNAME, run_id, SPLIT_FILENAME)
        if not split_path.is_file():
            raise ValidationFailed(
                "The declared split_artifact_ref file must exist before saving run artifacts."
            )

    if metadata.split_level != experiment_record.split_level:
        raise ValidationFailed(
            "Run metadata and experiment record must agree on split_level "
            f"(metadata={metadata.split_level!r}, record={experiment_record.split_level!r})."
        )

    if calibrator is not None:
        if not isinstance(calibrator, ProbabilityCalibrator):
            raise ValidationFailed("Calibrator artifact must be a ProbabilityCalibrator.")
        if (
            type(calibrator.schema_version) is not int
            or calibrator.schema_version != CALIBRATOR_SCHEMA_VERSION
        ):
            raise ValidationFailed("Calibrator artifact has an unsupported schema version.")
        if calibrator.run_id != run_id:
            raise ValidationFailed("Calibrator run_id must match the target training run.")
        if calibrator.method != metadata.calibration_method:
            raise ValidationFailed("Calibrator method must match run metadata.")

    writes: list[tuple[Path, Callable[[Path], None]]] = [
        (
            store.resolve_in_session(session_id, RUNS_DIRNAME, run_id, MODEL_FILENAME),
            lambda p: atomic_write_joblib(p, model),
        ),
        (
            store.resolve_in_session(session_id, RUNS_DIRNAME, run_id, PIPELINE_FILENAME),
            lambda p: atomic_write_joblib(p, pipeline),
        ),
    ]
    if calibrator is not None:
        writes.append(
            (
                store.resolve_in_session(session_id, RUNS_DIRNAME, run_id, CALIBRATOR_FILENAME),
                lambda p: atomic_write_joblib(p, calibrator),
            )
        )
    writes.extend(
        [
            (
                store.resolve_in_session(session_id, RUNS_DIRNAME, run_id, METADATA_FILENAME),
                lambda p: atomic_write_json(p, metadata.model_dump(mode="json")),
            ),
            (
                store.resolve_in_session(
                    session_id, RUNS_DIRNAME, run_id, EXPERIMENT_RECORD_FILENAME
                ),
                lambda p: atomic_write_json(p, experiment_record.model_dump(mode="json")),
            ),
        ]
    )

    run_dir_preexisted = run_dir.exists()
    created_paths: list[Path] = []
    created_dirs: list[Path] = []
    try:
        for path, writer in writes:
            preexisted = path.exists()
            try:
                writer(path)
            finally:
                if not preexisted and path.exists():
                    created_paths.append(path)
                if not run_dir_preexisted and run_dir.is_dir() and run_dir not in created_dirs:
                    created_dirs.append(run_dir)
    except BaseException:
        best_effort_remove_paths(created_paths, empty_dirs=created_dirs)
        raise
    return run_dir


def save_baselines_record(store: SessionStore, session_id: str, payload: dict[str, Any]) -> Path:
    """Persist baselines for the training job at `<session>/runs/baselines.json`."""
    store.load(session_id)
    path = store.resolve_in_session(session_id, RUNS_DIRNAME, BASELINES_FILENAME)
    atomic_write_json(path, payload)
    return path


def save_evaluation_record(store: SessionStore, session_id: str, payload: dict[str, Any]) -> Path:
    """Persist the latest training evaluation summary at `<session>/runs/evaluation.json`."""
    store.load(session_id)
    path = store.resolve_in_session(session_id, RUNS_DIRNAME, EVALUATION_FILENAME)
    atomic_write_json(path, payload)
    return path


def load_experiment_record(store: SessionStore, session_id: str, run_id: str) -> ExperimentRecord:
    validate_run_id(run_id)
    store.load(session_id)
    path = store.resolve_in_session(session_id, RUNS_DIRNAME, run_id, EXPERIMENT_RECORD_FILENAME)
    try:
        return ExperimentRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise SessionCorrupted("This experiment record is damaged.") from exc


def load_run_metadata(store: SessionStore, session_id: str, run_id: str) -> RunMetadata:
    validate_run_id(run_id)
    store.load(session_id)
    path = store.resolve_in_session(session_id, RUNS_DIRNAME, run_id, METADATA_FILENAME)
    try:
        return RunMetadata.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise SessionCorrupted("This run metadata file is damaged.") from exc


def verify_run_split_level(
    store: SessionStore,
    session_id: str,
    run_id: str,
    *,
    metadata: RunMetadata | None = None,
    record: ExperimentRecord | None = None,
    artifact: SplitArtifact | None = None,
) -> SplitLevel | None:
    """Verify split_level consistency across metadata.json, experiment_record.json, and split.json.

    - Historical runs with missing/null (or ``"outer"``) ``split_level`` remain accepted.
    - Any disagreement between ``metadata.json`` and ``experiment_record.json`` is rejected.
    - A run declared ``split_level == "full"`` MUST carry Full-level split fields and is
      never silently downgraded to a historical outer-only run.

    A caller that already verified a split snapshot can pass its artifact to reuse that read.
    """
    validate_run_id(run_id)
    store.load(session_id)

    resolved_meta = metadata
    if resolved_meta is None:
        meta_path = store.resolve_in_session(session_id, RUNS_DIRNAME, run_id, METADATA_FILENAME)
        if meta_path.is_file() or record is None:
            resolved_meta = load_run_metadata(store, session_id, run_id)

    resolved_record = record
    if resolved_record is None:
        rec_path = store.resolve_in_session(
            session_id, RUNS_DIRNAME, run_id, EXPERIMENT_RECORD_FILENAME
        )
        if rec_path.is_file() or resolved_meta is None:
            resolved_record = load_experiment_record(store, session_id, run_id)

    if resolved_meta is not None and resolved_record is not None:
        if resolved_meta.split_level != resolved_record.split_level:
            raise SessionCorrupted(
                f"Run '{run_id}' has mismatched split_level between metadata.json "
                f"({resolved_meta.split_level!r}) and experiment_record.json "
                f"({resolved_record.split_level!r})."
            )
        level: SplitLevel | None = resolved_meta.split_level
    elif resolved_meta is not None:
        level = resolved_meta.split_level
    else:
        assert resolved_record is not None
        level = resolved_record.split_level

    if level != "full":
        return level

    # Declared Full run: refuse downgrade when split_artifact_ref, metadata counts, or
    # Full-only split.json fields are missing.
    if resolved_meta is not None and not resolved_meta.split_artifact_ref:
        raise SessionCorrupted(
            f"Run '{run_id}' is declared split_level='full' but metadata.json is missing "
            "split_artifact_ref."
        )
    if resolved_record is not None and not resolved_record.split_artifact_ref:
        raise SessionCorrupted(
            f"Run '{run_id}' is declared split_level='full' but experiment_record.json is "
            "missing split_artifact_ref."
        )

    required_full_parts = {"train", "calibration", "selection", "test"}
    if resolved_meta is not None and resolved_meta.split_class_balance is not None:
        if not required_full_parts.issubset(resolved_meta.split_class_balance):
            raise SessionCorrupted(
                f"Run '{run_id}' is declared split_level='full' but metadata.json "
                "split_class_balance is missing Full-level partitions (calibration/selection)."
            )
    if resolved_record is not None and resolved_record.split_class_balance:
        if not required_full_parts.issubset(resolved_record.split_class_balance):
            raise SessionCorrupted(
                f"Run '{run_id}' is declared split_level='full' but experiment_record.json "
                "split_class_balance is missing Full-level partitions (calibration/selection)."
            )

    if artifact is None:
        from app.data.split_artifacts import load_split_artifact

        artifact = load_split_artifact(store, session_id, run_id)
    has_full_fields = (
        artifact.run_id == run_id
        and artifact.schema_version == 2
        and artifact.calibration is not None
        and artifact.selection is not None
        and artifact.positive_label is not None
        and artifact.full_level_thresholds is not None
        and artifact.effective_partition_sizes is not None
        and artifact.effective_class_balance is not None
        and artifact.effective_duplicate_overlap_counts is not None
        and (artifact.group_column is None or artifact.effective_group_counts is not None)
    )
    if not has_full_fields:
        raise SessionCorrupted(
            f"Run '{run_id}' is declared split_level='full' but split.json is missing "
            "required Full-level split fields; refusing downgrade to outer-only."
        )
    return "full"


def load_calibrator(
    store: SessionStore,
    session_id: str,
    run_id: str,
) -> ProbabilityCalibrator:
    """Load and verify `<session>/runs/<run_id>/calibrator.joblib` against run metadata."""
    validate_run_id(run_id)
    store.load(session_id)
    run_dir = store.resolve_in_session(session_id, RUNS_DIRNAME, run_id)
    path = store.resolve_in_session(session_id, RUNS_DIRNAME, run_id, CALIBRATOR_FILENAME)
    if run_dir.name != run_id or path.parent != run_dir or path.name != CALIBRATOR_FILENAME:
        raise SessionCorrupted("This calibrator path does not belong to this training run.")

    metadata = load_run_metadata(store, session_id, run_id)
    if metadata.schema_version != RUN_METADATA_SCHEMA_VERSION:
        raise SessionCorrupted("This run metadata uses an unsupported schema version.")
    if metadata.run_id != run_id:
        raise SessionCorrupted("This run metadata does not match the run folder.")
    if metadata.score_type != "calibrated" or metadata.calibration_method not in (
        "platt",
        "isotonic",
    ):
        raise SessionCorrupted("This run metadata does not declare a persisted calibrator.")
    if not path.is_file():
        raise SessionCorrupted("This run's calibrator file is missing.")

    try:
        calibrator = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - joblib/pickle decoding can raise arbitrary errors
        raise SessionCorrupted("This run's calibrator file is damaged.") from exc

    if not isinstance(calibrator, ProbabilityCalibrator):
        raise SessionCorrupted("This calibrator artifact has an unexpected object type.")
    schema_version = getattr(calibrator, "schema_version", None)
    if type(schema_version) is not int or schema_version != CALIBRATOR_SCHEMA_VERSION:
        raise SessionCorrupted("This calibrator uses an unsupported schema version.")
    if getattr(calibrator, "method", None) != metadata.calibration_method:
        raise SessionCorrupted("This calibrator method does not match run metadata.")
    cal_run_id = getattr(calibrator, "run_id", None)
    if not isinstance(cal_run_id, str) or cal_run_id != run_id or cal_run_id != metadata.run_id:
        raise SessionCorrupted("This calibrator does not belong to this training run.")
    if getattr(calibrator, "estimator", None) is None:
        raise SessionCorrupted("This calibrator artifact is missing its fitted estimator.")
    return calibrator


def load_baselines_record(store: SessionStore, session_id: str) -> dict[str, Any]:
    store.load(session_id)
    path = store.resolve_in_session(session_id, RUNS_DIRNAME, BASELINES_FILENAME)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SessionCorrupted("The saved baselines file is damaged.") from exc
    if not isinstance(data, dict):
        raise SessionCorrupted("The saved baselines file is damaged.")
    return data


def load_evaluation_record(store: SessionStore, session_id: str) -> dict[str, Any]:
    store.load(session_id)
    path = store.resolve_in_session(session_id, RUNS_DIRNAME, EVALUATION_FILENAME)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SessionCorrupted("The saved evaluation record is damaged.") from exc
    if not isinstance(data, dict):
        raise SessionCorrupted("The saved evaluation record is damaged.")
    return data


def list_run_ids(store: SessionStore, session_id: str) -> list[str]:
    store.load(session_id)
    runs_dir = store.resolve_in_session(session_id, RUNS_DIRNAME)
    if not runs_dir.is_dir():
        return []
    return sorted(
        p.name
        for p in runs_dir.iterdir()
        if p.is_dir()
        and RUN_ID_RE.fullmatch(p.name)
        and not p.name.startswith("cohort_")
        and ((p / EXPERIMENT_RECORD_FILENAME).is_file() or (p / SPLIT_FILENAME).is_file())
    )
