"""A4 tests (T-025, T-027): scoring, ranking and SHAP explanations.

Property-based, no exact metric values (AGENTS.md section 6).
Uses the `store` fixture from conftest.
"""

from __future__ import annotations

import hashlib
import io
import json
import traceback
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest
import shap
from scipy.sparse import csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from app.core.errors import InvalidSessionId, SessionCorrupted, ValidationFailed
from app.data.split_artifacts import load_validation_rows
from app.data.upload import parse_csv
from app.explain.shap_explain import (
    compute_grouped_shap,
    compute_tree_grouped_shap,
    explain_global,
    explain_local,
    global_importance,
    local_contributions,
)
from app.ml.calibration import ProbabilityCalibrator
from app.ml.contracts import PreparedSplit, temporary_build_preprocessor, temporary_prepare_split
from app.ml.evaluate import SingleTouchTestEvaluator, compute_metrics
from app.ml.storage import (
    EVALUATION_FILENAME,
    RUNS_DIRNAME,
    load_calibrator,
    load_evaluation_record,
    load_experiment_record,
    load_run_metadata,
    save_evaluation_record,
    save_run_artifacts,
)
from app.ml.train import train_logistic_regression_run, train_models_job
from app.schemas.common import Severity
from app.schemas.experiment import DatasetFingerprint
from app.schemas.workflow import CAUSAL_DISCLAIMER, SessionConfigResponse
from app.scoring.inference import calibrate_scores
from app.scoring.loader import load_run, rebuild_split, select_run_id
from app.scoring.score import (
    PROBABILITY_SUM_TOLERANCE,
    _factor_labels,
    score_frame,
    score_leads,
    validate_scoring_frame,
)
from app.scoring.uploads import UPLOAD_ID_RE, read_new_leads, save_new_leads
from tests.helpers.leads import make_leads, to_csv_bytes
from tests.helpers.model_fixture import build_model_run


@pytest.fixture
def session_id(store):
    return store.create(to_csv_bytes(make_leads())).session_id


@pytest.fixture
def run(store, session_id):
    return build_model_run(store, session_id)


@pytest.fixture
def bundle(store, session_id, run):
    return load_run(store, session_id, run.run_id)[0]


def new_leads(n=60, seed=7):
    return make_leads(n, seed=seed).drop(columns=["converted"])


# --- run files and loading ---------------------------------------------------------------
def test_run_files_and_metadata(run, bundle):
    names = {p.name for p in run.run_dir.iterdir()}
    assert {"model.joblib", "pipeline.joblib", "metadata.json", "experiment_record.json"} <= names
    meta = bundle.metadata
    assert meta.classes == [0, 1] and meta.score_type == "relative"
    assert set(meta.feature_groups) == set(meta.feature_names_out)
    assert set(meta.feature_groups.values()) <= set(meta.input_columns)
    assert bundle.pipeline.transform(run.split.X_valid).shape[1] == len(meta.feature_names_out)


def test_loader_accepts_fitted_mixed_feature_blocks(store, session_id, run):
    bundle, _ = load_run(store, session_id, run.run_id)
    assert tuple(name for name, _, _ in bundle.pipeline.transformers_) == ("num", "cat")
    assert bundle.metadata.feature_names_out == run.metadata.feature_names_out
    assert bundle.metadata.feature_groups == run.metadata.feature_groups


def test_loader_preserves_writer_feature_name_collision_alias(store):
    leads = make_leads().assign(industry_tech=lambda frame: frame["company_size"])
    session_id = store.create(to_csv_bytes(leads)).session_id
    run = build_model_run(store, session_id)
    bundle, _ = load_run(store, session_id, run.run_id)
    assert bundle.metadata.feature_names_out == run.metadata.feature_names_out
    assert bundle.metadata.feature_names_out.index("industry_tech") < (
        bundle.metadata.feature_names_out.index("cat__industry_tech")
    )
    assert bundle.metadata.feature_groups["industry_tech"] == "industry_tech"
    assert bundle.metadata.feature_groups["cat__industry_tech"] == "industry"


@pytest.mark.parametrize("field", ["feature_names_out", "feature_groups"])
def test_loader_rejects_transformed_feature_swaps_with_coverage(store, session_id, run, field):
    path = run.run_dir / "metadata.json"
    data = json.loads(path.read_bytes())
    names = data["feature_names_out"]
    groups = data["feature_groups"]
    second = next(i for i, name in enumerate(names) if groups[name] != groups[names[0]])
    first_name, second_name = names[0], names[second]
    if field == "feature_names_out":
        names[0], names[second] = second_name, first_name
    else:
        groups[first_name], groups[second_name] = groups[second_name], groups[first_name]
    assert set(names) == set(run.metadata.feature_names_out)
    assert groups.keys() == run.metadata.feature_groups.keys()
    assert set(groups.values()) == set(run.metadata.feature_groups.values())
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(SessionCorrupted, match="inconsistent transformed feature map"):
        load_run(store, session_id, run.run_id)


@pytest.mark.parametrize(
    ("field", "value"),
    [("target", "private-target"), ("positive_label", "private-label")],
)
def test_loader_rejects_target_definition_mismatch_before_deserialization(
    store, session_id, run, monkeypatch, field, value
):
    path = run.run_dir / "metadata.json"
    data = json.loads(path.read_bytes())
    data[field] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(
        "app.scoring.loader.joblib.load", lambda path: pytest.fail("invalid target")
    )

    with pytest.raises(SessionCorrupted, match="inconsistent target definition") as error:
        load_run(store, session_id, run.run_id)
    assert value not in str(error.value)


def test_loader_keeps_historical_target_after_session_config_changes(store, session_id):
    session = store.load(session_id)
    config = SessionConfigResponse(
        session_id=session_id,
        updated_at=session.created_at,
        target_column="converted",
        positive_label="1",
        prediction_moment="before first demo",
        confirmed_features=["industry", "lead_source", "company_size", "noise"],
    )
    store.save_metadata(session.model_copy(update={"config": config.model_dump(mode="json")}))
    run = build_model_run(store, session_id, features=config.confirmed_features)
    updated = config.model_copy(update={"positive_label": "0"})
    store.save_metadata(session.model_copy(update={"config": updated.model_dump(mode="json")}))
    bundle, record = load_run(store, session_id, run.run_id)
    assert bundle.metadata.positive_label == "1"
    assert record.target_definition == "converted == 1"
    assert store.load(session_id).config["positive_label"] == "0"


@pytest.mark.parametrize(
    ("filename", "field", "value", "message"),
    [
        ("metadata.json", "schema_version", 2, "unsupported schema version"),
        ("experiment_record.json", "schema_version", 2, "unsupported schema version"),
        ("metadata.json", "schema_version", None, "unsupported schema version"),
        ("experiment_record.json", "schema_version", None, "unsupported schema version"),
        ("experiment_record.json", "model_version", "2.0", "saved model version is unsupported"),
        ("metadata.json", "run_id", "run_lr_wrong123", "inconsistent artifacts"),
        ("experiment_record.json", "run_id", "run_lr_wrong123", "inconsistent artifacts"),
        ("experiment_record.json", "model_name", "xgboost", "inconsistent artifacts"),
        ("experiment_record.json", "score_type", "calibrated", "inconsistent artifacts"),
        ("experiment_record.json", "seed", 7, "inconsistent artifacts"),
        ("experiment_record.json", "features_used", "reverse", "inconsistent artifacts"),
        ("metadata.json", "classes", [], "unexpected class order"),
        ("metadata.json", "classes", [1, 0], "unexpected class order"),
        ("metadata.json", "input_dtypes", {}, "invalid feature mapping"),
        ("metadata.json", "input_dtypes", "bad_dtype", "invalid input dtype"),
        ("metadata.json", "feature_groups", {}, "invalid feature mapping"),
    ],
)
def test_loader_rejects_bad_records_before_deserialization(
    store, session_id, run, monkeypatch, filename, field, value, message
):
    path = run.run_dir / filename
    data = json.loads(path.read_bytes())
    if value is None:
        del data[field]
    elif value == "reverse":
        data[field].reverse()
    elif value == "bad_dtype":
        data[field][run.metadata.input_columns[0]] = "private-invalid-dtype"
    else:
        data[field] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(
            "app.scoring.loader.joblib.load",
            lambda path: pytest.fail("joblib must not run when JSON is invalid"),
        )
        with pytest.raises(SessionCorrupted, match=message):
            load_run(store, session_id, run.run_id)


@pytest.mark.parametrize("filename", ["metadata.json", "experiment_record.json"])
def test_loader_rejects_malformed_json_without_exposing_contents(
    store, session_id, run, monkeypatch, filename
):
    (run.run_dir / filename).write_bytes(b'{"private-sentinel": "\xff"}')
    monkeypatch.setattr("app.scoring.loader.joblib.load", lambda path: pytest.fail("bad JSON"))
    with pytest.raises(SessionCorrupted, match="damaged") as error:
        load_run(store, session_id, run.run_id)
    assert error.value.__cause__ is None and error.value.__suppress_context__
    assert "private-sentinel" not in "".join(traceback.format_exception(error.value))


def test_loader_resolves_binary_paths_before_deserialization(store, session_id, run, monkeypatch):
    resolve = store.resolve_in_session

    def reject_pipeline(session, *parts):
        if parts[-1] == "pipeline.joblib":
            raise InvalidSessionId("private-sentinel")
        return resolve(session, *parts)

    monkeypatch.setattr(store, "resolve_in_session", reject_pipeline)
    monkeypatch.setattr("app.scoring.loader.joblib.load", lambda path: pytest.fail("unsafe path"))
    with pytest.raises(SessionCorrupted, match="invalid artifact path") as error:
        load_run(store, session_id, run.run_id)
    assert "private-sentinel" not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize(
    ("filename", "field", "value", "message"),
    [
        ("model.joblib", "classes_", [1, 0], "fitted model"),
        ("model.joblib", "n_features_in_", 0, "fitted model"),
        ("pipeline.joblib", "n_features_in_", 0, "fitted pipeline"),
        ("pipeline.joblib", "output_indices_", {"num": slice(0, 0)}, "output width"),
    ],
)
def test_loader_rejects_incompatible_fitted_artifacts(
    store, session_id, run, monkeypatch, filename, field, value, message
):
    original_load = joblib.load

    def load_with_change(path):
        obj = original_load(path)
        if path.name == filename:
            setattr(obj, field, value)
        return obj

    monkeypatch.setattr("app.scoring.loader.joblib.load", load_with_change)
    with pytest.raises(SessionCorrupted, match=message):
        load_run(store, session_id, run.run_id)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("transformers_", "unsupported transformer layout"),
        ("output_indices_", "unexpected output width or block order"),
    ],
)
def test_loader_rejects_reordered_fitted_blocks(
    store, session_id, run, monkeypatch, field, message
):
    original_load = joblib.load

    def load_with_reordered_blocks(path):
        obj = original_load(path)
        if path.name == "pipeline.joblib":
            if field == "transformers_":
                obj.transformers_.reverse()
            else:
                num_stop = obj.output_indices_["num"].stop
                cat_stop = obj.output_indices_["cat"].stop
                cat_width = cat_stop - num_stop
                obj.output_indices_.update(num=slice(cat_width, cat_stop), cat=slice(0, cat_width))
        return obj

    monkeypatch.setattr("app.scoring.loader.joblib.load", load_with_reordered_blocks)
    with pytest.raises(SessionCorrupted, match=message):
        load_run(store, session_id, run.run_id)


@pytest.mark.parametrize("attribute", ["transformers_", "output_indices_"])
def test_loader_rejects_missing_fitted_pipeline_attributes(
    store, session_id, run, monkeypatch, attribute
):
    original_load = joblib.load

    def load_without_attribute(path):
        obj = original_load(path)
        if path.name == "pipeline.joblib":
            delattr(obj, attribute)
        return obj

    monkeypatch.setattr("app.scoring.loader.joblib.load", load_without_attribute)
    with pytest.raises(SessionCorrupted, match="malformed fitted artifacts") as error:
        load_run(store, session_id, run.run_id)
    assert error.value.__cause__ is None and error.value.__suppress_context__
    assert attribute not in "".join(traceback.format_exception(error.value))


def test_loader_suppresses_feature_extraction_error_details(store, session_id, run, monkeypatch):
    def fail_with_sensitive_details(*args):
        raise RuntimeError(f"private-category, private-feature, {run.run_dir}")

    monkeypatch.setattr("app.scoring.loader.extract_feature_metadata", fail_with_sensitive_details)
    with pytest.raises(SessionCorrupted, match="malformed fitted artifacts") as error:
        load_run(store, session_id, run.run_id)
    formatted = "".join(traceback.format_exception(error.value))
    assert error.value.__cause__ is None and error.value.__suppress_context__
    assert "private-category" not in formatted
    assert "private-feature" not in formatted
    assert str(run.run_dir) not in formatted


def test_loader_suppresses_binary_decoder_error_details(store, session_id, run, monkeypatch):
    def fail_with_sensitive_details(path):
        raise RuntimeError(f"private-sentinel in {path}")

    monkeypatch.setattr("app.scoring.loader.joblib.load", fail_with_sensitive_details)
    with pytest.raises(SessionCorrupted, match="unreadable model or pipeline") as error:
        load_run(store, session_id, run.run_id)
    formatted = "".join(traceback.format_exception(error.value))
    assert error.value.__cause__ is None and error.value.__suppress_context__
    assert "private-sentinel" not in formatted and str(run.run_dir) not in formatted


def test_loader_preserves_session_and_run_id_validation(store, session_id, run):
    with pytest.raises(InvalidSessionId):
        load_run(store, "../other-session", run.run_id)
    with pytest.raises(ValidationFailed, match="run ID is not valid"):
        load_run(store, session_id, "")


@pytest.mark.parametrize("partial", [False, True], ids=["two-complete", "one-partial"])
def test_legacy_multiple_runs_require_explicit_selection(store, session_id, run, partial):
    other_id = "run_lr_other00001"
    if partial:
        (run.run_dir.parent / other_id).mkdir()
    else:
        build_model_run(store, session_id, run_id=other_id)
    with pytest.raises(ValidationFailed, match="Retrain or provide a run ID"):
        load_run(store, session_id)
    assert load_run(store, session_id, run.run_id)[1].run_id == run.run_id


def test_no_run_gives_a_clear_error(store, session_id):
    with pytest.raises(ValidationFailed, match="No trained model was found"):
        load_run(store, session_id)


def test_legacy_singleton_loads_with_normal_validation(store, session_id, run):
    assert select_run_id(store, session_id) == run.run_id
    assert load_run(store, session_id)[1].run_id == run.run_id


def test_legacy_partial_singleton_reports_artifact_error(store, session_id):
    partial = store.resolve_in_session(session_id, RUNS_DIRNAME, "run_lr_partial123")
    partial.mkdir(parents=True)
    with pytest.raises(SessionCorrupted, match="run metadata file is damaged"):
        load_run(store, session_id)


def _publish_training_selection(store, session_id, *model_names):
    session = store.load(session_id)
    config = SessionConfigResponse(
        session_id=session_id,
        updated_at=session.created_at,
        target_column="converted",
        positive_label="1",
        prediction_moment="before first demo",
        confirmed_features=["industry", "lead_source", "company_size", "noise"],
    )
    store.save_metadata(session.model_copy(update={"config": config.model_dump(mode="json")}))
    train_models_job(
        {"session_id": session_id, "models": list(model_names), "seed": 42},
        lambda *_: None,
        store=store,
    )
    return load_evaluation_record(store, session_id)


@pytest.fixture
def authoritative_selection(store, session_id, run):
    """A production summary with a valid alternate run from outside its cohort."""
    data = _publish_training_selection(store, session_id, "logistic_regression")
    path = store.resolve_in_session(session_id, RUNS_DIRNAME, EVALUATION_FILENAME)
    assert load_run(store, session_id, run.run_id)[1].run_id == run.run_id
    return path, data


@pytest.fixture
def legacy_authoritative_selection(store, session_id, run):
    """Publish a v1 legacy selection for an uncalibrated model evaluated on full validation."""
    bundle, record = load_run(store, session_id, run.run_id)
    split = run.split
    valid_scores = bundle.model.predict_proba(bundle.pipeline.transform(split.X_valid))[:, 1]
    evaluator = SingleTouchTestEvaluator(split.X_test, split.y_test)
    test_metrics, _ = evaluator.evaluate_once(
        bundle.model, bundle.pipeline, run_id=run.run_id, k=None
    )
    legacy_record = record.model_copy(
        update={
            "selection_basis": "validation",
            "validation_metrics": compute_metrics(split.y_valid, valid_scores, k=None),
            "split_class_balance": {
                part: split.split_class_balance[part] for part in ("train", "valid", "test")
            },
            "selected_for_test": True,
            "test_evaluation_count": evaluator.touch_count,
            "test_metrics": test_metrics,
        }
    )
    (run.run_dir / "experiment_record.json").write_text(
        legacy_record.model_dump_json(), encoding="utf-8"
    )
    # The historical writer kept partition counts in the experiment record only.
    metadata_path = run.run_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_bytes())
    metadata.pop("split_class_balance", None)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    data = {
        "schema_version": 1,
        "selection_basis": "validation",
        "selected_run_id": run.run_id,
        "selected_model": record.model_name,
        "run_ids": [run.run_id],
        "models": [{"model_name": record.model_name, "status": "ok", "run_id": run.run_id}],
        "seed": record.seed,
        "primary_metric": record.primary_metric,
        "split_strategy": record.split_strategy,
        "test_evaluation_count": evaluator.touch_count,
    }
    return save_evaluation_record(store, session_id, data), data


@pytest.mark.parametrize("include_null", [False, True], ids=["absent", "null"])
def test_authoritative_legacy_validation_winner_loads(
    store, session_id, legacy_authoritative_selection, include_null
):
    path, data = legacy_authoritative_selection
    directory = path.parent / data["selected_run_id"]
    for name in ("metadata.json", "experiment_record.json"):
        artifact = directory / name
        payload = json.loads(artifact.read_bytes())
        if include_null:
            payload["split_artifact_ref"] = None
        else:
            payload.pop("split_artifact_ref", None)
        artifact.write_text(json.dumps(payload), encoding="utf-8")
    if include_null:
        data["models"][0]["split_artifact_ref"] = None
        path.write_text(json.dumps(data), encoding="utf-8")
    assert select_run_id(store, session_id) == data["selected_run_id"]
    _, record = load_run(store, session_id)
    assert record.run_id == data["selected_run_id"]
    assert record.selection_basis == "validation"
    assert record.score_type == "relative"


def test_authoritative_retraining_resolves_new_published_cohort(store, session_id):
    previous = _publish_training_selection(store, session_id, "logistic_regression")
    assert previous["selection_basis"] == "validation_selection"
    assert select_run_id(store, session_id) == previous["selected_run_id"]

    updated = _publish_training_selection(store, session_id, "logistic_regression", "xgboost")
    assert updated["selection_basis"] == "validation_selection"
    assert len(updated["run_ids"]) == 2
    assert previous["selected_run_id"] not in updated["run_ids"]
    incomplete = store.resolve_in_session(session_id, RUNS_DIRNAME, "run_lr_interrupted")
    incomplete.mkdir()
    assert select_run_id(store, session_id) == updated["selected_run_id"]
    bundle, record = load_run(store, session_id)
    assert record.run_id == updated["selected_run_id"]
    assert record.selection_basis == "validation_selection"
    winner = next(entry for entry in updated["models"] if entry["run_id"] == record.run_id)
    assert record.score_type == winner["score_type"] == bundle.metadata.score_type
    assert record.split_artifact_ref == winner["split_artifact_ref"]
    assert (bundle.calibrator is not None) == (winner["score_type"] == "calibrated")


@pytest.mark.parametrize(
    ("selected_model", "other_model"),
    [("logistic_regression", "xgboost"), ("xgboost", "logistic_regression")],
)
def test_authoritative_older_run_controls_scoring_and_explanations(
    store, session_id, selected_model, other_model
):
    selection = _publish_training_selection(store, session_id, selected_model)
    selected_id = selection["selected_run_id"]
    other = build_model_run(
        store, session_id, model_name=other_model, run_id="run_newer_unselected"
    )
    assert selection["selected_model"] == selected_model
    assert selection["selection_basis"] == "validation_selection"
    assert selection["run_ids"] == [selected_id]
    assert select_run_id(store, session_id) == selected_id
    _, selected_record = load_run(store, session_id, selected_id)
    _, other_record = load_run(store, session_id, other.run_id)
    assert selected_record.selection_basis == "validation_selection"
    assert selected_record.timestamp < other_record.timestamp

    scored = score_leads(store, session_id, new_leads(8))
    assert scored.model_name == selected_model
    assert scored.model_version == f"{selected_id} (v1.0)"
    assert scored.score_kind == (
        "calibrated_probability" if selected_record.score_type == "calibrated" else "relative_score"
    )
    if selected_model == "xgboost":
        assert any(lead.top_factors for lead in scored.leads)
        assert not any(finding.code == "TOP_FACTORS_UNAVAILABLE" for finding in scored.warnings)
    global_result = explain_global(store, session_id)
    local_result = explain_local(store, session_id, 0)
    assert global_result.context == local_result.context
    assert global_result.context.provenance == "persisted"
    assert global_result.context.run_id == selected_id
    assert global_result == explain_global(store, session_id, run_id=selected_id)
    assert local_result == explain_local(store, session_id, 0, run_id=selected_id)


@pytest.mark.parametrize("evaluation", ["valid", "missing", "corrupt"])
def test_authoritative_evaluation_does_not_affect_explicit_override(
    store, session_id, run, authoritative_selection, evaluation, monkeypatch
):
    path, data = authoritative_selection
    assert data["selected_run_id"] != run.run_id
    if evaluation == "missing":
        path.unlink()
    elif evaluation == "corrupt":
        path.write_bytes(b"{")
    read_evaluation = Mock()
    monkeypatch.setattr("app.scoring.loader.load_evaluation_record", read_evaluation)

    assert load_run(store, session_id, run.run_id)[1].run_id == run.run_id
    assert score_leads(store, session_id, new_leads(4), run_id=run.run_id).model_version == (
        f"{run.run_id} (v1.0)"
    )
    read_evaluation.assert_not_called()


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"{", id="invalid-json"),
        pytest.param(b'{"private-sentinel":"\xff"}', id="invalid-utf8"),
        pytest.param(b"[]", id="non-object"),
        pytest.param(None, id="directory-at-evaluation-path"),
    ],
)
def test_authoritative_malformed_evaluation_never_falls_back(
    store, session_id, authoritative_selection, monkeypatch, content
):
    path, _ = authoritative_selection
    if content is None:
        path.unlink()
        path.mkdir()
    else:
        path.write_bytes(content)
    load_binary = Mock()
    monkeypatch.setattr("app.scoring.loader.joblib.load", load_binary)

    with pytest.raises(SessionCorrupted, match="saved model selection is damaged") as error:
        load_run(store, session_id)
    load_binary.assert_not_called()
    assert "private-sentinel" not in str(error.value)


def test_authoritative_unreadable_evaluation_never_falls_back(
    store, session_id, authoritative_selection, monkeypatch
):
    read_evaluation = Mock(side_effect=PermissionError("private-sentinel"))
    load_binary = Mock()
    monkeypatch.setattr("app.scoring.loader.load_evaluation_record", read_evaluation)
    monkeypatch.setattr("app.scoring.loader.joblib.load", load_binary)
    with pytest.raises(SessionCorrupted, match="saved model selection is damaged") as error:
        load_run(store, session_id)
    read_evaluation.assert_called_once_with(store, session_id)
    load_binary.assert_not_called()
    assert error.value.__cause__ is None and error.value.__suppress_context__


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda data: data.pop("selected_run_id"), id="missing-selected-id"),
        pytest.param(lambda data: data.pop("selected_model"), id="missing-selected-model"),
        pytest.param(lambda data: data.update(schema_version=True), id="boolean-version"),
        pytest.param(lambda data: data.update(schema_version=2), id="unsupported-version"),
        pytest.param(lambda data: data.update(test_evaluation_count=True), id="boolean-count"),
        pytest.param(lambda data: data.update(seed=True), id="boolean-seed"),
        pytest.param(lambda data: data.update(seed="42"), id="string-seed"),
        pytest.param(lambda data: data.update(selected_run_id=17), id="non-string-id"),
        pytest.param(lambda data: data.update(selected_run_id="../private"), id="unsafe-id"),
        pytest.param(
            lambda data: data.update(
                selected_run_id="../private",
                run_ids=["../private"],
                models=[dict(data["models"][0], run_id="../private")],
            ),
            id="unsafe-id-throughout-cohort",
        ),
        pytest.param(lambda data: data.update(selected_run_id=None), id="null-id-with-winner"),
        pytest.param(lambda data: data.update(selected_model=None), id="null-model-with-winner"),
        pytest.param(lambda data: data.update(selection_basis="test"), id="wrong-basis"),
        pytest.param(lambda data: data.update(selection_basis=1), id="integer-basis"),
        pytest.param(lambda data: data.update(selection_basis=None), id="null-basis"),
        pytest.param(
            lambda data: data.update(selection_basis=["validation_selection"]), id="list-basis"
        ),
        pytest.param(lambda data: data.update(primary_metric="__unknown"), id="invalid-metric"),
        pytest.param(lambda data: data.update(primary_metric="roc_auc"), id="metric-mismatch"),
        pytest.param(lambda data: data.update(seed=43), id="seed-mismatch"),
        pytest.param(lambda data: data.update(split_strategy="group"), id="split-mismatch"),
        pytest.param(lambda data: data.update(run_ids=[]), id="missing-cohort-member"),
        pytest.param(
            lambda data: data["run_ids"].extend(data["run_ids"]), id="duplicate-cohort-id"
        ),
        pytest.param(lambda data: data["models"].extend(data["models"]), id="duplicate-model-id"),
        pytest.param(
            lambda data: data["models"][0].update(split_artifact_ref=7), id="numeric-split-ref"
        ),
        pytest.param(
            lambda data: data["models"][0].update(split_artifact_ref="C:/private/split.json"),
            id="absolute-split-ref",
        ),
        pytest.param(
            lambda data: data["models"][0].update(
                split_artifact_ref="runs/run_lr_foreign123/split.json"
            ),
            id="foreign-split-ref",
        ),
        pytest.param(
            lambda data: data["models"][0].update(
                split_artifact_ref=data["models"][0]["split_artifact_ref"].replace("/", "\\")
            ),
            id="noncanonical-split-ref",
        ),
        pytest.param(
            lambda data: data["models"].append(
                {
                    "model_name": "tabpfn",
                    "status": "skipped",
                    "run_id": None,
                    "split_artifact_ref": data["models"][0]["split_artifact_ref"],
                }
            ),
            id="skipped-with-split-ref",
        ),
        pytest.param(
            lambda data: data.update(selected_model="xgboost"), id="winner-model-mismatch"
        ),
    ],
)
def test_authoritative_invalid_fields_are_rejected_before_joblib(
    store, session_id, authoritative_selection, monkeypatch, change
):
    path, data = authoritative_selection
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    load_binary = Mock()
    monkeypatch.setattr("app.scoring.loader.joblib.load", load_binary)

    with pytest.raises(SessionCorrupted, match="saved model selection is damaged"):
        load_run(store, session_id)
    load_binary.assert_not_called()


@pytest.mark.parametrize(
    ("selection_fixture", "different_basis"),
    [
        pytest.param("legacy_authoritative_selection", "validation_selection", id="legacy-record"),
        pytest.param("authoritative_selection", "validation", id="selection-set-record"),
    ],
)
def test_authoritative_basis_mismatch_is_rejected_before_joblib(
    store, session_id, request, monkeypatch, selection_fixture, different_basis
):
    path, data = request.getfixturevalue(selection_fixture)
    record = load_experiment_record(store, session_id, data["selected_run_id"])
    assert record.selection_basis == data["selection_basis"] != different_basis
    data["selection_basis"] = different_basis
    path.write_text(json.dumps(data), encoding="utf-8")
    load_binary = Mock()
    monkeypatch.setattr("app.scoring.loader.joblib.load", load_binary)

    with pytest.raises(SessionCorrupted, match="saved model selection is damaged"):
        load_run(store, session_id)
    load_binary.assert_not_called()


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("wrong_record_model", "saved model selection is damaged"),
        ("not_winner", "saved model selection is damaged"),
        ("wrong_test_count", "saved model selection is damaged"),
        ("missing_test_metrics", "saved model selection is damaged"),
        ("unsupported_model", "saved model version is unsupported"),
        ("calibrated_score", "inconsistent calibration records"),
        ("missing_summary_ref", "saved model selection is damaged"),
        ("missing_experiment_ref", "saved model selection is damaged"),
        ("missing_metadata_ref", "invalid split artifact reference"),
    ],
)
def test_authoritative_selected_record_is_validated_before_joblib(
    store, session_id, authoritative_selection, monkeypatch, fault, message
):
    path, data = authoritative_selection
    run_dir = path.parent / data["selected_run_id"]
    record_path = run_dir / "experiment_record.json"
    metadata_path = run_dir / "metadata.json"
    record = json.loads(record_path.read_bytes())
    metadata = json.loads(metadata_path.read_bytes())
    if fault == "wrong_record_model":
        record["model_name"] = "xgboost"
    elif fault == "not_winner":
        record["selected_for_test"] = False
    elif fault == "wrong_test_count":
        record["test_evaluation_count"] = 0
    elif fault == "missing_test_metrics":
        record["test_metrics"] = None
    elif fault == "unsupported_model":
        record["model_name"] = metadata["model_type"] = data["selected_model"] = "tabpfn"
        data["models"][0]["model_name"] = "tabpfn"
    elif fault == "calibrated_score":
        record["score_type"] = metadata["score_type"] = "calibrated"
        metadata["calibration_method"] = "uncalibrated"
    elif fault == "missing_summary_ref":
        data["models"][0].pop("split_artifact_ref")
    elif fault == "missing_experiment_ref":
        record["split_artifact_ref"] = None
    else:
        metadata["split_artifact_ref"] = None
    path.write_text(json.dumps(data), encoding="utf-8")
    record_path.write_text(json.dumps(record), encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    load_binary = Mock()
    monkeypatch.setattr("app.scoring.loader.joblib.load", load_binary)
    with pytest.raises(SessionCorrupted, match=message):
        load_run(store, session_id)
    load_binary.assert_not_called()


def test_authoritative_missing_run_never_falls_back(
    store, session_id, authoritative_selection, run, monkeypatch
):
    path, data = authoritative_selection
    missing_id = "run_lr_missing123"
    assert missing_id != run.run_id
    data["selected_run_id"] = missing_id
    data["run_ids"] = [missing_id]
    data["models"][0]["run_id"] = missing_id
    data["models"][0]["split_artifact_ref"] = f"runs/{missing_id}/split.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    load_binary = Mock()
    monkeypatch.setattr("app.scoring.loader.joblib.load", load_binary)
    with pytest.raises(SessionCorrupted, match="selection references a missing training run"):
        load_run(store, session_id)
    load_binary.assert_not_called()


def test_authoritative_corrupt_binary_never_falls_back(store, session_id, authoritative_selection):
    path, data = authoritative_selection
    (path.parent / data["selected_run_id"] / "model.joblib").write_bytes(b"not a saved model")
    with pytest.raises(SessionCorrupted, match="unreadable model or pipeline"):
        load_run(store, session_id)


def test_unpublished_marked_singleton_is_never_an_implicit_winner(store, session_id):
    publication = _publish_training_selection(store, session_id, "logistic_regression")
    winner = publication["selected_run_id"]
    expected_ref = f"runs/{winner}/split.json"
    bundle, record = load_run(store, session_id)
    assert bundle.metadata.split_artifact_ref == record.split_artifact_ref == expected_ref
    store.resolve_in_session(session_id, RUNS_DIRNAME, EVALUATION_FILENAME).unlink()

    for resolve in (select_run_id, load_run):
        with pytest.raises(ValidationFailed, match="No selected model is recorded"):
            resolve(store, session_id)
    assert load_run(store, session_id, winner)[1] == record


@pytest.mark.parametrize(
    ("metadata_ref", "experiment_ref", "error"),
    [
        ("canonical", None, "invalid split artifact reference"),
        ("runs/../split.json", "runs/../split.json", "invalid split artifact reference"),
        ("canonical", 19, "experiment record is damaged"),
        (["canonical"], "canonical", "metadata file is damaged"),
    ],
)
def test_explicit_run_validates_split_references(
    store, session_id, run, metadata_ref, experiment_ref, error, monkeypatch
):
    for name, reference in (
        ("metadata.json", metadata_ref),
        ("experiment_record.json", experiment_ref),
    ):
        path = run.run_dir / name
        payload = json.loads(path.read_bytes())
        payload["split_artifact_ref"] = (
            f"runs/{run.run_id}/split.json" if reference == "canonical" else reference
        )
        path.write_text(json.dumps(payload), encoding="utf-8")
    load_binary = Mock()
    monkeypatch.setattr("app.scoring.loader.joblib.load", load_binary)
    with pytest.raises(SessionCorrupted, match=error):
        load_run(store, session_id, run.run_id)
    load_binary.assert_not_called()


@pytest.mark.parametrize(("model_name", "seed"), [("logistic_regression", 2), ("xgboost", 3)])
def test_authoritative_calibrated_winner_scores_via_saved_calibrator(
    store, model_name, seed, monkeypatch
):
    # This synthetic dataset produces genuinely calibrated winners through the production job.
    session_id = store.create(to_csv_bytes(make_leads(seed=seed))).session_id
    selection = _publish_training_selection(store, session_id, model_name)
    winner = selection["selected_run_id"]
    alternate = build_model_run(store, session_id)
    assert winner != alternate.run_id
    assert selection["selection_basis"] == "validation_selection"
    assert select_run_id(store, session_id) == winner
    record = load_experiment_record(store, session_id, winner)
    metadata = load_run_metadata(store, session_id, winner)
    assert record.selection_basis == selection["selection_basis"]
    assert record.score_type == metadata.score_type == "calibrated"
    assert store.resolve_in_session(session_id, RUNS_DIRNAME, winner, "calibrator.joblib").is_file()
    bundle, _ = load_run(store, session_id)
    assert bundle.calibrator.method == metadata.calibration_method
    leads = new_leads(8)
    matrix = bundle.pipeline.transform(leads[metadata.input_columns])
    direct = load_calibrator(store, session_id, winner).calibrate(
        bundle.model.predict_proba(matrix)[:, 1]
    )
    implicit = score_leads(store, session_id, leads, factor_rows=0)
    explicit = score_leads(store, session_id, leads, run_id=winner, factor_rows=0)
    assert implicit == explicit
    assert implicit.model_version == f"{winner} (v1.0)"
    assert implicit.score_kind == "calibrated_probability"
    np.testing.assert_array_equal(
        [lead.row_index for lead in implicit.leads], np.lexsort((np.arange(len(leads)), -direct))
    )
    np.testing.assert_array_equal(
        [lead.score for lead in implicit.leads], direct[[lead.row_index for lead in implicit.leads]]
    )
    if model_name == "logistic_regression":
        explained = score_leads(store, session_id, leads)
        assert any(lead.top_factors for lead in explained.leads)
        assert [lead.model_copy(update={"top_factors": []}) for lead in explained.leads] == (
            implicit.leads
        )
        validation = load_validation_rows(store, session_id, winner)[metadata.input_columns]
        local = explain_local(store, session_id, 0)
        raw = bundle.model.predict_proba(bundle.pipeline.transform(validation.iloc[[0]]))[:, 1]
        assert local.context.provenance == "persisted"
        assert local.context.score_kind == "calibrated_probability"
        assert local.score == raw[0]
        assert local.calibrated_probability == bundle.calibrator.calibrate(raw)[0]


@pytest.fixture
def calibrated_lr_winner(store):
    session_id = store.create(to_csv_bytes(make_leads(seed=2))).session_id
    publication = _publish_training_selection(store, session_id, "logistic_regression")
    return session_id, publication["selected_run_id"]


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("missing", "calibrator file is missing"),
        ("corrupt", "calibrator file is damaged"),
        ("copied", "calibrator does not belong"),
        ("version", "calibrator uses an unsupported schema version"),
        ("method", "calibrator method does not match"),
        ("record", "inconsistent calibration records"),
        ("wrong-estimator", "incompatible fitted estimator"),
        ("unfitted-estimator", "incompatible fitted estimator"),
    ],
)
def test_required_calibrator_fails_closed(store, calibrated_lr_winner, fault, message):
    session_id, winner = calibrated_lr_winner
    build_model_run(store, session_id)
    run_dir = store.resolve_in_session(session_id, RUNS_DIRNAME, winner)
    path = run_dir / "calibrator.joblib"
    if fault == "missing":
        path.unlink()
    elif fault == "corrupt":
        path.write_bytes(b"private-sentinel")
    elif fault == "copied":
        other_session = store.create(to_csv_bytes(make_leads(seed=2))).session_id
        other = _publish_training_selection(store, other_session, "logistic_regression")
        other_path = store.resolve_in_session(
            other_session, RUNS_DIRNAME, other["selected_run_id"], "calibrator.joblib"
        )
        path.write_bytes(other_path.read_bytes())
    elif fault == "record":
        record_path = run_dir / "experiment_record.json"
        record = json.loads(record_path.read_bytes())
        record["calibration"]["selected_method"] = "isotonic"
        record_path.write_text(json.dumps(record), encoding="utf-8")
    else:
        calibrator = joblib.load(path)
        if fault == "version":
            calibrator.schema_version = 2
        elif fault == "method":
            calibrator.method = "isotonic"
        elif fault == "wrong-estimator":
            calibrator.estimator = RandomForestClassifier(n_estimators=1).fit(
                [[-1.0], [-0.5], [0.5], [1.0]], [0, 0, 1, 1]
            )
        else:
            calibrator.estimator = LogisticRegression()
        joblib.dump(calibrator, path)

    with pytest.raises(SessionCorrupted, match=message) as error:
        score_leads(store, session_id, new_leads(4), factor_rows=0)
    assert error.value.__cause__ is None and "private-sentinel" not in str(error.value)


@pytest.mark.parametrize(
    "values",
    [np.zeros((4, 1)), np.zeros(3), np.full(4, np.nan), np.full(4, 1.1)],
    ids=["matrix", "row-count", "nonfinite", "range"],
)
def test_invalid_calibrated_scores_fail_before_factors(
    store, calibrated_lr_winner, values, monkeypatch
):
    session_id, _ = calibrated_lr_winner
    monkeypatch.setattr(ProbabilityCalibrator, "calibrate", Mock(return_value=values))
    recover = Mock()
    monkeypatch.setattr("app.scoring.score.historical_validation", recover)
    with pytest.raises(SessionCorrupted, match="calibrator returned invalid probabilities"):
        score_leads(store, session_id, new_leads(4))
    recover.assert_not_called()


def test_calibrator_execution_failure_is_not_an_optional_factor_failure(
    store, calibrated_lr_winner, monkeypatch
):
    session_id, _ = calibrated_lr_winner
    failing = Mock(side_effect=RuntimeError("private-calibration-sentinel"))
    monkeypatch.setattr(ProbabilityCalibrator, "calibrate", failing)
    recover = Mock()
    monkeypatch.setattr("app.scoring.score.historical_validation", recover)
    with pytest.raises(SessionCorrupted, match="calibrator could not score") as error:
        score_leads(store, session_id, new_leads(4))
    assert error.value.__cause__ is None and error.value.__suppress_context__
    assert "private-calibration-sentinel" not in str(error.value)
    recover.assert_not_called()


@pytest.mark.parametrize(
    ("seed", "score_kind"),
    [(1, "relative_score"), (3, "calibrated_probability")],
)
def test_random_forest_winner_and_explicit_override(store, seed, score_kind):
    session_id = store.create(to_csv_bytes(make_leads(seed=seed))).session_id
    winner = _publish_training_selection(store, session_id, "random_forest")["selected_run_id"]
    alternate = build_model_run(store, session_id, model_name="random_forest", seed=41)
    leads = new_leads(16)
    result = score_leads(store, session_id, leads, factor_rows=0)
    assert select_run_id(store, session_id) == winner
    assert result.model_version == f"{winner} (v1.0)"
    assert result.score_kind == score_kind
    explicit = score_leads(store, session_id, leads, run_id=alternate.run_id, factor_rows=0)
    assert explicit.model_version == f"{alternate.run_id} (v1.0)"
    assert explicit.score_kind == "relative_score"
    for run_id, scored in ((winner, result), (alternate.run_id, explicit)):
        directory = store.resolve_in_session(session_id, RUNS_DIRNAME, run_id)
        fitted = joblib.load(directory / "model.joblib")
        pipeline = joblib.load(directory / "pipeline.joblib")
        expected = fitted.predict_proba(pipeline.transform(leads[pipeline.feature_names_in_]))[:, 1]
        if scored.score_kind == "calibrated_probability":
            expected = load_calibrator(store, session_id, run_id).calibrate(expected)
        positions = [lead.row_index for lead in scored.leads]
        np.testing.assert_array_equal(positions, np.lexsort((np.arange(len(leads)), -expected)))
        np.testing.assert_array_equal([lead.score for lead in scored.leads], expected[positions])


@pytest.mark.parametrize(("model_name", "seed"), [("random_forest", 2), ("xgboost", 3)])
def test_saved_isotonic_ranks_ties_by_input_position(store, model_name, seed):
    session_id = store.create(to_csv_bytes(make_leads(seed=seed))).session_id
    # Lower the isolated fixture's threshold so A3 evaluates and selects a real isotonic fit.
    run = build_model_run(
        store, session_id, model_name=model_name, calibrate=True, isotonic_min_rows=2
    )
    bundle, _ = load_run(store, session_id)
    assert bundle.calibrator.method == "isotonic"
    leads = new_leads(60)
    raw = bundle.model.predict_proba(bundle.pipeline.transform(leads[run.metadata.input_columns]))
    calibrated = load_calibrator(store, session_id, run.run_id).calibrate(raw[:, 1])
    expected_order = np.lexsort((np.arange(len(leads)), -calibrated))
    raw_tiebreak_order = np.lexsort((np.arange(len(leads)), -raw[:, 1], -calibrated))
    assert not np.array_equal(expected_order, raw_tiebreak_order)
    result = score_leads(store, session_id, leads, factor_rows=0)
    assert result.score_kind == "calibrated_probability"
    np.testing.assert_array_equal([lead.row_index for lead in result.leads], expected_order)
    np.testing.assert_array_equal([lead.score for lead in result.leads], calibrated[expected_order])
    explained = score_leads(store, session_id, leads, factor_rows=3)
    assert any(lead.top_factors for lead in explained.leads[:3])
    assert [lead.model_copy(update={"top_factors": []}) for lead in explained.leads] == result.leads


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("estimators_", [], "no fitted trees"),
        ("classes_", np.array([1, 0]), "unexpected class contract"),
        ("n_outputs_", 2, "unexpected class contract"),
        ("n_features_in_", 1, "unexpected feature width"),
    ],
)
def test_random_forest_loader_checks_fitted_artifact(store, session_id, field, value, message):
    run = build_model_run(store, session_id, model_name="random_forest")
    path = run.run_dir / "model.joblib"
    model = joblib.load(path)
    setattr(model, field, value)
    joblib.dump(model, path)
    with pytest.raises(SessionCorrupted, match=message):
        load_run(store, session_id, run.run_id)


@pytest.mark.parametrize(
    ("model_name", "features"),
    [
        pytest.param("xgboost", None, id="xgboost-weighted"),
        pytest.param("random_forest", None, id="random_forest-mixed"),
        pytest.param("random_forest", ["company_size", "noise"], id="random_forest-numeric"),
        pytest.param("random_forest", ["industry", "lead_source"], id="random_forest-categorical"),
    ],
)
def test_tree_shap_saved_artifact_matches_base_output(store, model_name, features):
    session_id = store.create(to_csv_bytes(make_leads(seed=2))).session_id
    run = build_model_run(
        store, session_id, model_name=model_name, features=features, calibrate=True
    )
    bundle, record = load_run(store, session_id, run.run_id)
    if model_name == "xgboost":
        assert record.class_imbalance.scale_pos_weight > 1
        assert bundle.calibrator is not None
    leads = new_leads(20)
    leads.loc[0, "industry"] = "unseen"
    leads.loc[1, "industry"] = pd.NA
    leads["company_size"] = leads["company_size"].astype(float)
    leads.loc[2, "company_size"] = np.nan
    rows = leads[bundle.metadata.input_columns]
    matrix = bundle.pipeline.transform(rows)
    result = compute_tree_grouped_shap(bundle, rows)
    repeated = compute_tree_grouped_shap(bundle, rows)
    single = compute_tree_grouped_shap(bundle, rows.iloc[:1])
    assert single.base_value == repeated.base_value == result.base_value
    np.testing.assert_array_equal(single.values, result.values[:1])
    np.testing.assert_array_equal(repeated.values, result.values)

    explainer = shap.TreeExplainer(
        bundle.model, model_output="raw", feature_perturbation="tree_path_dependent"
    )
    encoded = explainer.shap_values(matrix, approximate=False, check_additivity=True)
    base = np.asarray(explainer.expected_value)
    if model_name == "random_forest":
        assert encoded.shape == (*matrix.shape, 2) and base.shape == (2,)
        encoded, base = encoded[:, :, 1], base[1]
        outputs = bundle.model.predict_proba(matrix)[:, 1]
        atol, rtol = 1e-10, 0
    else:
        assert encoded.shape == matrix.shape and base.shape == ()
        outputs = bundle.model.predict(matrix, output_margin=True)
        atol, rtol = 1e-5, 1e-6
    assert result.base_value == base
    for column, actual in zip(result.columns, result.values.T, strict=True):
        indexes = [
            bundle.metadata.feature_groups[name] == column
            for name in bundle.metadata.feature_names_out
        ]
        np.testing.assert_allclose(actual, encoded[:, indexes].sum(axis=1, dtype=np.float64))
    for values in (encoded, result.values):
        np.testing.assert_allclose(
            base + values.sum(axis=1, dtype=np.float64), outputs, atol=atol, rtol=rtol
        )


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("shape", "invalid feature contributions"),
        ("baseline", "invalid base value"),
        ("nonfinite", "invalid feature contributions"),
        ("margin-shape", "invalid explanation scores"),
        ("additivity", "do not match the base model output"),
    ],
)
def test_xgboost_tree_shap_rejects_bad_attributions(
    store, session_id, xgboost_run, monkeypatch, fault, message
):
    bundle, _ = load_run(store, session_id, xgboost_run.run_id)
    matrix = np.zeros((2, len(bundle.metadata.feature_names_out)))
    base = np.array([0.0]) if fault == "baseline" else 0.0
    if fault == "shape":
        matrix = matrix[:, :-1]
    elif fault == "nonfinite":
        matrix[0, 0] = np.nan
    predict = Mock(return_value=np.full((2, 1) if fault == "margin-shape" else 2, 1.0))
    monkeypatch.setattr(bundle.model, "predict", predict)
    explainer = SimpleNamespace(shap_values=Mock(return_value=matrix), expected_value=base)
    construct = Mock(return_value=explainer)
    monkeypatch.setattr(shap, "TreeExplainer", construct)
    with pytest.raises(SessionCorrupted, match=message):
        compute_tree_grouped_shap(bundle, new_leads(2))
    construct.assert_called_once_with(
        bundle.model, model_output="raw", feature_perturbation="tree_path_dependent"
    )
    assert explainer.shap_values.call_args.kwargs == {
        "approximate": False,
        "check_additivity": True,
    }


@pytest.mark.parametrize("basis", ["validation_selection", "validation"], ids=["new", "legacy"])
@pytest.mark.parametrize("inconsistent", [False, True], ids=["all-skipped", "inconsistent"])
def test_authoritative_all_skipped_never_selects_an_older_run(
    store, session_id, run, inconsistent, basis, tmp_path, monkeypatch
):
    cache = tmp_path / "empty_tabpfn_cache"
    cache.mkdir()
    monkeypatch.setenv("TABPFN_MODEL_CACHE_DIR", str(cache))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    factory = Mock(side_effect=AssertionError("No TabPFN model should be initialized"))
    monkeypatch.setattr("app.ml.train.create_tabpfn_v2_classifier", factory)
    data = _publish_training_selection(store, session_id, "tabpfn")
    factory.assert_not_called()
    assert not any(cache.iterdir())
    assert data["selection_basis"] == "validation_selection"
    assert data["selected_run_id"] is None
    assert data["selected_model"] is None
    assert data["run_ids"] == []
    assert data["models"][0]["status"] == "skipped"
    if basis != data["selection_basis"] or inconsistent:
        data["selection_basis"] = basis
        if inconsistent:
            data["test_evaluation_count"] = 1
        save_evaluation_record(store, session_id, data)
    if inconsistent:
        with pytest.raises(SessionCorrupted, match="saved model selection is damaged"):
            load_run(store, session_id)
    else:
        with pytest.raises(
            ValidationFailed, match="No model was selected by the latest training job"
        ):
            load_run(store, session_id)
    assert load_run(store, session_id, run.run_id)[1].run_id == run.run_id


# Ordered parsed CSV positions captured by executing 7a309e6's temporary_prepare_split
# with the data, target, feature order and seed below. Neither current splitter is the oracle.
_HISTORICAL_ROWS = {
    32: (
        [30, 25, 10, 16, 23, 17, 31, 9, 12, 7, 26, 11, 24, 20, 0, 13, 2, 19],
        [21, 6, 14, 8, 3, 29],
        [22, 18, 27, 5, 28, 15],
    ),
    12: ([7, 6, 3, 11, 10, 8], [0, 5], [9, 2]),
}


@pytest.fixture
def historical_lr_run(store, request):
    row_count = getattr(request, "param", 32)
    train, valid, test = _HISTORICAL_ROWS[row_count]
    indices = np.arange(row_count)
    target = np.where(indices % 2 == 0, "won", "lost")
    raw = pd.DataFrame(
        {
            "noise": indices % 7,
            "converted": target,
            "industry": np.resize(["health", "retail", "tech"], row_count),
            "company_size": 20 + indices + np.where(target == "won", 40, 0),
        }
    )
    raw.loc[[1, 4], "converted"] = None
    data = to_csv_bytes(raw)
    session_id = store.create(data).session_id
    frame = parse_csv(data)
    features = ["industry", "company_size", "noise"]
    model_inputs = frame[features]
    y = (frame["converted"] == "won").to_numpy(dtype=np.int64)
    split = PreparedSplit(
        X_train=model_inputs.iloc[train].reset_index(drop=True),
        X_valid=model_inputs.iloc[valid].reset_index(drop=True),
        X_test=model_inputs.iloc[test].reset_index(drop=True),
        y_train=y[train],
        y_valid=y[valid],
        y_test=y[test],
        train_indices=train,
        valid_indices=valid,
        test_indices=test,
        split_strategy="stratified",
        split_class_balance={
            name: {"0": int(np.sum(y[rows] == 0)), "1": int(np.sum(y[rows] == 1))}
            for name, rows in (("train", train), ("valid", valid), ("test", test))
        },
        input_columns=features,
        input_dtypes={name: str(model_inputs[name].dtype) for name in features},
        excluded_columns=[],
        numeric_columns=["company_size", "noise"],
        categorical_columns=["industry"],
        target_column="converted",
        positive_label="won",
        classes=[0, 1],
        seed=17,
        warnings=[
            "Using temporary stratified 60/20/20 split adapter until A2 splitting "
            "(T-016) is merged.",
            "Dropped 2 row(s) with missing target values.",
        ],
    )
    trained = train_logistic_regression_run(
        split,
        temporary_build_preprocessor(
            "logistic_regression", split.numeric_columns, split.categorical_columns
        ),
        dataset=DatasetFingerprint(
            sha256=hashlib.sha256(data).hexdigest(), rows=len(frame), columns=len(frame.columns)
        ),
        prediction_moment="before first demo",
        primary_metric="pr_auc",
        k=None,
    )
    run_dir = save_run_artifacts(
        store,
        session_id,
        trained.run_id,
        model=trained.model,
        pipeline=trained.pipeline,
        metadata=trained.metadata,
        experiment_record=trained.experiment_record,
    )
    (run_dir / "metadata.json").write_text(
        trained.metadata.model_dump_json(exclude={"calibration_method"}), encoding="utf-8"
    )
    (run_dir / "experiment_record.json").write_text(
        trained.experiment_record.model_dump_json(exclude={"calibration"}), encoding="utf-8"
    )
    return session_id, frame, split


@pytest.mark.parametrize("historical_lr_run", [32, 12], ids=["regular", "small"], indirect=True)
def test_legacy_lr_replay_matches_historical_row_order(store, historical_lr_run, monkeypatch):
    session_id, frame, reference = historical_lr_run
    bundle, record = load_run(store, session_id)
    assert "calibration_method" not in bundle.metadata.model_fields_set
    assert record.selection_basis == "validation"
    assert set(record.split_class_balance) == {"train", "valid", "test"}
    if len(frame) == 12:
        assert len(reference.X_valid) == 2
        with pytest.raises(ValidationFailed, match="calibration and selection sets"):
            temporary_prepare_split(
                frame,
                target_column="converted",
                positive_label="won",
                confirmed_features=reference.input_columns,
                seed=reference.seed,
            )
    current_split = Mock(side_effect=AssertionError("legacy replay invoked the current splitter"))
    monkeypatch.setattr("app.scoring.loader.temporary_prepare_split", current_split)

    rebuilt = rebuild_split(store, session_id, bundle, record)

    current_split.assert_not_called()
    assert rebuilt.split_class_balance == record.split_class_balance
    assert rebuilt.cal_indices is None and rebuilt.sel_indices is None
    for part in ("train", "valid", "test"):
        positions = getattr(rebuilt, f"{part}_indices")
        assert positions == getattr(reference, f"{part}_indices")
        actual = getattr(rebuilt, f"X_{part}")
        pd.testing.assert_frame_equal(actual, getattr(reference, f"X_{part}"))
        raw_targets = frame.iloc[positions]["converted"]
        assert raw_targets.notna().all()
        np.testing.assert_array_equal(getattr(rebuilt, f"y_{part}"), raw_targets == "won")


def test_legacy_lr_explanations_and_factors_use_saved_features_and_rows(
    store, historical_lr_run, monkeypatch
):
    session_id, frame, reference = historical_lr_run
    session = store.load(session_id)
    updated = SessionConfigResponse(
        session_id=session_id,
        updated_at=session.created_at,
        target_column="converted",
        positive_label="lost",
        prediction_moment="later",
        confirmed_features=["noise"],
        group_column="industry",
    )
    store.save_metadata(session.model_copy(update={"config": updated.model_dump(mode="json")}))
    bundle, _ = load_run(store, session_id)
    valid = reference.X_valid
    global_result = explain_global(store, session_id)
    assert global_result.disclaimer == CAUSAL_DISCLAIMER
    assert [(item.feature, item.mean_abs_contribution) for item in global_result.features] == (
        global_importance(bundle, valid, valid)
    )
    assert {item.feature for item in global_result.features} == set(reference.input_columns)

    row_index = 1
    expected = local_contributions(bundle, valid, valid.iloc[[row_index]])
    local_result = explain_local(store, session_id, row_index)
    assert local_result.row_index == row_index
    assert local_result.disclaimer == CAUSAL_DISCLAIMER
    assert local_result.score == expected["score"]
    assert local_result.base_value == expected["base_value"]
    assert [item.model_dump() for item in local_result.contributions] == expected["contributions"]

    leads = frame.loc[:, reference.input_columns].iloc[:8]
    compute = Mock(wraps=compute_grouped_shap)
    monkeypatch.setattr("app.scoring.score.compute_grouped_shap", compute)
    without_factors = score_leads(store, session_id, leads, factor_rows=0)
    with_factors = score_leads(store, session_id, leads, factor_rows=3)
    compute.assert_called_once()
    pd.testing.assert_frame_equal(compute.call_args.args[1], reference.X_valid)
    assert any(lead.top_factors for lead in with_factors.leads[:3])
    assert all(not lead.top_factors for lead in with_factors.leads[3:])
    assert [lead.model_copy(update={"top_factors": []}) for lead in with_factors.leads] == (
        without_factors.leads
    )

    dataset_path = store.dataset_path(session_id)
    dataset_path.write_bytes(dataset_path.read_bytes() + b"\n")
    with pytest.raises(SessionCorrupted, match="dataset has changed"):
        explain_local(store, session_id, row_index)
    unavailable = score_leads(store, session_id, leads, factor_rows=3)
    assert unavailable.leads == without_factors.leads
    assert [(finding.code, finding.severity) for finding in unavailable.warnings] == [
        ("TOP_FACTORS_UNAVAILABLE", Severity.INFO)
    ]


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda counts: counts.pop("test"), id="missing-part"),
        pytest.param(lambda counts: counts.update(extra={"0": 1, "1": 1}), id="extra-part"),
        pytest.param(lambda counts: counts["valid"].update({"0": 1}), id="incorrect-count"),
        pytest.param(lambda counts: counts["valid"].pop("1"), id="missing-class"),
        pytest.param(lambda counts: counts["valid"].update({"0": True}), id="malformed-count"),
    ],
)
def test_legacy_lr_replay_rejects_invalid_class_counts(store, historical_lr_run, change):
    session_id, _, _ = historical_lr_run
    bundle, record = load_run(store, session_id)
    tampered = record.model_copy(deep=True)
    change(tampered.split_class_balance)
    with pytest.raises(SessionCorrupted, match="split could not be reproduced"):
        rebuild_split(store, session_id, bundle, tampered)


def test_legacy_lr_replay_rejects_unknown_outer_split_provenance(store, historical_lr_run):
    session_id, _, _ = historical_lr_run
    bundle, record = load_run(store, session_id)
    tampered = record.model_copy(update={"warnings": []})
    with pytest.raises(SessionCorrupted, match="split could not be reproduced"):
        rebuild_split(store, session_id, bundle, tampered)


def test_rebuilt_split_matches_training_split(store, session_id, run):
    bundle, record = load_run(store, session_id)
    assert set(record.split_class_balance) == {"train", "valid", "test", "calibration", "selection"}
    rebuilt = rebuild_split(store, session_id, bundle, record)
    assert rebuilt.valid_indices == run.split.valid_indices
    assert rebuilt.X_valid.equals(run.split.X_valid)
    assert rebuilt.cal_indices == run.split.cal_indices
    assert rebuilt.sel_indices == run.split.sel_indices


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda counts: counts["selection"].update({"1": 999}), id="wrong-inner-count"),
        pytest.param(lambda counts: counts["calibration"].pop("1"), id="partial-inner-count"),
        pytest.param(lambda counts: counts.update(calibration=None), id="malformed-inner-counts"),
        pytest.param(lambda counts: counts.pop("selection"), id="missing-selection"),
        pytest.param(lambda counts: counts.pop("calibration"), id="missing-calibration"),
        pytest.param(
            lambda counts: (counts.pop("calibration"), counts.pop("selection")),
            id="truncated-to-outer-counts",
        ),
    ],
)
def test_current_lr_replay_rejects_incomplete_or_incorrect_counts(
    store, session_id, run, monkeypatch, change
):
    bundle, record = load_run(store, session_id)
    tampered = record.model_copy(deep=True)
    change(tampered.split_class_balance)
    legacy = Mock(side_effect=AssertionError("current replay invoked the legacy splitter"))
    monkeypatch.setattr("app.scoring.loader._replay_legacy_lr_split", legacy)
    with pytest.raises(SessionCorrupted, match="split could not be reproduced"):
        rebuild_split(store, session_id, bundle, tampered)
    legacy.assert_not_called()


def test_current_lr_replay_does_not_retry_splitter_failure(store, session_id, run, monkeypatch):
    bundle, record = load_run(store, session_id)
    current = Mock(side_effect=ValidationFailed("Current split failed."))
    legacy = Mock(side_effect=AssertionError("current replay invoked the legacy splitter"))
    monkeypatch.setattr("app.scoring.loader.temporary_prepare_split", current)
    monkeypatch.setattr("app.scoring.loader._replay_legacy_lr_split", legacy)
    with pytest.raises(SessionCorrupted, match="split could not be reproduced"):
        rebuild_split(store, session_id, bundle, record)
    current.assert_called_once()
    legacy.assert_not_called()


def test_split_that_cannot_be_reproduced_is_refused(store, session_id, run):
    bundle, record = load_run(store, session_id)
    tampered = record.model_copy(update={"split_class_balance": {"train": {"0": 1, "1": 1}}})
    with pytest.raises(SessionCorrupted):
        rebuild_split(store, session_id, bundle, tampered)


def test_rebuild_split_rejects_changed_dataset_with_same_rows(store, session_id, run):
    bundle, record = load_run(store, session_id, run.run_id)
    path = store.dataset_path(session_id)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(SessionCorrupted, match="dataset has changed"):
        rebuild_split(store, session_id, bundle, record)


@pytest.mark.parametrize("strategy", ["group", "chronological"])
def test_rebuild_split_rejects_different_strategy(store, session_id, run, strategy, monkeypatch):
    bundle, record = load_run(store, session_id, run.run_id)
    tampered = record.model_copy(update={"split_strategy": strategy})
    stratified_split = Mock(side_effect=AssertionError("unsupported strategy must not stratify"))
    monkeypatch.setattr("app.scoring.loader.temporary_prepare_split", stratified_split)
    with pytest.raises(SessionCorrupted, match="split could not be reproduced"):
        rebuild_split(store, session_id, bundle, tampered)
    stratified_split.assert_not_called()


# --- validation of the new-leads file ----------------------------------------------------
def test_missing_column_is_rejected(bundle):
    with pytest.raises(ValidationFailed):
        validate_scoring_frame(new_leads().drop(columns=["industry"]), bundle)


def test_empty_file_is_rejected(bundle):
    with pytest.raises(ValidationFailed):
        validate_scoring_frame(new_leads().iloc[0:0], bundle)


def test_text_in_numeric_column_is_rejected(bundle):
    df = new_leads(10).astype({"company_size": object})
    sensitive_value = "private-invalid-numeric-cell"
    df.loc[0, "company_size"] = sensitive_value
    with pytest.raises(ValidationFailed, match="must be numeric") as error:
        validate_scoring_frame(df, bundle)
    assert sensitive_value not in str(error.value)


@pytest.mark.parametrize("value", [np.inf, -np.inf, "+Infinity", "-Infinity"])
def test_numeric_infinity_is_rejected_before_transform(store, session_id, run, monkeypatch, value):
    leads = new_leads(3).astype({"company_size": object})
    leads.loc[0, "company_size"] = value
    monkeypatch.setattr(
        "sklearn.compose.ColumnTransformer.transform",
        lambda *args: pytest.fail("invalid inputs must not reach preprocessing"),
    )
    with pytest.raises(ValidationFailed, match="finite numbers: company_size") as error:
        score_leads(store, session_id, leads, run_id=run.run_id)
    assert str(error.value) == "These columns must contain finite numbers: company_size."


def test_missing_numeric_input_is_preserved_for_imputation(bundle):
    leads = new_leads(3).astype({"company_size": "Float64"})
    leads.loc[0, "company_size"] = pd.NA
    frame, _ = validate_scoring_frame(leads, bundle)
    assert pd.isna(frame.loc[0, "company_size"])
    result = score_frame(frame, bundle)
    assert len(result.scores) == len(leads) and np.isfinite(result.scores).all()


def test_unseen_category_warns_and_extra_column_is_info(bundle):
    df = new_leads(10).assign(crm_note="x")
    df.loc[0, "industry"] = "space"
    _, findings = validate_scoring_frame(df, bundle)
    by_code = {f.code: f for f in findings}
    assert by_code["UNSEEN_CATEGORY"].severity == Severity.WARNING
    assert by_code["UNSEEN_CATEGORY"].column == "industry"
    assert by_code["EXTRA_COLUMN"].severity == Severity.INFO
    assert all("space" not in f.message and "space" not in f.title for f in findings)


@pytest.mark.parametrize("column", ["company_size", "extra_column"])
def test_scoring_frame_rejects_duplicate_required_and_extra_columns(bundle, column):
    leads = new_leads(3).assign(extra_column="unused")
    duplicated = pd.concat([leads, leads[[column]]], axis=1)
    with pytest.raises(ValidationFailed, match="unique column names") as error:
        validate_scoring_frame(duplicated, bundle)
    assert error.value.code == "VALIDATION_ERROR"
    assert error.value.status_code == 422


def test_scoring_frame_accepts_unique_columns(bundle):
    leads = new_leads(3).assign(extra_column="unused")
    frame, findings = validate_scoring_frame(leads, bundle)
    pd.testing.assert_frame_equal(frame, leads[bundle.metadata.input_columns])
    assert [(finding.code, finding.column) for finding in findings] == [
        ("EXTRA_COLUMN", "extra_column")
    ]


# --- scoring -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("component", "method", "message"),
    [
        ("pipeline", "transform", "could not transform"),
        ("model", "predict_proba", "could not score"),
    ],
)
@pytest.mark.parametrize("controlled", [False, True])
def test_scoring_library_failure_is_safe(
    bundle, monkeypatch, component, method, message, controlled
):
    frame, _ = validate_scoring_frame(new_leads(2), bundle)
    sensitive_value = "private-scoring-cell category.csv"
    existing_error = ValidationFailed("The scoring request is invalid.")

    def fail(*args):
        if controlled:
            raise existing_error
        raise RuntimeError(sensitive_value)

    monkeypatch.setattr(getattr(bundle, component), method, fail)
    if controlled:
        with pytest.raises(ValidationFailed) as error:
            score_frame(frame, bundle)
        assert error.value is existing_error
    else:
        with pytest.raises(SessionCorrupted, match=message) as error:
            score_frame(frame, bundle)
        assert error.value.__cause__ is None and error.value.__suppress_context__
        assert sensitive_value not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize("malformation", ["rows", "columns", "one-dimension"])
def test_scoring_rejects_incompatible_transformed_matrix(bundle, monkeypatch, malformation):
    frame, _ = validate_scoring_frame(new_leads(2), bundle)
    matrix = bundle.pipeline.transform(frame)
    if malformation == "rows":
        matrix = matrix[:1]
    elif malformation == "columns":
        matrix = matrix[:, :-1]
    else:
        matrix = matrix[:, 0]
    monkeypatch.setattr(bundle.pipeline, "transform", lambda frame: matrix)
    monkeypatch.setattr(
        bundle.model, "predict_proba", lambda matrix: pytest.fail("incompatible matrix")
    )

    with pytest.raises(SessionCorrupted, match="incompatible matrix"):
        score_frame(frame, bundle)


@pytest.mark.parametrize(
    "probabilities",
    [
        [0.2, 0.8],
        [[0.2, 0.8]],
        [[0.2, 0.8, 0.0], [0.4, 0.6, 0.0]],
        [[0.2, 0.8], [np.nan, 0.6]],
        [[0.2, 0.8], [0.4, np.inf]],
        [[0.2, 0.8], [-0.1, 1.1]],
        [[0.2, 0.8], [0.4, 0.5]],
    ],
    ids=["one-dimension", "row-count", "extra-class", "nan", "infinity", "range", "row-sum"],
)
def test_scoring_rejects_invalid_probabilities(bundle, monkeypatch, probabilities):
    frame, _ = validate_scoring_frame(new_leads(2), bundle)
    monkeypatch.setattr(bundle.model, "predict_proba", lambda matrix: np.array(probabilities))
    with pytest.raises(SessionCorrupted, match="invalid binary probabilities"):
        score_frame(frame, bundle)


def test_scoring_passes_sparse_matrix_to_predictor_without_densifying(bundle, monkeypatch):
    frame, _ = validate_scoring_frame(new_leads(2), bundle)
    sparse = csr_matrix(bundle.pipeline.transform(frame))
    predict_proba = bundle.model.predict_proba

    def predict_sparse(matrix):
        assert matrix is sparse
        return predict_proba(matrix)

    monkeypatch.setattr(bundle.pipeline, "transform", lambda frame: sparse)
    monkeypatch.setattr(bundle.model, "predict_proba", predict_sparse)
    assert np.isfinite(score_frame(frame, bundle).scores).all()


def test_scoring_preserves_exact_ties_and_distinct_near_ties(bundle, monkeypatch):
    frame, _ = validate_scoring_frame(new_leads(4), bundle)
    scores = np.array([0.5, 0.8, 0.5, np.nextafter(0.5, 1.0)])
    probabilities = np.column_stack((1 - scores, scores))
    monkeypatch.setattr(bundle.model, "predict_proba", lambda matrix: probabilities)
    result = score_frame(frame, bundle)
    assert result.order.tolist() == [1, 3, 0, 2]
    np.testing.assert_array_equal(result.scores, scores)


@pytest.mark.parametrize("method", ["uncalibrated", "platt", "isotonic"])
def test_dense_duplicate_scores_are_exact_at_both_inference_stages(
    store, session_id, run, bundle, tmp_path, monkeypatch, method
):
    leads = new_leads(13).reset_index(drop=True)
    leads.iloc[12] = leads.iloc[0]
    leads.index = np.arange(100, 113)  # The response must use upload positions, not index labels.
    raw = np.linspace(0.1, 0.3, 13)
    raw[0] = 0.37601825621528545
    raw[12] = np.nextafter(raw[0], 1.0)
    expected_raw = raw.copy()
    expected_raw[12] = raw[0]

    def predict(matrix):
        assert matrix.shape == (13, len(bundle.metadata.feature_names_out))
        np.testing.assert_array_equal(matrix[0], matrix[12])
        return np.column_stack((1 - raw, raw))

    predictor = Mock(side_effect=predict)
    monkeypatch.setattr(bundle.model, "predict_proba", predictor)
    expected = expected_raw
    if method != "uncalibrated":
        fit_scores = np.array([0.1, 0.2, 0.5, 0.8])
        fit_labels = [0, 0, 1, 1]
        if method == "platt":
            logits = np.log(fit_scores / (1 - fit_scores)).reshape(-1, 1)
            estimator = LogisticRegression().fit(logits, fit_labels)
        else:
            estimator = IsotonicRegression(out_of_bounds="clip").fit(fit_scores, fit_labels)
        path = tmp_path / "calibrator.joblib"
        joblib.dump(ProbabilityCalibrator(method=method, estimator=estimator), path)
        calibrator = joblib.load(path)
        fitted_calibrate = calibrator.calibrate
        expected = fitted_calibrate(expected_raw)
        expected[12] = expected[0]

        def calibrate_with_tail_drift(scores):
            calibrated = fitted_calibrate(scores)
            calibrated[12] = np.nextafter(calibrated[0], 1.0)
            return calibrated

        calibrated_predict = Mock(side_effect=calibrate_with_tail_drift)
        monkeypatch.setattr(calibrator, "calibrate", calibrated_predict)
        bundle = replace(
            bundle,
            calibrator=calibrator,
            metadata=bundle.metadata.model_copy(
                update={"score_type": "calibrated", "calibration_method": method}
            ),
        )
    observed_raw = Mock(wraps=calibrate_scores)
    monkeypatch.setattr("app.scoring.score.calibrate_scores", observed_raw)
    record = load_experiment_record(store, session_id, run.run_id)
    monkeypatch.setattr("app.scoring.score.load_run", lambda *_: (bundle, record))
    result = score_leads(store, session_id, leads, factor_rows=0)

    predictor.assert_called_once()
    observed_raw.assert_called_once()
    np.testing.assert_array_equal(observed_raw.call_args.args[1], expected_raw)
    if method != "uncalibrated":
        calibrated_predict.assert_called_once()
        np.testing.assert_array_equal(calibrated_predict.call_args.args[0], expected_raw)
    assert result.scored_count == len(result.leads) == 13
    order = np.lexsort((np.arange(13), -expected))
    assert [row.row_index for row in result.leads] == order.tolist()
    assert [row.row_index for row in result.leads if row.row_index in (0, 12)] == [0, 12]
    np.testing.assert_array_equal([row.score for row in result.leads], expected[order])


@pytest.mark.parametrize(
    ("positions", "representatives"),
    [
        ([0, 1, 2, 1, 0], [0, 1, 2, 1, 0]),
        ([0, 0, 0], [0, 0, 0]),
        ([0, 1, 2], [0, 1, 2]),
        ([0], [0]),
    ],
    ids=["multiple-groups", "all-identical", "all-distinct", "single-row"],
)
def test_dense_score_groups_preserve_full_batch(bundle, monkeypatch, positions, representatives):
    frame, _ = validate_scoring_frame(new_leads(3).iloc[positions], bundle)
    matrix = np.asfortranarray(bundle.pipeline.transform(frame))
    raw = np.linspace(0.1, 0.9, len(frame))

    def predict(batch):
        assert batch is matrix
        return np.column_stack((1 - raw, raw))

    predictor = Mock(side_effect=predict)
    monkeypatch.setattr(bundle.pipeline, "transform", lambda _: matrix)
    monkeypatch.setattr(bundle.model, "predict_proba", predictor)
    monkeypatch.setattr("app.scoring.score.hash", lambda _: 0, raising=False)
    scored = score_frame(frame, bundle)
    predictor.assert_called_once()
    assert scored.score_kind == "relative_score"
    expected = raw[representatives]
    np.testing.assert_array_equal(scored.scores, expected)
    np.testing.assert_array_equal(scored.order, np.lexsort((np.arange(len(frame)), -expected)))


def test_scoring_retains_duplicate_inputs_with_original_positions(store, session_id, run):
    leads = new_leads(2)
    leads = pd.concat([leads, leads.iloc[[0]]])
    result = score_leads(store, session_id, leads, run_id=run.run_id)
    assert result.scored_count == len(result.leads) == len(leads)
    assert [lead.rank for lead in result.leads] == [1, 2, 3]
    assert sorted(lead.row_index for lead in result.leads) == [0, 1, 2]
    expected = sorted(result.leads, key=lambda lead: (-lead.score, lead.row_index))
    assert result.leads == expected


def test_score_frame_is_deterministic_and_sorted(bundle):
    frame, _ = validate_scoring_frame(new_leads(), bundle)
    a, b = score_frame(frame, bundle), score_frame(frame, bundle)
    assert np.array_equal(a.order, b.order)
    assert (np.diff(a.scores[a.order]) <= 1e-12).all()
    assert a.score_kind == "relative_score"
    assert sorted(a.order.tolist()) == list(range(len(frame)))


def test_scoring_never_refits_the_pipeline(bundle):
    scaler = bundle.pipeline.named_transformers_["num"].named_steps["scaler"]
    before = scaler.mean_.copy()
    frame, _ = validate_scoring_frame(
        new_leads(30).assign(company_size=lambda d: d.company_size * 50), bundle
    )
    score_frame(frame, bundle)
    assert np.array_equal(before, scaler.mean_)


def test_score_leads_returns_a_ranked_result(store, session_id, run):
    result = score_leads(store, session_id, new_leads())
    assert result.scored_count == 60 and len(result.leads) == 60
    assert [lead.rank for lead in result.leads] == list(range(1, 61))
    assert sorted(lead.row_index for lead in result.leads) == list(range(60))
    scores = [lead.score for lead in result.leads]
    assert scores == sorted(scores, reverse=True)
    assert result.score_kind == "relative_score"  # never presented as a probability
    assert result.model_name == "logistic_regression"
    assert result.leads[0].top_factors and not result.leads[-1].top_factors
    assert all("tech" not in f and "ref" not in f for f in result.leads[0].top_factors)  # no values


def test_score_leads_is_deterministic(store, session_id, run):
    a = score_leads(store, session_id, new_leads())
    b = score_leads(store, session_id, new_leads())
    assert a.model_dump() == b.model_dump()


def test_ranking_survives_unavailable_factors(store, session_id, run, monkeypatch, caplog):
    sensitive_value = "private-cell private-category upload.csv C:/private/path"

    def boom(*args, **kwargs):
        raise RuntimeError(sensitive_value)

    monkeypatch.setattr("app.scoring.score.compute_grouped_shap", boom)
    result = score_leads(store, session_id, new_leads(20))
    assert len(result.leads) == 20
    assert any(f.code == "TOP_FACTORS_UNAVAILABLE" for f in result.warnings)
    assert result.score_kind == "relative_score"
    assert all(np.isfinite(lead.score) for lead in result.leads)
    assert [lead.rank for lead in result.leads] == list(range(1, 21))
    events = [entry for entry in caplog.records if entry.name == "app.scoring.score"]
    assert [entry.getMessage() for entry in events] == ["Scoring top factors are unavailable."]
    assert events[0].exc_info is None
    assert all(part not in caplog.text for part in sensitive_value.split())


# --- XGBoost saved artifacts and relative scoring --------------------------------------
@pytest.fixture
def xgboost_run(store, session_id):
    return build_model_run(store, session_id, model_name="xgboost", run_id="run_xgb_fixture0001")


@pytest.mark.parametrize(
    "features",
    [
        pytest.param(["company_size", "industry", "noise", "lead_source"], id="mixed"),
        pytest.param(["noise", "company_size"], id="numeric"),
        pytest.param(["lead_source", "industry"], id="categorical"),
    ],
)
def test_xgboost_saved_run_scores_match_direct_inference(
    store, features, monkeypatch, record_property
):
    training = make_leads()
    training["converted"] = training["converted"].map({0: "lost", 1: "won"})
    session_id = store.create(to_csv_bytes(training)).session_id
    run = build_model_run(
        store,
        session_id,
        positive_label="won",
        features=features,
        run_id="run_xgb_fixture0001",
        model_name="xgboost",
    )
    if "company_size" in features and "industry" in features:
        later_run = build_model_run(store, session_id, positive_label="won", features=features)
        assert load_run(store, session_id, later_run.run_id)[1].run_id == later_run.run_id

    bundle, record = load_run(store, session_id, run.run_id)
    assert bundle.metadata.input_columns == features
    assert bundle.metadata.feature_names_out == run.metadata.feature_names_out
    assert bundle.metadata.feature_groups == run.metadata.feature_groups
    assert bundle.metadata.positive_label == "won"
    assert bundle.metadata.classes == [0, 1]
    np.testing.assert_array_equal(
        run.split.y_valid,
        (training["converted"].iloc[run.split.valid_indices] == "won").to_numpy(dtype=int),
    )
    assert record.model_version == "1.0"
    assert record.score_type == "relative"

    leads = new_leads().loc[:, features[::-1]].copy()
    if "company_size" in features:
        leads["company_size"] = leads["company_size"].astype(float)
        leads.loc[1, "company_size"] = np.nan
    if "industry" in features:
        leads.loc[2, "industry"] = pd.NA
        leads.loc[3, "industry"] = "unseen-industry"
    leads = pd.concat([leads, leads.iloc[[0]]])

    saved_pipeline = joblib.load(run.run_dir / "pipeline.joblib")
    saved_model = joblib.load(run.run_dir / "model.joblib")
    probabilities = saved_model.predict_proba(saved_pipeline.transform(leads[features]))
    assert probabilities.shape == (len(leads), 2)
    row_sum_error = float(np.abs(probabilities.sum(axis=1, dtype=np.float64) - 1.0).max())
    record_property("xgboost_float64_row_sum_error", row_sum_error)
    assert row_sum_error <= PROBABILITY_SUM_TOLERANCE

    fit = Mock(side_effect=AssertionError("Scoring must never fit a pipeline."))
    fit_transform = Mock(side_effect=AssertionError("Scoring must never fit a pipeline."))
    monkeypatch.setattr(ColumnTransformer, "fit", fit)
    monkeypatch.setattr(ColumnTransformer, "fit_transform", fit_transform)
    result = score_leads(store, session_id, leads, run_id=run.run_id, factor_rows=0)
    repeat = score_leads(store, session_id, leads, run_id=run.run_id, factor_rows=0)
    fit.assert_not_called()
    fit_transform.assert_not_called()
    assert result == repeat
    assert result.model_name == "xgboost"
    assert result.model_version == f"{run.run_id} (v1.0)"
    assert result.score_kind == "relative_score"
    assert result.scored_count == len(leads)
    assert [lead.rank for lead in result.leads] == list(range(1, len(leads) + 1))
    by_position = sorted(result.leads, key=lambda lead: lead.row_index)
    assert [lead.row_index for lead in by_position] == list(range(len(leads)))
    np.testing.assert_array_equal([lead.score for lead in by_position], probabilities[:, 1])
    assert result.leads == sorted(result.leads, key=lambda lead: (-lead.score, lead.row_index))
    assert by_position[0].score == by_position[-1].score
    assert by_position[0].rank < by_position[-1].rank
    assert ("UNSEEN_CATEGORY" in {finding.code for finding in result.warnings}) == (
        "industry" in features
    )


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("wrong_estimator", "fitted model does not match"),
        ("unfitted", "malformed fitted artifacts"),
        ("wrapper_objective", "unsupported objective"),
        ("booster_objective", "unsupported objective"),
        ("class_count", "unexpected class contract"),
        ("feature_width", "unexpected feature width"),
    ],
)
def test_xgboost_loader_rejects_incompatible_estimator(
    store, session_id, xgboost_run, fault, message
):
    path = xgboost_run.run_dir / "model.joblib"
    model = joblib.load(path)
    if fault == "wrong_estimator":
        model = SimpleNamespace(classes_=model.classes_)
    elif fault == "unfitted":
        model = XGBClassifier()
    elif fault == "wrapper_objective":
        model.objective = "binary:logitraw"
    elif fault == "booster_objective":
        model.get_booster().set_param({"objective": "binary:logitraw"})
        assert model.objective == "binary:logistic"
    elif fault == "class_count":
        model.n_classes_ = 3
    elif fault == "feature_width":
        pipeline = joblib.load(xgboost_run.run_dir / "pipeline.joblib")
        matrix = pipeline.transform(xgboost_run.split.X_train)
        model.fit(matrix[:, :-1], xgboost_run.split.y_train)
    joblib.dump(model, path)

    with pytest.raises(SessionCorrupted, match=message):
        load_run(store, session_id, xgboost_run.run_id)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("scaled", "unsupported transformer layout"),
        ("numeric_imputer", "incompatible numeric imputation"),
        ("unfitted_categorical_imputer", "malformed fitted artifacts"),
        ("categorical_encoder", "incompatible categorical preprocessing"),
    ],
)
def test_xgboost_loader_rejects_incompatible_pipeline(
    store, session_id, xgboost_run, fault, message
):
    path = xgboost_run.run_dir / "pipeline.joblib"
    if fault == "scaled":
        lr_run = build_model_run(store, session_id)
        pipeline = joblib.load(lr_run.run_dir / "pipeline.joblib")
    else:
        pipeline = joblib.load(path)
        if fault == "numeric_imputer":
            pipeline.named_transformers_["num"].named_steps["imputer"].strategy = "mean"
        elif fault == "unfitted_categorical_imputer":
            del pipeline.named_transformers_["cat"].named_steps["imputer"].statistics_
        else:
            pipeline.named_transformers_["cat"].named_steps["encoder"].handle_unknown = "error"
    joblib.dump(pipeline, path)

    with pytest.raises(SessionCorrupted, match=message):
        load_run(store, session_id, xgboost_run.run_id)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("model_version", "saved model version is unsupported"),
        ("schema_version", "unsupported schema version"),
        ("run_identity", "inconsistent artifacts"),
        ("unsupported_model", "saved model version is unsupported"),
        ("calibrated_score", "inconsistent calibration records"),
        ("calibrator_file", "unexpected calibrator"),
    ],
)
def test_xgboost_loader_rejects_unsupported_records_before_joblib(
    store, session_id, xgboost_run, monkeypatch, fault, message
):
    metadata_path = xgboost_run.run_dir / "metadata.json"
    record_path = xgboost_run.run_dir / "experiment_record.json"
    metadata = json.loads(metadata_path.read_bytes())
    record = json.loads(record_path.read_bytes())
    if fault == "model_version":
        record["model_version"] = "2.0"
    elif fault == "schema_version":
        metadata["schema_version"] = 2
    elif fault == "run_identity":
        record["run_id"] = "run_xgb_wrong"
    elif fault == "unsupported_model":
        metadata["model_type"] = record["model_name"] = "tabpfn"
    elif fault == "calibrated_score":
        metadata["score_type"] = record["score_type"] = "calibrated"
    elif fault == "calibrator_file":
        (xgboost_run.run_dir / "calibrator.joblib").touch()
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    record_path.write_text(json.dumps(record), encoding="utf-8")
    load_binary = Mock()
    monkeypatch.setattr("app.scoring.loader.joblib.load", load_binary)

    with pytest.raises(SessionCorrupted, match=message):
        load_run(store, session_id, xgboost_run.run_id)
    load_binary.assert_not_called()


def test_lr_factors_use_exact_persisted_validation_background(store, session_id, monkeypatch):
    run = build_model_run(store, session_id, persist_split=True)
    frame = parse_csv(store.dataset_path(session_id).read_bytes())
    expected = frame.iloc[run.split.valid_indices][run.metadata.input_columns]
    compute = Mock(wraps=compute_grouped_shap)
    monkeypatch.setattr("app.scoring.score.compute_grouped_shap", compute)
    replay = Mock(side_effect=AssertionError("Persisted validation must take precedence."))
    monkeypatch.setattr("app.explain.history.rebuild_split", replay)

    result = score_leads(store, session_id, new_leads(8), factor_rows=3)

    replay.assert_not_called()
    compute.assert_called_once()
    pd.testing.assert_frame_equal(compute.call_args.args[1], expected)
    assert set(expected.index).isdisjoint(run.split.test_indices)
    assert any(lead.top_factors for lead in result.leads[:3])
    assert all(not lead.top_factors for lead in result.leads[3:])
    assert not any(finding.code == "TOP_FACTORS_UNAVAILABLE" for finding in result.warnings)


@pytest.mark.parametrize("damage", ["invalid-json", "incompatible-seed"])
def test_lr_factors_fail_closed_on_damaged_split(store, session_id, monkeypatch, damage):
    run = build_model_run(store, session_id, persist_split=True)
    leads = new_leads(8)
    baseline = score_leads(store, session_id, leads, factor_rows=0)
    split_path = run.run_dir / "split.json"
    if damage == "invalid-json":
        split_path.write_text("{broken", encoding="utf-8")
    else:
        saved = json.loads(split_path.read_bytes())
        saved["seed"] += 1
        split_path.write_text(json.dumps(saved), encoding="utf-8")
    replay, compute = Mock(), Mock()
    monkeypatch.setattr("app.explain.history.rebuild_split", replay)
    monkeypatch.setattr("app.scoring.score.compute_grouped_shap", compute)

    result = score_leads(store, session_id, leads, factor_rows=3)

    replay.assert_not_called()
    compute.assert_not_called()
    assert result.model_dump(exclude={"warnings"}) == baseline.model_dump(exclude={"warnings"})
    assert result.warnings[:-1] == baseline.warnings
    assert result.warnings[-1].code == "TOP_FACTORS_UNAVAILABLE"
    assert result.warnings[-1].severity == Severity.INFO


@pytest.mark.parametrize("model_name", ["logistic_regression", "xgboost", "random_forest"])
def test_scoring_skips_unrequested_factors(store, session_id, monkeypatch, caplog, model_name):
    run = build_model_run(store, session_id, model_name=model_name)
    recover = Mock()
    explain = Mock()
    tree = Mock()
    monkeypatch.setattr("app.scoring.score.historical_validation", recover)
    monkeypatch.setattr("app.scoring.score.compute_grouped_shap", explain)
    monkeypatch.setattr(shap, "TreeExplainer", tree)

    result = score_leads(store, session_id, new_leads(8), run_id=run.run_id, factor_rows=0)

    recover.assert_not_called()
    explain.assert_not_called()
    tree.assert_not_called()
    assert result.scored_count == 8
    assert result.score_kind == "relative_score"
    assert all(not lead.top_factors for lead in result.leads)
    assert not any(finding.code == "TOP_FACTORS_UNAVAILABLE" for finding in result.warnings)
    assert not [entry for entry in caplog.records if entry.name == "app.scoring.score"]


@pytest.mark.parametrize("model_name", ["xgboost", "random_forest"])
def test_tree_scoring_factors_follow_calibrated_ranks_without_historical_reads(
    store, monkeypatch, model_name
):
    session_id = store.create(to_csv_bytes(make_leads(seed=2))).session_id
    run = build_model_run(store, session_id, model_name=model_name, calibrate=True)
    bundle, _ = load_run(store, session_id)
    leads = new_leads(24)
    leads.loc[0, "industry"] = "unseen"
    initial = score_leads(store, session_id, leads, factor_rows=0)
    duplicated_position = initial.leads[0].row_index
    leads = pd.concat([leads, leads.iloc[[duplicated_position]]])
    disabled = score_leads(store, session_id, leads, factor_rows=0)
    assert disabled.score_kind == "calibrated_probability"

    dataset_path = store.dataset_path(session_id)
    original_open = Path.open

    def forbid_historical_read(path, *args, **kwargs):
        if path == dataset_path:
            raise AssertionError("Tree scoring factors tried to open the historical CSV.")
        return original_open(path, *args, **kwargs)

    recover = Mock(side_effect=AssertionError("Tree factors tried to recover validation rows."))
    monkeypatch.setattr(Path, "open", forbid_historical_read)
    monkeypatch.setattr("app.scoring.score.historical_validation", recover)
    default = score_leads(store, session_id, leads, run_id=run.run_id)
    limited = score_leads(store, session_id, leads, factor_rows=2)
    recover.assert_not_called()
    positions = [lead.row_index for lead in disabled.leads[:20]]
    expected = compute_tree_grouped_shap(bundle, leads.iloc[positions])
    labels = [_factor_labels(values, expected.columns) for values in expected.values]
    assert any(labels)
    for result, limit in ((default, 20), (limited, 2)):
        assert result.score_kind == disabled.score_kind
        scores_without_factors = [
            lead.model_copy(update={"top_factors": []}) for lead in result.leads
        ]
        assert scores_without_factors == disabled.leads
        assert [lead.top_factors for lead in result.leads[:limit]] == labels[:limit]
        assert all(not lead.top_factors for lead in result.leads[limit:])
        assert not any(finding.code == "TOP_FACTORS_UNAVAILABLE" for finding in result.warnings)
    by_position = {lead.row_index: lead for lead in default.leads}
    original, duplicate = by_position[duplicated_position], by_position[len(leads) - 1]
    assert original.score == duplicate.score and original.rank < duplicate.rank
    assert duplicate.rank <= 20 and original.top_factors == duplicate.top_factors


def test_factor_labels_order_by_magnitude_and_name_and_suppress_zero():
    assert _factor_labels(np.array([-2.0, 3.0, 2.0, 1.0]), ["z", "b", "a", "m"]) == [
        "b: raises score",
        "a: raises score",
        "z: lowers score",
    ]
    assert _factor_labels(np.array([0.0, -2.0, 1e-10]), ["a", "b", "c"]) == ["b: lowers score"]


def test_tree_scoring_factor_failure_discards_the_whole_batch(
    store, session_id, monkeypatch, caplog
):
    run = build_model_run(store, session_id, model_name="random_forest")
    leads = new_leads(8)
    disabled = score_leads(store, session_id, leads, run_id=run.run_id, factor_rows=0)
    labels = Mock(side_effect=[["first"], RuntimeError("private-factor-sentinel")])
    monkeypatch.setattr("app.scoring.score._factor_labels", labels)
    failed = score_leads(store, session_id, leads, run_id=run.run_id, factor_rows=3)
    assert labels.call_count == 2
    assert failed.leads == disabled.leads
    assert failed.score_kind == disabled.score_kind
    assert [(finding.code, finding.severity) for finding in failed.warnings] == [
        ("TOP_FACTORS_UNAVAILABLE", Severity.INFO)
    ]
    assert "private-factor-sentinel" not in failed.model_dump_json() + caplog.text


# --- uploads -----------------------------------------------------------------------------
def test_new_leads_upload_roundtrip_and_id_check(store, session_id):
    data = to_csv_bytes(new_leads(5))
    upload_id = save_new_leads(store, session_id, data)
    assert UPLOAD_ID_RE.fullmatch(upload_id)
    assert read_new_leads(store, session_id, upload_id) == data
    for bad in ("../x", "a" * 31, "G" * 32):
        with pytest.raises(ValidationFailed):
            read_new_leads(store, session_id, bad)
    with pytest.raises(ValidationFailed):
        read_new_leads(store, session_id, "0" * 32)


# --- SHAP --------------------------------------------------------------------------------
def test_shap_is_additive_in_log_odds(run, bundle):
    rows = run.split.X_valid
    result = compute_grouped_shap(bundle, run.split.X_valid, rows)
    matrix = bundle.pipeline.transform(rows)
    margin = bundle.model.decision_function(matrix)
    assert len(rows) > 1
    np.testing.assert_allclose(
        result.base_value + result.values.sum(axis=1), margin, rtol=0, atol=1e-6
    )
    background = bundle.pipeline.transform(run.split.X_valid)
    raw_values = shap.LinearExplainer(bundle.model, background).shap_values(matrix)
    assert raw_values.shape[1] > result.values.shape[1]
    np.testing.assert_allclose(
        result.values.sum(axis=1), raw_values.sum(axis=1), rtol=0, atol=1e-10
    )


@pytest.mark.parametrize(
    "malformation",
    ["rows", "width", "ambiguous", "nan", "infinity", "base-vector", "base-text", "base-infinity"],
)
def test_shap_rejects_malformed_explainer_output(run, bundle, monkeypatch, malformation):
    rows = run.split.X_valid.iloc[:2]
    values = np.zeros((len(rows), len(bundle.metadata.feature_names_out)))
    base = 0.0
    if malformation == "rows":
        values = values[:1]
    elif malformation == "width":
        values = values[:, :-1]
    elif malformation == "ambiguous":
        values = [values, values]
    elif malformation == "nan":
        values[0, 0] = np.nan
    elif malformation == "infinity":
        values[0, 0] = np.inf
    elif malformation == "base-vector":
        base = [0.0]
    elif malformation == "base-text":
        base = "private-base-value"
    elif malformation == "base-infinity":
        base = np.inf
    fake = SimpleNamespace(shap_values=lambda matrix: values, expected_value=base)
    monkeypatch.setattr("app.explain.shap_explain.shap.LinearExplainer", lambda *args: fake)

    message = "invalid base value" if malformation.startswith("base-") else "invalid feature"
    with pytest.raises(SessionCorrupted, match=message) as error:
        compute_grouped_shap(bundle, run.split.X_valid, rows)
    assert "private-base-value" not in str(error.value)


def test_shap_rejects_empty_requests_and_invalid_background(run, bundle):
    valid = run.split.X_valid
    with pytest.raises(ValidationFailed, match="Explanation rows"):
        compute_grouped_shap(bundle, valid, valid.iloc[:0])
    with pytest.raises(SessionCorrupted, match="invalid explanation background"):
        compute_grouped_shap(bundle, valid.iloc[:0], valid.iloc[:1])


@pytest.mark.parametrize("block", ["rows", "background"])
def test_shap_rejects_incompatible_pipeline_matrix(run, bundle, monkeypatch, block):
    transform = bundle.pipeline.transform

    def malformed_transform(frame):
        matrix = transform(frame)
        if block == "rows" and len(frame) == 1:
            return matrix[:, :-1]
        if block == "background" and len(frame) > 1:
            return matrix[:-1]
        return matrix

    monkeypatch.setattr(bundle.pipeline, "transform", malformed_transform)
    with pytest.raises(SessionCorrupted, match="incompatible explanation matrix"):
        compute_grouped_shap(bundle, run.split.X_valid, run.split.X_valid.iloc[:1])


@pytest.mark.parametrize(
    ("stage", "message"),
    [
        ("preprocessing", "could not prepare explanation rows"),
        ("shap", "SHAP could not explain"),
        ("prediction", "could not score the explanation row"),
    ],
)
def test_shap_controls_library_errors_without_sensitive_details(
    run, bundle, monkeypatch, stage, message
):
    sensitive_details = "private-cell private-category upload.csv C:/private/artifact"

    def fail(*args):
        raise RuntimeError(sensitive_details)

    if stage == "preprocessing":
        monkeypatch.setattr(bundle.pipeline, "transform", fail)
    elif stage == "shap":
        monkeypatch.setattr("app.explain.shap_explain.shap.LinearExplainer", fail)
    else:
        monkeypatch.setattr(bundle.model, "predict_proba", fail)

    with pytest.raises(SessionCorrupted, match=message) as error:
        local_contributions(bundle, run.split.X_valid, run.split.X_valid.iloc[:1])
    assert error.value.__cause__ is None and error.value.__suppress_context__
    formatted = "".join(traceback.format_exception(error.value))
    assert all(value not in formatted for value in sensitive_details.split())


def test_global_groups_dummies_and_is_deterministic(run, bundle):
    a = global_importance(bundle, run.split.X_valid, run.split.X_valid)
    b = global_importance(bundle, run.split.X_valid, run.split.X_valid)
    assert a == b
    assert {name for name, _ in a} == set(bundle.metadata.input_columns)  # one per ORIGINAL column
    assert [v for _, v in a] == sorted((v for _, v in a), reverse=True)
    grouped = compute_grouped_shap(bundle, run.split.X_valid, run.split.X_valid)
    expected = dict(zip(grouped.columns, np.abs(grouped.values).mean(axis=0), strict=True))
    assert dict(a) == expected


def test_noise_ranks_below_signal(run, bundle):
    names = [n for n, _ in global_importance(bundle, run.split.X_valid, run.split.X_valid)]
    assert names.index("noise") > names.index("industry")


@pytest.mark.parametrize(
    ("explain", "args"),
    [
        pytest.param(explain_global, (), id="global"),
        pytest.param(explain_local, (0,), id="local"),
    ],
)
@pytest.mark.parametrize(
    "model_name",
    ["xgboost", "random_forest"],
)
def test_historical_tree_explanations_reject_before_split_or_shap(
    store, session_id, monkeypatch, explain, args, model_name
):
    run = build_model_run(store, session_id, model_name=model_name)
    rebuild = Mock()
    transform = Mock()
    linear_explainer = Mock()
    tree_explainer = Mock()
    monkeypatch.setattr("app.explain.history.rebuild_split", rebuild)
    monkeypatch.setattr(ColumnTransformer, "transform", transform)
    monkeypatch.setattr(shap, "LinearExplainer", linear_explainer)
    monkeypatch.setattr(shap, "TreeExplainer", tree_explainer)

    message = "require a verified saved validation split"
    with pytest.raises(ValidationFailed, match=message):
        explain(store, session_id, *args, run_id=run.run_id)

    rebuild.assert_not_called()
    transform.assert_not_called()
    linear_explainer.assert_not_called()
    tree_explainer.assert_not_called()


def test_explain_global_matches_the_schema(store, session_id, run):
    result = explain_global(store, session_id)
    assert result.method == "shap" and result.disclaimer == CAUSAL_DISCLAIMER
    assert {f.feature for f in result.features} == set(run.metadata.input_columns)
    assert result.plot["data"][0]["type"] == "bar"
    assert len(result.plot["data"][0]["x"]) == len(result.features)
    assert all(np.isfinite(f.mean_abs_contribution) for f in result.features)


def test_explain_local_matches_the_schema_and_adds_up(store, session_id, run):
    result = explain_local(store, session_id, 0)
    assert result.row_index == 0 and result.disclaimer == CAUSAL_DISCLAIMER
    assert 0.0 < result.score < 1.0
    assert len(result.contributions) <= 10
    bundle, _ = load_run(store, session_id)
    row = run.split.X_valid.iloc[[0]]
    raw = local_contributions(bundle, run.split.X_valid, row, top_n=10)
    logit = np.log(raw["score"] / (1 - raw["score"]))
    assert abs(raw["base_value"] + raw["contribution_sum"] - logit) < 1e-6
    grouped = compute_grouped_shap(bundle, run.split.X_valid, row)
    matrix = bundle.pipeline.transform(row)
    expected_score = bundle.model.predict_proba(matrix)[0, 1]
    assert result.base_value == grouped.base_value
    assert result.score == expected_score
    grouped_by_feature = dict(zip(grouped.columns, grouped.values[0], strict=True))
    for contribution in result.contributions:
        assert contribution.contribution == grouped_by_feature[contribution.feature]


def test_local_shap_rejects_probabilities_that_do_not_sum_to_one(run, bundle, monkeypatch):
    valid = run.split.X_valid
    monkeypatch.setattr(bundle.model, "predict_proba", lambda matrix: np.array([[0.2, 0.6]]))

    with pytest.raises(SessionCorrupted, match="invalid explanation score"):
        local_contributions(bundle, valid, valid.iloc[:1])


@pytest.mark.parametrize("bad", [-1, 10_000, 0.5])
def test_explain_local_rejects_rows_outside_the_validation_set(store, session_id, run, bad):
    with pytest.raises(ValidationFailed):
        explain_local(store, session_id, bad)


def test_leaky_column_dominates_global(store):
    session_id = store.create(to_csv_bytes(make_leads(leaky=True))).session_id
    run = build_model_run(store, session_id)
    bundle, _ = load_run(store, session_id, run.run_id)
    ranking = global_importance(bundle, run.split.X_valid, run.split.X_valid)
    assert ranking[0][0] == "deal_signed"


# --- a dataset shaped like clean_leads.csv (strings, a float with gaps, ids, dates) -----
REAL_FEATURES = [
    "industry",
    "company_size",
    "lead_source",
    "country",
    "pages_visited",
    "emails_opened",
    "days_since_first_touch",
]


def _clean_leads_like(n: int = 300, seed: int = 3):
    rng = np.random.default_rng(seed)
    df = make_leads(n, seed=seed).drop(columns=["noise", "company_size"])
    df.insert(0, "lead_id", [f"lead_{i:05d}" for i in range(n)])
    df.insert(1, "account_id", [f"acct_{i % 120:04d}" for i in range(n)])
    df.insert(2, "created_at", [f"2025-{1 + i % 12:02d}-{1 + i % 28:02d}" for i in range(n)])
    df["company_size"] = rng.choice(["small", "mid", "large"], n)
    df["country"] = rng.choice(["US", "DE", "JO", "AE"], n)
    df["pages_visited"] = rng.integers(1, 30, n).astype(float)
    df.loc[rng.choice(n, 15, replace=False), "pages_visited"] = np.nan
    df["emails_opened"] = rng.integers(0, 15, n)
    df["days_since_first_touch"] = rng.integers(1, 90, n)
    return df


def test_end_to_end_on_a_clean_leads_like_dataset(store):
    df = _clean_leads_like()
    session_id = store.create(to_csv_bytes(df)).session_id
    run = build_model_run(store, session_id, features=REAL_FEATURES)
    assert run.metadata.classes == [0, 1]

    leads = df.drop(columns=["converted"]).head(30)
    result = score_leads(store, session_id, leads)

    assert result.scored_count == 30
    assert [lead.rank for lead in result.leads] == list(range(1, 31))
    assert result.score_kind == "relative_score"
    extra = {f.column for f in result.warnings if f.code == "EXTRA_COLUMN"}
    assert extra == {"lead_id", "account_id", "created_at"}
    assert all(
        f.endswith(" score") and (": raises" in f or ": lowers" in f)
        for f in result.leads[0].top_factors
    )
    assert {f.feature for f in explain_global(store, session_id).features} == set(REAL_FEATURES)
    assert explain_local(store, session_id, 0).row_index == 0


def test_real_clean_leads_end_to_end(store, fixture_bytes):
    data = fixture_bytes("clean_leads.csv")
    session_id = store.create(data).session_id
    run = build_model_run(store, session_id, features=REAL_FEATURES)
    assert run.metadata.classes == [0, 1]

    leads = pd.read_csv(io.BytesIO(data)).drop(columns=["converted"]).head(30)
    result = score_leads(store, session_id, leads)

    assert result.scored_count == 30
    assert [lead.rank for lead in result.leads] == list(range(1, 31))
    assert result.score_kind == "relative_score"
    extra = {f.column for f in result.warnings if f.code == "EXTRA_COLUMN"}
    assert extra == {"lead_id", "account_id", "created_at"}
    assert {f.feature for f in explain_global(store, session_id).features} == set(REAL_FEATURES)
    assert explain_local(store, session_id, 0).row_index == 0
