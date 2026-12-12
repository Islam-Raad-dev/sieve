"""Use the released A2 contracts without enabling new A3 artifacts in production."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from app.core.errors import SessionCorrupted, ValidationFailed
from app.data.preprocess import build_preprocessor, describe_fitted_preprocessor
from app.data.preprocess_schema import PreprocessingConfig
from app.data.split_artifacts import FULL_ARTIFACT_FIELDS, load_split_artifact
from app.data.split_prepared import prepare_run_split
from app.data.upload import parse_csv
from app.explain.history import historical_validation
from app.explain.shap_explain import local_contributions
from app.ml.calibration import ProbabilityCalibrator
from app.ml.contracts import RunMetadata, temporary_build_preprocessor
from app.ml.storage import save_run_artifacts
from app.ml.train import train_logistic_regression_run
from app.schemas.experiment import DatasetFingerprint
from app.scoring.inference import transform_features
from app.scoring.loader import RunBundle, load_run
from app.scoring.preprocessing import validate_a2_preprocessor
from app.scoring.score import score_frame, validate_scoring_frame


def _policy(profile, **settings):
    return PreprocessingConfig(
        profile=profile,
        input_columns=("category", "number"),
        numeric_columns=("number",),
        categorical_columns=("category",),
        target_column="target",
        **settings,
    )


def _metadata(pipeline):
    description = describe_fitted_preprocessor(pipeline)
    return RunMetadata(
        run_id="run_a4_foundation",
        model_type=description.profile,
        target="target",
        positive_label="1",
        seed=42,
        classes=[0, 1],
        input_columns=list(description.input_columns),
        input_dtypes=dict(zip(description.input_columns, description.input_dtypes, strict=True)),
        excluded_columns=[],
        feature_names_out=list(description.feature_names_out),
        feature_groups=description.feature_groups,
    )


@pytest.fixture
def train_frame():
    return pd.DataFrame(
        {
            "category": ["a", "b", "b", None, "a", "b", None, "a"] * 4,
            "number": [1.0, 1.5, 2.0, 2.5, 2.5, np.nan, 3.0, 4.0] * 4,
        }
    )


@pytest.mark.parametrize(
    ("profile", "model"),
    [
        ("logistic_regression", LogisticRegression()),
        ("random_forest", RandomForestClassifier(n_estimators=5, random_state=42, n_jobs=1)),
        ("xgboost", XGBClassifier(n_estimators=5, max_depth=2, random_state=42, n_jobs=1)),
    ],
)
def test_dense_a2_inference_uses_fitted_lineage_and_saved_calibration(train_frame, profile, model):
    pipeline = build_preprocessor(profile, _policy(profile)).pipeline
    transformed = pipeline.fit_transform(train_frame)
    model.fit(transformed, (train_frame["number"].fillna(0) >= 2.5).astype(int))
    metadata = _metadata(pipeline).model_copy(
        update={"score_type": "calibrated", "calibration_method": "isotonic"}
    )
    saved = ProbabilityCalibrator(
        method="isotonic",
        estimator=IsotonicRegression(out_of_bounds="clip").fit([0, 1], [0.1, 0.9]),
        run_id=metadata.run_id,
    )
    bundle = RunBundle(model, pipeline, saved, metadata)
    leads = pd.DataFrame(
        {"number": [1.5, 3.0, 1.5], "category": ["secret-unseen", "a", "secret-unseen"]}
    )
    frame, _ = validate_scoring_frame(leads, bundle)
    with patch.object(
        pipeline, "transform_with_diagnostics", wraps=pipeline.transform_with_diagnostics
    ) as transform:
        scored = score_frame(frame, bundle)
    transform.assert_called_once()
    expected = saved.calibrate(model.predict_proba(pipeline.transform(frame))[:, 1])
    np.testing.assert_array_equal(scored.scores, expected)
    np.testing.assert_array_equal(scored.order, np.lexsort((np.arange(len(leads)), -expected)))
    assert scored.score_kind == "calibrated_probability"
    assert [(item.code, item.column, item.count) for item in scored.diagnostics] == [
        ("UNSEEN_CATEGORY", "category", 2)
    ]
    assert "secret-unseen" not in repr(scored.diagnostics)
    local = local_contributions(bundle, train_frame, frame.iloc[[0]])
    matrix = pipeline.transform(frame.iloc[[0]])
    if profile == "logistic_regression":
        raw_output = model.decision_function(matrix)[0]
    elif profile == "xgboost":
        raw_output = model.predict(matrix, output_margin=True)[0]
    else:
        raw_output = model.predict_proba(matrix)[0, 1]
    assert local["base_value"] + sum(item["contribution"] for item in local["contributions"]) == (
        pytest.approx(raw_output, abs=1e-5)
    )
    assert local["calibrated_probability"] == pytest.approx(scored.scores[0])


def test_native_a2_inference_preserves_dataframe_through_prediction(train_frame):
    pipeline = build_preprocessor("tabpfn", _policy("tabpfn")).pipeline.fit(train_frame)
    metadata = _metadata(pipeline)
    assert validate_a2_preprocessor(pipeline, metadata).categorical_indices == (0,)
    leads = pd.DataFrame({"number": [np.nan, 3.0], "category": ["a", "unseen"]}, index=[8, 3])
    frame, _ = validate_scoring_frame(leads, RunBundle(None, pipeline, None, metadata))

    class Model:
        def predict_proba(self, matrix):
            assert isinstance(matrix, pd.DataFrame)
            assert matrix.columns.tolist() == ["category", "number"]
            assert matrix.index.tolist() == [8, 3]
            assert isinstance(matrix["category"].dtype, pd.CategoricalDtype)
            assert matrix["number"].isna().tolist() == [True, False]
            assert matrix["category"].isna().tolist() == [False, True]
            return np.array([[0.7, 0.3], [0.2, 0.8]])

    bundle = RunBundle(Model(), pipeline, None, metadata)
    assert score_frame(frame, bundle).order.tolist() == [1, 0]
    with patch.object(
        pipeline,
        "transform_with_diagnostics",
        return_value=(pipeline.transform(frame)[["number", "category"]], ()),
    ):
        with pytest.raises(SessionCorrupted, match="incompatible matrix"):
            transform_features(bundle, frame)


def test_a2_uses_saved_conversion_and_rejects_unfitted_or_inconsistent_pipeline(train_frame):
    strict = build_preprocessor("logistic_regression", _policy("logistic_regression")).pipeline
    metadata = _metadata(strict.fit(train_frame))
    fresh = build_preprocessor("logistic_regression", _policy("logistic_regression")).pipeline
    for pipeline, meta in (
        (fresh, metadata),
        (object(), metadata),
        (strict, metadata.model_copy(update={"input_columns": ["number", "category"]})),
        (strict, metadata.model_copy(update={"feature_groups": {}})),
        (strict, metadata.model_copy(update={"model_type": "random_forest"})),
    ):
        with pytest.raises(SessionCorrupted, match="fitted T-015 preprocessor"):
            validate_a2_preprocessor(pipeline, meta)

    leads = pd.DataFrame({"category": ["a"], "number": ["2.5"]})
    bundle = RunBundle(None, strict, None, metadata)
    frame, _ = validate_scoring_frame(leads, bundle)
    with pytest.raises(ValidationFailed, match="numeric dtype"):
        transform_features(bundle, frame)
    parsing = build_preprocessor(
        "logistic_regression", _policy("logistic_regression", numeric_conversion="parse_strings")
    ).pipeline.fit(train_frame)
    matrix, _ = transform_features(RunBundle(None, parsing, None, _metadata(parsing)), frame)
    assert matrix.dtype == np.float64 and np.isfinite(matrix).all()


@pytest.fixture
def full_run(store):
    labels = np.tile([0, 1], 200)
    raw = (
        pd.DataFrame({"target": labels, "number": np.arange(len(labels))})
        .to_csv(index=False)
        .encode()
    )
    original = parse_csv(raw)
    session_id = store.create(raw).session_id
    run_id = "run_lr_a4full"
    split, reference = prepare_run_split(
        original,
        {"target_column": "target", "positive_label": "1", "confirmed_features": ["number"]},
        seed=42,
        store=store,
        session_id=session_id,
        run_id=run_id,
        full_level=True,
    )
    trained = train_logistic_regression_run(
        split,
        temporary_build_preprocessor("logistic_regression", ["number"], []),
        dataset=DatasetFingerprint(
            sha256=hashlib.sha256(raw).hexdigest(), rows=len(original), columns=2
        ),
        prediction_moment="before contact",
        primary_metric="pr_auc",
        k=5,
        run_id=run_id,
    )
    meta = trained.metadata.model_copy(update={"split_artifact_ref": reference})
    record = trained.experiment_record.model_copy(update={"split_artifact_ref": reference})
    return session_id, RunBundle(trained.model, trained.pipeline, None, meta), record


@pytest.mark.parametrize(
    "damage", ["inner_count", "opposite_label", "missing_inner", "missing_file"]
)
def test_reconcile_full_runs_and_preserve_order(store, full_run, monkeypatch, damage):
    session_id, bundle, record = full_run
    path = store.resolve_in_session(session_id, *bundle.metadata.split_artifact_ref.split("/"))
    artifact = load_split_artifact(store, session_id, bundle.metadata.run_id)
    document = json.loads(path.read_bytes())
    document["positive_label"] = "1.0"  # Same positive class under the numeric target semantics.
    path.write_text(json.dumps(document), encoding="utf-8")
    rows, provenance = historical_validation(store, session_id, bundle, record, require_full=True)
    assert provenance == "persisted"
    assert rows.index.tolist() == artifact.valid
    assert set(rows.index) == set(artifact.calibration) | set(artifact.selection)
    assert set(rows.index).isdisjoint(artifact.test)
    monkeypatch.setattr("app.explain.history.rebuild_split", lambda *_: pytest.fail("No replay"))

    if damage == "inner_count":
        counts = {part: dict(values) for part, values in record.split_class_balance.items()}
        counts["calibration"]["1"] -= 1
        counts["selection"]["1"] += 1
        record = record.model_copy(update={"split_class_balance": counts})
    elif damage == "opposite_label":
        assert all(
            counts["0"] == counts["1"] for counts in artifact.effective_class_balance.values()
        )
        document["positive_label"] = "0"
        path.write_text(json.dumps(document), encoding="utf-8")
        load_split_artifact(store, session_id, bundle.metadata.run_id)
    elif damage == "missing_inner":
        for field in FULL_ARTIFACT_FIELDS:
            document.pop(field, None)
        path.write_text(json.dumps(document), encoding="utf-8")
        outer, _ = historical_validation(store, session_id, bundle, record)
        assert outer.equals(rows)
    else:
        path.unlink()
    with pytest.raises(SessionCorrupted):
        historical_validation(store, session_id, bundle, record, require_full=True)


def test_production_loader_keeps_t015_artifact_dispatch_disabled(store, full_run):
    session_id, legacy, record = full_run
    frame = pd.DataFrame({"number": [1, 2, 3, 4]})
    policy = PreprocessingConfig(
        profile="logistic_regression",
        input_columns=("number",),
        numeric_columns=("number",),
        target_column="target",
    )
    pipeline = build_preprocessor("logistic_regression", policy).pipeline.fit(frame)
    meta = _metadata(pipeline).model_copy(
        update={
            "run_id": legacy.metadata.run_id,
            "split_artifact_ref": legacy.metadata.split_artifact_ref,
        }
    )
    bundle = replace(legacy, pipeline=pipeline, metadata=meta)
    assert validate_a2_preprocessor(bundle.pipeline, bundle.metadata).format_version == 1
    save_run_artifacts(
        store,
        session_id,
        meta.run_id,
        model=bundle.model,
        pipeline=bundle.pipeline,
        metadata=meta,
        experiment_record=record,
    )
    with pytest.raises(SessionCorrupted, match="fitted pipeline"):
        load_run(store, session_id, meta.run_id)
