"""Real estimator/storage checks against the merged A2/A3 metadata and Full reader.

These tests require the current native Full reader rather than an optional historical
Git object. Real TabPFN execution remains guarded by locally cached weights. Storage
roundtrips below do not claim adoption by A4's separate legacy loader.
"""

from __future__ import annotations

import importlib.metadata

import joblib
import numpy as np
import pandas as pd
import pytest

from app.data import split as split_module
from app.data import split_artifacts as artifacts
from app.data import split_prepared as prepared_module
from app.data.preprocess import build_preprocessor, describe_fitted_preprocessor
from app.data.preprocess_schema import PreprocessingConfig
from app.data.split_prepared import prepare_split
from app.data.upload import parse_csv
from app.ml.storage import save_run_artifacts
from app.ml.train import train_logistic_regression_run, train_random_forest_run
from app.schemas.experiment import DatasetFingerprint


def _frame(n=800):
    return pd.DataFrame(
        {
            "row_id": range(n),
            "n": np.random.default_rng(9).normal(size=n),
            "c": [f"channel-{i % 3}" for i in range(n)],
            "entity": [f"g{i // 16}" for i in range(n)],
            "when": pd.date_range("2025-01-01", periods=n, tz="UTC").astype(str),
            "target": [i % 2 for i in range(n)],
        }
    )


def _config(profile, **fields):
    return PreprocessingConfig(
        profile=profile,
        input_columns=("c", "n"),
        numeric_columns=("n",),
        categorical_columns=("c",),
        target_column="target",
        **fields,
    )


@pytest.mark.parametrize(
    "profile,trainer",
    [
        ("logistic_regression", train_logistic_regression_run),
        ("random_forest", train_random_forest_run),
    ],
)
def test_real_lr_rf_training_and_existing_run_artifact_roundtrip_with_native_metadata(
    store, profile, trainer
):
    raw = _frame(400).to_csv(index=False).encode()
    frame = parse_csv(raw)
    session = store.create(raw)
    split = prepare_split(
        frame,
        target_column="target",
        positive_label="1",
        confirmed_features=["c", "n"],
        seed=42,
        full_level=True,
    )
    bundle = build_preprocessor(profile, _config(profile))

    import hashlib

    trained = trainer(
        split,
        bundle,
        dataset=DatasetFingerprint(
            sha256=hashlib.sha256(raw).hexdigest(), rows=len(frame), columns=len(frame.columns)
        ),
        prediction_moment="before contact",
        primary_metric="pr_auc",
        k=5,
        calibrate=True,
    )
    assert trained.pipeline is bundle.pipeline
    assert trained.experiment_record.preprocessing_config == bundle.config
    description = describe_fitted_preprocessor(trained.pipeline)
    assert trained.metadata.feature_names_out == list(description.feature_names_out)
    assert trained.metadata.feature_groups == description.feature_groups
    assert trained.experiment_record.test_metrics is None
    assert np.array_equal(trained.model.classes_, [0, 1])
    directory = save_run_artifacts(
        store,
        session.session_id,
        trained.run_id,
        model=trained.model,
        pipeline=trained.pipeline,
        metadata=trained.metadata,
        experiment_record=trained.experiment_record,
        calibrator=trained.calibrator,
    )
    restored_pipeline = joblib.load(directory / "pipeline.joblib")
    restored_model = joblib.load(directory / "model.joblib")
    expected = trained.model.predict_proba(trained.pipeline.transform(split.X_sel))
    actual = restored_model.predict_proba(restored_pipeline.transform(split.X_sel))
    np.testing.assert_array_equal(expected, actual)
    assert np.isfinite(actual).all() and ((actual >= 0) & (actual <= 1)).all()


def _exact_optional(package, expected):
    try:
        installed = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        pytest.skip(
            f"Real {package} test requires {package}=={expected}; no installation attempted"
        )
    if installed != expected:
        pytest.skip(f"Real {package} test requires {expected}, found {installed}")


def test_real_pinned_xgboost_preprocessing_and_prediction(tmp_path):
    _exact_optional("xgboost", "3.2.0")
    from xgboost import XGBClassifier

    frame = _frame(100)
    frame.loc[0, "n"] = np.nan
    pipeline = build_preprocessor("xgboost", _config("xgboost")).pipeline
    transformed = pipeline.fit_transform(frame[["c", "n"]])
    model = XGBClassifier(
        n_estimators=5, max_depth=2, tree_method="hist", n_jobs=1, random_state=42
    )
    model.fit(transformed, frame.target)
    expected = model.predict_proba(pipeline.transform(frame[["c", "n"]]))
    path = tmp_path / "xgb.joblib"
    joblib.dump((model, pipeline), path)
    restored_model, restored_pipeline = joblib.load(path)
    np.testing.assert_array_equal(
        expected, restored_model.predict_proba(restored_pipeline.transform(frame))
    )


def test_real_pinned_tabpfn_v2_native_categories_and_prediction(tmp_path):
    _exact_optional("tabpfn", "10.3.0")
    from app.ml.tabpfn_support import create_tabpfn_v2_classifier, has_local_tabpfn_v2_weights

    if not has_local_tabpfn_v2_weights():
        pytest.skip("Real TabPFN v2 test requires local weights; never downloads checkpoints")
    frame = _frame(100)
    frame.loc[0, "n"] = np.nan
    frame.loc[1, "c"] = None
    pipeline = build_preprocessor("tabpfn", _config("tabpfn")).pipeline
    transformed = pipeline.fit_transform(frame[["c", "n"]])
    assert isinstance(transformed.c.dtype, pd.CategoricalDtype)
    model, _ = create_tabpfn_v2_classifier(seed=42, device="cpu")
    model.fit(transformed, frame.target)
    inference = pd.DataFrame({"n": [0.0, np.nan], "c": ["channel-1", "previously-unseen"]})
    prepared = pipeline.transform(inference)
    assert pd.isna(prepared.c.iloc[1])
    expected = model.predict_proba(prepared)
    assert expected.shape == (2, 2) and np.isfinite(expected).all()
    path = tmp_path / "tabpfn.joblib"
    joblib.dump((model, pipeline), path)
    restored_model, restored_pipeline = joblib.load(path)
    np.testing.assert_allclose(
        expected, restored_model.predict_proba(restored_pipeline.transform(inference)), atol=1e-7
    )


@pytest.mark.parametrize("options", [{}, {"group_column": "entity"}, {"time_column": "when"}])
def test_native_full_reader_preserves_saved_membership_without_replay(store, monkeypatch, options):
    """Mandatory merged-reader coverage, including on shallow CI checkouts."""
    raw = _frame().to_csv(index=False).encode()
    original = parse_csv(raw)
    session = store.create(raw)
    prepared, ref = prepared_module.prepare_run_split(
        original,
        {
            "target_column": "target",
            "positive_label": "1",
            "confirmed_features": ["c", "n"],
            **options,
        },
        store=store,
        session_id=session.session_id,
        run_id="run_t015_full_compat",
        seed=42,
        full_level=True,
    )
    assert ref == "runs/run_t015_full_compat/split.json"
    monkeypatch.setattr(
        split_module, "split_dataset", lambda *a, **k: pytest.fail("Never replay split")
    )
    monkeypatch.setattr(
        prepared_module, "split_dataset", lambda *a, **k: pytest.fail("Never replay split")
    )
    rows = artifacts.load_effective_rows(store, session.session_id, "run_t015_full_compat")
    outer = artifacts.load_validation_rows(store, session.session_id, "run_t015_full_compat")
    assert outer.index.tolist() == prepared.valid_indices
    assert set(rows["calibration"].index) | set(rows["selection"].index) == set(outer.index)
    assert set(rows["test"].index).isdisjoint(outer.index)
    for profile in ("logistic_regression", "random_forest", "xgboost", "tabpfn"):
        pipeline = build_preprocessor(profile, _config(profile, **options)).pipeline.fit(
            prepared.X_train
        )
        before = joblib.hash(pipeline)
        for part, indices in (
            ("train", prepared.train_indices),
            ("calibration", prepared.cal_indices),
            ("selection", prepared.sel_indices),
            ("test", prepared.test_indices),
        ):
            assert rows[part].index.tolist() == indices
            transformed = pipeline.transform(rows[part])
            assert len(transformed) == len(indices)
            assert joblib.hash(pipeline) == before
            if profile == "tabpfn":
                assert transformed.index.tolist() == indices
        if profile != "tabpfn":
            np.testing.assert_allclose(
                pipeline.imputer_.statistics_[0], prepared.X_train.n.median()
            )
