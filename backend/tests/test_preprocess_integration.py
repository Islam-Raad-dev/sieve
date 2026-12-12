"""Real estimator/storage checks and explicitly simulated A3/PR #25 compatibility.

A3's layout-specific extractor has NOT adopted A2 yet. Tests patch only that boundary
in memory to exercise real LR/RF fitting and the existing run-file contract. These are
not claims of completed production orchestration or A4 loader adoption.
"""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
import types
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from app.data.preprocess import build_preprocessor, describe_fitted_preprocessor
from app.data.preprocess_schema import PreprocessingConfig
from app.data.split_prepared import prepare_split
from app.data.upload import parse_csv
from app.ml.contracts import temporary_partition_validation_split
from app.ml.storage import save_run_artifacts
from app.ml.train import train_logistic_regression_run, train_random_forest_run
from app.schemas.experiment import DatasetFingerprint

PR25_SHA = "d973dc76c4df765a478ef99e6d398aee4682264e"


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
def test_real_lr_rf_training_and_existing_run_artifact_roundtrip_with_metadata_adapter(
    store, monkeypatch, profile, trainer
):
    raw = _frame(400).to_csv(index=False).encode()
    frame = parse_csv(raw)
    session = store.create(raw)
    split = temporary_partition_validation_split(
        prepare_split(
            frame,
            target_column="target",
            positive_label="1",
            confirmed_features=["c", "n"],
            seed=42,
        )
    )
    bundle = build_preprocessor(profile, _config(profile))

    def a3_adoption_adapter(pipeline, numeric_columns, categorical_columns):
        description = describe_fitted_preprocessor(pipeline)
        return list(description.feature_names_out), description.feature_groups

    monkeypatch.setattr("app.ml.train.extract_feature_metadata", a3_adoption_adapter)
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


@pytest.fixture
def pr25_compatibility_modules(monkeypatch):
    """Read exact PR #25 A2 modules from Git into memory, never copy them into this branch.

    This fixture deliberately skips in shallow CI clones that do not contain that unrelated
    commit. After PR #25 merges, replace this harness with imports from the merged baseline.
    """
    sources = {}
    for suffix in ("split", "split_artifacts", "split_prepared"):
        path = f"backend/app/data/{suffix}.py"
        result = subprocess.run(
            ["git", "show", f"{PR25_SHA}:{path}"],
            cwd=Path(__file__).parents[2],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            pytest.skip(
                f"PR #25 compatibility harness needs Git object {PR25_SHA}; baseline not modified"
            )
        sources[f"app.data.{suffix}"] = result.stdout
    import app.data

    for name, source in sources.items():
        module = types.ModuleType(name)
        module.__file__ = f"git:{PR25_SHA}/{name}"
        monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setattr(app.data, name.rsplit(".", 1)[1], module)
        exec(compile(source, module.__file__, "exec"), module.__dict__)
    return tuple(sys.modules[name] for name in sources)


@pytest.mark.parametrize("options", [{}, {"group_column": "entity"}, {"time_column": "when"}])
def test_pr25_compatibility_harness_preserves_saved_full_membership(
    store, monkeypatch, pr25_compatibility_modules, options
):
    """Simulated Full adoption; not a production A3/A4 integration test."""
    split_module, artifacts, prepared_module = pr25_compatibility_modules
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
