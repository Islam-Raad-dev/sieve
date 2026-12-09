"""Property-based, unit, and API tests for T-019 (Logistic Regression, baselines, ExperimentRecord).

Tests assert on properties (schemas, value ranges, determinism, baselines present,
preprocessing fitted on train only, test set untouched, positive class last, atomic run
folder reload), never on exact metric values.
"""

from __future__ import annotations

import hashlib
import json
import secrets

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import settings as h_settings
from hypothesis import strategies as st

from app.config.thresholds import get_thresholds
from app.core.errors import ToolInputInvalid, ValidationFailed
from app.core.jobs import JobRecord, JobStatus
from app.core.session_store import atomic_write_json, now_utc
from app.main import create_app
from app.ml.baselines import evaluate_baselines
from app.ml.contracts import (
    PreparedSplit,
    temporary_build_preprocessor,
    temporary_prepare_split,
)
from app.ml.evaluate import compute_metrics
from app.ml.storage import (
    BASELINES_FILENAME,
    CALIBRATOR_FILENAME,
    EXPERIMENT_RECORD_FILENAME,
    METADATA_FILENAME,
    MODEL_FILENAME,
    PIPELINE_FILENAME,
    RUNS_DIRNAME,
    list_run_ids,
    load_baselines_record,
    load_experiment_record,
    load_run_metadata,
    validate_run_id,
)
from app.ml.train import TRAIN_JOB_KIND, train_logistic_regression_run
from app.schemas.experiment import DatasetFingerprint, ExperimentRecord
from app.schemas.workflow import JobResponse, Metrics
from app.tools.builtin import build_registry
from app.tools.registry import ToolContext


def _assert_metrics_in_unit_range(metrics: Metrics, *, expect_k: bool) -> None:
    for field in ("precision", "recall", "f1", "roc_auc", "pr_auc", "precision_at_k", "brier"):
        value = getattr(metrics, field)
        if field == "precision_at_k":
            if expect_k:
                assert value is not None
            else:
                assert value is None
        if value is not None:
            assert np.isfinite(value)
            assert 0.0 <= value <= 1.0


def _build_synthetic_leads_df(n_rows: int, seed: int, include_missing: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_pos = max(10, int(round(n_rows * 0.35)))
    n_neg = n_rows - n_pos
    y = np.array([1] * n_pos + [0] * n_neg, dtype=np.int64)
    rng.shuffle(y)

    pages = rng.normal(loc=10.0 + 4.0 * y, scale=3.0, size=n_rows)
    emails = rng.integers(0, 20, size=n_rows).astype(float)
    sources = rng.choice(["website", "partner", "event", "referral"], size=n_rows)
    industries = rng.choice(["software", "finance", "retail"], size=n_rows)

    if include_missing:
        pages[0] = np.nan
        emails[1] = np.nan
        sources = sources.astype(object)
        sources[2] = None

    return pd.DataFrame(
        {
            "lead_id": [f"lead_{i:04d}" for i in range(n_rows)],
            "pages_visited": pages,
            "emails_opened": emails,
            "lead_source": sources,
            "industry": industries,
            "converted": y,
        }
    )


class _ForbiddenTestSplit:
    """Sentinel that fails immediately if training code ever touches the test split."""

    def __getattr__(self, name: str):
        raise AssertionError(f"Test split must never be accessed during training (.{name})")

    def __len__(self) -> int:
        raise AssertionError("Test split must never be accessed during training (len)")

    def __getitem__(self, item):
        raise AssertionError("Test split must never be accessed during training ([])")


# --- property-based tests (Hypothesis) -----------------------------------------------
@h_settings(max_examples=15, deadline=None)
@given(
    n_rows=st.integers(min_value=45, max_value=120),
    seed=st.integers(min_value=0, max_value=10_000),
    k=st.one_of(st.none(), st.integers(min_value=1, max_value=30)),
    include_missing=st.booleans(),
)
def test_lr_and_baselines_properties_and_determinism(
    n_rows: int, seed: int, k: int | None, include_missing: bool
):
    df = _build_synthetic_leads_df(n_rows, seed=seed + 17, include_missing=include_missing)
    features = ["pages_visited", "emails_opened", "lead_source", "industry"]
    fingerprint = DatasetFingerprint(sha256="a" * 64, rows=len(df), columns=df.shape[1])

    split_a = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=seed,
    )
    split_b = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=seed,
    )

    prep_a = temporary_build_preprocessor(
        "logistic_regression", split_a.numeric_columns, split_a.categorical_columns
    )
    prep_b = temporary_build_preprocessor(
        "logistic_regression", split_b.numeric_columns, split_b.categorical_columns
    )

    run_a = train_logistic_regression_run(
        split_a,
        prep_a,
        dataset=fingerprint,
        prediction_moment="before first sales call",
        primary_metric="pr_auc",
        k=k,
        run_id="run_lr_deterministic1",
    )
    run_b = train_logistic_regression_run(
        split_b,
        prep_b,
        dataset=fingerprint,
        prediction_moment="before first sales call",
        primary_metric="pr_auc",
        k=k,
        run_id="run_lr_deterministic2",
    )

    # Schema, invariants, and value ranges
    rec = run_a.experiment_record
    meta = run_a.metadata
    assert isinstance(rec, ExperimentRecord)
    assert rec.schema_version == 1
    assert rec.score_type == "relative"
    assert rec.test_metrics is None
    assert rec.seed == seed
    assert rec.primary_metric == "pr_auc"
    assert rec.training_time_s >= 0.0
    assert rec.inference_time_s is not None and rec.inference_time_s >= 0.0
    assert "scikit-learn" in rec.library_versions
    _assert_metrics_in_unit_range(rec.validation_metrics, expect_k=k is not None)

    # Metadata contract for A4
    assert meta.schema_version == 1
    assert meta.classes == [0, 1]
    assert meta.classes[-1] == 1
    assert list(run_a.model.classes_) == [0, 1]
    assert meta.score_type == "relative"
    assert meta.input_columns == features
    assert set(meta.feature_groups.keys()) == set(meta.feature_names_out)
    assert set(meta.feature_groups.values()).issubset(set(features))
    X_valid_t = run_a.pipeline.transform(split_a.X_valid)
    assert X_valid_t.shape[1] == len(meta.feature_names_out)

    # Determinism for LR
    assert rec.validation_metrics == run_b.experiment_record.validation_metrics
    np.testing.assert_allclose(run_a.model.coef_, run_b.model.coef_)
    np.testing.assert_allclose(
        run_a.model.predict_proba(X_valid_t),
        run_b.model.predict_proba(run_b.pipeline.transform(split_b.X_valid)),
    )

    # Baselines present, valid ranges, and deterministic
    base_a = evaluate_baselines(split_a.y_train, split_a.y_valid, seed=seed, k=k)
    base_b = evaluate_baselines(split_b.y_train, split_b.y_valid, seed=seed, k=k)
    assert [b.name for b in base_a] == ["random_ranking", "prior_rate"]
    assert base_a == base_b
    for baseline in base_a:
        assert baseline.test_metrics is None
        _assert_metrics_in_unit_range(baseline.validation_metrics, expect_k=k is not None)


@h_settings(max_examples=25, deadline=None)
@given(
    y_true=st.lists(st.integers(min_value=0, max_value=1), min_size=4, max_size=60),
    scores=st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=60,
    ),
    k=st.one_of(st.none(), st.integers(min_value=1, max_value=80)),
)
def test_compute_metrics_invariants(y_true: list[int], scores: list[float], k: int | None):
    n = min(len(y_true), len(scores))
    y = y_true[:n]
    s = scores[:n]
    metrics = compute_metrics(y, s, k=k)
    _assert_metrics_in_unit_range(metrics, expect_k=k is not None)
    if len(set(y)) == 2:
        assert metrics.roc_auc is not None
        assert metrics.pr_auc is not None
    else:
        assert metrics.roc_auc is None
        assert metrics.pr_auc is None
    assert compute_metrics(y, s, k=k) == metrics


# --- methodology & contract unit tests -----------------------------------------------
def test_test_set_is_never_touched_during_training():
    df = _build_synthetic_leads_df(60, seed=7, include_missing=True)
    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=["pages_visited", "lead_source"],
        seed=42,
    )
    guarded_split = PreparedSplit(
        X_train=split.X_train,
        X_valid=split.X_valid,
        X_test=_ForbiddenTestSplit(),  # type: ignore[arg-type]
        y_train=split.y_train,
        y_valid=split.y_valid,
        y_test=_ForbiddenTestSplit(),  # type: ignore[arg-type]
        train_indices=split.train_indices,
        valid_indices=split.valid_indices,
        test_indices=split.test_indices,
        split_strategy=split.split_strategy,
        split_class_balance=split.split_class_balance,
        input_columns=split.input_columns,
        input_dtypes=split.input_dtypes,
        excluded_columns=split.excluded_columns,
        numeric_columns=split.numeric_columns,
        categorical_columns=split.categorical_columns,
        target_column=split.target_column,
        positive_label=split.positive_label,
        classes=split.classes,
        seed=split.seed,
        warnings=split.warnings,
    )
    prep = temporary_build_preprocessor(
        "logistic_regression", split.numeric_columns, split.categorical_columns
    )
    run = train_logistic_regression_run(
        guarded_split,
        prep,
        dataset=DatasetFingerprint(sha256="b" * 64, rows=len(df), columns=df.shape[1]),
        prediction_moment="before call",
        primary_metric="pr_auc",
        k=5,
    )
    assert run.experiment_record.test_metrics is None


@pytest.mark.parametrize(
    ("pos_raw", "neg_raw", "positive_label"),
    [
        ("converted", "not_converted", "converted"),
        ("won", "lost", "won"),
        (True, False, "True"),
    ],
)
def test_positive_class_always_last_for_string_and_bool_targets(
    pos_raw: object, neg_raw: object, positive_label: str
):
    rng = np.random.default_rng(123)
    n = 90
    is_pos = np.array([1] * 45 + [0] * 45)
    rng.shuffle(is_pos)
    df = pd.DataFrame(
        {
            "signal": np.where(is_pos == 1, 10.0, -10.0) + rng.normal(0, 0.5, size=n),
            "segment": np.where(is_pos == 1, "enterprise", "smb"),
            "outcome": [pos_raw if flag else neg_raw for flag in is_pos],
        }
    )
    split = temporary_prepare_split(
        df,
        target_column="outcome",
        positive_label=positive_label,
        confirmed_features=["signal", "segment"],
        seed=42,
    )
    prep = temporary_build_preprocessor(
        "logistic_regression", split.numeric_columns, split.categorical_columns
    )
    run = train_logistic_regression_run(
        split,
        prep,
        dataset=DatasetFingerprint(sha256="c" * 64, rows=len(df), columns=df.shape[1]),
        prediction_moment="before demo",
        primary_metric="roc_auc",
        k=10,
    )
    assert list(run.model.classes_) == [0, 1]
    assert run.model.classes_[-1] == 1
    assert run.metadata.classes == [0, 1]
    assert run.metadata.positive_label == positive_label

    # Higher signal rows must receive higher positive-class score at column index -1
    probe = pd.DataFrame({"signal": [12.0, -12.0], "segment": ["enterprise", "smb"]})
    probs = run.model.predict_proba(run.pipeline.transform(probe))[:, -1]
    assert probs[0] > probs[1]


def test_preprocessing_fitted_on_train_only():
    df = _build_synthetic_leads_df(60, seed=99, include_missing=False)
    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=["pages_visited", "lead_source"],
        seed=42,
    )
    # Inject extreme outlier and unseen category ONLY into validation split
    split.X_valid.loc[0, "pages_visited"] = 1_000_000.0
    split.X_valid.loc[0, "lead_source"] = "brand_new_unseen_channel"

    prep = temporary_build_preprocessor(
        "logistic_regression", split.numeric_columns, split.categorical_columns
    )
    run = train_logistic_regression_run(
        split,
        prep,
        dataset=DatasetFingerprint(sha256="d" * 64, rows=len(df), columns=df.shape[1]),
        prediction_moment="before call",
        primary_metric="pr_auc",
        k=5,
    )

    scaler = run.pipeline.named_transformers_["num"].named_steps["scaler"]
    expected_train_mean = float(split.X_train["pages_visited"].mean())
    np.testing.assert_allclose(scaler.mean_[0], expected_train_mean, rtol=1e-6)
    assert "lead_source_brand_new_unseen_channel" not in run.metadata.feature_names_out


@pytest.mark.parametrize("bad_run_id", ["../evil", "a/b", "short", "UPPER_CASE_123", ""])
def test_run_id_path_traversal_rejected(bad_run_id: str):
    with pytest.raises(ValidationFailed):
        validate_run_id(bad_run_id)


# --- API & job manager integration tests ---------------------------------------------
# Small per-split minimums for existing 300-row clean_leads.csv integration tests;
# default 20-per-part enforcement is tested directly in test_ml_rf_and_sufficiency.py.
_SMALL_FIXTURE_THRESHOLDS = get_thresholds().model_copy(
    update={"min_split_class_count": 2, "min_split_groups": 2}
)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, _SMALL_FIXTURE_THRESHOLDS)) as test_client:
        yield test_client


@pytest.fixture
def configured_session(client, fixture_bytes):
    upload = client.post(
        "/api/v1/sessions",
        files={"file": ("clean_leads.csv", fixture_bytes("clean_leads.csv"), "text/csv")},
    )
    assert upload.status_code == 201, upload.text
    session_id = upload.json()["session_id"]

    cfg = client.put(
        f"/api/v1/sessions/{session_id}/config",
        json={
            "target_column": "converted",
            "positive_label": "1",
            "prediction_moment": "after first contact, before demo",
            "confirmed_features": [
                "industry",
                "company_size",
                "lead_source",
                "country",
                "pages_visited",
                "emails_opened",
                "days_since_first_touch",
            ],
            "acknowledged_warnings": ["WARN_TEST_OVERRIDE"],
            "primary_metric": "precision_at_k",
            "k": 15,
        },
    )
    assert cfg.status_code == 200, cfg.text
    return session_id


def test_train_requires_saved_config_and_non_empty_models(client, fixture_bytes):
    upload = client.post(
        "/api/v1/sessions",
        files={"file": ("clean_leads.csv", fixture_bytes("clean_leads.csv"), "text/csv")},
    )
    session_id = upload.json()["session_id"]

    res = client.post(f"/api/v1/sessions/{session_id}/train", json={})
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "VALIDATION_ERROR"

    # Config with empty confirmed_features is also rejected before launching training
    cfg = client.put(
        f"/api/v1/sessions/{session_id}/config",
        json={
            "target_column": "converted",
            "positive_label": "1",
            "prediction_moment": "before demo",
            "confirmed_features": [],
            "primary_metric": "pr_auc",
        },
    )
    assert cfg.status_code == 200
    res_empty_features = client.post(f"/api/v1/sessions/{session_id}/train", json={})
    assert res_empty_features.status_code == 422
    assert res_empty_features.json()["error"]["code"] == "VALIDATION_ERROR"


def test_train_rejects_empty_model_list(client, configured_session):
    res = client.post(f"/api/v1/sessions/{configured_session}/train", json={"models": []})
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "VALIDATION_ERROR"


def test_train_endpoint_job_artifacts_reload_and_determinism(
    client, configured_session, fixture_bytes, monkeypatch
):
    state = client.app.state.sieve

    res1 = client.post(
        f"/api/v1/sessions/{configured_session}/train",
        json={"models": ["logistic_regression", "xgboost"], "seed": 42},
    )
    assert res1.status_code == 202, res1.text
    job1_id = res1.json()["job_id"]
    assert res1.json()["kind"] == TRAIN_JOB_KIND

    state.jobs.wait(job1_id, timeout=15)
    status1 = client.get(f"/api/v1/sessions/{configured_session}/jobs/{job1_id}")
    assert status1.status_code == 200, status1.text
    job1 = status1.json()
    assert job1["status"] == "SUCCEEDED", job1
    assert job1["progress"] == 1.0

    result1 = job1["result"]
    assert len(result1["run_ids"]) == 2
    assert result1["primary_metric"] == "precision_at_k"
    assert result1["k"] == 15
    assert result1["selection_basis"] == "validation_selection"
    assert result1["test_evaluation_count"] == 1
    assert result1["selected_model"] in ("logistic_regression", "xgboost")
    assert [b["name"] for b in result1["baselines"]] == ["random_ranking", "prior_rate"]

    models_by_name = {m["model_name"]: m for m in result1["models"]}
    assert models_by_name["logistic_regression"]["status"] == "ok"
    assert models_by_name["xgboost"]["status"] == "ok"
    run1_id = models_by_name["logistic_regression"]["run_id"]
    xgb_run_id = models_by_name["xgboost"]["run_id"]

    # Verify agreed run folder layout on disk
    run_dir = state.store.resolve_in_session(configured_session, RUNS_DIRNAME, run1_id)
    assert (run_dir / MODEL_FILENAME).is_file()
    assert (run_dir / PIPELINE_FILENAME).is_file()
    assert (run_dir / METADATA_FILENAME).is_file()
    assert (run_dir / EXPERIMENT_RECORD_FILENAME).is_file()
    assert (
        state.store.resolve_in_session(configured_session, RUNS_DIRNAME, BASELINES_FILENAME)
    ).is_file()
    assert run1_id in list_run_ids(state.store, configured_session)
    assert xgb_run_id in list_run_ids(state.store, configured_session)

    # Verify persisted ExperimentRecord and RunMetadata
    record = load_experiment_record(state.store, configured_session, run1_id)
    xgb_record = load_experiment_record(state.store, configured_session, xgb_run_id)
    metadata = load_run_metadata(state.store, configured_session, run1_id)
    expected_sha = hashlib.sha256(fixture_bytes("clean_leads.csv")).hexdigest()
    assert record.dataset.sha256 == expected_sha
    assert record.dataset.rows == 300
    assert record.dataset.columns == 11
    # "WARN_TEST_OVERRIDE" is not a real finding, so it is not recorded (T-014).
    assert record.user_overrides == []
    assert record.primary_metric == "precision_at_k"
    assert record.calibration is not None
    assert record.score_type == record.calibration.score_type
    assert (run_dir / CALIBRATOR_FILENAME).is_file() == (record.score_type == "calibrated")
    # Test set evaluated exactly once, for the selection-set-selected model only
    evaluated_records = [r for r in (record, xgb_record) if r.selected_for_test]
    unevaluated_records = [r for r in (record, xgb_record) if not r.selected_for_test]
    assert len(evaluated_records) == 1
    assert evaluated_records[0].test_evaluation_count == 1
    assert evaluated_records[0].test_metrics is not None
    assert len(unevaluated_records) == 1
    assert unevaluated_records[0].test_evaluation_count == 0
    assert unevaluated_records[0].test_metrics is None
    assert {d.feature for d in record.features_excluded} == {
        "lead_id",
        "account_id",
        "created_at",
    }
    _assert_metrics_in_unit_range(record.validation_metrics, expect_k=True)
    assert record.validation_metrics.log_loss is not None
    assert record.validation_metrics.log_loss >= 0.0

    assert metadata.schema_version == 1
    assert metadata.run_id == run1_id
    assert metadata.model_type == "logistic_regression"
    assert metadata.score_type == record.score_type
    assert metadata.calibration_method == record.calibration.selected_method
    assert metadata.classes == [0, 1]
    assert metadata.positive_label == "1"
    assert set(metadata.feature_groups.keys()) == set(metadata.feature_names_out)
    assert set(metadata.feature_groups.values()) == set(metadata.input_columns)

    # Verify baselines file on disk matches job result
    saved_baselines = load_baselines_record(state.store, configured_session)
    assert saved_baselines["baselines"] == result1["baselines"]

    # Verify A4 consumer reload path: pipeline.transform + model.predict_proba[:, -1]
    reloaded_pipeline = joblib.load(run_dir / PIPELINE_FILENAME)
    reloaded_model = joblib.load(run_dir / MODEL_FILENAME)
    raw_df = pd.read_csv(state.store.dataset_path(configured_session))
    X_sample = reloaded_pipeline.transform(raw_df[metadata.input_columns].head(10))
    assert X_sample.shape == (10, len(metadata.feature_names_out))
    scores = reloaded_model.predict_proba(X_sample)[:, -1]
    assert scores.shape == (10,)
    assert np.all((scores >= 0.0) & (scores <= 1.0))

    # Run a second job with the same seed and verify deterministic results + TabPFN skip path
    monkeypatch.setattr(
        "app.ml.train.tabpfn_status",
        lambda: (False, "TabPFN v2 weights are not cached locally."),
    )
    res2 = client.post(
        f"/api/v1/sessions/{configured_session}/train",
        json={"models": ["logistic_regression", "tabpfn"], "seed": 42},
    )
    assert res2.status_code == 202
    job2_id = res2.json()["job_id"]
    state.jobs.wait(job2_id, timeout=15)
    job2 = client.get(f"/api/v1/sessions/{configured_session}/jobs/{job2_id}").json()
    assert job2["status"] == "SUCCEEDED"
    run2_id = job2["result"]["run_ids"][0]
    assert run2_id != run1_id
    tabpfn_entry = next(m for m in job2["result"]["models"] if m["model_name"] == "tabpfn")
    assert tabpfn_entry["status"] == "skipped"
    assert tabpfn_entry["reason"]

    record2 = load_experiment_record(state.store, configured_session, run2_id)
    assert record2.validation_metrics == record.validation_metrics
    assert job2["result"]["baselines"] == result1["baselines"]


def test_interrupted_train_job_is_marked_interrupted_on_restart(store, jobs):
    session = store.create(b"a,converted\n1,0\n2,1\n")
    rec = JobRecord(
        job_id=secrets.token_hex(16),
        session_id=session.session_id,
        kind=TRAIN_JOB_KIND,
        status=JobStatus.RUNNING,
        created_at=now_utc(),
    )
    path = store.resolve_in_session(session.session_id, "jobs", f"{rec.job_id}.json")
    atomic_write_json(path, rec.model_dump(mode="json"))

    assert jobs.mark_interrupted() == 1
    reloaded = JobRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))
    assert reloaded.status == JobStatus.INTERRUPTED


@pytest.mark.parametrize(
    "feature_subset",
    [
        ["pages_visited", "emails_opened"],  # numeric only
        ["lead_source", "industry"],  # categorical only
    ],
)
def test_numeric_only_and_categorical_only_features(feature_subset: list[str]):
    df = _build_synthetic_leads_df(60, seed=55, include_missing=True)
    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=feature_subset,
        seed=42,
    )
    prep = temporary_build_preprocessor(
        "logistic_regression", split.numeric_columns, split.categorical_columns
    )
    run = train_logistic_regression_run(
        split,
        prep,
        dataset=DatasetFingerprint(sha256="e" * 64, rows=len(df), columns=df.shape[1]),
        prediction_moment="before call",
        primary_metric="pr_auc",
        k=5,
    )
    assert run.metadata.input_columns == feature_subset
    assert set(run.metadata.feature_groups.keys()) == set(run.metadata.feature_names_out)
    assert set(run.metadata.feature_groups.values()) == set(feature_subset)
    _assert_metrics_in_unit_range(run.experiment_record.validation_metrics, expect_k=True)


def test_tool_registry_dispatches_train_models_and_rejects_invalid_input(
    store, jobs, settings, fixture_bytes
):
    ctx = ToolContext(store, jobs, _SMALL_FIXTURE_THRESHOLDS, settings)
    registry = build_registry()
    meta = store.create(fixture_bytes("clean_leads.csv"))

    registry.dispatch(
        "set_session_config",
        {
            "session_id": meta.session_id,
            "config": {
                "target_column": "converted",
                "positive_label": "1",
                "prediction_moment": "before first call",
                "confirmed_features": ["industry", "pages_visited"],
                "primary_metric": "pr_auc",
                "k": 10,
            },
        },
        ctx,
    )

    with pytest.raises(ToolInputInvalid):
        registry.dispatch(
            "train_models",
            {
                "session_id": meta.session_id,
                "request": {"models": ["unknown_model"], "seed": 42},
            },
            ctx,
        )

    out = registry.dispatch(
        "train_models",
        {
            "session_id": meta.session_id,
            "request": {"models": ["logistic_regression"], "seed": 42},
        },
        ctx,
    )
    assert isinstance(out, JobResponse)
    jobs.wait(out.job_id, timeout=15)
    done = jobs.get(meta.session_id, out.job_id)
    assert done.status == JobStatus.SUCCEEDED
    assert done.result is not None
    assert len(done.result["run_ids"]) == 1
