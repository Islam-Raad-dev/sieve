"""Tests for T-021 (evaluation protocol incl. Precision@K) and T-020 (XGBoost)."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import settings as h_settings
from hypothesis import strategies as st

from app.config.thresholds import get_thresholds
from app.core.errors import ValidationFailed
from app.main import create_app
from app.ml.contracts import (
    PreparedSplit,
    temporary_build_preprocessor,
    temporary_prepare_split,
)
from app.ml.evaluate import (
    SelectionCandidate,
    SingleTouchTestEvaluator,
    compute_bootstrap_confidence_intervals,
    compute_metrics,
    k_clamp_warning,
    select_best_model,
    validate_metric_config,
)
from app.ml.storage import (
    EVALUATION_FILENAME,
    MODEL_FILENAME,
    PIPELINE_FILENAME,
    RUNS_DIRNAME,
    load_baselines_record,
    load_evaluation_record,
    load_experiment_record,
    load_run_metadata,
)
from app.ml.train import train_logistic_regression_run, train_xgboost_run
from app.schemas.experiment import DatasetFingerprint
from app.schemas.workflow import Metrics, PrimaryMetric
from tests.test_ml_train import (
    _assert_metrics_in_unit_range,
    _build_synthetic_leads_df,
    _ForbiddenTestSplit,
)


# --- T-021: evaluation protocol unit & property tests --------------------------------
@pytest.mark.parametrize(
    "primary_metric",
    [m.value for m in PrimaryMetric],
)
def test_select_best_model_picks_highest_validation_primary_metric(primary_metric: str):
    low = Metrics(
        precision=0.4,
        recall=0.4,
        f1=0.4,
        roc_auc=0.6,
        pr_auc=0.45,
        precision_at_k=0.5,
        brier=0.25,
    )
    high = Metrics(
        precision=0.7,
        recall=0.7,
        f1=0.7,
        roc_auc=0.85,
        pr_auc=0.78,
        precision_at_k=0.8,
        brier=0.14,
    )
    decision = select_best_model(
        [
            SelectionCandidate("run_lr_aaaaaaaa", "logistic_regression", low),
            SelectionCandidate("run_xgb_bbbbbbbb", "xgboost", high),
        ],
        primary_metric,
    )
    assert decision.selected_model == "xgboost"
    assert decision.selected_run_id == "run_xgb_bbbbbbbb"
    assert decision.selection_basis == "validation_selection"
    assert decision.primary_metric == primary_metric


def test_select_best_model_deterministic_tie_break_and_validation_errors():
    tied = Metrics(
        precision=0.5,
        recall=0.5,
        f1=0.5,
        roc_auc=0.7,
        pr_auc=0.6,
        precision_at_k=0.6,
        brier=0.2,
    )
    cand_lr = SelectionCandidate("run_lr_11111111", "logistic_regression", tied)
    cand_xgb = SelectionCandidate("run_xgb_22222222", "xgboost", tied)

    d1 = select_best_model([cand_xgb, cand_lr], "pr_auc")
    d2 = select_best_model([cand_lr, cand_xgb], "pr_auc")
    assert d1.selected_model == d2.selected_model == "logistic_regression"

    missing_k = tied.model_copy(update={"precision_at_k": None})
    with pytest.raises(ValidationFailed):
        select_best_model(
            [SelectionCandidate("run_lr_11111111", "logistic_regression", missing_k)],
            "precision_at_k",
        )

    with pytest.raises(ValidationFailed):
        select_best_model([], "pr_auc")

    with pytest.raises(ValidationFailed):
        validate_metric_config("precision_at_k", None)


def test_precision_at_k_boundaries_and_clamp_warning():
    y_true = [1, 1, 0, 0, 1, 0]
    perfect_scores = [0.95, 0.9, 0.2, 0.1, 0.85, 0.05]
    inverse_scores = [0.05, 0.1, 0.8, 0.9, 0.15, 0.95]

    m_top3 = compute_metrics(y_true, perfect_scores, k=3)
    m_inv3 = compute_metrics(y_true, inverse_scores, k=3)
    assert m_top3.precision_at_k == 1.0
    assert m_inv3.precision_at_k == 0.0
    assert m_top3.pr_auc is not None and m_inv3.pr_auc is not None
    assert m_top3.pr_auc > m_inv3.pr_auc

    # K larger than split clamps to full split size and matches base rate
    m_over = compute_metrics(y_true, perfect_scores, k=100)
    assert m_over.precision_at_k == pytest.approx(np.mean(y_true))
    warn = k_clamp_warning(100, len(y_true), "validation")
    assert warn is not None and "100" in warn
    assert k_clamp_warning(3, len(y_true), "validation") is None


def test_single_touch_test_evaluator_allows_one_touch_and_never_refits():
    df = _build_synthetic_leads_df(60, seed=11, include_missing=True)
    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=["pages_visited", "lead_source"],
        seed=42,
    )
    prep = temporary_build_preprocessor(
        "logistic_regression", split.numeric_columns, split.categorical_columns
    )
    run = train_logistic_regression_run(
        split,
        prep,
        dataset=DatasetFingerprint(sha256="a" * 64, rows=len(df), columns=df.shape[1]),
        prediction_moment="before demo",
        primary_metric="pr_auc",
        k=5,
    )

    scaler = run.pipeline.named_transformers_["num"].named_steps["scaler"]
    train_mean_before = float(scaler.mean_[0])

    # Inject extreme value in X_test to verify pipeline is only transformed, never refitted
    X_test_mod = split.X_test.copy()
    X_test_mod.loc[0, "pages_visited"] = 999_999.0

    evaluator = SingleTouchTestEvaluator(X_test_mod, split.y_test)
    assert evaluator.touch_count == 0

    metrics, _ = evaluator.evaluate_once(run.model, run.pipeline, run_id=run.run_id, k=5)
    assert evaluator.touch_count == 1
    assert evaluator.evaluated_run_id == run.run_id
    _assert_metrics_in_unit_range(metrics, expect_k=True)
    np.testing.assert_allclose(scaler.mean_[0], train_mean_before)

    with pytest.raises(RuntimeError, match="already been evaluated once"):
        evaluator.evaluate_once(run.model, run.pipeline, run_id=run.run_id, k=5)


@h_settings(max_examples=15, deadline=None)
@given(
    lr_score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    xgb_score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_select_best_model_property_always_picks_max(lr_score: float, xgb_score: float):
    lr_m = Metrics(pr_auc=lr_score, roc_auc=0.5, f1=0.5, precision_at_k=0.5)
    xgb_m = Metrics(pr_auc=xgb_score, roc_auc=0.5, f1=0.5, precision_at_k=0.5)
    decision = select_best_model(
        [
            SelectionCandidate("run_lr_11111111", "logistic_regression", lr_m),
            SelectionCandidate("run_xgb_22222222", "xgboost", xgb_m),
        ],
        "pr_auc",
    )
    chosen_score = decision.candidate_scores[decision.selected_model]
    assert chosen_score == max(lr_score, xgb_score)


# --- T-020: XGBoost unit & property tests --------------------------------------------
@h_settings(max_examples=10, deadline=None)
@given(
    n_rows=st.integers(min_value=50, max_value=100),
    seed=st.integers(min_value=0, max_value=5000),
    k=st.one_of(st.none(), st.integers(min_value=1, max_value=20)),
)
def test_xgboost_properties_per_model_preprocessing_and_determinism(
    n_rows: int, seed: int, k: int | None
):
    df = _build_synthetic_leads_df(n_rows, seed=seed + 31, include_missing=True)
    features = ["pages_visited", "emails_opened", "lead_source", "industry"]
    fingerprint = DatasetFingerprint(sha256="b" * 64, rows=len(df), columns=df.shape[1])

    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=features,
        seed=seed,
    )
    prep_a = temporary_build_preprocessor(
        "xgboost", split.numeric_columns, split.categorical_columns
    )
    prep_b = temporary_build_preprocessor(
        "xgboost", split.numeric_columns, split.categorical_columns
    )

    run_a = train_xgboost_run(
        split,
        prep_a,
        dataset=fingerprint,
        prediction_moment="before first call",
        primary_metric="pr_auc",
        k=k,
        run_id="run_xgb_det_aaaa",
    )
    run_b = train_xgboost_run(
        split,
        prep_b,
        dataset=fingerprint,
        prediction_moment="before first call",
        primary_metric="pr_auc",
        k=k,
        run_id="run_xgb_det_bbbb",
    )

    assert run_a.experiment_record.model_name == "xgboost"
    assert run_a.experiment_record.preprocessing_config["numeric_scaler"] == "none"
    assert run_a.experiment_record.score_type == "relative"
    assert run_a.experiment_record.test_metrics is None
    assert run_a.experiment_record.selected_for_test is False
    assert run_a.experiment_record.test_evaluation_count == 0
    assert "xgboost" in run_a.experiment_record.library_versions
    _assert_metrics_in_unit_range(
        run_a.experiment_record.validation_metrics, expect_k=k is not None
    )

    assert run_a.metadata.model_type == "xgboost"
    assert run_a.metadata.classes == [0, 1]
    assert list(run_a.model.classes_) == [0, 1]
    assert set(run_a.metadata.feature_groups.keys()) == set(run_a.metadata.feature_names_out)
    assert set(run_a.metadata.feature_groups.values()).issubset(set(features))

    X_val_a = run_a.pipeline.transform(split.X_valid)
    X_val_b = run_b.pipeline.transform(split.X_valid)
    assert X_val_a.shape[1] == len(run_a.metadata.feature_names_out)
    assert run_a.experiment_record.validation_metrics == run_b.experiment_record.validation_metrics
    np.testing.assert_allclose(
        run_a.model.predict_proba(X_val_a),
        run_b.model.predict_proba(X_val_b),
    )


def test_xgboost_never_touches_test_split_during_training():
    df = _build_synthetic_leads_df(60, seed=19, include_missing=True)
    split = temporary_prepare_split(
        df,
        target_column="converted",
        positive_label="1",
        confirmed_features=["pages_visited", "lead_source"],
        seed=42,
    )
    guarded = PreparedSplit(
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
    prep = temporary_build_preprocessor("xgboost", split.numeric_columns, split.categorical_columns)
    run = train_xgboost_run(
        guarded,
        prep,
        dataset=DatasetFingerprint(sha256="c" * 64, rows=len(df), columns=df.shape[1]),
        prediction_moment="before call",
        primary_metric="pr_auc",
        k=5,
    )
    assert run.experiment_record.test_metrics is None


def test_xgboost_positive_class_last_on_string_target():
    rng = np.random.default_rng(77)
    n = 90
    is_pos = np.array([1] * 45 + [0] * 45)
    rng.shuffle(is_pos)
    df = pd.DataFrame(
        {
            "signal": np.where(is_pos == 1, 10.0, -10.0) + rng.normal(0, 0.5, size=n),
            "segment": np.where(is_pos == 1, "enterprise", "smb"),
            "outcome": ["converted" if flag else "not_converted" for flag in is_pos],
        }
    )
    split = temporary_prepare_split(
        df,
        target_column="outcome",
        positive_label="converted",
        confirmed_features=["signal", "segment"],
        seed=42,
    )
    prep = temporary_build_preprocessor("xgboost", split.numeric_columns, split.categorical_columns)
    run = train_xgboost_run(
        split,
        prep,
        dataset=DatasetFingerprint(sha256="d" * 64, rows=len(df), columns=df.shape[1]),
        prediction_moment="before demo",
        primary_metric="roc_auc",
        k=10,
    )
    assert list(run.model.classes_) == [0, 1]
    assert run.metadata.positive_label == "converted"
    probe = pd.DataFrame({"signal": [12.0, -12.0], "segment": ["enterprise", "smb"]})
    probs = run.model.predict_proba(run.pipeline.transform(probe))[:, -1]
    assert probs[0] > probs[1]


# --- Full API + job integration tests (LR + XGBoost + evaluation protocol) -----------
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
    assert upload.status_code == 201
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
            "primary_metric": "pr_auc",
            "k": 20,
        },
    )
    assert cfg.status_code == 200
    return session_id


def test_full_job_compares_lr_and_xgboost_and_evaluates_test_once(client, configured_session):
    state = client.app.state.sieve

    res1 = client.post(
        f"/api/v1/sessions/{configured_session}/train",
        json={"models": ["logistic_regression", "xgboost"], "seed": 42},
    )
    assert res1.status_code == 202
    job1_id = res1.json()["job_id"]
    state.jobs.wait(job1_id, timeout=20)

    job1 = client.get(f"/api/v1/sessions/{configured_session}/jobs/{job1_id}").json()
    assert job1["status"] == "SUCCEEDED", job1
    result1 = job1["result"]
    assert result1["selection_basis"] == "validation_selection"
    assert result1["test_evaluation_count"] == 1
    assert result1["selected_model"] in ("logistic_regression", "xgboost")

    by_model = {m["model_name"]: m for m in result1["models"]}
    lr_id = by_model["logistic_regression"]["run_id"]
    xgb_id = by_model["xgboost"]["run_id"]
    lr_rec = load_experiment_record(state.store, configured_session, lr_id)
    xgb_rec = load_experiment_record(state.store, configured_session, xgb_id)

    # Same split, seed, and dataset fingerprint; per-model preprocessing config
    assert lr_rec.seed == xgb_rec.seed == 42
    assert lr_rec.split_strategy == xgb_rec.split_strategy
    assert lr_rec.split_class_balance == xgb_rec.split_class_balance
    assert lr_rec.dataset == xgb_rec.dataset
    assert lr_rec.preprocessing_config["source"] == "a2_t015"
    assert lr_rec.preprocessing_config["profile"] == "logistic_regression"
    assert xgb_rec.preprocessing_config["source"] == "a2_t015"
    assert xgb_rec.preprocessing_config["profile"] == "xgboost"
    lr_dir = state.store.resolve_in_session(configured_session, RUNS_DIRNAME, lr_id)
    assert joblib.load(lr_dir / PIPELINE_FILENAME).scaler_ is not None

    # Selection matches highest validation pr_auc (deterministic tie-break)
    expected_winner = select_best_model(
        [
            SelectionCandidate(lr_id, "logistic_regression", lr_rec.validation_metrics),
            SelectionCandidate(xgb_id, "xgboost", xgb_rec.validation_metrics),
        ],
        "pr_auc",
    )
    assert result1["selected_model"] == expected_winner.selected_model
    assert result1["selected_run_id"] == expected_winner.selected_run_id

    # Only the selected model was evaluated on test, exactly once
    winner_rec = lr_rec if result1["selected_model"] == "logistic_regression" else xgb_rec
    loser_rec = xgb_rec if result1["selected_model"] == "logistic_regression" else lr_rec
    assert winner_rec.selected_for_test is True
    assert winner_rec.test_evaluation_count == 1
    assert winner_rec.test_metrics is not None
    _assert_metrics_in_unit_range(winner_rec.test_metrics, expect_k=True)
    assert loser_rec.selected_for_test is False
    assert loser_rec.test_evaluation_count == 0
    assert loser_rec.test_metrics is None

    # Baselines carry both validation and test metrics
    baselines = load_baselines_record(state.store, configured_session)["baselines"]
    assert [b["name"] for b in baselines] == ["random_ranking", "prior_rate"]
    for b in baselines:
        assert b["validation_metrics"] is not None
        assert b["test_metrics"] is not None

    # Persisted evaluation.json matches job result
    eval_path = state.store.resolve_in_session(
        configured_session, RUNS_DIRNAME, EVALUATION_FILENAME
    )
    assert eval_path.is_file()
    saved_eval = load_evaluation_record(state.store, configured_session)
    assert saved_eval["selected_model"] == result1["selected_model"]
    assert saved_eval["test_evaluation_count"] == 1

    # Reload XGBoost artifacts as A4 will
    xgb_dir = state.store.resolve_in_session(configured_session, RUNS_DIRNAME, xgb_id)
    xgb_meta = load_run_metadata(state.store, configured_session, xgb_id)
    reloaded_pipe = joblib.load(xgb_dir / PIPELINE_FILENAME)
    reloaded_model = joblib.load(xgb_dir / MODEL_FILENAME)
    raw_df = pd.read_csv(state.store.dataset_path(configured_session))
    X_sample = reloaded_pipe.transform(raw_df[xgb_meta.input_columns].head(8))
    assert X_sample.shape == (8, len(xgb_meta.feature_names_out))
    probs = reloaded_model.predict_proba(X_sample)[:, -1]
    assert probs.shape == (8,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    # Re-running with the same seed is completely deterministic
    res2 = client.post(
        f"/api/v1/sessions/{configured_session}/train",
        json={"models": ["logistic_regression", "xgboost"], "seed": 42},
    )
    job2_id = res2.json()["job_id"]
    state.jobs.wait(job2_id, timeout=20)
    result2 = client.get(f"/api/v1/sessions/{configured_session}/jobs/{job2_id}").json()["result"]
    assert result2["selected_model"] == result1["selected_model"]
    assert result2["baselines"] == result1["baselines"]
    by_model2 = {m["model_name"]: m for m in result2["models"]}
    xgb_rec2 = load_experiment_record(
        state.store, configured_session, by_model2["xgboost"]["run_id"]
    )
    assert xgb_rec2.validation_metrics == xgb_rec.validation_metrics
    assert xgb_rec2.test_metrics == xgb_rec.test_metrics


def test_tabpfn_only_job_skips_cleanly_without_touching_test(
    client, configured_session, monkeypatch
):
    monkeypatch.setattr(
        "app.ml.train.tabpfn_status",
        lambda: (False, "TabPFN v2 weights are not cached locally."),
    )
    state = client.app.state.sieve
    res = client.post(
        f"/api/v1/sessions/{configured_session}/train",
        json={"models": ["tabpfn"], "seed": 42},
    )
    assert res.status_code == 202
    job_id = res.json()["job_id"]
    state.jobs.wait(job_id, timeout=15)

    job = client.get(f"/api/v1/sessions/{configured_session}/jobs/{job_id}").json()
    assert job["status"] == "SUCCEEDED"
    result = job["result"]
    assert result["run_ids"] == []
    assert result["selected_model"] is None
    assert result["test_evaluation_count"] == 0
    for baseline in result["baselines"]:
        assert baseline["test_metrics"] is None


def test_bootstrap_confidence_intervals_deterministic_valid_and_single_touch(
    client, configured_session
):
    """T-037: deterministic 95% bootstrap CIs computed from single holdout evaluation."""
    rng = np.random.default_rng(13)
    y = np.array([1] * 60 + [0] * 140, dtype=np.int64)
    scores = np.clip(0.25 + 0.45 * y + rng.normal(0.0, 0.15, size=len(y)), 0.01, 0.99)

    ci_a = compute_bootstrap_confidence_intervals(y, scores, k=20, seed=42, n_bootstrap=200)
    ci_b = compute_bootstrap_confidence_intervals(y, scores, k=20, seed=42, n_bootstrap=200)
    assert ci_a == ci_b
    point = compute_metrics(y, scores, k=20)
    for key in (
        "pr_auc",
        "roc_auc",
        "precision_at_k",
        "f1",
        "precision",
        "recall",
        "brier",
        "log_loss",
    ):
        assert key in ci_a
        interval = ci_a[key]
        assert interval.lower <= interval.upper
        assert interval.confidence_level == 0.95
        assert interval.n_bootstrap == 200
        val = getattr(point, key)
        assert val is not None
        assert interval.lower <= val + 0.15 and val <= interval.upper + 0.15

    # End-to-end API: selected winner exposes CIs, non-selected model has None
    state = client.app.state.sieve
    res = client.post(
        f"/api/v1/sessions/{configured_session}/train",
        json={"models": ["logistic_regression", "xgboost"], "seed": 42},
    )
    assert res.status_code == 202
    job_id = res.json()["job_id"]
    state.jobs.wait(job_id, timeout=20)
    cmp = client.get(f"/api/v1/sessions/{configured_session}/models").json()
    winner = next(m for m in cmp["models"] if m["model_name"] == cmp["selected_model"])
    loser = next(m for m in cmp["models"] if m["model_name"] != cmp["selected_model"])
    assert winner["test_confidence_intervals"] is not None
    assert "pr_auc" in winner["test_confidence_intervals"]
    assert "brier" in winner["test_confidence_intervals"]
    assert loser["test_confidence_intervals"] is None
