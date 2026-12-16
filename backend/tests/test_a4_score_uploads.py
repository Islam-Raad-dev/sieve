"""A4 scoring integration tests for staged, session-local CSVs and real A3 runs."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from app.config.thresholds import get_thresholds
from app.core.errors import FileTooLarge, SessionCorrupted, UploadError, ValidationFailed
from app.scoring import uploads
from app.scoring.score import score_leads, score_uploaded_leads
from app.scoring.uploads import read_new_leads, stage_new_leads
from tests.helpers.leads import make_leads, to_csv_bytes
from tests.helpers.model_fixture import build_model_run

MAX_BYTES = get_thresholds().max_upload_bytes


def test_successful_upload_leaves_only_the_atomic_result(store):
    session = store.create(b"age\n30\n").session_id
    data = b"age\n40\n"
    upload_id = stage_new_leads(store, session, "leads.csv", data, MAX_BYTES)
    assert read_new_leads(store, session, upload_id) == data
    directory = store.resolve_in_session(session, "uploads")
    assert [path.name for path in directory.iterdir()] == [f"{upload_id}.csv"]


@pytest.mark.parametrize("cleanup_fails", [False, True], ids=["cleanup", "cleanup-error"])
def test_upload_replacement_failure_preserves_primary_error(store, monkeypatch, cleanup_fails):
    session = store.create(b"age\n30\n").session_id
    primary = OSError("primary upload replacement error")
    replace = Mock(side_effect=primary)
    unlink = Mock(side_effect=OSError("cleanup error") if cleanup_fails else None)
    with monkeypatch.context() as patch:
        patch.setattr(uploads.os, "replace", replace)
        if cleanup_fails:
            patch.setattr(uploads.os, "unlink", unlink)
        with pytest.raises(OSError) as error:
            stage_new_leads(store, session, "leads.csv", b"age\n40\n", MAX_BYTES)
    assert error.value is primary
    replace.assert_called_once()
    temporary, destination = map(Path, replace.call_args.args)
    assert temporary.suffix == ".tmp"
    assert not destination.exists()
    assert temporary.exists() == cleanup_fails
    if cleanup_fails:
        unlink.assert_called_once_with(str(temporary))


@pytest.mark.parametrize(
    ("model", "seed", "calibrate", "kind"),
    [
        ("logistic_regression", 1, False, "relative_score"),
        ("xgboost", 2, True, "calibrated_probability"),
        ("random_forest", 2, True, "calibrated_probability"),
    ],
)
def test_score_upload_matches_saved_model_and_preserves_history(
    store, model, seed, calibrate, kind
):
    historical = to_csv_bytes(make_leads(seed=seed))
    session = store.create(historical).session_id
    run = build_model_run(store, session, model_name=model, calibrate=calibrate)
    artifacts = {path.name: path.read_bytes() for path in run.run_dir.iterdir()}
    leads = make_leads(9, seed=7).drop(columns=["converted"])
    leads = pd.concat([leads, leads.iloc[[0]]], ignore_index=True)
    other_session = store.create(historical).session_id

    for frame in (leads, leads.iloc[::-1].reset_index(drop=True)):
        upload = stage_new_leads(store, session, "leads.csv", to_csv_bytes(frame), MAX_BYTES)
        result = score_uploaded_leads(store, session, upload)
        assert result == score_leads(store, session, frame)
        assert result.score_kind == kind
        assert result.model_name == model
        assert result.model_version == f"{run.run_id} (v1.0)"
        assert result.scored_count == len(frame)
        assert sorted(lead.row_index for lead in result.leads) == list(range(len(frame)))
        twin_positions = set(frame.index[frame.eq(frame.iloc[0]).all(axis=1)])
        twins = [lead for lead in result.leads if lead.row_index in twin_positions]
        assert len(twins) == 2 and twins[0].score == twins[1].score
        assert twins[0].row_index < twins[1].row_index
        with pytest.raises(ValidationFailed, match="new-leads file was not found"):
            score_uploaded_leads(store, other_session, upload)

    assert store.dataset_path(session).read_bytes() == historical
    assert {path.name: path.read_bytes() for path in run.run_dir.iterdir()} == artifacts
    assert len(list(store.resolve_in_session(session, "uploads").glob("*.csv"))) == 2


@pytest.mark.parametrize(
    ("name", "content", "code"),
    [
        ("leads.xlsx", b"age\n30\n", "UNSUPPORTED_FILE_TYPE"),
        ("leads.csv", b"", "EMPTY_FILE"),
        ("leads.csv", b"age\n", "EMPTY_DATASET"),
        ("leads.csv", b"age\n\xff\n", "UNSUPPORTED_ENCODING"),
        ("leads.csv", b'age\n"broken\n', "MALFORMED_CSV"),
        ("leads.csv", b"age\n30,40\n", "MALFORMED_CSV"),
    ],
)
def test_bad_upload_does_not_create_storage(store, name, content, code):
    session = store.create(b"a,b\n1,2\n").session_id
    with pytest.raises(UploadError) as error:
        stage_new_leads(store, session, name, content, MAX_BYTES)
    assert error.value.code == code
    assert not store.resolve_in_session(session, "uploads").exists()


def test_configured_limit_checked_before_storage(store):
    session = store.create(b"a,b\n1,2\n").session_id
    with pytest.raises(FileTooLarge):
        stage_new_leads(store, session, "new.csv", b"age\n30\n", 4)
    assert not store.resolve_in_session(session, "uploads").exists()


def test_scoring_uses_saved_features_but_rejects_personal_data_corrections(store, monkeypatch):
    session = store.create(to_csv_bytes(make_leads())).session_id
    build_model_run(store, session, features=["company_size"])
    only_feature = stage_new_leads(store, session, "leads.CSV", b"company_size\n30\n", MAX_BYTES)
    meta = store.load(session)
    store.save_metadata(meta.model_copy(update={"config": {"confirmed_features": ["noise"]}}))
    assert score_uploaded_leads(store, session, only_feature).scored_count == 1
    missing = stage_new_leads(store, session, "leads.csv", b"noise\n1\n", MAX_BYTES)
    with pytest.raises(ValidationFailed, match="Required columns are missing: company_size"):
        score_uploaded_leads(store, session, missing)

    config = {"confirmed_features": ["noise"], "personal_data_columns": ["company_size"]}
    store.save_metadata(meta.model_copy(update={"config": config}))
    predict = Mock(side_effect=AssertionError("Prohibited inputs reached inference."))
    monkeypatch.setattr("app.scoring.score.score_frame", predict)
    with pytest.raises(ValidationFailed, match="now marked as personal data"):
        score_uploaded_leads(store, session, only_feature)
    predict.assert_not_called()


def test_scoring_upload_refuses_missing_model_and_corrupt_required_artifacts(store):
    session = store.create(to_csv_bytes(make_leads(seed=2))).session_id
    data = to_csv_bytes(make_leads(3).drop(columns=["converted"]))
    upload = stage_new_leads(store, session, "leads.csv", data, MAX_BYTES)
    with pytest.raises(ValidationFailed, match="No trained model was found"):
        score_uploaded_leads(store, session, upload)

    run = build_model_run(store, session, calibrate=True)
    calibrator = run.run_dir / "calibrator.joblib"
    valid_calibrator = calibrator.read_bytes()
    calibrator.unlink()
    with pytest.raises(SessionCorrupted, match="calibrator file is missing"):
        score_uploaded_leads(store, session, upload)
    calibrator.write_bytes(valid_calibrator)
    (run.run_dir / "model.joblib").write_bytes(b"corrupt")
    with pytest.raises(SessionCorrupted, match="unreadable model or pipeline"):
        score_uploaded_leads(store, session, upload)


def test_scoring_upload_keeps_ranking_on_optional_factor_failure(store, monkeypatch):
    session = store.create(to_csv_bytes(make_leads())).session_id
    build_model_run(store, session, model_name="random_forest")
    frame = make_leads(7).drop(columns=["converted"])
    frame.loc[0, "industry"] = "untouched-category"
    upload = stage_new_leads(store, session, "new.csv", to_csv_bytes(frame), MAX_BYTES)
    direct = score_leads(store, session, frame, factor_rows=0)
    monkeypatch.setattr(
        "app.scoring.score.compute_tree_grouped_shap", Mock(side_effect=RuntimeError("private"))
    )
    result = score_uploaded_leads(store, session, upload)
    assert result.leads == direct.leads
    assert [finding.code for finding in result.warnings] == [
        "UNSEEN_CATEGORY",
        "TOP_FACTORS_UNAVAILABLE",
    ]
