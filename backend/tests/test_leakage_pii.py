"""Leakage and PII detection (T-013). Property tests on small synthetic frames and the fixtures:
each rule fires on a frame with the problem and not on a clean one; findings are stable and
never contain cell values.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from app.config.thresholds import get_thresholds
from app.data import finding_codes as codes
from app.data.leakage import detect_leakage, is_before_contact
from app.data.pii import detect_pii, kind_from_name
from app.schemas.common import Severity
from tests.conftest import FIXTURES

T = get_thresholds()
ROWS = 200
TARGET = "converted"
BEFORE_CALL = "after the lead is created, before the first sales call"
LEAKAGE_CODES = {
    codes.LEAKAGE_STRONG_PREDICTOR,
    codes.LEAKAGE_POST_OUTCOME_NAME,
    codes.LEAKAGE_AFTER_PREDICTION_MOMENT,
}


def base_frame(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "industry": rng.choice(["zq_retail", "zq_finance", "zq_software"], ROWS),
            "pages_visited": rng.integers(0, 40, ROWS),
            TARGET: rng.integers(0, 2, ROWS),
        }
    )


def _fixture(name: str) -> pd.DataFrame:
    return pd.read_csv(FIXTURES / name)


def _by_column(findings) -> dict[str, str]:
    return {f.column: f.code for f in findings}


# --- leakage ---------------------------------------------------------------------------
def test_clean_frame_has_no_leakage():
    assert detect_leakage(base_frame(), TARGET, BEFORE_CALL) == []


@pytest.mark.parametrize("name", ["clean_leads.csv", "duplicate_entities.csv", "pii_leads.csv"])
def test_clean_fixtures_have_no_leakage(name):
    assert detect_leakage(_fixture(name), TARGET, BEFORE_CALL) == []


def test_leaky_fixture_columns_are_strong_predictors():
    found = _by_column(detect_leakage(_fixture("leaky_leads.csv"), TARGET, BEFORE_CALL))
    assert found == {
        "converted_flag_copy": codes.LEAKAGE_STRONG_PREDICTOR,
        "deal_stage": codes.LEAKAGE_STRONG_PREDICTOR,
    }


def test_numeric_copy_of_target_is_flagged_and_noise_is_not():
    df = base_frame()
    rng = np.random.default_rng(1)
    df["score_after_close"] = df[TARGET] * 10 + rng.normal(0, 0.5, ROWS)
    df["noise"] = rng.normal(0, 1, ROWS)
    found = _by_column(detect_leakage(df, TARGET, BEFORE_CALL))
    assert found == {"score_after_close": codes.LEAKAGE_STRONG_PREDICTOR}


def test_inverted_predictor_is_flagged():
    df = base_frame()
    df["lost_flag"] = 1 - df[TARGET]
    assert _by_column(detect_leakage(df, TARGET, BEFORE_CALL)) == {
        "lost_flag": codes.LEAKAGE_STRONG_PREDICTOR
    }


def test_unique_id_text_is_not_scored_as_predictor():
    df = base_frame()
    df["lead_ref"] = [f"zq_lead_{i:04d}" for i in range(ROWS)]  # would be "perfect" in-sample
    assert detect_leakage(df, TARGET, BEFORE_CALL) == []


@pytest.mark.parametrize(
    "column", ["deal_stage", "close_date", "OpportunityStatus", "converted_at"]
)
def test_post_outcome_names_are_flagged(column):
    df = base_frame()
    df[column] = np.random.default_rng(2).choice(["zq_a", "zq_b", "zq_c"], ROWS)  # no signal
    assert _by_column(detect_leakage(df, TARGET, BEFORE_CALL)) == {
        column: codes.LEAKAGE_POST_OUTCOME_NAME
    }


def test_contact_activity_flagged_only_before_contact():
    df = base_frame()
    df["duration"] = np.random.default_rng(3).integers(0, 600, ROWS)  # no signal here
    before = _by_column(detect_leakage(df, TARGET, "before contacting the client"))
    assert before == {"duration": codes.LEAKAGE_AFTER_PREDICTION_MOMENT}
    assert detect_leakage(df, TARGET, "after the first call, before the demo is booked") != []
    assert detect_leakage(df, TARGET, "at the end of each week") == []


@pytest.mark.parametrize(
    ("moment", "expected"),
    [
        ("before contacting", True),
        ("Before the first sales call", True),
        ("before first touch", True),
        ("after the lead is created", False),
        ("after the demo", False),
    ],
)
def test_is_before_contact(moment, expected):
    assert is_before_contact(moment) is expected


def test_only_listed_features_are_checked():
    df = _fixture("leaky_leads.csv")
    found = detect_leakage(df, TARGET, BEFORE_CALL, features=["industry", "deal_stage"])
    assert _by_column(found) == {"deal_stage": codes.LEAKAGE_STRONG_PREDICTOR}
    assert detect_leakage(df, TARGET, BEFORE_CALL, features=[]) == []


def test_missing_target_column_returns_nothing():
    assert detect_leakage(base_frame(), "no_such_column", BEFORE_CALL) == []


def test_non_binary_target_still_checks_names():
    df = base_frame()
    df[TARGET] = np.arange(ROWS) % 3
    df["deal_stage"] = df[TARGET].astype(str)
    assert _by_column(detect_leakage(df, TARGET, BEFORE_CALL)) == {
        "deal_stage": codes.LEAKAGE_POST_OUTCOME_NAME
    }


def test_leakage_findings_are_warnings_with_stable_ids():
    df = _fixture("leaky_leads.csv")
    first = detect_leakage(df, TARGET, BEFORE_CALL)
    second = detect_leakage(df.copy(), TARGET, BEFORE_CALL)
    assert [f.id for f in first] == [f.id for f in second]
    for f in first:
        assert f.severity == Severity.WARNING
        assert f.id == f"{f.code}:{f.column}"
        assert set(f.details) <= codes.DETAIL_KEYS


def test_leakage_does_not_modify_input():
    df = _fixture("leaky_leads.csv")
    before = df.copy()
    detect_leakage(df, TARGET, BEFORE_CALL)
    pd.testing.assert_frame_equal(df, before)


# --- PII -------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("column", "kind"),
    [
        ("full_name", "person_name"),
        ("FirstName", "person_name"),
        ("contact_name", "person_name"),
        ("name", "person_name"),
        ("company_name", None),
        ("account_name", None),
        ("email", "email"),
        ("email_address", "email"),
        ("emails_opened", None),
        ("phone", "phone"),
        ("mobile_number", "phone"),
        ("street_address", "address"),
        ("date_of_birth", "identity"),
        ("linkedin_url", "online"),
        ("Notes", "free_text"),
        ("industry", None),
        ("lead_id", None),
    ],
)
def test_kind_from_name(column, kind):
    assert kind_from_name(column) == kind


def test_pii_fixture_columns_are_flagged_and_excluded():
    findings = detect_pii(_fixture("pii_leads.csv"))
    assert {f.column for f in findings} == {"full_name", "email", "phone", "notes"}
    assert all(f.code == codes.LIKELY_PII and f.severity == Severity.INFO for f in findings)
    assert all("left out of the model" in f.message for f in findings)


@pytest.mark.parametrize("name", ["clean_leads.csv", "leaky_leads.csv", "duplicate_entities.csv"])
def test_fixtures_without_pii_have_no_pii_findings(name):
    assert detect_pii(_fixture(name)) == []


def test_confirmed_pii_feature_is_a_warning():
    findings = detect_pii(_fixture("pii_leads.csv"), confirmed_features=["email", "industry"])
    severity = {f.column: f.severity for f in findings}
    assert severity["email"] == Severity.WARNING
    assert severity["phone"] == Severity.INFO


def test_pii_found_by_values_under_a_neutral_name():
    df = base_frame()
    df["contact_info"] = [f"zq.person{i}@example.org" for i in range(ROWS)]
    df["ref"] = [f"+44 20 7946 {i:04d}" for i in range(ROWS)]
    found = {f.column: f for f in detect_pii(df)}
    assert set(found) == {"contact_info", "ref"}
    assert found["contact_info"].details == {"count": ROWS, "pct": 100.0}
    assert "email" in found["contact_info"].message
    assert "phone" in found["ref"].message


def test_value_share_below_threshold_is_not_flagged():
    df = base_frame()
    share = int(ROWS * T.pii_value_match_fraction) - 1
    df["ref_code"] = ["zq.person@example.org"] * share + ["zq_ok"] * (ROWS - share)
    df["company_size"] = ["201-1000", "11-50", "1-10", "51-200"] * (ROWS // 4)
    assert detect_pii(df) == []


def _string_cells(df: pd.DataFrame) -> set[str]:
    cells = set()
    for column in df.columns:
        for value in df[column].dropna():
            if isinstance(value, str) and len(value.strip()) >= 3:
                cells.add(value.strip())
    return cells - {str(c) for c in df.columns}


@pytest.mark.parametrize("name", ["pii_leads.csv", "leaky_leads.csv"])
def test_no_cell_value_in_serialized_findings(name):
    df = _fixture(name)
    findings = detect_pii(df, confirmed_features=list(df.columns)) + detect_leakage(
        df, TARGET, BEFORE_CALL
    )
    assert findings
    text = json.dumps([f.model_dump(mode="json") for f in findings])
    assert not {cell for cell in _string_cells(df) if cell in text}
    assert "example.com" not in text
