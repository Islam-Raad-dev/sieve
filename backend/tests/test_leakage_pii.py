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


def _warnings(findings):
    return [f for f in findings if f.severity == Severity.WARNING]


@pytest.mark.parametrize("name", ["clean_leads.csv", "duplicate_entities.csv", "pii_leads.csv"])
def test_clean_fixtures_have_no_high_or_medium_leakage(name):
    findings = detect_leakage(_fixture(name), TARGET, BEFORE_CALL)
    assert _warnings(findings) == []
    # Recall first: uncertain names stay listed for review as low-risk INFO, never dropped.
    assert all(f.risk == "low" and f.severity == Severity.INFO for f in findings)


def test_leaky_fixture_columns_are_strong_predictors():
    found = _by_column(_warnings(detect_leakage(_fixture("leaky_leads.csv"), TARGET, BEFORE_CALL)))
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


def test_leakage_severity_follows_risk_and_ids_are_stable():
    df = _fixture("leaky_leads.csv")
    first = detect_leakage(df, TARGET, BEFORE_CALL)
    second = detect_leakage(df.copy(), TARGET, BEFORE_CALL)
    assert [f.id for f in first] == [f.id for f in second]
    for f in first:
        assert f.risk in {"high", "medium", "low"}
        assert f.severity == (Severity.INFO if f.risk == "low" else Severity.WARNING)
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
        ("owner", "person_name"),
        ("sales_rep", "person_name"),
        ("assignee", "person_name"),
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
    phones = int(ROWS * T.pii_value_match_fraction) - 1
    df["ref_code"] = ["+44 20 7946 0000"] * phones + ["zq_ok"] * (ROWS - phones)
    emails = T.pii_email_min_count - 1
    df["misc"] = ["zq.person@example.org"] * emails + ["zq_ok"] * (ROWS - emails)
    df["company_size"] = ["201-1000", "11-50", "1-10", "51-200"] * (ROWS // 4)
    assert detect_pii(df) == []


def test_a_few_emails_are_enough():
    df = base_frame()
    share = max(T.pii_email_min_count, int(ROWS * T.pii_email_match_fraction))
    df["misc"] = ["zq.person@example.org"] * share + ["zq_ok"] * (ROWS - share)
    found = {f.column: f for f in detect_pii(df)}
    assert set(found) == {"misc"}
    assert "email" in found["misc"].message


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


# --- risk levels (recall first) --------------------------------------------------------
OLD_NAME_WORDS = [
    "stage",
    "status",
    "won",
    "lost",
    "closed",
    "close",
    "outcome",
    "result",
    "opportunity",
    "opp",
    "deal",
    "contract",
    "signed",
    "churn",
    "churned",
    "revenue",
    "acv",
    "invoice",
    "invoiced",
    "payment",
    "paid",
    "renewal",
]
OLD_CONTACT_WORDS = [
    "duration",
    "call",
    "calls",
    "called",
    "contact",
    "contacts",
    "contacted",
    "meeting",
    "meetings",
    "demo",
    "demos",
]


@pytest.mark.parametrize("word", OLD_NAME_WORDS + OLD_CONTACT_WORDS)
def test_every_word_that_flagged_before_still_flags(word):
    df = base_frame()
    df[f"zq_{word}"] = np.random.default_rng(5).choice(["zq_a", "zq_b"], ROWS)  # no signal
    found = {f.column for f in detect_leakage(df, TARGET, "before contacting the client")}
    assert f"zq_{word}" in found


def _risk(df, column, moment=BEFORE_CALL):
    found = {f.column: f for f in detect_leakage(df, TARGET, moment)}
    return found[column].risk if column in found else None


def test_fill_pattern_is_caught():
    df = base_frame()
    rng = np.random.default_rng(6)
    filled = rng.random(ROWS) < np.where(df[TARGET] == 1, 0.9, 0.1)
    df["zq_field"] = np.where(filled, rng.integers(1, 100, ROWS), np.nan)
    finding = next(f for f in detect_leakage(df, TARGET, BEFORE_CALL) if f.column == "zq_field")
    assert (finding.code, finding.risk) == (codes.LEAKAGE_FILL_PATTERN, "high")
    assert finding.details == {"threshold": T.leakage_fill_pattern_high_auc}


def test_unusually_strong_neutral_column_is_medium():
    df = base_frame()
    df["zq_score"] = np.random.default_rng(7).normal(0, 1, ROWS) + 1.8 * df[TARGET]
    finding = next(f for f in detect_leakage(df, TARGET, BEFORE_CALL) if f.column == "zq_score")
    assert (finding.code, finding.risk) == (codes.LEAKAGE_UNUSUALLY_STRONG, "medium")


@pytest.mark.parametrize(
    ("column", "before", "after"),
    [
        ("lead_status", "high", "high"),
        ("employment_status", "low", "low"),
        ("customer_tier", "medium", "medium"),
        ("annual_revenue", "low", "low"),
        ("deal_revenue", "medium", "medium"),
        ("updated_at", "medium", "medium"),
        ("last_activity_date", "medium", "medium"),
        ("num_contacts", "high", None),
        ("contact_role", "low", None),
        ("num_followups", "medium", None),
        ("demo_requested", "low", None),
        ("signup_month", "low", None),
        ("days_since_first_touch", "low", None),
        ("industry_code", None, None),
    ],
)
def test_risk_by_name(column, before, after):
    df = base_frame()
    df[column] = np.random.default_rng(8).choice(["zq_a", "zq_b", "zq_c"], ROWS)  # no signal
    assert _risk(df, column, "before contacting the client") == before
    assert _risk(df, column, "after the first sales call") == after


def test_numeric_campaign_count_is_medium_before_contact_only():
    df = base_frame()
    df["campaign"] = np.random.default_rng(9).integers(1, 6, ROWS)
    df["campaign_name"] = np.random.default_rng(9).choice(["zq_spring", "zq_ads"], ROWS)
    assert _risk(df, "campaign", "before contacting the client") == "medium"
    assert _risk(df, "campaign_name", "before contacting the client") is None
    assert _risk(df, "campaign", "after the first sales call") is None
