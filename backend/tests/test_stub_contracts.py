"""Expected behaviour of stubbed features. Each test is xfail until its task is done;
remove the marker in the task's PR. `strict=True` makes an unexpected pass fail CI, so the
marker cannot be forgotten.
"""

from __future__ import annotations

import pandas as pd
import pytest

from app.config.thresholds import get_thresholds
from app.schemas.common import Severity
from tests.conftest import FIXTURES


def _df(name: str) -> pd.DataFrame:
    return pd.read_csv(FIXTURES / name)


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="T-012")
def test_single_class_target_is_blocker():
    from app.data.quality import assess_quality

    findings = assess_quality(_df("single_class.csv"), "converted", get_thresholds())
    assert any(f.severity == Severity.BLOCKER for f in findings)


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="T-012")
def test_tiny_dataset_is_blocker():
    from app.data.quality import assess_quality

    findings = assess_quality(_df("tiny.csv"), "converted", get_thresholds())
    assert any(f.severity == Severity.BLOCKER and f.code == "TOO_FEW_ROWS" for f in findings)


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="T-013")
def test_leakage_detector_flags_leaky_column():
    from app.data.leakage import detect_leakage

    findings = detect_leakage(_df("leaky_leads.csv"), "converted", "before first sales call")
    flagged = {f.column for f in findings}
    assert "converted_flag_copy" in flagged
    assert "deal_stage" in flagged


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="T-013")
def test_pii_detector_flags_pii_columns():
    from app.data.pii import detect_pii

    flagged = {f.column for f in detect_pii(_df("pii_leads.csv"))}
    assert {"full_name", "email", "phone", "notes"} <= flagged


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="T-016")
def test_group_split_keeps_accounts_apart():
    from app.data.split import split_dataset

    df = _df("duplicate_entities.csv")
    result = split_dataset(df, "converted", seed=42, group_column="account_id")
    train = set(df.loc[result["train"], "account_id"])
    test = set(df.loc[result["test"], "account_id"])
    assert not train & test


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="T-030")
def test_llm_input_never_contains_pii():
    from app.agent.llm_input import build_llm_input

    messages = build_llm_input("Which leads first?", [{"tool": "inspect_dataset", "rows": 120}])
    text = " ".join(m["content"] for m in messages)
    assert "example.com" not in text
