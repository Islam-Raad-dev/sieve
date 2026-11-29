"""Data-quality checks (T-012). Property tests on small synthetic fixtures: each check fires on
a frame with the problem and not on a clean one; ids are stable; findings never contain cell
values.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from app.config.thresholds import get_thresholds
from app.data import finding_codes as codes
from app.data.quality import (
    assess_quality,
    detect_column_types,
    load_csv,
    load_findings,
    looks_like_id_column,
    sniff_delimiter,
)
from app.schemas.common import Finding, Severity
from tests.conftest import FIXTURES

# Small limits so synthetic frames stay small; the logic is the same as with the defaults.
T = get_thresholds().model_copy(update={"min_rows": 10, "min_minority_class_count": 3})
ROWS = 20
TARGET = "converted"


def _via_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Round-trip through CSV so dtypes match what an upload produces."""
    return load_csv(df.to_csv(index=False).encode(), delimiter=",").dataframe


def clean_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "industry": ["zq_retail", "zq_finance", "zq_software", "zq_health"] * 5,
            "pages_visited": list(range(ROWS)),
            TARGET: [0, 1] * 10,
        }
    )


def _codes(findings: list[Finding]) -> set[str]:
    return {f.code for f in findings}


def _with(mutate: Callable[[pd.DataFrame], pd.DataFrame | None]) -> pd.DataFrame:
    df = clean_frame()
    out = mutate(df)
    return _via_csv(out if out is not None else df)


def _set_rows(column: str, rows: range | list[int], value: object):
    def mutate(df: pd.DataFrame) -> None:
        df[column] = df[column].astype(object)
        df.loc[list(rows), column] = value

    return mutate


def _add(column: str, values: list[object]):
    def mutate(df: pd.DataFrame) -> None:
        df[column] = values

    return mutate


# (code, frame with the problem, expected severity)
PROBLEMS: list[tuple[str, Callable[[], pd.DataFrame], Severity]] = [
    (
        codes.DUPLICATE_ROWS,
        lambda: _with(lambda df: pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)),
        Severity.WARNING,
    ),
    (codes.MISSING_VALUES, lambda: _with(_set_rows("industry", [0], None)), Severity.INFO),
    (codes.EMPTY_COLUMN, lambda: _with(_add("notes", [None] * ROWS)), Severity.WARNING),
    (codes.CONSTANT_COLUMN, lambda: _with(_add("plan", ["zq_basic_tier"] * ROWS)), Severity.INFO),
    (
        codes.HIDDEN_MISSING_TOKENS,
        lambda: _with(_set_rows("industry", [0, 1], "unknown")),
        Severity.WARNING,
    ),
    (
        codes.NUMBER_STORED_AS_TEXT,
        lambda: _with(_add("deal_size", [f"{i},{i:03d}" for i in range(1, ROWS + 1)])),
        Severity.WARNING,
    ),
    (
        codes.DATE_STORED_AS_TEXT,
        lambda: _with(_add("created_at", [f"2025-01-{d:02d}" for d in range(1, ROWS + 1)])),
        Severity.INFO,
    ),
    (
        codes.INFINITE_VALUES,
        lambda: _with(_set_rows("pages_visited", [3], np.inf)),
        Severity.WARNING,
    ),
    (
        codes.LABEL_VARIANTS,
        lambda: _with(_set_rows("industry", [0, 4], "ZQ_Retail")),
        Severity.WARNING,
    ),
    (
        codes.HIGH_CARDINALITY,
        lambda: _with(_add("lead_ref", [f"zq_lead_{i:04d}" for i in range(ROWS)])),
        Severity.WARNING,
    ),
    (
        codes.DUPLICATE_IDS,
        lambda: _with(
            _add("lead_id", ["zq_lead_0000"] + [f"zq_lead_{i:04d}" for i in range(ROWS - 1)])
        ),
        Severity.WARNING,
    ),
    (codes.TOO_FEW_ROWS, lambda: _via_csv(clean_frame().head(6)), Severity.BLOCKER),
    (
        codes.SINGLE_CLASS_TARGET,
        lambda: _with(_add(TARGET, [0] * ROWS)),
        Severity.BLOCKER,
    ),
    (
        codes.TARGET_NOT_BINARY,
        lambda: _with(_add(TARGET, [0, 1, 2, 3] * 5)),
        Severity.BLOCKER,
    ),
    (
        codes.MINORITY_CLASS_TOO_SMALL,
        lambda: _with(_add(TARGET, [1, 1] + [0] * (ROWS - 2))),
        Severity.BLOCKER,
    ),
]


def test_clean_frame_has_no_findings():
    assert assess_quality(_via_csv(clean_frame()), TARGET, T) == []


@pytest.mark.parametrize(("code", "make", "severity"), PROBLEMS, ids=[p[0] for p in PROBLEMS])
def test_each_check_fires_on_its_problem(code, make, severity):
    findings = [f for f in assess_quality(make(), TARGET, T) if f.code == code]
    assert findings, f"{code} did not fire"
    assert all(f.severity == severity for f in findings)


@pytest.mark.parametrize("code", sorted({p[0] for p in PROBLEMS}))
def test_each_check_silent_on_clean_frame(code):
    assert code not in _codes(assess_quality(_via_csv(clean_frame()), TARGET, T))


def test_missing_severity_follows_thresholds():
    df = clean_frame()
    df["industry"] = df["industry"].astype(object)
    df.loc[:7, "industry"] = None  # 40 % missing > missing_fraction_warning
    df["pages_visited"] = [None] * ROWS  # confirmed feature, 100 % missing
    df["emails_opened"] = [3] + [None] * (ROWS - 1)  # 95 % missing, not confirmed
    findings = assess_quality(_via_csv(df), TARGET, T, confirmed_features=["pages_visited"])
    by_id = {f.id: f for f in findings}
    assert by_id[f"{codes.MISSING_VALUES}:industry"].severity == Severity.WARNING
    assert by_id[f"{codes.EMPTY_COLUMN}:pages_visited"].severity == Severity.BLOCKER
    assert by_id[f"{codes.MISSING_VALUES}:emails_opened"].severity == Severity.WARNING


def test_confirmed_feature_almost_empty_is_blocker():
    df = clean_frame()
    df["score"] = [None] * (ROWS - 1) + [5]  # 95 % missing
    t = T.model_copy(update={"missing_fraction_blocker": 0.9})
    findings = assess_quality(_via_csv(df), TARGET, t, confirmed_features=["score"])
    blocker = next(f for f in findings if f.id == f"{codes.MISSING_VALUES}:score")
    assert blocker.severity == Severity.BLOCKER
    unconfirmed = assess_quality(_via_csv(df), TARGET, t)
    assert next(f for f in unconfirmed if f.id == blocker.id).severity == Severity.WARNING


def test_severe_imbalance_is_warning():
    df = clean_frame()
    df[TARGET] = [1] * 3 + [0] * (ROWS - 3)  # 15 % minority
    t = T.model_copy(update={"severe_imbalance_minority_ratio": 0.2})
    finding = next(
        f for f in assess_quality(_via_csv(df), TARGET, t) if f.code == codes.SEVERE_CLASS_IMBALANCE
    )
    assert finding.severity == Severity.WARNING
    assert finding.details["threshold"] == 0.2


def test_target_not_found_is_blocker():
    findings = assess_quality(_via_csv(clean_frame()), "no_such_column", T)
    assert [f.code for f in findings if f.severity == Severity.BLOCKER] == [codes.TARGET_NOT_FOUND]


def test_target_checks_skipped_without_target():
    single_class = _with(_add(TARGET, [0] * ROWS))
    target_codes = {
        codes.SINGLE_CLASS_TARGET,
        codes.TARGET_NOT_BINARY,
        codes.TARGET_NOT_FOUND,
        codes.MINORITY_CLASS_TOO_SMALL,
        codes.SEVERE_CLASS_IMBALANCE,
    }
    findings = assess_quality(single_class, None, T)
    assert not _codes(findings) & target_codes
    # Target-independent checks still run.
    assert codes.TOO_FEW_ROWS in _codes(assess_quality(_via_csv(clean_frame().head(6)), None, T))


def test_ids_are_deterministic_unique_and_well_formed():
    df = _with(_set_rows("industry", [0, 1], "unknown"))
    df["created_at"] = [f"2025-02-{d:02d}" for d in range(1, ROWS + 1)]
    first = assess_quality(df, TARGET, T)
    second = assess_quality(df.copy(), TARGET, T)
    assert [f.id for f in first] == [f.id for f in second]
    assert len({f.id for f in first}) == len(first)
    for f in first:
        assert f.id == f"{f.code}:{f.column or 'dataset'}"


def test_findings_sorted_by_severity():
    df = _with(lambda df: pd.concat([df.head(6), df.head(1)], ignore_index=True))
    order = {Severity.BLOCKER: 0, Severity.WARNING: 1, Severity.INFO: 2}
    ranks = [order[f.severity] for f in assess_quality(df, TARGET, T)]
    assert ranks == sorted(ranks)


def test_input_frame_is_not_modified():
    df = _with(_set_rows("industry", [0, 1], "unknown"))
    before = df.copy()
    assess_quality(df, TARGET, T)
    pd.testing.assert_frame_equal(df, before)


def _string_cells(df: pd.DataFrame) -> set[str]:
    cells = set()
    for column in df.columns:
        for value in df[column].dropna():
            if isinstance(value, str) and len(value.strip()) >= 3:
                cells.add(value.strip())
    return cells - {str(c) for c in df.columns}


def _all_problem_frames() -> list[pd.DataFrame]:
    frames = [make() for _, make, _ in PROBLEMS]
    frames += [pd.read_csv(FIXTURES / name) for name in ("pii_leads.csv", "duplicate_entities.csv")]
    return frames


@pytest.mark.parametrize("index", range(len(PROBLEMS) + 2))
def test_no_cell_value_in_serialized_findings(index):
    df = _all_problem_frames()[index]
    target = TARGET if TARGET in df.columns else None
    findings = assess_quality(df, target, T)
    assert findings
    text = json.dumps([f.model_dump(mode="json") for f in findings])
    leaked = {cell for cell in _string_cells(df) if cell in text}
    assert not leaked


def test_details_use_only_numeric_allowed_keys():
    for df in _all_problem_frames():
        target = TARGET if TARGET in df.columns else None
        for f in assess_quality(df, target, T):
            assert set(f.details) <= codes.DETAIL_KEYS
            assert all(isinstance(v, int | float) for v in f.details.values())


def test_column_types():
    df = _via_csv(
        pd.DataFrame(
            {
                "empty": [None] * 4,
                "constant": ["zq"] * 4,
                "flag": [True, False, True, False],
                "num": [1, 2, 3, 4],
                "num_text": ["1,000", "2,000", "?", "4,000"],
                "date_text": ["01/02/2025", "03/02/2025", "15/02/2025", "28/02/2025"],
                "cat": ["a", "b", "a", "c"],
            }
        )
    )
    assert detect_column_types(df) == {
        "empty": "empty",
        "constant": "constant",
        "flag": "boolean",
        "num": "numeric",
        "num_text": "numeric_text",
        "date_text": "datetime_text",
        "cat": "categorical",
    }


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("lead_id", True),
        ("LeadID", True),
        ("userId", True),
        ("id", True),
        ("record uuid", True),
        ("paid", False),
        ("valid_flag", False),
        ("industry", False),
    ],
)
def test_looks_like_id_column(name, expected):
    assert looks_like_id_column(name) is expected


def test_ids_that_repeat_by_design_are_not_flagged():
    df = clean_frame()
    df["account_id"] = [f"zq_acct_{i % 4}" for i in range(ROWS)]  # 5 leads per account
    assert codes.DUPLICATE_IDS not in _codes(assess_quality(_via_csv(df), TARGET, T))


def test_duplicate_ids_on_real_fixture():
    df = pd.read_csv(FIXTURES / "duplicate_entities.csv")
    flagged = {
        f.column
        for f in assess_quality(df, TARGET, get_thresholds())
        if f.code == codes.DUPLICATE_IDS
    }
    assert flagged == {"lead_id"}


# --- reading -------------------------------------------------------------------------
def test_utf8_file_reads_cleanly():
    loaded = load_csv("a,b\n1,café\n2,x\n".encode(), delimiter=",")
    assert loaded.encoding == "utf-8"
    assert loaded.undecodable_sequences == 0 and loaded.skipped_lines == 0
    assert load_findings(loaded) == []


def test_bom_is_detected():
    assert load_csv(b"\xef\xbb\xbfa,b\n1,2\n").encoding == "utf-8-sig"


def test_undecodable_bytes_are_counted_not_hidden():
    loaded = load_csv(b"a,b\n1,caf\xe9\n2,na\xefve\n", delimiter=",")
    assert loaded.encoding != "utf-8"
    assert loaded.undecodable_sequences == 2
    finding = next(f for f in load_findings(loaded) if f.code == codes.UNDECODABLE_BYTES)
    assert finding.severity == Severity.WARNING
    assert finding.details == {"count": 2}
    assert "�" not in "".join(loaded.dataframe["b"].astype(str))


def test_bad_lines_are_counted_and_skipped():
    loaded = load_csv(b"a,b\n1,2\n3,4,5\n6,7\n8,9,10,11\n", delimiter=",")
    assert loaded.skipped_lines == 2
    assert len(loaded.dataframe) == 2
    finding = next(f for f in load_findings(loaded) if f.code == codes.BAD_LINES_SKIPPED)
    assert finding.id == f"{codes.BAD_LINES_SKIPPED}:dataset"
    assert finding.details == {"count": 2}


@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_sniff_delimiter(sep):
    text = sep.join(["lead", "industry", "converted"]) + "\n"
    text += "\n".join(sep.join([f"l{i}", "retail", str(i % 2)]) for i in range(10))
    assert sniff_delimiter(text) == sep
    assert load_csv(text.encode()).dataframe.shape == (10, 3)


def test_real_fixture_clean_leads_has_no_blocker():
    df = pd.read_csv(io.BytesIO((FIXTURES / "clean_leads.csv").read_bytes()))
    findings = assess_quality(df, TARGET, get_thresholds())
    assert not [f for f in findings if f.severity == Severity.BLOCKER]
