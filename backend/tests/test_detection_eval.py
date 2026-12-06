"""Detection evaluation (T-013, Mrad's comment 3). Property tests: the benchmark is
deterministic and fully labelled, the metrics are consistent with their counts, the readable
sentences use the same numbers as the tables, the acceptance-criteria columns are never missed,
and no cell value reaches the report.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from app.data.detection_eval import (
    AFTER,
    BEFORE,
    TARGET,
    Tally,
    bank_reports,
    ci_text,
    heldout_dataset,
    heldout_reports,
    pct,
    render_report,
    seeded_dataset,
    seeded_reports,
    sentences,
    wilson,
)

BANK = (
    Path(__file__).resolve().parents[2] / "data/uci-bank/bank-additional/bank-additional-full.csv"
)


@pytest.fixture(scope="module")
def reports():
    return seeded_reports()


def _by(reports, detector, moment=None):
    return next(r for r in reports if r.detector == detector and r.moment == moment)


@pytest.mark.parametrize(("k", "n"), [(0, 5), (3, 5), (5, 5), (11, 12), (1, 1)])
def test_wilson_interval_contains_the_estimate(k, n):
    lo, hi = wilson(k, n)
    assert 0 <= lo <= k / n <= hi <= 1


def test_wilson_is_none_without_cases():
    assert wilson(0, 0) is None


def test_tally_counts_each_outcome():
    t = Tally()
    for truth, flagged in [(True, True), (True, False), (False, True), (False, False)]:
        t.add(truth, flagged)
    assert (t.caught, t.missed, t.false_flags, t.left_alone, t.total) == (1, 1, 1, 1, 4)
    assert t.precision == t.recall == t.f1 == 0.5


def test_seeded_dataset_is_deterministic_and_fully_labelled():
    df1, cases1 = seeded_dataset(3)
    df2, cases2 = seeded_dataset(3)
    pd.testing.assert_frame_equal(df1, df2)
    assert cases1 == cases2
    assert {c.column for c in cases1} == set(df1.columns) - {TARGET}
    assert len({c.column for c in cases1}) == len(cases1)
    assert all(c.note for c in cases1)
    assert not seeded_dataset(4)[0].equals(df1)


def test_heldout_set_is_frozen_and_fully_labelled():
    df1, cases1 = heldout_dataset(2)
    df2, cases2 = heldout_dataset(2)
    pd.testing.assert_frame_equal(df1, df2)
    assert {c.column for c in cases1} == set(df1.columns) - {TARGET}
    assert sum(c.leak_before for c in cases1) == 16  # changing the set means re-freezing it
    assert sum(c.leak_after for c in cases1) == 12


def test_reports_are_reproducible():
    assert render_report(seeded_reports((0, 1))) == render_report(seeded_reports((0, 1)))


def test_every_column_is_counted_once(reports):
    n_columns = len(seeded_dataset(0)[1])
    for r in reports:
        assert r.tally.total == n_columns
        assert len(r.notes) == n_columns


def test_metrics_lie_in_their_intervals(reports):
    for r in reports:
        t = r.tally
        for value, ci in [(t.precision, t.precision_ci), (t.recall, t.recall_ci)]:
            if value is not None:
                assert ci[0] <= value <= ci[1]
                assert 0 <= value <= 1


def test_sentences_use_the_table_numbers(reports):
    text = render_report(reports)
    for r in reports:
        t = r.tally
        summary = " ".join(sentences(r))
        assert f"recall {pct(t.recall)} (95% range {ci_text(t.recall_ci)})" in summary
        assert f"precision {pct(t.precision)} (95% range {ci_text(t.precision_ci)})" in summary
        row = f"| {t.caught} | {t.missed} | {t.false_flags} | {t.left_alone} |"
        assert row in text
        for column in r.missed + r.false_flags:
            assert f"`{column}`" in summary


def test_acceptance_criteria_columns_are_never_missed(reports):
    pii = _by(reports, "Personal data")
    assert not {"full_name", "email", "phone", "notes"} & set(pii.missed)  # AC-006 kinds
    before = _by(reports, "Leakage", BEFORE)
    assert not {"converted_copy", "deal_stage", "duration"} & set(before.missed)  # AC-005
    after = _by(reports, "Leakage", AFTER)
    assert "duration" not in after.false_flags  # known once the call has happened


def _cells(df: pd.DataFrame) -> set[str]:
    values = set()
    for column in df.columns:
        for value in df[column].dropna().astype(str):
            if len(value) >= 8:
                values.add(value)
    return values - {str(c) for c in df.columns}


def test_report_contains_no_cell_values(reports):
    text = render_report(reports)
    for seed in (0, 4):
        df, _ = seeded_dataset(seed)
        assert not {v for v in _cells(df) if v in text}
    assert "@example.org" not in text


@pytest.mark.skipif(
    not BANK.is_file(), reason="UCI Bank Marketing is not downloaded (data/ is gitignored)"
)
def test_bank_marketing_duration_is_high_risk_only_before_the_call():
    reports = bank_reports(pd.read_csv(BANK, sep=";"))
    before = _by(reports, "Leakage", BEFORE)
    after = _by(reports, "Leakage", AFTER)
    assert before.risk.get("duration") == 3  # AC-005: high risk before the call
    # After the call it is known; it may stay listed as an unusually strong predictor (recall
    # first), but never as high risk.
    assert after.risk.get("duration", 0) < 3
    assert _by(reports, "Personal data").tally.false_flags == 0


# Leakage caught by the rules before risk levels (commit 63a06e7). Recall comes first: no change
# may catch fewer of these at "medium or higher" (the WARNING levels).
BASELINE_CAUGHT = {
    ("Seeded synthetic data", BEFORE): 11,
    ("Seeded synthetic data", AFTER): 7,
    ("Held-out leakage set", BEFORE): 7,
    ("Held-out leakage set", AFTER): 5,
}


def test_leakage_recall_never_drops_below_the_baseline(reports):
    leakage = [r for r in reports + heldout_reports() if r.detector == "Leakage"]
    for r in leakage:
        warned = r.tiers["medium or higher"]
        assert warned.caught >= BASELINE_CAUGHT[(r.dataset, r.moment)], (r.dataset, r.moment)
        assert r.tally.caught >= warned.caught  # low-risk flags only add to recall


def test_critical_leakage_is_always_caught_on_seeded_data(reports):
    for r in reports:
        if r.detector == "Leakage":
            assert r.critical.positives and r.critical.recall == 1
