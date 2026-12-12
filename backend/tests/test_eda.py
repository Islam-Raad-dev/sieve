from __future__ import annotations

import pandas as pd
import pytest

from app.core.errors import ValidationFailed
from app.data.eda import run_eda


def test_eda_uses_explicit_training_cohort_and_excludes_pii():
    df = pd.DataFrame(
        {
            "industry": ["A", "B", "A", "C", "B", "C"],
            "pages": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "converted": [0, 1, 0, 1, 0, 1],
            "email": ["a@x", "b@x", "c@x", "d@x", "e@x", "f@x"],
        }
    )

    report = run_eda(
        "session",
        df,
        "converted",
        positive_label="1",
        cohort_positions=[0, 1, 2, 3],
        personal_data_columns=["email"],
    )

    assert report.conversion_rate == 0.5
    assert report.target_distribution == {"1": 2, "0": 2}
    assert report.analyzed_cohort["rows"] == 4
    assert report.analyzed_cohort["approved_features"] == ["industry", "pages"]
    assert report.summary["pii_columns_excluded"] == ["email"]
    assert report.dataset_fingerprint["sha256"]
    assert report.provenance["cohort_source"] == "explicit_training_cohort"
    assert all(chart.plotly["data"] for chart in report.charts)


def test_eda_requires_explicit_training_cohort():
    df = pd.DataFrame({"converted": [0, 1], "industry": ["A", "B"]})

    with pytest.raises(ValidationFailed, match="explicit training-cohort"):
        run_eda("session", df, "converted", positive_label="1")


def test_eda_applies_optional_small_group_threshold_without_a_default():
    df = pd.DataFrame(
        {
            "converted": [0, 1, 0, 1, 0, 1],
            "industry": ["A", "A", "A", "B", "C", "C"],
        }
    )

    report = run_eda(
        "session",
        df,
        "converted",
        positive_label="1",
        cohort_positions=list(range(6)),
        min_group_size=3,
    )

    assert any("small-group threshold" in limitation for limitation in report.limitations)


def test_eda_rejects_missing_or_invalid_cohort_positions():
    df = pd.DataFrame({"converted": [0, 1], "industry": ["A", "B"]})

    with pytest.raises(ValidationFailed, match="invalid row position"):
        run_eda(
            "session",
            df,
            "converted",
            positive_label="1",
            cohort_positions=[0, 99],
        )
