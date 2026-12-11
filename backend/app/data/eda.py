"""Aggregate exploratory data analysis (A2, T-017)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.core.errors import ValidationFailed
from app.data.split import fingerprint_dataframe
from app.schemas.workflow import ChartSpec, EdaReport


def _positive_codes(series: pd.Series, positive_label: str | None) -> tuple[pd.Series, str]:
    if series.dropna().nunique() != 2:
        raise ValidationFailed("EDA requires a target column with exactly two known classes.")
    if positive_label is None:
        normalized = set(series.dropna().map(str).unique())
        if normalized == {"True", "False"}:
            positive_label = "True"
        elif normalized == {"1", "0"}:
            positive_label = "1"
        elif normalized == {"yes", "no"}:
            positive_label = "yes"
        elif normalized == {"1.0", "0.0"}:
            positive_label = "1.0"
        else:
            raise ValidationFailed("A positive label is required for this target.")
    codes = series.map(lambda value: 1 if pd.notna(value) and str(value) == positive_label else 0)
    if codes.sum() == 0 or codes.sum() == len(codes):
        raise ValidationFailed("EDA requires one or more rows in each target class.")
    return codes, positive_label


def _chart(chart_id: str, title: str, x: list[Any], y: list[float], y_title: str) -> ChartSpec:
    return ChartSpec(
        id=chart_id,
        title=title,
        plotly={
            "data": [{"type": "bar", "x": x, "y": y}],
            "layout": {"title": {"text": title}, "xaxis": {"title": {"text": "Value"}},
                       "yaxis": {"title": {"text": y_title}}},
        },
    )


def run_eda(
    session_id: str,
    df: pd.DataFrame,
    target_column: str,
    *,
    positive_label: str | None = None,
    cohort_positions: list[int] | None = None,
    approved_columns: list[str] | None = None,
    personal_data_columns: list[str] | None = None,
    min_group_size: int | None = None,
    split_artifact_ref: str | None = None,
    effective_config_hash: str | None = None,
) -> EdaReport:
    """Build aggregate EDA for an explicitly supplied training cohort."""
    if cohort_positions is None:
        raise ValidationFailed("EDA requires an explicit training-cohort membership.")
    if min_group_size is not None and (isinstance(min_group_size, bool) or min_group_size < 2):
        raise ValidationFailed("The small-group threshold must be an integer of at least 2.")
    if target_column not in df.columns:
        raise ValidationFailed("The target column is not available.")
    if len(cohort_positions) != len(set(cohort_positions)):
        raise ValidationFailed("The training cohort contains duplicate row positions.")
    if any(
        not isinstance(position, int) or isinstance(position, bool)
        for position in cohort_positions
    ):
        raise ValidationFailed("The training cohort positions must be integers.")
    if any(position < 0 or position >= len(df) for position in cohort_positions):
        raise ValidationFailed("The training cohort contains an invalid row position.")

    cohort = df.iloc[cohort_positions].copy()
    pii = set(personal_data_columns or [])
    if approved_columns is None:
        approved_columns = [
            str(column)
            for column in cohort.columns
            if str(column) != target_column and str(column) not in pii
        ]
    approved_columns = [
        column
        for column in approved_columns
        if column in cohort.columns and column != target_column and column not in pii
    ]

    target_positions = cohort[target_column].notna()
    cohort_known = cohort.loc[target_positions].copy()
    cohort_known = cohort_known.reset_index(drop=True)
    codes, resolved_positive_label = _positive_codes(
        cohort_known[target_column], positive_label
    )

    conversion_rate = float(codes.mean())
    distribution: dict[str, int] = {
        str(label): int(count)
        for label, count in cohort_known[target_column].astype(str).value_counts().items()
    }

    charts: list[ChartSpec] = [
        ChartSpec(
            id="target_distribution",
            title="Known-outcome target distribution",
            plotly={
                "data": [
                    {
                        "type": "bar",
                        "x": list(distribution),
                        "y": list(distribution.values()),
                    }
                ],
                "layout": {
                    "title": {"text": "Known-outcome target distribution"},
                    "xaxis": {"title": {"text": "Target value"}},
                    "yaxis": {"title": {"text": "Lead count"}},
                },
            },
        )
    ]

    insights: list[str] = [
        f"Known-outcome conversion rate is {conversion_rate:.2%}.",
        f"EDA used {len(cohort_known)} training-cohort rows with known outcomes.",
    ]
    limitations: list[str] = [
        "Aggregates describe the supplied training cohort and do not imply feature causality.",
    ]

    missingness: dict[str, float] = {}
    suppressed_groups = 0
    for column in approved_columns:
        series = cohort_known[column]
        missingness[column] = float(series.isna().mean())

        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce")
            valid = values.notna()
            if valid.sum() >= 2 and codes.loc[valid].nunique() >= 1:
                try:
                    binned = pd.qcut(values.loc[valid], q=min(4, valid.sum()), duplicates="drop")
                    by_bin = cohort_known.loc[valid].assign(_bin=binned).groupby(
                        "_bin", observed=True
                    )
                    labels = [str(index) for index in by_bin.indices]
                    rates = [
                        float(codes.loc[indices].mean())
                        for indices in by_bin.indices.values()
                    ]
                    charts.append(
                        _chart(
                            f"conversion_{column}",
                            f"Conversion by {column}",
                            labels,
                            rates,
                            "Conversion rate",
                        )
                    )
                except (TypeError, ValueError):
                    limitations.append(f"Conversion-by-feature chart unavailable for {column}.")
        else:
            counts = series.fillna("<missing>").astype(str).value_counts().head(20)
            labels: list[str] = []
            rates: list[float] = []
            for label, count in counts.items():
                if min_group_size is not None and int(count) < min_group_size:
                    suppressed_groups += 1
                    continue
                mask = series.fillna("<missing>").astype(str) == label
                labels.append(label)
                rates.append(float(codes.loc[mask].mean()))
            if labels:
                charts.append(
                    _chart(
                        f"conversion_{column}",
                        f"Conversion by {column}",
                        labels,
                        rates,
                        "Conversion rate",
                    )
                )

    charts.append(
        ChartSpec(
            id="missingness",
            title="Feature missingness",
            plotly={
                "data": [
                    {
                        "type": "bar",
                        "x": list(missingness),
                        "y": [missingness[column] for column in missingness],
                    }
                ],
                "layout": {
                    "title": {"text": "Feature missingness"},
                    "xaxis": {"title": {"text": "Approved feature"}},
                    "yaxis": {"title": {"text": "Missing fraction"}, "range": [0, 1]},
                },
            },
        )
    )

    numeric_columns = [
        column
        for column in approved_columns
        if pd.api.types.is_numeric_dtype(cohort_known[column])
        and pd.to_numeric(cohort_known[column], errors="coerce").notna().sum() >= 2
    ]
    correlations: dict[str, float] = {}
    if len(numeric_columns) >= 2:
        numeric = cohort_known[numeric_columns].apply(pd.to_numeric, errors="coerce")
        correlation = numeric.corr(method="spearman", min_periods=2)
        for left_index, left in enumerate(numeric_columns):
            for right in numeric_columns[left_index + 1 :]:
                value = correlation.loc[left, right]
                if pd.notna(value) and np.isfinite(value):
                    correlations[f"{left}::{right}"] = float(value)
        if correlations:
            charts.append(
                ChartSpec(
                    id="numeric_correlations",
                    title="Pairwise numeric Spearman relationships",
                    plotly={
                        "data": [
                            {
                                "type": "heatmap",
                                "x": list(numeric_columns),
                                "y": list(numeric_columns),
                                "z": correlation.round(6).fillna(0).to_numpy().tolist(),
                                "zmin": -1,
                                "zmax": 1,
                            }
                        ],
                        "layout": {"title": {"text": "Pairwise numeric Spearman relationships"}},
                    },
                )
            )

    if suppressed_groups:
        limitations.append(
            f"{suppressed_groups} categorical group(s) were withheld by the "
            "caller-provided small-group threshold."
        )

    fingerprint = fingerprint_dataframe(cohort_known)
    return EdaReport(
        session_id=session_id,
        conversion_rate=conversion_rate,
        target_distribution=distribution,
        charts=charts,
        insights=insights,
        analyzed_cohort={
            "rows": len(cohort_known),
            "source_rows": len(cohort),
            "approved_features": approved_columns,
            "positive_label": resolved_positive_label,
        },
        dataset_fingerprint={
            "sha256": fingerprint,
            "rows": len(cohort_known),
            "columns": cohort_known.shape[1],
        },
        provenance={
            "cohort_source": "explicit_training_cohort",
            "split_artifact_ref": split_artifact_ref,
            "effective_config_hash": effective_config_hash,
            "target_column": target_column,
        },
        summary={
            "known_outcome_rows": len(cohort_known),
            "missing_target_rows": len(cohort) - len(cohort_known),
            "approved_feature_count": len(approved_columns),
            "pii_columns_excluded": sorted(pii),
            "numeric_relationship_count": len(correlations),
        },
        limitations=limitations,
    )
