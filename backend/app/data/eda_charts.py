"""Plotly-compatible figures from released EDA aggregates, never raw observations.

Uses existing ChartSpec unchanged; plotly is not required for computation. Production
EdaReport adaptation remains pending: its optional provenance fields exist, but mandatory
rate/distribution fields cannot represent withheld results. A6's internal run_eda service
is implemented separately; the public EDA endpoint remains unwired (HTTP 501).
"""

from __future__ import annotations

from app.core.errors import ValidationFailed
from app.data.eda_core import enforce_output_budget
from app.data.eda_types import (
    EdaAnalysis,
    EdaOptions,
    EdaPresentationOptions,
    disclosure_policy_digest,
)
from app.schemas.workflow import ChartSpec

_TITLES = {
    "target": "Training-cohort outcomes",
    "missingness": "Missing and observed values",
    "missing_per_row": "Missing approved features per record",
    "numeric_distribution": "Numeric distribution (ordered bins)",
    "categorical_distribution": "Category frequencies",
    "outliers": "IQR-based outlier counts",
    "conversion_by_feature": "Observed conversion rate by feature group",
}


def build_eda_charts(
    analysis: EdaAnalysis,
    options: EdaOptions,
    *,
    presentation: EdaPresentationOptions | None = None,
) -> tuple[ChartSpec, ...]:
    """Build bounded bar/heatmap specs only for analyses that passed disclosure checks.

    Numeric histogram bins are ordinal: raw minima, maxima and individual outlier values
    are deliberately absent. Tables retain explicit method/order; interval-value display
    requires a future agreed disclosure policy. Unavailable/suppressed analyses remain in
    analysis.tables even though they produce no chart.
    """
    policy_identity = disclosure_policy_digest(options.disclosure)
    if policy_identity is None or analysis.disclosure_policy_sha256 is None:
        raise ValidationFailed("An explicit disclosure policy is required to render EDA charts.")
    if policy_identity != analysis.disclosure_policy_sha256:
        raise ValidationFailed("The EDA disclosure policy does not match the computed analysis.")
    # Only these display bounds may change independently of the analyzed disclosure policy.
    display = presentation or EdaPresentationOptions(
        max_charts=options.max_charts,
        max_output_bytes=options.max_output_bytes,
    )
    ordinary = [
        table for table in analysis.tables if table.status == "ok" and table.kind != "correlation"
    ]
    correlations = [
        table for table in analysis.tables if table.status == "ok" and table.kind == "correlation"
    ]
    if len(ordinary) + bool(correlations) > display.max_charts:
        raise ValidationFailed("EDA charts exceed the configured chart-count limit.")
    charts = []
    for table in ordinary:
        rate = table.kind == "conversion_by_feature"
        labels = [row["label"] for row in table.rows]
        values = [row["conversion_rate" if rate else "count"] for row in table.rows]
        title = _TITLES[table.kind]
        if table.feature_ids:
            title += " — " + analysis.features[table.feature_ids[0]]
        layout = {
            "title": {"text": title},
            "xaxis": {"type": "category"},
            "yaxis": {"title": {"text": "Conversion rate" if rate else "Count"}},
            "meta": {"cohort": "train", "table_id": table.id},
        }
        if rate:
            layout["yaxis"].update({"range": [0, 1], "tickformat": ".0%"})
        charts.append(
            ChartSpec(
                id=table.id,
                title=title,
                plotly={"data": [{"type": "bar", "x": labels, "y": values}], "layout": layout},
            )
        )
    if correlations:
        ids = [key for key in analysis.features if any(key in t.feature_ids for t in correlations)]
        positions = {key: i for i, key in enumerate(ids)}
        # No invented diagonal or zero coefficients for missing/constant pairs.
        matrix = [[None for _ in ids] for _ in ids]
        counts = [[None for _ in ids] for _ in ids]
        for table in correlations:
            left, right = (positions[key] for key in table.feature_ids)
            matrix[left][right] = matrix[right][left] = table.rows[0]["spearman"]
            counts[left][right] = counts[right][left] = table.rows[0]["count"]
        charts.append(
            ChartSpec(
                id="numeric-correlations",
                title="Training-cohort numeric Spearman correlations",
                plotly={
                    "data": [
                        {
                            "type": "heatmap",
                            "x": [analysis.features[key] for key in ids],
                            "y": [analysis.features[key] for key in ids],
                            "z": matrix,
                            "zmin": -1,
                            "zmax": 1,
                            "hoverongaps": False,
                        }
                    ],
                    "layout": {"meta": {"cohort": "train", "pairwise_counts": counts}},
                },
            )
        )
    enforce_output_budget(
        {
            "analysis": analysis.model_dump(mode="json"),
            "charts": [chart.model_dump(mode="json") for chart in charts],
        },
        display,
    )
    return tuple(charts)
