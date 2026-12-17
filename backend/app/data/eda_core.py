"""T-017 Phase 1: deterministic EDA over a caller-supplied training cohort.

No session I/O, split generation, preprocessing fitting, model evaluation, feature
selection, global caches or production wiring. A6's internal run_eda service exists;
the public EDA endpoint calls that service and currently releases no charts without
an approved disclosure policy. This core owns neither the adapter nor its lifecycle.
A3/A6 must verify source/run identity and supply authoritative original training positions;
this core checks the analyzed frame and membership against that explicit context. It cannot
establish source-subset identity without the original source or an authenticated artifact.

Integration remains pending: stable pre-training cohort and identity-aware lifecycle adoption,
A5 privacy projection, A6 work/disclosure policies and production error/API handling.
Results are not automatically safe for the cloud LLM. Neither whole-table suppression nor
final JSON size limits bound peak process memory or repeated-query disclosure.
"""

from __future__ import annotations

import hashlib
import html
import json
from itertools import combinations
from numbers import Integral

import numpy as np
import pandas as pd

from app.core.errors import ValidationFailed
from app.data.eda_types import (
    EdaAnalysis,
    EdaColumns,
    EdaContext,
    EdaOptions,
    EdaPresentationOptions,
    EdaTable,
    disclosure_policy_digest,
)
from app.data.split import fingerprint_dataframe
from app.ml.contracts import label_matches


def _text(value: str, options: EdaOptions) -> str:
    return html.escape(value[: options.max_label_chars], quote=True)


def _withheld(
    table_id: str,
    kind: str,
    reason: str,
    feature_ids: tuple[str, ...] = (),
    *,
    unavailable: bool = False,
) -> EdaTable:
    return EdaTable(
        id=table_id,
        kind=kind,
        status="unavailable" if unavailable else "suppressed",
        reason=reason,
        feature_ids=feature_ids,
    )


def _safe_counts(counts: list[int], options: EdaOptions) -> bool:
    policy = options.disclosure
    return policy is not None and all(n == 0 or n >= policy.min_cell_count for n in counts)


def _table(
    table_id: str,
    kind: str,
    rows: list[dict],
    options: EdaOptions,
    *,
    cells: list[int],
    feature_ids: tuple[str, ...] = (),
    details: dict | None = None,
) -> EdaTable:
    if not _safe_counts(cells, options):
        return _withheld(
            table_id,
            kind,
            "privacy_policy_required" if options.disclosure is None else "small_cells_whole_table",
            feature_ids,
        )
    return EdaTable(
        id=table_id,
        kind=kind,
        status="ok",
        feature_ids=feature_ids,
        rows=tuple(rows),
        details=details or {},
    )


def _target(series: pd.Series, columns: EdaColumns) -> np.ndarray:
    encoded = np.full(len(series), -1, dtype=np.int8)
    for i, value in enumerate(series):
        if pd.isna(value):
            continue
        if not isinstance(value, (str, bool, int, float, np.bool_, np.integer, np.floating)) or (
            isinstance(value, (float, np.floating)) and not np.isfinite(float(value))
        ):
            raise ValidationFailed("The EDA target contains unsupported values.")
        positive = label_matches(value, columns.positive_label)
        negative = label_matches(value, columns.negative_label)
        if positive == negative:
            raise ValidationFailed("The EDA target does not match its approved binary labels.")
        encoded[i] = int(positive)
    if np.all(encoded == -1):
        raise ValidationFailed("The analyzed cohort has no known target outcomes.")
    return encoded


def _association(
    table_id: str,
    feature_id: str,
    groups: np.ndarray,
    labels: list[str],
    y: np.ndarray,
    options: EdaOptions,
    target_released: bool,
) -> EdaTable:
    if not target_released:
        return _withheld(
            table_id, "conversion_by_feature", "target_summary_withheld", (feature_id,)
        )
    rows, cells = [], []
    for group, label in enumerate(labels):
        selected = y[groups == group]
        positive, negative = int((selected == 1).sum()), int((selected == 0).sum())
        missing = int((selected == -1).sum())
        known = positive + negative
        cells.extend([positive, negative, missing])
        rows.append(
            {
                "label": label,
                "count": int(len(selected)),
                "known_target_count": known,
                "missing_target_count": missing,
                "positive_count": positive,
                "negative_count": negative,
                "conversion_rate": positive / known if known else None,
            }
        )
    return _table(
        table_id,
        "conversion_by_feature",
        rows,
        options,
        cells=cells,
        feature_ids=(feature_id,),
        details={"denominator": "known_target_count_in_bin"},
    )


def _numeric_values(series: pd.Series) -> tuple[np.ndarray | None, str | None]:
    """Accept real numeric scalars in approved roles, without parsing strings.

    Lossless round trips are checked per value before any statistics. This handles
    nullable integer/object columns without conflating cardinality with exactness.
    """
    values = np.empty(len(series), dtype=np.float64)
    for i, value in enumerate(series):
        if pd.isna(value):
            values[i] = np.nan
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            return None, "numeric_role_requires_real_numeric_dtype"
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            raise ValidationFailed("An approved EDA numeric feature contains non-finite values.")
        try:
            converted = float(value)
            exact = (
                (int(converted) == int(value))
                if isinstance(value, (int, np.integer))
                else (type(value)(converted) == value)
            )
        except (TypeError, ValueError, OverflowError):
            return None, "numeric_precision_not_representable"
        if not np.isfinite(converted) or not exact:
            return None, "numeric_precision_not_representable"
        values[i] = converted
    return values, None


def _numeric(
    series: pd.Series,
    feature_id: str,
    y: np.ndarray,
    options: EdaOptions,
    target_released: bool,
) -> tuple[list[EdaTable], np.ndarray | None]:
    kinds = ("numeric_distribution", "outliers", "conversion_by_feature")
    values, reason = _numeric_values(series)
    if values is None:
        return [
            _withheld(f"{feature_id}-{kind}", kind, reason, (feature_id,), unavailable=True)
            for kind in kinds
        ], None
    present = values[~np.isnan(values)]
    if not len(present):
        return [
            _withheld(
                f"{feature_id}-{kind}", kind, "all_values_missing", (feature_id,), unavailable=True
            )
            for kind in kinds
        ], None
    if options.disclosure is None:
        return [
            _withheld(f"{feature_id}-{kind}", kind, "privacy_policy_required", (feature_id,))
            for kind in kinds
        ], None
    # Center before interval/quartile arithmetic: even exactly represented large
    # integers can have rounded absolute bin edges. No offsets are published.
    try:
        with np.errstate(over="raise", invalid="raise"):
            relative_values = values - present.min()
            relative_present = present - present.min()
    except FloatingPointError:
        return [
            _withheld(
                f"{feature_id}-{kind}",
                kind,
                "numeric_range_not_representable",
                (feature_id,),
                unavailable=True,
            )
            for kind in kinds
        ], None
    # Boundaries depend on supplied feature values only, never on target labels.
    if present.min() == present.max():
        # Do not expose the constant's individual value as a fabricated interval.
        groups = np.where(np.isnan(values), 1, 0)
        labels = ["Constant values", "Missing"]
    else:
        try:
            with np.errstate(over="raise", invalid="raise"):
                edges = np.histogram_bin_edges(relative_present, bins=options.histogram_bins)
            if not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
                raise ValueError("Unrepresentable histogram boundaries")
        except (ValueError, FloatingPointError):
            return [
                _withheld(
                    f"{feature_id}-{kind}",
                    kind,
                    "numeric_range_not_representable",
                    (feature_id,),
                    unavailable=True,
                )
                for kind in kinds
            ], None
        groups = np.searchsorted(edges[1:-1], relative_values, side="right")
        groups[np.isnan(values)] = len(edges) - 1
        # Opaque bins avoid raw extrema in chart/hover JSON. Order and method are explicit.
        labels = [f"Bin {i + 1}" for i in range(len(edges) - 1)] + ["Missing"]
    rows = [{"label": label, "count": int((groups == i).sum())} for i, label in enumerate(labels)]
    distribution = _table(
        f"{feature_id}-numeric_distribution",
        "numeric_distribution",
        rows,
        options,
        cells=[row["count"] for row in rows],
        feature_ids=(feature_id,),
        details={
            "method": "constant" if present.min() == present.max() else "equal_width",
            "bin_order": "ascending",
            "last_bin_inclusive": True,
        },
    )
    if distribution.status != "ok":
        return [distribution] + [
            _withheld(f"{feature_id}-{kind}", kind, "feature_distribution_withheld", (feature_id,))
            for kind in kinds[1:]
        ], None
    with np.errstate(over="ignore", invalid="ignore"):
        q1, q3 = np.quantile(relative_present, [0.25, 0.75], method="linear")
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    if not np.isfinite([q1, q3, low, high]).all():
        outliers = _withheld(
            f"{feature_id}-outliers",
            "outliers",
            "iqr_range_not_representable",
            (feature_id,),
            unavailable=True,
        )
    else:
        outlier_rows = [
            {"label": "Below IQR fence", "count": int((relative_present < low).sum())},
            {
                "label": "Within IQR fences",
                "count": int(((relative_present >= low) & (relative_present <= high)).sum()),
            },
            {"label": "Above IQR fence", "count": int((relative_present > high).sum())},
        ]
        outliers = _table(
            f"{feature_id}-outliers",
            "outliers",
            outlier_rows,
            options,
            cells=[row["count"] for row in outlier_rows],
            feature_ids=(feature_id,),
            details={"method": "linear_quartiles_1.5_IQR", "missing_excluded": True},
        )
    association = _association(
        f"{feature_id}-conversion_by_feature",
        feature_id,
        groups,
        labels,
        y,
        options,
        target_released,
    )
    return [distribution, outliers, association], values


def _category_key(value: object) -> tuple[str, str]:
    if isinstance(value, (str, np.str_)):
        return "text", str(value)
    if isinstance(value, (bool, np.bool_)):
        return "boolean", str(bool(value))
    if isinstance(value, Integral):
        return "integer", str(int(value))
    if isinstance(value, (float, np.floating)) and np.isfinite(float(value)):
        return "real", float(value).hex()
    raise ValidationFailed("An approved EDA categorical feature contains unsupported scalar types.")


def _categorical(
    series: pd.Series,
    feature_id: str,
    y: np.ndarray,
    options: EdaOptions,
    target_released: bool,
) -> list[EdaTable]:
    if options.disclosure is None:
        return [
            _withheld(f"{feature_id}-{kind}", kind, "privacy_policy_required", (feature_id,))
            for kind in ("categorical_distribution", "conversion_by_feature")
        ]
    counts: dict[tuple[str, str], int] = {}
    keys = []
    for value in series:
        key = None if pd.isna(value) else _category_key(value)
        keys.append(key)
        if key is not None:
            counts[key] = counts.get(key, 0) + 1
            if len(counts) > options.max_categories:
                return [
                    _withheld(
                        f"{feature_id}-{kind}",
                        kind,
                        "category_work_limit",
                        (feature_id,),
                        unavailable=True,
                    )
                    for kind in ("categorical_distribution", "conversion_by_feature")
                ]
    top = sorted(counts, key=lambda key: (-counts[key], key))[: options.top_categories]
    mapping = {key: i for i, key in enumerate(top)}
    other_id, missing_id = len(top), len(top) + 1
    groups = np.array([missing_id if key is None else mapping.get(key, other_id) for key in keys])
    # Prefix and opaque index keep literal Other/Missing and truncated labels unambiguous.
    labels = [
        f"Category {i + 1}: {_text(key[0] + ': ' + key[1], options)}" for i, key in enumerate(top)
    ] + ["Other categories", "Missing values"]
    rows = [{"label": label, "count": int((groups == i).sum())} for i, label in enumerate(labels)]
    distribution = _table(
        f"{feature_id}-categorical_distribution",
        "categorical_distribution",
        rows,
        options,
        cells=[row["count"] for row in rows],
        feature_ids=(feature_id,),
    )
    association = (
        _association(
            f"{feature_id}-conversion_by_feature",
            feature_id,
            groups,
            labels,
            y,
            options,
            target_released,
        )
        if distribution.status == "ok"
        else _withheld(
            f"{feature_id}-conversion_by_feature",
            "conversion_by_feature",
            "feature_distribution_withheld",
            (feature_id,),
        )
    )
    return [distribution, association]


def enforce_output_budget(payload: dict, options: EdaOptions | EdaPresentationOptions) -> None:
    """Bound serialized output, not peak process memory or intermediate allocations."""
    try:
        encoded = json.dumps(payload, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (ValueError, TypeError, OverflowError):
        raise ValidationFailed("EDA output could not be represented as finite JSON.") from None
    if len(encoded) > options.max_output_bytes:
        raise ValidationFailed("EDA output exceeds the configured response byte limit.")


def compute_eda(
    df: pd.DataFrame,
    columns: EdaColumns,
    context: EdaContext,
    options: EdaOptions,
) -> EdaAnalysis:
    """Analyze exactly df in its supplied order. No source/held-out data is read.

    Raises ValidationFailed for invalid context/data/work bounds. Individual unavailable
    or privacy-suppressed analyses are explicitly represented as empty, reasoned tables.
    """
    if not isinstance(df, pd.DataFrame) or df.empty or not df.columns.is_unique:
        raise ValidationFailed("EDA requires a nonempty frame with unique text columns.")
    features = (*columns.numeric_columns, *columns.categorical_columns)
    if (
        len(df) > options.max_rows
        or len(features) > options.max_features
        or (df.shape[0] * df.shape[1] > options.max_input_cells)
        or (
            options.histogram_bins * len(columns.numeric_columns)
            + (options.top_categories + 2) * len(columns.categorical_columns)
            > options.max_input_cells
        )
    ):
        raise ValidationFailed("EDA input exceeds the configured work limits.")
    if len(context.original_positions) != len(df):
        raise ValidationFailed("EDA training membership does not match the analyzed row count.")
    required = {
        columns.target_column,
        *features,
        *columns.personal_data_columns,
        *columns.excluded_columns,
    }
    required.update(c for c in (columns.group_column, columns.time_column) if c is not None)
    if not required.issubset(df.columns):
        raise ValidationFailed("The analyzed frame is missing approved role columns.")
    # pd.isna([None]) is a truthy singleton array: a scalar fingerprint helper
    # alone cannot reject every malformed container. Validate cells before hashing.
    for row in df.itertuples(index=False, name=None):
        if any(not pd.api.types.is_scalar(value) for value in row):
            raise ValidationFailed("The analyzed EDA frame contains unsupported cell types.")
    try:
        actual_fingerprint = fingerprint_dataframe(df)
    except (TypeError, ValueError, OverflowError):
        raise ValidationFailed("The analyzed EDA frame contains unsupported cell types.") from None
    if actual_fingerprint != context.analyzed_dataframe_sha256:
        raise ValidationFailed("The analyzed dataframe fingerprint does not match the EDA context.")
    y = _target(df[columns.target_column], columns)
    negative, positive, missing = (int((y == label).sum()) for label in (0, 1, -1))
    target = _table(
        "target",
        "target",
        [
            {"label": "Negative", "count": negative},
            {"label": "Positive", "count": positive},
            {"label": "Missing", "count": missing},
        ],
        options,
        cells=[negative, positive, missing],
        details={
            "denominator": "known_target_count",
            "known_target_count": negative + positive,
            "missing_target_count": missing,
        },
    )
    tables = [target]
    feature_names = {
        f"feature_{i:04d}": f"Feature {i + 1}: {_text(name, options)}"
        for i, name in enumerate(features)
    }
    numeric_values: dict[str, np.ndarray] = {}
    for feature_id, name in zip(feature_names, features, strict=True):
        missing_count = int(df[name].isna().sum())
        missing_table = _table(
            f"{feature_id}-missingness",
            "missingness",
            [
                {"label": "Missing", "count": missing_count},
                {"label": "Observed", "count": len(df) - missing_count},
            ],
            options,
            cells=[missing_count, len(df) - missing_count],
            feature_ids=(feature_id,),
        )
        tables.append(missing_table)
        kinds = (
            ("numeric_distribution", "outliers", "conversion_by_feature")
            if (name in columns.numeric_columns)
            else ("categorical_distribution", "conversion_by_feature")
        )
        if missing_table.status != "ok":
            tables.extend(
                _withheld(
                    f"{feature_id}-{kind}", kind, "feature_missingness_withheld", (feature_id,)
                )
                for kind in kinds
            )
        elif name in columns.numeric_columns:
            numeric_tables, values = _numeric(
                df[name], feature_id, y, options, target.status == "ok"
            )
            tables.extend(numeric_tables)
            if values is not None:
                numeric_values[feature_id] = values
        else:
            tables.extend(_categorical(df[name], feature_id, y, options, target.status == "ok"))
    if features:
        if any(t.kind == "missingness" and t.status != "ok" for t in tables):
            # Even individually large pattern cells can expose a rare feature count by
            # subtraction against other features' released missing counts.
            tables.append(
                _withheld("missing-per-row", "missing_per_row", "feature_missingness_withheld")
            )
        else:
            patterns = df[list(features)].isna().sum(axis=1).value_counts().sort_index()
            tables.append(
                _table(
                    "missing-per-row",
                    "missing_per_row",
                    [
                        {"label": str(int(key)), "count": int(count)}
                        for key, count in patterns.items()
                    ],
                    options,
                    cells=[int(count) for count in patterns],
                )
            )
    numeric_ids = tuple(feature_names)[: len(columns.numeric_columns)]
    pair_count = len(numeric_ids) * (len(numeric_ids) - 1) // 2
    if pair_count > options.max_correlation_pairs:
        tables.append(
            _withheld("correlations", "correlation", "correlation_work_limit", unavailable=True)
        )
    else:
        for left, right in combinations(numeric_ids, 2):
            table_id = f"correlation-{left}-{right}"
            if left not in numeric_values or right not in numeric_values:
                tables.append(
                    _withheld(
                        table_id,
                        "correlation",
                        "feature_distribution_unavailable",
                        (left, right),
                        unavailable=True,
                    )
                )
                continue
            x, z = numeric_values[left], numeric_values[right]
            observed_x, observed_z = ~np.isnan(x), ~np.isnan(z)
            valid = observed_x & observed_z
            count = int(valid.sum())
            # Published marginals plus complete-pair support determine all four cells.
            joint_cells = [
                count,
                int((observed_x & ~observed_z).sum()),
                int((~observed_x & observed_z).sum()),
                int((~observed_x & ~observed_z).sum()),
            ]
            if not _safe_counts(joint_cells, options):
                tables.append(
                    _withheld(table_id, "correlation", "unsafe_joint_missingness", (left, right))
                )
                continue
            if count < 2:
                tables.append(
                    _withheld(table_id, "correlation", "insufficient_pair_support", (left, right))
                )
                continue
            rx, rz = pd.Series(x[valid]).rank().to_numpy(), pd.Series(z[valid]).rank().to_numpy()
            if np.ptp(rx) == 0 or np.ptp(rz) == 0:
                tables.append(
                    _withheld(
                        table_id, "correlation", "constant_pair", (left, right), unavailable=True
                    )
                )
                continue
            coefficient = float(np.clip(np.corrcoef(rx, rz)[0, 1], -1, 1))
            tables.append(
                EdaTable(
                    id=table_id,
                    kind="correlation",
                    status="ok",
                    feature_ids=(left, right),
                    rows=({"count": count, "spearman": coefficient},),
                    details={"method": "average_ranks"},
                )
            )
    rate = positive / (positive + negative) if target.status == "ok" else None
    insights = ["These summaries describe only the explicitly supplied training cohort."]
    if rate is not None:
        insights.append(
            f"{positive} of {positive + negative} known outcomes are positive "
            f"({rate:.1%}); missing outcomes are excluded from that denominator."
        )
    if any(table.status == "suppressed" for table in tables):
        insights.append(
            "Some analyses are withheld by the disclosure policy; no hidden counts are estimated."
        )
    if any(table.status == "unavailable" for table in tables):
        insights.append("Some analyses are unavailable; each omitted analysis records its reason.")
    settings = {
        "columns": columns.model_dump(mode="json"),
        "options": options.model_dump(mode="json"),
    }
    analysis = EdaAnalysis(
        disclosure_policy_sha256=disclosure_policy_digest(options.disclosure),
        provenance={
            "session_id": context.session_id,
            "cohort": context.cohort,
            "source_rows": context.source_rows,
            "dataset_sha256": context.dataset_sha256,
            "analyzed_dataframe_sha256": context.analyzed_dataframe_sha256,
            "membership_sha256": context.membership_sha256,
            "settings_sha256": hashlib.sha256(
                json.dumps(settings, sort_keys=True).encode()
            ).hexdigest(),
            "run_id": context.run_id,
            "split_artifact_ref": context.split_artifact_ref,
        },
        shape={
            "analyzed_rows": len(df),
            "supplied_columns": df.shape[1],
            "approved_features": len(features),
        },
        role_counts={
            "numeric": len(columns.numeric_columns),
            "categorical": len(columns.categorical_columns),
            "personal": len(set(columns.personal_data_columns)),
            "excluded": len(set(columns.excluded_columns)),
            "group": int(columns.group_column is not None),
            "time": int(columns.time_column is not None),
            "target": 1,
            "unapproved": len(set(df.columns) - required),
        },
        features=feature_names,
        conversion_rate=rate,
        target_distribution={"0": negative, "1": positive} if rate is not None else None,
        tables=tuple(tables),
        insights=tuple(insights),
    )
    enforce_output_budget(analysis.model_dump(mode="json"), options)
    return analysis
