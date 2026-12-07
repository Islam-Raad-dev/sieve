"""Data-quality report (A1, T-012, FR-004, AC-004).

Pure functions: nothing here mutates the DataFrame, prints, plots, or reads globals. Every
limit comes from `Thresholds` (`app/config/thresholds.json`). Findings never contain cell
values: `message` and `title` are fixed text, and `details` holds only numeric aggregates
with the keys in `finding_codes.DETAIL_KEYS`.

Severities follow docs/BRD.md section 8 where it gives one. Where the BRD is silent the
choice is marked `[ASSUMPTION]` next to the check.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from app.config.thresholds import Thresholds
from app.data import finding_codes as codes
from app.schemas.common import Finding, Severity

# Placeholder text that means "no value" but is not read as missing by pandas.
# Compared after strip() and casefold().
HIDDEN_MISSING_TOKENS = frozenset(
    {
        "?",
        "??",
        "-",
        "--",
        "---",
        ".",
        "unknown",
        "unk",
        "none",
        "null",
        "nil",
        "missing",
        "undefined",
        "not available",
        "not applicable",
        "no data",
        "tbd",
        "blank",
        "(blank)",
        "empty",
        "na",
        "n.a.",
        "nan",
        "#n/a",
        "#value!",
        "#ref!",
        "#div/0!",
    }
)

# A text column counts as dates only if every value matches ONE of these formats.
DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y/%m/%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
)

_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")
_LABEL_NOISE_RE = re.compile(r"[\W_]+")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
# Name tokens that mark an identifier column (e.g. `lead_id`, `LeadID`, `id`, `uuid`).
ID_NAME_TOKENS = frozenset({"id", "uuid", "guid"})
_UTF8_ENCODINGS = ("utf-8-sig", "utf-8")
_SEVERITY_ORDER = {Severity.BLOCKER: 0, Severity.WARNING: 1, Severity.INFO: 2}

ColumnKind = Literal[
    "empty", "constant", "boolean", "numeric", "numeric_text", "datetime_text", "categorical"
]


# --- reading ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LoadedCsv:
    dataframe: pd.DataFrame
    encoding: str
    delimiter: str
    undecodable_sequences: int  # invalid UTF-8 byte sequences; 0 when the file is UTF-8
    skipped_lines: int  # lines with more fields than the header, left out of `dataframe`


def pick_encoding(data: bytes) -> str:
    """Return the first encoding that decodes `data` without errors (latin-1 always does)."""
    for encoding in (*_UTF8_ENCODINGS, "cp1252"):
        try:
            data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if encoding == "utf-8-sig" and not data.startswith(b"\xef\xbb\xbf"):
            return "utf-8"
        return encoding
    return "latin-1"


def count_invalid_utf8(data: bytes) -> int:
    """Number of byte sequences that are not valid UTF-8 (counted, never silently replaced)."""
    replaced = data.decode("utf-8", errors="replace").count("�")
    return replaced - data.count("�".encode())


def sniff_delimiter(sample_text: str) -> str:
    """Guess the delimiter among `, ; TAB |`; fall back to the most consistent count per line."""
    try:
        return csv.Sniffer().sniff(sample_text, delimiters=",;\t|").delimiter
    except csv.Error:
        lines = [line for line in sample_text.splitlines() if line.strip()][:30]
        best, best_score = ",", -1
        for delimiter in (",", ";", "\t", "|"):
            counts = [line.count(delimiter) for line in lines]
            if counts and min(counts) > 0 and (score := -len(set(counts))) > best_score:
                best, best_score = delimiter, score
        return best


def load_csv(data: bytes, delimiter: str | None = None) -> LoadedCsv:
    """Parse CSV bytes, recording (not hiding) undecodable bytes and skipped bad lines.

    `delimiter=None` sniffs it. Lines with more fields than the header are skipped and
    counted; pandas pads lines with fewer fields with missing values.
    """
    encoding = pick_encoding(data)
    undecodable = 0 if encoding in _UTF8_ENCODINGS else count_invalid_utf8(data)
    text = data.decode(encoding)
    sep = delimiter or sniff_delimiter(text[:50_000])
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, low_memory=False)
        skipped = 0
    except pd.errors.ParserError:
        bad_lines: list[list[str]] = []

        def _skip(line: list[str]) -> None:
            bad_lines.append(line)
            return None

        df = pd.read_csv(io.StringIO(text), sep=sep, engine="python", on_bad_lines=_skip)
        skipped = len(bad_lines)
    return LoadedCsv(df, encoding, sep, undecodable, skipped)


def load_findings(loaded: LoadedCsv) -> list[Finding]:
    """Findings about how the file was read."""
    findings: list[Finding] = []
    if loaded.undecodable_sequences:
        # [ASSUMPTION] WARNING: the text was read with a fallback encoding and may be garbled.
        findings.append(
            make_finding(
                codes.UNDECODABLE_BYTES,
                Severity.WARNING,
                "Unreadable characters",
                "Some characters in the file are not valid UTF-8, so a fallback encoding was "
                "used and some text may look wrong. Re-save the file as 'CSV UTF-8'.",
                count=loaded.undecodable_sequences,
            )
        )
    if loaded.skipped_lines:
        # [ASSUMPTION] WARNING: data was left out; the user should know before continuing.
        findings.append(
            make_finding(
                codes.BAD_LINES_SKIPPED,
                Severity.WARNING,
                "Lines skipped",
                "Some lines had more fields than the header and were left out of the analysis.",
                count=loaded.skipped_lines,
            )
        )
    return findings


# --- column types ----------------------------------------------------------------------
def _is_text(series: pd.Series) -> bool:
    return pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)


def _text_values(series: pd.Series) -> pd.Series:
    """Non-missing values as stripped strings."""
    return series.dropna().astype(str).str.strip()


def _hidden_mask(values: pd.Series) -> pd.Series:
    return values.str.casefold().isin(HIDDEN_MISSING_TOKENS)


def _parse_numbers(values: pd.Series) -> pd.Series:
    cleaned = values.where(~values.str.match(_THOUSANDS_RE), values.str.replace(",", ""))
    return pd.to_numeric(cleaned, errors="coerce")


def _all_dates(values: pd.Series) -> bool:
    return any(
        pd.to_datetime(values, format=fmt, errors="coerce").notna().all() for fmt in DATE_FORMATS
    )


def classify_column(series: pd.Series) -> ColumnKind:
    """Kind of one column, from its values only."""
    non_missing = series.dropna()
    if non_missing.empty:
        return "empty"
    if non_missing.nunique() == 1:
        return "constant"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if _is_text(series):
        values = _text_values(series)
        values = values[~_hidden_mask(values) & (values != "")]
        if not values.empty:
            if _parse_numbers(values).notna().all():
                return "numeric_text"
            if _all_dates(values):
                return "datetime_text"
    return "categorical"


def detect_column_types(df: pd.DataFrame) -> dict[str, ColumnKind]:
    """Kind of every column. `df` is never modified."""
    return {str(col): classify_column(df[col]) for col in df.columns}


# --- findings --------------------------------------------------------------------------
def sort_findings(findings: list[Finding]) -> list[Finding]:
    """BLOCKER, then WARNING, then INFO; ties by code and column (deterministic)."""
    return sorted(findings, key=lambda f: (_SEVERITY_ORDER[f.severity], f.code, f.column or ""))


def _pct(count: int, rows: int) -> float:
    return round(100 * count / rows, 2) if rows else 0.0


def make_finding(
    code: str,
    severity: Severity,
    title: str,
    message: str,
    column: str | None = None,
    *,
    risk: Literal["high", "medium", "low"] | None = None,
    **details: float | int,
) -> Finding:
    if not set(details) <= codes.DETAIL_KEYS:
        raise ValueError(f"Unexpected finding detail keys: {sorted(set(details))}")
    return Finding(
        id=f"{code}:{column or 'dataset'}",
        severity=severity,
        code=code,
        title=title,
        message=message,
        column=column,
        details=details,
        risk=risk,
    )


def _target_findings(df: pd.DataFrame, target: str, t: Thresholds) -> list[Finding]:
    if target not in df.columns:
        return [
            make_finding(
                codes.TARGET_NOT_FOUND,
                Severity.BLOCKER,
                "Outcome column not found",
                "The outcome column chosen in the setup is not in the dataset. Choose it again.",
                target,
            )
        ]
    findings: list[Finding] = []
    counts = df[target].dropna().value_counts()
    n_classes = int(len(counts))
    if n_classes < 2:
        findings.append(
            make_finding(
                codes.SINGLE_CLASS_TARGET,
                Severity.BLOCKER,
                "Only one outcome",
                "Every lead has the same outcome, so there is nothing to learn. The data must "
                "contain both converted and not-converted leads.",
                target,
                n_unique=n_classes,
            )
        )
    elif n_classes > 2:
        # Sieve does binary lead-conversion classification only (AGENTS.md section 3).
        findings.append(
            make_finding(
                codes.TARGET_NOT_BINARY,
                Severity.BLOCKER,
                "More than two outcomes",
                "The outcome column must have exactly two values: converted or not converted.",
                target,
                n_unique=n_classes,
            )
        )
    else:
        minority = int(counts.min())
        labelled = int(counts.sum())
        if minority < t.min_minority_class_count:
            findings.append(
                make_finding(
                    codes.MINORITY_CLASS_TOO_SMALL,
                    Severity.BLOCKER,
                    "Too few examples of one outcome",
                    "One of the two outcomes has too few examples to train and test a model.",
                    target,
                    count=minority,
                    threshold=t.min_minority_class_count,
                )
            )
        if minority / labelled < t.severe_imbalance_minority_ratio:
            findings.append(
                make_finding(
                    codes.SEVERE_CLASS_IMBALANCE,
                    Severity.WARNING,
                    "Very unbalanced outcomes",
                    "One outcome is much rarer than the other. Results for the rare outcome "
                    "will be less reliable.",
                    target,
                    count=minority,
                    pct=round(100 * minority / labelled, 2),
                    threshold=t.severe_imbalance_minority_ratio,
                )
            )
    return findings


def _missing_finding(
    column: str, n_missing: int, rows: int, critical: bool, t: Thresholds
) -> Finding:
    fraction = n_missing / rows
    if critical and fraction > t.missing_fraction_blocker:
        severity, threshold = Severity.BLOCKER, t.missing_fraction_blocker
        message = "This required column is almost entirely empty, so a model cannot use it."
    elif fraction > t.missing_fraction_warning:
        severity, threshold = Severity.WARNING, t.missing_fraction_warning
        message = "Many values in this column are missing, which makes it less reliable."
    else:
        # [ASSUMPTION] INFO: a few missing values are normal and handled by imputation.
        severity, threshold = Severity.INFO, t.missing_fraction_warning
        message = "A few values in this column are missing. They will be filled in for training."
    return make_finding(
        codes.MISSING_VALUES,
        severity,
        "Missing values",
        message,
        column,
        count=n_missing,
        pct=_pct(n_missing, rows),
        threshold=threshold,
    )


def _label_variants(values: pd.Series) -> tuple[int, int]:
    """(rows, labels) for labels that differ only by case, spacing, or punctuation."""
    counts = values.value_counts()
    keys = (
        pd.Series(counts.index, index=counts.index)
        .str.casefold()
        .str.replace(_LABEL_NOISE_RE, "", regex=True)
    )
    clashing = keys[keys.duplicated(keep=False) & (keys != "")]
    return int(counts[clashing.index].sum()), int(len(clashing))


def _column_findings(
    df: pd.DataFrame,
    column: str,
    kind: ColumnKind,
    critical: bool,
    is_target: bool,
    t: Thresholds,
) -> list[Finding]:
    series = df[column]
    rows = len(df)
    findings: list[Finding] = []

    if kind == "empty":
        # [ASSUMPTION] WARNING for an optional column (it carries nothing); BLOCKER when the
        # column is the target or a confirmed feature, matching `missing_fraction_blocker`.
        findings.append(
            make_finding(
                codes.EMPTY_COLUMN,
                Severity.BLOCKER if critical else Severity.WARNING,
                "Empty column",
                "Every value in this column is missing.",
                column,
                count=rows,
                pct=100.0,
            )
        )
        return findings

    n_missing = int(series.isna().sum())
    if n_missing:
        findings.append(_missing_finding(column, n_missing, rows, critical, t))

    if kind == "constant" and not is_target:
        # [ASSUMPTION] INFO: harmless, but the column cannot help the model.
        findings.append(
            make_finding(
                codes.CONSTANT_COLUMN,
                Severity.INFO,
                "Same value everywhere",
                "This column has only one value, so it cannot help tell leads apart.",
                column,
                count=rows - n_missing,
                n_unique=1,
            )
        )

    if _is_text(series):
        values = _text_values(series)
        hidden = _hidden_mask(values)
        n_hidden = int(hidden.sum())
        if n_hidden:
            # [ASSUMPTION] WARNING: placeholders would be treated as a real category or block
            # number conversion unless the user knows about them.
            findings.append(
                make_finding(
                    codes.HIDDEN_MISSING_TOKENS,
                    Severity.WARNING,
                    "Placeholder values",
                    "Some values are placeholders that mean 'no value'. Unless they are "
                    "cleaned, they are treated as real values.",
                    column,
                    count=n_hidden,
                    pct=_pct(n_hidden, rows),
                    n_unique=int(values[hidden].str.casefold().nunique()),
                )
            )
        real = values[~hidden & (values != "")]

        if kind == "numeric_text":
            # [ASSUMPTION] WARNING: without conversion the column is treated as categories.
            findings.append(
                make_finding(
                    codes.NUMBER_STORED_AS_TEXT,
                    Severity.WARNING,
                    "Numbers stored as text",
                    "This column holds numbers saved as text, so it would be treated as "
                    "categories instead of amounts.",
                    column,
                    count=int(len(real)),
                    pct=_pct(len(real), rows),
                )
            )
        elif kind == "datetime_text":
            # [ASSUMPTION] INFO: dates are always text in a CSV; this tells the user they were
            # recognised as dates.
            findings.append(
                make_finding(
                    codes.DATE_STORED_AS_TEXT,
                    Severity.INFO,
                    "Dates stored as text",
                    "This column holds dates saved as text. They must be converted before "
                    "they can be used for time-based checks or splits.",
                    column,
                    count=int(len(real)),
                    pct=_pct(len(real), rows),
                )
            )
        elif kind == "categorical":
            n_rows, n_labels = _label_variants(real)
            if n_labels:
                # [ASSUMPTION] WARNING: variants split one category into several.
                findings.append(
                    make_finding(
                        codes.LABEL_VARIANTS,
                        Severity.WARNING,
                        "Similar labels",
                        "Some labels differ only by capital letters, spaces, or punctuation and "
                        "probably mean the same thing.",
                        column,
                        count=n_rows,
                        pct=_pct(n_rows, rows),
                        n_unique=n_labels,
                    )
                )
            n_unique = int(real.nunique())
            if not is_target and rows:
                over_max = n_unique > t.high_cardinality_max_unique
                over_ratio = n_unique / rows > t.high_cardinality_unique_ratio
                if over_max or over_ratio:
                    findings.append(
                        make_finding(
                            codes.HIGH_CARDINALITY,
                            Severity.WARNING,
                            "Too many different values",
                            "This column has so many different values that it may be an ID "
                            "or free text rather than a useful category.",
                            column,
                            n_unique=n_unique,
                            pct=_pct(n_unique, rows),
                            threshold=(
                                t.high_cardinality_max_unique
                                if over_max
                                else t.high_cardinality_unique_ratio
                            ),
                        )
                    )

    numbers: pd.Series | None = None
    if kind == "numeric":
        numbers = series.dropna().astype(float)
    elif kind == "numeric_text":
        values = _text_values(series)
        numbers = _parse_numbers(values[~_hidden_mask(values) & (values != "")]).astype(float)
    if numbers is not None:
        n_inf = int(np.isinf(numbers.to_numpy()).sum())
        if n_inf:
            # [ASSUMPTION] WARNING: infinite values break training unless removed.
            findings.append(
                make_finding(
                    codes.INFINITE_VALUES,
                    Severity.WARNING,
                    "Infinite values",
                    "Some numbers in this column are infinite, which models cannot use.",
                    column,
                    count=n_inf,
                    pct=_pct(n_inf, rows),
                )
            )
    return findings


def name_tokens(name: str) -> set[str]:
    """Lower-case words of a column name: `LeadID` -> {lead, id}, `deal_stage` -> {deal, stage}."""
    spaced = _CAMEL_BOUNDARY_RE.sub(" ", name)
    return {tok for tok in _LABEL_NOISE_RE.split(spaced.casefold()) if tok}


def looks_like_id_column(name: str) -> bool:
    """True if the column name contains an identifier token (`lead_id`, `LeadID`, `id`)."""
    return bool(name_tokens(name) & ID_NAME_TOKENS)


def _duplicate_id_finding(df: pd.DataFrame, column: str, t: Thresholds) -> Finding | None:
    """Repeated values in a column that is named and shaped like a per-row identifier.

    Mostly unique values (unique share above `high_cardinality_unique_ratio`) mark a per-row
    ID such as `lead_id`; IDs that repeat by design, such as `account_id` with several leads
    per account, stay below it and are not flagged.
    """
    if not looks_like_id_column(column):
        return None
    values = df[column].dropna()
    if values.empty or values.nunique() / len(values) <= t.high_cardinality_unique_ratio:
        return None
    n_repeats = int(values.duplicated().sum())
    if not n_repeats:
        return None
    # [ASSUMPTION] WARNING: a repeated lead ID usually means the same lead was exported twice,
    # which can put one lead in both train and test.
    return make_finding(
        codes.DUPLICATE_IDS,
        Severity.WARNING,
        "Repeated IDs",
        "Some IDs in this column appear more than once, although each row should have its own "
        "ID. The same lead may be in the data twice.",
        column,
        count=n_repeats,
        pct=_pct(n_repeats, len(df)),
        threshold=t.high_cardinality_unique_ratio,
    )


def assess_quality(
    df: pd.DataFrame,
    target_column: str | None,
    thresholds: Thresholds,
    confirmed_features: list[str] | None = None,
) -> list[Finding]:
    """Every quality finding for `df`, sorted BLOCKER, WARNING, INFO.

    `target_column=None` (session config not saved yet) runs only the checks that do not
    need the target. `df` is never modified.
    """
    t = thresholds
    rows = len(df)
    critical = set(confirmed_features or [])
    if target_column is not None:
        critical.add(target_column)
    findings: list[Finding] = []

    if rows < t.min_rows:
        findings.append(
            make_finding(
                codes.TOO_FEW_ROWS,
                Severity.BLOCKER,
                "Too few rows",
                "The dataset has too few leads to train and test a model reliably.",
                count=rows,
                threshold=t.min_rows,
            )
        )

    n_duplicates = int(df.duplicated().sum())
    if n_duplicates:
        # [ASSUMPTION] WARNING: duplicates inflate results if they land in train and test.
        findings.append(
            make_finding(
                codes.DUPLICATE_ROWS,
                Severity.WARNING,
                "Duplicate rows",
                "Some rows are exact copies of an earlier row. Copies can make results look "
                "better than they are.",
                count=n_duplicates,
                pct=_pct(n_duplicates, rows),
            )
        )

    if target_column is not None:
        findings.extend(_target_findings(df, target_column, t))

    for column, kind in detect_column_types(df).items():
        findings.extend(
            _column_findings(
                df,
                column,
                kind,
                critical=column in critical,
                is_target=column == target_column,
                t=t,
            )
        )
        if column != target_column and kind not in ("empty", "constant", "boolean"):
            duplicate_ids = _duplicate_id_finding(df, column, t)
            if duplicate_ids is not None:
                findings.append(duplicate_ids)

    return sort_findings(findings)
