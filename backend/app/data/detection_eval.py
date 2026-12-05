"""Measure the leakage and personal-data detectors (A1, T-013, Mrad's comment 3).

Every benchmark column has a known truth label. The real detectors (`detect_pii`,
`detect_leakage`) run on it, and each column is counted as caught, missed, false flag, or
correctly left alone. From those counts: precision, recall, F1 and 95% Wilson intervals, plus
plain sentences generated from the same numbers.

Two kinds of data:
- seeded synthetic datasets (`seeded_dataset`), built here with fixed seeds;
- UCI Bank Marketing (`BANK_CASES`), read by `scripts/evaluate_detection.py` when the file is
  present (it is never committed).

Pure and deterministic for a given seed. Reports contain column names and counts only, never
cell values.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from app.config.thresholds import Thresholds, get_thresholds
from app.data.leakage import detect_leakage
from app.data.pii import detect_pii

TARGET = "converted"
BEFORE = "before contacting the client"
AFTER = "after the first sales call"
MOMENTS = (BEFORE, AFTER)
SEEDS = (0, 1, 2, 3, 4)
ROWS = 400
BANK_TARGET = "y"


@dataclass(frozen=True)
class Case:
    """One benchmark column and the truth about it."""

    column: str
    note: str
    pii_kind: str | None = None  # personal-data kind; None means not personal data
    pii_signal: str = ""  # where the evidence is: "name", "values" or "name and values"
    leak_before: bool = False  # leakage when predicting before contacting the client
    leak_after: bool = False  # leakage when predicting after the first sales call
    leak_group: str = ""  # why it is leakage, for the breakdown

    @property
    def is_pii(self) -> bool:
        return self.pii_kind is not None

    def is_leak(self, moment: str) -> bool:
        return self.leak_before if moment == BEFORE else self.leak_after


# --- seeded synthetic datasets ---------------------------------------------------------
_FIRST = ["Lina", "Omar", "Sara", "Yusuf", "Maya", "Karim", "Rania", "Tariq", "Huda", "Sami"]
_LAST = ["Haddad", "Nasser", "Khalil", "Saleh", "Aziz", "Mansour", "Farah", "Rashed"]
_NOTES = [
    "asked for pricing",
    "wants a call back next week",
    "interested in the team plan",
    "requested a product sheet",
    "no budget this quarter",
]


def seeded_dataset(seed: int, rows: int = ROWS) -> tuple[pd.DataFrame, list[Case]]:
    """A synthetic leads table with about 45 labelled columns around a binary target."""
    rng = np.random.default_rng(seed)
    n = rows
    y = (rng.random(n) < 0.3).astype(int)
    i = np.arange(n)
    first = rng.choice(_FIRST, n)
    last = rng.choice(_LAST, n)

    def signal(strength: float) -> np.ndarray:
        # Normal noise shifted by `strength` for converted leads: AUC is about Φ(strength/√2).
        return rng.normal(0, 1, n) + strength * y

    def share(values: list[str], fraction: float) -> list[str]:
        hit = rng.random(n) < fraction
        return [v if h else "not provided" for v, h in zip(values, hit, strict=True)]

    def dates(start: str) -> list[str]:
        base = pd.Timestamp(start)
        return [
            (base + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in rng.integers(0, 700, n)
        ]

    emails = [
        f"{f.lower()}.{s.lower()}{k}@example.org" for f, s, k in zip(first, last, i, strict=True)
    ]
    stage = np.where(
        y == 1,
        rng.choice(["won", "won", "negotiation"], n),
        rng.choice(["lost", "lost", "qualification"], n),
    )

    spec: list[tuple[Case, Callable[[], object]]] = [
        # personal data, found by name (and sometimes values)
        (
            Case("full_name", "people's full names", "person_name", "name"),
            lambda: [f"{f} {s}" for f, s in zip(first, last, strict=True)],
        ),
        (Case("first_name", "first names", "person_name", "name"), lambda: list(first)),
        (Case("email", "email addresses", "email", "name and values"), lambda: emails),
        (
            Case("phone", "phone numbers with a + prefix", "phone", "name and values"),
            lambda: [f"+1 555 01{k % 100:02d}" for k in i],
        ),
        (
            Case("mobile_number", "10-digit local mobile numbers", "phone", "name and values"),
            lambda: [f"079{rng.integers(1_000_000, 9_999_999)}" for _ in i],
        ),
        (
            Case("street_address", "street addresses", "address", "name"),
            lambda: [f"{k + 1} Garden St" for k in i],
        ),
        (
            Case("postcode", "postcodes", "address", "name"),
            lambda: [f"AB{k % 90 + 10} {k % 9}CD" for k in i],
        ),
        (Case("date_of_birth", "birth dates", "identity", "name"), lambda: dates("1960-01-01")),
        (
            Case("linkedin_url", "LinkedIn profile links", "online", "name"),
            lambda: [
                f"linkedin.com/in/{f.lower()}-{s.lower()}-{k}"
                for f, s, k in zip(first, last, i, strict=True)
            ],
        ),
        (
            Case("username", "usernames", "online", "name"),
            lambda: [f"{f.lower()}{k}" for f, k in zip(first, i, strict=True)],
        ),
        (
            Case("notes", "free-text sales notes", "free_text", "name"),
            lambda: list(rng.choice(_NOTES, n)),
        ),
        # personal data, found by values only
        (Case("contact_info", "emails under a neutral name", "email", "values"), lambda: emails),
        (
            Case("ref", "international phone numbers under a neutral name", "phone", "values"),
            lambda: [f"+44 20 7946 {k:04d}" for k in i],
        ),
        (
            Case("extra_field", "11-digit phone numbers under a neutral name", "phone", "values"),
            lambda: [f"07911 {k:06d}" for k in i],
        ),
        (
            Case("alt_contact", "emails in 35% of rows under a neutral name", "email", "values"),
            lambda: share(emails, 0.35),
        ),
        # personal data the rules are expected to miss
        (
            Case(
                "backup_line",
                "7-digit phone numbers without + or brackets under a neutral name",
                "phone",
                "values",
            ),
            lambda: [f"555-{k:04d}" for k in i],
        ),
        (
            Case("misc_info", "emails in only 20% of rows under a neutral name", "email", "values"),
            lambda: share(emails, 0.20),
        ),
        (
            Case("owner", "the sales rep's full name", "person_name", "values"),
            lambda: [
                f"{f} {s}" for f, s in zip(rng.choice(_FIRST, n), rng.choice(_LAST, n), strict=True)
            ],
        ),
        # not personal data, some with tricky names or values
        (
            Case("company_name", "company names"),
            lambda: list(rng.choice(["Acme", "Globex", "Initech", "Umbrella"], n)),
        ),
        (
            Case("account_name", "account names"),
            lambda: list(rng.choice(["North", "South", "East", "West"], n)),
        ),
        (
            Case("emails_opened", "a count of marketing emails opened"),
            lambda: rng.integers(0, 20, n),
        ),
        (
            Case(
                "phone_calls_count",
                "a count of sales calls made",
                leak_before=True,
                leak_group="contact activity",
            ),
            lambda: rng.integers(0, 6, n) + y,
        ),
        (
            Case("email_domain", "company email domains, without any address"),
            lambda: list(rng.choice(["example.org", "example.com", "example.net"], n)),
        ),
        (
            Case("company_size", "company size bands such as 201-1000"),
            lambda: list(rng.choice(["1-10", "11-50", "51-200", "201-1000"], n)),
        ),
        (
            Case("crm_ref", "10-digit CRM reference numbers stored as text"),
            lambda: [f"{1_000_000_000 + k * 7919}" for k in i],
        ),
        (Case("lead_id", "lead IDs"), lambda: [f"L-{k:05d}" for k in i]),
        (
            Case("industry", "industries"),
            lambda: list(rng.choice(["retail", "finance", "software", "health"], n)),
        ),
        (
            Case("lead_source", "lead sources"),
            lambda: list(rng.choice(["web", "event", "referral"], n)),
        ),
        (
            Case("pages_visited", "pages visited, mildly linked to conversion"),
            lambda: np.round(np.exp(signal(0.8) / 2) * 5).astype(int),
        ),
        (Case("created_at", "lead creation dates"), lambda: dates("2024-01-01")),
        (Case("noise", "random numbers"), lambda: rng.normal(0, 1, n)),
        # leakage
        (
            Case(
                "converted_copy",
                "an exact copy of the outcome",
                leak_before=True,
                leak_after=True,
                leak_group="copy of the outcome",
            ),
            lambda: y.copy(),
        ),
        (
            Case(
                "lost_flag",
                "the outcome reversed",
                leak_before=True,
                leak_after=True,
                leak_group="copy of the outcome",
            ),
            lambda: 1 - y,
        ),
        (
            Case(
                "score_after_close",
                "a score filled in after closing",
                leak_before=True,
                leak_after=True,
                leak_group="copy of the outcome",
            ),
            lambda: y * 10 + rng.normal(0, 0.5, n),
        ),
        (
            Case(
                "deal_stage",
                "the deal stage, which shows won or lost",
                leak_before=True,
                leak_after=True,
                leak_group="filled in after the outcome",
            ),
            lambda: list(stage),
        ),
        (
            Case(
                "close_date",
                "the deal close date",
                leak_before=True,
                leak_after=True,
                leak_group="filled in after the outcome",
            ),
            lambda: dates("2025-01-01"),
        ),
        (
            Case(
                "won_reason",
                "why the deal was won",
                leak_before=True,
                leak_after=True,
                leak_group="filled in after the outcome",
            ),
            lambda: list(rng.choice(["price", "fit", "timing"], n)),
        ),
        (
            Case(
                "opportunity_amount",
                "the opportunity amount",
                leak_before=True,
                leak_after=True,
                leak_group="filled in after the outcome",
            ),
            lambda: np.round(rng.uniform(1_000, 50_000, n), 2),
        ),
        (
            Case(
                "duration",
                "call length in seconds",
                leak_before=True,
                leak_group="contact activity",
            ),
            lambda: np.maximum(0, np.round(120 + 60 * signal(0.7))).astype(int),
        ),
        (
            Case(
                "calls_made",
                "the number of calls made",
                leak_before=True,
                leak_group="contact activity",
            ),
            lambda: rng.integers(0, 5, n) + y,
        ),
        (
            Case(
                "meetings_held",
                "the number of meetings held",
                leak_before=True,
                leak_group="contact activity",
            ),
            lambda: rng.integers(0, 3, n),
        ),
        (
            Case(
                "score_v2",
                "a leaky score with a neutral name, AUC about 0.85",
                leak_before=True,
                leak_after=True,
                leak_group="hidden behind a neutral name",
            ),
            lambda: signal(1.47),
        ),
        # clean columns with names that look like leakage
        (
            Case("employment_status", "the contact's employment status"),
            lambda: list(rng.choice(["employed", "self-employed", "student"], n)),
        ),
        (
            Case("contact_role", "the contact's job role"),
            lambda: list(rng.choice(["manager", "director", "founder"], n)),
        ),
        (
            Case("stage_of_company", "the company's funding stage"),
            lambda: list(rng.choice(["seed", "series_a", "growth"], n)),
        ),
        (
            Case("revenue_band", "the company's yearly revenue band"),
            lambda: list(rng.choice(["<1M", "1-10M", ">10M"], n)),
        ),
        (
            Case("demo_requested", "whether the lead asked for a demo on the web form"),
            lambda: rng.integers(0, 2, n).astype(bool),
        ),
    ]
    data = {case.column: make() for case, make in spec}
    data[TARGET] = y
    return pd.DataFrame(data), [case for case, _ in spec]


# --- UCI Bank Marketing: truth from the dataset's own attribute notes --------------------
BANK_CASES: list[Case] = [
    Case("age", "age in years"),
    Case("job", "type of job"),
    Case("marital", "marital status"),
    Case("education", "education level"),
    Case("default", "has credit in default"),
    Case("housing", "has a housing loan"),
    Case("loan", "has a personal loan"),
    Case("contact", "phone type of the contact, cellular or telephone"),
    Case(
        "month",
        "month of the last contact",
        leak_before=True,
        leak_group="describes this campaign's contact",
    ),
    Case(
        "day_of_week",
        "weekday of the last contact",
        leak_before=True,
        leak_group="describes this campaign's contact",
    ),
    Case(
        "duration",
        "length of the last call; the dataset notes say it is not known before the call",
        leak_before=True,
        leak_group="contact activity",
    ),
    Case(
        "campaign",
        "number of contacts in this campaign, including the last one",
        leak_before=True,
        leak_group="describes this campaign's contact",
    ),
    Case("pdays", "days since a contact in a previous campaign"),
    Case("previous", "number of contacts before this campaign"),
    Case("poutcome", "outcome of the previous campaign"),
    Case("emp.var.rate", "employment variation rate"),
    Case("cons.price.idx", "consumer price index"),
    Case("cons.conf.idx", "consumer confidence index"),
    Case("euribor3m", "3-month Euribor rate"),
    Case("nr.employed", "number of employees"),
]


# --- counting --------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval for k successes out of n (None when n is 0)."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass
class Tally:
    caught: int = 0
    missed: int = 0
    false_flags: int = 0
    left_alone: int = 0

    def add(self, truth: bool, flagged: bool) -> None:
        if truth and flagged:
            self.caught += 1
        elif truth:
            self.missed += 1
        elif flagged:
            self.false_flags += 1
        else:
            self.left_alone += 1

    @property
    def total(self) -> int:
        return self.caught + self.missed + self.false_flags + self.left_alone

    @property
    def positives(self) -> int:
        return self.caught + self.missed

    @property
    def flagged(self) -> int:
        return self.caught + self.false_flags

    @property
    def precision(self) -> float | None:
        return self.caught / self.flagged if self.flagged else None

    @property
    def recall(self) -> float | None:
        return self.caught / self.positives if self.positives else None

    @property
    def f1(self) -> float | None:
        p, r = self.precision, self.recall
        if p is None or r is None or p + r == 0:
            return None
        return 2 * p * r / (p + r)

    @property
    def precision_ci(self) -> tuple[float, float] | None:
        return wilson(self.caught, self.flagged)

    @property
    def recall_ci(self) -> tuple[float, float] | None:
        return wilson(self.caught, self.positives)


@dataclass
class DetectorReport:
    """Results for one detector on one dataset (and one prediction moment for leakage).

    The unit is a column, counted once. With several seeded datasets the same columns appear in
    each, so a column counts as flagged when it was flagged in most of them; `unstable` lists
    columns whose result changed between datasets. Counting each dataset separately would repeat
    the same columns and make the 95% ranges look more certain than they are.
    """

    detector: str  # "Personal data" or "Leakage"
    dataset: str
    moment: str | None
    runs: int
    tally: Tally = field(default_factory=Tally)
    missed: list[str] = field(default_factory=list)
    false_flags: list[str] = field(default_factory=list)
    left_alone: list[str] = field(default_factory=list)
    unstable: dict[str, int] = field(default_factory=dict)  # column -> datasets where flagged
    by_group: dict[str, Tally] = field(default_factory=dict)  # recall breakdown, true columns
    by_signal: dict[str, Tally] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)  # column -> plain description


def _evaluate(
    report: DetectorReport,
    items: list[tuple[pd.DataFrame, list[Case]]],
    flag: Callable[[pd.DataFrame], set[str]],
    truth: Callable[[Case], bool],
    group: Callable[[Case], str],
    signal: Callable[[Case], str],
) -> DetectorReport:
    counts: dict[str, int] = {}
    cases: dict[str, Case] = {}
    for df, dataset_cases in items:
        flagged = flag(df)
        for case in dataset_cases:
            cases[case.column] = case
            counts[case.column] = counts.get(case.column, 0) + (case.column in flagged)
    for column, case in cases.items():
        hits = counts[column]
        flagged = hits * 2 > report.runs
        is_true = truth(case)
        report.notes[column] = case.note
        report.tally.add(is_true, flagged)
        if 0 < hits < report.runs:
            report.unstable[column] = hits
        if is_true and not flagged:
            report.missed.append(column)
        if flagged and not is_true:
            report.false_flags.append(column)
        if not flagged and not is_true:
            report.left_alone.append(column)
        if is_true:
            report.by_group.setdefault(group(case), Tally()).add(True, flagged)
            if signal(case):
                report.by_signal.setdefault(signal(case), Tally()).add(True, flagged)
    report.missed.sort()
    report.false_flags.sort()
    return report


def evaluate_pii(
    datasets: Iterable[tuple[pd.DataFrame, list[Case]]],
    dataset: str,
    thresholds: Thresholds | None = None,
) -> DetectorReport:
    t = thresholds or get_thresholds()
    items = list(datasets)
    return _evaluate(
        DetectorReport("Personal data", dataset, None, len(items)),
        items,
        lambda df: {f.column for f in detect_pii(df, t)},
        lambda c: c.is_pii,
        lambda c: c.pii_kind or "",
        lambda c: c.pii_signal,
    )


def evaluate_leakage(
    datasets: Iterable[tuple[pd.DataFrame, list[Case]]],
    dataset: str,
    moment: str,
    target: str = TARGET,
    thresholds: Thresholds | None = None,
) -> DetectorReport:
    t = thresholds or get_thresholds()
    items = list(datasets)
    return _evaluate(
        DetectorReport("Leakage", dataset, moment, len(items)),
        items,
        lambda df: {f.column for f in detect_leakage(df, target, moment, t)},
        lambda c: c.is_leak(moment),
        lambda c: c.leak_group,
        lambda c: "",
    )


def seeded_reports(
    seeds: Iterable[int] = SEEDS, thresholds: Thresholds | None = None
) -> list[DetectorReport]:
    datasets = [seeded_dataset(s) for s in seeds]
    name = "Seeded synthetic data"
    reports = [evaluate_pii(datasets, name, thresholds)]
    reports += [evaluate_leakage(datasets, name, m, TARGET, thresholds) for m in MOMENTS]
    return reports


def bank_reports(df: pd.DataFrame, thresholds: Thresholds | None = None) -> list[DetectorReport]:
    known = [c for c in BANK_CASES if c.column in df.columns]
    data = [(df, known)]
    name = "UCI Bank Marketing (real data)"
    reports = [evaluate_pii(data, name, thresholds)]
    reports += [evaluate_leakage(data, name, m, BANK_TARGET, thresholds) for m in MOMENTS]
    return reports


# --- readable output -------------------------------------------------------------------
def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{round(100 * x)}%"


def ci_text(ci: tuple[float, float] | None) -> str:
    return "n/a" if ci is None else f"{pct(ci[0])} to {pct(ci[1])}"


def _thing(r: DetectorReport) -> str:
    return "personal data" if r.detector == "Personal data" else "leaky"


def _count(n: int) -> str:
    return f"{n} column" if n == 1 else f"{n} columns"


def _column_list(columns: list[str], r: DetectorReport) -> str:
    return "; ".join(f"`{c}` ({r.notes[c]})" for c in columns)


def title(r: DetectorReport) -> str:
    return r.detector + (f", predicting {r.moment}" if r.moment else "")


def sentences(r: DetectorReport) -> list[str]:
    """Plain-language summary built only from the report's numbers."""
    t = r.tally
    if r.runs > 1:
        scope = f"In {r.runs} generated datasets with the same {t.total} test columns"
    else:
        scope = "In this dataset"
    out: list[str] = []
    real = (
        f"{_count(t.positives)} really held personal data"
        if r.detector == "Personal data"
        else f"{_count(t.positives)} were really leaky"
    )
    if not t.positives and not t.flagged:
        out.append(
            f"{scope}, none of the {t.total} columns is {_thing(r)}, and Sieve flagged none of "
            "them: no false flags."
        )
        return out
    if t.positives:
        out.append(
            f"{scope}, {real} and Sieve flagged {t.caught} of them: recall {pct(t.recall)} "
            f"(95% range {ci_text(t.recall_ci)})."
        )
    else:
        out.append(f"{scope}, none of the {t.total} columns is {_thing(r)}.")
    if t.flagged:
        verb = "was" if t.caught == 1 else "were"
        out.append(
            f"Of the {_count(t.flagged)} it flagged, {t.caught} {verb} right: precision "
            f"{pct(t.precision)} (95% range {ci_text(t.precision_ci)})."
        )
    else:
        out.append("It flagged no columns.")
    if t.positives and r.runs == 1 and t.caught:
        caught = sorted(set(r.notes) - set(r.missed) - set(r.false_flags) - set(r.left_alone))
        out.append(f"Caught: {_column_list(caught, r)}.")
    if t.positives:
        out.append(f"Missed: {_column_list(r.missed, r)}." if r.missed else "It missed none.")
    out.append(
        f"Wrongly flagged: {_column_list(r.false_flags, r)}."
        if r.false_flags
        else "It flagged nothing by mistake."
    )
    if r.runs > 1:
        out.append(
            "Every column got the same result in all datasets."
            if not r.unstable
            else "Results changed between datasets for: "
            + "; ".join(
                f"`{c}` (flagged in {k} of {r.runs})" for c, k in sorted(r.unstable.items())
            )
            + "."
        )
    return out


def _metrics_table(r: DetectorReport) -> list[str]:
    t = r.tally
    header = (
        "| Caught | Missed | False flags | Correctly left alone "
        "| Precision (95% range) | Recall (95% range) | F1 |"
    )
    row = (
        f"| {t.caught} | {t.missed} | {t.false_flags} | {t.left_alone} "
        f"| {pct(t.precision)} ({ci_text(t.precision_ci)}) "
        f"| {pct(t.recall)} ({ci_text(t.recall_ci)}) | {pct(t.f1)} |"
    )
    return [header, "|---:|---:|---:|---:|---|---|---:|", row]


def _breakdown(name: str, groups: dict[str, Tally]) -> list[str]:
    if not groups:
        return []
    lines = ["", f"| {name} | Caught | Missed | Recall |", "|---|---:|---:|---:|"]
    for g, t in sorted(groups.items()):
        lines.append(f"| {g.replace('_', ' ')} | {t.caught} | {t.missed} | {pct(t.recall)} |")
    return lines


def render_report(
    reports: list[DetectorReport], thresholds: Thresholds | None = None, bank_note: str = ""
) -> str:
    t = thresholds or get_thresholds()
    lines = [
        "# Detection evaluation (T-013)",
        "",
        "Generated by `python scripts/evaluate_detection.py`. Do not edit by hand: re-run the "
        "script.",
        "",
        "How it works: every test column has a known answer (personal data or not, leakage or not "
        "at a given prediction moment). Sieve's rule-based detectors run on each column, and each "
        "column is counted as caught, missed, wrongly flagged, or correctly left alone. "
        "**Precision** is the share of flagged columns that were really a problem; **recall** is "
        "the share of real problems that were flagged. The 95% range (Wilson interval) shows how "
        "sure we can be with this many columns.",
        "",
        f"Thresholds: `leakage_single_feature_auc` = {t.leakage_single_feature_auc}, "
        f"`pii_value_match_fraction` = {t.pii_value_match_fraction}. Seeded datasets: seeds "
        f"{', '.join(str(s) for s in SEEDS)}, {ROWS} rows each.",
        "",
        "## Summary",
    ]
    for r in reports:
        lines += ["", f"**{r.dataset}: {title(r)}.** " + " ".join(sentences(r))]
    if bank_note:
        lines += ["", bank_note]
    for r in reports:
        lines += ["", f"## {r.dataset}: {title(r)}", ""] + _metrics_table(r)
        if r.detector == "Personal data":
            lines += _breakdown("Kind of personal data", r.by_group) + _breakdown(
                "Evidence", r.by_signal
            )
        else:
            lines += _breakdown("Why it is leakage", r.by_group)
    lines.append("")
    return "\n".join(lines)
