"""PII detection (A1, T-013, FR-006, AC-006).

Flags columns that probably hold personal data, by column name (names, email, phone, address,
identity documents, free-text notes, a sales rep or owner's name) and by values: phone numbers
in at least `pii_value_match_fraction` of the values, or email addresses in at least
`pii_email_match_fraction` of them (and at least `pii_email_min_count`), because even a few
emails are personal data. One finding per column.

PII columns are excluded from features by default: the Setup page leaves flagged columns
unticked. Severity [ASSUMPTION]: WARNING when the column is a confirmed feature (the user chose
to use it and must acknowledge that), INFO otherwise (it is left out).

Pure functions: `df` is never modified, findings carry no cell values.
"""

from __future__ import annotations

import re
from typing import Literal

import pandas as pd

from app.config.thresholds import Thresholds, get_thresholds
from app.data import finding_codes as codes
from app.data.quality import make_finding, name_tokens, sort_findings
from app.schemas.common import Finding, Severity

PiiKind = Literal["person_name", "email", "phone", "address", "identity", "online", "free_text"]

# Name words per kind. Matched against whole words of the column name, so `emails_opened`
# (a count) does not match `email`.
NAME_TOKENS: dict[PiiKind, frozenset[str]] = {
    "email": frozenset({"email", "mail"}),
    "phone": frozenset(
        {"phone", "mobile", "telephone", "tel", "cell", "cellphone", "whatsapp", "fax"}
    ),
    "address": frozenset({"address", "street", "zip", "zipcode", "postcode", "postal"}),
    "identity": frozenset({"ssn", "passport", "iban", "dob", "birth", "birthday", "birthdate"}),
    "online": frozenset({"ip", "linkedin", "username"}),
    "free_text": frozenset(
        {"notes", "note", "comment", "comments", "remarks", "remark", "description", "transcript"}
    ),
}
PERSON_NAME_TOKENS = frozenset({"fullname", "firstname", "lastname", "surname", "forename"})
# Columns that usually hold an employee's name (the lead's owner or sales rep).
PERSON_ROLE_TOKENS = frozenset({"owner", "assignee", "salesperson", "salesrep", "rep"})
# `name` alone is a person's name unless another word says whose name it is.
NOT_A_PERSON_TOKENS = frozenset(
    {
        "company",
        "account",
        "org",
        "organisation",
        "organization",
        "business",
        "product",
        "campaign",
        "industry",
        "source",
        "file",
        "domain",
        "brand",
        "plan",
        "segment",
        "stage",
        "event",
        "page",
        "city",
        "country",
        "region",
    }
)

_EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"\+?[\d\s().-]{7,20}")

MESSAGES: dict[PiiKind, str] = {
    "person_name": "This column looks like it holds people's names.",
    "email": "This column looks like it holds email addresses.",
    "phone": "This column looks like it holds phone numbers.",
    "address": "This column looks like it holds postal addresses.",
    "identity": "This column looks like it holds identity details such as birth dates.",
    "online": "This column looks like it holds online identifiers such as usernames.",
    "free_text": "This column holds free text, which often contains personal details.",
}


def kind_from_name(column: str) -> PiiKind | None:
    tokens = name_tokens(column)
    if (
        tokens & PERSON_NAME_TOKENS
        or tokens & PERSON_ROLE_TOKENS
        or ("name" in tokens and not tokens & NOT_A_PERSON_TOKENS)
    ):
        return "person_name"
    for kind, words in NAME_TOKENS.items():
        if tokens & words:
            return kind
    return None


def _looks_like_phone(value: str) -> bool:
    if not _PHONE_RE.fullmatch(value):
        return False
    digits = sum(ch.isdigit() for ch in value)
    # A leading "+" or brackets mark a phone number; plain digit groups such as "201-1000"
    # (a company-size band) need at least 10 digits.
    return digits >= 7 and (value.startswith("+") or "(" in value or digits >= 10)


def value_matches(series: pd.Series, t: Thresholds) -> tuple[PiiKind | None, int]:
    """(kind, matching values) if enough values look like emails or phone numbers, else
    (None, 0). Emails need a smaller share than phones: they are unmistakable."""
    if not (pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)):
        return None, 0
    values = series.dropna().astype(str).str.strip()
    if values.empty:
        return None, 0
    emails = int(values.str.contains(_EMAIL_RE).sum())
    phones = int(values.map(_looks_like_phone).sum())
    if emails >= t.pii_email_min_count and emails / len(values) >= t.pii_email_match_fraction:
        return "email", emails
    if phones and phones / len(values) >= t.pii_value_match_fraction:
        return "phone", phones
    return None, 0


def detect_pii(
    df: pd.DataFrame,
    thresholds: Thresholds | None = None,
    confirmed_features: list[str] | None = None,
) -> list[Finding]:
    """Findings for columns that probably contain personal data."""
    t = thresholds or get_thresholds()
    confirmed = set(confirmed_features or [])
    findings: list[Finding] = []
    for raw in df.columns:
        column = str(raw)
        kind = kind_from_name(column)
        count = 0
        value_kind, value_count = value_matches(df[raw], t)
        if kind is None:
            kind, count = value_kind, value_count
        elif value_kind is not None:
            count = value_count
        if kind is None:
            continue
        used = column in confirmed
        message = MESSAGES[kind] + (
            " It is selected as a model input: remove it in the setup unless you are sure."
            if used
            else " It is left out of the model by default."
        )
        details = {"count": count, "pct": round(100 * count / len(df), 2)} if count else {}
        findings.append(
            make_finding(
                codes.LIKELY_PII,
                Severity.WARNING if used else Severity.INFO,
                "Personal data",
                message,
                column,
                **details,
            )
        )
    return sort_findings(findings)
