"""Numeric faithfulness check for chat answers (A5, T-031; NFR-002).

The LLM may only repeat numbers that Sieve's tools produced. After the explanation is written,
every number in it is compared with the numbers in what the LLM was given (the question and
the filtered tool summaries). A number is accepted when it equals a source number at the
precision the answer shows. Only a number written with "%" may also match a source fraction
times 100 (0.4321 -> "43%"); "5000 rows" never matches a source 50.
"""

from __future__ import annotations

import re

# Whole integers up to this value are not checked: list numbering ("1.") and plain counts of
# findings or models are not metrics. [ASSUMPTION] to revisit with the chat evaluation.
SMALL_INTEGER_LIMIT = 10

_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?%?")


def _parse(token: str) -> tuple[float, int]:
    digits = token.rstrip("%").replace(",", "")
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    return float(digits), decimals


def _numbers(text: str) -> list[str]:
    return _NUMBER_RE.findall(text or "")


def _supported(value: float, decimals: int, percent: bool, sources: list[float]) -> bool:
    tolerance = 0.5 * 10**-decimals + 1e-9
    return any(
        abs(s - value) <= tolerance or (percent and abs(s * 100 - value) <= tolerance)
        for s in sources
    )


def unsupported_numbers(answer: str, source: str) -> list[str]:
    """Numbers in `answer` that do not match any number in `source`, in order of appearance."""
    sources = [_parse(token)[0] for token in _numbers(source)]
    unsupported: list[str] = []
    for token in _numbers(answer):
        value, decimals = _parse(token)
        percent = token.endswith("%")
        if decimals == 0 and not percent and abs(value) <= SMALL_INTEGER_LIMIT:
            continue
        if not _supported(value, decimals, percent, sources):
            unsupported.append(token)
    return unsupported
