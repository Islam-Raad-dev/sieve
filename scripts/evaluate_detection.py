"""Measure Sieve's leakage and personal-data detectors and write docs/detection_evaluation.md.

Usage (from the repo root): python scripts/evaluate_detection.py
Runs inside backend/.venv automatically if the current Python lacks pandas.

Seeded synthetic datasets and the frozen held-out leakage set are always evaluated. UCI Bank
Marketing is added when data/uci-bank/bank-additional/bank-additional-full.csv exists
(download it from https://archive.ics.uci.edu/dataset/222/bank+marketing, CC BY 4.0; data/ is
never committed).
The report holds column names and counts only, never cell values. Output is deterministic.
"""

from __future__ import annotations

import os
import subprocess
import sys

from _common import BACKEND, REPO, venv_python

OUT = REPO / "docs" / "detection_evaluation.md"
BANK = REPO / "data" / "uci-bank" / "bank-additional" / "bank-additional-full.csv"
BANK_CITATION = (
    "UCI Bank Marketing, `bank-additional-full.csv` (41,188 rows; CC BY 4.0). Moro, S., Rita, "
    "P., & Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. "
    "https://doi.org/10.24432/C5K306. Truth labels follow the dataset's own attribute notes; "
    "it has no direct identifiers, so every personal-data flag on it would be a false flag."
)


def main() -> None:
    try:
        import pandas as pd
    except ImportError:
        py = venv_python()
        if not py.exists() or os.environ.get("SIEVE_EVAL_REEXEC"):
            sys.exit("pandas is not installed. Run: python scripts/setup.py")
        env = {**os.environ, "SIEVE_EVAL_REEXEC": "1"}
        sys.exit(subprocess.call([str(py), __file__], env=env))

    sys.path.insert(0, str(BACKEND))
    from app.data.detection_eval import (
        bank_reports,
        heldout_reports,
        render_report,
        seeded_reports,
    )

    reports = seeded_reports() + heldout_reports()
    if BANK.is_file():
        reports += bank_reports(pd.read_csv(BANK, sep=";"))
        note = "Real data: " + BANK_CITATION
    else:
        note = (
            "Real data: UCI Bank Marketing was not found at "
            f"`{BANK.relative_to(REPO).as_posix()}`, so this run covers seeded data only."
        )
    OUT.write_text(render_report(reports, bank_note=note), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(REPO)} ({len(reports)} result sections)")


if __name__ == "__main__":
    main()
