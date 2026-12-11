"""Export the task table from TASKS.md to an Excel workbook.

Usage (from the repo root): python scripts/export_wbs.py
By default, writes report/Sieve_WBS.xlsx with columns matching TASKS.md.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

from _common import REPO, venv_python

DEFAULT_INPUT = REPO / "TASKS.md"
DEFAULT_OUTPUT = REPO / "report" / "Sieve_WBS.xlsx"
TASK_ID = re.compile(r"T-\d{3}")
SEPARATOR_CELL = re.compile(r":?-{3,}:?")
REEXEC_ENV = "SIEVE_EXPORT_WBS_REEXEC"


def _row_cells(line: str) -> list[str] | None:
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return None
    return [cell.strip() for cell in stripped[1:-1].split("|")]


def parse_tasks(markdown: str) -> tuple[list[str], list[list[str]]]:
    lines = markdown.splitlines()
    header_line = next(
        (
            index
            for index, line in enumerate(lines)
            if (_row_cells(line) or [None])[0] == "ID"
        ),
        None,
    )
    if header_line is None:
        raise ValueError("TASKS.md has no task table with an 'ID' column")

    headers = _row_cells(lines[header_line])
    if not headers:
        raise ValueError("The task table header is empty")

    rows = []
    for line_number, line in enumerate(lines[header_line + 1 :], start=header_line + 2):
        cells = _row_cells(line)
        if cells is None:
            break
        if all(SEPARATOR_CELL.fullmatch(cell) for cell in cells):
            continue
        if len(cells) != len(headers):
            raise ValueError(
                f"Task table row {line_number} has {len(cells)} columns; expected {len(headers)}"
            )
        if not TASK_ID.fullmatch(cells[0]):
            raise ValueError(
                f"Task table row {line_number} has an invalid task ID: {cells[0]!r}"
            )
        rows.append(cells)

    if not rows:
        raise ValueError("The task table contains no task rows")
    return headers, rows


def write_workbook(headers: list[str], rows: list[list[str]], output: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Work Breakdown"
    sheet.append(headers)
    for row in rows:
        sheet.append(row)

    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for cell in sheet[1]:
        cell.fill = PatternFill(fill_type="solid", fgColor="17365D")
        cell.font = Font(bold=True, color="FFFFFF")
        cell.alignment = Alignment(vertical="top", wrap_text=True)

    for column_index, header in enumerate(headers, start=1):
        letter = get_column_letter(column_index)
        values = [
            str(sheet.cell(row, column_index).value or "")
            for row in range(1, sheet.max_row + 1)
        ]
        sheet.column_dimensions[letter].width = min(
            max(max(map(len, values), default=len(header)) + 2, 12), 60
        )
        for row_index in range(2, sheet.max_row + 1):
            sheet.cell(row_index, column_index).alignment = Alignment(
                vertical="top", wrap_text=True
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output)


def _ensure_openpyxl(argv: list[str], parser: argparse.ArgumentParser) -> int | None:
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        python = venv_python()
        if not python.exists() or os.environ.get(REEXEC_ENV):
            parser.error(
                "openpyxl is unavailable. Run `python scripts/setup.py` first."
            )
        env = {**os.environ, REEXEC_ENV: "1"}
        return subprocess.call(
            [str(python), str(Path(__file__).resolve()), *argv], env=env
        )
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT, help="TASKS.md source file"
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="Output .xlsx path"
    )
    args = parser.parse_args(argv)

    reexec_result = _ensure_openpyxl(sys.argv[1:] if argv is None else argv, parser)
    if reexec_result is not None:
        return reexec_result
    if args.output.suffix.lower() != ".xlsx":
        parser.error("The output path must use the .xlsx extension")

    try:
        headers, rows = parse_tasks(args.input.read_text(encoding="utf-8"))
        write_workbook(headers, rows, args.output)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(f"Could not export WBS: {exc}")

    print(f"Wrote {args.output} ({len(rows)} tasks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
