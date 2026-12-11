from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from openpyxl import load_workbook

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "export_wbs.py"
TASKS_TABLE = """\
| ID | Task | Area | Status |
|---|---|---|---|
| T-001 | First task | A6 | COMPLETED |
| T-040 | Export WBS | A6 | NOT_STARTED |
"""


def test_export_wbs_creates_workbook_from_task_table(tmp_path: Path) -> None:
    source = tmp_path / "TASKS.md"
    output = tmp_path / "nested" / "WBS.xlsx"
    source.write_text(TASKS_TABLE, encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--input", str(source), "--output", str(output)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Wrote " in result.stdout
    workbook = load_workbook(output, read_only=False)
    sheet = workbook["Work Breakdown"]
    assert list(sheet.values) == [
        ("ID", "Task", "Area", "Status"),
        ("T-001", "First task", "A6", "COMPLETED"),
        ("T-040", "Export WBS", "A6", "NOT_STARTED"),
    ]
    assert sheet.freeze_panes == "A2"
    assert sheet.auto_filter.ref == "A1:D3"
    workbook.close()


def test_export_wbs_reports_malformed_rows(tmp_path: Path) -> None:
    source = tmp_path / "TASKS.md"
    output = tmp_path / "WBS.xlsx"
    source.write_text("| ID | Task |\n|---|---|\n| T-001 |\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--input", str(source), "--output", str(output)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "row 3 has 1 columns; expected 2" in result.stderr
    assert not output.exists()
