from __future__ import annotations

import pytest

from app.core.errors import FileTooLarge, UnsupportedFileType, UploadError
from app.data.inspection import inspect_dataframe
from app.data.upload import parse_csv, validate_filename, validate_size


def test_clean_csv_inspection(fixture_bytes):
    data = fixture_bytes("clean_leads.csv")
    result = inspect_dataframe(parse_csv(data), len(data))
    assert result.rows == 300
    assert result.columns == 11
    assert {c.name for c in result.column_info} >= {"lead_id", "converted"}
    assert len(result.sample_records) == 5
    assert all(isinstance(v, str | None) for r in result.sample_records for v in r.values())
    assert result.memory_usage_bytes > 0
    pages = next(c for c in result.column_info if c.name == "pages_visited")
    assert pages.missing_count > 0


@pytest.mark.parametrize(
    ("name", "code"),
    [("empty.csv", "EMPTY_FILE"), ("malformed.csv", "MALFORMED_CSV")],
)
def test_bad_files_rejected(fixture_bytes, name, code):
    with pytest.raises(UploadError) as exc:
        parse_csv(fixture_bytes(name))
    assert exc.value.code == code


def test_header_only_rejected():
    with pytest.raises(UploadError) as exc:
        parse_csv(b"a,b,c\n")
    assert exc.value.code == "EMPTY_DATASET"


def test_non_utf8_rejected():
    with pytest.raises(UploadError) as exc:
        parse_csv("name,city\nJos\xe9,Z\xfcrich\n".encode("cp1252"))
    assert exc.value.code == "UNSUPPORTED_ENCODING"


def test_binary_rejected():
    with pytest.raises(UnsupportedFileType):
        parse_csv(b"\x89PNG\r\n\x1a\n\x00\x00\x00")


def test_utf8_bom_accepted():
    df = parse_csv("﻿a,b\n1,2\n".encode())
    assert list(df.columns) == ["a", "b"]


@pytest.mark.parametrize("name", ["leads.xlsx", "leads.csv.exe", "", None, "leads"])
def test_only_csv_extension(name):
    with pytest.raises(UnsupportedFileType):
        validate_filename(name)


def test_size_limit():
    validate_size(10, 10)
    with pytest.raises(FileTooLarge):
        validate_size(11, 10)


def test_script_text_is_kept_as_plain_data(fixture_bytes):
    data = fixture_bytes("pii_leads.csv")
    result = inspect_dataframe(parse_csv(data), len(data))
    assert result.sample_records[0]["notes"].startswith("<script>")
