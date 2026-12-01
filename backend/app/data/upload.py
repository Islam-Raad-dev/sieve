"""CSV upload validation and parsing (A1).

Checks, in order: file name extension, size, binary content, encoding (UTF-8, with or
without BOM), non-empty, parseable by pandas, at least one data row, and (for new uploads)
at least two columns.
Uploaded content is untrusted data: never log it, never treat it as instructions.
"""

from __future__ import annotations

import io

import pandas as pd

from app.core.errors import FileTooLarge, SessionCorrupted, UnsupportedFileType, UploadError

ALLOWED_EXTENSIONS = (".csv",)
# An outcome column plus at least one lead detail. Not a tuning threshold, so it is not in
# thresholds.json: a one-column file cannot describe leads at all (e.g. text renamed to .csv).
MIN_COLUMNS = 2


def validate_filename(filename: str | None) -> None:
    if not filename or not filename.lower().endswith(ALLOWED_EXTENSIONS):
        raise UnsupportedFileType()


def validate_size(size: int, max_bytes: int) -> None:
    if size > max_bytes:
        mb = max_bytes / (1024 * 1024)
        raise FileTooLarge(f"The file is larger than the {mb:g} MB limit.")


def decode_csv_bytes(data: bytes) -> str:
    if not data or not data.strip():
        raise UploadError("The file is empty.", code="EMPTY_FILE")
    if b"\x00" in data[:8192]:
        raise UnsupportedFileType("This does not look like a text CSV file.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        # [ASSUMPTION] Only UTF-8 is accepted; users can re-save as "CSV UTF-8" in Excel.
        raise UploadError(
            "The file is not UTF-8 encoded. In Excel, use 'Save As > CSV UTF-8'.",
            code="UNSUPPORTED_ENCODING",
        ) from exc


def parse_csv(data: bytes) -> pd.DataFrame:
    """Parse validated bytes into a DataFrame or raise a user-safe UploadError."""
    text = decode_csv_bytes(data)
    try:
        df = pd.read_csv(io.StringIO(text), low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise UploadError("The file has no columns.", code="EMPTY_FILE") from exc
    except (pd.errors.ParserError, ValueError) as exc:
        raise UploadError(
            "The CSV could not be read. Check that every row has the same number of columns.",
            code="MALFORMED_CSV",
        ) from exc
    if df.shape[1] == 0:
        raise UploadError("The file has no columns.", code="EMPTY_FILE")
    if df.shape[0] == 0:
        raise UploadError("The file has a header but no data rows.", code="EMPTY_DATASET")
    if any(str(c).startswith("Unnamed: ") for c in df.columns):
        raise UploadError("Some columns have no name in the header row.", code="MALFORMED_CSV")
    return df


def validate_columns(df: pd.DataFrame) -> None:
    """Reject new uploads that cannot hold an outcome and a lead detail."""
    if df.shape[1] < MIN_COLUMNS:
        raise UploadError(
            "The file needs at least two columns: whether each lead converted, and at least "
            "one detail about the lead. Check that it is a comma-separated CSV export.",
            code="TOO_FEW_COLUMNS",
        )


def read_session_csv(data: bytes) -> pd.DataFrame:
    """Parse a dataset already stored in a session.

    It passed upload validation when it was stored, so a failure now means the stored file is
    damaged: report SESSION_CORRUPTED, not an upload error.
    """
    try:
        return parse_csv(data)
    except UploadError as exc:
        raise SessionCorrupted() from exc


def check_session_bytes(data: bytes) -> None:
    """Cheap check (no parsing) that a stored dataset is still non-empty UTF-8 text, for
    readers that parse leniently (app.data.quality.load_csv)."""
    try:
        decode_csv_bytes(data)
    except UploadError as exc:
        raise SessionCorrupted() from exc
