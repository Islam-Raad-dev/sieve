"""Dataset inspection (A1): rows, columns, dtypes, sample records, memory usage."""

from __future__ import annotations

import pandas as pd

from app.schemas.session import ColumnInfo, DatasetInspection

SAMPLE_ROWS = 5


def _cell_to_text(value: object) -> str | None:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return str(value)


def inspect_dataframe(df: pd.DataFrame, file_size_bytes: int) -> DatasetInspection:
    columns = [
        ColumnInfo(
            name=str(col),
            dtype=str(df[col].dtype),
            non_null_count=int(df[col].notna().sum()),
            missing_count=int(df[col].isna().sum()),
            unique_count=int(df[col].nunique(dropna=True)),
        )
        for col in df.columns
    ]
    sample = [
        {str(col): _cell_to_text(val) for col, val in row.items()}
        for row in df.head(SAMPLE_ROWS).to_dict(orient="records")
    ]
    return DatasetInspection(
        rows=int(df.shape[0]),
        columns=int(df.shape[1]),
        column_info=columns,
        sample_records=sample,
        memory_usage_bytes=int(df.memory_usage(deep=True).sum()),
        file_size_bytes=int(file_size_bytes),
    )
