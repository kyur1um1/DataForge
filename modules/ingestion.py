"""Dataset ingestion: reading CSV / Excel files safely.

Key decision: **everything is read as text** (``dtype=str``). That way a phone
number "0987654321" keeps its leading zero, "05/06/2020" is not silently turned
into a date in the wrong order and "1,200" is not lost. Conversion to numbers
and dates happens later, explicitly, under the user's control.

The index of the returned DataFrame is a stable ``row_id`` (0-based position of
the record in the file). It is never reset, so every change can be traced back
to the original row. The spreadsheet row number is ``row_id + 2`` (row 1 is the header).
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .profiler import inferred_types
from .standardiser import make_unique

SUPPORTED_EXTENSIONS = (".csv", ".tsv", ".txt", ".xlsx")
DELIMITERS = {"Auto-detect": None, "Comma (,)": ",", "Semicolon (;)": ";", "Tab": "\t", "Pipe (|)": "|"}
ENCODINGS = ["utf-8", "utf-8-sig", "latin-1", "cp1252", "utf-16"]
# Text that usually means "no value here". Only treated as missing if the user opts in.
PLACEHOLDERS = {"na", "n/a", "#n/a", "null", "none", "nan", "nil", "-", "--"}


class IngestionError(ValueError):
    """Raised with a user-friendly message when a file cannot be loaded."""


@dataclass
class LoadResult:
    df: pd.DataFrame
    warnings: List[str] = field(default_factory=list)
    sheet_names: List[str] = field(default_factory=list)
    delimiter: Optional[str] = None


def list_excel_sheets(file_bytes: bytes) -> List[str]:
    """Names of the worksheets in an .xlsx file."""
    try:
        with pd.ExcelFile(io.BytesIO(file_bytes), engine="openpyxl") as xls:
            return list(xls.sheet_names)
    except Exception as exc:  # corrupt zip, wrong extension, ...
        raise IngestionError(f"Could not open the Excel file: {exc}") from exc


def detect_delimiter(text_sample: str) -> str:
    """Guess the delimiter of a CSV-like text sample (falls back to comma)."""
    try:
        return csv.Sniffer().sniff(text_sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _decode(file_bytes: bytes, encoding: str) -> str:
    try:
        text = file_bytes.decode(encoding, errors="strict")
    except (UnicodeDecodeError, LookupError) as exc:
        raise IngestionError(
            f"The file could not be decoded as '{encoding}'. Try a different encoding (e.g. latin-1 or cp1252)."
        ) from exc
    return text.lstrip("\ufeff")  # a byte-order mark would otherwise end up inside the first column name


def _read_csv_text(text: str, delimiter: str, skip_bad_lines: bool):
    """Parse delimited text into a DataFrame of strings.

    Design decision: we parse with the standard ``csv`` module and check the field count of every
    row ourselves. pandas' own parser can quietly reinterpret rows that have extra fields as an
    index, or truncate them, which would corrupt data without telling the user.
    """
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    warnings: List[str] = []
    try:
        header = next(reader)
    except StopIteration:
        raise IngestionError("The file contains no data.") from None
    except csv.Error as exc:
        raise IngestionError(f"The file could not be parsed: {exc}") from exc
    width, good, bad = len(header), [], []
    try:
        for row in reader:
            if not row:
                row = [""] * width  # blank line: becomes an empty row (dropped later) so row numbers keep matching the file
            if len(row) == width:
                good.append(row)
            else:
                bad.append((reader.line_num, len(row)))
    except csv.Error as exc:
        raise IngestionError(f"The file is malformed near line {reader.line_num}: {exc}") from exc
    if bad and not skip_bad_lines:
        line, count = bad[0]
        raise IngestionError(
            f"The file is malformed: line {line} has {count} field(s) but the header has {width} "
            f"({len(bad)} line(s) affected). Check the delimiter, or tick 'Skip malformed lines'."
        )
    if bad:
        warnings.append(f"{len(bad)} malformed line(s) were skipped (first one: line {bad[0][0]}).")
    names = [str(h).strip() if str(h).strip() else f"column_{i + 1}" for i, h in enumerate(header)]
    unique = make_unique(names)
    if unique != names:
        warnings.append("Duplicate column names were made unique by adding a suffix (_2, _3, ...).")
    return pd.DataFrame(good, columns=unique, dtype=object), warnings


def load_dataset(
    file_bytes: bytes,
    filename: str,
    sheet_name: Optional[str] = None,
    delimiter: Optional[str] = None,
    encoding: str = "utf-8",
    skip_bad_lines: bool = False,
    placeholders_as_missing: bool = False,
) -> LoadResult:
    """Read an uploaded file into a text-typed DataFrame.

    Raises :class:`IngestionError` for empty files, unsupported formats and parse failures.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise IngestionError(
            f"Unsupported file type '{suffix or 'unknown'}'. Please upload a CSV or XLSX file."
        )
    if not file_bytes or not file_bytes.strip():
        raise IngestionError("The file is empty.")

    warnings: List[str] = []
    sheets: List[str] = []
    used_delimiter = None

    if suffix == ".xlsx":
        sheets = list_excel_sheets(file_bytes)
        target = sheet_name if sheet_name in sheets else sheets[0]
        try:
            df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=target, dtype=str, engine="openpyxl",
                               keep_default_na=False, na_values=[""])
        except Exception as exc:
            raise IngestionError(f"Could not read worksheet '{target}': {exc}") from exc
    else:
        text = _decode(file_bytes, encoding)
        used_delimiter = delimiter or ("\t" if suffix == ".tsv" else detect_delimiter(text[:20000]))
        df, csv_warnings = _read_csv_text(text, used_delimiter, skip_bad_lines)
        warnings.extend(csv_warnings)

    if df.shape[1] == 0 or df.empty:
        raise IngestionError("The file has headers but no data rows." if df.shape[1] else "The file contains no columns.")

    df.columns = [str(c).strip() if str(c).strip() else f"column_{i + 1}" for i, c in enumerate(df.columns)]
    df = df.astype(object)
    # Whitespace-only cells are treated as empty (completeness) - recorded as a warning.
    blank = df.apply(lambda s: s.astype("string").str.strip().eq("").fillna(False).to_numpy(dtype=bool))
    if blank.to_numpy().any():
        spaces_only = int(df.apply(lambda s: s.astype("string").str.len().gt(0).fillna(False).to_numpy(dtype=bool)).to_numpy()[blank.to_numpy()].sum())
        if spaces_only:  # genuinely empty fields need no warning; cells holding only spaces do
            warnings.append(f"{spaces_only} whitespace-only cell(s) were treated as empty.")
        df = df.mask(blank, np.nan)
    token = df.apply(lambda s: s.astype("string").str.strip().str.lower().isin(PLACEHOLDERS).fillna(False).to_numpy(dtype=bool))
    n_tokens = int(token.to_numpy().sum())
    if n_tokens and placeholders_as_missing:
        df = df.mask(token, np.nan)
        warnings.append(f"{n_tokens} placeholder value(s) such as NA, N/A, null or - were treated as missing.")
    elif n_tokens:
        warnings.append(f"{n_tokens} cell(s) contain placeholder text such as NA, N/A, null or -. They were kept as text "
                        "(tick 'Treat placeholders as missing' to change that).")
    fully_empty = df.isna().all(axis=1)
    if fully_empty.any():
        warnings.append(f"{int(fully_empty.sum())} completely empty row(s) were ignored.")
        df = df[~fully_empty]  # index is intentionally NOT reset (stable row ids)
    if df.empty:
        raise IngestionError("The file contains no data rows.")
    df.index.name = "row_id"
    return LoadResult(df=df, warnings=warnings, sheet_names=sheets, delimiter=used_delimiter)


def describe_dataset(df: pd.DataFrame, filename: str, size_bytes: int) -> dict:
    """Facts shown on the upload page after a file is loaded."""
    types = inferred_types(df)
    return {
        "file_name": filename,
        "file_size_kb": round(size_bytes / 1024, 1),
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "memory_kb": round(float(df.memory_usage(deep=True).sum()) / 1024, 1),
        "column_table": pd.DataFrame(
            {"column": list(df.columns), "inferred_type": [types[c] for c in df.columns]}
        ),
    }
