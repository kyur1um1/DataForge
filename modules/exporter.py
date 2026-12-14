"""Building the downloadable files (all return ``bytes`` ready for ``st.download_button``)."""
from __future__ import annotations

import io
import re
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from .quality_score import ACCURACY_NOTE, WEIGHTS, QualityResult
from .semantic_validator import schema_to_json

# openpyxl refuses these control characters; they would crash an Excel export.
_ILLEGAL_EXCEL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_FORMULA_START = re.compile(r"^[=+\-@]")
_PLAIN_NUMBER = re.compile(r"^[+-]?\d+(\.\d+)?$")  # "-5" is a number, not a formula


def _protect_formulas(df: pd.DataFrame) -> pd.DataFrame:
    """Prefix text cells that start with = + - @ with an apostrophe so Excel will not run them as formulas.

    Plain numbers such as "-5" are left alone. This is for CSV: a spreadsheet opening a CSV will
    evaluate cells that look like formulas ("CSV injection").
    """
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype).startswith(("string", "str")):
            out[col] = out[col].map(lambda v: "'" + v if isinstance(v, str) and _FORMULA_START.match(v) and not _PLAIN_NUMBER.match(v) else v)
    return out


def dataset_to_csv(df: pd.DataFrame, include_row_id: bool = False, protect_formulas: bool = False) -> bytes:
    data = _protect_formulas(df) if protect_formulas else df
    return data.to_csv(index=include_row_id, encoding="utf-8").encode("utf-8")


def dataset_to_excel(df: pd.DataFrame, include_row_id: bool = False) -> bytes:
    """Excel export. Text is always written as text: openpyxl would otherwise turn any string that
    starts with "=" into a live formula, which is both a data change and a security risk."""
    data = df.copy()
    for col in data.columns:
        if data[col].dtype == object:
            data[col] = data[col].map(lambda v: _ILLEGAL_EXCEL.sub("", v) if isinstance(v, str) else v)
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        data.to_excel(writer, sheet_name="Cleaned data", index=include_row_id)
        ws = writer.sheets["Cleaned data"]
        ws.freeze_panes = "A2"
        for row in ws.iter_rows():
            for cell in row:
                if cell.data_type == "f":
                    cell.data_type = "s"  # keep the text exactly as it is, never a formula
        for i, col in enumerate(data.columns, start=1 + int(include_row_id)):
            width = min(max(len(str(col)), int(data[col].astype(str).str.len().max()) if len(data) else 0) + 2, 50)
            ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = width
    return buffer.getvalue()


def errors_to_csv(status_errors: pd.DataFrame, new_errors: Optional[pd.DataFrame] = None) -> bytes:
    """Validation report. ``status`` says Resolved / Resolved (row removed) / Unresolved / New."""
    frames = [status_errors]
    if new_errors is not None and not new_errors.empty:
        frames.append(new_errors)
    cols = ["status", "row_number", "row_id", "column", "value", "category", "severity", "description", "suggestion", "dimension", "source"]
    combined = pd.concat([f for f in frames if not f.empty], ignore_index=True) if any(not f.empty for f in frames) else pd.DataFrame(columns=cols)
    return combined.reindex(columns=cols).to_csv(index=False).encode("utf-8")


def log_to_csv(log: pd.DataFrame) -> bytes:
    return log.to_csv(index=False).encode("utf-8")


def schema_to_bytes(schema: dict) -> bytes:
    return schema_to_json(schema).encode("utf-8")


def quality_report_markdown(
    dataset_name: str,
    original: QualityResult,
    current: QualityResult,
    comparison: dict,
    n_rows_original: int,
    n_rows_current: int,
    operations: pd.DataFrame,
) -> bytes:
    """Human-readable summary of the quality assessment and what was done."""
    def fmt(x):
        return "n/a" if x is None or pd.isna(x) else f"{x:.2f}"

    lines = [
        f"# Data quality report - {dataset_name}",
        f"_Generated {datetime.now():%Y-%m-%d %H:%M}_",
        "",
        "## Summary",
        f"- Records: {n_rows_original:,} originally, {n_rows_current:,} after cleaning "
        f"({n_rows_original - n_rows_current:,} removed)",
        f"- Overall quality score: **{fmt(original.overall)}** before, **{fmt(current.overall)}** after"
        + (f" ({current.overall - original.overall:+.2f} percentage points)" if original.overall is not None and current.overall is not None else ""),
        f"- Errors found originally: {comparison['total_original']:,}",
        f"- Resolved: {comparison['resolved']:,} (of which {comparison['resolved_by_row_removal']:,} only because the row was removed)",
        f"- Unresolved: {comparison['unresolved']:,}",
        f"- New issues introduced by transformations: {comparison['new_count']:,}",
        "",
        "## Dimension scores",
        "| Dimension | Weight | Before | After | How the score is calculated (after) |",
        "|---|---|---|---|---|",
    ]
    for name in WEIGHTS:
        b, a = original.score_of(name), current.score_of(name)
        calc = current.dimensions.loc[current.dimensions["dimension"] == name, "calculation"].iloc[0]
        lines.append(f"| {name} | {WEIGHTS[name]} | {fmt(b)} | {fmt(a)} | {calc} |")
    lines += [
        "",
        "Overall = weighted average of the evaluated dimensions (weights re-normalised when a dimension is not applicable).",
        "",
        f"_{ACCURACY_NOTE}_",
        "",
        "## Transformations applied",
    ]
    if operations.empty:
        lines.append("No transformations were applied.")
    else:
        lines += ["| Time | Operation | Reason | Records | Mode |", "|---|---|---|---|---|"]
        for r in operations.itertuples(index=False):
            lines.append(f"| {r.timestamp} | {r.operation} | {r.reason} | {r.affected_records} | {r.mode} |")
    return "\n".join(lines).encode("utf-8")
