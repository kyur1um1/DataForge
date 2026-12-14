"""Automated data profiling.

All functions take a DataFrame (or Series) and return plain Python / pandas
objects, so the Streamlit layer only has to display them.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .standardiser import as_text, is_missing, mask_array, parse_dates, parse_numeric


# --------------------------------------------------------------------------
# Type inference
# --------------------------------------------------------------------------


def infer_column_type(series: pd.Series, threshold: float = 0.9) -> str:
    """Infer ``integer`` | ``float`` | ``date`` | ``text`` | ``empty`` from the values.

    A column counts as numeric/date when at least ``threshold`` (90 %) of its
    non-missing values parse as such, so a few bad entries do not hide the
    intended type (those bad entries are then reported as errors).
    """
    present = series[~is_missing(series)]
    if present.empty:
        return "empty"

    num = parse_numeric(present)
    num_ok = (num["status"] == "ok").to_numpy()
    if num_ok.mean() >= threshold:
        values = num.loc[num_ok, "value"]
        # Long digit strings (phone numbers, account numbers) are identifiers, not quantities:
        # averaging them or looking for "outliers" would be meaningless.
        digits = num.loc[num_ok, "plain"].astype(str).str.replace(r"\D", "", regex=True).str.len()
        if (values % 1 == 0).all() and digits.median() >= 10:
            return "text"
        return "integer" if (values % 1 == 0).all() else "float"

    dates = parse_dates(present)
    if dates["status"].isin(["ok", "ambiguous"]).mean() >= threshold - 0.1:
        return "date"
    return "text"


def inferred_types(df: pd.DataFrame) -> Dict[str, str]:
    return {col: infer_column_type(df[col]) for col in df.columns}


# --------------------------------------------------------------------------
# Missing values / duplicates
# --------------------------------------------------------------------------


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column missing counts and completeness percentage."""
    n = len(df)
    rows = []
    for col in df.columns:
        miss = int(is_missing(df[col]).sum())
        rows.append(
            {
                "column": col,
                "missing": miss,
                "missing_pct": round(100 * miss / n, 2) if n else 0.0,
                "completeness_pct": round(100 * (n - miss) / n, 2) if n else 100.0,
            }
        )
    return pd.DataFrame(rows)


def duplicate_rows(df: pd.DataFrame, subset: Optional[List[str]] = None, keep="first") -> pd.DataFrame:
    """Rows that are duplicates. ``keep=False`` returns *every* member of each duplicate group."""
    if df.empty:
        return df.iloc[0:0]
    mask = df.duplicated(subset=subset or None, keep=keep)
    return df[mask]


# --------------------------------------------------------------------------
# Numeric statistics and outliers
# --------------------------------------------------------------------------


def iqr_bounds(values: pd.Series, k: float = 1.5) -> Tuple[float, float, float, float]:
    """Return ``(lower, upper, q1, q3)`` using the Tukey IQR rule."""
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr), float(q1), float(q3)


def numeric_values(series: pd.Series) -> pd.Series:
    """Valid numbers from a column (invalid / missing entries dropped, original index kept)."""
    parsed = parse_numeric(series)
    return parsed.loc[parsed["status"] == "ok", "value"]


def outlier_mask(series: pd.Series, k: float = 1.5) -> Tuple[pd.Series, Optional[Tuple[float, float]]]:
    """Boolean mask (aligned to ``series.index``) of IQR outliers, and the (lower, upper) bounds.

    Needs at least 4 numeric values; otherwise nothing is flagged and bounds are ``None``.
    """
    values = numeric_values(series)
    mask = pd.Series(False, index=series.index)
    if len(values) < 4:
        return mask, None
    lower, upper, _, _ = iqr_bounds(values, k)
    mask.loc[values.index[(values < lower) | (values > upper)]] = True
    return mask, (lower, upper)


def numeric_summary(df: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """Summary statistics for every column that is mostly numeric."""
    rows = []
    for col in df.columns:
        if infer_column_type(df[col]) not in ("integer", "float"):
            continue
        values = numeric_values(df[col])
        if values.empty:
            continue
        mask, bounds = outlier_mask(df[col], k)
        rows.append(
            {
                "column": col,
                "count": int(values.count()),
                "min": values.min(),
                "max": values.max(),
                "mean": round(values.mean(), 3),
                "median": values.median(),
                "std": round(values.std(), 3) if len(values) > 1 else 0.0,
                "q1": values.quantile(0.25),
                "q3": values.quantile(0.75),
                "outliers": int(mask.sum()),
                "lower_bound": None if bounds is None else round(bounds[0], 3),
                "upper_bound": None if bounds is None else round(bounds[1], 3),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Format consistency and mixed types
# --------------------------------------------------------------------------


def value_signature(series: pd.Series) -> pd.Series:
    """Shape of each value: runs of capitals -> ``A``, lowercase -> ``a``, digits -> ``9``.

    ``"98765-43210"`` -> ``"9-9"``; ``"JOHN smith"`` -> ``"A a"``.
    """
    text = as_text(series).str.strip()
    sig = (
        text.str.replace(r"[A-Z]+", "A", regex=True)
        .str.replace(r"[a-z]+", "a", regex=True)
        .str.replace(r"\d+", "9", regex=True)
    )
    return sig


def format_report(df: pd.DataFrame, dominant_threshold: float = 0.9, max_patterns: int = 8) -> pd.DataFrame:
    """Flag columns whose values come in several different shapes.

    A column is *potentially inconsistent* when its most common shape covers
    less than ``dominant_threshold`` of the values *and* there are at most
    ``max_patterns`` shapes (more than that means free text, where shape is not meaningful).
    """
    rows = []
    for col in df.columns:
        present = df[col][~is_missing(df[col])]
        if present.empty:
            continue
        sig = value_signature(present)
        counts = sig.value_counts()
        share = counts.iloc[0] / counts.sum()
        rows.append(
            {
                "column": col,
                "distinct_patterns": int(len(counts)),
                "dominant_pattern": counts.index[0],
                "dominant_share_pct": round(100 * share, 1),
                "potentially_inconsistent": bool(share < dominant_threshold and len(counts) <= max_patterns),
            }
        )
    return pd.DataFrame(rows)


def mixed_type_report(df: pd.DataFrame) -> pd.DataFrame:
    """Columns that hold both number-like and non-number-like values."""
    rows = []
    for col in df.columns:
        present = df[col][~is_missing(df[col])]
        if present.empty:
            continue
        ok = (parse_numeric(present)["status"] == "ok").to_numpy()
        numeric, other = int(ok.sum()), int((~ok).sum())
        rows.append(
            {
                "column": col,
                "numeric_like": numeric,
                "non_numeric": other,
                "potentially_mixed": bool(numeric > 0 and other > 0 and min(numeric, other) / len(present) <= 0.5),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Whole-dataset profile
# --------------------------------------------------------------------------


def column_overview(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: inferred type, unique values, missing, completeness."""
    miss = missing_summary(df).set_index("column")
    types = inferred_types(df)
    rows = []
    for col in df.columns:
        present = df[col][~is_missing(df[col])]
        rows.append(
            {
                "column": col,
                "inferred_type": types[col],
                "unique_values": int(present.astype(str).nunique()),
                "missing": int(miss.loc[col, "missing"]),
                "completeness_pct": float(miss.loc[col, "completeness_pct"]),
            }
        )
    return pd.DataFrame(rows)


def profile_dataset(df: pd.DataFrame) -> dict:
    """Run every profiling check and return the results in one dictionary."""
    overview = column_overview(df)
    total_cells = df.shape[0] * df.shape[1]
    missing_cells = int(overview["missing"].sum()) if not overview.empty else 0
    return {
        "records": int(len(df)),
        "attributes": int(df.shape[1]),
        "missing_cells": missing_cells,
        "missing_pct": round(100 * missing_cells / total_cells, 2) if total_cells else 0.0,
        "duplicate_rows": int(df.duplicated().sum()) if len(df) else 0,
        "columns": overview,
        "missing": missing_summary(df),
        "dtype_distribution": overview["inferred_type"].value_counts().rename_axis("type").reset_index(name="columns"),
        "numeric": numeric_summary(df),
        "formats": format_report(df),
        "mixed": mixed_type_report(df),
    }


def column_detail(series: pd.Series, top_n: int = 10) -> dict:
    """Detailed view of a single column for the column inspector."""
    present = series[~is_missing(series)]
    text = as_text(present)
    detail = {
        "inferred_type": infer_column_type(series),
        "count": int(len(series)),
        "missing": int(is_missing(series).sum()),
        "unique": int(text.nunique()),
        "top_values": text.value_counts().head(top_n).rename_axis("value").reset_index(name="count"),
        "patterns": value_signature(present).value_counts().head(top_n).rename_axis("pattern").reset_index(name="count"),
        "min_length": int(text.str.len().min()) if len(text) else 0,
        "max_length": int(text.str.len().max()) if len(text) else 0,
        "numeric": None,
    }
    values = numeric_values(series)
    if len(values) >= 1 and detail["inferred_type"] in ("integer", "float"):
        mask, bounds = outlier_mask(series)
        detail["numeric"] = {
            "min": values.min(),
            "max": values.max(),
            "mean": values.mean(),
            "median": values.median(),
            "std": values.std() if len(values) > 1 else 0.0,
            "outliers": int(mask.sum()),
            "bounds": bounds,
        }
    return detail
