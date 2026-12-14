"""Transparent data-quality scoring.

The overall score is a **weighted average of the dimensions that can be
evaluated** for the dataset. Every dimension is a simple ratio you can verify by hand:

    score = 100 x (1 - bad_items / checked_items)

=================  ======  ==============================================================
Dimension          Weight  bad_items / checked_items
=================  ======  ==============================================================
Completeness       25      empty cells / all cells
Uniqueness         15      duplicate rows (exact duplicates + unique-key violations) / rows
Validity           30      cells failing a format/type/range/allowed-value/pattern rule /
                           non-empty cells in columns that have such a rule
Consistency        15      cells with a mixed format, mixed capitalisation or a cross-column
                           rule violation / non-empty cells in the columns checked for this
Standardisation    15      cells with stray whitespace, non-ISO dates, non-standard numbers
                           or odd name capitalisation / all non-empty cells
=================  ======  ==============================================================

A dimension with nothing to check is shown as **Not applicable** and excluded
from the average (weights are re-normalised over the remaining dimensions).

Accuracy (are values *factually* correct?) cannot be measured without a trusted
reference dataset, so it is never scored.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .standardiser import is_missing
from .syntactic_validator import resolve_rules

WEIGHTS: Dict[str, int] = {"Completeness": 25, "Uniqueness": 15, "Validity": 30, "Consistency": 15, "Standardisation": 15}

VALIDITY_TYPES = {"email", "phone", "date", "integer", "numeric", "postal_code", "name"}
VALIDITY_RULE_KEYS = {"min", "max", "min_date", "max_date", "allowed_values", "pattern"}
CONSISTENCY_TYPES = {"date", "phone", "categorical"}

ACCURACY_NOTE = (
    "Accuracy (whether values are factually correct) is not scored: there is no trusted reference dataset "
    "to compare against. Validity checks only that values are well-formed and plausible under your rules."
)


@dataclass
class QualityResult:
    overall: Optional[float]
    dimensions: pd.DataFrame  # dimension, weight, score, status, bad, checked, calculation

    def score_of(self, dimension: str) -> Optional[float]:
        row = self.dimensions.loc[self.dimensions["dimension"] == dimension, "score"]
        return None if row.empty or pd.isna(row.iloc[0]) else float(row.iloc[0])


def _distinct_cells(errors: pd.DataFrame, dimension: str, columns: Optional[set] = None) -> int:
    if errors.empty:
        return 0
    sub = errors[errors["dimension"] == dimension]
    if columns is not None:
        sub = sub[sub["column"].isin(columns)]
    return int(len(sub[["row_id", "column"]].drop_duplicates()))


def _non_empty(df: pd.DataFrame, columns) -> int:
    return int(sum((~is_missing(df[c])).sum() for c in columns if c in df.columns))


def compute_quality(df: pd.DataFrame, errors: pd.DataFrame, config: Optional[dict] = None, rules: Optional[dict] = None) -> QualityResult:
    """Score ``df`` given the validation ``errors`` found in it."""
    rules = rules if rules is not None else resolve_rules(df, config)
    n_rows, n_cols = df.shape
    rows = []

    def add(name: str, bad: int, checked: int, what_bad: str, what_checked: str) -> None:
        if checked <= 0:
            rows.append({"dimension": name, "weight": WEIGHTS[name], "score": np.nan, "status": "Not applicable",
                         "bad": 0, "checked": 0, "calculation": f"Nothing to check for {name.lower()}."})
            return
        bad = min(bad, checked)
        score = round(100 * (1 - bad / checked), 2)
        rows.append({"dimension": name, "weight": WEIGHTS[name], "score": score, "status": "Evaluated", "bad": bad,
                     "checked": checked,
                     "calculation": f"100 x (1 - {bad:,} {what_bad} / {checked:,} {what_checked}) = {score:.2f}"})

    # Completeness
    total_cells = n_rows * n_cols
    missing = int(sum(is_missing(df[c]).sum() for c in df.columns)) if total_cells else 0
    add("Completeness", missing, total_cells, "empty cells", "cells")

    # Uniqueness
    dup_ids = set(df.index[df.duplicated()]) if n_rows else set()
    if not errors.empty:
        dup_ids |= set(errors.loc[errors["category"] == "Duplicate value", "row_id"])
    add("Uniqueness", len(dup_ids), n_rows, "duplicate rows", "rows")

    # Validity
    v_cols = {c for c, r in rules.items() if r.get("type") in VALIDITY_TYPES or VALIDITY_RULE_KEYS & set(r)}
    add("Validity", _distinct_cells(errors, "Validity", v_cols), _non_empty(df, v_cols),
        "invalid cells", "cells in rule-checked columns")

    # Consistency
    c_cols = {c for c, r in rules.items() if r.get("type") in CONSISTENCY_TYPES}
    for rr in (config or {}).get("cross_rules", []):
        c_cols.update(x for x in [rr.get("left"), rr.get("right"), rr.get("target")] + list(rr.get("operands", [])) if x)
    c_cols &= set(df.columns)
    add("Consistency", _distinct_cells(errors, "Consistency", c_cols), _non_empty(df, c_cols),
        "inconsistent cells", "cells in consistency-checked columns")

    # Standardisation
    add("Standardisation", _distinct_cells(errors, "Standardisation"), _non_empty(df, df.columns),
        "non-standard cells", "non-empty cells")

    dims = pd.DataFrame(rows)
    ok = dims["status"] == "Evaluated"
    overall = None
    if ok.any():
        overall = round(float((dims.loc[ok, "score"] * dims.loc[ok, "weight"]).sum() / dims.loc[ok, "weight"].sum()), 2)
    return QualityResult(overall, dims)


# --------------------------------------------------------------------------
# Resolved vs unresolved errors
# --------------------------------------------------------------------------


def _keys(errors: pd.DataFrame, column_map: Optional[Dict[str, str]] = None) -> pd.Series:
    cols = errors["column"].map(lambda c: (column_map or {}).get(c, c))
    return errors["row_id"].astype(str) + "|" + cols.astype(str) + "|" + errors["category"].astype(str)


def compare_errors(
    original_errors: pd.DataFrame,
    current_errors: pd.DataFrame,
    current_index: pd.Index,
    current_to_original: Optional[Dict[str, str]] = None,
) -> dict:
    """Classify each original error as resolved or unresolved after the transformations.

    An error is *resolved* when the same (row, column, category) no longer occurs, and
    *resolved (row removed)* when its row was deleted. Errors that exist now but not originally
    are returned as ``new`` (a transformation can introduce problems, e.g. through imputation).
    """
    if original_errors.empty:
        status = original_errors.assign(status=pd.Series(dtype=object))
        cur_keys: set = set()
    else:
        cur_keys = set(_keys(current_errors, current_to_original)) if not current_errors.empty else set()
        removed = ~original_errors["row_id"].isin(current_index)
        still = _keys(original_errors).isin(cur_keys)
        status_values = np.where(removed, "Resolved (row removed)", np.where(still, "Unresolved", "Resolved"))
        status = original_errors.assign(status=status_values)

    if current_errors.empty:
        new = current_errors.assign(status=pd.Series(dtype=object))
    else:
        orig_keys = set(_keys(original_errors)) if not original_errors.empty else set()
        new = current_errors[~_keys(current_errors, current_to_original).isin(orig_keys)].assign(status="New")

    counts = status["status"].value_counts() if not status.empty else pd.Series(dtype=int)
    resolved = int(counts.get("Resolved", 0) + counts.get("Resolved (row removed)", 0))
    return {
        "status": status,
        "new": new,
        "total_original": int(len(original_errors)),
        "resolved": resolved,
        "resolved_by_row_removal": int(counts.get("Resolved (row removed)", 0)),
        "unresolved": int(counts.get("Unresolved", 0)),
        "new_count": int(len(new)),
    }
