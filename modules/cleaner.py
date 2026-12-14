"""Cleaning and transformation operations.

How operations work
-------------------
Every operation is a *pure function*: it receives a DataFrame and parameters,
and returns an :class:`OperationResult`. It never modifies the DataFrame you
pass in. The result contains the proposed new DataFrame plus everything needed
to preview, log and (if wanted) undo it:

* ``changes``     - every changed cell (row_id, column, original, updated)
* ``removed_ids`` - rows deleted by the operation
* ``flagged``     - cells the operation refuses to touch and wants a human to review
* ``renames``     - column renames (old -> new)

The app shows the result as a *preview*; only when the user approves does
``TransformationHistory.apply`` (in ``audit_logger.py``) adopt the new DataFrame
and write the audit-trail entries.

Principles: nothing is ever silently invented. Ambiguous or invalid values are
left as they are and flagged; imputation only happens when the user explicitly
picks an imputation strategy.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .profiler import iqr_bounds, numeric_values
from .standardiser import (
    CURRENCY_SYMBOLS,
    as_text,
    clean_text,
    format_iso,
    format_number,
    is_missing,
    make_unique,
    mask_array,
    parse_dates,
    parse_numeric,
    to_snake_case,
)
from .syntactic_validator import _dominant, _fill_signature

CHANGE_COLUMNS = ["row_id", "column", "original_value", "updated_value"]
FLAG_COLUMNS = ["row_id", "column", "value", "reason"]


@dataclass
class OperationResult:
    operation: str
    df: pd.DataFrame
    reason: str
    params: dict = field(default_factory=dict)
    changes: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=CHANGE_COLUMNS))
    removed_ids: list = field(default_factory=list)
    flagged: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=FLAG_COLUMNS))
    renames: Dict[str, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def is_noop(self) -> bool:
        return (
            self.changes.empty and not self.removed_ids and not self.renames
            and not self.info.get("dtype_change") and not self.info.get("reordered")
        )

    @property
    def affected_records(self) -> int:
        ids = set(self.changes["row_id"]) if not self.changes.empty else set()
        return len(ids | set(self.removed_ids)) or len(self.renames)


# --------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------


def _columns(df: pd.DataFrame, columns: Optional[Iterable[str]]) -> List[str]:
    cols = list(df.columns) if columns is None else list(columns)
    unknown = [c for c in cols if c not in df.columns]
    if unknown:
        raise ValueError(f"Unknown column(s): {', '.join(map(str, unknown))}")
    if not cols:
        raise ValueError("Select at least one column.")
    return cols


def _cell_changes(before: pd.Series, after: pd.Series, column: str) -> pd.DataFrame:
    """Cells whose value differs between two aligned Series (NaN == NaN)."""
    b, a = before.astype("string"), after.astype("string")
    same = mask_array(b == a) | (b.isna() & a.isna()).to_numpy(dtype=bool)
    keep = ~same
    if not keep.any():
        return pd.DataFrame(columns=CHANGE_COLUMNS)
    return pd.DataFrame(
        {
            "row_id": np.asarray(before.index)[keep],
            "column": column,
            "original_value": before.to_numpy(dtype=object)[keep],
            "updated_value": after.to_numpy(dtype=object)[keep],
        }
    )


def _flags(values: pd.Series, mask, column: str, reason) -> pd.DataFrame:
    m = mask_array(mask)
    if not m.any():
        return pd.DataFrame(columns=FLAG_COLUMNS)
    return pd.DataFrame(
        {
            "row_id": np.asarray(values.index)[m],
            "column": column,
            "value": values.to_numpy(dtype=object)[m],
            "reason": reason.to_numpy(dtype=object)[m] if isinstance(reason, pd.Series) else reason,
        }
    )


def _concat(frames: List[pd.DataFrame], columns: List[str]) -> pd.DataFrame:
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


# --------------------------------------------------------------------------
# Missing values
# --------------------------------------------------------------------------

MISSING_STRATEGIES = ["drop_rows", "mean", "median", "mode", "custom", "ffill", "bfill", "flag"]


def handle_missing(df: pd.DataFrame, columns: Optional[List[str]], strategy: str, custom_value: Optional[str] = None) -> OperationResult:
    """Treat missing values. ``flag`` leaves the data unchanged and lists the gaps for review."""
    if strategy not in MISSING_STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'.")
    cols = _columns(df, columns)
    out = df.copy()
    changes, flagged, warnings = [], [], []
    removed: list = []
    params = {"columns": cols, "strategy": strategy, "custom_value": custom_value}
    reason = f"Missing value treatment ({strategy}) on {', '.join(cols)}"

    if strategy == "drop_rows":
        any_missing = np.zeros(len(out), dtype=bool)
        for c in cols:
            any_missing |= is_missing(out[c]).to_numpy()
        removed = list(out.index[any_missing])
        out = out.loc[~any_missing]
        reason = "Row removed: missing value in " + ", ".join(cols)
    elif strategy == "custom" and (custom_value is None or str(custom_value) == ""):
        raise ValueError("Enter the custom replacement value.")
    else:
        for c in cols:
            miss = is_missing(out[c]).to_numpy()
            if not miss.any():
                continue
            before = out[c].copy()
            if strategy == "flag":
                flagged.append(_flags(before, miss, c, "Missing value left unchanged for review"))
                continue
            new = out[c].astype(object).copy()
            if strategy in ("mean", "median"):
                values = numeric_values(out[c])
                if values.empty:
                    warnings.append(f"'{c}': no numeric values, so the {strategy} cannot be computed. Column skipped.")
                    continue
                bad = int((parse_numeric(out[c])["status"] == "invalid").sum())
                if bad:
                    warnings.append(f"'{c}': {bad} non-numeric value(s) were ignored when computing the {strategy}.")
                fill = format_number(values.mean(), 2) if strategy == "mean" else format_number(values.median())
                new[miss] = fill
            elif strategy == "mode":
                counts = as_text(out[c][~miss]).value_counts()
                if counts.empty:
                    warnings.append(f"'{c}': no values to take a mode from. Column skipped.")
                    continue
                top = sorted(counts[counts == counts.iloc[0]].index)[0]  # ties -> alphabetical, so results are repeatable
                new[miss] = top
            elif strategy == "custom":
                new[miss] = custom_value
            elif strategy in ("ffill", "bfill"):
                filled = out[c].astype(object).where(~miss, np.nan)
                new = filled.ffill() if strategy == "ffill" else filled.bfill()
                if is_missing(new).sum() > 0:
                    warnings.append(f"'{c}': some gaps at the {'start' if strategy == 'ffill' else 'end'} of the data have nothing to copy from and stay empty.")
            out[c] = new
            changes.append(_cell_changes(before, out[c], c))
    return OperationResult(
        "Handle missing values", out, reason, params,
        changes=_concat(changes, CHANGE_COLUMNS), removed_ids=removed,
        flagged=_concat(flagged, FLAG_COLUMNS), warnings=warnings,
    )


# --------------------------------------------------------------------------
# Duplicates
# --------------------------------------------------------------------------


def find_duplicates(df: pd.DataFrame, subset: Optional[List[str]] = None) -> pd.DataFrame:
    """Every row that belongs to a duplicate group, ordered so group members sit together."""
    if df.empty:
        return df
    cols = _columns(df, subset) if subset else list(df.columns)
    dup = df[df.duplicated(subset=cols, keep=False)]
    return dup.sort_values(cols, kind="stable", na_position="last")


def handle_duplicates(df: pd.DataFrame, subset: Optional[List[str]] = None, keep: str = "first") -> OperationResult:
    """Remove duplicate rows (exact, or based on ``subset`` columns), keeping the first or last."""
    if keep not in ("first", "last"):
        raise ValueError("keep must be 'first' or 'last'")
    cols = _columns(df, subset) if subset else None
    dup = df.duplicated(subset=cols, keep=keep).to_numpy()
    basis = "all columns" if cols is None else ", ".join(cols)
    return OperationResult(
        "Remove duplicates", df.loc[~dup].copy(),
        f"Duplicate row (matched on {basis}); kept the {keep} occurrence",
        {"subset": cols, "keep": keep}, removed_ids=list(df.index[dup]),
    )


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------


def standardise_text(
    df: pd.DataFrame, columns: List[str], trim: bool = True, collapse_spaces: bool = True,
    case: Optional[str] = None, remove_chars: str = "",
) -> OperationResult:
    cols = _columns(df, columns)
    out, changes = df.copy(), []
    for c in cols:
        before = out[c].copy()
        out[c] = clean_text(before, trim, collapse_spaces, case, remove_chars)
        changes.append(_cell_changes(before, out[c], c))
    steps = [s for s, on in (("trim", trim), ("collapse spaces", collapse_spaces), (f"{case} case", bool(case)),
                             (f"remove characters {remove_chars!r}", bool(remove_chars))) if on]
    return OperationResult(
        "Standardise text", out, "Text standardisation: " + (", ".join(steps) or "no steps selected"),
        {"columns": cols, "trim": trim, "collapse_spaces": collapse_spaces, "case": case, "remove_chars": remove_chars},
        changes=_concat(changes, CHANGE_COLUMNS),
    )


def map_labels(df: pd.DataFrame, column: str, mapping: Dict[str, str], case_insensitive: bool = True) -> OperationResult:
    """Replace inconsistent category labels using a user-defined mapping ({"hr": "HR", ...})."""
    _columns(df, [column])
    mapping = {str(k).strip(): str(v) for k, v in mapping.items() if str(k).strip()}
    if not mapping:
        raise ValueError("Provide at least one mapping.")
    lookup = {(k.lower() if case_insensitive else k): v for k, v in mapping.items()}
    out = df.copy()
    before = out[column].copy()
    key = as_text(before).str.strip()
    key = key.str.lower() if case_insensitive else key
    mapped = key.map(lookup).astype(object)
    out[column] = before.astype(object).where(mapped.isna(), mapped)
    return OperationResult(
        "Normalise labels", out, "Category label normalised using a user-defined mapping",
        {"column": column, "mapping": mapping, "case_insensitive": case_insensitive},
        changes=_cell_changes(before, out[column], column),
    )


# --------------------------------------------------------------------------
# Dates
# --------------------------------------------------------------------------


def standardise_dates(df: pd.DataFrame, columns: List[str], order: Optional[str] = None) -> OperationResult:
    """Rewrite dates as YYYY-MM-DD. Ambiguous and invalid dates are left alone and flagged."""
    cols = _columns(df, columns)
    out, changes, flagged = df.copy(), [], []
    for c in cols:
        before = out[c].copy()
        pr = parse_dates(before, order)
        ok = (pr["status"] == "ok").to_numpy()
        new = before.astype(object).copy()
        new[ok] = format_iso(pr["parsed"]).to_numpy(dtype=object)[ok]
        out[c] = new
        changes.append(_cell_changes(before, new, c))
        flagged.append(_flags(before, pr["status"] == "ambiguous", c,
                              "Ambiguous date (day/month order unclear) - not changed. Pick a date convention to resolve."))
        flagged.append(_flags(before, pr["status"] == "invalid", c, "Not a valid date - not changed."))
    conv = {"DMY": "day first", "MDY": "month first", None: "auto-detect (ambiguous dates flagged)"}[order]
    return OperationResult(
        "Standardise dates", out, f"Converted to ISO YYYY-MM-DD; date convention: {conv}",
        {"columns": cols, "order": order},
        changes=_concat(changes, CHANGE_COLUMNS), flagged=_concat(flagged, FLAG_COLUMNS),
    )


# --------------------------------------------------------------------------
# Numbers and phones
# --------------------------------------------------------------------------


def standardise_numbers(
    df: pd.DataFrame, columns: List[str], thousands: Optional[str] = ",", decimal: str = ".",
    currency: str = CURRENCY_SYMBOLS, precision: Optional[int] = None,
) -> OperationResult:
    """Turn numeric text ("₹ 65,000") into real numbers. Invalid entries stay as text and are flagged."""
    cols = _columns(df, columns)
    out, changes, flagged = df.copy(), [], []
    for c in cols:
        before = out[c].copy()
        pn = parse_numeric(before, thousands, decimal, currency)
        ok = (pn["status"] == "ok").to_numpy()
        new = before.astype(object).copy()
        new[ok] = [format_number(v, precision) for v in pn["value"].to_numpy()[ok]]
        out[c] = new
        changes.append(_cell_changes(before, new, c))
        flagged.append(_flags(before, pn["status"] == "invalid", c, "Not a valid number - not changed."))
    prec = "unchanged precision" if precision is None else f"{precision} decimal place(s)"
    return OperationResult(
        "Standardise numbers", out, f"Numeric text converted to numbers (thousands '{thousands or ''}', decimal '{decimal}', {prec})",
        {"columns": cols, "thousands": thousands, "decimal": decimal, "precision": precision},
        changes=_concat(changes, CHANGE_COLUMNS), flagged=_concat(flagged, FLAG_COLUMNS),
    )


def standardise_phone(df: pd.DataFrame, columns: List[str], style: str = "dominant", default_country_code: Optional[str] = None) -> OperationResult:
    """Make phone numbers follow one format.

    ``style="dominant"`` rewrites numbers into the column's most common shape (e.g. ``+91 98765 43210``).
    A number lacking the country code is only completed if ``default_country_code`` is given.
    ``style="digits_only"`` keeps just the digits (and a leading ``+``).
    Numbers that cannot be reformatted reliably are left unchanged and flagged.
    """
    if style not in ("dominant", "digits_only"):
        raise ValueError("style must be 'dominant' or 'digits_only'")
    cc = re.sub(r"\D", "", default_country_code or "")
    cols = _columns(df, columns)
    out, changes, flagged = df.copy(), [], []
    for c in cols:
        before = out[c].copy()
        val = as_text(before).str.strip().str.replace(r"\s{2,}", " ", regex=True)
        digits = val.str.replace(r"\D", "", regex=True)
        valid = mask_array(val.str.fullmatch(r"\+?[\d\s\-().]+") & digits.str.len().between(7, 15))
        new = before.astype(object).copy()
        unresolved = np.zeros(len(new), dtype=bool)
        if style == "digits_only":
            lead = val.str.startswith("+").fillna(False).to_numpy(dtype=bool)
            res = np.where(lead, "+" + digits.fillna("").to_numpy(dtype=object), digits.fillna("").to_numpy(dtype=object))
            new[valid] = res[valid]
        else:
            sig = val.str.replace(r"\d", "9", regex=True)
            dom, _ = _dominant(sig[valid]) if valid.any() else (None, 0)
            if dom is not None:
                for pos in np.flatnonzero(valid):
                    d = str(digits.iloc[pos])
                    filled = _fill_signature(dom, d)
                    if filled is None and cc and not str(val.iloc[pos]).startswith("+"):
                        filled = _fill_signature(dom, cc + d)
                    if filled is None:
                        unresolved[pos] = True
                    else:
                        new.iloc[pos] = filled
        out[c] = new
        changes.append(_cell_changes(before, new, c))
        flagged.append(_flags(before, ~valid & ~is_missing(before).to_numpy(), c, "Not a valid phone number - not changed."))
        flagged.append(_flags(before, unresolved, c, "Digit count does not fit the column's phone format - not changed."))
    return OperationResult(
        "Standardise phone numbers", out, f"Phone numbers reformatted ({style.replace('_', ' ')})",
        {"columns": cols, "style": style, "default_country_code": default_country_code},
        changes=_concat(changes, CHANGE_COLUMNS), flagged=_concat(flagged, FLAG_COLUMNS),
    )


# --------------------------------------------------------------------------
# Columns
# --------------------------------------------------------------------------


def rename_columns(df: pd.DataFrame, mapping: Dict[str, str]) -> OperationResult:
    """Rename columns using an explicit ``{old: new}`` mapping."""
    mapping = {o: str(n).strip() for o, n in mapping.items() if o in df.columns and str(n).strip() and str(n).strip() != o}
    if not mapping:
        raise ValueError("No column names were changed.")
    new_names = [mapping.get(c, c) for c in df.columns]
    if len(set(new_names)) != len(new_names):
        raise ValueError("New column names must be unique.")
    out = df.copy()
    out.columns = new_names
    return OperationResult("Rename columns", out, "Column renamed", {"mapping": mapping}, renames=mapping)


def standardise_column_names(df: pd.DataFrame, snake_case: bool = True, strip_special: bool = True) -> OperationResult:
    """Clean headers: snake_case, or at least remove spaces/special characters."""
    def convert(name: str) -> str:
        if snake_case:
            return to_snake_case(name)
        name = re.sub(r"\s+", " ", str(name).strip())
        return re.sub(r"[^\w ]", "", name) if strip_special else name

    new = make_unique([convert(c) for c in df.columns])
    mapping = {o: n for o, n in zip(df.columns, new) if o != n}
    if not mapping:
        raise ValueError("Column names are already standardised.")
    out = df.copy()
    out.columns = new
    return OperationResult(
        "Standardise column names", out, "Column names converted to " + ("snake_case" if snake_case else "cleaned names"),
        {"snake_case": snake_case, "strip_special": strip_special}, renames=mapping,
    )


def reorder_columns(df: pd.DataFrame, order: List[str]) -> OperationResult:
    """Reorder columns; columns not listed are appended in their current order."""
    order = _columns(df, order)
    rest = [c for c in df.columns if c not in order]
    final = order + rest
    if final == list(df.columns):
        raise ValueError("The column order is unchanged.")
    return OperationResult(
        "Reorder columns", df[final].copy(), "Columns reordered", {"order": final},
        info={"reordered": True, "old_order": list(df.columns), "new_order": final},
    )


def convert_dtype(df: pd.DataFrame, column: str, dtype: str, invalid: str = "abort", date_order: Optional[str] = None) -> OperationResult:
    """Strictly convert a column to ``string``, ``integer``, ``float`` or ``date`` (ISO text).

    ``invalid="abort"`` leaves the column untouched if any value cannot be converted and flags those
    values; ``invalid="set_missing"`` converts the rest and blanks the unconvertible ones (logged).
    """
    _columns(df, [column])
    if dtype not in ("string", "integer", "float", "date"):
        raise ValueError("dtype must be string, integer, float or date")
    if invalid not in ("abort", "set_missing"):
        raise ValueError("invalid must be 'abort' or 'set_missing'")
    out = df.copy()
    before = out[column].copy()
    old_dtype = str(before.dtype)
    present = ~is_missing(before).to_numpy()
    params = {"column": column, "dtype": dtype, "invalid": invalid}

    if dtype == "string":
        text = as_text(before)
        out[column] = text.astype(object).where(text.notna(), np.nan)
        return OperationResult("Convert data type", out, "Converted to text", params,
                               info={"dtype_change": (column, old_dtype, "string")})

    if dtype == "date":
        pr = parse_dates(before, date_order)
        good = (pr["status"] == "ok").to_numpy()
        values = format_iso(pr["parsed"])
    else:
        pn = parse_numeric(before)
        good = (pn["status"] == "ok").to_numpy()
        values = pn["value"]
        if dtype == "integer":
            good = good & (np.nan_to_num(values.to_numpy(dtype=float)) % 1 == 0)
    bad = present & ~good
    flagged = _flags(before, bad, column, f"Cannot be converted to {dtype}.")
    if bad.any() and invalid == "abort":
        return OperationResult("Convert data type", df.copy(), f"Conversion to {dtype} aborted", params, flagged=flagged,
                               warnings=[f"'{column}': {int(bad.sum())} value(s) cannot be converted to {dtype}. "
                                         "Nothing was changed - fix them or choose 'set to missing'."])
    if dtype == "date":
        new = pd.Series(values.to_numpy(dtype=object), index=out.index, dtype=object)
    elif dtype == "integer":
        new = pd.Series(pd.array(np.where(good, values.to_numpy(dtype=float), np.nan), dtype="Int64"), index=out.index)
    else:
        new = pd.Series(np.where(good, values.to_numpy(dtype=float), np.nan), index=out.index)
    out[column] = new
    # Only cells whose *value* is lost are real changes; the rest only change representation.
    lost = pd.DataFrame({"row_id": np.asarray(before.index)[bad], "column": column,
                         "original_value": before.to_numpy(dtype=object)[bad], "updated_value": np.nan}) if bad.any() else None
    if dtype == "date":  # ISO rewriting does change the visible value
        changes = _cell_changes(before, new, column)
    else:
        changes = lost if lost is not None else pd.DataFrame(columns=CHANGE_COLUMNS)
    return OperationResult("Convert data type", out, f"Converted to {dtype}" + (f"; {int(bad.sum())} unconvertible value(s) set to missing" if bad.any() else ""),
                           params, changes=changes, flagged=flagged,
                           info={"dtype_change": (column, old_dtype, str(out[column].dtype))})


# --------------------------------------------------------------------------
# Outliers
# --------------------------------------------------------------------------

OUTLIER_ACTIONS = ("retain", "flag", "remove", "cap")


def handle_outliers(df: pd.DataFrame, columns: List[str], action: str, k: float = 1.5) -> OperationResult:
    """Detect IQR outliers and apply an action the user chose explicitly.

    There is deliberately *no default action*: removing or capping data is a decision for the user.
    """
    if action not in OUTLIER_ACTIONS:
        raise ValueError(f"action must be one of {OUTLIER_ACTIONS}")
    cols = _columns(df, columns)
    out, changes, flagged, warnings = df.copy(), [], [], []
    remove_any = np.zeros(len(df), dtype=bool)
    bounds_info = {}
    for c in cols:
        pn = parse_numeric(df[c])
        values = pn.loc[pn["status"] == "ok", "value"]
        if len(values) < 4:
            warnings.append(f"'{c}': fewer than 4 numeric values, outliers cannot be determined.")
            continue
        lower, upper, _, _ = iqr_bounds(values, k)
        bounds_info[c] = (lower, upper)
        is_out = ((pn["value"] < lower) | (pn["value"] > upper)).to_numpy()
        if not is_out.any() or action == "retain":
            continue
        before = out[c].copy()
        if action == "flag":
            flagged.append(_flags(before, is_out, c, f"Outside IQR bounds [{lower:g}, {upper:g}]"))
        elif action == "remove":
            remove_any |= is_out
        else:  # cap
            new = before.astype(object).copy()
            capped = np.clip(pn["value"].to_numpy(dtype=float), lower, upper)
            new[is_out] = [format_number(v, 6) for v in capped[is_out]]
            out[c] = new
            changes.append(_cell_changes(before, new, c))
    removed = list(df.index[remove_any]) if action == "remove" else []
    if removed:
        out = out.loc[~remove_any]
    return OperationResult(
        "Handle outliers", out, f"IQR outliers (k={k:g}): action = {action}",
        {"columns": cols, "action": action, "k": k},
        changes=_concat(changes, CHANGE_COLUMNS), removed_ids=removed, flagged=_concat(flagged, FLAG_COLUMNS),
        warnings=warnings, info={"bounds": bounds_info},
    )


def outlier_preview(df: pd.DataFrame, columns: List[str], k: float = 1.5) -> pd.DataFrame:
    """Table of detected outliers (without changing anything) for display before choosing an action."""
    rows = []
    for c in _columns(df, columns):
        pn = parse_numeric(df[c])
        values = pn.loc[pn["status"] == "ok", "value"]
        if len(values) < 4:
            continue
        lower, upper, _, _ = iqr_bounds(values, k)
        hit = values[(values < lower) | (values > upper)]
        for rid, v in hit.items():
            rows.append({"row_id": rid, "column": c, "value": v, "lower_bound": round(lower, 3), "upper_bound": round(upper, 3)})
    return pd.DataFrame(rows, columns=["row_id", "column", "value", "lower_bound", "upper_bound"])


# --------------------------------------------------------------------------
# Accepting validator suggestions
# --------------------------------------------------------------------------


def apply_suggestions(df: pd.DataFrame, errors: pd.DataFrame, categories: Optional[List[str]] = None) -> OperationResult:
    """Apply the corrections that validators proposed (only those they could determine reliably).

    Safety rules:
    * a suggestion is applied only if the cell still holds the value the error was raised for;
    * if one cell has *different* suggestions from several errors (after preferring the more complete
      one over a plain whitespace fix), it is skipped and reported;
    * only the categories the user ticked are applied.
    """
    cols = ["row_id", "column", "value", "category", "suggestion"]
    if errors is None or errors.empty:
        raise ValueError("There are no validation errors to take suggestions from.")
    sub = errors.loc[errors["suggestion"].notna(), cols]
    if categories is not None:
        sub = sub[sub["category"].isin(categories)]
    sub = sub[sub["column"].isin(df.columns) & sub["row_id"].isin(df.index)]
    if sub.empty:
        raise ValueError("No suggested corrections are available for the selected categories.")

    out, changes, warnings = df.copy(), [], []
    conflicts = 0
    for col, grp in sub.groupby("column", sort=False):
        # Every other suggestion is computed from the already-trimmed text, so it already contains the
        # whitespace fix. When a cell has both, keep the more complete one.
        has_other = set(grp.loc[grp["category"] != "Extra whitespace", "row_id"])
        grp = grp[(grp["category"] != "Extra whitespace") | ~grp["row_id"].isin(has_other)]
        distinct = grp.groupby("row_id")["suggestion"].nunique()
        conflicted = set(distinct[distinct > 1].index)
        conflicts += len(conflicted)
        grp = grp[~grp["row_id"].isin(conflicted)].drop_duplicates("row_id")
        current = out.loc[grp["row_id"], col].astype("string").to_numpy(dtype=object)
        expected = grp["value"].astype("string").to_numpy(dtype=object)
        still_there = np.array([(a == b) or (pd.isna(a) and pd.isna(b)) for a, b in zip(current, expected)], dtype=bool)
        grp = grp[still_there]
        if grp.empty:
            continue
        before = out[col].copy()
        new = before.astype(object).copy()
        new.loc[grp["row_id"].to_numpy()] = grp["suggestion"].to_numpy(dtype=object)
        out[col] = new
        changes.append(_cell_changes(before, out[col], col))
    if conflicts:
        warnings.append(f"{conflicts} cell(s) had conflicting suggestions and were skipped. "
                        "Review them manually.")
    label = ", ".join(sorted(sub["category"].unique())) if categories is None else ", ".join(categories)
    return OperationResult(
        "Apply suggested corrections", out, f"Accepted validator suggestions for: {label}",
        {"categories": categories}, changes=_concat(changes, CHANGE_COLUMNS), warnings=warnings,
    )
