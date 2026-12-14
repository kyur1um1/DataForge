"""Syntactic validation: is each value *written* correctly?

Syntactic rules look at one value at a time and ask whether it has the right
structure for its column type: a well-formed email, a real calendar date, a
number, no stray spaces, and so on. Whether a value makes *business* sense
(age -5, joining before birth) is the job of ``semantic_validator.py``.

Every check is vectorised (whole columns at once) and appends rows to an
"errors" table with a fixed set of columns (``ERROR_COLUMNS``).

Each error also carries a ``dimension`` (Validity, Consistency, Standardisation,
Completeness) which the quality score uses; see ``quality_score.py``.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .profiler import infer_column_type
from .standardiser import (
    ISO_LABEL,
    as_text,
    format_iso,
    is_missing,
    mask_array,
    parse_dates,
    parse_numeric,
    smart_title,
)

ERROR_COLUMNS = [
    "row_id",
    "row_number",
    "column",
    "value",
    "category",
    "description",
    "severity",
    "suggestion",
    "dimension",
    "source",
]
SEVERITIES = ("High", "Medium", "Low")
COLUMN_TYPES = ["text", "name", "email", "phone", "date", "integer", "numeric", "postal_code", "categorical", "id"]

# Control characters, zero-width characters, BOM and the Unicode replacement character.
CONTROL_CHARS = r"[\x00-\x08\x0b-\x1f\x7f​-‍﻿�]"

EMAIL_RE = (
    r"[A-Za-z0-9._%+'\-]+@[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?)*\.[A-Za-z]{2,}"
)
POSTAL_PATTERNS = {
    "IN": r"[1-9]\d{5}",
    "US": r"\d{5}(?:-\d{4})?",
    "UK": r"[A-Za-z]{1,2}\d[A-Za-z\d]?\s?\d[A-Za-z]{2}",
    "CA": r"[A-Za-z]\d[A-Za-z][ -]?\d[A-Za-z]\d",
    "generic": r"[A-Za-z0-9][A-Za-z0-9 \-]{2,9}",
}


# --------------------------------------------------------------------------
# Building the error table
# --------------------------------------------------------------------------


def empty_errors() -> pd.DataFrame:
    return pd.DataFrame(columns=ERROR_COLUMNS)


def build_errors(
    values: pd.Series,
    mask,
    column: str,
    category: str,
    description,
    severity: str,
    dimension: str,
    suggestion: Optional[pd.Series] = None,
    source: str = "syntactic",
) -> pd.DataFrame:
    """Turn a boolean mask over ``values`` into rows of the error table.

    ``description`` and ``suggestion`` may be a single value or a Series aligned with ``values``.
    """
    m = mask_array(mask)
    if not m.any():
        return empty_errors()
    idx = values.index[m]
    desc = description.to_numpy(dtype=object)[m] if isinstance(description, pd.Series) else description
    sug = suggestion.to_numpy(dtype=object)[m] if suggestion is not None else np.nan
    row_ids = np.asarray(idx)
    try:
        row_numbers = row_ids.astype(int) + 2  # +1 for 0-based, +1 for the header row
    except (TypeError, ValueError):
        row_numbers = np.arange(len(row_ids)) + 2
    return pd.DataFrame(
        {
            "row_id": row_ids,
            "row_number": row_numbers,
            "column": column,
            "value": values.to_numpy(dtype=object)[m],
            "category": category,
            "description": desc,
            "severity": severity,
            "suggestion": sug,
            "dimension": dimension,
            "source": source,
        },
        columns=ERROR_COLUMNS,
    )


def combine_errors(frames: List[pd.DataFrame]) -> pd.DataFrame:
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return empty_errors()
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["row_id", "column", "category"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------
# Column type suggestion
# --------------------------------------------------------------------------

# (type, regex on the lower-cased column name). The first matching hint wins.
_NAME_HINTS = [
    ("email", r"e[-_ ]?mail"),
    ("phone", r"phone|mobile|contact[_ ]?(no|num)|\btel\b|\bcell\b"),
    ("postal_code", r"\bzip|postal|pin[_ ]?code|post[_ ]?code"),
    ("date", r"date|\bdob\b|birth|joined|joining|created|updated|(^|[_ ])(start|end)($|[_ ])"),
    ("name", r"(^|[_ ])name$|full[_ ]?name|first[_ ]?name|last[_ ]?name|surname"),
    ("id", r"(^|[_ ])id$|identifier|(^|[_ ])code$"),
    ("integer", r"\bage\b|quantity|\bqty\b|\bcount\b|(^|[_ ])year$"),
    ("numeric", r"salary|price|amount|total|revenue|cost|score|marks|percent|\brate\b|balance|wage"),
    ("categorical", r"department|\bdept\b|status|category|\btype\b|gender|\bcity\b|\bstate\b|country|grade|\brole\b"),
]


def suggest_column_types(df: pd.DataFrame, sample_size: int = 500) -> Dict[str, dict]:
    """Suggest a type for each column from its *name* and a sample of its *values*.

    The name gives a hint; the values must confirm it (e.g. a column called
    "Phone" is only treated as a phone column if its values contain digits).
    Returns ``{column: {"type": ..., "reason": ...}}`` - the user can override any of them.
    """
    out: Dict[str, dict] = {}
    for col in df.columns:
        present = df[col][~is_missing(df[col])]
        sample = present.head(sample_size)
        name = str(col).lower().strip()
        hint = next((t for t, rx in _NAME_HINTS if re.search(rx, name)), None)

        if sample.empty:
            out[col] = {"type": "text", "reason": "column is empty"}
            continue

        text = as_text(sample).str.strip()
        share_at = float(text.str.contains("@", regex=False).mean())
        share_digits = float((text.str.count(r"\d") >= 7).mean())
        num_ok = (parse_numeric(sample)["status"] == "ok").to_numpy()
        num_share = float(num_ok.mean())
        date_share = float(parse_dates(sample)["status"].isin(["ok", "ambiguous"]).mean())
        uniq_ratio = text.nunique() / max(len(text), 1)

        chosen, reason = None, ""
        if hint == "email" and share_at >= 0.5:
            chosen, reason = "email", "name says email; most values contain '@'"
        elif hint == "phone" and share_digits >= 0.5:
            chosen, reason = "phone", "name says phone; most values contain 7+ digits"
        elif hint == "date" and date_share >= 0.5:
            chosen, reason = "date", "name says date; most values parse as dates"
        elif hint in ("integer", "numeric") and num_share >= 0.5:
            all_int = bool((parse_numeric(sample).loc[num_ok, "value"] % 1 == 0).all())
            chosen = "integer" if (hint == "integer" and all_int) else "numeric"
            reason = f"name suggests a number; {num_share:.0%} of values are numeric"
        elif hint == "postal_code":
            chosen, reason = "postal_code", "name says postal code"
        elif hint == "name":
            chosen, reason = "name", "name says a person name"
        elif hint == "id":
            chosen, reason = "id", "name says identifier"
        elif hint == "categorical" and (text.nunique() <= 50 or uniq_ratio <= 0.5):
            chosen, reason = "categorical", "name suggests a category with few distinct values"

        if chosen is None:  # fall back to the values alone
            inferred = infer_column_type(sample)
            if share_at >= 0.5:
                chosen, reason = "email", "most values contain '@'"
            elif inferred == "integer":
                chosen, reason = "integer", "all sampled values are whole numbers"
            elif inferred == "float":
                chosen, reason = "numeric", "sampled values are numbers"
            elif inferred == "date":
                chosen, reason = "date", "most values parse as dates"
            elif len(text) >= 20 and text.nunique() <= 20 and uniq_ratio <= 0.2:
                chosen, reason = "categorical", "few distinct values repeated often"
            else:
                chosen, reason = "text", "no stronger pattern found"
        out[col] = {"type": chosen, "reason": reason}
    return out


def resolve_rules(df: pd.DataFrame, config: Optional[dict] = None, suggestions: Optional[Dict[str, dict]] = None) -> Dict[str, dict]:
    """Merge the user's schema with suggested types: user choices always win."""
    configured = (config or {}).get("columns", {})
    suggestions = suggestions if suggestions is not None else suggest_column_types(df)
    resolved: Dict[str, dict] = {}
    for col in df.columns:
        rule = dict(configured.get(col, {}))
        if rule.get("type") in COLUMN_TYPES:
            rule["_type_source"] = "user"
        else:
            rule["type"] = suggestions.get(col, {}).get("type", "text")
            rule["_type_source"] = "suggested"
        resolved[col] = rule
    return resolved


# --------------------------------------------------------------------------
# Checks for a single column
# --------------------------------------------------------------------------


def _fill_signature(signature: str, digits: str) -> Optional[str]:
    """Pour ``digits`` into a phone shape such as ``"+99 99999 99999"``."""
    if signature.count("9") != len(digits):
        return None
    it = iter(digits)
    return "".join(next(it) if ch == "9" else ch for ch in signature)


def _dominant(values: pd.Series):
    counts = values.value_counts()
    return (counts.index[0], counts.iloc[0] / counts.sum()) if len(counts) else (None, 0.0)


def check_column(series: pd.Series, column: str, rule: dict, date_order: Optional[str] = None) -> List[pd.DataFrame]:
    """Run every syntactic check that applies to one column. Returns a list of error tables."""
    out: List[pd.DataFrame] = []
    ctype = rule.get("type", "text")
    date_order = rule.get("date_order") or date_order
    text = as_text(series)
    present = ~is_missing(series)

    # -- Completeness -------------------------------------------------------
    if rule.get("required"):
        out.append(
            build_errors(series, ~present, column, "Missing mandatory value", "This field is required but empty.",
                         rule.get("severity", "High"), "Completeness")
        )

    # -- Whitespace (all types) -----------------------------------------------
    collapsed = text.str.strip().str.replace(r"\s{2,}", " ", regex=True)
    has_ws_issue = present & (text != collapsed)
    out.append(
        build_errors(series, has_ws_issue, column, "Extra whitespace",
                     "Leading, trailing or repeated spaces.", "Low", "Standardisation",
                     suggestion=collapsed.astype(object))
    )
    val = collapsed  # later checks look at the trimmed value so one problem is not reported twice

    # -- Stray control / invisible characters (text-like types) ----------------
    if ctype not in ("integer", "numeric", "date"):
        ctrl = present & val.str.contains(CONTROL_CHARS, regex=True)
        out.append(
            build_errors(series, ctrl, column, "Invalid characters",
                         "Contains control, zero-width or replacement characters.", "Medium", "Validity",
                         suggestion=val.str.replace(CONTROL_CHARS, "", regex=True).astype(object))
        )

    # -- Type-specific checks ---------------------------------------------------
    if ctype == "email":
        ok = (
            val.str.fullmatch(EMAIL_RE)
            & ~val.str.contains(r"\.\.|^\.|\.@", regex=True)
            & (val.str.len() <= 254)
        )
        out.append(build_errors(series, present & ~ok, column, "Invalid email format",
                                "Expected the form name@domain.tld.", "High", "Validity"))

    elif ctype == "phone":
        digits = val.str.replace(r"\D", "", regex=True)
        valid = val.str.fullmatch(r"\+?[\d\s\-().]+") & digits.str.len().between(7, 15)
        out.append(build_errors(series, present & ~valid, column, "Invalid phone number",
                                "Phone numbers need 7-15 digits and may only contain digits, spaces, + - ( ) and '.'.",
                                "Medium", "Validity"))
        valid_present = present & valid
        vp = mask_array(valid_present)
        if vp.sum() >= 2:
            sig = val.str.replace(r"\d", "9", regex=True)
            dom, share = _dominant(sig[vp])
            if dom is not None and share >= 0.5:
                flagged = vp & mask_array(sig != dom)
                sugg = pd.Series(np.nan, index=series.index, dtype=object)
                for pos in np.flatnonzero(flagged):
                    sugg.iloc[pos] = _fill_signature(dom, re.sub(r"\D", "", str(val.iloc[pos])))
                out.append(build_errors(series, flagged, column, "Inconsistent phone format",
                                        f"Format differs from the most common pattern ({dom.replace('9', '#')}).",
                                        "Low", "Consistency", suggestion=sugg))

    elif ctype == "date":
        pr = parse_dates(val, date_order)
        status, fmt = pr["status"], pr["fmt"]
        out.append(build_errors(series, present & (status == "invalid"), column, "Invalid date",
                                "Not a valid calendar date in a recognised format (supported years: 1678-2261).", "High", "Validity"))
        out.append(build_errors(series, present & (status == "ambiguous"), column, "Ambiguous date",
                                "Could be day/month or month/day; not guessed. Choose a date convention to resolve it.",
                                "Medium", "Validity"))
        ok = (status == "ok").to_numpy()
        iso = format_iso(pr["parsed"])
        need_change = ok & mask_array(val.astype(object) != iso)
        dom, _ = _dominant(fmt[ok]) if ok.any() else (None, 0.0)
        inconsistent = need_change & mask_array(fmt != dom)
        non_iso = need_change & ~inconsistent
        out.append(build_errors(series, inconsistent, column, "Inconsistent date format",
                                ("Written as " + fmt + f", but most values use {dom}; standard is {ISO_LABEL}."),
                                "Medium", "Consistency", suggestion=iso))
        out.append(build_errors(series, non_iso, column, "Non-ISO date format",
                                f"Not in the standard {ISO_LABEL} format.", "Low", "Standardisation", suggestion=iso))

    elif ctype in ("integer", "numeric"):
        pn = parse_numeric(val, rule.get("thousands_separator", ","), rule.get("decimal_separator", "."))
        out.append(build_errors(series, present & (pn["status"] == "invalid"), column, "Non-numeric value",
                                "Not a valid number.", "High", "Validity"))
        ok = (pn["status"] == "ok").to_numpy()
        plain_form = mask_array(val.str.fullmatch(r"[+-]?\d+(\.\d+)?"))
        out.append(build_errors(series, ok & ~plain_form, column, "Non-standard number format",
                                "Contains currency symbols, separators or brackets.", "Low", "Standardisation",
                                suggestion=pn["plain"]))
        if ctype == "integer":
            frac = ok & (np.nan_to_num(pn["value"].to_numpy(dtype=float)) % 1 != 0)
            out.append(build_errors(series, frac, column, "Unexpected data type",
                                    "Expected a whole number but found a decimal.", "Medium", "Validity"))

    elif ctype == "postal_code":
        pat = POSTAL_PATTERNS.get(rule.get("postal_country", "generic"), POSTAL_PATTERNS["generic"])
        out.append(build_errors(series, present & ~val.str.fullmatch(pat), column, "Invalid postal code",
                                f"Does not match the {rule.get('postal_country', 'generic')} postal code format.",
                                "Medium", "Validity"))

    elif ctype == "name":
        # control characters were already reported above, so judge the remaining characters only
        bad_chars = present & val.str.replace(CONTROL_CHARS, "", regex=True).str.contains(r"[\d_]|[^\w\s.'’\-]", regex=True)
        out.append(build_errors(series, bad_chars, column, "Invalid characters",
                                "Names should contain letters, spaces and . ' - only.", "Medium", "Validity"))
        has_letters = mask_array(val.str.contains(r"[^\W\d_]", regex=True))
        usable = mask_array(present) & has_letters
        if usable.sum() >= 2:
            style = pd.Series(np.where(val.str.isupper().fillna(False).to_numpy(dtype=bool), "upper",
                                       np.where(val.str.islower().fillna(False).to_numpy(dtype=bool), "lower", "proper")),
                              index=series.index)
            dom, _ = _dominant(style[usable])
            conv = {"upper": val.str.upper(), "lower": val.str.lower(), "proper": smart_title(val)}[dom]
            flagged = usable & (style != dom).to_numpy() & mask_array(conv != val)  # skip no-op "fixes" like R2D2
            out.append(build_errors(series, flagged, column, "Inconsistent capitalisation",
                                    f"Capitalisation differs from the column's usual style ({dom} case).",
                                    "Low", "Standardisation", suggestion=conv.astype(object)))

    elif ctype == "categorical":
        pv = mask_array(present)
        if pv.sum() >= 2:
            key = val.str.lower()
            counts = (pd.DataFrame({"key": key[pv], "val": val[pv]})
                      .groupby(["key", "val"]).size().reset_index(name="n")
                      .sort_values(["key", "n", "val"], ascending=[True, False, True]))
            canon = counts.drop_duplicates("key").set_index("key")["val"].to_dict()
            for allowed in rule.get("allowed_values") or []:  # approved spelling beats "most common"
                if str(allowed).strip().lower() in canon:
                    canon[str(allowed).strip().lower()] = str(allowed).strip()
            variants = counts.groupby("key")["val"].nunique()
            canon_s = key.map(canon)
            multi = key.map(variants).fillna(1).gt(1).to_numpy(dtype=bool)
            flagged = pv & multi & mask_array(val != canon_s)
            out.append(build_errors(series, flagged, column, "Inconsistent capitalisation",
                                    "Same label written with different capitalisation.", "Low", "Consistency",
                                    suggestion=canon_s.astype(object)))

    # -- Custom regular expression (any type) ------------------------------------
    pattern = rule.get("pattern")
    if pattern:
        flags = re.IGNORECASE if rule.get("pattern_ignore_case") else 0
        try:
            re.compile(pattern, flags)
        except re.error as exc:
            raise ValueError(f"Invalid regular expression for column '{column}': {exc}") from exc
        bad = mask_array(present & ~val.str.fullmatch(pattern, flags=flags))
        sugg = pd.Series(np.nan, index=series.index, dtype=object)
        transforms = (
            lambda s: s.str.upper(),
            lambda s: s.str.lower(),
            lambda s: s.str.replace(r"\s+", "", regex=True),
            lambda s: s.str.replace(r"\s+", "", regex=True).str.upper(),
        )
        for fn in transforms:  # only suggest a fix if a simple transformation makes it match
            cand = fn(val)
            fits = bad & mask_array(cand.str.fullmatch(pattern, flags=flags)) & sugg.isna().to_numpy()
            pos = np.flatnonzero(fits)
            if pos.size:
                sugg.iloc[pos] = cand.iloc[pos].to_numpy(dtype=object)
        out.append(build_errors(series, bad, column, "Pattern mismatch",
                                rule.get("pattern_description") or f"Does not match the required pattern {pattern}.",
                                rule.get("severity", "Medium"), "Validity", suggestion=sugg))
    return out


def validate_syntactic(
    df: pd.DataFrame,
    config: Optional[dict] = None,
    date_order: Optional[str] = None,
    suggestions: Optional[Dict[str, dict]] = None,
) -> pd.DataFrame:
    """Run syntactic checks on every column and return one combined error table."""
    rules = resolve_rules(df, config, suggestions)
    frames: List[pd.DataFrame] = []
    for col in df.columns:
        frames.extend(check_column(df[col], col, rules[col], date_order))
    return combine_errors(frames)
