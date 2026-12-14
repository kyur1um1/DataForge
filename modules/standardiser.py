"""Value-level parsing and standardisation helpers.

Everything here is a *pure function*: a pandas Series goes in, a Series (or a
small DataFrame describing the result) comes out. Nothing is modified in place.

Design decision
---------------
Datasets are loaded as text (see ``ingestion.py``) so that the original
representation of every value ("007", "05/06/2020", "1,200") is preserved.
These helpers are what turn that text into dates and numbers, and they report
*why* a value could not be converted instead of silently guessing.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

CURRENCY_SYMBOLS = "₹$€£¥"

# --------------------------------------------------------------------------
# Small shared helpers
# --------------------------------------------------------------------------


def as_text(series: pd.Series) -> pd.Series:
    """Return the series as pandas ``string`` dtype (missing values stay NA)."""
    return series.astype("string")


def mask_array(mask) -> np.ndarray:
    """Convert any boolean-like Series (may contain NA) to a plain numpy bool array."""
    return np.asarray(pd.Series(mask).fillna(False), dtype=bool)


def is_missing(series: pd.Series) -> pd.Series:
    """True where a value is NaN/None or only whitespace. Returns a numpy-backed bool Series."""
    text = as_text(series)
    blank = text.isna() | (text.str.strip().fillna("") == "")
    return pd.Series(mask_array(blank), index=series.index)


# --------------------------------------------------------------------------
# Date parsing
# --------------------------------------------------------------------------

# Year-first dates: 2024-03-15, 2024/3/5, 2024.03.15 (optionally followed by a time).
_ISO_RE = (
    r"^(\d{4})([-/.])(\d{1,2})\2(\d{1,2})"
    r"(?:[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?(?:\s?(?:Z|[+-]\d{2}:?\d{2}))?$"
)
# Day/month/year or month/day/year with a 4-digit year: 15/03/2024, 03-15-2024.
_NUM_RE = r"^(\d{1,2})([-/.])(\d{1,2})\2(\d{4})$"

# Dates with month names. (strptime format, human-readable label)
_NAMED_FORMATS = [
    ("%d %b %Y", "DD Mon YYYY"),
    ("%d %B %Y", "DD Month YYYY"),
    ("%b %d, %Y", "Mon DD, YYYY"),
    ("%B %d, %Y", "Month DD, YYYY"),
    ("%b %d %Y", "Mon DD YYYY"),
    ("%B %d %Y", "Month DD YYYY"),
    ("%d-%b-%Y", "DD-Mon-YYYY"),
    ("%d-%B-%Y", "DD-Month-YYYY"),
]

ISO_LABEL = "YYYY-MM-DD"


def _assemble_dates(year, month, day) -> np.ndarray:
    """Build datetime64[ns] values from numeric parts; impossible dates become NaT."""
    year = np.asarray(year, dtype=float)
    # pandas stores timestamps as nanoseconds, which only covers 1678-2261. Years outside that range
    # (typos like 2999 or 9999) are treated as invalid instead of crashing the whole column.
    year = np.where((year >= 1678) & (year <= 2261), year, np.nan)
    frame = pd.DataFrame(
        {
            "year": year,
            "month": np.asarray(month, dtype=float),
            "day": np.asarray(day, dtype=float),
        }
    )
    out = pd.to_datetime(frame, errors="coerce")
    return out.to_numpy(dtype="datetime64[ns]")


def _numeric_date_parts(text: pd.Series) -> dict:
    """Extract the parts of ``DD/MM/YYYY``-like dates and test which readings are possible."""
    ext = text.str.extract(_NUM_RE)
    a = pd.to_numeric(ext[0], errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(ext[2], errors="coerce").to_numpy(dtype=float)
    year = pd.to_numeric(ext[3], errors="coerce").to_numpy(dtype=float)
    sep = ext[1].fillna("").to_numpy(dtype=object)
    matched = ext[0].notna().to_numpy()
    with np.errstate(invalid="ignore"):
        dmy_ok = (a >= 1) & (a <= 31) & (b >= 1) & (b <= 12)
        mdy_ok = (a >= 1) & (a <= 12) & (b >= 1) & (b <= 31)
    return {"a": a, "b": b, "year": year, "sep": sep, "matched": matched, "dmy_ok": dmy_ok, "mdy_ok": mdy_ok}


def date_order_evidence(series: pd.Series) -> Dict[str, int]:
    """Count how many ``xx/xx/YYYY`` dates can only be day-first, only month-first, or either.

    Used to *suggest* a date convention to the user. It never decides for them.
    """
    text = as_text(series).str.strip()
    p = _numeric_date_parts(text)
    m = p["matched"]
    return {
        "day_first_only": int((m & p["dmy_ok"] & ~p["mdy_ok"]).sum()),
        "month_first_only": int((m & p["mdy_ok"] & ~p["dmy_ok"]).sum()),
        "ambiguous": int((m & p["dmy_ok"] & p["mdy_ok"] & (p["a"] != p["b"])).sum()),
    }


def parse_dates(series: pd.Series, order: Optional[str] = None) -> pd.DataFrame:
    """Parse a text column into dates, without guessing ambiguous values.

    Parameters
    ----------
    series : the column to parse.
    order  : ``None`` (auto), ``"DMY"`` (day first) or ``"MDY"`` (month first).

    Returns
    -------
    DataFrame (same index as ``series``) with:
      * ``parsed`` - datetime64 value, NaT when not parseable
      * ``status`` - ``ok`` | ``ambiguous`` | ``invalid`` | ``missing``
      * ``fmt``    - label of the detected format, e.g. ``DD/MM/YYYY``

    A date like ``03/04/2024`` is *ambiguous* (3 April or March 4?). With
    ``order=None`` it is reported as ambiguous and left unparsed. If the user
    states the convention (``order``), it is parsed accordingly.
    """
    if order not in (None, "DMY", "MDY"):
        raise ValueError("order must be None, 'DMY' or 'MDY'")

    text = as_text(series).str.strip()
    n = len(text)
    blank = mask_array(text.isna() | (text.fillna("") == ""))

    parsed = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    status = np.array(["invalid"] * n, dtype=object)
    fmt = np.array([""] * n, dtype=object)
    status[blank] = "missing"

    # 1) Year-first dates (unambiguous).
    ext = text.str.extract(_ISO_RE)
    iso_matched = ext[0].notna().to_numpy()
    if iso_matched.any():
        dt = _assemble_dates(
            pd.to_numeric(ext[0], errors="coerce"),
            pd.to_numeric(ext[2], errors="coerce"),
            pd.to_numeric(ext[3], errors="coerce"),
        )
        ok = iso_matched & ~np.isnat(dt)
        parsed[ok] = dt[ok]
        status[ok] = "ok"
        sep = ext[1].fillna("").to_numpy(dtype=object)
        labels = np.array([f"YYYY{s}MM{s}DD" for s in sep], dtype=object)
        fmt[iso_matched] = labels[iso_matched]

    # 2) Numeric day/month/year dates.
    p = _numeric_date_parts(text)
    num_matched = p["matched"] & ~iso_matched
    if num_matched.any():
        a, b, dmy_ok, mdy_ok = p["a"], p["b"], p["dmy_ok"], p["mdy_ok"]
        if order == "DMY":
            use_dmy, use_mdy = dmy_ok.copy(), np.zeros(n, dtype=bool)
        elif order == "MDY":
            use_dmy, use_mdy = np.zeros(n, dtype=bool), mdy_ok.copy()
        else:
            same = a == b  # 05/05/2024 reads the same either way
            use_dmy = (dmy_ok & ~mdy_ok) | (dmy_ok & mdy_ok & same)
            use_mdy = mdy_ok & ~dmy_ok
        use_dmy &= num_matched
        use_mdy &= num_matched
        day = np.where(use_dmy, a, np.where(use_mdy, b, np.nan))
        month = np.where(use_dmy, b, np.where(use_mdy, a, np.nan))
        dt = _assemble_dates(p["year"], month, day)
        ok = (use_dmy | use_mdy) & ~np.isnat(dt)
        parsed[ok] = dt[ok]
        status[ok] = "ok"
        sep = p["sep"]
        lab_dmy = np.array([f"DD{s}MM{s}YYYY" for s in sep], dtype=object)
        lab_mdy = np.array([f"MM{s}DD{s}YYYY" for s in sep], dtype=object)
        lab_amb = np.array([f"??{s}??{s}YYYY" for s in sep], dtype=object)
        fmt[use_dmy] = lab_dmy[use_dmy]
        fmt[use_mdy] = lab_mdy[use_mdy]
        if order is None:
            ambiguous = num_matched & dmy_ok & mdy_ok & ~(a == b)
            status[ambiguous] = "ambiguous"
            fmt[ambiguous] = lab_amb[ambiguous]

    # 3) Dates written with month names ("15 Mar 2024", "March 15, 2024").
    todo = ~blank & ~iso_matched & ~p["matched"]
    if todo.any():
        named = (
            text.fillna("")
            .str.replace(r"\s+", " ", regex=True)
            .str.replace(r"(?<=\d)(?:st|nd|rd|th)\b", "", regex=True, case=False)
            .str.replace(r"\bSept\b", "Sep", regex=True, case=False)
            .str.title()
        )
        for strp, label in _NAMED_FORMATS:
            pending = np.flatnonzero(todo & (status == "invalid"))
            if pending.size == 0:
                break
            dt = pd.to_datetime(named.iloc[pending], format=strp, errors="coerce").to_numpy(dtype="datetime64[ns]")
            hit = ~np.isnat(dt)
            if hit.any():
                rows = pending[hit]
                parsed[rows] = dt[hit]
                status[rows] = "ok"
                fmt[rows] = label

    return pd.DataFrame({"parsed": parsed, "status": status, "fmt": fmt}, index=text.index)


def format_iso(parsed: pd.Series) -> pd.Series:
    """Format datetimes as ``YYYY-MM-DD`` strings (NaT stays missing)."""
    out = pd.Series(parsed).dt.strftime("%Y-%m-%d")
    return out.astype(object).where(pd.Series(parsed).notna(), np.nan)


# --------------------------------------------------------------------------
# Number parsing
# --------------------------------------------------------------------------


def parse_numeric(
    series: pd.Series,
    thousands: Optional[str] = ",",
    decimal: str = ".",
    currency: str = CURRENCY_SYMBOLS,
) -> pd.DataFrame:
    """Convert text such as ``"₹ 65,000"`` or ``"1,23,456.50"`` into numbers.

    Returns a DataFrame with ``value`` (float, NaN when invalid), ``plain`` (cleaned
    text like ``"65000"``) and ``status`` (``ok`` | ``invalid`` | ``missing``).

    The parser is strict: it only accepts plain numbers after removing currency
    symbols, spaces and *correctly placed* thousands separators. Things like
    ``"12abc"``, ``"1,2,3"`` or ``"N/A"`` are reported as invalid, never coerced.
    Both western (1,234,567) and Indian (12,34,567) digit grouping are accepted.
    """
    if thousands and thousands == decimal:
        raise ValueError("thousands and decimal separators must differ")

    text = as_text(series).str.strip()
    blank = mask_array(text.isna() | (text.fillna("") == ""))
    work = text.fillna("")

    if currency:
        work = work.str.replace("[" + re.escape(currency) + "]", "", regex=True)
    work = work.str.replace(r"(?i)\b(?:INR|USD|EUR|GBP|Rs)\b\.?", "", regex=True)
    work = work.str.replace(r"\s+", "", regex=True)
    work = work.str.replace(r"^\((.*)\)$", r"-\1", regex=True)  # (500) -> -500

    dec = re.escape(decimal)
    grouping_ok = np.ones(len(work), dtype=bool)
    if thousands:
        thou = re.escape(thousands)
        has_thousands = mask_array(work.str.contains(thou, regex=True))
        pattern = rf"[+-]?(?:\d{{1,3}}(?:{thou}\d{{3}})+|\d{{1,2}}(?:{thou}\d{{2}})*{thou}\d{{3}})(?:{dec}\d+)?"
        well_grouped = mask_array(work.str.fullmatch(pattern))
        grouping_ok = ~has_thousands | well_grouped
        work = work.str.replace(thou, "", regex=True)
    if decimal != ".":
        work = work.str.replace(dec, ".", regex=True)

    strict = mask_array(work.str.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"))
    valid = ~blank & strict & grouping_ok
    value = pd.to_numeric(work.where(valid), errors="coerce").to_numpy(dtype=float)
    valid &= np.isfinite(value)

    plain = work.where(valid).str.replace(r"^\+", "", regex=True).astype(object)
    plain = plain.where(valid, np.nan)
    status = np.where(blank, "missing", np.where(valid, "ok", "invalid")).astype(object)
    return pd.DataFrame(
        {"value": np.where(valid, value, np.nan), "plain": plain.to_numpy(dtype=object), "status": status},
        index=text.index,
    )


def format_number(value: float, precision: Optional[int] = None):
    """Return an ``int`` for whole numbers, otherwise a (rounded) ``float``."""
    if precision is not None:
        value = round(float(value), precision)
        if precision == 0:
            return int(value)
    value = float(value)
    return int(value) if value.is_integer() else value


# --------------------------------------------------------------------------
# Text and column-name helpers
# --------------------------------------------------------------------------


def smart_title(series: pd.Series) -> pd.Series:
    """Title-case text but keep possessives sane ("john's" -> "John's").

    Known limitation: names like "o'brien" become "O'brien" (a rule cannot know
    where the second capital belongs).
    """
    lowered = as_text(series).str.lower()
    # letter runs not directly preceded by an apostrophe get capitalised
    out = lowered.str.replace(r"(?<!['’])[^\W\d_]+", lambda m: m.group(0).capitalize(), regex=True)
    return out.astype(object).where(lowered.notna(), np.nan)


def apply_text_case(series: pd.Series, case: Optional[str]) -> pd.Series:
    """Apply ``upper`` / ``lower`` / ``title`` (or leave unchanged for ``None``)."""
    if case is None:
        return series
    text = as_text(series)
    if case == "upper":
        out = text.str.upper()
    elif case == "lower":
        out = text.str.lower()
    elif case == "title":
        return smart_title(series)
    else:
        raise ValueError(f"Unknown case option: {case!r}")
    return out.astype(object).where(text.notna(), np.nan)


def clean_text(
    series: pd.Series,
    trim: bool = True,
    collapse_spaces: bool = True,
    case: Optional[str] = None,
    remove_chars: str = "",
) -> pd.Series:
    """Trim / collapse whitespace, remove unwanted characters, change case."""
    text = as_text(series)
    if remove_chars:
        text = text.str.replace("[" + re.escape(remove_chars) + "]", "", regex=True)
    if collapse_spaces:
        text = text.str.replace(r"\s{2,}", " ", regex=True)
    if trim:
        text = text.str.strip()
    out = text.astype(object).where(text.notna(), np.nan)
    return apply_text_case(out, case)


def to_snake_case(name: str) -> str:
    """``"Employee ID"`` -> ``"employee_id"``; ``"DateOfBirth"`` -> ``"date_of_birth"``."""
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name).strip())
    name = re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_").lower()
    if not name:
        return "column"
    return f"col_{name}" if name[0].isdigit() else name


def make_unique(names: Iterable[str]) -> List[str]:
    """Append ``_2``, ``_3`` ... to repeated names so every column name is unique."""
    seen: Dict[str, int] = {}
    out: List[str] = []
    for name in names:
        if name in seen:
            seen[name] += 1
            out.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 1
            out.append(name)
    return out
