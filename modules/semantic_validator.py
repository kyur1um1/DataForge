"""Semantic validation: do the values *make sense* for this business?

Rules come from a **schema** (a plain dict that is saved/loaded as JSON), never
from code typed by the user. Nothing here uses ``eval``/``exec``: comparison
operators are looked up in a fixed allow-list, and arithmetic is limited to
"sum", "product" and "difference" of named columns.

Schema layout
-------------
::

    {
      "name": "Employee schema",
      "columns": {
        "Age":        {"type": "integer", "required": true, "min": 18, "max": 65, "severity": "High"},
        "Department": {"type": "categorical", "allowed_values": ["HR", "IT"],
                       "value_map": {"human resources": "HR"}},
        "Joining Date": {"type": "date", "min_date": "1990-01-01", "max_date": "today"},
        "Employee ID": {"unique": true, "pattern": "EMP\\\\d{4}"}
      },
      "cross_rules": [
        {"type": "compare", "left": "Joining Date", "operator": ">=", "right": "Date of Birth",
         "offset": 18, "offset_unit": "years", "severity": "High"},
        {"type": "arithmetic", "target": "Total", "operation": "product",
         "operands": ["Quantity", "Unit Price"], "tolerance": 0.01, "tolerance_type": "absolute"}
      ]
    }

Column keys handled here: ``min``, ``max``, ``min_date``, ``max_date``, ``allowed_values``,
``case_sensitive``, ``value_map``, ``unique``.
Keys handled by the syntactic validator: ``type``, ``required``, ``pattern``,
``postal_country``, ``date_order``, separators. (``severity`` is used by both.)
"""
from __future__ import annotations

import json
import operator
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .standardiser import as_text, is_missing, mask_array, parse_dates, parse_numeric
from .syntactic_validator import (
    COLUMN_TYPES,
    SEVERITIES,
    build_errors,
    combine_errors,
    resolve_rules,
)

# Allow-list of comparison operators; user input can only *select* from this table.
OPERATORS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}
ARITHMETIC_OPERATIONS = ("sum", "product", "difference")
KNOWN_COLUMN_KEYS = {
    "type", "required", "unique", "min", "max", "min_date", "max_date", "allowed_values", "case_sensitive",
    "value_map", "pattern", "pattern_description", "pattern_ignore_case", "postal_country", "date_order",
    "thousands_separator", "decimal_separator", "severity",
}
MAX_PATTERN_LENGTH = 300  # keeps user regexes small; very large patterns are the usual ReDoS trap


class SchemaError(ValueError):
    """The schema is malformed (bad JSON, unknown operator, invalid regex, ...)."""


# --------------------------------------------------------------------------
# Schema handling
# --------------------------------------------------------------------------


def empty_schema(name: str = "Untitled schema") -> dict:
    return {"name": name, "columns": {}, "cross_rules": []}


def schema_problems(schema: dict) -> List[str]:
    """Return a list of human-readable problems (empty list = schema is valid)."""
    problems: List[str] = []
    if not isinstance(schema, dict):
        return ["Schema must be a JSON object."]
    columns = schema.get("columns", {})
    if not isinstance(columns, dict):
        return ["'columns' must be an object mapping column names to rules."]
    for col, rule in columns.items():
        if not isinstance(rule, dict):
            problems.append(f"Rule for '{col}' must be an object.")
            continue
        if "type" in rule and rule["type"] not in COLUMN_TYPES:
            problems.append(f"'{col}': unknown type '{rule['type']}'.")
        if rule.get("severity", "Medium") not in SEVERITIES:
            problems.append(f"'{col}': severity must be one of {SEVERITIES}.")
        for key in ("min", "max"):
            if key in rule and rule[key] is not None and not isinstance(rule[key], (int, float)):
                problems.append(f"'{col}': '{key}' must be a number.")
        if rule.get("pattern"):
            pat = rule["pattern"]
            if len(pat) > MAX_PATTERN_LENGTH:
                problems.append(f"'{col}': pattern longer than {MAX_PATTERN_LENGTH} characters.")
            try:
                re.compile(pat)
            except re.error as exc:
                problems.append(f"'{col}': invalid regular expression ({exc}).")
        if "allowed_values" in rule and not isinstance(rule["allowed_values"], list):
            problems.append(f"'{col}': allowed_values must be a list.")
        if "value_map" in rule and not isinstance(rule["value_map"], dict):
            problems.append(f"'{col}': value_map must be an object.")
        for key in ("min_date", "max_date"):
            if rule.get(key) and rule[key] != "today" and pd.isna(pd.to_datetime(rule[key], errors="coerce")):
                problems.append(f"'{col}': {key} must be YYYY-MM-DD or 'today'.")
        for key in rule:
            if key not in KNOWN_COLUMN_KEYS:
                problems.append(f"'{col}': unknown setting '{key}'.")
    for i, rr in enumerate(schema.get("cross_rules", []), start=1):
        label = f"Cross rule {i}"
        kind = rr.get("type")
        if rr.get("severity", "Medium") not in SEVERITIES:
            problems.append(f"{label}: severity must be one of {SEVERITIES}.")
        if kind == "compare":
            if rr.get("operator") not in OPERATORS:
                problems.append(f"{label}: operator must be one of {list(OPERATORS)}.")
            if not rr.get("left") or not rr.get("right"):
                problems.append(f"{label}: 'left' and 'right' columns are required.")
            if rr.get("offset_unit", "days") not in ("days", "years"):
                problems.append(f"{label}: offset_unit must be 'days' or 'years'.")
        elif kind == "arithmetic":
            if rr.get("operation") not in ARITHMETIC_OPERATIONS:
                problems.append(f"{label}: operation must be one of {ARITHMETIC_OPERATIONS}.")
            operands = rr.get("operands", [])
            if not rr.get("target") or len(operands) < 2:
                problems.append(f"{label}: needs a target and at least two operands.")
            if rr.get("operation") == "difference" and len(operands) != 2:
                problems.append(f"{label}: 'difference' needs exactly two operands.")
            if rr.get("tolerance_type", "absolute") not in ("absolute", "relative"):
                problems.append(f"{label}: tolerance_type must be 'absolute' or 'relative'.")
        else:
            problems.append(f"{label}: type must be 'compare' or 'arithmetic'.")
    return problems


def load_schema(text: str) -> dict:
    """Parse and validate a schema from JSON text. Raises :class:`SchemaError`."""
    try:
        schema = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SchemaError(f"Not valid JSON: {exc}") from exc
    if not isinstance(schema, dict):
        raise SchemaError("Schema must be a JSON object.")
    schema.setdefault("name", "Imported schema")
    schema.setdefault("columns", {})
    schema.setdefault("cross_rules", [])
    problems = schema_problems(schema)
    if problems:
        raise SchemaError("; ".join(problems))
    return schema


def schema_to_json(schema: dict) -> str:
    return json.dumps(schema, indent=2, ensure_ascii=False)


def schema_missing_columns(schema: dict, df: pd.DataFrame) -> List[str]:
    """Columns referenced by the schema that do not exist in the dataset."""
    names = set(schema.get("columns", {}))
    for rr in schema.get("cross_rules", []):
        names.update(rr.get(k) for k in ("left", "right", "target") if rr.get(k))
        names.update(rr.get("operands", []))
    return sorted(n for n in names if n not in df.columns)


def rename_columns_in_schema(schema: dict, mapping: Dict[str, str]) -> dict:
    """Return a copy of the schema with column names changed (used after renaming columns)."""
    new = json.loads(json.dumps(schema))
    new["columns"] = {mapping.get(c, c): r for c, r in new.get("columns", {}).items()}
    for rr in new.get("cross_rules", []):
        for key in ("left", "right", "target"):
            if rr.get(key) in mapping:
                rr[key] = mapping[rr[key]]
        if "operands" in rr:
            rr["operands"] = [mapping.get(o, o) for o in rr["operands"]]
    return new


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _bound_date(value, today: pd.Timestamp) -> Optional[pd.Timestamp]:
    if value in (None, ""):
        return None
    return today.normalize() if value == "today" else pd.Timestamp(value)


def _typed_values(series: pd.Series, rule: dict, date_order: Optional[str]):
    """Parse a column according to its type. Returns ``(kind, values)``.

    ``kind`` is ``"date"``, ``"number"`` or ``"text"``. Entries that cannot be
    parsed are NaT/NaN here; reporting those is the syntactic validator's job.
    """
    ctype = rule.get("type", "text")
    if ctype == "date":
        return "date", parse_dates(series, rule.get("date_order") or date_order)["parsed"]
    if ctype in ("integer", "numeric"):
        return "number", parse_numeric(series, rule.get("thousands_separator", ","), rule.get("decimal_separator", "."))["value"]
    return "text", as_text(series).str.strip()


def _fmt_bound(value) -> str:
    return value.strftime("%Y-%m-%d") if isinstance(value, pd.Timestamp) else f"{value:g}"


# --------------------------------------------------------------------------
# Column rules
# --------------------------------------------------------------------------


def check_column_rules(series: pd.Series, column: str, rule: dict, date_order: Optional[str], today: pd.Timestamp) -> List[pd.DataFrame]:
    out: List[pd.DataFrame] = []
    severity = rule.get("severity", "Medium")
    present = ~is_missing(series)
    kind, values = _typed_values(series, rule, date_order)

    # -- Range checks (numbers or dates) ---------------------------------------
    if kind == "number":
        lo, hi = rule.get("min"), rule.get("max")
        v = values.to_numpy(dtype=float)
        if lo is not None:
            out.append(build_errors(series, pd.Series(np.nan_to_num(v, nan=np.inf) < lo, index=series.index),
                                    column, "Value out of range", f"Below the minimum allowed value ({_fmt_bound(lo)}).",
                                    severity, "Validity", source="semantic"))
        if hi is not None:
            out.append(build_errors(series, pd.Series(np.nan_to_num(v, nan=-np.inf) > hi, index=series.index),
                                    column, "Value out of range", f"Above the maximum allowed value ({_fmt_bound(hi)}).",
                                    severity, "Validity", source="semantic"))
    elif kind == "date":
        lo, hi = _bound_date(rule.get("min_date"), today), _bound_date(rule.get("max_date"), today)
        if lo is not None:
            out.append(build_errors(series, values < lo, column, "Date out of range",
                                    f"Earlier than the minimum allowed date ({_fmt_bound(lo)}).",
                                    severity, "Validity", source="semantic"))
        if hi is not None:
            label = "today" if rule.get("max_date") == "today" else _fmt_bound(hi)
            out.append(build_errors(series, values > hi, column, "Date out of range",
                                    f"Later than the maximum allowed date ({label}).",
                                    severity, "Validity", source="semantic"))

    # -- Approved values --------------------------------------------------------
    allowed = rule.get("allowed_values")
    if allowed:
        text = as_text(series).str.strip()
        case_sensitive = bool(rule.get("case_sensitive", False))
        norm = (lambda s: s) if case_sensitive else (lambda s: s.str.lower())
        allowed_lookup = {(str(a).strip() if case_sensitive else str(a).strip().lower()): str(a).strip() for a in allowed}
        key = norm(text)
        member = key.isin(list(allowed_lookup))
        bad = present & ~member
        # Suggestions only come from the user's own approved list / synonym table.
        mapped = pd.Series(np.nan, index=series.index, dtype=object)
        vmap = {(str(k).strip() if case_sensitive else str(k).strip().lower()): str(v) for k, v in (rule.get("value_map") or {}).items()}
        if vmap:
            cand = key.map(vmap)
            cand = cand.where(cand.isin(list(allowed_lookup.values())))
            mapped = cand.astype(object)
        out.append(build_errors(series, bad, column, "Value not in allowed set",
                                "Not one of the approved values: " + ", ".join(map(str, allowed[:8])) + (" ..." if len(allowed) > 8 else ""),
                                severity, "Validity", suggestion=mapped, source="semantic"))

    # -- Uniqueness -------------------------------------------------------------
    if rule.get("unique"):
        text = as_text(series).str.strip()
        pv = mask_array(present)
        dup = pv & mask_array(text.duplicated(keep="first"))
        # the description names the spreadsheet row where the value first appeared
        first_id = pd.Series(np.asarray(text.index), index=text.index).groupby(text).transform("first")
        desc = "Duplicate value; first seen in row " + (first_id + 2).astype("Int64").astype(str)
        out.append(build_errors(series, dup, column, "Duplicate value", desc.astype(object), severity,
                                "Uniqueness", source="semantic"))
    return out


# --------------------------------------------------------------------------
# Cross-column rules
# --------------------------------------------------------------------------


def check_compare_rule(df: pd.DataFrame, rr: dict, rules: Dict[str, dict], date_order: Optional[str], today: pd.Timestamp) -> pd.DataFrame:
    left, right, op = rr["left"], rr["right"], rr["operator"]
    for col in (left, right):
        if col not in df.columns:
            raise SchemaError(f"Cross rule refers to a column that does not exist: '{col}'.")
    lk, lv = _typed_values(df[left], rules[left], date_order)
    rk, rv = _typed_values(df[right], rules[right], date_order)
    if lk != rk or lk == "text":
        raise SchemaError(f"'{left}' and '{right}' must both be dates or both be numbers to be compared.")

    offset = rr.get("offset", 0) or 0
    if lk == "date":
        if offset:
            unit = rr.get("offset_unit", "days")
            rv = rv + (pd.DateOffset(years=int(offset)) if unit == "years" else pd.Timedelta(days=offset))
    else:
        rv = rv + offset
    comparable = (lv.notna() & rv.notna()).to_numpy()
    holds = OPERATORS[op](lv, rv)
    violated = comparable & ~mask_array(holds)

    suffix = f" {'+' if offset >= 0 else '-'} {abs(offset)} {rr.get('offset_unit', 'days')}" if offset and lk == "date" else (f" + {offset}" if offset else "")
    rule_text = rr.get("description") or f"'{left}' must be {op} '{right}'{suffix}."
    desc = (f"{rule_text} ({right} = " + df[right].astype(str) + ")").astype(object)
    flag_col = rr.get("flag_column", left)
    return build_errors(df[flag_col], violated, flag_col, "Cross-column inconsistency", desc, rr.get("severity", "Medium"),
                        "Consistency", source="semantic")


def check_arithmetic_rule(df: pd.DataFrame, rr: dict, rules: Dict[str, dict]) -> pd.DataFrame:
    target, operands = rr["target"], rr["operands"]
    for col in [target] + operands:
        if col not in df.columns:
            raise SchemaError(f"Cross rule refers to a column that does not exist: '{col}'.")
    nums = {c: parse_numeric(df[c], rules[c].get("thousands_separator", ","), rules[c].get("decimal_separator", "."))["value"].to_numpy(dtype=float)
            for c in [target] + operands}
    arrays = [nums[c] for c in operands]
    op = rr["operation"]
    if op == "sum":
        expected = np.sum(arrays, axis=0)
    elif op == "product":
        expected = np.prod(arrays, axis=0)
    else:
        expected = arrays[0] - arrays[1]
    actual = nums[target]
    tol = float(rr.get("tolerance", 0.01))
    diff = np.abs(actual - expected)
    limit = tol * np.abs(expected) if rr.get("tolerance_type", "absolute") == "relative" else tol
    comparable = np.isfinite(actual) & np.isfinite(expected)
    violated = comparable & (diff > limit)
    symbol = {"sum": " + ", "product": " x ", "difference": " - "}[op]
    desc = pd.Series([f"{target} is {a:g} but {symbol.join(operands)} = {e:g}" if np.isfinite(a) and np.isfinite(e) else ""
                      for a, e in zip(actual, expected)], index=df.index, dtype=object)
    return build_errors(df[target], violated, target, "Arithmetic inconsistency", desc, rr.get("severity", "Medium"),
                        "Consistency", source="semantic")


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def validate_semantic(
    df: pd.DataFrame,
    config: Optional[dict],
    date_order: Optional[str] = None,
    today: Optional[pd.Timestamp] = None,
    suggestions: Optional[Dict[str, dict]] = None,
) -> pd.DataFrame:
    """Apply the schema's business rules. Rules for columns missing from the data are skipped
    (use :func:`schema_missing_columns` to tell the user)."""
    if not config:
        return combine_errors([])
    problems = schema_problems(config)
    if problems:
        raise SchemaError("; ".join(problems))
    today = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today)
    rules = resolve_rules(df, config, suggestions)
    frames: List[pd.DataFrame] = []
    for col in df.columns:
        if col in config.get("columns", {}):
            frames.extend(check_column_rules(df[col], col, rules[col], date_order, today))
    for rr in config.get("cross_rules", []):
        names = [rr.get(k) for k in ("left", "right", "target") if rr.get(k)] + list(rr.get("operands", []))
        if any(n not in df.columns for n in names):
            continue  # reported separately via schema_missing_columns
        if rr["type"] == "compare":
            frames.append(check_compare_rule(df, rr, rules, date_order, today))
        else:
            frames.append(check_arithmetic_rule(df, rr, rules))
    return combine_errors(frames)
