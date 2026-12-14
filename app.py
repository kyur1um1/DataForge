"""DataForge - Data Quality & Standardisation Platform (Streamlit interface).

This file contains *only* user-interface code. Every calculation lives in ``modules/``.
Each page is one function (``page_*``); ``main()`` draws the sidebar and calls the chosen page.

State (kept in ``st.session_state`` so it survives page changes):
  history   TransformationHistory: original data, working copy, audit log, undo stack
  schema    validation schema (dict, saved/loaded as JSON)
  pending   a previewed-but-not-yet-applied operation
  cache     validation / profiling results, keyed by data version + schema + date convention
"""
from __future__ import annotations

import inspect
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules import cleaner as cl
from modules.intelligence import impact, risk, compare_strategies, capture_schema, schema_drift
from modules.audit_logger import TransformationHistory, change_mask, changed_cells
from modules.exporter import (
    dataset_to_csv, dataset_to_excel, errors_to_csv, log_to_csv, quality_report_markdown, schema_to_bytes,
)
from modules.ingestion import (
    DELIMITERS, ENCODINGS, IngestionError, describe_dataset, list_excel_sheets, load_dataset,
)
from modules.profiler import (
    column_detail, missing_summary, numeric_values, outlier_mask, profile_dataset,
)
from modules.quality_score import ACCURACY_NOTE, WEIGHTS, compare_errors, compute_quality
from modules.semantic_validator import (
    ARITHMETIC_OPERATIONS, OPERATORS, SchemaError, empty_schema, load_schema, rename_columns_in_schema,
    schema_missing_columns, schema_problems, schema_to_json, validate_semantic,
)
from modules.standardiser import CURRENCY_SYMBOLS, date_order_evidence
from modules.syntactic_validator import (
    COLUMN_TYPES, POSTAL_PATTERNS, SEVERITIES, combine_errors, empty_errors, suggest_column_types,
    validate_syntactic,
)

ROOT = Path(__file__).parent
SAMPLE_DIR = ROOT / "sample_data"
PAGES = [
    "Overview", "Upload Dataset", "Data Profiling", "Syntactic Validation",
    "Semantic Validation", "Cleaning & Transformation", "Quality Report", "Impact & Schema Lab", "Export Dataset",
]
DATE_LABELS = {
    "Auto-detect (flag ambiguous dates)": None,
    "Day first (DD/MM/YYYY)": "DMY",
    "Month first (MM/DD/YYYY)": "MDY",
}
SEVERITY_STYLE = {"High": ("#fee2e2", "#991b1b"), "Medium": ("#fef3c7", "#92400e"), "Low": ("#e0f2fe", "#075985")}
SEVERITY_COLOUR = {"High": "#b91c1c", "Medium": "#d97706", "Low": "#3b82f6"}
TEAL, SLATE = "#0f766e", "#94a3b8"
COMPUTER_MODE = "automatic (validator suggestion), user-approved"

_DF_HAS_WIDTH = "width" in inspect.signature(st.dataframe).parameters
_PLOT_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters


# ==========================================================================
# Generic helpers
# ==========================================================================


def show_table(data, index: bool = False, height: int | None = None) -> None:
    """st.dataframe that stretches to the page width on both old and new Streamlit versions."""
    kwargs = {"hide_index": not index}
    if height:
        kwargs["height"] = height
    if _DF_HAS_WIDTH:
        st.dataframe(data, width="stretch", **kwargs)
    else:
        st.dataframe(data, use_container_width=True, **kwargs)


def show_chart(fig: go.Figure, height: int = 340) -> None:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
        font=dict(family="-apple-system, Segoe UI, Roboto, Arial, sans-serif", size=12),
        title=dict(font=dict(size=14)), legend=dict(orientation="h", y=-0.2),
    )
    if _PLOT_HAS_WIDTH:
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)


def style_cells(styler, func, subset):
    """Styler.map (pandas >= 2.1) with a fallback to the older applymap."""
    return (styler.map if hasattr(styler, "map") else styler.applymap)(func, subset=subset)


def severity_css(value) -> str:
    bg, fg = SEVERITY_STYLE.get(value, ("#ffffff", "#0f172a"))
    return f"background-color:{bg};color:{fg};font-weight:600"


def page_header(title: str, subtitle: str) -> None:
    # Only fixed strings from this file are interpolated, never user data.
    st.markdown(f'<div class="df-header"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def fmt_score(value) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:.1f}"


def flash(message: str) -> None:
    st.session_state.flash = message


def go_to(page: str) -> None:
    """Button callback: switch the sidebar navigation."""
    st.session_state.page = page


def sync_schema_after_history_change(before: dict) -> None:
    """After undo/reset, rename schema columns back so they match the restored column names."""
    h = history()
    now = {orig: cur for cur, orig in h.current_to_original.items()}
    mapping = {before[o]: now[o] for o in before if o in now and before[o] != now[o]}
    if mapping:
        st.session_state.schema = rename_columns_in_schema(st.session_state.schema, mapping)
        st.session_state.schema_rev += 1


def has_data() -> bool:
    return st.session_state.get("history") is not None


def history() -> TransformationHistory:
    return st.session_state.history


def K(name: str) -> str:
    """Widget key that changes whenever the data changes, so stale selections never reference removed columns."""
    return f"{name}_{history().version}_{st.session_state.schema_rev}"


def require_data(key: str) -> None:
    if has_data():
        return
    st.info("No dataset loaded yet. Upload a file, or explore the application with the synthetic demo dataset.")
    c1, c2, _ = st.columns([1, 1, 3])
    c1.button("Try demo dataset", type="primary", on_click=load_demo, key=f"demo_{key}")
    c2.button("Go to upload", on_click=go_to, args=("Upload Dataset",), key=f"goto_upload_{key}")
    st.stop()


def date_order():
    return DATE_LABELS[st.session_state.get("date_label", next(iter(DATE_LABELS)))]


def init_state() -> None:
    defaults = {
        "history": None, "filename": None, "size": 0, "schema": empty_schema("Working schema"), "schema_rev": 0,
        "pending": None, "cache": {}, "load_warnings": [], "is_demo": False, "flash": None,
        "page": PAGES[0],
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


# ==========================================================================
# Loading data
# ==========================================================================


def install_dataset(df: pd.DataFrame, name: str, size: int, warnings: list, schema: dict | None = None, demo: bool = False) -> None:
    """Replace the whole session with a new dataset (the old history is discarded)."""
    st.session_state.history = TransformationHistory(df)
    st.session_state.filename, st.session_state.size = name, size
    st.session_state.schema = schema or empty_schema(f"{Path(name).stem} schema")
    st.session_state.schema_rev += 1
    st.session_state.pending = None
    st.session_state.cache = {}
    st.session_state.load_warnings = warnings
    st.session_state.is_demo = demo


def load_demo() -> None:
    """Callback for every 'Try demo dataset' button."""
    try:
        raw = (SAMPLE_DIR / "dirty_dataset.csv").read_bytes()
        result = load_dataset(raw, "dirty_dataset.csv")
        schema = load_schema((SAMPLE_DIR / "validation_schema.json").read_text(encoding="utf-8"))
    except (OSError, IngestionError, SchemaError) as exc:
        st.session_state.flash = f"Could not load the demo dataset: {exc}"
        return
    install_dataset(result.df, "dirty_dataset.csv", len(raw), result.warnings, schema, demo=True)
    st.session_state.page = "Upload Dataset"
    st.session_state.flash = "Demo dataset loaded with its validation schema."


# ==========================================================================
# Validation (cached) and quality bundle
# ==========================================================================


def _cache_get(key, builder):
    cache = st.session_state.cache
    if key not in cache:
        if len(cache) > 14:
            cache.clear()
        cache[key] = builder()
    return cache[key]


def original_schema() -> dict:
    """The schema expressed in the *original* column names (needed after columns were renamed)."""
    h = history()
    inverse = {cur: orig for cur, orig in h.current_to_original.items() if cur != orig}
    return rename_columns_in_schema(st.session_state.schema, inverse) if inverse else st.session_state.schema


def validation_errors(which: str = "current"):
    """Return ``(errors, warnings)`` for the current or the original dataset."""
    h = history()
    schema = st.session_state.schema if which == "current" else original_schema()
    df = h.current if which == "current" else h.original
    version = h.version if which == "current" else 0
    key = ("errors", which, version, json.dumps(schema, sort_keys=True, default=str), date_order())

    def build():
        warnings, frames = [], []
        for fn in (validate_syntactic, validate_semantic):
            try:
                frames.append(fn(df, schema, date_order()))
            except ValueError as exc:  # invalid regex, bad cross rule, ...
                warnings.append(str(exc))
        return combine_errors(frames), warnings

    return _cache_get(key, build)


def quality_bundle() -> dict:
    h = history()
    key = ("quality", h.version, json.dumps(st.session_state.schema, sort_keys=True, default=str), date_order())

    def build():
        e0, w0 = validation_errors("original")
        e1, w1 = validation_errors("current")
        return {
            "e0": e0, "e1": e1, "warnings": sorted(set(w0 + w1)),
            "q0": compute_quality(h.original, e0, original_schema()),
            "q1": compute_quality(h.current, e1, st.session_state.schema),
            "cmp": compare_errors(e0, e1, h.current.index, h.current_to_original),
        }

    return _cache_get(key, build)


# ==========================================================================
# Shared widgets
# ==========================================================================


def error_explorer(errors: pd.DataFrame, key: str) -> None:
    """Summary cards, chart, filters and a colour-coded table for an error list."""
    if errors.empty:
        st.success("No issues found by these checks.")
        return
    counts = errors["severity"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total issues", f"{len(errors):,}")
    c2.metric("High severity", f"{counts.get('High', 0):,}")
    c3.metric("Medium severity", f"{counts.get('Medium', 0):,}")
    c4.metric("Low severity", f"{counts.get('Low', 0):,}")

    by_cat = errors.groupby(["category", "severity"]).size().reset_index(name="issues")
    fig = px.bar(by_cat, y="category", x="issues", color="severity", orientation="h",
                 color_discrete_map=SEVERITY_COLOUR, category_orders={"severity": list(SEVERITIES)},
                 title="Issues by category")
    fig.update_layout(yaxis=dict(categoryorder="total ascending", title=None), xaxis_title="Issues")
    show_chart(fig, height=max(260, 34 * by_cat["category"].nunique() + 120))

    f1, f2, f3 = st.columns(3)
    sev = f1.multiselect("Severity", list(SEVERITIES), default=[s for s in SEVERITIES if s in counts], key=f"{key}_sev")
    cat = f2.multiselect("Category", sorted(errors["category"].unique()), key=f"{key}_cat")
    col = f3.multiselect("Column", sorted(errors["column"].unique()), key=f"{key}_col")
    view = errors[errors["severity"].isin(sev)]
    if cat:
        view = view[view["category"].isin(cat)]
    if col:
        view = view[view["column"].isin(col)]
    shown = view.rename(columns={"row_number": "Row", "column": "Column", "value": "Original value", "category": "Category",
                                 "description": "Description", "severity": "Severity", "suggestion": "Suggested correction"})
    shown = shown[["Row", "Column", "Original value", "Category", "Description", "Severity", "Suggested correction"]]
    st.caption(f"{len(shown):,} issue(s) shown. Row numbers match the spreadsheet row (header = row 1).")
    show_table(style_cells(shown.head(3000).style, severity_css, ["Severity"]), height=420)
    if len(shown) > 3000:
        st.caption("Showing the first 3,000 issues; download the full report from the Export page.")
    st.download_button("Download this list (CSV)", errors_to_csv(view.assign(status="Detected")),
                       file_name="validation_errors.csv", mime="text/csv", key=f"{key}_dl")


def highlight_view(df: pd.DataFrame, mask: pd.DataFrame, only_changed: bool = False, limit: int = 300):
    """Style ``df`` with changed cells (``mask`` True) in amber."""
    view, m = df, mask.reindex(index=df.index, columns=df.columns, fill_value=False)
    if only_changed:
        keep = m.any(axis=1).to_numpy()
        view, m = view[keep], m[keep]
    view = view.head(limit)
    m = m.loc[view.index]
    return view.style.apply(lambda _: np.where(m.to_numpy(), "background-color:#fde68a;color:#78350f", ""), axis=None), len(view)


def with_row_number(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "row_id" not in frame:
        return frame
    return frame.assign(row_number=frame["row_id"].astype(int) + 2)


# ==========================================================================
# Sidebar
# ==========================================================================


def sidebar() -> None:
    with st.sidebar:
        st.markdown('<p class="df-brand">DataForge</p><p class="df-brand-sub">Data quality and standardisation</p>', unsafe_allow_html=True)
        st.radio("Navigation", PAGES, key="page", label_visibility="collapsed")
        st.markdown('<div class="df-side-label">Dataset</div>', unsafe_allow_html=True)
        if has_data():
            h = history()
            ops = len(h.logger.summary())
            st.markdown(
                f'<div class="df-side-status"><b>{html.escape(st.session_state.filename)}</b><br>'
                f'{len(h.current):,} rows x {h.current.shape[1]} columns<br>'
                f'{ops} transformation(s) applied</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="df-side-status">No dataset loaded</div>', unsafe_allow_html=True)
        st.markdown('<div class="df-side-label">Date convention</div>', unsafe_allow_html=True)
        st.selectbox("Date convention", list(DATE_LABELS), key="date_label", label_visibility="collapsed",
                     help="How dates like 03/04/2024 are read. With auto-detect, ambiguous dates are flagged instead of guessed.")
        st.markdown('<div class="df-side-label">Privacy</div><div class="df-side-status">All processing happens locally. Uploaded data is not sent anywhere.</div>', unsafe_allow_html=True)


# ==========================================================================
# Page: Overview
# ==========================================================================


def page_overview() -> None:
    page_header("Overview", "Profile, validate, clean and score a dataset before it reaches analysis or a warehouse.")
    if has_data():
        h = history()
        b = quality_bundle()
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Records", f"{len(h.current):,}")
        c2.metric("Columns", h.current.shape[1])
        c3.metric("Issues found (original)", f"{b['cmp']['total_original']:,}")
        c4.metric("Quality score", fmt_score(b["q1"].overall), None if b["q0"].overall is None or b["q1"].overall is None
                  else f"{b['q1'].overall - b['q0'].overall:+.1f} pp")
        c5.metric("Transformations", len(h.logger.summary()))
        st.write("")
    else:
        c1, c2, _ = st.columns([1, 1, 3])
        c1.button("Try demo dataset", type="primary", on_click=load_demo, key="demo_overview")
        c2.button("Upload a dataset", on_click=go_to, args=("Upload Dataset",), key="upload_overview")
        st.write("")

    st.subheader("Processing pipeline")
    steps = [
        ("1  Upload", "Load a CSV or Excel file. Everything is read as text so no value is altered on the way in."),
        ("2  Profile", "Missing values, duplicates, types, statistics, IQR outliers and format inconsistencies."),
        ("3  Syntactic checks", "Is each value written correctly? Emails, phones, dates, numbers, whitespace, casing."),
        ("4  Semantic checks", "Does each value make sense? Ranges, approved values, uniqueness, cross-column rules."),
        ("5  Clean", "Optional, previewed operations. Nothing is applied until you approve it, and all of it can be undone."),
        ("6  Score", "Transparent 0-100 quality score across five dimensions, before and after cleaning."),
        ("7  Export", "Cleaned data, error report, audit trail, schema and a quality summary."),
    ]
    cols = st.columns(4)
    for i, (title, text) in enumerate(steps):
        with cols[i % 4]:
            n, name = title.split("  ", 1)
            st.markdown(f'<div class="df-card"><div class="df-step">Step {n}</div><h4>{name}</h4><p>{text}</p></div>', unsafe_allow_html=True)
            st.write("")
    st.subheader("Design principles")
    st.markdown(
        "- **The original is never modified.** Every change is made on a working copy and can be undone or reset.\n"
        "- **No silent guessing.** Ambiguous dates, invalid numbers and missing values are flagged, not invented.\n"
        "- **Rules are data, not code.** Validation rules are stored as JSON; no user-supplied code is ever executed.\n"
        "- **Every score can be checked by hand.** The formulas are shown on the Quality Report page."
    )


# ==========================================================================
# Page: Upload
# ==========================================================================


def page_upload() -> None:
    page_header("Upload Dataset", "Load a CSV or Excel file. Everything stays on this machine.")
    left, right = st.columns([3, 1])
    uploaded = left.file_uploader("Dataset file (CSV, TSV or XLSX)", type=["csv", "tsv", "txt", "xlsx"], key="uploader")
    right.write("")
    right.write("")
    right.button("Try demo dataset", on_click=load_demo, key="demo_upload", help="150 synthetic employee records with deliberate problems.")

    if uploaded is not None:
        raw = uploaded.getvalue()
        suffix = Path(uploaded.name).suffix.lower()
        sheet = delimiter = None
        encoding, skip = "utf-8", False
        with st.expander("Import options", expanded=True):
            if suffix == ".xlsx":
                try:
                    sheets = list_excel_sheets(raw)
                    sheet = st.selectbox("Worksheet", sheets)
                except IngestionError as exc:
                    st.error(str(exc))
            else:
                c1, c2 = st.columns(2)
                delimiter = DELIMITERS[c1.selectbox("Delimiter", list(DELIMITERS))]
                encoding = c2.selectbox("Encoding", ENCODINGS, help="Try latin-1 or cp1252 if you see a decoding error.")
                skip = st.checkbox("Skip malformed lines instead of failing")
            placeholders = st.checkbox("Treat placeholders such as NA, N/A, null, none and - as missing",
                                       help="Off by default so that no value is changed on import.")
            st.caption("Date interpretation is set in the sidebar (Date convention).")
        if st.button("Load dataset", type="primary"):
            try:
                result = load_dataset(raw, uploaded.name, sheet, delimiter, encoding, skip, placeholders)
            except IngestionError as exc:
                st.error(str(exc))
            else:
                install_dataset(result.df, uploaded.name, len(raw), result.warnings)
                flash(f"Loaded {uploaded.name}.")
                st.rerun()

    if not has_data():
        st.info("Choose a file above, or try the demo dataset.")
        return

    h = history()
    info = _cache_get(("describe", id(h.original)), lambda: describe_dataset(h.original, st.session_state.filename, st.session_state.size))
    for w in st.session_state.load_warnings:
        st.warning(w)
    st.subheader("Dataset summary")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("File name", info["file_name"])
    c2.metric("File size", f"{info['file_size_kb']:,} KB")
    c3.metric("Rows", f"{info['rows']:,}")
    c4.metric("Columns", info["columns"])
    c5.metric("Memory usage", f"{info['memory_kb']:,} KB")
    left, right = st.columns([2, 3])
    with left:
        st.markdown("**Detected columns and inferred types**")
        show_table(info["column_table"], height=380)
        st.caption("Types are inferred from the values (a column is numeric/date when at least 90% of its values parse). Data is held as text until you convert it.")
    with right:
        st.markdown("**Preview (original data, first 100 rows)**")
        show_table(h.original.head(100), index=True, height=380)
    st.button("Continue to profiling", type="primary", on_click=go_to, args=("Data Profiling",), key="to_profiling")


# ==========================================================================
# Page: Profiling
# ==========================================================================


def page_profiling() -> None:
    page_header("Data Profiling", "What is in the data: completeness, types, statistics, outliers and format consistency.")
    require_data("profiling")
    h = history()
    source = st.radio("Dataset", ["Current working copy", "Original"], horizontal=True, key="prof_source")
    df = h.current if source.startswith("Current") else h.original
    version = h.version if df is h.current else 0
    p = _cache_get(("profile", version, source), lambda: profile_dataset(df))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total records", f"{p['records']:,}")
    c2.metric("Total attributes", p["attributes"])
    c3.metric("Missing cells", f"{p['missing_cells']:,}", f"{p['missing_pct']}% of all cells", delta_color="off")
    c4.metric("Duplicate records", f"{p['duplicate_rows']:,}")
    c5.metric("Overall completeness", f"{100 - p['missing_pct']:.1f}%")

    t_over, t_missing, t_num, t_fmt, t_err, t_col = st.tabs(
        ["Columns", "Missing values", "Numerical", "Formats and mixed types", "Error distribution", "Column inspector"])

    with t_over:
        a, b = st.columns([3, 2])
        with a:
            show_table(p["columns"].rename(columns={"inferred_type": "Inferred type", "unique_values": "Unique values",
                                                    "missing": "Missing", "completeness_pct": "Completeness %"}), height=380)
        with b:
            d = p["dtype_distribution"]
            fig = px.pie(d, names="type", values="columns", hole=0.55, title="Data type distribution",
                         color_discrete_sequence=[TEAL, "#6366f1", "#0ea5e9", SLATE, "#f59e0b"])
            show_chart(fig)
        dup = cl.find_duplicates(df)
        with st.expander(f"Duplicate records ({int(df.duplicated().sum())} exact duplicates; {len(dup)} rows involved)"):
            if dup.empty:
                st.write("No exact duplicate rows.")
            else:
                show_table(dup, index=True)

    with t_missing:
        m = p["missing"]
        a, b = st.columns(2)
        with a:
            fig = px.bar(m, x="column", y="missing", title="Missing values per column", color_discrete_sequence=[TEAL])
            fig.update_layout(xaxis_title=None, yaxis_title="Missing cells")
            show_chart(fig)
        with b:
            fig = px.bar(m.sort_values("completeness_pct"), x="completeness_pct", y="column", orientation="h",
                         title="Column completeness (%)", color_discrete_sequence=[TEAL])
            fig.update_layout(xaxis=dict(range=[0, 100], title="Completeness %"), yaxis_title=None)
            show_chart(fig)
        show_table(m)

    with t_num:
        num = p["numeric"]
        if num.empty:
            st.info("No numeric columns detected.")
        else:
            show_table(num)
            st.caption("Outliers use the IQR rule: values below Q1 - 1.5 x IQR or above Q3 + 1.5 x IQR. They are reported, never removed automatically.")
            col = st.selectbox("Column to plot", list(num["column"]), key="prof_numcol")
            values = numeric_values(df[col])
            a, b = st.columns(2)
            with a:
                fig = px.histogram(x=values, nbins=30, title=f"Distribution of {col}", color_discrete_sequence=[TEAL])
                fig.update_layout(xaxis_title=col, yaxis_title="Records")
                show_chart(fig)
            with b:
                fig = px.box(x=values, points="outliers", title=f"{col}: box plot with IQR outliers", color_discrete_sequence=[TEAL])
                fig.update_layout(xaxis_title=col)
                show_chart(fig)
            mask, bounds = outlier_mask(df[col])
            if bounds and mask.any():
                with st.expander(f"{int(mask.sum())} outlier(s) in {col} (outside {bounds[0]:g} to {bounds[1]:g})"):
                    show_table(df.loc[mask], index=True)

    with t_fmt:
        a, b = st.columns(2)
        with a:
            st.markdown("**Format consistency**")
            st.caption("A value's *shape* replaces capitals with A, lowercase with a, digit runs with 9. Several common shapes in one column suggest inconsistent formatting.")
            f = p["formats"].rename(columns={"distinct_patterns": "Patterns", "dominant_pattern": "Most common pattern",
                                             "dominant_share_pct": "Share %", "potentially_inconsistent": "Inconsistent?"})
            show_table(f)
        with b:
            st.markdown("**Potential mixed data types**")
            st.caption("Columns holding both number-like and non-number-like values.")
            show_table(p["mixed"].rename(columns={"numeric_like": "Numeric-like", "non_numeric": "Other", "potentially_mixed": "Mixed?"}))

    with t_err:
        errors, warns = validation_errors("current" if df is h.current else "original")
        for w in warns:
            st.warning(w)
        if errors.empty:
            st.success("No validation errors.")
        else:
            by_col = errors.groupby(["column", "severity"]).size().reset_index(name="issues")
            fig = px.bar(by_col, x="column", y="issues", color="severity", color_discrete_map=SEVERITY_COLOUR,
                         category_orders={"severity": list(SEVERITIES)}, title="Validation issues per column")
            fig.update_layout(xaxis_title=None, yaxis_title="Issues")
            show_chart(fig)
            st.caption("Uses suggested column types plus any rules in your schema; configure them on the validation pages.")

    with t_col:
        col = st.selectbox("Column", list(df.columns), key="prof_col")
        d = column_detail(df[col])
        a, b, c, e = st.columns(4)
        a.metric("Inferred type", d["inferred_type"])
        b.metric("Unique values", f"{d['unique']:,}")
        c.metric("Missing", f"{d['missing']:,}")
        e.metric("Length (min-max)", f"{d['min_length']}-{d['max_length']}")
        if d["numeric"]:
            n = d["numeric"]
            st.write(f"Min **{n['min']:g}**, max **{n['max']:g}**, mean **{n['mean']:.2f}**, median **{n['median']:g}**, "
                     f"std **{n['std']:.2f}**, IQR outliers **{n['outliers']}**")
        a, b = st.columns(2)
        with a:
            st.markdown("**Most frequent values**")
            show_table(d["top_values"])
        with b:
            st.markdown("**Value shapes**")
            show_table(d["patterns"])


# ==========================================================================
# Page: Syntactic validation
# ==========================================================================


def page_syntactic() -> None:
    page_header("Syntactic Validation", "Is each value written correctly? Structure, format and representation checks.")
    require_data("syntactic")
    h, schema = history(), st.session_state.schema
    suggestions = suggest_column_types(h.current)

    st.subheader("Column types")
    st.caption("Types are suggested from column names and sampled values. Confirm or change them; your choice is stored in the schema and always overrides the suggestion.")
    rows = []
    for col in h.current.columns:
        rule = schema["columns"].get(col, {})
        rows.append({"Column": col, "Suggested": suggestions[col]["type"], "Why": suggestions[col]["reason"],
                     "Type": rule.get("type", suggestions[col]["type"]), "Required": bool(rule.get("required", False)),
                     "Source": "your choice" if "type" in rule else "suggestion"})
    edited = st.data_editor(
        pd.DataFrame(rows), hide_index=True, key=K("type_editor"), disabled=["Column", "Suggested", "Why", "Source"],
        column_config={"Type": st.column_config.SelectboxColumn("Type", options=COLUMN_TYPES, required=True),
                       "Required": st.column_config.CheckboxColumn("Required (must not be empty)")},
    )
    if st.button("Save column settings", type="primary", key="save_types"):
        for rec in edited.to_dict("records"):
            rule = schema["columns"].setdefault(rec["Column"], {})
            rule["type"] = rec["Type"]
            if rec["Required"]:
                rule["required"] = True
            else:
                rule.pop("required", None)
        st.session_state.schema_rev += 1
        flash("Column settings saved to the schema.")
        st.rerun()

    with st.expander("Custom regular expression for a column"):
        with st.form("regex_form"):
            col = st.selectbox("Column", list(h.current.columns))
            pattern = st.text_input("Pattern (the whole value must match)", placeholder=r"EMP\d{4}")
            desc = st.text_input("Message shown for violations (optional)")
            c1, c2 = st.columns(2)
            nocase = c1.checkbox("Ignore case")
            sev = c2.selectbox("Severity", list(SEVERITIES), index=1)
            c1, c2 = st.columns(2)
            save = c1.form_submit_button("Save pattern")
            clear = c2.form_submit_button("Remove pattern from this column")
        if save or clear:
            rule = schema["columns"].setdefault(col, {})
            if clear:
                for k in ("pattern", "pattern_description", "pattern_ignore_case"):
                    rule.pop(k, None)
                st.session_state.schema_rev += 1
                flash(f"Pattern removed from {col}.")
                st.rerun()
            elif not pattern:
                st.error("Enter a pattern.")
            else:
                candidate = dict(rule, pattern=pattern, severity=sev)
                problems = schema_problems({"columns": {col: candidate}})
                if problems:
                    st.error("; ".join(problems))
                else:
                    rule.update(candidate)
                    rule["pattern_ignore_case"] = nocase
                    if desc:
                        rule["pattern_description"] = desc
                    st.session_state.schema_rev += 1
                    flash(f"Pattern saved for {col}.")
                    st.rerun()
        postal = [c for c, r in schema["columns"].items() if r.get("type") == "postal_code"]
        for c in postal:
            current = schema["columns"][c].get("postal_country", "generic")
            choice = st.selectbox(f"Postal code format for {c}", list(POSTAL_PATTERNS), index=list(POSTAL_PATTERNS).index(current), key=f"postal_{c}")
            schema["columns"][c]["postal_country"] = choice

    st.subheader("Detected syntactic issues")
    errors, warns = validation_errors("current")
    for w in warns:
        st.warning(w)
    error_explorer(errors[errors["source"] == "syntactic"] if not errors.empty else errors, "syn")
    if not errors.empty:
        st.caption("Corrections are only suggested when they can be determined reliably (trimmed text, ISO dates, normalised numbers). Apply them under Cleaning and Transformation.")


# ==========================================================================
# Page: Semantic validation
# ==========================================================================

_MANAGED_KEYS = ["type", "required", "unique", "min", "max", "min_date", "max_date", "allowed_values", "case_sensitive",
                 "value_map", "pattern", "pattern_description", "pattern_ignore_case", "postal_country", "severity"]


def _parse_number(text: str, label: str):
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{label} must be a number.")


def _rules_summary(schema: dict) -> pd.DataFrame:
    rows = []
    for col, r in schema["columns"].items():
        rng = ""
        if "min" in r or "max" in r:
            rng = f"{r.get('min', '')} to {r.get('max', '')}"
        elif "min_date" in r or "max_date" in r:
            rng = f"{r.get('min_date', '')} to {r.get('max_date', '')}"
        rows.append({"Column": col, "Type": r.get("type", "(auto)"), "Required": r.get("required", False),
                     "Unique": r.get("unique", False), "Range": rng,
                     "Allowed values": ", ".join(map(str, r.get("allowed_values", []))), "Pattern": r.get("pattern", ""),
                     "Severity": r.get("severity", "Medium")})
    return pd.DataFrame(rows)


def page_semantic() -> None:
    page_header("Semantic Validation", "Do the values make sense for your domain? Rules are configurable and saved as JSON.")
    require_data("semantic")
    h, schema, rev = history(), st.session_state.schema, st.session_state.schema_rev
    cols = list(h.current.columns)

    # -- schema management ---------------------------------------------------
    with st.expander("Schema: name, import and export", expanded=False):
        name = st.text_input("Schema name", schema.get("name", ""), key=f"schema_name_{rev}")
        schema["name"] = name or "Untitled schema"
        c1, c2 = st.columns(2)
        up = c1.file_uploader("Import a schema (JSON)", type=["json"], key=f"schema_upload_{rev}")
        if up is not None and c1.button("Import this schema", key=f"import_schema_{rev}"):
            try:
                st.session_state.schema = load_schema(up.getvalue().decode("utf-8"))
            except (SchemaError, UnicodeDecodeError) as exc:
                st.error(f"Schema not imported: {exc}")
            else:
                st.session_state.schema_rev += 1
                flash("Schema imported.")
                st.rerun()
        c2.download_button("Download current schema (JSON)", schema_to_bytes(schema), file_name="validation_schema.json",
                           mime="application/json", key="dl_schema_sem")
        demo_schema = SAMPLE_DIR / "validation_schema.json"
        if demo_schema.exists() and c2.button("Load the demo schema", key=f"demo_schema_{rev}"):
            st.session_state.schema = load_schema(demo_schema.read_text(encoding="utf-8"))
            st.session_state.schema_rev += 1
            flash("Demo schema loaded (rules for columns that do not exist here are skipped).")
            st.rerun()
        with st.expander("View schema JSON"):
            st.code(schema_to_json(schema), language="json")

    missing = schema_missing_columns(schema, h.current)
    if missing:
        st.warning("The schema mentions columns that are not in this dataset (their rules are skipped): " + ", ".join(missing))

    # -- column rule builder -------------------------------------------------
    st.subheader("Column rules")
    col = st.selectbox("Target column", cols, key=f"rb_col_{rev}")
    rule = schema["columns"].get(col, {})
    suggested = suggest_column_types(h.current)[col]["type"]
    k = lambda n: f"rb_{n}_{col}_{rev}"
    with st.form(f"rule_form_{col}_{rev}"):
        c1, c2, c3 = st.columns(3)
        type_opts = ["(auto-detect: " + suggested + ")"] + COLUMN_TYPES
        t_index = type_opts.index(rule["type"]) if rule.get("type") in COLUMN_TYPES else 0
        ctype = c1.selectbox("Expected data type", type_opts, index=t_index, key=k("type"))
        severity = c2.selectbox("Error severity", list(SEVERITIES), index=list(SEVERITIES).index(rule.get("severity", "Medium")), key=k("sev"))
        required = c3.checkbox("Required (not nullable)", value=bool(rule.get("required")), key=k("req"))
        unique = c3.checkbox("Must be unique", value=bool(rule.get("unique")), key=k("uniq"))
        c1, c2, c3, c4 = st.columns(4)
        vmin = c1.text_input("Minimum value", "" if rule.get("min") is None else f"{rule['min']:g}", key=k("min"))
        vmax = c2.text_input("Maximum value", "" if rule.get("max") is None else f"{rule['max']:g}", key=k("max"))
        dmin = c3.text_input("Earliest date (YYYY-MM-DD or today)", rule.get("min_date", ""), key=k("dmin"))
        dmax = c4.text_input("Latest date (YYYY-MM-DD or today)", rule.get("max_date", ""), key=k("dmax"))
        c1, c2 = st.columns(2)
        allowed = c1.text_area("Allowed values (one per line)", "\n".join(map(str, rule.get("allowed_values", []))), key=k("allowed"), height=120)
        vmap = c2.text_area("Label corrections (one per line: wrong = Right)",
                            "\n".join(f"{a} = {b}" for a, b in rule.get("value_map", {}).items()), key=k("vmap"), height=120,
                            help="Used only to suggest a correction for values outside the allowed set.")
        case_sensitive = st.checkbox("Allowed values are case-sensitive", value=bool(rule.get("case_sensitive")), key=k("case"))
        c1, c2, c3 = st.columns([2, 2, 1])
        pattern = c1.text_input("Regular expression (whole value must match)", rule.get("pattern", ""), key=k("pat"))
        pdesc = c2.text_input("Message for pattern violations", rule.get("pattern_description", ""), key=k("pdesc"))
        pnocase = c3.checkbox("Ignore case", value=bool(rule.get("pattern_ignore_case")), key=k("pcase"))
        b1, b2 = st.columns(2)
        save = b1.form_submit_button("Save rule for this column")
        remove = b2.form_submit_button("Remove rule")
    if remove:
        schema["columns"].pop(col, None)
        st.session_state.schema_rev += 1
        flash(f"Rule for {col} removed.")
        st.rerun()
    if save:
        try:
            new = dict(rule)
            for key in _MANAGED_KEYS:
                new.pop(key, None)
            if ctype in COLUMN_TYPES:
                new["type"] = ctype
            new["severity"] = severity
            if required:
                new["required"] = True
            if unique:
                new["unique"] = True
            lo, hi = _parse_number(vmin, "Minimum"), _parse_number(vmax, "Maximum")
            if lo is not None:
                new["min"] = lo
            if hi is not None:
                new["max"] = hi
            if lo is not None and hi is not None and lo > hi:
                raise ValueError("Minimum cannot be greater than maximum.")
            if dmin.strip():
                new["min_date"] = dmin.strip()
            if dmax.strip():
                new["max_date"] = dmax.strip()
            values = [v.strip() for v in allowed.splitlines() if v.strip()]
            if values:
                new["allowed_values"] = values
                new["case_sensitive"] = case_sensitive
            mapping = {}
            for line in vmap.splitlines():
                if "=" in line:
                    a, b = line.split("=", 1)
                    if a.strip() and b.strip():
                        mapping[a.strip()] = b.strip()
            if mapping:
                new["value_map"] = mapping
            if pattern.strip():
                new["pattern"] = pattern.strip()
                new["pattern_ignore_case"] = pnocase
                if pdesc.strip():
                    new["pattern_description"] = pdesc.strip()
            if rule.get("postal_country"):
                new["postal_country"] = rule["postal_country"]
            problems = schema_problems({"columns": {col: new}})
            if problems:
                raise ValueError("; ".join(problems))
        except ValueError as exc:
            st.error(str(exc))
        else:
            schema["columns"][col] = new
            st.session_state.schema_rev += 1
            flash(f"Rule saved for {col}.")
            st.rerun()

    if schema["columns"]:
        show_table(_rules_summary(schema))

    # -- cross-column rules --------------------------------------------------
    st.subheader("Cross-column rules")
    t_cmp, t_arith = st.tabs(["Compare two columns", "Arithmetic consistency"])
    with t_cmp:
        st.caption("Example: Joining Date must be on or after Date of Birth + 18 years. Both columns must be dates or both numbers.")
        with st.form(f"cmp_form_{rev}"):
            c1, c2, c3 = st.columns(3)
            left = c1.selectbox("Left column", cols, key=f"cmp_l_{rev}")
            op = c2.selectbox("Must be", list(OPERATORS), index=3, key=f"cmp_op_{rev}")
            right = c3.selectbox("Right column", cols, index=min(1, len(cols) - 1), key=f"cmp_r_{rev}")
            c1, c2, c3 = st.columns(3)
            offset = c1.number_input("Add to right column", value=0.0, step=1.0, key=f"cmp_off_{rev}")
            unit = c2.selectbox("Offset unit (dates)", ["days", "years"], key=f"cmp_unit_{rev}")
            sev = c3.selectbox("Severity", list(SEVERITIES), index=1, key=f"cmp_sev_{rev}")
            text = st.text_input("Description (optional)", key=f"cmp_desc_{rev}")
            add = st.form_submit_button("Add comparison rule")
        if add:
            rr = {"type": "compare", "left": left, "operator": op, "right": right, "severity": sev}
            if offset:
                rr.update(offset=int(offset) if float(offset).is_integer() else offset, offset_unit=unit)
            if text.strip():
                rr["description"] = text.strip()
            if left == right:
                st.error("Choose two different columns.")
            else:
                schema["cross_rules"].append(rr)
                st.session_state.schema_rev += 1
                flash("Comparison rule added.")
                st.rerun()
    with t_arith:
        st.caption("Example: Total = Quantity x Unit Price, within a tolerance.")
        with st.form(f"arith_form_{rev}"):
            c1, c2 = st.columns(2)
            target = c1.selectbox("Target column (the result)", cols, key=f"ar_t_{rev}")
            operation = c2.selectbox("Operation", ARITHMETIC_OPERATIONS, index=1, key=f"ar_op_{rev}")
            operands = st.multiselect("Operand columns (for difference: exactly two, first minus second)", cols, key=f"ar_ops_{rev}")
            c1, c2, c3 = st.columns(3)
            tol = c1.number_input("Tolerance", min_value=0.0, value=0.01, step=0.01, format="%.4f", key=f"ar_tol_{rev}")
            tol_type = c2.selectbox("Tolerance type", ["absolute", "relative"], key=f"ar_tt_{rev}")
            sev = c3.selectbox("Severity", list(SEVERITIES), index=1, key=f"ar_sev_{rev}")
            add = st.form_submit_button("Add arithmetic rule")
        if add:
            rr = {"type": "arithmetic", "target": target, "operation": operation, "operands": operands,
                  "tolerance": tol, "tolerance_type": tol_type, "severity": sev}
            problems = schema_problems({"cross_rules": [rr]})
            if target in operands:
                problems.append("The target cannot also be an operand.")
            if problems:
                st.error("; ".join(problems))
            else:
                schema["cross_rules"].append(rr)
                st.session_state.schema_rev += 1
                flash("Arithmetic rule added.")
                st.rerun()
    for i, rr in enumerate(list(schema["cross_rules"])):
        a, b = st.columns([6, 1])
        if rr["type"] == "compare":
            off = f" + {rr['offset']} {rr.get('offset_unit', 'days')}" if rr.get("offset") else ""
            a.markdown(f"**{rr['left']}** {rr['operator']} **{rr['right']}**{off} &nbsp; ({rr.get('severity', 'Medium')})")
        else:
            sym = {"sum": " + ", "product": " x ", "difference": " - "}[rr["operation"]]
            a.markdown(f"**{rr['target']}** = {sym.join(rr['operands'])} (tolerance {rr.get('tolerance', 0.01)} {rr.get('tolerance_type', 'absolute')}) &nbsp; ({rr.get('severity', 'Medium')})")
        if b.button("Remove", key=f"del_cr_{i}_{rev}"):
            schema["cross_rules"].pop(i)
            st.session_state.schema_rev += 1
            st.rerun()

    # -- results -------------------------------------------------------------
    st.subheader("Detected semantic issues")
    errors, warns = validation_errors("current")
    for w in warns:
        st.warning(w)
    if not schema["columns"] and not schema["cross_rules"]:
        st.info("No rules configured yet. Add column rules above, import a schema, or load the demo schema.")
    else:
        error_explorer(errors[errors["source"] == "semantic"] if not errors.empty else errors, "sem")
        st.caption("Semantic problems are never corrected automatically: whether age -5 should be 5 or missing is a business decision.")


# ==========================================================================
# Page: Cleaning and transformation
# ==========================================================================


def stage(result: cl.OperationResult, mode: str = "user-approved") -> None:
    st.session_state.pending = {"result": result, "mode": mode, "version": history().version}
    st.rerun()


def run_stage(builder, mode: str = "user-approved") -> None:
    """Build an operation result, reporting invalid input as a message instead of a crash."""
    try:
        result = builder()
    except ValueError as exc:
        st.error(str(exc))
        return
    stage(result, mode)


def render_pending() -> None:
    p = st.session_state.pending
    h = history()
    if not p:
        return
    if p["version"] != h.version:
        st.session_state.pending = None
        return
    r: cl.OperationResult = p["result"]
    with st.container(border=True):
        st.markdown(f"#### Preview: {r.operation}")
        st.caption(r.reason)
        for w in r.warnings:
            st.warning(w)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cells changed", f"{len(r.changes):,}")
        c2.metric("Rows removed", f"{len(r.removed_ids):,}")
        c3.metric("Values flagged for review", f"{len(r.flagged):,}")
        c4.metric("Columns renamed", len(r.renames))
        level, reasons = risk(r, h.current, st.session_state.schema)
        st.write(f"Correction risk: **{level}** (heuristic)")
        for reason in reasons:
            st.caption(reason)
        with st.expander("Statistical impact before applying"):
            summary = impact(h.current, r.df, r.renames)
            st.write(f"Rows retained: {summary['rows_after']:,} / {summary['rows_before']:,}")
            show_table(summary['columns'])
            st.caption("Numeric summaries use parseable values only; estimated values are not verified facts.")
        approved = level != "High" or st.checkbox("I reviewed the high-risk changes and accept the consequences", key=f"risk_ack_{h.version}_{id(r)}")
        nothing = r.is_noop and r.flagged.empty
        if nothing:
            st.info("This operation would not change anything.")
        tabs = st.tabs(["Changed cells", "Removed rows", "Flagged for review", "Proposed data"])
        with tabs[0]:
            if r.changes.empty and not r.renames:
                st.write("No cell values change.")
            if not r.changes.empty:
                show_table(with_row_number(r.changes).rename(columns={"row_number": "Row", "column": "Column",
                           "original_value": "Original value", "updated_value": "Updated value"})[["Row", "Column", "Original value", "Updated value"]], height=300)
            if r.renames:
                show_table(pd.DataFrame({"Old name": list(r.renames), "New name": list(r.renames.values())}))
        with tabs[1]:
            if r.removed_ids:
                show_table(h.current.loc[r.removed_ids], index=True, height=300)
            else:
                st.write("No rows are removed.")
        with tabs[2]:
            if r.flagged.empty:
                st.write("Nothing flagged.")
            else:
                show_table(with_row_number(r.flagged).rename(columns={"row_number": "Row", "column": "Column", "value": "Value", "reason": "Reason"})[["Row", "Column", "Value", "Reason"]], height=300)
        with tabs[3]:
            reverse = {new: old for old, new in r.renames.items()}
            mask = change_mask(h.current, r.df, reverse)
            only = st.checkbox("Show only rows with changes", value=True, key=f"prev_only_{h.version}")
            styled, shown = highlight_view(r.df, mask, only)
            st.caption("Changed cells are highlighted. Showing up to 300 rows.")
            show_table(styled, index=True, height=320)
        a, b, _ = st.columns([1, 1, 4])
        if a.button("Apply", type="primary", disabled=nothing or not approved, key=f"apply_{h.version}"):
            try:
                h.apply(r, mode=p["mode"], expected_version=p["version"])
            except ValueError as exc:
                st.error(str(exc))
            else:
                if r.renames:
                    st.session_state.schema = rename_columns_in_schema(st.session_state.schema, r.renames)
                    st.session_state.schema_rev += 1
                st.session_state.pending = None
                flash(f"Applied: {r.operation}.")
                st.rerun()
        if b.button("Discard", key=f"discard_{h.version}"):
            st.session_state.pending = None
            st.rerun()


def _text_cols(df: pd.DataFrame, suggestions: dict, kinds) -> list:
    return [c for c in df.columns if suggestions[c]["type"] in kinds]


def page_cleaning() -> None:
    page_header("Cleaning & Transformation", "Optional, previewed operations. Nothing changes until you press Apply, and everything can be undone.")
    require_data("cleaning")
    h = history()
    cur = h.current
    sug = suggest_column_types(cur)
    all_cols = list(cur.columns)

    # toolbar
    c1, c2, c3, c4 = st.columns([1, 1, 1, 3])
    names_before = {orig: cur for cur, orig in h.current_to_original.items()}
    if c1.button("Undo last", disabled=not h.can_undo, key="undo"):
        undone = h.undo()
        sync_schema_after_history_change(names_before)
        st.session_state.pending = None
        flash(f"Undid: {undone}.")
        st.rerun()
    confirm = c3.checkbox("Confirm reset", key=f"confirm_reset_{h.version}")
    if c2.button("Reset to original", disabled=not h.can_undo or not confirm, key="reset"):
        h.reset()
        sync_schema_after_history_change(names_before)
        st.session_state.pending = None
        flash("Dataset reset to the original.")
        st.rerun()
    c4.caption(f"{len(cur):,} rows x {cur.shape[1]} columns in the working copy; {len(h.removed_ids):,} row(s) removed so far. The original is never modified.")

    render_pending()

    tabs = st.tabs(["Suggested fixes", "Missing values", "Duplicates", "Text", "Dates", "Numbers and phones",
                    "Columns", "Outliers", "Compare and history"])

    # ---- suggested fixes ---------------------------------------------------------
    with tabs[0]:
        errors, _ = validation_errors("current")
        sug_err = errors[errors["suggestion"].notna()] if not errors.empty else errors
        if sug_err.empty:
            st.info("The validators have no reliable corrections to suggest right now.")
        else:
            summary = sug_err.groupby("category").size().reset_index(name="cells with a suggestion")
            show_table(summary)
            st.caption("Suggestions are only offered where a fix is certain (e.g. trimmed text, ISO dates, your own label corrections). Preview shows every change before it is applied.")
            cats = st.multiselect("Categories to apply", list(summary["category"]), default=list(summary["category"]), key=K("sug_cats"))
            if st.button("Preview suggested corrections", key="prev_sug", disabled=not cats):
                run_stage(lambda: cl.apply_suggestions(cur, errors, cats), COMPUTER_MODE)

    # ---- missing -------------------------------------------------------------------
    with tabs[1]:
        miss = missing_summary(cur)
        show_table(miss)
        with_missing = list(miss.loc[miss["missing"] > 0, "column"])
        labels = {"Remove rows containing missing values": "drop_rows", "Replace with mean (numeric)": "mean",
                  "Replace with median (numeric)": "median", "Replace with mode (most common value)": "mode",
                  "Replace with a custom value": "custom", "Forward fill": "ffill", "Backward fill": "bfill",
                  "Leave unchanged and flag for review": "flag"}
        cols = st.multiselect("Columns", all_cols, default=with_missing, key=K("mv_cols"))
        label = st.selectbox("Strategy", list(labels), key=K("mv_strategy"))
        custom = st.text_input("Custom value", key=K("mv_custom")) if labels[label] == "custom" else None
        st.caption("Imputing replaces unknown values with estimates. It is applied only when you choose it, and every filled cell is logged.")
        if st.button("Preview", key="prev_missing", disabled=not cols):
            run_stage(lambda: cl.handle_missing(cur, cols, labels[label], custom))

    # ---- duplicates ----------------------------------------------------------------
    with tabs[2]:
        basis = st.radio("Detect duplicates using", ["All columns (exact duplicates)", "Selected columns"], horizontal=True, key=K("dup_basis"))
        subset = None
        if basis.startswith("Selected"):
            subset = st.multiselect("Columns that define a duplicate", all_cols, key=K("dup_cols"))
        keep = st.radio("Keep", ["first", "last"], horizontal=True, key=K("dup_keep"), format_func=lambda s: f"The {s} occurrence")
        try:
            dup = cl.find_duplicates(cur, subset or None) if (subset or basis.startswith("All")) else cur.iloc[0:0]
        except ValueError:
            dup = cur.iloc[0:0]
        st.write(f"**{len(dup):,}** row(s) belong to a duplicate group.")
        if not dup.empty:
            show_table(dup, index=True, height=260)
        if st.button("Preview duplicate removal", key="prev_dups", disabled=basis.startswith("Selected") and not subset):
            run_stage(lambda: cl.handle_duplicates(cur, subset or None, keep))

    # ---- text ----------------------------------------------------------------------
    with tabs[3]:
        st.markdown("**Standardise text**")
        cols = st.multiselect("Columns", all_cols, default=_text_cols(cur, sug, {"name", "text", "categorical"}), key=K("tx_cols"))
        a, b = st.columns(2)
        trim = a.checkbox("Trim leading and trailing whitespace", True, key=K("tx_trim"))
        collapse = b.checkbox("Collapse repeated spaces", True, key=K("tx_coll"))
        case = st.selectbox("Letter case", ["Leave unchanged", "UPPER CASE", "lower case", "Title Case"], key=K("tx_case"))
        remove = st.text_input("Remove these characters (optional)", key=K("tx_rm"), placeholder="e.g. #$%")
        case_value = {"Leave unchanged": None, "UPPER CASE": "upper", "lower case": "lower", "Title Case": "title"}[case]
        if st.button("Preview text standardisation", key="prev_text", disabled=not cols):
            run_stage(lambda: cl.standardise_text(cur, cols, trim, collapse, case_value, remove))
        st.divider()
        st.markdown("**Normalise category labels**")
        mcol = st.selectbox("Column", all_cols, key=K("map_col"))
        values = cur[mcol].dropna().astype(str).str.strip()
        if values.nunique() <= 60:
            st.caption("Distinct values: " + ", ".join(f"{v} ({n})" for v, n in values.value_counts().items()))
        mapping_text = st.text_area("Mapping (one per line: wrong = Right)", key=K("map_text"), height=120, placeholder="human resources = HR\nops = Operations")
        ci = st.checkbox("Ignore case when matching", True, key=K("map_ci"))
        if st.button("Preview label mapping", key="prev_map"):
            mapping = {}
            for line in mapping_text.splitlines():
                if "=" in line:
                    a_, b_ = line.split("=", 1)
                    if a_.strip() and b_.strip():
                        mapping[a_.strip()] = b_.strip()
            run_stage(lambda: cl.map_labels(cur, mcol, mapping, ci))

    # ---- dates ---------------------------------------------------------------------
    with tabs[4]:
        cols = st.multiselect("Date columns", all_cols, default=_text_cols(cur, sug, {"date"}), key=K("dt_cols"))
        choices = {"Use the sidebar date convention": "sidebar", "Day first (DD/MM/YYYY)": "DMY", "Month first (MM/DD/YYYY)": "MDY",
                   "Auto-detect (ambiguous dates are flagged, not guessed)": None}
        choice = st.selectbox("Original date convention", list(choices), key=K("dt_order"))
        order = date_order() if choices[choice] == "sidebar" else choices[choice]
        if cols:
            ev = pd.DataFrame([{"Column": c, **{k.replace("_", " "): v for k, v in date_order_evidence(cur[c]).items()}} for c in cols])
            st.caption("Evidence for the convention (dates like 25/12/2024 can only be day-first; 12/25/2024 only month-first). Ambiguous ones such as 03/04/2024 cannot be decided from the data.")
            show_table(ev)
        if st.button("Preview conversion to YYYY-MM-DD", key="prev_dates", disabled=not cols):
            run_stage(lambda: cl.standardise_dates(cur, cols, order))

    # ---- numbers / phones ----------------------------------------------------------
    with tabs[5]:
        st.markdown("**Convert numeric text to numbers**")
        cols = st.multiselect("Numeric columns", all_cols, default=_text_cols(cur, sug, {"integer", "numeric"}), key=K("nm_cols"))
        a, b, c = st.columns(3)
        thou = {"Comma ( , )": ",", "Dot ( . )": ".", "None": None}[a.selectbox("Thousands separator", ["Comma ( , )", "Dot ( . )", "None"], key=K("nm_thou"))]
        dec = {"Dot ( . )": ".", "Comma ( , )": ","}[b.selectbox("Decimal separator", ["Dot ( . )", "Comma ( , )"], key=K("nm_dec"))]
        curr = c.text_input("Currency symbols to strip", CURRENCY_SYMBOLS, key=K("nm_cur"))
        use_prec = st.checkbox("Round to a fixed number of decimal places", key=K("nm_useprec"))
        prec = int(st.number_input("Decimal places", 0, 8, 2, key=K("nm_prec"))) if use_prec else None
        if st.button("Preview number conversion", key="prev_nums", disabled=not cols):
            run_stage(lambda: cl.standardise_numbers(cur, cols, thou, dec, curr, prec))
        st.divider()
        st.markdown("**Standardise phone numbers**")
        pcols = st.multiselect("Phone columns", all_cols, default=_text_cols(cur, sug, {"phone"}), key=K("ph_cols"))
        a, b = st.columns(2)
        style = a.radio("Format", ["dominant", "digits_only"], horizontal=True, key=K("ph_style"),
                        format_func=lambda s: "Match the column's most common format" if s == "dominant" else "Digits only")
        cc = b.text_input("Country code for numbers missing it (optional)", key=K("ph_cc"), placeholder="91")
        if st.button("Preview phone standardisation", key="prev_phone", disabled=not pcols):
            run_stage(lambda: cl.standardise_phone(cur, pcols, style, cc or None))

    # ---- columns -------------------------------------------------------------------
    with tabs[6]:
        st.markdown("**Clean column names**")
        a, b = st.columns(2)
        snake = a.checkbox("Convert to snake_case", True, key=K("cn_snake"))
        strip = b.checkbox("Remove special characters", True, key=K("cn_strip"))
        if st.button("Preview column-name cleanup", key="prev_names"):
            run_stage(lambda: cl.standardise_column_names(cur, snake, strip))
        st.divider()
        st.markdown("**Rename columns**")
        ed = st.data_editor(pd.DataFrame({"Current name": all_cols, "New name": all_cols}), hide_index=True, disabled=["Current name"], key=K("cn_edit"))
        if st.button("Preview rename", key="prev_rename"):
            run_stage(lambda: cl.rename_columns(cur, dict(zip(ed["Current name"], ed["New name"]))))
        st.divider()
        st.markdown("**Reorder columns**")
        order_pick = st.multiselect("Pick columns in the order you want them first; the rest follow", all_cols, key=K("cn_order"))
        if st.button("Preview reorder", key="prev_reorder", disabled=not order_pick):
            run_stage(lambda: cl.reorder_columns(cur, order_pick))
        st.divider()
        st.markdown("**Convert data type**")
        a, b, c = st.columns(3)
        tcol = a.selectbox("Column", all_cols, key=K("ct_col"))
        ttype = b.selectbox("Convert to", ["string", "integer", "float", "date"], key=K("ct_type"))
        inv = c.selectbox("Unconvertible values", ["abort", "set_missing"], key=K("ct_inv"),
                          format_func=lambda s: "Cancel the conversion" if s == "abort" else "Set to missing (logged)")
        if st.button("Preview type conversion", key="prev_dtype"):
            run_stage(lambda: cl.convert_dtype(cur, tcol, ttype, inv, date_order()))

    # ---- outliers ------------------------------------------------------------------
    with tabs[7]:
        num_cols = [c for c in all_cols if sug[c]["type"] in ("integer", "numeric")]
        if not num_cols:
            st.info("No numeric columns detected. Set a column type on the Syntactic Validation page if one was missed.")
        else:
            cols = st.multiselect("Numeric columns", num_cols, default=num_cols[:1], key=K("ol_cols"))
            kval = st.slider("IQR multiplier (1.5 is the usual rule; 3 finds only extreme values)", 1.0, 3.0, 1.5, 0.5, key=K("ol_k"))
            if cols:
                prev = cl.outlier_preview(cur, cols, kval)
                st.write(f"**{len(prev)}** potential outlier(s) detected.")
                if not prev.empty:
                    show_table(with_row_number(prev).rename(columns={"row_number": "Row"})[["Row", "column", "value", "lower_bound", "upper_bound"]], height=240)
            action = st.selectbox("Action (you must choose one)", ["Retain (do nothing)", "Flag for review", "Remove rows", "Cap at the IQR bounds"],
                                  index=None, placeholder="Choose an action", key=K("ol_action"))
            amap = {"Retain (do nothing)": "retain", "Flag for review": "flag", "Remove rows": "remove", "Cap at the IQR bounds": "cap"}
            st.caption("Outliers can be genuine (a rare but real salary). They are never removed or changed unless you pick Remove or Cap here and approve the preview.")
            if st.button("Preview outlier treatment", key="prev_out", disabled=not (cols and action)):
                run_stage(lambda: cl.handle_outliers(cur, cols, amap[action], kval))

    # ---- compare and history -------------------------------------------------------
    with tabs[8]:
        render_compare(h)


def render_compare(h: TransformationHistory) -> None:
    views = ["Original dataset", "Proposed dataset (pending preview)", "Final cleaned dataset", "Changed cells",
             "Removed records", "Remaining validation errors"]
    view = st.radio("Workspace", views, horizontal=True, key="cmp_view")
    mapping = h.current_to_original
    if view == views[0]:
        show_table(h.original, index=True, height=420)
    elif view == views[1]:
        p = st.session_state.pending
        if not p or p["version"] != h.version:
            st.info("No preview is pending. Preview an operation in one of the tabs and it will appear here.")
        else:
            r = p["result"]
            mask = change_mask(h.current, r.df, {new: old for old, new in r.renames.items()})
            only = st.checkbox("Only rows with changes", True, key="cmp_prop_only")
            styled, _ = highlight_view(r.df, mask, only)
            show_table(styled, index=True, height=420)
    elif view == views[2]:
        mask = change_mask(h.original, h.current, mapping)
        only = st.checkbox("Only rows with changes", True, key="cmp_cur_only")
        styled, n = highlight_view(h.current, mask, only)
        st.caption(f"Cells that differ from the original are highlighted (showing up to 300 rows; {int(mask.to_numpy().sum()):,} changed cells in total).")
        show_table(styled, index=True, height=420)
    elif view == views[3]:
        ch = changed_cells(h.original, h.current, mapping)
        if ch.empty:
            st.info("No cell values differ from the original.")
        else:
            st.caption(f"{len(ch):,} changed cell(s), traced back to the original row.")
            show_table(with_row_number(ch).rename(columns={"row_number": "Row", "column": "Column", "original_value": "Original value", "updated_value": "Updated value"})[["Row", "Column", "Original value", "Updated value"]], height=420)
    elif view == views[4]:
        if not h.removed_ids:
            st.info("No records have been removed.")
        else:
            show_table(h.original.loc[h.removed_ids], index=True, height=420)
    else:
        errors, warns = validation_errors("current")
        for w in warns:
            st.warning(w)
        error_explorer(errors, "cmp_err")

    st.subheader("Transformation log")
    log = h.logger.to_dataframe()
    if log.empty:
        st.caption("No transformations have been applied yet.")
        return
    show_table(h.logger.summary().rename(columns={"timestamp": "Time", "operation": "Operation", "reason": "Reason", "affected_records": "Records affected", "mode": "Mode"}))
    with st.expander(f"Full audit trail ({len(log):,} entries)"):
        show_table(log, height=360)
    st.download_button("Download transformation log (CSV)", log_to_csv(log), file_name="transformation_log.csv", mime="text/csv", key="dl_log_cmp")
    flags = h.flags
    if not flags.empty:
        with st.expander(f"Values flagged for review ({len(flags):,})"):
            show_table(with_row_number(flags), height=300)


# ==========================================================================
# Page: Quality report
# ==========================================================================


def page_quality() -> None:
    page_header("Quality Report", "A transparent 0-100 score, before and after cleaning.")
    require_data("quality")
    h = history()
    b = quality_bundle()
    q0, q1, cmp = b["q0"], b["q1"], b["cmp"]
    for w in b["warnings"]:
        st.warning(w)

    imp = None if q0.overall is None or q1.overall is None else q1.overall - q0.overall
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Original score", fmt_score(q0.overall))
    c2.metric("Current score", fmt_score(q1.overall), None if imp is None else f"{imp:+.2f} pp")
    c3.metric("Errors resolved", f"{cmp['resolved']:,}", help="Original errors that no longer occur, including those that disappeared because their row was removed.")
    c4.metric("Errors unresolved", f"{cmp['unresolved']:,}")
    c5.metric("New issues", f"{cmp['new_count']:,}", help="Issues that did not exist originally but appeared after a transformation.")
    if q1.overall is not None:
        st.progress(min(max(q1.overall / 100, 0.0), 1.0), text=f"Current overall quality: {q1.overall:.1f} / 100")
    if cmp["resolved_by_row_removal"]:
        st.caption(f"{cmp['resolved_by_row_removal']:,} of the resolved errors were resolved only by removing the row; the data behind them is not fixed, just gone.")

    t_dim, t_err, t_how = st.tabs(["Dimension scores", "Resolved and unresolved errors", "How scores are calculated"])
    with t_dim:
        dims = q1.dimensions.copy()
        dims["Before"] = [q0.score_of(d) for d in dims["dimension"]]
        dims["After"] = dims["score"]
        plot = dims.dropna(subset=["After"]).melt(id_vars="dimension", value_vars=["Before", "After"], var_name="When", value_name="Score").dropna(subset=["Score"])
        fig = px.bar(plot, x="dimension", y="Score", color="When", barmode="group", title="Quality by dimension",
                     color_discrete_map={"Before": SLATE, "After": TEAL}, category_orders={"When": ["Before", "After"]})
        fig.update_layout(yaxis=dict(range=[0, 100]), xaxis_title=None)
        show_chart(fig)
        for r in dims.itertuples():
            if r.status == "Evaluated":
                st.progress(float(r.After) / 100, text=f"{r.dimension}: {r.After:.1f} (weight {r.weight})")
            else:
                st.caption(f"{r.dimension}: not applicable (nothing to check in this dataset)")
        show_table(dims.rename(columns={"dimension": "Dimension", "weight": "Weight", "status": "Status", "calculation": "Calculation (current data)"})
                   [["Dimension", "Weight", "Before", "After", "Status", "Calculation (current data)"]])
    with t_err:
        status = cmp["status"]
        if status.empty:
            st.success("No errors were found in the original data.")
        else:
            counts = status.groupby(["category", "status"]).size().reset_index(name="errors")
            fig = px.bar(counts, y="category", x="errors", color="status", orientation="h", title="Original errors by outcome",
                         color_discrete_map={"Resolved": TEAL, "Resolved (row removed)": "#5eead4", "Unresolved": "#b91c1c"})
            fig.update_layout(yaxis=dict(categoryorder="total ascending", title=None))
            show_chart(fig, height=max(260, 34 * counts["category"].nunique() + 120))
            pick = st.multiselect("Show", ["Resolved", "Resolved (row removed)", "Unresolved"], default=["Unresolved"], key="q_status")
            view = status[status["status"].isin(pick)]
            show_table(view[["status", "row_number", "column", "value", "category", "severity", "description"]].rename(
                columns={"status": "Status", "row_number": "Row", "column": "Column", "value": "Original value", "category": "Category", "severity": "Severity", "description": "Description"}), height=360)
        if not cmp["new"].empty:
            with st.expander(f"{len(cmp['new'])} new issue(s) introduced by transformations"):
                show_table(cmp["new"][["row_number", "column", "value", "category", "severity", "description"]])
    with t_how:
        st.markdown(
            "The overall score is a **weighted average of the dimensions that can be evaluated**. "
            "Each dimension is `100 x (1 - bad items / checked items)`, so every number can be checked by hand. "
            "A dimension with nothing to check is excluded and the remaining weights are re-scaled.")
        show_table(pd.DataFrame([
            {"Dimension": "Completeness", "Weight": WEIGHTS["Completeness"], "Bad items": "empty cells", "Checked items": "all cells"},
            {"Dimension": "Uniqueness", "Weight": WEIGHTS["Uniqueness"], "Bad items": "duplicate rows and unique-key violations", "Checked items": "rows"},
            {"Dimension": "Validity", "Weight": WEIGHTS["Validity"], "Bad items": "cells failing type, format, range, allowed-value or pattern rules", "Checked items": "non-empty cells in columns with such rules"},
            {"Dimension": "Consistency", "Weight": WEIGHTS["Consistency"], "Bad items": "cells with mixed formats or capitalisation, or breaking a cross-column rule", "Checked items": "non-empty cells in the columns checked"},
            {"Dimension": "Standardisation", "Weight": WEIGHTS["Standardisation"], "Bad items": "cells with stray whitespace, non-ISO dates, non-plain numbers or odd name casing", "Checked items": "all non-empty cells"},
        ]))
        st.info(ACCURACY_NOTE)
        st.caption("Limits: a cell with several problems counts once per dimension. Validity depends on the rules you configured: a column with no rules is not penalised.")
        st.download_button("Download quality report (Markdown)", _report_bytes(h, b), file_name="quality_report.md", mime="text/markdown", key="dl_report_q")


def _report_bytes(h: TransformationHistory, b: dict) -> bytes:
    return quality_report_markdown(st.session_state.filename, b["q0"], b["q1"], b["cmp"], len(h.original), len(h.current), h.logger.summary())


# ==========================================================================
# Page: Export
# ==========================================================================


def page_export() -> None:
    page_header("Export Dataset", "Download the cleaned data and the evidence of what was done to it.")
    require_data("export")
    h = history()
    b = quality_bundle()
    cmp = b["cmp"]
    stem = Path(st.session_state.filename).stem

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows exported", f"{len(h.current):,}", f"{len(h.original) - len(h.current):,} removed" if len(h.current) != len(h.original) else None, delta_color="off")
    c2.metric("Errors resolved", f"{cmp['resolved']:,}")
    c3.metric("Errors unresolved", f"{cmp['unresolved']:,}")
    c4.metric("Log entries", f"{len(h.logger):,}")
    if not h.can_undo:
        st.info("No transformations have been applied, so the cleaned dataset is identical to the original.")

    with st.expander("Export options"):
        include_id = st.checkbox("Include the original row_id column", value=False, help="Lets you trace every row back to the uploaded file.")
        protect = st.checkbox("CSV: protect against spreadsheet formula injection", value=False,
                              help="Prefixes text that starts with = + - or @ (but is not a plain number) with an apostrophe, so a spreadsheet "
                                   "opening the CSV cannot run it as a formula. Changes those values. The Excel file always stores text as text.")

    st.subheader("Data")
    a, bcol = st.columns(2)
    a.download_button("Cleaned dataset (CSV)", dataset_to_csv(h.current, include_id, protect), file_name=f"{stem}_cleaned.csv", mime="text/csv", type="primary", key="dl_csv")
    bcol.download_button("Cleaned dataset (Excel)", dataset_to_excel(h.current, include_id), file_name=f"{stem}_cleaned.xlsx",
                         mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_xlsx")
    st.subheader("Evidence and configuration")
    a, bcol = st.columns(2)
    a.download_button("Validation error report (CSV)", errors_to_csv(cmp["status"], cmp["new"]), file_name=f"{stem}_validation_errors.csv", mime="text/csv", key="dl_errors")
    st.caption("Status column: Resolved, Resolved (row removed), Unresolved (original errors) and New (introduced later).")
    bcol.download_button("Transformation log (CSV)", log_to_csv(h.logger.to_dataframe()), file_name=f"{stem}_transformation_log.csv", mime="text/csv", key="dl_log")
    a, bcol = st.columns(2)
    a.download_button("Validation schema (JSON)", schema_to_bytes(st.session_state.schema), file_name=f"{stem}_schema.json", mime="application/json", key="dl_schema")
    bcol.download_button("Data quality summary report (Markdown)", _report_bytes(h, b), file_name=f"{stem}_quality_report.md", mime="text/markdown", key="dl_report")

    st.subheader("Preview of the cleaned dataset")
    show_table(h.current.head(100), index=True, height=320)


# ==========================================================================
# Entry point
# ==========================================================================

def page_intelligence():
    page_header("Impact & Schema Lab", "Compare cleaning strategies and detect changes in incoming datasets.")
    require_data("intelligence")
    df = history().current
    a, b = st.tabs(["Transformation simulator", "Schema drift"])
    with a:
        if len(df.columns):
            col = st.selectbox("Column to simulate", list(df.columns), key="impact_col")
            if st.button("Compare missing-value strategies"):
                show_table(compare_strategies(df, col))
                st.caption("Simulation only. Numeric statistics exclude unparseable values. Imputation may distort distributions; deletion may bias the sample.")
    with b:
        baseline = capture_schema(df)
        st.download_button("Save current schema baseline", json.dumps(baseline, indent=2), "baseline.json", "application/json")
        upload = st.file_uploader("Compare against saved baseline", type=["json"], key="drift_baseline")
        if upload:
            try:
                report = schema_drift(json.loads(upload.getvalue()), df)
                if report.empty:
                    st.success("No drift detected by these checks.")
                else:
                    show_table(report)
                st.caption("Types are inferred, mappings are suggestions only; missing-rate threshold is 5 percentage points.")
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                st.error(f"Invalid baseline: {exc}")


PAGE_FUNCTIONS = {
    "Overview": page_overview, "Upload Dataset": page_upload, "Data Profiling": page_profiling,
    "Syntactic Validation": page_syntactic, "Semantic Validation": page_semantic,
    "Cleaning & Transformation": page_cleaning, "Quality Report": page_quality, "Impact & Schema Lab": page_intelligence, "Export Dataset": page_export,
}


def main() -> None:
    st.set_page_config(page_title="DataForge", layout="wide", initial_sidebar_state="expanded")
    css = ROOT / "assets" / "styles.css"
    if css.exists():
        st.markdown(f"<style>{css.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    init_state()
    sidebar()
    if st.session_state.flash:
        st.success(st.session_state.flash)
        st.session_state.flash = None
    try:
        PAGE_FUNCTIONS[st.session_state.page]()
    except Exception as exc:  # last line of defence: show a readable error instead of a stack trace
        if type(exc).__name__ in ("StopException", "RerunException"):
            raise  # Streamlit control-flow exceptions must propagate
        st.error(f"Something went wrong on this page: {exc}")
        with st.expander("Technical details"):
            st.exception(exc)


if __name__ == "__main__":
    main()
