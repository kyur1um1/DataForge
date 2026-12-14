# DataForge

**A local data quality and standardisation platform.** Upload a CSV or Excel file, profile it, find syntactic and semantic errors, clean it with previewed and reversible operations, and export the cleaned data together with a full audit trail and a transparent quality score.

Built with Python, Pandas, NumPy, Streamlit, Plotly and OpenPyXL. Everything runs on your machine; uploaded data is never sent anywhere.

> **Status.** The processing engine (`modules/`) is covered by 161 automated tests that pass. The Streamlit interface (`app.py`) was exercised with a mock Streamlit harness (every page, every preview/apply/undo/reset button, the rule builders) but **has not been run in a real browser**, because Streamlit and Plotly could not be installed in the build environment. Expect to fix small visual or widget issues on your first run. See [Known limitations](#known-limitations).

---

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Click **Try demo dataset** on the Overview page to explore with 158 synthetic employee records and a matching validation schema.

Run the tests:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Regenerate the demo data (deterministic, fixed seed): `python sample_data/generate_dirty_dataset.py`

Tested with Python 3.13 and pandas 3.0. `requirements.txt` allows pandas 2.2+, but that combination was not tested.

---

## Features

| Stage | What it does |
|---|---|
| **Upload** | CSV, TSV, XLSX. Choose worksheet, delimiter, encoding. Malformed lines fail loudly (or are skipped on request). Shows size, rows, columns, inferred types, memory, preview. |
| **Profiling** | Missing values, duplicates, unique counts, completeness, type distribution, min/max/mean/median/std, IQR outliers, format-pattern inconsistencies, mixed-type columns, per-column inspector, interactive charts. |
| **Syntactic validation** | Email, phone, date, numeric, integer, postal code, name, categorical, whitespace, invalid/invisible characters, mandatory fields, custom regex. Column types are *suggested* from names and values, and you confirm or override them. |
| **Semantic validation** | Rule builder: type, min/max, date limits, allowed values (+ label corrections), required, unique, regex, severity, cross-column comparison (with offsets such as "+18 years") and arithmetic checks (`total = qty x price` within a tolerance). Schemas import/export as JSON. |
| **Cleaning** | Missing-value treatment (8 strategies), duplicates, text/label standardisation, ISO dates, numbers and phones, column renaming/reordering/type conversion, IQR outlier retain/flag/remove/cap, and one-click acceptance of validator suggestions. |
| **Compare and history** | Original, proposed, final, changed cells (highlighted), removed rows, remaining errors. Undo, reset, full audit trail. |
| **Quality report** | 0-100 score from five dimensions, before and after, with the arithmetic shown. Resolved vs unresolved errors. |
| **Export** | Cleaned CSV and Excel, error report (status: Resolved / Resolved (row removed) / Unresolved / New), transformation log, schema JSON, Markdown summary report. |

### Design principles

- **The original is never modified.** Operations run on a working copy; `TransformationHistory.original` is read-only by convention and verified by tests.
- **Nothing is silently invented.** Ambiguous dates, invalid numbers and non-phones are flagged and left alone. Imputation only happens when you choose it, and every filled cell is logged.
- **Preview, then apply.** Each operation shows changed cells, removed rows and flagged values first. A preview computed on older data is rejected as stale.
- **Rules are data, not code.** Schemas are JSON; comparison operators come from a fixed allow-list. There is no `eval`/`exec` anywhere.
- **Stable row identity.** Rows keep their original `row_id` for life, so every log entry traces to the uploaded file. Spreadsheet row = `row_id + 2`.
- **Everything loads as text.** `007` stays `007`, and `05/06/2020` is not silently reinterpreted. Conversion is an explicit, logged step.

---

## Architecture

```
DataForge/
├── app.py                    Streamlit UI only: one function per page
├── modules/                  All logic; no Streamlit imports
│   ├── ingestion.py          read CSV/XLSX safely as text, stable row ids
│   ├── standardiser.py       pure parsers: dates, numbers, text case, snake_case
│   ├── profiler.py           profiling, IQR, type inference, format patterns
│   ├── syntactic_validator.py  per-value structure checks + type suggestion
│   ├── semantic_validator.py   schema, column rules, cross-column rules
│   ├── cleaner.py            operations returning OperationResult (pure functions)
│   ├── audit_logger.py       TransformationHistory: log, undo stack, reset
│   ├── quality_score.py      dimension scores, resolved/unresolved comparison
│   └── exporter.py           bytes for every download
├── assets/styles.css         navy sidebar, light workspace, teal accent
├── sample_data/              dirty_dataset.csv, validation_schema.json, generator
├── tests/                    161 tests
└── .streamlit/config.toml    theme, upload size, telemetry off
```

### Data flow

```
upload bytes ──> ingestion.load_dataset ──> original DataFrame (text, index = row_id)
                                                   │
                                   TransformationHistory(original)
                                   ├─ original   (never changed)
                                   ├─ current    (working copy)
                                   ├─ logger     (cell-level audit trail)
                                   └─ undo stack (snapshots)
                                                   │
 validators(current, schema) ──> error table ──> quality_score ──> charts / reports
                                                   │
 cleaner.operation(current, params) ──> OperationResult ──(user approves)──> history.apply
```

An `OperationResult` carries the proposed DataFrame plus `changes`, `removed_ids`, `flagged` and `renames`. The UI renders that as a preview; only `history.apply()` adopts it and writes the audit entries. That separation is what makes preview, undo and the audit trail simple.

### Error table

Every validator returns the same columns: `row_id, row_number, column, value, category, description, severity, suggestion, dimension, source`. Because the format is uniform, the explorer, quality score, comparison and export all work on one structure.

---

## Algorithms

### Syntactic validation (`syntactic_validator.py`)

Checks are vectorised over whole columns. For each column the engine resolves a **rule** (your schema wins over the suggestion), then runs:

1. *Mandatory*: empty values in required columns.
2. *Whitespace*: `value != trimmed-and-collapsed value`. The suggestion is the trimmed text. Later checks use the trimmed value, so one problem is not reported twice.
3. *Invalid characters*: control, zero-width and replacement characters.
4. *Type checks*
   - **email**: full-match regex (local part, `@`, domain labels, TLD of 2+ letters), no `..`, max 254 characters.
   - **phone**: only digits, spaces and `+-().`, with 7-15 digits. Valid numbers are then compared to the column's most common *shape* (digits -> `9`): a minority shape is "inconsistent" and gets a suggestion only if the digits fit the dominant shape exactly.
   - **date**: parsed with `standardiser.parse_dates` (below). Invalid, ambiguous, inconsistent-format and non-ISO dates are separate categories. The suggestion is the ISO date.
   - **numeric/integer**: strict number parser. Currency symbols, thousands separators (western and Indian grouping), and `(500)` negatives are accepted; `12abc` or `1,2,3` are invalid.
   - **name**: letters, spaces and `. ' -` only; capitalisation compared to the column's majority style (upper/lower/proper).
   - **categorical**: labels that differ only by case are grouped; the most common spelling (or your approved value) is suggested.
   - **postal code**: per-country regex (IN, US, UK, CA, generic).
5. *Custom regex*: the whole value must match. A suggestion is offered only if a simple transformation (upper, lower, strip spaces) makes it match.

**Type suggestion** combines a name hint (`e-?mail`, `phone|mobile`, `date|dob|birth`, ...) with a value test on a 500-row sample (e.g. "phone" needs at least half the values to contain 7+ digits). A name alone is never trusted.

**Date parsing.** Year-first dates are unambiguous. For `a/b/YYYY`: if only one of day-first and month-first is possible (`25/12/2024`), it is used; if both are possible and `a != b` (`03/04/2024`), the date is **ambiguous**: it is left unparsed unless you declare a convention. Impossible dates (`31/02/2024`) and years outside 1678-2261 (a pandas limit) are invalid.

### Semantic validation (`semantic_validator.py`)

Rules are validated before use (`schema_problems`): known types and severities, numeric bounds, regex compiles and is under 300 characters, operators from `{<, <=, >, >=, ==, !=}`, no unknown keys.

- **Range**: `min`/`max` for numbers, `min_date`/`max_date` (or `"today"`) for dates. Unparseable values are not range violations; that is the syntactic validator's job.
- **Allowed values**: matched case-insensitively unless `case_sensitive`. A correction is suggested only through *your* `value_map`, never guessed.
- **Unique**: repeated values after the first occurrence are flagged, naming the row of the first.
- **Compare**: `left <op> right (+ offset)` for two date or two numeric columns. Offsets in days or years use `pd.DateOffset`. Rows where either side is unparseable are skipped (already reported elsewhere).
- **Arithmetic**: `target` vs `sum | product | difference` of operand columns, within an absolute or relative tolerance.

### Quality score (`quality_score.py`)

`dimension = 100 x (1 - bad / checked)`; `overall = sum(score x weight) / sum(weight)` over evaluated dimensions.

| Dimension | Weight | Bad | Checked |
|---|---|---|---|
| Completeness | 25 | empty cells | all cells |
| Uniqueness | 15 | duplicate rows + unique-key violations | rows |
| Validity | 30 | cells failing type/format/range/allowed/pattern rules | non-empty cells in rule-checked columns |
| Consistency | 15 | mixed formats/capitalisation, cross-column violations | non-empty cells in those columns |
| Standardisation | 15 | stray whitespace, non-ISO dates, non-plain numbers, odd name case | all non-empty cells |

A dimension with nothing to check is **Not applicable** and its weight is redistributed. *Accuracy* is not scored: without a trusted reference dataset it cannot be measured.

"Resolved" means the same (row, column, category) no longer occurs. Errors that vanish only because the row was deleted are labelled **Resolved (row removed)**, since the data was removed rather than fixed. Issues that appear *after* a transformation (e.g. imputing an out-of-range value) are reported as **New**.

---

## Demo dataset

`sample_data/dirty_dataset.csv`: 158 rows, 10 columns, fully synthetic (fixed seed). It contains missing values, 6 exact duplicates and 2 reused Employee IDs, invalid emails, negative/absurd/text ages, mixed date formats (including impossible and ambiguous dates), joining dates before birth or before age 18, inconsistent department names, whitespace, mixed capitalisation, currency-formatted/decimal/negative/text salaries, and several phone formats.

With the bundled schema, the original data yields **262 issues** (71 high, 73 medium, 118 low) and a quality score of **94.7**. Applying the validators' suggested corrections and a few other operations raised it to about **98.5** in testing. Many problems (negative ages, joining dates before birth, invalid emails) are deliberately left for you to decide; they are never auto-corrected.

---

## Known limitations

- **UI not verified in a real browser.** Only a mock harness was used (see Status). Layout, CSS selectors for the sidebar navigation, and Plotly chart options in particular are unverified.
- **pandas versions.** Tested on pandas 3.0 only.
- **Memory.** The whole dataset and up to 25 undo snapshots are held in memory. Fine for hundreds of thousands of rows, but not for multi-GB files.
- **Heuristics.** Type suggestion and "inconsistent format" detection are heuristics. Small samples can mislead; override them when they are wrong.
- **Names.** Title case cannot know `McDonald` or `O'Brien` (these become `Mcdonald`, `O'brien`).
- **Phones.** Validation is structural (7-15 digits), not per-country numbering plans.
- **Dates.** Year range 1678-2261; no time zones; time-of-day is discarded when standardising to `YYYY-MM-DD`.
- **Scoring.** Validity only covers columns that have rules; unconfigured columns are not penalised. A cell with several problems counts once per dimension.
- **Reordering columns and type conversions** produce audit entries at column level, not per cell.
- **Excel input** is read as text via pandas, so numeric/date cells arrive as their text form (e.g. `45000`, `2024-01-05 00:00:00`).

## Ideas for future work

Per-country phone/postal rules; fuzzy matching to suggest label mappings; a rule library; streaming/chunked processing for large files; a command-line mode using the same `modules/`; saving and replaying a cleaning pipeline as JSON; Streamlit `AppTest` UI tests.

## Licence

Portfolio project; add the licence of your choice.

## Intelligence upgrade

The Impact & Schema Lab compares flag-only, mean, median, mode and row deletion on a selected column without changing the dataset. Numeric summaries exclude unparseable values and use population standard deviation. Save a schema baseline as JSON and upload it against another dataset to identify missing/added columns, inferred type changes and missing-rate changes of at least five percentage points. Suggested mappings are advisory only. Cleaning previews now include heuristic risk classification, explicit high-risk acknowledgement and before/after statistics. These are not calibrated confidence estimates. Existing semantic schemas remain the mechanism for domain rules. The upgrade does not yet implement branching histories, domain profile libraries, database connectors or purpose-specific readiness scores. Core tests pass; browser UI has not been tested in the review environment.
