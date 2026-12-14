"""Tests for the quality score, error comparison, ingestion and exports."""
import io

import numpy as np
import pandas as pd
import pytest

from modules import cleaner as C
from modules.audit_logger import TransformationHistory
from modules.exporter import dataset_to_csv, dataset_to_excel, errors_to_csv, log_to_csv, quality_report_markdown
from modules.ingestion import IngestionError, load_dataset
from modules.quality_score import WEIGHTS, compare_errors, compute_quality
from modules.semantic_validator import validate_semantic
from modules.syntactic_validator import combine_errors, validate_syntactic


def frame(**cols):
    df = pd.DataFrame({k: pd.Series(v, dtype=object) for k, v in cols.items()})
    df.index.name = "row_id"
    return df


def errors_for(df, cfg):
    return combine_errors([validate_syntactic(df, cfg), validate_semantic(df, cfg)])


CFG = {"columns": {"Email": {"type": "email"}, "Age": {"type": "integer", "min": 0, "max": 120}, "ID": {"unique": True}}}


class TestScore:
    def test_perfect_data_scores_100(self):
        df = frame(Email=["a@b.com", "c@d.com"], Age=["30", "40"], ID=["1", "2"])
        q = compute_quality(df, errors_for(df, CFG), CFG)
        assert q.overall == 100 and (q.dimensions["score"].dropna() == 100).all()

    def test_completeness_formula(self):
        df = frame(Email=["a@b.com", None, None, "c@d.com"], Age=["1", "2", "3", "4"], ID=["1", "2", "3", "4"])
        q = compute_quality(df, errors_for(df, CFG), CFG)
        assert q.score_of("Completeness") == pytest.approx(100 * (1 - 2 / 12), abs=0.01)   # scores are rounded to 2 dp

    def test_uniqueness_counts_duplicate_rows_and_key_violations(self):
        df = frame(Email=["a@b.com", "a@b.com", "c@d.com", "e@f.com"], Age=["1", "1", "2", "3"], ID=["1", "1", "2", "2"])
        q = compute_quality(df, errors_for(df, CFG), CFG)
        # rows 1 (exact duplicate and repeated ID) and 3 (repeated ID) -> 2 of 4 rows
        assert q.score_of("Uniqueness") == 50

    def test_validity_formula(self):
        df = frame(Email=["a@b.com", "bad", "c@d.com", "e@f.com"], Age=["30", "-5", "40", "abc"], ID=["1", "2", "3", "4"])
        q = compute_quality(df, errors_for(df, CFG), CFG)
        # invalid cells: Email row1, Age row1 (range), Age row3 (non-numeric) = 3 of 8 cells in rule-checked columns
        # (ID is not rule-checked for validity)
        assert q.score_of("Validity") == pytest.approx(100 * (1 - 3 / 8))

    def test_overall_is_the_documented_weighted_average(self):
        df = frame(Email=["a@b.com", "bad", None, "e@f.com"], Age=["30", "-5", "40", "41"], ID=["1", "2", "3", "3"])
        q = compute_quality(df, errors_for(df, CFG), CFG)
        d = q.dimensions[q.dimensions["status"] == "Evaluated"]
        expected = (d["score"] * d["weight"]).sum() / d["weight"].sum()
        assert q.overall == pytest.approx(round(expected, 2))
        assert set(q.dimensions["dimension"]) == set(WEIGHTS)

    def test_dimensions_with_nothing_to_check_are_not_applicable_and_excluded(self):
        df = frame(Note=["hello", "world"])
        cfg = {"columns": {"Note": {"type": "text"}}}
        q = compute_quality(df, errors_for(df, cfg), cfg)
        status = dict(zip(q.dimensions["dimension"], q.dimensions["status"]))
        assert status["Validity"] == "Not applicable" and status["Consistency"] == "Not applicable"
        assert q.overall == 100                      # re-normalised over the evaluated dimensions only
        assert pd.isna(q.score_of("Validity"))

    def test_every_dimension_explains_its_calculation(self):
        df = frame(Email=["a@b.com"], Age=["1"], ID=["1"])
        q = compute_quality(df, errors_for(df, CFG), CFG)
        assert q.dimensions["calculation"].str.len().min() > 10

    def test_score_improves_after_cleaning(self):
        df = frame(Email=["a@b.com", "c@d.com"], Age=["30", "40"], ID=["1", "2"], Name=["  Asha ", "Ben  "])
        cfg = dict(CFG, columns={**CFG["columns"], "Name": {"type": "name"}})
        before = compute_quality(df, errors_for(df, cfg), cfg).overall
        h = TransformationHistory(df); h.apply(C.standardise_text(h.current, ["Name"]))
        after = compute_quality(h.current, errors_for(h.current, cfg), cfg).overall
        assert after > before == pytest.approx(before) and after == 100


class TestCompareErrors:
    def test_resolved_unresolved_and_removed(self):
        df = frame(Email=["bad1", "bad2", "ok@x.com", "  ok@y.com"], Age=["1", "1", "1", "1"], ID=["1", "2", "3", "4"])
        e0 = errors_for(df, CFG)
        h = TransformationHistory(df)
        h.apply(C.standardise_text(h.current, ["Email"]))                       # fixes the whitespace error
        e1 = errors_for(h.current, CFG)
        cmp = compare_errors(e0, e1, h.current.index, h.current_to_original)
        assert cmp["total_original"] == len(e0) == 3
        assert cmp["resolved"] == 1 and cmp["unresolved"] == 2 and cmp["new_count"] == 0

    def test_removed_rows_count_as_resolved_but_are_labelled(self):
        df = frame(Email=["bad", "ok@x.com"], Age=["1", "1"], ID=["1", "2"])
        e0 = errors_for(df, CFG)
        h = TransformationHistory(df)
        keep_only_second = C.OperationResult("Remove", df.iloc[1:].copy(), "test", removed_ids=[0])
        h.apply(keep_only_second)
        cmp = compare_errors(e0, errors_for(h.current, CFG), h.current.index, h.current_to_original)
        assert cmp["resolved"] == 1 and cmp["resolved_by_row_removal"] == 1
        assert cmp["status"]["status"].iloc[0] == "Resolved (row removed)"

    def test_new_errors_introduced_by_a_transformation_are_reported(self):
        df = frame(Email=["a@b.com", "c@d.com"], Age=["30", None], ID=["1", "2"])
        e0 = errors_for(df, CFG)
        h = TransformationHistory(df)
        h.apply(C.handle_missing(h.current, ["Age"], "custom", "999"))           # filled with an out-of-range value
        cmp = compare_errors(e0, errors_for(h.current, CFG), h.current.index, h.current_to_original)
        assert cmp["new_count"] == 1 and cmp["new"]["category"].iloc[0] == "Value out of range"

    def test_matches_errors_across_renamed_columns(self):
        df = frame(Email=["bad", "ok@x.com"], Age=["1", "1"], ID=["1", "2"])
        e0 = errors_for(df, CFG)
        h = TransformationHistory(df)
        h.apply(C.rename_columns(h.current, {"Email": "email_address"}))
        cfg2 = {"columns": {("email_address" if k == "Email" else k): v for k, v in CFG["columns"].items()}}
        cmp = compare_errors(e0, errors_for(h.current, cfg2), h.current.index, h.current_to_original)
        assert cmp["unresolved"] == 1 and cmp["resolved"] == 0 and cmp["new_count"] == 0

    def test_no_original_errors(self):
        df = frame(Email=["a@b.com"], Age=["1"], ID=["1"])
        cmp = compare_errors(errors_for(df, CFG), errors_for(df, CFG), df.index)
        assert cmp["total_original"] == 0 and cmp["resolved"] == 0


# ----------------------------------------------------------------- ingestion
class TestIngestion:
    def test_everything_is_loaded_as_text_so_nothing_is_altered(self):
        raw = b"id,phone,when\n007,0987654321,05/06/2020\n008,1234567890,2020-01-01\n"
        df = load_dataset(raw, "a.csv").df
        assert df["id"].tolist() == ["007", "008"] and df["phone"].iloc[0] == "0987654321"
        assert df["when"].iloc[0] == "05/06/2020"

    def test_row_ids_are_stable(self):
        df = load_dataset(b"a,b\n1,2\n,\n3,4\n", "a.csv").df
        assert list(df.index) == [0, 2] and df.index.name == "row_id"

    def test_whitespace_only_cells_become_missing(self):
        r = load_dataset(b"a,b\nx,   \ny,z\n", "a.csv")
        assert pd.isna(r.df["b"].iloc[0]) and any("whitespace-only" in w for w in r.warnings)
        assert not load_dataset(b"a,b\nx,\ny,z\n", "a.csv").warnings       # a plain empty field is not worth a warning

    def test_delimiter_detection_and_override(self):
        assert load_dataset(b"a;b\n1;2\n", "a.csv").df.shape == (1, 2)
        assert load_dataset(b"a|b\n1|2\n", "a.csv", delimiter="|").df.shape == (1, 2)

    def test_encoding(self):
        raw = "name\nJosé\n".encode("latin-1")
        with pytest.raises(IngestionError, match="decoded"):
            load_dataset(raw, "a.csv", encoding="utf-8")
        assert load_dataset(raw, "a.csv", encoding="latin-1").df["name"].iloc[0] == "José"

    def test_error_messages(self):
        for raw, name, text in [(b"", "a.csv", "empty"), (b"   \n", "a.csv", "empty"), (b"a,b\n", "a.csv", "no data"),
                                (b"x", "a.pdf", "Unsupported"), (b"a,b\n1,2,3,4\n5,6\n", "a.csv", "line 2 has 4 field"),
                                (b"a,b,c\n1,2\n", "a.csv", "line 2 has 2 field")]:
            with pytest.raises(IngestionError, match=text):
                load_dataset(raw, name)

    def test_skip_bad_lines(self):
        r = load_dataset(b"a,b\n1,2\n3,4,5,6\n7,8\n", "a.csv", skip_bad_lines=True)
        assert r.df.values.tolist() == [["1", "2"], ["7", "8"]] and any("line 3" in w for w in r.warnings)

    def test_malformed_rows_are_never_silently_truncated_or_reindexed(self):
        with pytest.raises(IngestionError):
            load_dataset(b"a,b\n1,2,3\n4,5\n", "a.csv")

    def test_na_like_text_is_not_silently_converted_to_missing(self):
        raw = b"code,v,k\nNA,N/A,1\nnull,x,2\n"
        df = load_dataset(raw, "a.csv").df
        assert df["code"].tolist() == ["NA", "null"]
        assert any("placeholder" in w for w in load_dataset(raw, "a.csv").warnings)
        opted = load_dataset(raw, "a.csv", placeholders_as_missing=True).df
        assert opted["code"].isna().tolist() == [True, True] and opted["v"].iloc[1] == "x"

    def test_quotes_embedded_delimiters_bom_and_duplicate_headers(self):
        raw = "\ufeffname,name,note\n\"Lee, Ann\",x,\"multi\nline\"\n".encode("utf-8")
        r = load_dataset(raw, "a.csv")
        assert list(r.df.columns) == ["name", "name_2", "note"] and r.df["name"].iloc[0] == "Lee, Ann"
        assert r.df["note"].iloc[0] == "multi\nline" and any("Duplicate" in w for w in r.warnings)

    def test_blank_lines_keep_row_numbers_aligned_with_the_file(self):
        df = load_dataset(b"a,b\n1,2\n\n3,4\n", "a.csv").df
        assert list(df.index) == [0, 2]            # file line = row_id + 2

    def test_excel_with_sheets(self):
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            pd.DataFrame({"a": ["1", "2"]}).to_excel(w, sheet_name="First", index=False)
            pd.DataFrame({"b": ["x"], "c": ["y"]}).to_excel(w, sheet_name="Second", index=False)
        raw = buf.getvalue()
        r = load_dataset(raw, "book.xlsx", sheet_name="Second")
        assert r.sheet_names == ["First", "Second"] and list(r.df.columns) == ["b", "c"]
        assert list(load_dataset(raw, "book.xlsx").df.columns) == ["a"]
        with pytest.raises(IngestionError):
            load_dataset(b"this is not a zip", "book.xlsx")

    def test_demo_dataset_loads_and_has_expected_shape(self):
        from pathlib import Path
        raw = (Path(__file__).parent.parent / "sample_data" / "dirty_dataset.csv").read_bytes()
        df = load_dataset(raw, "dirty_dataset.csv").df
        assert 100 <= len(df) <= 200 and df.shape[1] == 10 and "Employee ID" in df.columns


# ------------------------------------------------------------------- exporters
class TestExport:
    def test_csv_round_trip_contains_the_actual_data(self):
        df = frame(A=["x", "y"], B=["1", None])
        out = pd.read_csv(io.BytesIO(dataset_to_csv(df)), dtype=str)
        assert out["A"].tolist() == ["x", "y"] and out["B"].isna().tolist() == [False, True]
        assert "row_id" in pd.read_csv(io.BytesIO(dataset_to_csv(df, include_row_id=True))).columns

    def test_excel_round_trip(self):
        df = frame(A=["x", "=SUM(1,1)"], B=["1", "2\x07"])
        raw = dataset_to_excel(df)
        out = pd.read_excel(io.BytesIO(raw), dtype=str)
        assert out["A"].tolist() == ["x", "=SUM(1,1)"] and out["B"].tolist() == ["1", "2"]   # text stays text
        import openpyxl
        cell = openpyxl.load_workbook(io.BytesIO(raw))["Cleaned data"]["A3"]
        assert cell.data_type != "f"                       # never stored as a live formula

    def test_csv_formula_protection_spares_plain_numbers(self):
        df = frame(A=["=1+1", "-5", "+3.5", "@x", "ok"])
        out = pd.read_csv(io.BytesIO(dataset_to_csv(df, protect_formulas=True)), dtype=str)["A"].tolist()
        assert out == ["'=1+1", "-5", "+3.5", "'@x", "ok"]
        assert pd.read_csv(io.BytesIO(dataset_to_csv(df)), dtype=str)["A"].tolist()[0] == "=1+1"

    def test_error_report_distinguishes_resolved_from_unresolved(self):
        df = frame(Email=["bad", "ok@x.com", " ok2@x.com"], Age=["1", "1", "1"], ID=["1", "2", "3"])
        e0 = errors_for(df, CFG)
        h = TransformationHistory(df); h.apply(C.standardise_text(h.current, ["Email"]))
        cmp = compare_errors(e0, errors_for(h.current, CFG), h.current.index, h.current_to_original)
        report = pd.read_csv(io.BytesIO(errors_to_csv(cmp["status"], cmp["new"])))
        assert set(report["status"]) == {"Resolved", "Unresolved"} and len(report) == len(e0)

    def test_log_and_report_have_real_content(self):
        df = frame(Email=["a@b.com"], Age=["1"], ID=["1"], Name=[" x "])
        h = TransformationHistory(df); h.apply(C.standardise_text(h.current, ["Name"]))
        log = pd.read_csv(io.BytesIO(log_to_csv(h.logger.to_dataframe())))
        assert log["original_value"].iloc[0] == " x " and log["updated_value"].iloc[0] == "x"
        cfg = CFG
        q0 = compute_quality(df, errors_for(df, cfg), cfg); q1 = compute_quality(h.current, errors_for(h.current, cfg), cfg)
        cmp = compare_errors(errors_for(df, cfg), errors_for(h.current, cfg), h.current.index, h.current_to_original)
        md = quality_report_markdown("demo.csv", q0, q1, cmp, 1, 1, h.logger.summary()).decode()
        assert "demo.csv" in md and "Standardise text" in md and "Accuracy" in md and "Completeness" in md
