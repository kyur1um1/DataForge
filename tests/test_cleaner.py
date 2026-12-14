"""Tests for cleaning operations, the audit trail and undo/reset."""
import numpy as np
import pandas as pd
import pytest

from modules import cleaner as C
from modules.audit_logger import TransformationHistory, change_mask, changed_cells


def frame(**cols):
    df = pd.DataFrame({k: pd.Series(v, dtype=object) for k, v in cols.items()})
    df.index.name = "row_id"
    return df


def snapshot(df):
    return df.copy(deep=True)


# --------------------------------------------------------------- missing values
class TestMissing:
    def make(self):
        return frame(A=["1", "2", None, "10"], B=["x", None, "x", "y"])

    def test_operations_never_modify_the_input(self):
        df = self.make(); before = snapshot(df)
        for strategy in C.MISSING_STRATEGIES:
            C.handle_missing(df, ["A", "B"], strategy, custom_value="z")
        pd.testing.assert_frame_equal(df, before)

    def test_mean_median_mode_custom(self):
        df = self.make()
        assert C.handle_missing(df, ["A"], "mean").df.loc[2, "A"] == 4.33
        assert C.handle_missing(df, ["A"], "median").df.loc[2, "A"] == 2
        assert C.handle_missing(df, ["B"], "mode").df.loc[1, "B"] == "x"
        assert C.handle_missing(df, ["A"], "custom", "0").df.loc[2, "A"] == "0"

    def test_numeric_strategy_skips_non_numeric_column_with_warning(self):
        r = C.handle_missing(frame(B=["x", None]), ["B"], "mean")
        assert r.is_noop and r.warnings

    def test_fills(self):
        df = frame(A=[None, "1", None, "3"])
        assert list(C.handle_missing(df, ["A"], "ffill").df["A"].fillna("-")) == ["-", "1", "1", "3"]
        assert list(C.handle_missing(df, ["A"], "bfill").df["A"].fillna("-")) == ["1", "1", "3", "3"]
        assert C.handle_missing(df, ["A"], "ffill").warnings          # leading gap cannot be filled

    def test_drop_rows_keeps_original_ids(self):
        r = C.handle_missing(self.make(), ["A", "B"], "drop_rows")
        assert r.removed_ids == [1, 2] and list(r.df.index) == [0, 3]

    def test_flag_leaves_data_unchanged(self):
        df = self.make(); r = C.handle_missing(df, ["A", "B"], "flag")
        pd.testing.assert_frame_equal(r.df, df)
        assert len(r.flagged) == 2 and r.changes.empty

    def test_custom_needs_a_value(self):
        with pytest.raises(ValueError):
            C.handle_missing(self.make(), ["A"], "custom", "")

    def test_bad_inputs(self):
        with pytest.raises(ValueError):
            C.handle_missing(self.make(), ["A"], "invent")
        with pytest.raises(ValueError):
            C.handle_missing(self.make(), ["Nope"], "mean")

    def test_every_filled_cell_is_logged_as_a_change(self):
        r = C.handle_missing(self.make(), ["A"], "median")
        assert list(r.changes["row_id"]) == [2] and pd.isna(r.changes["original_value"].iloc[0])


# ------------------------------------------------------------------- duplicates
class TestDuplicates:
    df = frame(ID=["1", "2", "1", "3", "2"], N=["a", "b", "a", "c", "z"])

    def test_exact_keep_first_and_last(self):
        assert C.handle_duplicates(self.df, keep="first").removed_ids == [2]
        assert C.handle_duplicates(self.df, keep="last").removed_ids == [0]

    def test_by_subset(self):
        assert C.handle_duplicates(self.df, ["ID"], "first").removed_ids == [2, 4]
        assert C.handle_duplicates(self.df, ["ID"], "last").removed_ids == [0, 1]

    def test_find_duplicates_shows_every_member(self):
        assert sorted(C.find_duplicates(self.df, ["ID"]).index) == [0, 1, 2, 4]

    def test_invalid_keep(self):
        with pytest.raises(ValueError):
            C.handle_duplicates(self.df, keep="middle")


# ------------------------------------------------------------------------ text
class TestText:
    def test_trim_collapse_case(self):
        df = frame(N=["  asha   RAO ", None])
        r = C.standardise_text(df, ["N"], case="title")
        assert r.df["N"].iloc[0] == "Asha Rao" and pd.isna(r.df["N"].iloc[1])

    def test_remove_characters(self):
        assert C.standardise_text(frame(N=["a#b$c"]), ["N"], remove_chars="#$").df["N"].iloc[0] == "abc"

    def test_title_case_keeps_possessives(self):
        assert C.standardise_text(frame(N=["john's CAR"]), ["N"], case="title").df["N"].iloc[0] == "John's Car"

    def test_no_op_when_already_clean(self):
        assert C.standardise_text(frame(N=["Asha"]), ["N"]).is_noop

    def test_label_mapping_is_case_insensitive_and_leaves_unmapped_alone(self):
        df = frame(D=["HR", "human resources", "Human Resources ", "Legal", None])
        r = C.map_labels(df, "D", {"human resources": "HR"})
        assert list(r.df["D"].fillna("-")) == ["HR", "HR", "HR", "Legal", "-"]

    def test_mapping_required(self):
        with pytest.raises(ValueError):
            C.map_labels(frame(D=["a"]), "D", {})


# ------------------------------------------------------------------------ dates
class TestDates:
    df = frame(D=["2024-01-05", "15/03/2024", "03/04/2024", "31/02/2024", None])

    def test_ambiguous_and_invalid_are_flagged_and_untouched(self):
        r = C.standardise_dates(self.df, ["D"])
        assert list(r.df["D"].fillna("-")) == ["2024-01-05", "2024-03-15", "03/04/2024", "31/02/2024", "-"]
        assert sorted(r.flagged["row_id"]) == [2, 3]

    def test_user_convention(self):
        assert C.standardise_dates(self.df, ["D"], "DMY").df["D"].iloc[2] == "2024-04-03"
        assert C.standardise_dates(self.df, ["D"], "MDY").df["D"].iloc[2] == "2024-03-04"


# ---------------------------------------------------------------------- numbers
class TestNumbers:
    def test_conversion_and_flags(self):
        df = frame(S=["₹65,000", "1,200.50", "abc", "70", None])
        r = C.standardise_numbers(df, ["S"])
        assert list(r.df["S"].fillna("-")) == [65000, 1200.5, "abc", 70, "-"]
        assert len(r.changes) == 2          # "70" -> 70 only changes the type, not the value, so it is not logged
        assert list(r.flagged["row_id"]) == [2]

    def test_precision(self):
        assert C.standardise_numbers(frame(S=["1.23456"]), ["S"], precision=2).df["S"].iloc[0] == 1.23
        assert C.standardise_numbers(frame(S=["2.6"]), ["S"], precision=0).df["S"].iloc[0] == 3

    def test_never_fabricates_values_for_invalid_text(self):
        r = C.standardise_numbers(frame(S=["12abc"]), ["S"])
        assert r.df["S"].iloc[0] == "12abc"


class TestPhones:
    df = frame(P=["+91 98765 43210", "+91 91234 56789", "9876543211", "98765-43212", "12345", None])

    def test_dominant_format_only_when_reliable(self):
        r = C.standardise_phone(self.df, ["P"], default_country_code="91")
        out = list(r.df["P"].fillna("-"))
        assert out[2] == "+91 98765 43211" and out[3] == "+91 98765 43212"
        assert out[4] == "12345"                      # too short to be a phone: untouched and flagged
        assert 4 in set(r.flagged["row_id"])

    def test_without_country_code_nothing_is_invented(self):
        r = C.standardise_phone(self.df, ["P"])
        assert r.df["P"].iloc[2] == "9876543211"

    def test_digits_only(self):
        assert C.standardise_phone(self.df, ["P"], "digits_only").df["P"].iloc[0] == "+919876543210"

    def test_bad_style(self):
        with pytest.raises(ValueError):
            C.standardise_phone(self.df, ["P"], "fancy")


# ---------------------------------------------------------------------- columns
class TestColumns:
    def test_snake_case_and_uniqueness(self):
        df = frame(**{"Full Name": ["a"], "full_name": ["b"], "Date Of Birth": ["c"]})
        r = C.standardise_column_names(df)
        assert list(r.df.columns) == ["full_name", "full_name_2", "date_of_birth"]
        assert r.renames == {"Full Name": "full_name", "full_name": "full_name_2", "Date Of Birth": "date_of_birth"}

    def test_already_clean_raises(self):
        with pytest.raises(ValueError):
            C.standardise_column_names(frame(a=["1"]))

    def test_rename_validation(self):
        df = frame(A=["1"], B=["2"])
        assert list(C.rename_columns(df, {"A": "Alpha"}).df.columns) == ["Alpha", "B"]
        with pytest.raises(ValueError):
            C.rename_columns(df, {"A": "B"})                   # duplicate name
        with pytest.raises(ValueError):
            C.rename_columns(df, {"A": "A"})                   # nothing changed

    def test_reorder(self):
        df = frame(A=["1"], B=["2"], C=["3"])
        assert list(C.reorder_columns(df, ["C", "A"]).df.columns) == ["C", "A", "B"]
        with pytest.raises(ValueError):
            C.reorder_columns(df, ["A", "B", "C"])

    def test_convert_dtype_aborts_rather_than_losing_values(self):
        df = frame(A=["1", "2", "x"])
        r = C.convert_dtype(df, "A", "integer", "abort")
        pd.testing.assert_frame_equal(r.df, df)
        assert r.warnings and len(r.flagged) == 1

    def test_convert_dtype_set_missing_is_logged(self):
        r = C.convert_dtype(frame(A=["1", "2", "x"]), "A", "integer", "set_missing")
        assert str(r.df["A"].dtype) == "Int64" and pd.isna(r.df["A"].iloc[2])
        assert list(r.changes["original_value"]) == ["x"]

    def test_convert_to_float_and_date(self):
        assert C.convert_dtype(frame(A=["1.5", None]), "A", "float").df["A"].iloc[0] == 1.5
        assert C.convert_dtype(frame(D=["15/03/2024"]), "D", "date").df["D"].iloc[0] == "2024-03-15"

    def test_integer_conversion_rejects_decimals(self):
        assert C.convert_dtype(frame(A=["1.5"]), "A", "integer").warnings


# --------------------------------------------------------------------- outliers
class TestOutliers:
    df = frame(V=["10", "11", "12", "13", "14", "15", "500", "x"])

    def test_requires_an_explicit_valid_action(self):
        with pytest.raises(ValueError):
            C.handle_outliers(self.df, ["V"], "delete")

    def test_retain_changes_nothing(self):
        assert C.handle_outliers(self.df, ["V"], "retain").is_noop

    def test_flag_changes_nothing_but_reports(self):
        r = C.handle_outliers(self.df, ["V"], "flag")
        pd.testing.assert_frame_equal(r.df, self.df)
        assert list(r.flagged["row_id"]) == [6]

    def test_remove_and_cap(self):
        assert C.handle_outliers(self.df, ["V"], "remove").removed_ids == [6]
        capped = C.handle_outliers(self.df, ["V"], "cap")
        assert float(capped.df["V"].iloc[6]) == pytest.approx(19.0)     # Q3 (14.5) + 1.5 x IQR (3)
        assert capped.df["V"].iloc[7] == "x"                            # invalid entry untouched

    def test_small_samples_are_skipped_with_warning(self):
        r = C.handle_outliers(frame(V=["1", "2", "3"]), ["V"], "remove")
        assert r.warnings and not r.removed_ids

    def test_preview_lists_outliers(self):
        assert list(C.outlier_preview(self.df, ["V"])["row_id"]) == [6]


# ------------------------------------------------------------ apply_suggestions
class TestApplySuggestions:
    def errors(self, rows):
        return pd.DataFrame(rows, columns=["row_id", "column", "value", "category", "suggestion"])

    def test_applies_only_selected_categories_and_matching_values(self):
        df = frame(N=[" a ", "B", "c"])
        errs = self.errors([(0, "N", " a ", "Extra whitespace", "a"), (1, "N", "B", "Inconsistent capitalisation", "b"),
                            (2, "N", "stale value", "Extra whitespace", "zzz")])
        r = C.apply_suggestions(df, errs, ["Extra whitespace"])
        assert list(r.df["N"]) == ["a", "B", "c"]                      # row 1 not selected, row 2 value changed since

    def test_conflicting_suggestions_are_skipped(self):
        df = frame(N=["x"])
        errs = self.errors([(0, "N", "x", "Inconsistent capitalisation", "X"), (0, "N", "x", "Pattern mismatch", "Y")])
        r = C.apply_suggestions(df, errs)
        assert r.df["N"].iloc[0] == "x" and r.warnings

    def test_whitespace_fix_defers_to_more_complete_suggestion(self):
        df = frame(N=[" dev patel "])
        errs = self.errors([(0, "N", " dev patel ", "Extra whitespace", "dev patel"),
                            (0, "N", " dev patel ", "Inconsistent capitalisation", "Dev Patel")])
        assert C.apply_suggestions(df, errs).df["N"].iloc[0] == "Dev Patel"

    def test_nothing_to_apply(self):
        with pytest.raises(ValueError):
            C.apply_suggestions(frame(N=["a"]), self.errors([]))


# --------------------------------------------------------- history / audit trail
class TestHistory:
    def make(self):
        df = frame(Name=[" asha ", "Ben", "Ben"], Age=["30", None, None])
        return TransformationHistory(df)

    def test_original_is_preserved_through_apply_undo_and_reset(self):
        h = self.make(); original = snapshot(h.original)
        h.apply(C.standardise_text(h.current, ["Name"], case="upper"))
        h.apply(C.handle_duplicates(h.current))
        pd.testing.assert_frame_equal(h.original, original)
        assert list(h.current.index) == [0, 1]                     # row ids are stable, not renumbered
        h.undo(); h.undo()
        pd.testing.assert_frame_equal(h.current, original)
        h.apply(C.handle_missing(h.current, ["Age"], "custom", "0")); h.reset()
        assert len(h.logger) == 0 and not h.can_undo
        pd.testing.assert_frame_equal(h.current, original)

    def test_log_entries_have_all_required_fields(self):
        h = self.make()
        h.apply(C.standardise_text(h.current, ["Name"], case="upper"), mode="user-approved")
        row = h.logger.to_dataframe().iloc[0]
        assert row["operation"] == "Standardise text" and row["target_column"] == "Name" and row["row_id"] == 0
        assert row["original_value"] == " asha " and row["updated_value"] == "ASHA"
        assert row["mode"] == "user-approved" and row["affected_records"] == 3 and row["reason"] and row["timestamp"]

    def test_removed_rows_and_renames_are_logged(self):
        h = self.make()
        h.apply(C.handle_duplicates(h.current)); h.apply(C.rename_columns(h.current, {"Age": "years"}))
        log = h.logger.to_dataframe()
        assert (log["updated_value"] == "(row removed)").sum() == 1
        assert log[log["target_column"] == "(column header)"].iloc[0]["updated_value"] == "years"
        assert h.removed_ids == [2] and h.current_to_original["years"] == "Age"

    def test_undo_restores_names_and_log(self):
        h = self.make(); h.apply(C.rename_columns(h.current, {"Age": "years"}))
        n = len(h.logger); h.undo()
        assert "Age" in h.current.columns and h.current_to_original == {"Name": "Name", "Age": "Age"} and len(h.logger) < n

    def test_stale_preview_is_rejected(self):
        h = self.make()
        stale = C.standardise_text(h.current, ["Name"], case="upper"); version = h.version
        h.apply(C.standardise_text(h.current, ["Name"], case="lower"))
        with pytest.raises(ValueError, match="changed after this preview"):
            h.apply(stale, expected_version=version)

    def test_noop_cannot_be_applied(self):
        h = self.make()
        with pytest.raises(ValueError):
            h.apply(C.standardise_text(frame(A=["x"]), ["A"]))

    def test_flag_only_operation_is_logged_without_changing_data(self):
        h = self.make(); before = snapshot(h.current)
        h.apply(C.handle_missing(h.current, ["Age"], "flag"))
        pd.testing.assert_frame_equal(h.current, before)
        assert len(h.flags) == 2 and "flagged" in h.logger.to_dataframe().iloc[-1]["updated_value"]

    def test_undo_with_nothing_raises(self):
        with pytest.raises(ValueError):
            self.make().undo()

    def test_changed_cells_and_mask_follow_renames(self):
        h = self.make()
        h.apply(C.rename_columns(h.current, {"Name": "full_name"}))
        h.apply(C.standardise_text(h.current, ["full_name"], case="upper"))
        ch = changed_cells(h.original, h.current, h.current_to_original)
        assert set(ch["row_id"]) == {0, 1, 2} and set(ch["column"]) == {"full_name"}
        mask = change_mask(h.original, h.current, h.current_to_original)
        assert mask["full_name"].all() and not mask["Age"].any()

    def test_summary_has_one_row_per_operation(self):
        h = self.make()
        h.apply(C.standardise_text(h.current, ["Name"], case="upper")); h.apply(C.handle_duplicates(h.current))
        assert list(h.logger.summary()["operation"]) == ["Standardise text", "Remove duplicates"]
