"""Tests for parsing helpers and the syntactic and semantic validators."""
import json

import numpy as np
import pandas as pd
import pytest

from modules.profiler import infer_column_type, iqr_bounds, outlier_mask
from modules.semantic_validator import (
    SchemaError, load_schema, rename_columns_in_schema, schema_missing_columns, schema_problems, validate_semantic,
)
from modules.standardiser import date_order_evidence, parse_dates, parse_numeric, to_snake_case
from modules.syntactic_validator import suggest_column_types, validate_syntactic


def S(values, name="x"):
    return pd.Series(values, name=name, dtype=object)


def frame(**cols):
    return pd.DataFrame({k: pd.Series(v, dtype=object) for k, v in cols.items()})


def cats(errors, category):
    return errors[errors["category"] == category]


# ---------------------------------------------------------------- parse_dates
class TestParseDates:
    def test_iso_and_common_formats(self):
        r = parse_dates(S(["2024-03-15", "15/03/2024", "15 Mar 2024", "March 15, 2024", "2024/3/5"]))
        assert (r["status"] == "ok").all()
        assert list(r["parsed"].dt.strftime("%Y-%m-%d")) == ["2024-03-15"] * 4 + ["2024-03-05"]

    def test_ambiguous_dates_are_flagged_not_guessed(self):
        r = parse_dates(S(["03/04/2024"]))
        assert r["status"].iloc[0] == "ambiguous"
        assert pd.isna(r["parsed"].iloc[0])

    def test_user_convention_resolves_ambiguity(self):
        assert parse_dates(S(["03/04/2024"]), "DMY")["parsed"].iloc[0] == pd.Timestamp("2024-04-03")
        assert parse_dates(S(["03/04/2024"]), "MDY")["parsed"].iloc[0] == pd.Timestamp("2024-03-04")

    def test_unambiguous_numeric_dates_need_no_convention(self):
        r = parse_dates(S(["25/12/2024", "12/25/2024", "05/05/2024"]))
        assert list(r["parsed"].dt.strftime("%Y-%m-%d")) == ["2024-12-25", "2024-12-25", "2024-05-05"]

    def test_impossible_and_garbage_dates_are_invalid(self):
        r = parse_dates(S(["31/02/2024", "not a date", "1990-13-45", "00/00/0000"]))
        assert (r["status"] == "invalid").all()

    def test_missing_values(self):
        assert list(parse_dates(S([None, "", "  "]))["status"]) == ["missing"] * 3

    def test_invalid_order_argument(self):
        with pytest.raises(ValueError):
            parse_dates(S(["2024-01-01"]), "YMD")

    def test_order_evidence_counts(self):
        ev = date_order_evidence(S(["25/12/2024", "12/25/2024", "03/04/2024", "05/05/2024"]))
        assert ev == {"day_first_only": 1, "month_first_only": 1, "ambiguous": 1}


# -------------------------------------------------------------- parse_numeric
class TestParseNumeric:
    @pytest.mark.parametrize("text,value", [
        ("1,200", 1200), ("₹ 65,000", 65000), ("1,23,456.50", 123456.5), ("(500)", -500), ("-3.5", -3.5),
        ("$1,234,567", 1234567), ("Rs. 50,000", 50000), ("42", 42),
    ])
    def test_valid(self, text, value):
        r = parse_numeric(S([text]))
        assert r["status"].iloc[0] == "ok" and r["value"].iloc[0] == pytest.approx(value)

    @pytest.mark.parametrize("text", ["abc", "12abc", "1,2,3", "N/A", "1,23", "--5", "1.2.3"])
    def test_invalid_is_never_coerced(self, text):
        r = parse_numeric(S([text]))
        assert r["status"].iloc[0] == "invalid" and np.isnan(r["value"].iloc[0])

    def test_european_separators(self):
        r = parse_numeric(S(["1.234,50"]), thousands=".", decimal=",")
        assert r["value"].iloc[0] == pytest.approx(1234.5)

    def test_same_separators_rejected(self):
        with pytest.raises(ValueError):
            parse_numeric(S(["1"]), thousands=",", decimal=",")

    def test_missing(self):
        assert list(parse_numeric(S([None, ""]))["status"]) == ["missing", "missing"]


def test_snake_case():
    assert to_snake_case("Employee ID") == "employee_id"
    assert to_snake_case("DateOfBirth") == "date_of_birth"
    assert to_snake_case("  Joining Date (YYYY) ") == "joining_date_yyyy"
    assert to_snake_case("2nd Phone") == "col_2nd_phone"
    assert to_snake_case("###") == "column"


# ----------------------------------------------------------- syntactic checks
class TestSyntactic:
    def test_email(self):
        df = frame(Email=["ok@example.com", "a.b+tag@mail.co.uk", "bad@", "no-at.com", "a@@b.com", "x@y", "has space@a.com", None])
        e = validate_syntactic(df, {"columns": {"Email": {"type": "email"}}})
        bad = cats(e, "Invalid email format")
        assert sorted(bad["row_id"]) == [2, 3, 4, 5, 6]          # the missing value is not an "invalid email"
        assert set(bad["severity"]) == {"High"}

    def test_row_number_is_spreadsheet_row(self):
        df = frame(Email=["ok@example.com", "bad"])
        e = validate_syntactic(df, {"columns": {"Email": {"type": "email"}}})
        assert e["row_id"].iloc[0] == 1 and e["row_number"].iloc[0] == 3

    def test_phone_invalid_and_inconsistent_with_suggestion(self):
        df = frame(Phone=["+91 98765 43210", "+91 91234 56789", "+91 90000 00001", "9876543210", "12345", "98765abc"])
        e = validate_syntactic(df, {"columns": {"Phone": {"type": "phone"}}})
        assert sorted(cats(e, "Invalid phone number")["row_id"]) == [4, 5]
        inc = cats(e, "Inconsistent phone format")
        assert list(inc["row_id"]) == [3] and inc["suggestion"].iloc[0] is np.nan or pd.isna(inc["suggestion"].iloc[0])

    def test_phone_suggestion_when_digit_count_matches(self):
        df = frame(Phone=["+91 98765 43210", "+91 91234 56789", "+919000000001"])
        e = validate_syntactic(df, {"columns": {"Phone": {"type": "phone"}}})
        assert cats(e, "Inconsistent phone format")["suggestion"].iloc[0] == "+91 90000 00001"

    def test_whitespace_with_suggestion(self):
        df = frame(Name=["  Asha  Rao ", "Ben Lee", "Ben Lee "])
        e = validate_syntactic(df, {"columns": {"Name": {"type": "text"}}})
        ws = cats(e, "Extra whitespace")
        assert sorted(ws["row_id"]) == [0, 2]
        assert dict(zip(ws["row_id"], ws["suggestion"])) == {0: "Asha Rao", 2: "Ben Lee"}

    def test_dates_inconsistent_and_invalid(self):
        df = frame(D=["2024-01-15", "2024-02-20", "2024-03-25", "26/04/2024", "31/02/2024", "03/04/2024"])
        e = validate_syntactic(df, {"columns": {"D": {"type": "date"}}})
        assert list(cats(e, "Inconsistent date format")["suggestion"]) == ["2024-04-26"]
        assert list(cats(e, "Invalid date")["row_id"]) == [4]
        assert list(cats(e, "Ambiguous date")["row_id"]) == [5]

    def test_date_convention_changes_ambiguity(self):
        df = frame(D=["2024-01-15", "03/04/2024"])
        e = validate_syntactic(df, {"columns": {"D": {"type": "date"}}}, date_order="DMY")
        assert cats(e, "Ambiguous date").empty
        assert cats(e, "Inconsistent date format")["suggestion"].iloc[0] == "2024-04-03"

    def test_numeric_columns(self):
        df = frame(Salary=["50000", "₹60,000", "abc", "70000.5", None])
        e = validate_syntactic(df, {"columns": {"Salary": {"type": "numeric"}}})
        assert list(cats(e, "Non-numeric value")["row_id"]) == [2]
        std = cats(e, "Non-standard number format")
        assert list(std["row_id"]) == [1] and std["suggestion"].iloc[0] == "60000"

    def test_integer_rejects_decimals(self):
        e = validate_syntactic(frame(Age=["30", "31.5"]), {"columns": {"Age": {"type": "integer"}}})
        assert list(cats(e, "Unexpected data type")["row_id"]) == [1]

    def test_required_fields(self):
        df = frame(Name=["A", None, "  "])
        e = validate_syntactic(df, {"columns": {"Name": {"type": "text", "required": True, "severity": "High"}}})
        assert sorted(cats(e, "Missing mandatory value")["row_id"]) == [1, 2]

    def test_optional_fields_not_flagged(self):
        e = validate_syntactic(frame(Name=["A", None]), {"columns": {"Name": {"type": "text"}}})
        assert cats(e, "Missing mandatory value").empty

    def test_custom_pattern_with_safe_suggestion(self):
        df = frame(ID=["EMP0001", "emp0002", "EMP 0003", "XYZ"])
        e = validate_syntactic(df, {"columns": {"ID": {"type": "id", "pattern": r"EMP\d{4}"}}})
        bad = cats(e, "Pattern mismatch")
        assert sorted(bad["row_id"]) == [1, 2, 3]
        assert dict(zip(bad["row_id"], bad["suggestion"].fillna("-"))) == {1: "EMP0002", 2: "EMP0003", 3: "-"}

    def test_invalid_regex_raises(self):
        with pytest.raises(ValueError):
            validate_syntactic(frame(A=["x"]), {"columns": {"A": {"type": "text", "pattern": "([bad"}}})

    def test_postal_codes(self):
        df = frame(Pin=["560001", "12345", "060001", "ABC123"])
        e = validate_syntactic(df, {"columns": {"Pin": {"type": "postal_code", "postal_country": "IN"}}})
        assert sorted(cats(e, "Invalid postal code")["row_id"]) == [1, 2, 3]

    def test_invalid_characters(self):
        df = frame(Name=["Asha", "B​ob", "Ca\x07rl", "R2D2", "Anne-Marie O'Neil"])
        e = validate_syntactic(df, {"columns": {"Name": {"type": "name"}}})
        assert sorted(cats(e, "Invalid characters")["row_id"]) == [1, 2, 3]
        assert cats(e, "Invalid characters").set_index("row_id").loc[1, "suggestion"] == "Bob"

    def test_name_capitalisation_follows_column_majority(self):
        df = frame(Name=["Asha Rao", "Ben Lee", "Cy Young", "DEV PATEL", "eve adams"])
        e = validate_syntactic(df, {"columns": {"Name": {"type": "name"}}})
        cap = cats(e, "Inconsistent capitalisation")
        assert dict(zip(cap["row_id"], cap["suggestion"])) == {3: "Dev Patel", 4: "Eve Adams"}

    def test_categorical_label_casing(self):
        df = frame(Dept=["HR", "HR", "hr", "Sales", "Sales", "SALES"])
        e = validate_syntactic(df, {"columns": {"Dept": {"type": "categorical"}}})
        cap = cats(e, "Inconsistent capitalisation")
        assert dict(zip(cap["row_id"], cap["suggestion"])) == {2: "HR", 5: "Sales"}

    def test_error_table_has_required_fields(self):
        e = validate_syntactic(frame(Email=["bad"]), {"columns": {"Email": {"type": "email"}}})
        assert {"row_number", "column", "value", "category", "description", "severity", "suggestion"} <= set(e.columns)

    def test_clean_data_has_no_errors(self):
        df = frame(Email=["a@b.com"], Age=["30"], D=["2024-01-01"])
        cfg = {"columns": {"Email": {"type": "email"}, "Age": {"type": "integer"}, "D": {"type": "date"}}}
        assert validate_syntactic(df, cfg).empty


class TestTypeSuggestion:
    def test_name_and_values_agree(self):
        df = frame(**{"E-mail": ["a@b.com", "c@d.org"], "Phone": ["+91 98765 43210", "+91 91234 56789"],
                      "DOB": ["1990-01-01", "1985-05-05"], "Age": ["30", "40"], "Salary": ["1000", "2000.5"]})
        s = {k: v["type"] for k, v in suggest_column_types(df).items()}
        assert s == {"E-mail": "email", "Phone": "phone", "DOB": "date", "Age": "integer", "Salary": "numeric"}

    def test_name_alone_is_not_trusted(self):
        s = suggest_column_types(frame(Phone=["hello", "world"], Email=["x", "y"]))
        assert s["Phone"]["type"] != "phone" and s["Email"]["type"] != "email"

    def test_user_choice_overrides_suggestion(self):
        df = frame(Code=["1", "2", "x"])
        cfg = {"columns": {"Code": {"type": "text"}}}
        assert validate_syntactic(df, cfg).empty


# ------------------------------------------------------------ semantic checks
class TestSemantic:
    def test_numeric_range(self):
        df = frame(Age=["25", "-5", "150", "40", None])
        e = validate_semantic(df, {"columns": {"Age": {"type": "integer", "min": 0, "max": 120, "severity": "High"}}})
        assert sorted(e["row_id"]) == [1, 2] and set(e["severity"]) == {"High"}

    def test_negative_values_allowed_when_schema_says_so(self):
        """Business rules are configurable: a ledger may legitimately hold negatives."""
        df = frame(Balance=["-100", "250"])
        assert validate_semantic(df, {"columns": {"Balance": {"type": "numeric"}}}).empty

    def test_date_not_in_future(self):
        df = frame(DOB=["1990-01-01", "2100-01-01"])
        e = validate_semantic(df, {"columns": {"DOB": {"type": "date", "max_date": "today"}}}, today="2026-01-01")
        assert list(e["row_id"]) == [1]

    def test_absurd_years_do_not_crash(self):
        r = parse_dates(S(["2999-01-01", "9999-12-31", "0001-01-01", "2020-01-01"]))
        assert list(r["status"]) == ["invalid", "invalid", "invalid", "ok"]

    def test_allowed_values_and_suggestions_only_from_user_map(self):
        df = frame(Dept=["HR", "hr", "Human Resources", "Legal"])
        rule = {"type": "categorical", "allowed_values": ["HR", "Sales"], "value_map": {"human resources": "HR"}}
        e = validate_semantic(df, {"columns": {"Dept": rule}})
        assert list(e["row_id"]) == [2, 3]                    # "hr" is fine: matching is case-insensitive by default
        assert e.set_index("row_id").loc[2, "suggestion"] == "HR"
        assert pd.isna(e.set_index("row_id").loc[3, "suggestion"])   # never invents a mapping for "Legal"

    def test_case_sensitive_allowed_values(self):
        e = validate_semantic(frame(D=["hr"]), {"columns": {"D": {"allowed_values": ["HR"], "case_sensitive": True}}})
        assert len(e) == 1

    def test_uniqueness_reports_later_occurrences(self):
        df = frame(ID=["A", "B", "A", " A", None, None])
        e = validate_semantic(df, {"columns": {"ID": {"unique": True}}})
        assert sorted(e["row_id"]) == [2, 3]
        assert "row 2" in e["description"].iloc[0]            # first seen in spreadsheet row 2

    def test_compare_dates_with_offset(self):
        df = frame(DOB=["2000-01-01", "2000-01-01", "2000-01-01"], Join=["2020-01-01", "2010-01-01", "1999-01-01"])
        cfg = {"columns": {"DOB": {"type": "date"}, "Join": {"type": "date"}},
               "cross_rules": [{"type": "compare", "left": "Join", "operator": ">=", "right": "DOB", "offset": 18, "offset_unit": "years"}]}
        e = validate_semantic(df, cfg)
        assert sorted(e["row_id"]) == [1, 2] and set(e["column"]) == {"Join"}

    def test_compare_skips_rows_with_unparseable_values(self):
        df = frame(S=["2024-01-01", "garbage", None], E=["2023-01-01", "2024-01-01", "2024-01-01"])
        cfg = {"columns": {"S": {"type": "date"}, "E": {"type": "date"}},
               "cross_rules": [{"type": "compare", "left": "E", "operator": ">=", "right": "S"}]}
        assert list(validate_semantic(df, cfg)["row_id"]) == [0]

    def test_compare_numbers(self):
        df = frame(Marks=["50", "120"], Max=["100", "100"])
        cfg = {"columns": {"Marks": {"type": "numeric"}, "Max": {"type": "numeric"}},
               "cross_rules": [{"type": "compare", "left": "Marks", "operator": "<=", "right": "Max"}]}
        assert list(validate_semantic(df, cfg)["row_id"]) == [1]

    def test_compare_requires_matching_types(self):
        df = frame(A=["x"], B=["y"])
        cfg = {"cross_rules": [{"type": "compare", "left": "A", "operator": "<", "right": "B"}]}
        with pytest.raises(SchemaError):
            validate_semantic(df, cfg)

    def test_arithmetic_with_absolute_tolerance(self):
        df = frame(Qty=["2", "3", "4"], Price=["10", "10", "10"], Total=["20", "31", "40.004"])
        cfg = {"columns": {c: {"type": "numeric"} for c in df.columns},
               "cross_rules": [{"type": "arithmetic", "target": "Total", "operation": "product", "operands": ["Qty", "Price"], "tolerance": 0.01}]}
        assert list(validate_semantic(df, cfg)["row_id"]) == [1]

    def test_arithmetic_relative_tolerance_and_sum(self):
        df = frame(A=["100"], B=["50"], T=["152"])
        cfg = {"columns": {c: {"type": "numeric"} for c in df.columns},
               "cross_rules": [{"type": "arithmetic", "target": "T", "operation": "sum", "operands": ["A", "B"],
                                "tolerance": 0.02, "tolerance_type": "relative"}]}
        assert validate_semantic(df, cfg).empty

    def test_rules_for_absent_columns_are_skipped(self):
        cfg = {"columns": {"Nope": {"min": 0}}, "cross_rules": [{"type": "compare", "left": "A", "operator": "<", "right": "B"}]}
        assert validate_semantic(frame(X=["1"]), cfg).empty
        assert schema_missing_columns(cfg, frame(X=["1"])) == ["A", "B", "Nope"]

    def test_no_config_means_no_semantic_errors(self):
        assert validate_semantic(frame(A=["1"]), None).empty


class TestSchemaSafety:
    def test_operators_come_from_an_allow_list(self):
        for bad in ("__import__('os').system('x')", "eval", "=", "=>"):
            problems = schema_problems({"cross_rules": [{"type": "compare", "left": "a", "right": "b", "operator": bad}]})
            assert any("operator" in p for p in problems)

    def test_code_in_fields_is_never_executed(self):
        df = frame(A=["1"])
        cfg = {"columns": {"A": {"type": "numeric", "min": "__import__('os').getcwd()"}}}
        with pytest.raises(SchemaError):
            validate_semantic(df, cfg)

    def test_problem_detection(self):
        problems = schema_problems({"columns": {"A": {"type": "wizard", "severity": "Extreme", "pattern": "(", "oops": 1,
                                                       "allowed_values": "x", "min_date": "yesterday-ish"}}})
        text = " ".join(problems)
        for word in ("unknown type", "severity", "regular expression", "unknown setting", "allowed_values", "min_date"):
            assert word in text

    def test_overlong_pattern_rejected(self):
        assert any("longer" in p for p in schema_problems({"columns": {"A": {"pattern": "a" * 500}}}))

    def test_load_schema_round_trip_and_errors(self):
        text = json.dumps({"name": "n", "columns": {"A": {"type": "integer", "min": 0}}})
        assert load_schema(text)["columns"]["A"]["min"] == 0
        for bad in ("{not json", "[]", json.dumps({"columns": {"A": {"type": "nope"}}})):
            with pytest.raises(SchemaError):
                load_schema(bad)

    def test_rename_columns_in_schema(self):
        schema = {"columns": {"Old": {"type": "text"}}, "cross_rules": [
            {"type": "compare", "left": "Old", "operator": "<", "right": "Other"},
            {"type": "arithmetic", "target": "Old", "operation": "sum", "operands": ["Old", "Other"]}]}
        new = rename_columns_in_schema(schema, {"Old": "new_name"})
        assert "new_name" in new["columns"] and new["cross_rules"][0]["left"] == "new_name"
        assert new["cross_rules"][1]["operands"] == ["new_name", "Other"]
        assert "Old" in schema["columns"]                         # original untouched


# ------------------------------------------------------------------- profiler
class TestProfilerBasics:
    def test_iqr_outliers(self):
        s = S(["10", "11", "12", "13", "14", "15", "1000"])
        mask, bounds = outlier_mask(s)
        assert list(mask) == [False] * 6 + [True]
        lower, upper, q1, q3 = iqr_bounds(pd.Series([10, 11, 12, 13, 14, 15, 1000.0]))
        assert (lower, upper) == (bounds[0], bounds[1]) and q1 < q3

    def test_too_few_values_for_outliers(self):
        mask, bounds = outlier_mask(S(["1", "2", "3"]))
        assert not mask.any() and bounds is None

    def test_type_inference(self):
        assert infer_column_type(S(["1", "2", "3"])) == "integer"
        assert infer_column_type(S(["1.5", "2", "3"])) == "float"
        assert infer_column_type(S(["2024-01-01", "2024-02-01"])) == "date"
        assert infer_column_type(S(["a", "b"])) == "text"
        assert infer_column_type(S([None, ""])) == "empty"

    def test_long_digit_strings_are_identifiers_not_numbers(self):
        assert infer_column_type(S(["9876543210", "9123456780", "9000000001"])) == "text"
