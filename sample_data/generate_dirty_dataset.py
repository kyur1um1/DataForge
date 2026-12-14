"""Generate the synthetic demo dataset ``dirty_dataset.csv``.

Run from the project root:   python sample_data/generate_dirty_dataset.py

A fixed random seed makes the output identical every time, so the numbers quoted
in the README and unit tests stay stable. The data is entirely fictional.
Problems are injected on purpose so every DataForge feature has something to find.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_BASE = 150
REFERENCE_DATE = pd.Timestamp("2026-01-01")  # "today" used to derive realistic ages

FIRST = ["Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Neha", "Arjun", "Kavya", "Rahul", "Sneha", "Karan", "Meera",
         "Aditya", "Isha", "Siddharth", "Pooja", "Manish", "Divya", "Nikhil", "Riya", "Suresh", "Anjali", "Varun", "Tanvi"]
LAST = ["Sharma", "Verma", "Iyer", "Nair", "Singh", "Patel", "Reddy", "Gupta", "Mehta", "Das", "Khan", "Joshi",
        "Kapoor", "Bose", "Menon", "Chopra", "Malhotra", "Rao", "Banerjee", "Shetty"]
DEPARTMENTS = {"HR": 45000, "Engineering": 85000, "Sales": 55000, "Finance": 65000, "Marketing": 52000, "Operations": 48000}
STATUSES = ["Active"] * 8 + ["Inactive", "On Leave", "Terminated"]


def build_clean(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for i in range(1, N_BASE + 1):
        first, last = rng.choice(FIRST), rng.choice(LAST)
        dob = pd.Timestamp("1962-01-01") + pd.Timedelta(days=int(rng.integers(0, 365 * 40)))
        join = dob + pd.DateOffset(years=int(rng.integers(21, 33))) + pd.Timedelta(days=int(rng.integers(0, 300)))
        join = min(join, pd.Timestamp("2025-11-30"))
        age = int((REFERENCE_DATE - dob).days // 365.25)
        dept = rng.choice(list(DEPARTMENTS))
        salary = int(round(DEPARTMENTS[dept] * rng.uniform(0.8, 1.9), -2))
        phone = f"+91 {rng.integers(70000, 99999)} {rng.integers(10000, 99999)}"
        rows.append({
            "Employee ID": f"EMP{i:04d}",
            "Full Name": f"{first} {last}",
            "Age": str(age),
            "Email": f"{first.lower()}.{last.lower()}{i}@dataforge-demo.com",
            "Phone Number": phone,
            "Date of Birth": dob.strftime("%Y-%m-%d"),
            "Joining Date": join.strftime("%Y-%m-%d"),
            "Department": dept,
            "Salary": str(salary),
            "Employment Status": rng.choice(STATUSES),
        })
    return pd.DataFrame(rows)


def pick(rng, n, taken, size):
    """Choose ``size`` row positions, avoiding positions already used for the same kind of problem."""
    pool = np.setdiff1d(np.arange(n), list(taken))
    chosen = rng.choice(pool, size=size, replace=False)
    taken.update(chosen.tolist())
    return chosen


def inject_problems(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    used = {k: set() for k in ["miss", "email", "age", "dob", "join", "dept", "ws", "name", "sal", "phone", "id", "status"]}

    # Missing values
    for col, k in [("Email", 6), ("Phone Number", 5), ("Salary", 5), ("Age", 4), ("Full Name", 3), ("Date of Birth", 3), ("Department", 2)]:
        df.loc[pick(rng, n, used["miss"], k), col] = np.nan

    # Invalid emails
    bad_emails = ["john.smith@", "jane#example.com", "bob@@mail.com", "no-at-sign.com", "alice@.com", "@missinglocal.org",
                  "dave@domain", "eve smith@mail.com"]
    for pos, val in zip(pick(rng, n, used["email"], len(bad_emails)), bad_emails):
        df.loc[pos, "Email"] = val

    # Ages: negative, absurd, text
    for pos in pick(rng, n, used["age"], 4):
        df.loc[pos, "Age"] = "-" + str(df.loc[pos, "Age"]) if pd.notna(df.loc[pos, "Age"]) else "-30"
    for pos, val in zip(pick(rng, n, used["age"], 4), ["150", "999", "thirty", "abc"]):
        df.loc[pos, "Age"] = val

    # Inconsistent / invalid date formats (day > 12 where possible so most are resolvable)
    def reformat(value, style):
        d = pd.Timestamp(value)
        return {"dmy": d.strftime("%d/%m/%Y"), "dmy-": d.strftime("%d-%m-%Y"), "mdy": d.strftime("%m/%d/%Y"),
                "named": d.strftime("%d %b %Y"), "long": d.strftime("%B %d, %Y")}[style]

    for col, key in [("Date of Birth", "dob"), ("Joining Date", "join")]:
        for style, k in [("dmy", 9), ("dmy-", 4), ("mdy", 3), ("named", 5), ("long", 3)]:
            for pos in pick(rng, n, used[key], k):
                if pd.notna(df.loc[pos, col]):
                    df.loc[pos, col] = reformat(df.loc[pos, col], style)
    for pos, val in zip(pick(rng, n, used["dob"], 3), ["31/02/1990", "not available", "1990-13-45"]):
        df.loc[pos, "Date of Birth"] = val
    for pos, val in zip(pick(rng, n, used["join"], 2), ["00/00/0000", "tomorrow"]):
        df.loc[pos, "Joining Date"] = val

    # Illogical joining dates: before birth, or under 18 years after birth
    for pos in pick(rng, n, used["join"], 6):
        dob = pd.to_datetime(df.loc[pos, "Date of Birth"], errors="coerce")
        if pd.notna(dob):
            df.loc[pos, "Joining Date"] = (dob - pd.DateOffset(years=int(rng.integers(1, 6)))).strftime("%Y-%m-%d")
    for pos in pick(rng, n, used["join"], 3):
        dob = pd.to_datetime(df.loc[pos, "Date of Birth"], errors="coerce")
        if pd.notna(dob):
            df.loc[pos, "Joining Date"] = (dob + pd.DateOffset(years=int(rng.integers(10, 16)))).strftime("%Y-%m-%d")

    # Inconsistent department names
    variants = {
        "HR": ["hr", "Human Resources", "H.R.", "human resources"],
        "Engineering": ["engineering", "ENGINEERING", "Eng", "Engineering Dept"],
        "Sales": ["sales", "SALES", "Sale"],
        "Finance": ["finance", "Fin", "FINANCE"],
        "Marketing": ["marketing", "Mktg"],
        "Operations": ["operations", "Ops"],
    }
    for pos in pick(rng, n, used["dept"], 40):
        cur = df.loc[pos, "Department"]
        if pd.notna(cur):
            df.loc[pos, "Department"] = rng.choice(variants[cur])

    # Whitespace
    for col, k in [("Full Name", 12), ("Email", 6), ("Department", 4), ("Employment Status", 3)]:
        for pos in pick(rng, n, used["ws"], k):
            v = df.loc[pos, col]
            if pd.notna(v):
                df.loc[pos, col] = rng.choice(["  " + v, v + "  ", " " + v + " ", v.replace(" ", "   ", 1)])

    # Mixed capitalisation
    for pos in pick(rng, n, used["name"], 12):
        if pd.notna(df.loc[pos, "Full Name"]):
            df.loc[pos, "Full Name"] = df.loc[pos, "Full Name"].upper()
    for pos in pick(rng, n, used["name"], 10):
        if pd.notna(df.loc[pos, "Full Name"]):
            df.loc[pos, "Full Name"] = df.loc[pos, "Full Name"].lower()
    for pos in pick(rng, n, used["status"], 12):
        v = df.loc[pos, "Employment Status"]
        df.loc[pos, "Employment Status"] = rng.choice([v.lower(), v.upper()])

    # Salary problems
    for pos in pick(rng, n, used["sal"], 6):
        if pd.notna(df.loc[pos, "Salary"]):
            df.loc[pos, "Salary"] = "₹" + f"{int(df.loc[pos, 'Salary']):,}"
    for pos in pick(rng, n, used["sal"], 4):
        if pd.notna(df.loc[pos, "Salary"]):
            df.loc[pos, "Salary"] = f"{df.loc[pos, 'Salary']}.50"
    for pos, val in zip(pick(rng, n, used["sal"], 3), ["abc", "unknown", "N/A?"]):
        df.loc[pos, "Salary"] = val
    for pos in pick(rng, n, used["sal"], 3):
        if pd.notna(df.loc[pos, "Salary"]):
            df.loc[pos, "Salary"] = "-" + str(df.loc[pos, "Salary"])

    # Phone formats
    for pos in pick(rng, n, used["phone"], 15):
        if pd.notna(df.loc[pos, "Phone Number"]):
            df.loc[pos, "Phone Number"] = df.loc[pos, "Phone Number"][4:].replace(" ", "")
    for pos in pick(rng, n, used["phone"], 10):
        if pd.notna(df.loc[pos, "Phone Number"]):
            d = df.loc[pos, "Phone Number"].replace("+91", "").replace(" ", "")
            df.loc[pos, "Phone Number"] = d[:5] + "-" + d[5:]
    for pos in pick(rng, n, used["phone"], 6):
        if pd.notna(df.loc[pos, "Phone Number"]):
            df.loc[pos, "Phone Number"] = df.loc[pos, "Phone Number"].replace(" ", "")
    for pos, val in zip(pick(rng, n, used["phone"], 4), ["12345", "phone", "98765abc", "0000"]):
        df.loc[pos, "Phone Number"] = val

    # Employee ID format problems
    for pos in pick(rng, n, used["id"], 3):
        df.loc[pos, "Employee ID"] = df.loc[pos, "Employee ID"].lower()
    for pos in pick(rng, n, used["id"], 2):
        df.loc[pos, "Employee ID"] = df.loc[pos, "Employee ID"].replace("EMP", "EMP ")
    return df


def add_duplicates(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Insert 6 exact duplicate rows and 2 rows re-using an existing Employee ID."""
    df = df.reset_index(drop=True)
    pieces = []
    exact = set(rng.choice(len(df), size=6, replace=False).tolist())
    clash = set(rng.choice(np.setdiff1d(np.arange(len(df)), list(exact)), size=2, replace=False).tolist())
    for i, row in df.iterrows():
        pieces.append(row)
        if i in exact:
            pieces.append(row.copy())  # exact duplicate right after the original
        if i in clash:
            twin = row.copy()  # same ID, different person
            twin["Full Name"] = "Rohit Kulkarni"
            twin["Email"] = f"rohit.kulkarni{i}@dataforge-demo.com"
            pieces.append(twin)
    return pd.DataFrame(pieces).reset_index(drop=True)


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = add_duplicates(inject_problems(build_clean(rng), rng), rng)
    out = Path(__file__).with_name("dirty_dataset.csv")
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"Wrote {len(df)} rows x {df.shape[1]} columns to {out}")


if __name__ == "__main__":
    main()
