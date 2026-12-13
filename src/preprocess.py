"""Load a transaction CSV and standardise it to:
date, account, category, subcategory, note, amount, type ('Income' | 'Expense')
Works with typical Kaggle expense files by matching column names loosely."""
import numpy as np
import pandas as pd


def _find(cols, exact=(), contains=(), exclude=()):
    low = {c: c.lower().strip() for c in cols}
    for c, l in low.items():
        if l in exact:
            return c
    for c, l in low.items():
        if any(k in l for k in contains) and not any(x in l for x in exclude):
            return c
    return None


def load_and_clean(path_or_buffer) -> pd.DataFrame:
    raw = pd.read_csv(path_or_buffer)
    cols = list(raw.columns)
    m = {
        "date": _find(cols, exact=("date",), contains=("date", "time")),
        "amount": _find(cols, exact=("amount",), contains=("amount", "value", "inr")),
        "category": _find(cols, exact=("category",), contains=("category",), exclude=("sub",)),
        "subcategory": _find(cols, exact=("subcategory", "sub category", "sub-category"), contains=("subcat", "sub cat")),
        "note": _find(cols, exact=("note", "notes", "description"), contains=("note", "descr", "memo", "merchant")),
        "account": _find(cols, exact=("account",), contains=("account", "mode")),
        "type": _find(cols, exact=("income/expense", "type"), contains=("income", "type")),
    }
    if m["date"] is None or m["amount"] is None:
        raise ValueError(f"Could not find date/amount columns in: {cols}")

    df = pd.DataFrame()
    dates = raw[m["date"]].astype(str).str.strip()
    iso = dates.str.match(r"^\d{4}-\d{1,2}-\d{1,2}").mean() > 0.5   # 2024-03-15 style -> year first
    df["date"] = pd.to_datetime(dates, errors="coerce", dayfirst=not iso)
    df["amount"] = pd.to_numeric(raw[m["amount"]].astype(str).str.replace(r"[^\d.\-]", "", regex=True), errors="coerce")
    for k, default in (("category", "Other"), ("subcategory", ""), ("note", ""), ("account", "Unknown")):
        col = raw[m[k]].fillna("").astype(str).str.strip() if m[k] else pd.Series(default, index=raw.index)
        df[k] = col.replace({"nan": "", "": default})

    if m["type"]:
        t = raw[m["type"]].astype(str).str.lower()
        df["type"] = np.where(t.str.contains("inc"), "Income", "Expense")
    else:  # fall back: negative = expense
        df["type"] = np.where(df["amount"] < 0, "Expense", "Income")
    df["amount"] = df["amount"].abs()

    df = df.dropna(subset=["date", "amount"]).drop_duplicates()
    df = df[df["amount"] > 0].sort_values("date").reset_index(drop=True)
    return df


def data_quality_report(df: pd.DataFrame) -> dict:
    exp = df[df["type"] == "Expense"]
    return {
        "rows": len(df),
        "expense_rows": len(exp),
        "income_rows": int((df["type"] == "Income").sum()),
        "date_from": df["date"].min().date(),
        "date_to": df["date"].max().date(),
        "months_covered": int(df["date"].dt.to_period("M").nunique()),
        "categories": int(exp["category"].nunique()),
    }
