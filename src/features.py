import numpy as np
import pandas as pd


def monthly_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar month: expense, income, savings."""
    d = df.copy()
    d["month"] = d["date"].dt.to_period("M")
    full = pd.period_range(d["month"].min(), d["month"].max(), freq="M")
    exp = d[d["type"] == "Expense"].groupby("month")["amount"].sum().reindex(full, fill_value=0)
    inc = d[d["type"] == "Income"].groupby("month")["amount"].sum().reindex(full, fill_value=0)
    out = pd.DataFrame({"expense": exp, "income": inc})
    out["savings"] = out["income"] - out["expense"]
    out.index.name = "month"
    return out


def category_month_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Months x categories matrix of expense totals."""
    e = df[df["type"] == "Expense"].copy()
    e["month"] = e["date"].dt.to_period("M")
    mat = e.pivot_table(index="month", columns="category", values="amount", aggfunc="sum", fill_value=0)
    return mat.reindex(pd.period_range(mat.index.min(), mat.index.max(), freq="M"), fill_value=0)


def supervised_frame(monthly: pd.DataFrame) -> pd.DataFrame:
    """Lag features for next-month expense forecasting."""
    s = monthly["expense"]
    f = pd.DataFrame(index=monthly.index)
    f["lag1"], f["lag2"], f["lag3"] = s.shift(1), s.shift(2), s.shift(3)
    f["roll3"] = s.shift(1).rolling(3).mean()
    f["income_lag1"] = monthly["income"].shift(1)
    f["month_sin"] = np.sin(2 * np.pi * monthly.index.month / 12)
    f["month_cos"] = np.cos(2 * np.pi * monthly.index.month / 12)
    f["target"] = s
    return f
