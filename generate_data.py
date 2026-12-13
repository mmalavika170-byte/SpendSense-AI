"""Generate 2 years of realistic synthetic transactions -> data/expenses.csv
Schema mirrors typical Kaggle expense files: Date, Account, Category, Subcategory,
Note, Amount, Income/Expense.  Replace data/expenses.csv with a real file any time.
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
rows = []


def add(date, account, cat, sub, note, amount, kind="Expense"):
    rows.append([pd.Timestamp(date), account, cat, sub, note, round(float(amount), 2), kind])


months = pd.period_range("2024-01", "2025-12", freq="M")
for i, p in enumerate(months):
    y, m = p.year, p.month
    start = p.start_time
    n_days = p.days_in_month
    inflation = 1 + 0.01 * i  # slow upward drift in costs

    # --- income & fixed bills
    add(start + pd.Timedelta(days=min(27, n_days - 1)), "Bank", "Salary", "Monthly", "Salary credit",
        45000 + (3000 if i >= 12 else 0), "Income")
    add(start, "Bank", "Housing", "Rent", "House rent", 12000)
    add(start + pd.Timedelta(days=4), "Bank", "Utilities", "Internet", "Broadband", 599)
    add(start + pd.Timedelta(days=6), "Bank", "Utilities", "Mobile", "Mobile recharge", 299)
    add(start + pd.Timedelta(days=int(rng.integers(8, 12))), "Bank", "Utilities", "Electricity",
        "Electricity bill", rng.normal(1200, 250) * (1.4 if m in (4, 5, 6) else 1))
    # --- subscriptions
    add(start + pd.Timedelta(days=14), "Card", "Subscriptions", "Video", "Netflix", 649)
    add(start + pd.Timedelta(days=16), "Card", "Subscriptions", "Music", "Spotify", 119)
    add(start + pd.Timedelta(days=2), "Card", "Health", "Gym", "Gym membership", 1000)

    # --- groceries (about weekly, irregular)
    d = 1
    while d < n_days:
        add(start + pd.Timedelta(days=d - 1), "Cash", "Groceries", "Supermarket", "Grocery shopping",
            rng.normal(1700, 350) * inflation)
        d += int(rng.integers(5, 10))
    # --- dining, transport, misc daily-ish
    for _ in range(int(rng.integers(6, 11))):
        add(start + pd.Timedelta(days=int(rng.integers(0, n_days))), "Card", "Dining", "Restaurant",
            "Restaurant", max(150, rng.normal(550, 180)) * inflation)
    for _ in range(int(rng.integers(12, 20))):
        add(start + pd.Timedelta(days=int(rng.integers(0, n_days))), "Cash", "Transport", "Local",
            "Auto / bus", max(30, rng.normal(120, 50)))
    for _ in range(int(rng.integers(1, 4))):
        add(start + pd.Timedelta(days=int(rng.integers(0, n_days))), "Card", "Entertainment", "Movies",
            "Movie / outing", max(200, rng.normal(700, 200)))
    # --- shopping, seasonal bump in Nov/Dec
    for _ in range(int(rng.integers(1, 4)) + (3 if m in (11, 12) else 0)):
        add(start + pd.Timedelta(days=int(rng.integers(0, n_days))), "Card", "Shopping", "Clothes/Online",
            "Online shopping", max(300, rng.normal(1800, 700)) * (1.5 if m in (11, 12) else 1))
    if rng.random() < 0.3:
        add(start + pd.Timedelta(days=int(rng.integers(0, n_days))), "Cash", "Health", "Doctor",
            "Clinic / pharmacy", max(200, rng.normal(900, 300)))

# --- injected unusual transactions (kept in a separate file for evaluation)
injected = [("2024-03-18", "Shopping", "Laptop accessories", 14500),
            ("2024-06-09", "Travel", "Weekend trip", 18500),
            ("2024-08-22", "Health", "Dental procedure", 9800),
            ("2024-11-05", "Shopping", "Festival shopping", 16200),
            ("2025-02-14", "Dining", "Anniversary dinner", 6400),
            ("2025-05-27", "Travel", "Flight tickets", 22400),
            ("2025-09-11", "Health", "Hospital bill", 12600),
            ("2025-12-20", "Shopping", "Phone purchase", 28500)]
for dt, cat, note, amt in injected:
    add(dt, "Card", cat, "Unusual", note, amt)

df = pd.DataFrame(rows, columns=["Date", "Account", "Category", "Subcategory", "Note", "Amount", "Income/Expense"])
df = df.sort_values("Date").reset_index(drop=True)
df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")

Path("data").mkdir(exist_ok=True)
df.to_csv("data/expenses.csv", index=False)
pd.DataFrame(injected, columns=["Date", "Category", "Note", "Amount"]).to_csv("data/injected_anomalies.csv", index=False)
print(f"Saved data/expenses.csv with {len(df)} rows ({df['Date'].min()} to {df['Date'].max()})")
