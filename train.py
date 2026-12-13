"""Run the full pipeline from the command line, print a report and save artefacts.
Usage:  python train.py [path/to/expenses.csv]"""
import sys
from pathlib import Path
import joblib
import pandas as pd
from src.preprocess import load_and_clean, data_quality_report
from src.models import run_all

path = sys.argv[1] if len(sys.argv) > 1 else "data/expenses.csv"
df = load_and_clean(path)
print("DATA:", data_quality_report(df))
res = run_all(df)

Path("models").mkdir(exist_ok=True); Path("outputs").mkdir(exist_ok=True)
if res["forecast"]:
    joblib.dump(res["forecast"]["model"], "models/expense_forecaster.joblib")
    f = res["forecast"]
    print(f"\nFORECAST {f['next_month']}: {f['prediction']:,.0f}  (80% range {f['low']:,.0f} - {f['high']:,.0f})")
    print("Backtest:", {k: round(v, 1) for k, v in f["metrics"].items()})
joblib.dump(res["iso"], "models/anomaly_detector.joblib")
if res["segments"]:
    joblib.dump(res["segments"]["model"], "models/month_segments.joblib")
    print("\nSEGMENTS (silhouette %.2f):\n%s" % (res["segments"]["silhouette"], res["segments"]["profile"]))
res["recurring"].to_csv("outputs/recurring_payments.csv", index=False)
flag = res["anomalies"][res["anomalies"]["is_anomaly"]]
flag.to_csv("outputs/flagged_transactions.csv", index=False)
print(f"\nRECURRING: {len(res['recurring'])} found | ANOMALIES: {len(flag)} flagged")
inj = Path("data/injected_anomalies.csv")
if inj.exists() and path.endswith("expenses.csv"):  # only meaningful for the synthetic data
    inj_df = pd.read_csv(inj, parse_dates=["Date"])
    inj_df["Amount"] = inj_df["Amount"].astype(float)
    hit = flag.merge(inj_df, left_on=["date", "amount"], right_on=["Date", "Amount"]).shape[0]
    print(f"Synthetic check: caught {hit}/{len(inj_df)} injected anomalies, {len(flag)-hit} other flags")
print("\nTIPS:"); [print(" -", t) for t in res["tips"]]
