# SpendSense AI

Personal expense analysis and prediction with machine learning.

| Module | Technique |
|---|---|
| Spending segmentation | K-Means on each month's category mix (k chosen by silhouette score) |
| Unusual expense detection | Isolation Forest + per-category z-score |
| Recurring payment detection | Interval/amount regularity rules (weekly, monthly, quarterly, yearly) |
| Next-month forecast | Random Forest on lag features, backtested against simple baselines |
| Recommendations | Rule-based insights from the results above |

## Quick start
```bash
python -m venv venv
venv\Scripts\activate          # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
python generate_data.py        # creates synthetic data/expenses.csv (skip if you have a real CSV)
python train.py                # prints a report, saves models/ and outputs/
streamlit run app.py           # opens the dashboard
```

## Using your own data
Put a CSV at `data/expenses.csv` (or upload it in the dashboard sidebar). Column names are matched
loosely: **Date, Amount, Category, Subcategory, Note, Account, Income/Expense**. Only Date and Amount are required.

## Project layout
```
app.py              Streamlit dashboard
train.py            CLI: run everything, save models and reports
generate_data.py    synthetic data generator
src/preprocess.py   loading and cleaning
src/features.py     monthly tables and forecasting features
src/models.py       all ML components
```

## Honest limitations
- Anomaly and recurring detection are unsupervised: there are no labels, so "accuracy" is not defined. On the synthetic data
  the injected anomalies are known, which only validates the pipeline, not real-world performance.
- Forecasting monthly spend from ~2 years of data is inherently noisy. The dashboard always shows the baseline comparison.
