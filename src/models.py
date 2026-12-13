"""All ML / analytics components of SpendSense AI."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, silhouette_score
from sklearn.preprocessing import StandardScaler

from .features import category_month_matrix, monthly_table, supervised_frame

FEATURES = ["lag1", "lag2", "lag3", "roll3", "income_lag1", "month_sin", "month_cos"]


# ---------------------------------------------------------------- 1. Segmentation (K-Means)
def segment_months(df: pd.DataFrame, k_range=(2, 3)):
    """Cluster months by how spending is distributed across categories (+ total level)."""
    mat = category_month_matrix(df)
    if len(mat) < 8:
        return None
    total = mat.sum(axis=1)
    X = pd.concat([mat.div(total, axis=0), (total / total.mean()).rename("_level")], axis=1)
    Xs = StandardScaler().fit_transform(X)
    best = None
    for k in k_range:
        if k >= len(mat):
            continue
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
        score = silhouette_score(Xs, km.labels_)
        if best is None or score > best[0]:
            best = (score, k, km)
    score, k, km = best
    labels = pd.Series(km.labels_, index=mat.index, name="cluster")
    profile = []
    for c in range(k):
        months = labels[labels == c].index
        share = mat.loc[months].sum() / mat.loc[months].sum().sum()
        profile.append({"cluster": c, "months": len(months), "avg_spend": total.loc[months].mean(),
                        "top_categories": ", ".join(share.nlargest(3).index)})
    profile = pd.DataFrame(profile).sort_values("avg_spend").reset_index(drop=True)
    names = {2: ["Typical months", "High-spend months"],
             3: ["Lean months", "Typical months", "High-spend months"]}[len(profile)]
    profile["segment"] = names
    name_map = dict(zip(profile["cluster"], profile["segment"]))
    return {"labels": labels.map(name_map), "profile": profile, "silhouette": score, "k": k, "model": km}


# ---------------------------------------------------------------- 2. Anomalies (Isolation Forest)
def detect_anomalies(df: pd.DataFrame, contamination: float = 0.02):
    """Flag expenses that are unusually HIGH for their own category (z-score > 2 AND Isolation Forest outlier)."""
    d = df[df["type"] == "Expense"].copy().reset_index(drop=True)
    d["log_amt"] = np.log1p(d["amount"])
    g = d.groupby("category")["log_amt"]
    cat_std = g.transform("std").replace(0, np.nan)
    cat_z = (d["log_amt"] - g.transform("mean")) / cat_std
    glob_z = (d["log_amt"] - d["log_amt"].mean()) / d["log_amt"].std()
    rare = g.transform("count") < 5          # too little history in this category -> compare with all spending
    d["cat_z"] = np.where(rare, glob_z, cat_z)
    d["cat_z"] = d["cat_z"].fillna(0)
    d["ratio_to_median"] = np.log1p(d["amount"] / d.groupby("category")["amount"].transform("median"))
    X = StandardScaler().fit_transform(d[["cat_z", "ratio_to_median"]])
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42).fit(X)
    d["anomaly_score"] = -iso.score_samples(X)
    d["is_anomaly"] = (iso.predict(X) == -1) & (d["cat_z"] > 2.0)
    return d, iso


# ---------------------------------------------------------------- 3. Recurring payments (pattern rules)
def find_recurring(df: pd.DataFrame, min_occurrences: int = 3) -> pd.DataFrame:
    d = df[df["type"] == "Expense"].copy()
    d["key"] = d["note"].str.lower().str.replace(r"[^a-z ]", "", regex=True).str.strip()
    d.loc[d["key"] == "", "key"] = d["category"].str.lower()
    freq_bands = [("Weekly", 6, 8, 7), ("Monthly", 27, 34, 30.4), ("Quarterly", 85, 96, 91), ("Yearly", 355, 375, 365)]
    rows = []
    for key, g in d.groupby("key"):
        if len(g) < min_occurrences:
            continue
        g = g.sort_values("date")
        gaps = g["date"].diff().dt.days.dropna()
        med = gaps.median()
        band = next((b for b in freq_bands if b[1] <= med <= b[2]), None)
        if band is None or gaps.std(ddof=0) / max(med, 1) > 0.25:
            continue
        cv = g["amount"].std(ddof=0) / g["amount"].mean()
        if cv > 0.35:
            continue
        typical = g["amount"].median()
        rows.append({"name": g["note"].iloc[-1] or key, "category": g["category"].mode().iloc[0],
                     "frequency": band[0], "typical_amount": typical, "occurrences": len(g),
                     "amount_variation": cv, "last_paid": g["date"].max(),
                     "next_expected": g["date"].max() + pd.Timedelta(days=round(med)),
                     "monthly_cost": typical * 30.4 / band[3]})
    cols = ["name", "category", "frequency", "typical_amount", "occurrences", "amount_variation",
            "last_paid", "next_expected", "monthly_cost"]
    return pd.DataFrame(rows, columns=cols).sort_values("monthly_cost", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- 4. Forecast (Random Forest)
def _rf():
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42)


def forecast_next_month(df: pd.DataFrame):
    monthly = monthly_table(df)
    frame = supervised_frame(monthly).dropna()
    if len(frame) < 8:
        return None
    n_test = max(3, int(len(frame) * 0.25))
    train, test = frame.iloc[:-n_test], frame.iloc[-n_test:]
    model = _rf().fit(train[FEATURES], train["target"])
    pred = model.predict(test[FEATURES])
    metrics = {
        "test_months": n_test,
        "rf_mae": mean_absolute_error(test["target"], pred),
        "naive_mae": mean_absolute_error(test["target"], test["lag1"]),          # "same as last month"
        "rolling_mae": mean_absolute_error(test["target"], test["roll3"]),       # "3-month average"
    }
    metrics["mape_pct"] = float(np.mean(np.abs((test["target"] - pred) / test["target"])) * 100)
    # final model on all data, predict the month after the last one
    final = _rf().fit(frame[FEATURES], frame["target"])
    nxt = monthly.index[-1] + 1
    s = monthly["expense"]
    row = pd.DataFrame([{
        "lag1": s.iloc[-1], "lag2": s.iloc[-2], "lag3": s.iloc[-3], "roll3": s.iloc[-3:].mean(),
        "income_lag1": monthly["income"].iloc[-1],
        "month_sin": np.sin(2 * np.pi * nxt.month / 12), "month_cos": np.cos(2 * np.pi * nxt.month / 12)}])
    point = float(final.predict(row[FEATURES])[0])
    per_tree = np.array([t.predict(row[FEATURES].values)[0] for t in final.estimators_])
    return {"next_month": nxt, "prediction": point, "low": float(np.percentile(per_tree, 10)),
            "high": float(np.percentile(per_tree, 90)), "metrics": metrics, "model": final,
            "backtest": pd.DataFrame({"actual": test["target"], "predicted": pred}, index=test.index),
            "importances": pd.Series(final.feature_importances_, index=FEATURES).sort_values(ascending=False)}


# ---------------------------------------------------------------- 5. Recommendations
DISCRETIONARY = ("dining", "restaurant", "shopping", "entertainment", "travel", "subscription", "food", "movie", "cloth")


def recommendations(df: pd.DataFrame, recurring: pd.DataFrame, anomalies: pd.DataFrame, cur: str = "₹"):
    tips = []
    mat = category_month_matrix(df)
    if len(mat) >= 6:
        recent, prior = mat.iloc[-3:].mean(), mat.iloc[-6:-3].mean()
        change = ((recent - prior) / prior.replace(0, np.nan)).dropna()
        for cat in change.sort_values(ascending=False).index[:3]:
            if change[cat] > 0.2 and recent[cat] - prior[cat] > 0.02 * mat.iloc[-3:].sum(axis=1).mean():
                tips.append(f"**{cat}** is up {change[cat]*100:.0f}% (last 3 months vs the 3 before) - "
                            f"about {cur}{recent[cat]-prior[cat]:,.0f} more per month. Worth a look.")
    exp = df[df["type"] == "Expense"]
    share = exp.groupby("category")["amount"].sum() / exp["amount"].sum()
    disc = share[[any(k in c.lower() for k in DISCRETIONARY) for c in share.index]]
    if len(disc):
        tips.append(f"Discretionary categories ({', '.join(disc.index)}) make up **{disc.sum()*100:.0f}%** of spending. "
                    f"Trimming them by 10% would save roughly {cur}{disc.sum()*exp['amount'].sum()*0.1/max(mat.shape[0],1):,.0f} per month.")
    if len(recurring):
        subs = recurring[recurring["category"].str.lower().str.contains("subscr")]
        if len(subs):
            tips.append(f"You have **{len(subs)} subscriptions** costing about {cur}{subs['monthly_cost'].sum():,.0f}/month. "
                        "Cancel any you haven't used recently.")
        tips.append(f"Recurring payments total about **{cur}{recurring['monthly_cost'].sum():,.0f}/month** - this is your fixed baseline.")
    flagged = anomalies[anomalies["is_anomaly"]]
    if len(flagged):
        tips.append(f"**{len(flagged)} unusually large expenses** were flagged, together {cur}{flagged['amount'].sum():,.0f}. "
                    "Planning for one-off costs (a small monthly 'surprise' fund) smooths the impact.")
    m = monthly_table(df)
    if m["income"].sum() > 0:
        rate = m["savings"].sum() / m["income"].sum() * 100
        tips.append(f"Overall savings rate: **{rate:.0f}%** of income." + (" Aim for 20% or more." if rate < 20 else " Nicely done."))
    return tips


# ---------------------------------------------------------------- pipeline
def run_all(df: pd.DataFrame) -> dict:
    anomalies, iso = detect_anomalies(df)
    recurring = find_recurring(df)
    return {"monthly": monthly_table(df), "segments": segment_months(df), "anomalies": anomalies, "iso": iso,
            "recurring": recurring, "forecast": forecast_next_month(df),
            "tips": recommendations(df, recurring, anomalies)}
