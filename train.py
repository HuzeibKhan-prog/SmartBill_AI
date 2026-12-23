"""Creates a synthetic dataset, trains both models, saves them with metrics and plots."""
import json, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import *
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

THRESHOLD = 400  # kWh per month counted as "high usage"
NUM = ["members", "acs", "fridges", "hours", "prev1", "prev2", "prev3", "peak"]
CAT = ["season"]

def season(m):
    return "summer" if m in (3, 4, 5) else "monsoon" if m in (6, 7, 8, 9) else "winter" if m in (11, 12, 1, 2) else "autumn"

def make_data(n=3000, seed=42):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"members": r.integers(1, 9, n), "acs": r.choice([0, 1, 2, 3], n, p=[.35, .4, .18, .07]),
                      "fridges": r.choice([1, 2], n, p=[.85, .15]), "hours": r.uniform(4, 18, n).round(1),
                      "month": r.integers(1, 13, n), "peak": r.uniform(15, 70, n).round(1),
                      "tariff": r.choice([6.5, 8.0, 9.5], n)})
    d["season"] = d.month.map(season)
    base = 40 + 22*d.members + 40*d.fridges + 7*d.hours + .5*d.peak
    cooling = d.acs * d.season.map({"summer": 90, "monsoon": 45, "autumn": 55, "winter": 12})
    for c in ["prev3", "prev2", "prev1"]:
        d[c] = (base + d.acs*48 + r.normal(0, 30, n)).clip(30).round()
    d["next_kwh"] = (.55*(base + cooling) + .45*(d.prev1 + d.prev2 + d.prev3)/3 + r.normal(0, 25, n)).clip(30).round()
    d["bill"] = d.next_kwh * d.tariff
    d["high_risk"] = (d.next_kwh > THRESHOLD).astype(int)
    for c in ["hours", "prev2", "peak"]:  # simulate missing values
        d.loc[r.random(n) < .03, c] = np.nan
    return d

def pipeline(model):
    prep = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("prep", prep), ("model", model)])

if __name__ == "__main__":
    d = make_data()
    d.to_csv("dataset.csv", index=False)
    # Split BEFORE fitting, so imputer and scaler learn only from training rows
    tr, te = train_test_split(d, test_size=.2, random_state=42, stratify=d.high_risk)
    X = NUM + CAT
    lin = pipeline(LinearRegression()).fit(tr[X], tr.next_kwh)
    log = pipeline(LogisticRegression(max_iter=1000)).fit(tr[X], tr.high_risk)
    p, c, pr = lin.predict(te[X]), log.predict(te[X]), log.predict_proba(te[X])[:, 1]
    mse = mean_squared_error(te.next_kwh, p)
    metrics = {"Linear Regression": {"MAE": mean_absolute_error(te.next_kwh, p), "MSE": mse,
                   "RMSE": mse**.5, "R2": r2_score(te.next_kwh, p)},
               "Logistic Regression": {"Accuracy": accuracy_score(te.high_risk, c),
                   "Precision": precision_score(te.high_risk, c), "Recall": recall_score(te.high_risk, c),
                   "F1": f1_score(te.high_risk, c), "ROC-AUC": roc_auc_score(te.high_risk, pr)}}
    metrics = {k: {m: round(float(v), 3) for m, v in x.items()} for k, x in metrics.items()}
    sns.heatmap(confusion_matrix(te.high_risk, c), annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "High"], yticklabels=["Normal", "High"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout()
    plt.savefig("static/confusion.png"); plt.close()
    RocCurveDisplay.from_predictions(te.high_risk, pr); plt.savefig("static/roc.png"); plt.close()
    plt.scatter(te.next_kwh, p, s=8); plt.xlabel("Actual kWh"); plt.ylabel("Predicted kWh")
    plt.savefig("static/actual_vs_predicted.png"); plt.close()
    joblib.dump({"lin": lin, "log": log}, "model.joblib")
    json.dump(metrics, open("metrics.json", "w"), indent=2)
    print(json.dumps(metrics))
