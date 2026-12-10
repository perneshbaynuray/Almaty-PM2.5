"""Train the final next-day model on ALL Almaty days and save it for the app.

The honest performance numbers come from the walk-forward test in notebook 03; this script only
refits the same model on the full history so the app can forecast new days.
Run after the notebooks:  python src/train_app_model.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from forecast_features import FEATURES, build_features, is_heating, make_model  # noqa: E402

daily = pd.read_csv(ROOT / "data" / "processed" / "daily_clean.csv", parse_dates=["date_local"])
a = daily[daily["city"].eq("Almaty")].set_index("date_local").sort_index().asfreq("D")

X = build_features(a)
y = a["pm25_mean"]
ok = y.notna() & X["pm_lag1"].notna()
model = make_model().fit(X[ok], np.log1p(y[ok]))

# typical ratios used as defaults when the user only knows today's daily mean
v = a.dropna(subset=["pm25_mean", "pm25_max", "pm25_evening"])
heat = is_heating(v.index)
ratios = {
    "max_to_mean": {"heating": float((v["pm25_max"] / v["pm25_mean"])[heat].median()),
                    "non_heating": float((v["pm25_max"] / v["pm25_mean"])[~heat].median())},
    "evening_to_mean": {"heating": float((v["pm25_evening"] / v["pm25_mean"])[heat].median()),
                        "non_heating": float((v["pm25_evening"] / v["pm25_mean"])[~heat].median())},
}

# out-of-sample errors from the walk-forward test -> forecast ranges and alert probability
wf = pd.read_csv(ROOT / "dashboard" / "data" / "forecast_almaty.csv", parse_dates=["date_local"])
wf = wf.dropna(subset=["actual", "gbm"])
log_ratio = np.log(wf["actual"] / wf["gbm"])
residuals = {"heating": log_ratio[wf["heating"]].round(4).tolist(),
             "non_heating": log_ratio[~wf["heating"]].round(4).tolist()}

bundle = {
    "model": model,
    "features": FEATURES,
    "trained_on": [str(X[ok].index.min().date()), str(X[ok].index.max().date())],
    "n_train_days": int(ok.sum()),
    "ratios": ratios,
    "residuals": residuals,
    "station": {"name": "Almaty (U.S. Consulate monitor, OpenAQ 8876)", "lat": 43.252855, "lon": 76.931180},
}
out = ROOT / "app" / "model.joblib"
out.parent.mkdir(exist_ok=True)
joblib.dump(bundle, out)
print(f"saved {out}  |  trained on {bundle['n_train_days']} days {bundle['trained_on']}")
print("ratios:", {k: {s: round(x, 2) for s, x in d.items()} for k, d in ratios.items()})
