"""Evaluate market-aware point estimation."""

import runpy
import time

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from bondiq.market_features import (
    build_market_history,
    market_features,
    MARKET_FEATURES
)

from bondiq.calibration import (
    fit_normalized_calibrator,
    normalized_intervals
)

from bondiq.evaluation import interval_metrics


ALPHA = 0.1

# ==========================================
# 1. REPRODUCE HISTORICAL MODEL
# ==========================================

state = runpy.run_path(
    "experiments/04_baseline_experiment.py"
)

train = state["train"].copy()
calibration = state["calibration"].copy()
test = state["test"].copy()

features = state["FEATURES"]

old_model = state["boosting"]

# ==========================================
# 2. BUILD REFERENCE MARKET HISTORY
# ==========================================

print("\nBUILDING MARKET HISTORY")
print("=" * 65)

reference = pd.read_parquet(
    "data/bond_sample.parquet"
)

start = time.perf_counter()

history = build_market_history(
    reference,
    min_bonds=5
)

print("Reference bonds:", reference["cusip_id"].nunique())
print("Reference dates:", len(history))
print("Usable market dates:", history["available"].sum())

print(
    "Market history construction time:",
    round(time.perf_counter() - start, 4)
)

print("\nReference bond counts per date:")
print(history["bond_count"].describe())

# ==========================================
# 3. CREATE POINT-IN-TIME FEATURES
# ==========================================

def augment(part):

    extra = market_features(
        history,
        part["previous_date"],
        part["trd_exctn_dt"],
        part["lag_pr"]
    )

    for col in MARKET_FEATURES:
        part[col] = extra[col].to_numpy()

    return part


train = augment(train)
calibration = augment(calibration)
test = augment(test)

new_features = features + MARKET_FEATURES

print("\nNEW FEATURES")
print("=" * 65)

print(test[MARKET_FEATURES].describe())

print("Original features:", len(features))
print("Augmented features:", len(new_features))

print(
    "Test rows with market information:",
    (test["market_sessions"] > 0).sum()
)

# ==========================================
# 4. TRAIN AUGMENTED POINT ESTIMATOR
# ==========================================

model = clone(old_model)

start = time.perf_counter()

model.fit(
    train[new_features],
    train["price_change"]
)

print(
    "\nMarket-aware model training time:",
    round(time.perf_counter() - start, 4)
)

actual_test = test["pr"].to_numpy()

last_test = test["lag_pr"].to_numpy()

market_only = (
    last_test
    + test["market_price_change"].to_numpy()
)

market_boost = (
    last_test
    + model.predict(test[new_features])
)

predictions = {
    "Persistence": last_test,
    "HistoricalBoost": state["boost_test"],
    "MarketPersistence": market_only,
    "MarketBoost": market_boost
}

# ==========================================
# 5. EVALUATE POINT PREDICTIONS
# ==========================================

gaps = test["days_since_trade"].to_numpy()

groups = {
    "Overall": np.ones(len(test), dtype=bool),
    "1-3 days": (gaps >= 1) & (gaps <= 3),
    "4-7 days": (gaps >= 4) & (gaps <= 7),
    "8-14 days": (gaps >= 8) & (gaps <= 14),
    "15-30 days": (gaps >= 15) & (gaps <= 30),
    "31+ days": gaps >= 31,
    ">= 7 days": gaps >= 7,
    ">= 14 days": gaps >= 14,
    ">= 30 days": gaps >= 30,
    ">= 60 days": gaps >= 60,
    ">= 90 days": gaps >= 90
}

results = []

for group, mask in groups.items():

    if not mask.any():
        continue

    baseline_mae = mean_absolute_error(
        actual_test[mask],
        last_test[mask]
    )

    for name, pred in predictions.items():

        mae = mean_absolute_error(
            actual_test[mask],
            pred[mask]
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual_test[mask],
                pred[mask]
            )
        )

        results.append({
            "group": group,
            "model": name,
            "n": int(mask.sum()),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2_score(
                actual_test[mask],
                pred[mask]
            ),
            "MAE_improvement_pct": (
                100 * (baseline_mae - mae)
                / baseline_mae
                if baseline_mae > 0
                else np.nan
            )
        })

results = pd.DataFrame(results)

print("\nMARKET-AWARE POINT ESTIMATION")
print("=" * 80)

print(
    results.round(5).to_string(index=False)
)

print("\nMAE COMPARISON")
print("=" * 80)

print(
    results.pivot(
        index="group",
        columns="model",
        values="MAE"
    ).round(5).to_string()
)

# ==========================================
# 6. RECALIBRATE SQUARE-ROOT INTERVALS
# ==========================================

actual_cal = calibration["pr"].to_numpy()
last_cal = calibration["lag_pr"].to_numpy()

market_cal = (
    last_cal
    + model.predict(calibration[new_features])
)

cal_predictions = {
    "HistoricalBoost": state["boost_cal"],
    "MarketBoost": market_cal
}

cal_scale = np.sqrt(
    calibration["days_since_trade"].to_numpy()
)

test_scale = np.sqrt(gaps)

interval_results = []

for name, cal_pred in cal_predictions.items():

    q = fit_normalized_calibrator(
        np.abs(actual_cal - cal_pred),
        cal_scale,
        alpha=ALPHA
    )

    lower, upper = normalized_intervals(
        predictions[name],
        test_scale,
        q
    )

    for group, mask in groups.items():

        if not mask.any():
            continue

        metrics = interval_metrics(
            actual_test[mask],
            lower[mask],
            upper[mask],
            alpha=ALPHA
        )

        interval_results.append({
            "group": group,
            "model": name,
            "quantile": q,
            **metrics
        })

interval_results = pd.DataFrame(
    interval_results
)

interval_results["coverage_pct"] = (
    100 * interval_results["coverage"]
)

print("\nMARKET-AWARE INTERVAL EVALUATION")
print("=" * 80)

print(
    interval_results[
        [
            "group",
            "model",
            "n",
            "coverage_pct",
            "mean_width",
            "winkler_score"
        ]
    ].round(5).to_string(index=False)
)

# ==========================================
# 7. SAVE EXPERIMENTAL RESULTS
# ==========================================

results.to_csv(
    "results/market_valuation_results.csv",
    index=False
)

interval_results.to_csv(
    "results/market_interval_results.csv",
    index=False
)

print("\nResults saved successfully.")
print("Reserved holdout was not accessed.")
