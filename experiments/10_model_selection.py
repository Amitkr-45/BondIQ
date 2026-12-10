"""Final development comparison of point estimators."""

import runpy

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

from bondiq.calibration import (
    fit_normalized_calibrator,
    normalized_intervals
)

from bondiq.evaluation import interval_metrics


ALPHA = 0.1


# ==========================================
# 1. REPRODUCE MARKET EXPERIMENT
# ==========================================

state = runpy.run_path(
    "experiments/09_market_valuation.py"
)

calibration = state["calibration"]
test = state["test"]

actual_cal = calibration["pr"].to_numpy()
actual_test = test["pr"].to_numpy()

last_cal = calibration["lag_pr"].to_numpy()
last_test = test["lag_pr"].to_numpy()

cal_gaps = calibration[
    "days_since_trade"
].to_numpy()

test_gaps = test[
    "days_since_trade"
].to_numpy()

cal_scale = np.sqrt(cal_gaps)
test_scale = np.sqrt(test_gaps)


# ==========================================
# 2. CALIBRATION PREDICTIONS
# ==========================================

cal_predictions = {

    "Persistence": last_cal,

    "HistoricalBoost": state["state"]["boost_cal"],

    "MarketPersistence": (
        last_cal
        + calibration["market_price_change"].to_numpy()
    ),

    "MarketBoost": state["market_cal"]

}

test_predictions = state["predictions"]

assert set(cal_predictions) == set(test_predictions)


# ==========================================
# 3. EVALUATION GROUPS
# ==========================================

groups = {
    "Overall": np.ones(len(test), dtype=bool),
    "1-3 days": (test_gaps <= 3),
    "4-7 days": (test_gaps >= 4) & (test_gaps <= 7),
    "8-14 days": (test_gaps >= 8) & (test_gaps <= 14),
    "15-30 days": (test_gaps >= 15) & (test_gaps <= 30),
    "31+ days": test_gaps >= 31
}

for gap in [7, 14, 30, 60, 90]:
    groups[f">= {gap} days"] = test_gaps >= gap


# ==========================================
# 4. CALIBRATE EVERY ESTIMATOR SEPARATELY
# ==========================================

results = []
quantiles = []

for name in cal_predictions:

    pred_cal = np.asarray(
        cal_predictions[name], dtype=float
    )

    pred_test = np.asarray(
        test_predictions[name], dtype=float
    )

    assert len(pred_cal) == len(actual_cal)
    assert len(pred_test) == len(actual_test)

    assert np.isfinite(pred_cal).all()
    assert np.isfinite(pred_test).all()

    residuals = np.abs(
        actual_cal - pred_cal
    )

    q = fit_normalized_calibrator(
        residuals,
        cal_scale,
        alpha=ALPHA
    )

    lower, upper = normalized_intervals(
        pred_test,
        test_scale,
        q
    )

    assert np.all(lower <= pred_test)
    assert np.all(pred_test <= upper)

    quantiles.append({
        "model": name,
        "quantile": q,
        "negative_point_estimates": int(
            (pred_test < 0).sum()
        ),
        "negative_lower_bounds": int(
            (lower < 0).sum()
        )
    })

    for group, mask in groups.items():

        if not mask.any():
            continue

        metrics = interval_metrics(
            actual_test[mask],
            lower[mask],
            upper[mask],
            alpha=ALPHA
        )

        mae = mean_absolute_error(
            actual_test[mask],
            pred_test[mask]
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual_test[mask],
                pred_test[mask]
            )
        )

        results.append({
            "group": group,
            "model": name,
            "MAE": mae,
            "RMSE": rmse,
            "quantile": q,
            **metrics
        })


# ==========================================
# 5. DISPLAY RESULTS
# ==========================================

results = pd.DataFrame(results)
quantiles = pd.DataFrame(quantiles)

results["coverage_pct"] = (
    100 * results["coverage"]
)

print("\nMODEL-SPECIFIC CONFORMAL QUANTILES")
print("=" * 80)

print(
    quantiles.round(6).to_string(index=False)
)

print("\nFINAL DEVELOPMENT COMPARISON")
print("=" * 80)

columns = [
    "group",
    "model",
    "n",
    "MAE",
    "RMSE",
    "coverage_pct",
    "mean_width",
    "winkler_score"
]

print(
    results[columns].round(5).to_string(index=False)
)

for metric in [
    "MAE",
    "RMSE",
    "coverage_pct",
    "mean_width",
    "winkler_score"
]:

    print(f"\n{metric.upper()} COMPARISON")
    print("=" * 80)

    print(
        results.pivot(
            index="group",
            columns="model",
            values=metric
        ).round(5).to_string()
    )


# ==========================================
# 6. SAVE RESULTS
# ==========================================

results.to_csv(
    "results/model_selection_results.csv",
    index=False
)

quantiles.to_csv(
    "results/model_selection_quantiles.csv",
    index=False
)

print("\nFinal development comparison saved.")
print("Reserved holdout was not accessed.")
