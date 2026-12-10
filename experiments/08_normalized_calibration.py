"""Compare global, Mondrian and normalized calibration."""

import runpy
import time

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor

from bondiq.calibration import (
    conformal_quantile,
    assign_gap_groups,
    fit_group_calibrator,
    fit_normalized_calibrator,
    normalized_intervals,
    GAP_LABELS
)

from bondiq.evaluation import interval_metrics


ALPHA = 0.1
SCALE_FLOOR = 0.05
SEED = 42


# ==========================================
# 1. REPRODUCE THE BASELINE
# ==========================================

state = runpy.run_path(
    "experiments/04_baseline_experiment.py"
)

train = state["train"]
calibration = state["calibration"]
test = state["test"]

FEATURES = state["FEATURES"]

point_model = state["boosting"]

X_cal = calibration[FEATURES]
X_test = test[FEATURES]

actual_cal = state["actual_cal"]
actual_test = state["actual_test"]

pred_cal = state["boost_cal"]
pred_test = state["boost_test"]

cal_gaps = calibration[
    "days_since_trade"
].to_numpy()

test_gaps = test[
    "days_since_trade"
].to_numpy()

cal_residuals = np.abs(actual_cal - pred_cal)


# ==========================================
# 2. TEMPORAL OUT-OF-SAMPLE RESIDUALS
# ==========================================

print("\nTEMPORAL RESIDUAL GENERATION")
print("=" * 65)

folds = [
    ("2010-01-01", "2014-01-01"),
    ("2014-01-01", "2016-01-01"),
    ("2016-01-01", "2018-01-01")
]

feature_parts = []
residual_parts = []

start_time = time.perf_counter()

for start, end in folds:

    fold_train = train[
        train["trd_exctn_dt"] < start
    ]

    fold_validation = train[
        (train["trd_exctn_dt"] >= start) &
        (train["trd_exctn_dt"] < end)
    ]

    assert len(fold_train) > 0
    assert len(fold_validation) > 0

    assert (
        fold_train["trd_exctn_dt"].max()
        < fold_validation["trd_exctn_dt"].min()
    )

    fold_model = clone(point_model)

    fold_model.fit(
        fold_train[FEATURES],
        fold_train["price_change"]
    )

    fold_predictions = (
        fold_validation["lag_pr"].to_numpy()
        + fold_model.predict(
            fold_validation[FEATURES]
        )
    )

    residuals = np.abs(
        fold_validation["pr"].to_numpy()
        - fold_predictions
    )

    feature_parts.append(
        fold_validation[FEATURES]
    )

    residual_parts.append(residuals)

    print(
        f"{start} to {end}: "
        f"train={len(fold_train)}, "
        f"validation={len(fold_validation)}, "
        f"MAE={residuals.mean():.6f}"
    )

X_scale = pd.concat(
    feature_parts,
    ignore_index=True
)

scale_residuals = np.concatenate(
    residual_parts
)

print("Scale training observations:", len(X_scale))

print(
    "Residual generation time:",
    round(time.perf_counter() - start_time, 4),
    "seconds"
)


# ==========================================
# 3. TRAIN ERROR-SCALE MODEL
# ==========================================

print("\nTRAINING ERROR-SCALE MODEL")

# Log transformation ensures positive scale
# predictions after exponentiation.

scale_target = np.log(
    np.maximum(scale_residuals, SCALE_FLOOR)
)

scale_model = HistGradientBoostingRegressor(
    max_iter=100,
    max_leaf_nodes=15,
    learning_rate=0.05,
    min_samples_leaf=50,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=SEED
)

start_time = time.perf_counter()

scale_model.fit(
    X_scale,
    scale_target
)

print(
    "Scale model training time:",
    round(time.perf_counter() - start_time, 4),
    "seconds"
)


def predict_scale(X):

    return np.maximum(
        np.exp(scale_model.predict(X)),
        SCALE_FLOOR
    )


learned_cal_scale = predict_scale(X_cal)
learned_test_scale = predict_scale(X_test)

assert np.isfinite(learned_cal_scale).all()
assert np.isfinite(learned_test_scale).all()

assert (learned_cal_scale > 0).all()
assert (learned_test_scale > 0).all()

print(
    "\nLearned test scale percentiles:",
    np.percentile(
        learned_test_scale,
        [0, 25, 50, 75, 95, 99, 100]
    )
)


# ==========================================
# 4. GLOBAL CONFORMAL
# ==========================================

global_q = conformal_quantile(
    cal_residuals,
    alpha=ALPHA
)

global_lower = pred_test - global_q
global_upper = pred_test + global_q


# ==========================================
# 5. MONDRIAN CONFORMAL
# ==========================================

mondrian = fit_group_calibrator(
    cal_residuals,
    cal_gaps,
    alpha=ALPHA,
    min_group_size=50
)

mondrian_lower, mondrian_upper, fallback = (
    mondrian.intervals(
        pred_test,
        test_gaps
    )
)


# ==========================================
# 6. SQUARE-ROOT GAP NORMALIZATION
# ==========================================

sqrt_cal_scale = np.sqrt(cal_gaps)
sqrt_test_scale = np.sqrt(test_gaps)

sqrt_q = fit_normalized_calibrator(
    cal_residuals,
    sqrt_cal_scale,
    alpha=ALPHA
)

sqrt_lower, sqrt_upper = normalized_intervals(
    pred_test,
    sqrt_test_scale,
    sqrt_q
)


# ==========================================
# 7. LEARNED NORMALIZED CONFORMAL
# ==========================================

learned_q = fit_normalized_calibrator(
    cal_residuals,
    learned_cal_scale,
    alpha=ALPHA
)

learned_lower, learned_upper = (
    normalized_intervals(
        pred_test,
        learned_test_scale,
        learned_q
    )
)

print("\nCALIBRATION QUANTILES")
print("=" * 65)

print("Global:", global_q)
print("Square-root normalized:", sqrt_q)
print("Learned normalized:", learned_q)

print("Mondrian fallbacks:", fallback.sum())


# ==========================================
# 8. COMPARE IDENTICAL POINT PREDICTIONS
# ==========================================

methods = {
    "Global": (global_lower, global_upper),
    "Mondrian": (mondrian_lower, mondrian_upper),
    "SqrtGap": (sqrt_lower, sqrt_upper),
    "Learned": (learned_lower, learned_upper)
}

results = []

test_groups = assign_gap_groups(test_gaps)

groups = {
    "Overall": np.ones(len(test), dtype=bool)
}

for i, label in enumerate(GAP_LABELS):

    groups[f"{label} days"] = (
        test_groups == i
    )

for gap in [7, 14, 30, 60, 90]:

    groups[f">= {gap} days"] = (
        test_gaps >= gap
    )

for group_name, mask in groups.items():

    if not mask.any():
        continue

    for name, (lower, upper) in methods.items():

        assert np.all(lower <= pred_test)
        assert np.all(pred_test <= upper)

        metrics = interval_metrics(
            actual_test[mask],
            lower[mask],
            upper[mask],
            alpha=ALPHA
        )

        results.append({
            "group": group_name,
            "method": name,
            **metrics
        })


# ==========================================
# 9. REPORT RESULTS
# ==========================================

result_df = pd.DataFrame(results)

result_df["coverage_pct"] = (
    result_df["coverage"] * 100
)

result_df["coverage_error_pct"] = (
    result_df["coverage_error"] * 100
)

columns = [
    "group",
    "method",
    "n",
    "coverage_pct",
    "mean_width",
    "winkler_score",
    "coverage_error_pct"
]

print("\nNORMALIZED CALIBRATION RESULTS")
print("=" * 80)

print(
    result_df[columns]
    .round(4)
    .to_string(index=False)
)

print("\nCOVERAGE COMPARISON")
print("=" * 80)

print(
    result_df.pivot(
        index="group",
        columns="method",
        values="coverage_pct"
    ).round(2).to_string()
)

print("\nWINKLER SCORE COMPARISON")
print("=" * 80)

print(
    result_df.pivot(
        index="group",
        columns="method",
        values="winkler_score"
    ).round(4).to_string()
)


# ==========================================
# 10. SAVE RESULTS
# ==========================================

result_df.to_csv(
    "results/normalized_calibration_results.csv",
    index=False
)

predictions = pd.DataFrame({
    "cusip_id": test["cusip_id"].to_numpy(),
    "valuation_date": test["trd_exctn_dt"].to_numpy(),
    "days_since_trade": test_gaps,
    "actual_price": actual_test,
    "predicted_price": pred_test,
    "learned_scale": learned_test_scale
})

for method, (lower, upper) in methods.items():

    predictions[f"{method.lower()}_lower"] = lower
    predictions[f"{method.lower()}_upper"] = upper

predictions.to_parquet(
    "results/normalized_predictions.parquet",
    index=False
)

print("\nResults saved successfully.")
print("Reserved holdout was not accessed.")
