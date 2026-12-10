import time
import math

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

SEED = 42

TRAIN_END = "2018-01-01"
CALIBRATION_END = "2022-01-01"

ALPHA = 0.10

# ==========================================
# 1. LOAD AND VALIDATE DATA
# ==========================================

print("Loading local dataset...", flush=True)

df = pd.read_parquet("data/bond_sample.parquet")

df["trd_exctn_dt"] = pd.to_datetime(
    df["trd_exctn_dt"]
)

df = df.sort_values(
    ["cusip_id", "trd_exctn_dt"]
).reset_index(drop=True)

assert not df.duplicated(
    ["cusip_id", "trd_exctn_dt"]
).any(), "Duplicate bond-date pairs found"

assert df["pr"].notna().all()
assert np.isfinite(df["pr"]).all()
assert (df["pr"] > 0).all()

print("Original dataset:", df.shape)


# ==========================================
# 2. LEAKAGE-FREE FEATURE ENGINEERING
# ==========================================

print("\nConstructing historical features...",
      flush=True)

grouped = df.groupby("cusip_id")

df["previous_date"] = grouped[
    "trd_exctn_dt"
].shift(1)

df["days_since_trade"] = (
    df["trd_exctn_dt"] - df["previous_date"]
).dt.days

lag_columns = [
    "pr",
    "ytm",
    "credit_spread",
    "bond_maturity",
    "mod_dur",
    "convexity",
    "trade_count",
    "qvolume",
    "bond_age",
    "bond_amt_outstanding"
]

for col in lag_columns:
    df[f"lag_{col}"] = grouped[col].shift(1)

df["lag2_pr"] = grouped["pr"].shift(2)

df["previous_price_change"] = (
    df["lag_pr"] - df["lag2_pr"]
)

# Log-transform skewed liquidity variables.
df["log_lag_volume"] = np.log1p(
    df["lag_qvolume"].clip(lower=0)
)

df["log_lag_amount"] = np.log1p(
    df["lag_bond_amt_outstanding"].clip(lower=0)
)

# Prediction target
df["price_change"] = (
    df["pr"] - df["lag_pr"]
)

# First observation of each bond has no history.
df = df.dropna(
    subset=[
        "previous_date",
        "lag_pr",
        "days_since_trade",
        "price_change"
    ]
).copy()

# Critical temporal invariants
assert (
    df["previous_date"] < df["trd_exctn_dt"]
).all()

assert (df["days_since_trade"] > 0).all()

FEATURES = [
    "lag_pr",
    "lag_ytm",
    "lag_credit_spread",
    "lag_bond_maturity",
    "lag_mod_dur",
    "lag_convexity",
    "lag_trade_count",
    "log_lag_volume",
    "lag_bond_age",
    "log_lag_amount",
    "days_since_trade",
    "previous_price_change"
]

TARGET = "price_change"

df[FEATURES] = df[FEATURES].replace(
    [np.inf, -np.inf], np.nan
)

print("Usable observations:", len(df))
print("Number of features:", len(FEATURES))

print("\nFEATURE PREVIEW")
print(
    df[
        [
            "cusip_id",
            "trd_exctn_dt",
            "previous_date",
            "lag_pr",
            "pr",
            "days_since_trade",
            "price_change"
        ]
    ].head(10).to_string(index=False)
)


# ==========================================
# 3. CHRONOLOGICAL SPLIT
# ==========================================

train = df[
    df["trd_exctn_dt"] < TRAIN_END
].copy()

calibration = df[
    (df["trd_exctn_dt"] >= TRAIN_END) &
    (df["trd_exctn_dt"] < CALIBRATION_END)
].copy()

test = df[
    df["trd_exctn_dt"] >= CALIBRATION_END
].copy()

assert len(train) > 0
assert len(calibration) > 0
assert len(test) > 0

assert (
    train["trd_exctn_dt"].max()
    < calibration["trd_exctn_dt"].min()
)

assert (
    calibration["trd_exctn_dt"].max()
    < test["trd_exctn_dt"].min()
)

print("\nCHRONOLOGICAL SPLITS")
print("=" * 65)

for name, part in [
    ("Training", train),
    ("Calibration", calibration),
    ("Testing", test)
]:
    print(f"\n{name}")
    print("Rows:", len(part))
    print("Bonds:", part["cusip_id"].nunique())
    print("Start:", part["trd_exctn_dt"].min())
    print("End:", part["trd_exctn_dt"].max())

    for gap in [7, 14, 30]:
        print(
            f"Trading gaps >= {gap} days:",
            (part["days_since_trade"] >= gap).sum()
        )

X_train = train[FEATURES]
y_train = train[TARGET]

X_cal = calibration[FEATURES]
X_test = test[FEATURES]

actual_cal = calibration["pr"].to_numpy()
actual_test = test["pr"].to_numpy()

last_cal = calibration["lag_pr"].to_numpy()
last_test = test["lag_pr"].to_numpy()


# ==========================================
# 4. EVALUATION FUNCTION
# ==========================================

results = []

def evaluate(name, actual, predicted):

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    results.append({
        "model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"\n{name}")
    print(f"MAE : {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2  : {r2:.6f}")

    return mae


# ==========================================
# 5. PERSISTENCE BASELINE
# ==========================================

print("\nMODEL EVALUATION")
print("=" * 65)

baseline_mae = evaluate(
    "Last Observed Price",
    actual_test,
    last_test
)


# ==========================================
# 6. RIDGE REGRESSION
# ==========================================

ridge = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=10.0))
])

start = time.perf_counter()

ridge.fit(X_train, y_train)

print(
    "\nRidge training time:",
    round(time.perf_counter() - start, 3),
    "seconds"
)

ridge_cal = last_cal + ridge.predict(X_cal)
ridge_test = last_test + ridge.predict(X_test)

evaluate(
    "Ridge Residual Model",
    actual_test,
    ridge_test
)


# ==========================================
# 7. GRADIENT BOOSTING
# ==========================================

boosting = HistGradientBoostingRegressor(
    max_iter=100,
    max_leaf_nodes=15,
    learning_rate=0.05,
    min_samples_leaf=50,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=SEED
)

print("\nTraining gradient boosting...",
      flush=True)

start = time.perf_counter()

boosting.fit(X_train, y_train)

print(
    "Boosting training time:",
    round(time.perf_counter() - start, 3),
    "seconds"
)

boost_cal = last_cal + boosting.predict(X_cal)
boost_test = last_test + boosting.predict(X_test)

evaluate(
    "Gradient Boosting Residual Model",
    actual_test,
    boost_test
)


# ==========================================
# 8. PERFORMANCE BY TRADING GAP
# ==========================================

predictions = {
    "Persistence": last_test,
    "Ridge": ridge_test,
    "Boosting": boost_test
}

print("\nPERFORMANCE BY TRADING GAP")
print("=" * 65)

gap_values = test["days_since_trade"].to_numpy()

for lo, hi in [
    (1, 3),
    (4, 7),
    (8, 14),
    (15, 30),
    (31, np.inf)
]:

    mask = (gap_values >= lo) & (gap_values <= hi)

    if not mask.any():
        continue

    print(f"\nGap: {lo} to {hi} days")
    print("Observations:", mask.sum())

    for name, pred in predictions.items():

        error = mean_absolute_error(
            actual_test[mask],
            pred[mask]
        )

        print(f"{name:15s} MAE: {error:.6f}")


# ==========================================
# 9. SPLIT CONFORMAL PREDICTION
# ==========================================

print("\n90% CONFORMAL PREDICTION INTERVALS")
print("=" * 65)

for name, cal_pred, test_pred in [
    ("Persistence", last_cal, last_test),
    ("Ridge", ridge_cal, ridge_test),
    ("Boosting", boost_cal, boost_test)
]:

    residuals = np.abs(actual_cal - cal_pred)

    n = len(residuals)

    k = math.ceil((n + 1) * (1 - ALPHA))

    if k > n:
        q = np.inf
    else:
        q = np.partition(residuals, k - 1)[k - 1]

    lower = test_pred - q
    upper = test_pred + q

    assert np.all(lower <= upper)

    coverage = np.mean(
        (actual_test >= lower) &
        (actual_test <= upper)
    )

    print(f"\n{name}")
    print("Calibration size:", n)
    print(f"Conformal quantile: {q:.6f}")
    print(f"Test coverage: {coverage * 100:.2f}%")
    print(f"Mean interval width: {np.mean(upper-lower):.6f}")

    for minimum_gap in [7, 14, 30]:

        mask = gap_values >= minimum_gap

        if mask.any():

            subgroup_coverage = np.mean(
                (actual_test[mask] >= lower[mask]) &
                (actual_test[mask] <= upper[mask])
            )

            print(
                f"Coverage for gaps >= {minimum_gap} days: "
                f"{100 * subgroup_coverage:.2f}% "
                f"(n={mask.sum()})"
            )


# ==========================================
# 10. FINAL SUMMARY
# ==========================================

summary = pd.DataFrame(results)

summary["MAE_improvement_pct"] = (
    100 * (baseline_mae - summary["MAE"])
    / baseline_mae
)

print("\nFINAL RESULTS")
print("=" * 65)

print(
    summary.round(6).to_string(index=False)
)

summary.to_csv(
    "results/baseline_reproduced.csv",
    index=False
)

print("\nSaved baseline_results.csv")
print("Feasibility experiment completed.")
