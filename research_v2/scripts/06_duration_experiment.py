import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

START = time.perf_counter()

PROJECT = Path.home() / "Desktop" / "BondIQ"

REFERENCE = PROJECT / "data/bond_sample.parquet"

RESEARCH = Path(
    "datasets/v2/recent_research.parquet"
)

BASELINE = Path(
    "results/frozen_generalization/predictions.parquet"
)

OUTPUT = Path("results/duration_experiment")

MIN_BONDS = 5
MIN_COVERAGE = 0.8

if OUTPUT.exists():
    raise FileExistsError("Experiment already exists")

assert hashlib.sha256(
    REFERENCE.read_bytes()
).hexdigest() == (
    "51bc8ae000a8a91748e7cefdb87681b65"
    "cf02943ecd78eda3305d2fc56c62fc6"
)

assert hashlib.sha256(
    RESEARCH.read_bytes()
).hexdigest() == (
    "b1e6c8ef0be51338d5dc3d3a81713a0c9"
    "b372e29f38fc1ca05ccca72d05cb287"
)

# ==========================================
# 1. LOAD ORIGINAL REFERENCE PANEL
# ==========================================

reference = pd.read_parquet(
    REFERENCE,
    columns=[
        "cusip_id",
        "trd_exctn_dt",
        "ytm"
    ]
).sort_values(
    ["cusip_id", "trd_exctn_dt"]
).reset_index(drop=True)

calendar = pd.DatetimeIndex(
    reference["trd_exctn_dt"].unique()
).sort_values()

reference["session"] = calendar.get_indexer(
    reference["trd_exctn_dt"]
)

grouped = reference.groupby("cusip_id")

reference["previous_session"] = (
    grouped["session"].shift(1)
)

reference["previous_ytm"] = (
    grouped["ytm"].shift(1)
)

reference["yield_change"] = (
    reference["ytm"]
    - reference["previous_ytm"]
)

valid = (
    (
        reference["session"]
        - reference["previous_session"]
        == 1
    )
    & np.isfinite(reference["ytm"])
    & np.isfinite(reference["previous_ytm"])
    & np.isfinite(reference["yield_change"])
)

history = (
    reference.loc[valid]
    .groupby("trd_exctn_dt")
    .agg(
        yield_move=("yield_change", "median"),
        contributing_bonds=("yield_change", "size")
    )
    .reindex(calendar)
)

history["contributing_bonds"] = (
    history["contributing_bonds"].fillna(0)
)

available = (
    history["contributing_bonds"] >= MIN_BONDS
).to_numpy()

daily_move = np.where(
    available,
    history["yield_move"].to_numpy(dtype=float),
    0.0
)

assert np.isfinite(daily_move).all()

print("REFERENCE YIELD FACTOR")
print("=" * 65)
print("Reference bonds:", reference["cusip_id"].nunique())
print("Panel sessions:", len(calendar))
print("Available yield sessions:", available.sum())

print("\nYield factor in basis points:")

print(
    pd.Series(daily_move[available] * 10000)
    .describe(
        percentiles=[0.01, 0.5, 0.99]
    )
)

# ==========================================
# 2. PREFIX SUMS FOR RANGE QUERIES
# ==========================================

move_prefix = np.concatenate([
    [0.0],
    np.cumsum(daily_move)
])

count_prefix = np.concatenate([
    [0],
    np.cumsum(available.astype(np.int64))
])

# ==========================================
# 3. LOAD RESEARCH TARGETS
# ==========================================

research = pd.read_parquet(
    RESEARCH,
    columns=[
        "cusip_id",
        "trd_exctn_dt",
        "pr",
        "ytm",
        "mod_dur",
        "convexity"
    ]
).sort_values(
    ["cusip_id", "trd_exctn_dt"]
).reset_index(drop=True)

grouped = research.groupby("cusip_id")

research["previous_date"] = (
    grouped["trd_exctn_dt"].shift(1)
)

for name in ["pr", "ytm", "mod_dur", "convexity"]:

    research["lag_" + name] = (
        grouped[name].shift(1)
    )

eligible = (
    (research["trd_exctn_dt"] >= "2022-01-01")
    & research["previous_date"].notna()
)

targets = research.loc[eligible].reset_index(
    drop=True
)

assert len(targets) == 644667

baseline = pd.read_parquet(BASELINE)

assert len(baseline) == len(targets)

# Ensure exact alignment with R2 evaluation.

np.testing.assert_array_equal(
    targets["cusip_id"].to_numpy(),
    baseline["cusip_id"].to_numpy()
)

np.testing.assert_array_equal(
    targets["trd_exctn_dt"].to_numpy(),
    baseline["valuation_date"].to_numpy()
)

np.testing.assert_array_equal(
    targets["previous_date"].to_numpy(),
    baseline["previous_date"].to_numpy()
)

np.testing.assert_array_equal(
    targets["pr"].to_numpy(dtype=float),
    baseline["actual_price"].to_numpy(dtype=float)
)

print("\nLagged financial characteristics:")

print(
    targets[
        ["lag_ytm", "lag_mod_dur", "lag_convexity"]
    ].describe(
        percentiles=[0.01, 0.5, 0.99]
    )
)

# ==========================================
# 4. STRICT HISTORICAL YIELD MOVEMENT
# ==========================================

dates = calendar.to_numpy(
    dtype="datetime64[ns]"
)

s = targets["previous_date"].to_numpy(
    dtype="datetime64[ns]"
)

t = targets["trd_exctn_dt"].to_numpy(
    dtype="datetime64[ns]"
)

assert np.all(s < t)

left = np.searchsorted(
    dates, s, side="right"
)

right = np.searchsorted(
    dates, t, side="left"
)

assert np.all(right >= left)

sessions = right - left

usable_sessions = (
    count_prefix[right]
    - count_prefix[left]
)

yield_move = (
    move_prefix[right]
    - move_prefix[left]
)

coverage = np.divide(
    usable_sessions,
    sessions,
    out=np.zeros(len(targets), dtype=float),
    where=sessions > 0
)

# ==========================================
# 5. NEW FINANCIAL ESTIMATORS
# ==========================================

price = targets["lag_pr"].to_numpy(
    dtype=float
)

duration = targets["lag_mod_dur"].to_numpy(
    dtype=float
)

convexity = targets["lag_convexity"].to_numpy(
    dtype=float
)

actual = baseline["actual_price"].to_numpy(
    dtype=float
)

gaps = baseline["days_since_trade"].to_numpy()

models = [
    "Persistence",
    "HistoricalBoost",
    "MarketPersistence",
    "MarketBoost"
]

common = np.logical_and.reduce([
    baseline[m + "_served"].to_numpy(dtype=bool)
    for m in models
])

assert common.sum() == 644542

default = baseline[
    "MarketPersistence_point"
].to_numpy(dtype=float)

# Require valid duration and reliable market
# yield information. Otherwise use the existing
# structural estimator.

duration_valid = (
    common
    & np.isfinite(duration)
    & (duration > 0)
    & (sessions > 0)
    & (coverage >= MIN_COVERAGE)
)

with np.errstate(
    invalid="ignore",
    over="ignore"
):

    linear = price * (
        1 - duration * yield_move
    )

    quadratic = price * (
        1
        - duration * yield_move
        + 0.5 * convexity * yield_move**2
    )

duration_valid &= (
    np.isfinite(linear)
    & (linear > 0)
)

duration_point = np.where(
    duration_valid,
    linear,
    default
)

convexity_valid = (
    duration_valid
    & np.isfinite(convexity)
    & (convexity >= 0)
    & np.isfinite(quadratic)
    & (quadratic > 0)
)

# If convexity is unusable, retain the
# duration-only estimate.

convexity_point = np.where(
    convexity_valid,
    quadratic,
    duration_point
)

assert np.isfinite(duration_point[common]).all()
assert np.isfinite(convexity_point[common]).all()

assert (duration_point[common] >= 0).all()
assert (convexity_point[common] >= 0).all()

predictions = {
    name: baseline[
        name + "_point"
    ].to_numpy(dtype=float)
    for name in models
}

predictions["Duration"] = duration_point
predictions["DurationConvexity"] = convexity_point

# ==========================================
# 6. MATCHED EVALUATION
# ==========================================

groups = {
    "Overall": np.ones(
        len(targets), dtype=bool
    ),
    "1-3 days": gaps <= 3,
    "4-7 days": (gaps >= 4) & (gaps <= 7),
    "8-14 days": (gaps >= 8) & (gaps <= 14),
    "15-30 days": (gaps >= 15) & (gaps <= 30),
    "31+ days": gaps >= 31
}

for g in [7, 14, 30, 60, 90]:
    groups[f">= {g} days"] = gaps >= g

years = targets[
    "trd_exctn_dt"
].dt.year.to_numpy()

for year in [2022, 2023, 2024, 2025]:
    groups[str(year)] = years == year

rows = []
diagnostics = []

for group_name, group in groups.items():

    valid = common & group

    if not valid.any():
        continue

    persistence_mae = np.abs(
        actual[valid]
        - predictions["Persistence"][valid]
    ).mean()

    default_mae = np.abs(
        actual[valid] - default[valid]
    ).mean()

    diagnostics.append({
        "group": group_name,
        "requests": int(valid.sum()),
        "duration_used": int(
            (valid & duration_valid).sum()
        ),
        "convexity_used": int(
            (valid & convexity_valid).sum()
        ),
        "duration_used_pct": (
            100 * duration_valid[valid].mean()
        )
    })

    for name, point in predictions.items():

        error = actual[valid] - point[valid]

        mae = np.abs(error).mean()

        rows.append({
            "group": group_name,
            "model": name,
            "n": int(valid.sum()),
            "MAE": mae,
            "RMSE": np.sqrt(np.mean(error**2)),
            "improvement_vs_persistence_pct":
                100 * (1 - mae / persistence_mae),
            "improvement_vs_default_pct":
                100 * (1 - mae / default_mae)
        })

metrics = pd.DataFrame(rows)
diagnostics = pd.DataFrame(diagnostics)

print("\nOVERALL MODEL COMPARISON")
print("=" * 90)

print(
    metrics[
        metrics["group"] == "Overall"
    ].round(5).to_string(index=False)
)

print("\nMAE BY TRADING GAP")
print("=" * 90)

print(
    metrics.pivot(
        index="group",
        columns="model",
        values="MAE"
    ).round(5).to_string()
)

print("\nFINANCIAL MODEL AVAILABILITY")
print("=" * 90)

print(
    diagnostics.round(3).to_string(index=False)
)

# ==========================================
# 7. SAVE RESULTS
# ==========================================

OUTPUT.mkdir(parents=True, exist_ok=False)

metrics.to_csv(
    OUTPUT / "metrics.csv",
    index=False
)

diagnostics.to_csv(
    OUTPUT / "availability.csv",
    index=False
)

history.to_parquet(
    OUTPUT / "reference_yield_history.parquet"
)

baseline["Duration_point"] = duration_point
baseline["DurationConvexity_point"] = convexity_point
baseline["duration_used"] = duration_valid
baseline["convexity_used"] = convexity_valid
baseline["yield_move"] = yield_move
baseline["yield_factor_coverage"] = coverage

baseline.to_parquet(
    OUTPUT / "predictions.parquet",
    index=False
)

print("\nDURATION EXPERIMENT COMPLETED")
print("=" * 65)
print("Common served requests:", common.sum())
print("No model fitting performed.")
print("No holdout evaluation performed.")
print("Elapsed seconds:", round(
    time.perf_counter() - START, 3
))
print("Results:", OUTPUT)
