import time
from pathlib import Path

import numpy as np
import pandas as pd

START = time.perf_counter()

OUTPUT = Path("results/adaptive_sensitivity")

if OUTPUT.exists():
    raise FileExistsError("Experiment already exists")

MIN_OBSERVATIONS = 20
SHRINKAGE = 20
MIN_BETA = 0.0
MAX_BETA = 3.0

# ==========================================
# 1. LOAD PREVIOUS EXPERIMENT RESULTS
# ==========================================

baseline = pd.read_parquet(
    "results/duration_experiment/predictions.parquet"
)

history = pd.read_parquet(
    "results/duration_experiment/"
    "reference_yield_history.parquet"
).sort_index()

history.index = pd.to_datetime(history.index)

assert history.index.is_unique

calendar = pd.DatetimeIndex(history.index)

available = (
    history["contributing_bonds"] >= 5
)

market_factor = history["yield_move"].where(
    available
)

research = pd.read_parquet(
    "datasets/v2/recent_research.parquet",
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

assert len(research) == 1308121
assert research["cusip_id"].nunique() == 2000

# ==========================================
# 2. CONSTRUCT PAIRED YIELD CHANGES
# ==========================================

research["session"] = calendar.get_indexer(
    research["trd_exctn_dt"]
)

research["market_move"] = (
    research["trd_exctn_dt"].map(market_factor)
)

grouped = research.groupby("cusip_id")

research["previous_session"] = (
    grouped["session"].shift(1)
)

research["previous_ytm"] = (
    grouped["ytm"].shift(1)
)

research["bond_move"] = (
    research["ytm"]
    - research["previous_ytm"]
)

valid = (
    (research["session"] >= 0)
    & (research["previous_session"] >= 0)
    & (
        research["session"]
        - research["previous_session"] == 1
    )
    & np.isfinite(research["market_move"])
    & np.isfinite(research["bond_move"])
)

x = research["market_move"].to_numpy(
    dtype=float
)

z = research["bond_move"].to_numpy(
    dtype=float
)

research["xx"] = np.where(valid, x*x, 0.0)
research["xz"] = np.where(valid, x*z, 0.0)
research["matched"] = valid.astype(np.int64)

print("HISTORICAL REGRESSION INPUTS")
print("=" * 65)
print("Historical observations:", len(research))
print("Matched yield changes:", int(valid.sum()))

# ==========================================
# 3. EXPANDING SUFFICIENT STATISTICS
# ==========================================

grouped = research.groupby("cusip_id")

sxx = grouped["xx"].cumsum().to_numpy()
sxz = grouped["xz"].cumsum().to_numpy()
n = grouped["matched"].cumsum().to_numpy()

reliable = (
    (n >= MIN_OBSERVATIONS)
    & np.isfinite(sxx)
    & np.isfinite(sxz)
    & (sxx > 1e-12)
)

beta_ols = np.ones(len(research))

np.divide(
    sxz,
    sxx,
    out=beta_ols,
    where=reliable
)

weight = n / (n + SHRINKAGE)

beta_regularized = (
    weight * beta_ols + (1 - weight)
)

beta_regularized = np.where(
    reliable,
    beta_regularized,
    1.0
)

beta_regularized = np.clip(
    beta_regularized,
    MIN_BETA,
    MAX_BETA
)

research["beta"] = beta_regularized
research["beta_observations"] = n
research["beta_reliable"] = reliable

# ==========================================
# 4. ENFORCE TEMPORAL INFORMATION BOUNDARY
# ==========================================

# Statistics at date s include observations
# through s. For valuation at t > s, use
# those statistics rather than statistics at t.

grouped = research.groupby("cusip_id")

research["previous_date"] = (
    grouped["trd_exctn_dt"].shift(1)
)

for col in [
    "pr",
    "mod_dur",
    "convexity",
    "beta",
    "beta_observations",
    "beta_reliable"
]:

    research["lag_" + col] = (
        grouped[col].shift(1)
    )

eligible = (
    (research["trd_exctn_dt"] >= "2022-01-01")
    & research["previous_date"].notna()
)

targets = research.loc[eligible].reset_index(
    drop=True
)

assert len(targets) == 644667
assert len(targets) == len(baseline)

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

assert (
    targets["previous_date"]
    < targets["trd_exctn_dt"]
).all()

# ==========================================
# 5. ADAPTIVE DURATION-CONVEXITY
# ==========================================

actual = baseline["actual_price"].to_numpy(
    dtype=float
)

gaps = baseline["days_since_trade"].to_numpy()

common = np.logical_and.reduce([
    baseline[m + "_served"].to_numpy(dtype=bool)
    for m in [
        "Persistence",
        "HistoricalBoost",
        "MarketPersistence",
        "MarketBoost"
    ]
])

assert common.sum() == 644542

price = targets["lag_pr"].to_numpy(dtype=float)

duration = targets[
    "lag_mod_dur"
].to_numpy(dtype=float)

convexity = targets[
    "lag_convexity"
].to_numpy(dtype=float)

beta = targets["lag_beta"].to_numpy(dtype=float)

beta_reliable = targets[
    "lag_beta_reliable"
].to_numpy(dtype=bool)

yield_move = baseline[
    "yield_move"
].to_numpy(dtype=float)

dc = baseline[
    "DurationConvexity_point"
].to_numpy(dtype=float)

dc_used = baseline[
    "convexity_used"
].to_numpy(dtype=bool)

adjusted_move = beta * yield_move

with np.errstate(
    invalid="ignore",
    over="ignore"
):

    candidate = price * (
        1
        - duration * adjusted_move
        + 0.5 * convexity * adjusted_move**2
    )

adaptive_used = (
    common
    & dc_used
    & beta_reliable
    & np.isfinite(candidate)
    & (candidate > 0)
)

adaptive = np.where(
    adaptive_used,
    candidate,
    dc
)

assert np.isfinite(adaptive[common]).all()

assert (adaptive[common] >= 0).all()

# ==========================================
# 6. MATCHED EVALUATION
# ==========================================

predictions = {
    m: baseline[m + "_point"].to_numpy(dtype=float)
    for m in [
        "Persistence",
        "MarketPersistence",
        "MarketBoost",
        "Duration",
        "DurationConvexity"
    ]
}

predictions["AdaptiveDurationConvexity"] = adaptive

groups = {
    "Overall": np.ones(len(targets), dtype=bool),
    "1-3 days": gaps <= 3,
    "4-7 days": (gaps >= 4) & (gaps <= 7),
    "8-14 days": (gaps >= 8) & (gaps <= 14),
    "15-30 days": (gaps >= 15) & (gaps <= 30),
    "31+ days": gaps >= 31
}

for g in [7, 14, 30, 60, 90]:
    groups[f">= {g} days"] = gaps >= g

years = targets["trd_exctn_dt"].dt.year.to_numpy()

for year in [2022, 2023, 2024, 2025]:
    groups[str(year)] = years == year

rows = []
diagnostics = []

for name, group in groups.items():

    mask = group & common

    if not mask.any():
        continue

    dc_mae = np.abs(
        actual[mask] - dc[mask]
    ).mean()

    for model, point in predictions.items():

        error = actual[mask] - point[mask]

        mae = np.abs(error).mean()

        rows.append({
            "group": name,
            "model": model,
            "n": int(mask.sum()),
            "MAE": mae,
            "RMSE": np.sqrt(np.mean(error**2)),
            "improvement_vs_DC_pct":
                100 * (1 - mae/dc_mae)
        })

    used = mask & adaptive_used

    diagnostics.append({
        "group": name,
        "requests": int(mask.sum()),
        "adaptive_used": int(used.sum()),
        "adaptive_used_pct": 100 * used.sum()/mask.sum(),
        "mean_beta": (
            float(beta[used].mean())
            if used.any() else np.nan
        ),
        "DC_MAE_when_used": (
            float(np.abs(actual[used]-dc[used]).mean())
            if used.any() else np.nan
        ),
        "adaptive_MAE_when_used": (
            float(np.abs(actual[used]-adaptive[used]).mean())
            if used.any() else np.nan
        )
    })

metrics = pd.DataFrame(rows)
diagnostics = pd.DataFrame(diagnostics)

print("\nSENSITIVITY DISTRIBUTION")
print("=" * 65)

print(
    pd.Series(beta[adaptive_used]).describe(
        percentiles=[0.01, 0.1, 0.5, 0.9, 0.99]
    )
)

print("\nOVERALL MATCHED COMPARISON")
print("=" * 90)

print(
    metrics[metrics["group"] == "Overall"]
    .round(5).to_string(index=False)
)

print("\nMAE BY GAP AND YEAR")
print("=" * 90)

print(
    metrics.pivot(
        index="group",
        columns="model",
        values="MAE"
    ).round(5).to_string()
)

print("\nADAPTIVE ESTIMATOR DIAGNOSTICS")
print("=" * 90)

print(
    diagnostics.round(5).to_string(index=False)
)

# ==========================================
# 7. SAVE RESULTS
# ==========================================

OUTPUT.mkdir(parents=True, exist_ok=False)

metrics.to_csv(
    OUTPUT / "metrics.csv", index=False
)

diagnostics.to_csv(
    OUTPUT / "diagnostics.csv", index=False
)

baseline["adaptive_beta"] = beta

baseline["beta_observations"] = targets[
    "lag_beta_observations"
]

baseline["adaptive_used"] = adaptive_used

baseline[
    "AdaptiveDurationConvexity_point"
] = adaptive

baseline.to_parquet(
    OUTPUT / "predictions.parquet",
    index=False
)

print("\nADAPTIVE SENSITIVITY EXPERIMENT COMPLETED")
print("=" * 65)
print("Reserved holdout not accessed.")
print("Elapsed seconds:", round(
    time.perf_counter() - START, 3
))
print("Results:", OUTPUT)
