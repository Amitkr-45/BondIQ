import hashlib
import json
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from bondiq.features import (
    HistoricalFeatureStore,
    ALL_FEATURES
)

from bondiq.models import (
    new_boosting_model,
    predict_prices
)

START = time.perf_counter()

PROJECT = Path.home() / "Desktop" / "BondIQ"

OUTPUT = Path("results/financial_hybrid")

if OUTPUT.exists():
    raise FileExistsError("Experiment already exists")

FROZEN_COMMIT = (
    "a99ca1bd039e182af055ad97c83d5ff9e95077e2"
)

assert subprocess.check_output(
    ["git", "-C", str(PROJECT), "rev-parse", "HEAD"],
    text=True
).strip() == FROZEN_COMMIT

subprocess.run(
    [
        "git", "-C", str(PROJECT),
        "diff", "--exit-code", FROZEN_COMMIT,
        "--", "src/", "artifacts/"
    ],
    check=True
)

TRAIN_END = "2018-01-01"
CALIBRATION_END = "2022-01-01"

FEATURES = ALL_FEATURES + [
    "yield_move",
    "yield_factor_coverage",
    "dc_adjustment",
    "dc_used"
]


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ==========================================
# 1. VERIFY AND LOAD DATA
# ==========================================

reference_path = PROJECT / "data/bond_sample.parquet"

historical_path = Path(
    "datasets/v2/historical_research.parquet"
)

recent_path = Path(
    "datasets/v2/recent_research.parquet"
)

assert sha256(reference_path) == (
    "51bc8ae000a8a91748e7cefdb87681b65"
    "cf02943ecd78eda3305d2fc56c62fc6"
)

assert sha256(historical_path) == (
    "2007d5dbba4b3400a500ef685859266e"
    "692b304a984e427024ae053133346b24"
)

assert sha256(recent_path) == (
    "b1e6c8ef0be51338d5dc3d3a81713a0c9"
    "b372e29f38fc1ca05ccca72d05cb287"
)

reference = pd.read_parquet(reference_path)

historical = pd.read_parquet(historical_path)

recent = pd.read_parquet(recent_path)

manifest = json.loads(
    Path("datasets/partition_manifest.json").read_text()
)

reserved_ids = set(
    manifest["partitions"]["reserved_holdout"]
)

id_sets = [
    set(reference["cusip_id"]),
    set(historical["cusip_id"]),
    set(recent["cusip_id"]),
    reserved_ids
]

for i in range(len(id_sets)):
    for j in range(i + 1, len(id_sets)):
        assert not id_sets[i].intersection(id_sets[j])

assert len(historical) == 345599
assert len(recent) == 1308121

assert (
    historical["trd_exctn_dt"] < CALIBRATION_END
).all()

print("Dataset fingerprints verified.")
print("All four instrument populations are disjoint.")

# ==========================================
# 2. LOAD REFERENCE YIELD FACTOR
# ==========================================

history = pd.read_parquet(
    "results/duration_experiment/"
    "reference_yield_history.parquet"
).sort_index()

dates = history.index.to_numpy(
    dtype="datetime64[ns]"
)

available = (
    history["contributing_bonds"] >= 5
).to_numpy()

daily_move = np.where(
    available,
    history["yield_move"].to_numpy(dtype=float),
    0.0
)

assert np.isfinite(daily_move).all()

move_prefix = np.r_[0.0, np.cumsum(daily_move)]

count_prefix = np.r_[
    0, np.cumsum(available.astype(np.int64))
]


# ==========================================
# 3. REUSABLE FINANCIAL FEATURE GENERATION
# ==========================================

def prepare_features(observations, start_date=None):

    data = observations.sort_values(
        ["cusip_id", "trd_exctn_dt"]
    ).reset_index(drop=True)

    previous = data.groupby(
        "cusip_id"
    )["trd_exctn_dt"].shift(1)

    mask = previous.notna()

    if start_date is not None:
        mask &= (
            data["trd_exctn_dt"] >= start_date
        )

    targets = data.loc[mask].reset_index(drop=True)

    requests = targets[
        ["cusip_id", "trd_exctn_dt"]
    ].rename(
        columns={"trd_exctn_dt": "valuation_date"}
    )

    store = HistoricalFeatureStore(
        observations=data,
        reference=reference,
        min_market_bonds=5
    )

    f = store.features(requests)

    np.testing.assert_array_equal(
        f["previous_date"].to_numpy(),
        previous.loc[mask].to_numpy()
    )

    assert f["has_history"].all()

    assert (
        f["previous_date"] < f["valuation_date"]
    ).all()

    np.testing.assert_array_equal(
        store.market_history.index.to_numpy(
            dtype="datetime64[ns]"
        ),
        dates
    )

    f["actual_price"] = targets["pr"].to_numpy(
        dtype=float
    )

    # Strict historical market interval: s < d < t.

    left = np.searchsorted(
        dates,
        f["previous_date"].to_numpy(
            dtype="datetime64[ns]"
        ),
        side="right"
    )

    right = np.searchsorted(
        dates,
        f["valuation_date"].to_numpy(
            dtype="datetime64[ns]"
        ),
        side="left"
    )

    assert np.all(right >= left)

    sessions = right - left

    usable = count_prefix[right] - count_prefix[left]

    move = move_prefix[right] - move_prefix[left]

    coverage = np.divide(
        usable,
        sessions,
        out=np.zeros(len(f), dtype=float),
        where=sessions > 0
    )

    price = f["lag_pr"].to_numpy(dtype=float)

    duration = f["lag_mod_dur"].to_numpy(dtype=float)

    convexity = f["lag_convexity"].to_numpy(dtype=float)

    default = predict_prices(
        f, None, "MarketPersistence"
    ).astype(float)

    # Reproduce the exact R3 fallback policy.

    with np.errstate(
        invalid="ignore", over="ignore"
    ):

        linear = price * (1 - duration * move)

        quadratic = price * (
            1
            - duration * move
            + 0.5 * convexity * move**2
        )

    duration_valid = (
        np.isfinite(duration)
        & (duration > 0)
        & (sessions > 0)
        & (coverage >= 0.8)
        & np.isfinite(linear)
        & (linear > 0)
    )

    convexity_valid = (
        duration_valid
        & np.isfinite(convexity)
        & (convexity >= 0)
        & np.isfinite(quadratic)
        & (quadratic > 0)
    )

    duration_point = np.where(
        duration_valid, linear, default
    )

    dc = np.where(
        convexity_valid, quadratic, duration_point
    )

    f["yield_move"] = move
    f["yield_factor_coverage"] = coverage
    f["dc_point"] = dc
    f["dc_adjustment"] = dc - price
    f["dc_used"] = convexity_valid.astype(float)

    f[FEATURES] = f[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    assert np.isfinite(dc).all()

    return f


# ==========================================
# 4. BUILD TRAINING AND CALIBRATION DATA
# ==========================================

print("\nPreparing historical features...", flush=True)

old = prepare_features(historical)

old = old[
    old["days_since_trade"] <= 365
].copy()

train = old[
    old["valuation_date"] < TRAIN_END
].copy()

calibration = old[
    (old["valuation_date"] >= TRAIN_END)
    & (old["valuation_date"] < CALIBRATION_END)
].copy()

assert not train.empty
assert not calibration.empty

assert (
    train["valuation_date"].max()
    < calibration["valuation_date"].min()
)

print("\nTRAINING AND CALIBRATION")
print("=" * 65)
print("Training rows:", len(train))
print("Training bonds:", train["cusip_id"].nunique())
print("Calibration rows:", len(calibration))
print("Calibration bonds:", calibration["cusip_id"].nunique())
print("Features:", len(FEATURES))

for g in [7, 14, 30, 60, 90]:

    print(
        f"Gap >= {g}:",
        "train =", int(
            (train["days_since_trade"] >= g).sum()
        ),
        "calibration =", int(
            (calibration["days_since_trade"] >= g).sum()
        )
    )

# ==========================================
# 5. FIT CONTROLLED ML COMPARISON
# ==========================================

print("\nTraining DirectBoostV2...", flush=True)

direct = new_boosting_model()

direct.fit(
    train[FEATURES],
    train["actual_price"] - train["lag_pr"]
)

print("Training FinancialHybrid...", flush=True)

hybrid = new_boosting_model()

hybrid.fit(
    train[FEATURES],
    train["actual_price"] - train["dc_point"]
)


def ml_predictions(f):

    dc = f["dc_point"].to_numpy(dtype=float)

    direct_point = (
        f["lag_pr"].to_numpy(dtype=float)
        + direct.predict(f[FEATURES])
    )

    hybrid_point = (
        dc + hybrid.predict(f[FEATURES])
    )

    direct_valid = (
        np.isfinite(direct_point)
        & (direct_point > 0)
    )

    hybrid_valid = (
        np.isfinite(hybrid_point)
        & (hybrid_point > 0)
    )

    print(
        "Invalid direct/hybrid estimates:",
        int((~direct_valid).sum()),
        int((~hybrid_valid).sum())
    )

    return (
        np.where(direct_valid, direct_point, dc),
        np.where(hybrid_valid, hybrid_point, dc)
    )


calibration["DirectBoostV2_point"], \
calibration["FinancialHybrid_point"] = (
    ml_predictions(calibration)
)

# ==========================================
# 6. EVALUATE ON RECENT RESEARCH BONDS
# ==========================================

print("\nPreparing recent features...", flush=True)

test = prepare_features(
    recent,
    start_date=CALIBRATION_END
)

baseline = pd.read_parquet(
    "results/duration_experiment/predictions.parquet"
)

assert len(test) == len(baseline) == 644667

for col in [
    "cusip_id",
    "valuation_date",
    "previous_date",
    "actual_price",
    "days_since_trade"
]:

    np.testing.assert_array_equal(
        test[col].to_numpy(),
        baseline[col].to_numpy()
    )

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

np.testing.assert_allclose(
    test.loc[common, "dc_point"],
    baseline.loc[common, "DurationConvexity_point"],
    rtol=1e-7,
    atol=1e-7
)

print("R3 financial prediction parity: PASS")

test["DirectBoostV2_point"], \
test["FinancialHybrid_point"] = ml_predictions(test)

predictions = {
    m: baseline[m + "_point"].to_numpy(dtype=float)
    for m in [
        "Persistence",
        "MarketPersistence",
        "MarketBoost"
    ]
}

predictions["DurationConvexity"] = (
    test["dc_point"].to_numpy(dtype=float)
)

for m in ["DirectBoostV2", "FinancialHybrid"]:

    predictions[m] = test[
        m + "_point"
    ].to_numpy(dtype=float)

actual = test["actual_price"].to_numpy(dtype=float)

gaps = test["days_since_trade"].to_numpy()

years = test["valuation_date"].dt.year.to_numpy()

groups = {
    "Overall": np.ones(len(test), dtype=bool),
    "1-3 days": gaps <= 3,
    "4-7 days": (gaps >= 4) & (gaps <= 7),
    "8-14 days": (gaps >= 8) & (gaps <= 14),
    "15-30 days": (gaps >= 15) & (gaps <= 30),
    "31+ days": gaps >= 31
}

for g in [7, 14, 30, 60, 90]:
    groups[f">= {g} days"] = gaps >= g

for year in [2022, 2023, 2024, 2025]:
    groups[str(year)] = years == year

rows = []

for name, group in groups.items():

    valid = common & group

    if not valid.any():
        continue

    dc_mae = np.abs(
        actual[valid]
        - predictions["DurationConvexity"][valid]
    ).mean()

    for model, point in predictions.items():

        error = actual[valid] - point[valid]

        mae = np.abs(error).mean()

        rows.append({
            "group": name,
            "model": model,
            "n": int(valid.sum()),
            "MAE": mae,
            "RMSE": np.sqrt(np.mean(error**2)),
            "improvement_vs_DC_pct":
                100 * (1 - mae / dc_mae)
        })

metrics = pd.DataFrame(rows)

print("\nOVERALL COMPARISON")
print("=" * 90)

print(
    metrics[metrics["group"] == "Overall"]
    .round(5).to_string(index=False)
)

print("\nMAE BY TRADING GAP AND YEAR")
print("=" * 90)

print(
    metrics.pivot(
        index="group",
        columns="model",
        values="MAE"
    ).round(5).to_string()
)

# ==========================================
# 7. SAVE OUTPUTS FOR R6 CALIBRATION
# ==========================================

OUTPUT.mkdir(parents=True, exist_ok=False)

metrics.to_csv(
    OUTPUT / "metrics.csv",
    index=False
)

calibration.to_parquet(
    OUTPUT / "calibration_features.parquet",
    index=False
)

test["common_served"] = common

test.to_parquet(
    OUTPUT / "research_features.parquet",
    index=False
)

joblib.dump(
    {
        "direct": direct,
        "hybrid": hybrid,
        "features": FEATURES,
        "train_end": TRAIN_END,
        "calibration_end": CALIBRATION_END
    },
    OUTPUT / "experimental_models.joblib",
    compress=3
)

metadata = {
    "training_rows": len(train),
    "calibration_rows": len(calibration),
    "research_rows": len(test),
    "common_served": int(common.sum()),
    "training_bonds": train["cusip_id"].nunique(),
    "calibration_bonds":
        calibration["cusip_id"].nunique(),
    "frozen_commit": FROZEN_COMMIT,
    "features": FEATURES,
    "financial_prediction_parity": True,
    "reserved_holdout_evaluated": False,
    "elapsed_seconds": time.perf_counter() - START
}

(OUTPUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nFINANCIAL HYBRID EXPERIMENT COMPLETED")
print("=" * 65)
print("Reserved holdout not accessed.")
print("Elapsed seconds:", round(
    time.perf_counter() - START, 3
))
print("Results:", OUTPUT)
