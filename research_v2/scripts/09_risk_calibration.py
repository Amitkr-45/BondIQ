import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bondiq.calibration import conformal_quantile
from bondiq.evaluation import interval_metrics

START = time.perf_counter()

OUTPUT = Path("results/risk_calibration")
INPUT = Path("results/financial_hybrid")

if OUTPUT.exists():
    raise FileExistsError("Experiment already exists")

ALPHA = 0.1
WINDOW = 20
MIN_PERIODS = 5
MIN_BONDS = 5
GATE = 4
POWER = 0.35

REFERENCE = (
    Path.home()
    / "Desktop/BondIQ/data/bond_sample.parquet"
)

assert hashlib.sha256(
    REFERENCE.read_bytes()
).hexdigest() == (
    "51bc8ae000a8a91748e7cefdb87681b65"
    "cf02943ecd78eda3305d2fc56c62fc6"
)

# ==========================================
# 1. BUILD HISTORICAL MARKET RISK PROXY
# ==========================================

ref = pd.read_parquet(
    REFERENCE,
    columns=["cusip_id", "trd_exctn_dt", "pr"]
).sort_values(
    ["cusip_id", "trd_exctn_dt"]
).reset_index(drop=True)

calendar = pd.DatetimeIndex(
    ref["trd_exctn_dt"].unique()
).sort_values()

ref["session"] = calendar.get_indexer(
    ref["trd_exctn_dt"]
)

grouped = ref.groupby("cusip_id")

ref["previous_session"] = (
    grouped["session"].shift(1)
)

ref["previous_price"] = (
    grouped["pr"].shift(1)
)

ref["abs_return"] = np.abs(
    np.log(
        ref["pr"].astype(float)
        / ref["previous_price"].astype(float)
    )
)

valid = (
    (
        ref["session"]
        - ref["previous_session"] == 1
    )
    & np.isfinite(ref["abs_return"])
)

history = (
    ref.loc[valid]
    .groupby("trd_exctn_dt")
    .agg(
        daily_risk=("abs_return", "median"),
        bond_count=("abs_return", "size")
    )
    .reindex(calendar)
)

history["daily_risk"] = (
    history["daily_risk"].where(
        history["bond_count"] >= MIN_BONDS
    )
)

history["rolling_risk"] = (
    history["daily_risk"]
    .rolling(
        WINDOW,
        min_periods=MIN_PERIODS
    )
    .mean()
)

# Fixed normalizer estimated using only
# reference observations before 2018.

normalizer = float(
    history.loc[
        history.index < "2018-01-01",
        "rolling_risk"
    ].median()
)

assert np.isfinite(normalizer)
assert normalizer > 0

history["risk_multiplier"] = (
    history["rolling_risk"] / normalizer
).clip(0.5, 2.5)

print("MARKET RISK PROXY")
print("=" * 65)
print("Reference bonds:", ref["cusip_id"].nunique())
print("Reference sessions:", len(history))
print("Historical risk normalizer:", normalizer)

print("\nAnnual market risk multiplier:")

print(
    history["risk_multiplier"]
    .groupby(history.index.year)
    .mean()
    .loc[2018:2025]
    .round(5)
    .to_string()
)

# ==========================================
# 2. LOAD CALIBRATION AND RESEARCH DATA
# ==========================================

cal = pd.read_parquet(
    INPUT / "calibration_features.parquet"
)

research = pd.read_parquet(
    INPUT / "research_features.parquet"
)

assert len(cal) == 40704
assert len(research) == 644667

assert (
    cal["valuation_date"] >= "2018-01-01"
).all()

assert (
    cal["valuation_date"] < "2022-01-01"
).all()

assert (
    research["valuation_date"] >= "2022-01-01"
).all()

assert not set(cal["cusip_id"]).intersection(
    research["cusip_id"]
)

test = research.loc[
    research["common_served"]
].reset_index(drop=True)

assert len(test) == 644542

for frame in [cal, test]:

    assert (
        frame["previous_date"]
        < frame["valuation_date"]
    ).all()

    assert frame["days_since_trade"].between(
        1, 365
    ).all()

    assert np.isfinite(
        frame["actual_price"]
    ).all()

    assert (frame["actual_price"] > 0).all()

# ==========================================
# 3. STRICTLY HISTORICAL RISK LOOKUP
# ==========================================

def risk_features(frame):

    dates = history.index.to_numpy(
        dtype="datetime64[ns]"
    )

    t = frame["valuation_date"].to_numpy(
        dtype="datetime64[ns]"
    )

    # Most recent reference date strictly
    # preceding the valuation date.

    idx = np.searchsorted(
        dates,
        t,
        side="left"
    ) - 1

    market = np.ones(len(frame), dtype=float)

    has_previous = idx >= 0

    assert np.all(
        dates[idx[has_previous]]
        < t[has_previous]
    )

    market[has_previous] = (
        history["risk_multiplier"]
        .to_numpy(dtype=float)[
            idx[has_previous]
        ]
    )

    available = (
        has_previous & np.isfinite(market)
    )

    market = np.where(
        available, market, 1.0
    )

    price = frame["lag_pr"].to_numpy(
        dtype=float
    )

    duration = frame["lag_mod_dur"].to_numpy(
        dtype=float
    )

    instrument = np.ones(len(frame))

    usable = (
        np.isfinite(price)
        & np.isfinite(duration)
        & (price > 0)
        & (duration > 0)
    )

    instrument[usable] = np.sqrt(
        (duration[usable] / 5.0)
        * (price[usable] / 100.0)
    )

    instrument = np.clip(
        instrument, 0.5, 2.0
    )

    gap = frame["days_since_trade"].to_numpy(
        dtype=float
    )

    scales = {
        "Global": np.ones(len(frame)),
        "SqrtGap": np.sqrt(gap),
        "MarketSqrt": np.sqrt(gap) * market,
        "MarketPower": gap**POWER * market,
        "InstrumentRisk": (
            gap**POWER * market * instrument
        )
    }

    for scale in scales.values():

        assert np.isfinite(scale).all()
        assert (scale > 0).all()

    return scales, market, available, instrument


cal_scales, cal_market, cal_available, _ = (
    risk_features(cal)
)

test_scales, test_market, test_available, _ = (
    risk_features(test)
)

print("\nRISK FEATURE AVAILABILITY")
print("Calibration:", cal_available.mean())
print("Research:", test_available.mean())

# ==========================================
# 4. POINT ESTIMATOR CANDIDATES
# ==========================================

def point_predictions(frame):

    dc = frame["dc_point"].to_numpy(dtype=float)

    hybrid = frame[
        "FinancialHybrid_point"
    ].to_numpy(dtype=float)

    gap = frame["days_since_trade"].to_numpy()

    return {
        "DurationConvexity": dc,
        "FinancialHybrid": hybrid,
        "GatedHybrid": np.where(
            gap >= GATE, hybrid, dc
        )
    }


cal_points = point_predictions(cal)
test_points = point_predictions(test)

cal_actual = cal["actual_price"].to_numpy(
    dtype=float
)

actual = test["actual_price"].to_numpy(
    dtype=float
)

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

# ==========================================
# 5. CALIBRATE ALL 15 COMBINATIONS
# ==========================================

quantiles = {}
rows = []

for model, cal_point in cal_points.items():

    assert np.isfinite(cal_point).all()
    assert (cal_point > 0).all()

    point = test_points[model]

    assert np.isfinite(point).all()
    assert (point > 0).all()

    residual = np.abs(
        cal_actual - cal_point
    )

    quantiles[model] = {}

    for method, cal_scale in cal_scales.items():

        # Fit quantiles on calibration data only.

        scores = residual / cal_scale

        q = conformal_quantile(
            scores,
            alpha=ALPHA
        )

        quantiles[model][method] = float(q)

        width = q * test_scales[method]

        lower = np.maximum(
            point - width, 0.0
        )

        upper = point + width

        assert np.isfinite(lower).all()
        assert np.isfinite(upper).all()
        assert (lower <= point).all()
        assert (upper >= point).all()

        for group_name, mask in groups.items():

            if not mask.any():
                continue

            error = actual[mask] - point[mask]

            metrics = interval_metrics(
                actual[mask],
                lower[mask],
                upper[mask],
                alpha=ALPHA
            )

            rows.append({
                "model": model,
                "method": method,
                "group": group_name,
                "n": int(mask.sum()),
                "MAE": np.abs(error).mean(),
                "RMSE": np.sqrt(
                    np.mean(error**2)
                ),
                "coverage_pct":
                    100 * metrics["coverage"],
                "mean_width":
                    metrics["mean_width"],
                "winkler_score":
                    metrics["winkler_score"],
                "quantile": q
            })

metrics = pd.DataFrame(rows)

# ==========================================
# 6. REPORT POINT ESTIMATION
# ==========================================

point_metrics = metrics.loc[
    metrics["method"] == "SqrtGap",
    ["model", "group", "n", "MAE", "RMSE"]
]

print("\nPOINT ESTIMATOR COMPARISON")
print("=" * 90)

print(
    point_metrics.pivot(
        index="group",
        columns="model",
        values="MAE"
    ).round(5).to_string()
)

# ==========================================
# 7. COMPARE UNCERTAINTY METHODS
# ==========================================

summary = []

for (model, method), part in metrics.groupby(
    ["model", "method"]
):

    indexed = part.set_index("group")

    overall = indexed.loc["Overall"]
    stale = indexed.loc[">= 30 days"]
    extreme = indexed.loc[">= 90 days"]

    annual = indexed.loc[
        ["2022", "2023", "2024", "2025"],
        "coverage_pct"
    ]

    summary.append({
        "model": model,
        "method": method,
        "MAE": overall["MAE"],
        "RMSE": overall["RMSE"],
        "coverage": overall["coverage_pct"],
        "width": overall["mean_width"],
        "winkler": overall["winkler_score"],
        "coverage_2022": annual["2022"],
        "coverage_2025": annual["2025"],
        "worst_year_coverage": annual.min(),
        "mean_annual_coverage_error":
            np.abs(annual - 90).mean(),
        "coverage_30": stale["coverage_pct"],
        "width_30": stale["mean_width"],
        "winkler_30": stale["winkler_score"],
        "coverage_90": extreme["coverage_pct"],
        "width_90": extreme["mean_width"],
        "winkler_90": extreme["winkler_score"]
    })

summary = pd.DataFrame(summary)

print("\nOVERALL UNCERTAINTY COMPARISON")
print("=" * 100)

print(
    summary[
        [
            "model", "method", "MAE", "RMSE",
            "coverage", "width", "winkler"
        ]
    ].round(5).to_string(index=False)
)

print("\nYEARLY COVERAGE ROBUSTNESS")
print("=" * 100)

print(
    summary[
        [
            "model", "method",
            "coverage_2022", "coverage_2025",
            "worst_year_coverage",
            "mean_annual_coverage_error"
        ]
    ].round(5).to_string(index=False)
)

print("\nSTALE BOND UNCERTAINTY")
print("=" * 100)

print(
    summary[
        [
            "model", "method",
            "coverage_30", "width_30", "winkler_30",
            "coverage_90", "width_90", "winkler_90"
        ]
    ].round(5).to_string(index=False)
)

# ==========================================
# 8. SAVE EXPERIMENT RESULTS
# ==========================================

OUTPUT.mkdir(parents=True, exist_ok=False)

metrics.to_csv(
    OUTPUT / "metrics.csv",
    index=False
)

summary.to_csv(
    OUTPUT / "summary.csv",
    index=False
)

point_metrics.to_csv(
    OUTPUT / "point_metrics.csv",
    index=False
)

history.to_parquet(
    OUTPUT / "market_risk_history.parquet"
)

metadata = {
    "alpha": ALPHA,
    "window": WINDOW,
    "min_periods": MIN_PERIODS,
    "min_bonds": MIN_BONDS,
    "historical_risk_normalizer": normalizer,
    "gate_days": GATE,
    "gap_power": POWER,
    "market_clip": [0.5, 2.5],
    "instrument_clip": [0.5, 2.0],
    "calibration_rows": len(cal),
    "research_served_rows": len(test),
    "quantiles": quantiles,
    "reserved_holdout_evaluated": False,
    "elapsed_seconds": time.perf_counter() - START
}

(OUTPUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nRISK CALIBRATION EXPERIMENT COMPLETED")
print("=" * 65)
print("Point estimators:", len(cal_points))
print("Calibration methods:", len(cal_scales))
print("Total combinations:", len(cal_points)*len(cal_scales))
print("Reserved holdout not accessed.")
print("Elapsed seconds:", round(
    time.perf_counter() - START, 3
))
print("Results:", OUTPUT)
