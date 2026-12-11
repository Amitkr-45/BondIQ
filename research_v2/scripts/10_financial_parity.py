import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from bondiq.financial import (
    FinancialFactors,
    FINANCIAL_FEATURES,
    predict_gated
)

from bondiq.calibration import conformal_quantile
from bondiq.evaluation import interval_metrics

START = time.perf_counter()

PROJECT = Path.home() / "Desktop/BondIQ"

HYBRID = Path("results/financial_hybrid")
RISK = Path("results/risk_calibration")

config = json.loads(
    (RISK / "metadata.json").read_text()
)

artifact = joblib.load(
    HYBRID / "experimental_models.joblib"
)

assert artifact["features"] == FINANCIAL_FEATURES

model = artifact["hybrid"]

reference = pd.read_parquet(
    PROJECT / "data/bond_sample.parquet"
)

start = time.perf_counter()

factors = FinancialFactors(
    reference,
    config["historical_risk_normalizer"]
)

print(
    "Factor initialization seconds:",
    round(time.perf_counter() - start, 5)
)

# Verify reference factor construction.

old_yield = pd.read_parquet(
    "results/duration_experiment/"
    "reference_yield_history.parquet"
)

old_risk = pd.read_parquet(
    RISK / "market_risk_history.parquet"
)

np.testing.assert_allclose(
    factors.yield_history["yield_move"],
    old_yield["yield_move"],
    rtol=1e-10,
    atol=1e-12,
    equal_nan=True
)

np.testing.assert_allclose(
    factors.risk_multiplier,
    old_risk["risk_multiplier"],
    rtol=1e-10,
    atol=1e-12,
    equal_nan=True
)

print("Reference factor parity: PASS")


def verify(frame, name):

    print("\nPOPULATION:", name)
    print("Requests:", len(frame))

    new = factors.augment(frame)

    for col in [
        "yield_move",
        "yield_factor_coverage",
        "dc_point",
        "dc_adjustment",
        "dc_used"
    ]:

        np.testing.assert_allclose(
            new[col],
            frame[col],
            rtol=1e-7,
            atol=1e-7,
            equal_nan=True
        )

        print(col, "parity: PASS")

    point, hybrid_used = predict_gated(
        new, model
    )

    expected = np.where(
        frame["days_since_trade"] >= 4,
        frame["FinancialHybrid_point"],
        frame["dc_point"]
    )

    np.testing.assert_allclose(
        point,
        expected,
        rtol=1e-7,
        atol=1e-7
    )

    max_difference = np.max(
        np.abs(point - expected)
    )

    print("GatedHybrid parity: PASS")
    print("Maximum point difference:", max_difference)
    print("Hybrid activated:", hybrid_used.sum())

    scale, market, instrument, available = (
        factors.uncertainty_scale(new)
    )

    assert np.isfinite(scale).all()
    assert (scale > 0).all()

    print("Risk feature availability:", available.mean())

    return point, scale


# 1. Reproduce calibration quantile.

cal = pd.read_parquet(
    HYBRID / "calibration_features.parquet"
)

assert len(cal) == 40704

cal_point, cal_scale = verify(
    cal, "Calibration"
)

cal_actual = cal["actual_price"].to_numpy(
    dtype=float
)

q = conformal_quantile(
    np.abs(cal_actual - cal_point) / cal_scale,
    alpha=0.1
)

expected_q = config["quantiles"][
    "GatedHybrid"
]["InstrumentRisk"]

np.testing.assert_allclose(
    q, expected_q,
    rtol=1e-7,
    atol=1e-7
)

print("\nCalibration quantile parity: PASS")
print("Expected quantile:", expected_q)
print("Reconstructed quantile:", q)

# 2. Reproduce research results.

research = pd.read_parquet(
    HYBRID / "research_features.parquet"
)

research = research.loc[
    research["common_served"]
].reset_index(drop=True)

assert len(research) == 644542

point, scale = verify(
    research, "Recent research"
)

actual = research["actual_price"].to_numpy(
    dtype=float
)

# Use the frozen calibrated value.

lower = np.maximum(
    point - expected_q * scale, 0
)

upper = point + expected_q * scale

gaps = research["days_since_trade"].to_numpy()

years = research["valuation_date"].dt.year.to_numpy()

groups = {
    "Overall": np.ones(len(point), dtype=bool),
    ">= 7 days": gaps >= 7,
    ">= 14 days": gaps >= 14,
    ">= 30 days": gaps >= 30,
    ">= 60 days": gaps >= 60,
    ">= 90 days": gaps >= 90
}

for year in [2022, 2023, 2024, 2025]:
    groups[str(year)] = years == year

expected_metrics = pd.read_csv(
    RISK / "metrics.csv"
)

expected_metrics = expected_metrics[
    (expected_metrics["model"] == "GatedHybrid")
    & (expected_metrics["method"] == "InstrumentRisk")
].set_index("group")

rows = []

for name, mask in groups.items():

    error = actual[mask] - point[mask]

    m = interval_metrics(
        actual[mask],
        lower[mask],
        upper[mask],
        alpha=0.1
    )

    result = {
        "group": name,
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(np.mean(error**2)),
        "coverage_pct": 100 * m["coverage"],
        "mean_width": m["mean_width"],
        "winkler_score": m["winkler_score"]
    }

    for metric in [
        "MAE",
        "RMSE",
        "coverage_pct",
        "mean_width",
        "winkler_score"
    ]:

        np.testing.assert_allclose(
            result[metric],
            expected_metrics.loc[name, metric],
            rtol=1e-6,
            atol=1e-6
        )

    rows.append(result)

print("\nRECONSTRUCTED RESEARCH METRICS")
print("=" * 90)

print(
    pd.DataFrame(rows)
    .round(5)
    .to_string(index=False)
)

print("\nFINANCIAL MODULE PARITY: PASS")
print("Calibration requests:", len(cal))
print("Research requests:", len(research))
print("Reserved holdout not accessed.")
print(
    "Elapsed seconds:",
    round(time.perf_counter() - START, 3)
)
