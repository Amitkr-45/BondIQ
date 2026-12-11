import hashlib
import time
from pathlib import Path
from collections import Counter

import joblib
import numpy as np
import pandas as pd

from bondiq.inference_v2 import ValuationEngineV2
from bondiq.evaluation import interval_metrics

START = time.perf_counter()

PROJECT = Path.home() / "Desktop/BondIQ"

reference_path = PROJECT / "data/bond_sample.parquet"

artifact_path = PROJECT / "artifacts/bondiq_v2.joblib"

bundle = joblib.load(artifact_path)

assert hashlib.sha256(
    reference_path.read_bytes()
).hexdigest() == bundle["reference_sha256"]

reference = pd.read_parquet(reference_path)

research = pd.read_parquet(
    "datasets/v2/recent_research.parquet"
)

expected = pd.read_parquet(
    "results/financial_hybrid/research_features.parquet"
)

assert len(expected) == 644667

requests = expected[
    ["cusip_id", "valuation_date"]
]

expected_served = expected[
    "common_served"
].to_numpy(dtype=bool)

expected_point = np.where(
    expected["days_since_trade"] >= 4,
    expected["FinancialHybrid_point"],
    expected["dc_point"]
)

actual = expected["actual_price"].to_numpy(
    dtype=float
)

start = time.perf_counter()

engine = ValuationEngineV2(
    observations=research,
    reference=reference,
    bundle=bundle
)

print(
    "V2 initialization seconds:",
    round(time.perf_counter() - start, 4)
)

n = len(requests)

point = np.full(n, np.nan)
lower = np.full(n, np.nan)
upper = np.full(n, np.nan)

served = np.zeros(n, dtype=bool)

hybrid = np.zeros(n, dtype=bool)

statuses = Counter()
warnings = Counter()
methods = Counter()

CHUNK = 50000

start = time.perf_counter()

for left in range(0, n, CHUNK):

    right = min(left + CHUNK, n)

    batch = requests.iloc[left:right]

    result = engine.value(batch)

    np.testing.assert_array_equal(
        result["cusip_id"].to_numpy(),
        batch["cusip_id"].to_numpy()
    )

    np.testing.assert_array_equal(
        result["valuation_date"].to_numpy(),
        batch["valuation_date"].to_numpy()
    )

    np.testing.assert_array_equal(
        result["previous_date"].to_numpy(),
        expected["previous_date"]
        .iloc[left:right].to_numpy()
    )

    np.testing.assert_array_equal(
        result["days_since_trade"].to_numpy(),
        expected["days_since_trade"]
        .iloc[left:right].to_numpy()
    )

    point[left:right] = result["estimated_price"]

    lower[left:right] = result["lower_bound"]
    upper[left:right] = result["upper_bound"]

    served[left:right] = (
        result["status"] != "ABSTAIN"
    ).to_numpy()

    hybrid[left:right] = result["hybrid_used"]

    statuses.update(result["status"])

    methods.update(result["valuation_method"])

    warnings.update(
        flag
        for flags in result["warnings"]
        for flag in flags
    )

    print(f"Processed {right:,}/{n:,}", flush=True)

elapsed = time.perf_counter() - start

# Verify abstention and point prediction parity.

np.testing.assert_array_equal(
    served, expected_served
)

np.testing.assert_allclose(
    point[served],
    expected_point[served],
    rtol=1e-7,
    atol=1e-7
)

assert np.isnan(point[~served]).all()
assert np.isnan(lower[~served]).all()
assert np.isnan(upper[~served]).all()

assert hybrid.sum() == 89037

print("\nEND-TO-END PARITY")
print("=" * 65)

print("Request ordering: PASS")
print("Previous observation lookup: PASS")
print("Observation gap calculation: PASS")
print("Abstention parity: PASS")
print("Point prediction parity: PASS")

print(
    "Maximum point difference:",
    np.max(
        np.abs(
            point[served] - expected_point[served]
        )
    )
)

print("\nStatuses:", dict(statuses))
print("Methods:", dict(methods))
print("Warnings:", dict(warnings))

# Compare complete research metrics.

expected_metrics = pd.read_csv(
    "results/risk_calibration/metrics.csv"
)

expected_metrics = expected_metrics[
    (expected_metrics["model"] == "GatedHybrid")
    & (expected_metrics["method"] == "InstrumentRisk")
].set_index("group")

gaps = expected["days_since_trade"].to_numpy()

years = expected["valuation_date"].dt.year.to_numpy()

groups = {
    "Overall": np.ones(n, dtype=bool)
}

for g in [7, 14, 30, 60, 90]:
    groups[f">= {g} days"] = gaps >= g

for year in [2022, 2023, 2024, 2025]:
    groups[str(year)] = years == year

rows = []

for name, group in groups.items():

    mask = group & served

    metrics = interval_metrics(
        actual[mask],
        lower[mask],
        upper[mask],
        alpha=bundle["alpha"]
    )

    error = actual[mask] - point[mask]

    row = {
        "group": name,
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(np.mean(error**2)),
        "coverage_pct": 100 * metrics["coverage"],
        "mean_width": metrics["mean_width"],
        "winkler_score": metrics["winkler_score"]
    }

    for key in [
        "MAE",
        "RMSE",
        "coverage_pct",
        "mean_width",
        "winkler_score"
    ]:

        np.testing.assert_allclose(
            row[key],
            expected_metrics.loc[name, key],
            rtol=1e-6,
            atol=1e-6
        )

    rows.append(row)

print("\nEND-TO-END RESEARCH METRICS")
print("=" * 90)

print(
    pd.DataFrame(rows)
    .round(5)
    .to_string(index=False)
)

print("\nV2 ENGINE PARITY: PASS")

print("Requests:", n)
print("Served:", served.sum())
print("Abstained:", (~served).sum())
print("Hybrid activated:", hybrid.sum())

print("Chunked evaluation seconds:", round(elapsed, 4))

print(
    "Evaluation requests/second:",
    round(n / elapsed, 2)
)

print("Reserved holdout not accessed.")

print(
    "Total experiment seconds:",
    round(time.perf_counter() - START, 4)
)
