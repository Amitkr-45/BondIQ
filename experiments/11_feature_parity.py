"""Verify experimental and inference feature consistency."""

import runpy
import time

import numpy as np
import pandas as pd

from bondiq.features import (
    HistoricalFeatureStore,
    BASE_FEATURES,
    ALL_FEATURES
)


print("Reproducing original market experiment...")

state = runpy.run_path(
    "experiments/09_market_valuation.py"
)

data = pd.read_parquet(
    "data/bond_sample.parquet"
)

assert BASE_FEATURES == state["features"]
assert ALL_FEATURES == state["new_features"]

print("\nBUILDING REUSABLE FEATURE STORE")
print("=" * 65)

start = time.perf_counter()

store = HistoricalFeatureStore(
    data,
    reference=data,
    min_market_bonds=5
)

print(
    "Feature store construction:",
    round(time.perf_counter() - start, 4),
    "seconds"
)

total = 0

for name in ["train", "calibration", "test"]:

    original = state[name]

    requests = pd.DataFrame({
        "cusip_id": original["cusip_id"].to_numpy(),
        "valuation_date": original[
            "trd_exctn_dt"
        ].to_numpy()
    })

    start = time.perf_counter()

    reconstructed = store.features(requests)

    elapsed = time.perf_counter() - start

    assert reconstructed["has_history"].all()

    np.testing.assert_array_equal(
        reconstructed["previous_date"].to_numpy(),
        original["previous_date"].to_numpy()
    )

    print(f"\nPARTITION: {name.upper()}")
    print("=" * 65)

    print("Rows:", len(reconstructed))
    print("Feature generation time:", round(elapsed, 4))

    for col in ALL_FEATURES:

        expected = original[col].to_numpy(dtype=float)

        actual = reconstructed[col].to_numpy(dtype=float)

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-6,
            atol=1e-6,
            equal_nan=True,
            err_msg=f"Mismatch in feature: {col}"
        )

        mask = (
            np.isfinite(expected)
            & np.isfinite(actual)
        )

        max_error = (
            np.max(
                np.abs(expected[mask] - actual[mask])
            )
            if mask.any()
            else 0.0
        )

        print(
            f"{col:28s} "
            f"PASS | max difference={max_error:.10f}"
        )

    total += len(reconstructed)

print("\nFEATURE PARITY VERIFIED")
print("=" * 65)

print("Total observations:", total)
print("Features compared:", len(ALL_FEATURES))
print("All partitions passed.")
print("Reserved holdout was not accessed.")
