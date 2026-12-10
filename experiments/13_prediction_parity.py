"""Verify experimental and deployed prediction parity."""

import runpy
import hashlib
import json

from pathlib import Path
from collections import Counter

import joblib
import numpy as np
import pandas as pd

from bondiq.inference import ValuationEngine

from bondiq.models import (
    MODEL_NAMES,
    predict_prices
)

from bondiq.calibration import (
    fit_normalized_calibrator
)

from bondiq.evaluation import interval_metrics


print("Reproducing experimental predictions...")

state = runpy.run_path(
    "experiments/09_market_valuation.py"
)

test = state["test"]
calibration = state["calibration"]

expected_predictions = state["predictions"]

data_path = Path(
    "data/bond_sample.parquet"
)

data = pd.read_parquet(data_path)

bundle = joblib.load(
    "artifacts/bondiq.joblib"
)

# ==========================================
# 1. VERIFY ARTIFACT METADATA
# ==========================================

digest = hashlib.sha256(
    data_path.read_bytes()
).hexdigest()

assert digest == bundle["data_sha256"]

assert bundle["training_rows"] == len(
    state["train"]
)

assert bundle["calibration_rows"] == len(
    calibration
)

assert bundle["default_model"] == (
    "MarketPersistence"
)

print("\nARTIFACT METADATA VERIFIED")
print("=" * 65)

print("Training rows:", bundle["training_rows"])
print("Calibration rows:", bundle["calibration_rows"])
print("Dataset SHA256:", digest)

# ==========================================
# 2. BUILD PRODUCTION ENGINE
# ==========================================

engine = ValuationEngine(
    observations=data,
    bundle=bundle,
    reference=data
)

requests = pd.DataFrame({
    "cusip_id": test["cusip_id"].to_numpy(),
    "valuation_date": test[
        "trd_exctn_dt"
    ].to_numpy()
})

features = engine.store.features(requests)

assert features["has_history"].all()

actual = test["pr"].to_numpy(
    dtype=float
)

gaps = test[
    "days_since_trade"
].to_numpy(dtype=float)

actual_cal = calibration[
    "pr"
].to_numpy(dtype=float)

cal_scale = np.sqrt(
    calibration[
        "days_since_trade"
    ].to_numpy(dtype=float)
)

cal_predictions = {
    "Persistence":
        calibration["lag_pr"].to_numpy(),

    "HistoricalBoost":
        state["state"]["boost_cal"],

    "MarketPersistence":
        calibration["lag_pr"].to_numpy()
        + calibration[
            "market_price_change"
        ].to_numpy(),

    "MarketBoost":
        state["market_cal"]
}

results = []

# ==========================================
# 3. VERIFY EVERY MODEL
# ==========================================

for name in MODEL_NAMES:

    print("\nMODEL:", name)
    print("=" * 65)

    expected = np.asarray(
        expected_predictions[name],
        dtype=float
    )

    # Raw prediction parity, before reliability rules.
    reconstructed = predict_prices(
        features,
        bundle,
        name
    )

    np.testing.assert_allclose(
        reconstructed,
        expected,
        rtol=1e-6,
        atol=1e-6
    )

    max_difference = float(
        np.max(
            np.abs(reconstructed - expected)
        )
    )

    print("Raw prediction parity: PASS")
    print("Maximum difference:", max_difference)

    # Independently reproduce calibration quantile.
    residuals = np.abs(
        actual_cal
        - cal_predictions[name]
    )

    expected_q = fit_normalized_calibrator(
        residuals,
        cal_scale,
        alpha=bundle["alpha"]
    )

    q = bundle["quantiles"][name]

    np.testing.assert_allclose(
        q,
        expected_q,
        rtol=1e-6,
        atol=1e-8
    )

    print("Calibration parity: PASS")
    print("Conformal quantile:", q)

    # Evaluate the production inference engine.
    output = engine.value(
        requests,
        model_name=name
    )

    served = (
        output["status"] != "ABSTAIN"
    ).to_numpy()

    assert served.any()

    predicted = output[
        "estimated_price"
    ].to_numpy()

    lower = output[
        "lower_bound"
    ].to_numpy()

    upper = output[
        "upper_bound"
    ].to_numpy()

    np.testing.assert_allclose(
        predicted[served],
        expected[served],
        rtol=1e-6,
        atol=1e-6
    )

    expected_lower = np.maximum(
        expected - q * np.sqrt(gaps),
        0
    )

    expected_upper = (
        expected + q * np.sqrt(gaps)
    )

    np.testing.assert_allclose(
        lower[served],
        expected_lower[served],
        rtol=1e-6,
        atol=1e-6
    )

    np.testing.assert_allclose(
        upper[served],
        expected_upper[served],
        rtol=1e-6,
        atol=1e-6
    )

    assert np.isnan(predicted[~served]).all()
    assert np.isnan(lower[~served]).all()
    assert np.isnan(upper[~served]).all()

    print("Served prediction parity: PASS")
    print("Interval parity: PASS")

    counts = output[
        "status"
    ].value_counts().to_dict()

    reasons = Counter(
        flag
        for flags in output["warnings"]
        for flag in flags
    )

    print("Status counts:", counts)
    print("Warning frequencies:", dict(reasons))

    metrics = interval_metrics(
        actual[served],
        lower[served],
        upper[served],
        alpha=bundle["alpha"]
    )

    row = {
        "model": name,
        "requests": len(output),
        "served": int(served.sum()),
        "abstained": int((~served).sum()),
        "abstention_pct": float(
            100 * (~served).mean()
        ),
        "max_prediction_difference":
            max_difference,
        "served_mae": float(
            np.mean(
                np.abs(
                    actual[served]
                    - predicted[served]
                )
            )
        ),
        **metrics
    }

    results.append(row)

    print(
        "Served coverage:",
        round(
            100 * metrics["coverage"], 4
        )
    )

    print(
        "Served Winkler score:",
        metrics["winkler_score"]
    )

# ==========================================
# 4. SAVE VALIDATION RESULTS
# ==========================================

results = pd.DataFrame(results)

results.to_csv(
    "results/prediction_parity.csv",
    index=False
)

print("\nPREDICTION PARITY SUMMARY")
print("=" * 65)

print(
    results.round(6).to_string(index=False)
)

print(
    "\nTotal raw predictions verified:",
    len(test) * len(MODEL_NAMES)
)

print("All four estimators passed.")
print("Reserved holdout was not accessed.")
