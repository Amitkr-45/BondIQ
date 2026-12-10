"""Final evaluation of the frozen BondIQ implementation."""

import argparse
import hashlib
import json
import subprocess

from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from bondiq.inference import ValuationEngine
from bondiq.models import MODEL_NAMES, predict_prices
from bondiq.calibration import normalized_intervals
from bondiq.evaluation import interval_metrics


DATA_PATH = Path("data/bond_sample.parquet")
ARTIFACT_PATH = Path("artifacts/bondiq.joblib")
OUTPUT = Path("results/holdout_evaluation")

EXPECTED_HOLDOUT_SHA256 = (
    "417264cdfa5ee341f829b0b951c49dbc5"
    "c453f62f658ac81f5f22343eced5dbc"
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--holdout",
    required=True
)

args = parser.parse_args()

holdout_path = Path(args.holdout)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ==========================================
# 1. VERIFY FROZEN IMPLEMENTATION
# ==========================================

commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"],
    text=True
).strip()

changes = subprocess.check_output(
    [
        "git", "status", "--porcelain",
        "--untracked-files=no"
    ],
    text=True
).strip()

if changes:
    raise RuntimeError(
        "Tracked files have changed since freeze"
    )

if OUTPUT.exists():
    raise RuntimeError(
        "Holdout evaluation directory already exists. "
        "Do not overwrite final evaluation results."
    )

bundle = joblib.load(ARTIFACT_PATH)

assert bundle["default_model"] == (
    "MarketPersistence"
)

assert bundle["alpha"] == 0.1

assert sha256(DATA_PATH) == (
    bundle["data_sha256"]
)

artifact_hash = sha256(ARTIFACT_PATH)

print("Frozen Git commit:", commit)
print("Artifact SHA256:", artifact_hash)

# ==========================================
# 2. VERIFY RESERVED DATASET
# ==========================================

holdout_hash = sha256(holdout_path)

assert holdout_hash == (
    EXPECTED_HOLDOUT_SHA256
), "Reserved holdout fingerprint mismatch"

reference = pd.read_parquet(DATA_PATH)

holdout = pd.read_parquet(
    holdout_path
)

assert len(holdout) == 126151

assert holdout["cusip_id"].nunique() == 300

overlap = (
    set(reference["cusip_id"])
    & set(holdout["cusip_id"])
)

assert len(overlap) == 0

holdout["trd_exctn_dt"] = pd.to_datetime(
    holdout["trd_exctn_dt"]
)

holdout = holdout.sort_values(
    ["cusip_id", "trd_exctn_dt"]
).reset_index(drop=True)

assert not holdout.duplicated(
    ["cusip_id", "trd_exctn_dt"]
).any()

previous = holdout.groupby(
    "cusip_id"
)["trd_exctn_dt"].shift(1)

mask = (
    (
        holdout["trd_exctn_dt"]
        >= bundle["calibration_end"]
    )
    & previous.notna()
)

targets = holdout.loc[mask].copy()

assert len(targets) == 32638
assert targets["cusip_id"].nunique() == 74

print("\nHOLDOUT DATASET")
print("=" * 70)

print("Historical rows:", len(holdout))
print("Reserved bonds:", holdout["cusip_id"].nunique())
print("Evaluation rows:", len(targets))
print("Evaluation bonds:", targets["cusip_id"].nunique())
print("Development/holdout bond overlap:", len(overlap))

# Prevent accidental overwriting or silent reruns.
OUTPUT.mkdir(parents=True, exist_ok=False)

metadata = {
    "frozen_commit": commit,
    "artifact_sha256": artifact_hash,
    "development_sha256": sha256(DATA_PATH),
    "holdout_sha256": holdout_hash,
    "evaluation_rows": len(targets),
    "evaluation_bonds": targets["cusip_id"].nunique(),
    "default_model": bundle["default_model"],
    "alpha": bundle["alpha"],
    "quantiles": bundle["quantiles"]
}

(OUTPUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

# ==========================================
# 3. BUILD ENGINE WITHOUT REFITTING
# ==========================================

engine = ValuationEngine(
    observations=holdout,
    reference=reference,
    bundle=bundle
)

requests = targets[
    ["cusip_id", "trd_exctn_dt"]
].rename(columns={
    "trd_exctn_dt": "valuation_date"
}).reset_index(drop=True)

actual = targets["pr"].to_numpy(dtype=float)

features = engine.store.features(requests)

assert features["has_history"].all()

assert (
    features["previous_date"]
    < features["valuation_date"]
).all()

gaps = features[
    "days_since_trade"
].to_numpy(dtype=float)

np.testing.assert_array_equal(
    features["previous_date"].to_numpy(),
    previous.loc[mask].to_numpy()
)

scales = np.sqrt(gaps)

groups = {
    "Overall": np.ones(len(gaps), dtype=bool),
    "1-3 days": gaps <= 3,
    "4-7 days": (gaps >= 4) & (gaps <= 7),
    "8-14 days": (gaps >= 8) & (gaps <= 14),
    "15-30 days": (gaps >= 15) & (gaps <= 30),
    "31+ days": gaps >= 31
}

for gap in [7, 14, 30, 60, 90]:
    groups[f">= {gap} days"] = gaps >= gap

print("\nHOLDOUT STALENESS DISTRIBUTION")

for name, group in groups.items():
    print(name, ":", int(group.sum()))

# ==========================================
# 4. EVALUATE FROZEN POINT ESTIMATORS
# ==========================================

results = []
prediction_frames = []
status_rows = []
model_outputs = {}


def evaluate(
    name, population, method,
    group_name, group, accepted,
    predicted, lower, upper
):

    valid = group & accepted

    row = {
        "model": name,
        "population": population,
        "calibration": method,
        "group": group_name,
        "requests": int(group.sum()),
        "evaluated": int(valid.sum()),
        "excluded": int((group & ~accepted).sum())
    }

    if group.any():
        row["evaluated_pct"] = (
            100 * valid.sum() / group.sum()
        )

    if valid.any():

        errors = actual[valid] - predicted[valid]

        row["MAE"] = float(
            np.abs(errors).mean()
        )

        row["RMSE"] = float(
            np.sqrt(np.mean(errors ** 2))
        )

        metrics = interval_metrics(
            actual[valid],
            lower[valid],
            upper[valid],
            alpha=bundle["alpha"]
        )

        row.update(metrics)

        row["coverage_pct"] = (
            100 * metrics["coverage"]
        )

        # Fraction of all requests that both receive
        # an interval and have the target covered.
        row["covered_request_pct"] = (
            100 * metrics["coverage"]
            * valid.sum() / group.sum()
        )

    results.append(row)


for name in MODEL_NAMES:

    print("\nMODEL:", name)
    print("=" * 70)

    raw = predict_prices(
        features, bundle, name
    )

    raw = np.asarray(raw, dtype=float)

    assert np.isfinite(raw).all()

    q = bundle["quantiles"][name]

    raw_lo, raw_hi = normalized_intervals(
        raw, scales, q
    )

    raw_global_q = bundle[
        "global_quantiles"
    ][name]

    output = engine.value(
        requests,
        model_name=name
    )

    served = (
        output["status"] != "ABSTAIN"
    ).to_numpy()

    predicted = output[
        "estimated_price"
    ].to_numpy()

    lower = output[
        "lower_bound"
    ].to_numpy()

    upper = output[
        "upper_bound"
    ].to_numpy()

    assert np.isnan(predicted[~served]).all()

    np.testing.assert_allclose(
        predicted[served],
        raw[served],
        rtol=1e-6,
        atol=1e-6
    )

    assert (lower[served] >= 0).all()

    assert (
        lower[served] <= predicted[served]
    ).all()

    assert (
        predicted[served] <= upper[served]
    ).all()

    status_counts = output[
        "status"
    ].value_counts().to_dict()

    warning_counts = Counter(
        flag
        for flags in output["warnings"]
        for flag in flags
    )

    print("Status counts:", status_counts)
    print("Warning frequencies:", dict(warning_counts))

    status_rows.append({
        "model": name,
        "status_counts": status_counts,
        "warning_counts": dict(warning_counts)
    })

    model_outputs[name] = (
        served, predicted, lower, upper
    )

    frame = output.copy()
    frame["actual_price"] = actual
    frame["raw_prediction"] = raw

    prediction_frames.append(frame)

    all_rows = np.ones(
        len(actual), dtype=bool
    )

    methods = [
        (
            "Raw", "SqrtGap", all_rows,
            raw, raw_lo, raw_hi
        ),
        (
            "Raw", "Global", all_rows,
            raw,
            raw - raw_global_q,
            raw + raw_global_q
        ),
        (
            "Served", "SqrtGap", served,
            predicted, lower, upper
        ),
        (
            "Served", "Global", served,
            predicted,
            np.maximum(
                predicted - raw_global_q, 0
            ),
            predicted + raw_global_q
        )
    ]

    for group_name, group in groups.items():

        for (
            population, method, accepted,
            pred, lo, hi
        ) in methods:

            evaluate(
                name, population, method,
                group_name, group, accepted,
                pred, lo, hi
            )

# ==========================================
# 5. PAIRED MODEL COMPARISON
# ==========================================

base_served, base_pred, _, _ = (
    model_outputs["Persistence"]
)

default_served, default_pred, _, _ = (
    model_outputs["MarketPersistence"]
)

paired = base_served & default_served

comparison = []

for name, group in groups.items():

    valid = group & paired

    if not valid.any():
        continue

    baseline_mae = np.mean(
        np.abs(
            actual[valid] - base_pred[valid]
        )
    )

    default_mae = np.mean(
        np.abs(
            actual[valid] - default_pred[valid]
        )
    )

    improvement = (
        100 * (
            baseline_mae - default_mae
        ) / baseline_mae
        if baseline_mae > 0
        else np.nan
    )

    comparison.append({
        "group": name,
        "paired_n": int(valid.sum()),
        "baseline_mae": baseline_mae,
        "default_mae": default_mae,
        "MAE_improvement_pct": improvement
    })

comparison = pd.DataFrame(comparison)
results = pd.DataFrame(results)

# ==========================================
# 6. REPORT RESULTS
# ==========================================

primary = results[
    (results["population"] == "Served")
    & (results["calibration"] == "SqrtGap")
]

columns = [
    "group", "model", "requests",
    "evaluated", "excluded",
    "MAE", "RMSE", "coverage_pct",
    "mean_width", "winkler_score"
]

print("\nFINAL HOLDOUT RESULTS")
print("=" * 100)

print(
    primary[columns]
    .round(5)
    .to_string(index=False)
)

print("\nPAIRED DEFAULT VS PERSISTENCE")
print("=" * 100)

print(
    comparison.round(5)
    .to_string(index=False)
)

default_intervals = results[
    (results["model"] == "MarketPersistence")
    & (results["population"] == "Served")
]

print("\nDEFAULT MODEL: GLOBAL VS ADAPTIVE")
print("=" * 100)

print(
    default_intervals[
        [
            "group", "calibration",
            "evaluated", "coverage_pct",
            "mean_width", "winkler_score",
            "covered_request_pct"
        ]
    ].round(5).to_string(index=False)
)

print("\nRAW OVERALL COMPARISON")
print("=" * 100)

print(
    results[
        (results["population"] == "Raw")
        & (results["calibration"] == "SqrtGap")
        & (results["group"] == "Overall")
    ][columns].round(5).to_string(index=False)
)

# ==========================================
# 7. SAVE ALL FINAL RESULTS
# ==========================================

results.to_csv(
    OUTPUT / "metrics.csv",
    index=False
)

comparison.to_csv(
    OUTPUT / "paired_comparison.csv",
    index=False
)

pd.concat(
    prediction_frames,
    ignore_index=True
).to_json(
    OUTPUT / "predictions.json",
    orient="records",
    date_format="iso"
)

(OUTPUT / "status_counts.json").write_text(
    json.dumps(status_rows, indent=2)
)

assert sha256(ARTIFACT_PATH) == artifact_hash

print("\nHOLDOUT EVALUATION COMPLETED")
print("=" * 70)

print("Frozen commit:", commit)
print("Model artifact unchanged: True")
print("No training or recalibration performed.")
print("Results directory:", OUTPUT)
