import hashlib
import json
import subprocess
import time

from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from bondiq.inference import ValuationEngine
from bondiq.models import MODEL_NAMES
from bondiq.evaluation import interval_metrics

START = time.perf_counter()

PROJECT = Path.home() / "Desktop" / "BondIQ"

FROZEN_COMMIT = (
    "a99ca1bd039e182af055ad97c83d5ff9e95077e2"
)

EXPECTED_ARTIFACT = (
    "65d20783df5812f670aa1a136ba73478c2"
    "b41b7224693a2d79c030192706e42e"
)

EXPECTED_RESEARCH = (
    "b1e6c8ef0be51338d5dc3d3a81713a0c9"
    "b372e29f38fc1ca05ccca72d05cb287"
)

REFERENCE = PROJECT / "data/bond_sample.parquet"
ARTIFACT = PROJECT / "artifacts/bondiq.joblib"

RESEARCH = Path(
    "datasets/v2/recent_research.parquet"
)

OUTPUT = Path("results/frozen_generalization")

CHUNK_SIZE = 50000

if OUTPUT.exists():
    raise FileExistsError(
        "Results already exist. Do not overwrite."
    )


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(8 * 1024**2), b""
        ):
            digest.update(block)

    return digest.hexdigest()


# ==========================================
# 1. VERIFY FROZEN IMPLEMENTATION
# ==========================================

commit = subprocess.check_output(
    ["git", "-C", str(PROJECT), "rev-parse", "HEAD"],
    text=True
).strip()

assert commit == FROZEN_COMMIT

subprocess.run(
    [
        "git", "-C", str(PROJECT),
        "diff", "--exit-code", FROZEN_COMMIT,
        "--", "src/", "artifacts/", "tests/"
    ],
    check=True
)

assert sha256(ARTIFACT) == EXPECTED_ARTIFACT
assert sha256(RESEARCH) == EXPECTED_RESEARCH

bundle = joblib.load(ARTIFACT)

assert sha256(REFERENCE) == bundle["data_sha256"]
assert bundle["default_model"] == "MarketPersistence"
assert bundle["alpha"] == 0.1

print("Frozen implementation verified.")
print("Artifact fingerprint verified.")
print("Research dataset fingerprint verified.")

# ==========================================
# 2. LOAD RESEARCH POPULATION
# ==========================================

reference = pd.read_parquet(REFERENCE)

research = pd.read_parquet(RESEARCH)

research = research.sort_values(
    ["cusip_id", "trd_exctn_dt"]
).reset_index(drop=True)

assert len(research) == 1308121
assert research["cusip_id"].nunique() == 2000

assert not research.duplicated(
    ["cusip_id", "trd_exctn_dt"]
).any()

reference_ids = set(reference["cusip_id"])
research_ids = set(research["cusip_id"])

manifest = json.loads(
    Path("datasets/partition_manifest.json").read_text()
)

assert research_ids == set(
    manifest["partitions"]["recent_research"]
)

reserved_ids = set(
    manifest["partitions"]["reserved_holdout"]
)

assert not reference_ids.intersection(research_ids)
assert not reference_ids.intersection(reserved_ids)
assert not research_ids.intersection(reserved_ids)

previous = research.groupby(
    "cusip_id"
)["trd_exctn_dt"].shift(1)

mask = (
    (
        research["trd_exctn_dt"]
        >= bundle["calibration_end"]
    )
    & previous.notna()
)

targets = research.loc[mask].reset_index(drop=True)

expected_previous = (
    previous.loc[mask].reset_index(drop=True)
)

requests = targets[
    ["cusip_id", "trd_exctn_dt"]
].rename(
    columns={"trd_exctn_dt": "valuation_date"}
)

actual = targets["pr"].to_numpy(dtype=float)

gaps = (
    requests["valuation_date"]
    - expected_previous
).dt.days.to_numpy(dtype=float)

assert len(requests) == 644667
assert np.all(gaps > 0)

print("\nEVALUATION POPULATION")
print("=" * 65)
print("Historical observations:", len(research))
print("Target bonds:", len(research_ids))
print("Reference bonds:", len(reference_ids))
print("Evaluation requests:", len(requests))
print("Reference overlap:", 0)
print("Reserved holdout overlap:", 0)

# ==========================================
# 3. INITIALIZE FROZEN ENGINE
# ==========================================

start = time.perf_counter()

engine = ValuationEngine(
    observations=research,
    reference=reference,
    bundle=bundle
)

init_seconds = time.perf_counter() - start

print(
    "\nEngine initialization seconds:",
    round(init_seconds, 4)
)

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

years = requests["valuation_date"].dt.year.to_numpy()

for year in [2022, 2023, 2024, 2025]:
    groups[str(year)] = years == year

# ==========================================
# 4. EXECUTE ALL FROZEN ESTIMATORS
# ==========================================

outputs = {}
status_summary = {}
timings = {}

n = len(requests)

prediction_table = requests.copy()

prediction_table["previous_date"] = expected_previous
prediction_table["actual_price"] = actual
prediction_table["days_since_trade"] = gaps

for model in MODEL_NAMES:

    print("\nMODEL:", model, flush=True)

    point = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    upper = np.full(n, np.nan)

    served = np.zeros(n, dtype=bool)

    status_counts = Counter()
    warnings = Counter()

    model_start = time.perf_counter()

    for left in range(0, n, CHUNK_SIZE):

        right = min(left + CHUNK_SIZE, n)

        batch = requests.iloc[left:right]

        output = engine.value(
            batch,
            model_name=model
        )

        np.testing.assert_array_equal(
            output["cusip_id"].to_numpy(),
            batch["cusip_id"].to_numpy()
        )

        np.testing.assert_array_equal(
            output["valuation_date"].to_numpy(),
            batch["valuation_date"].to_numpy()
        )

        np.testing.assert_array_equal(
            output["previous_date"].to_numpy(),
            expected_previous.iloc[left:right].to_numpy()
        )

        np.testing.assert_array_equal(
            output["days_since_trade"].to_numpy(),
            gaps[left:right]
        )

        point[left:right] = output[
            "estimated_price"
        ].to_numpy(dtype=float)

        lower[left:right] = output[
            "lower_bound"
        ].to_numpy(dtype=float)

        upper[left:right] = output[
            "upper_bound"
        ].to_numpy(dtype=float)

        served[left:right] = (
            output["status"] != "ABSTAIN"
        ).to_numpy()

        status_counts.update(output["status"])

        warnings.update(
            flag
            for flags in output["warnings"]
            for flag in flags
        )

        print(
            f"  Processed {right:,}/{n:,}",
            flush=True
        )

        del output

    assert np.isfinite(point[served]).all()
    assert np.isfinite(lower[served]).all()
    assert np.isfinite(upper[served]).all()

    assert (lower[served] >= 0).all()
    assert (lower[served] <= point[served]).all()
    assert (point[served] <= upper[served]).all()

    assert np.isnan(point[~served]).all()
    assert np.isnan(lower[~served]).all()
    assert np.isnan(upper[~served]).all()

    timings[model] = (
        time.perf_counter() - model_start
    )

    outputs[model] = {
        "point": point,
        "lower": lower,
        "upper": upper,
        "served": served
    }

    prediction_table[f"{model}_point"] = point
    prediction_table[f"{model}_lower"] = lower
    prediction_table[f"{model}_upper"] = upper
    prediction_table[f"{model}_served"] = served

    status_summary[model] = {
        "status_counts": dict(status_counts),
        "warning_counts": dict(warnings)
    }

    print("Status counts:", dict(status_counts))
    print("Warning counts:", dict(warnings))
    print("Seconds:", round(timings[model], 3))

# ==========================================
# 5. COMPUTE PERFORMANCE METRICS
# ==========================================

rows = []

common_served = np.logical_and.reduce(
    [outputs[m]["served"] for m in MODEL_NAMES]
)


def evaluate(
    model, population, calibration,
    group_name, group, accepted,
    point, lower, upper
):

    valid = group & accepted

    if not valid.any():
        return

    error = actual[valid] - point[valid]

    metrics = interval_metrics(
        actual[valid],
        lower[valid],
        upper[valid],
        alpha=bundle["alpha"]
    )

    rows.append({
        "model": model,
        "population": population,
        "calibration": calibration,
        "group": group_name,
        "requests": int(group.sum()),
        "evaluated": int(valid.sum()),
        "excluded": int((group & ~accepted).sum()),
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "coverage_pct": 100 * metrics["coverage"],
        "mean_width": metrics["mean_width"],
        "winkler_score": metrics["winkler_score"],
        "covered_request_pct": (
            100 * metrics["coverage"]
            * valid.sum() / group.sum()
        )
    })


for model, result in outputs.items():

    point = result["point"]
    served = result["served"]

    global_q = bundle["global_quantiles"][model]

    global_lower = np.maximum(
        point - global_q, 0
    )

    global_upper = point + global_q

    for group_name, group in groups.items():

        for population, accepted in [
            ("Served", served),
            ("CommonServed", common_served)
        ]:

            evaluate(
                model, population, "SqrtGap",
                group_name, group, accepted,
                point,
                result["lower"],
                result["upper"]
            )

            evaluate(
                model, population, "Global",
                group_name, group, accepted,
                point,
                global_lower,
                global_upper
            )

metrics = pd.DataFrame(rows)

# ==========================================
# 6. PAIRED COMPARISON
# ==========================================

comparison = []

baseline = outputs["Persistence"]

for model in MODEL_NAMES:

    result = outputs[model]

    paired = (
        baseline["served"]
        & result["served"]
    )

    for name, group in groups.items():

        valid = paired & group

        if not valid.any():
            continue

        baseline_mae = np.abs(
            actual[valid]
            - baseline["point"][valid]
        ).mean()

        model_mae = np.abs(
            actual[valid]
            - result["point"][valid]
        ).mean()

        improvement = (
            100 * (1 - model_mae / baseline_mae)
            if baseline_mae > 0
            else np.nan
        )

        comparison.append({
            "model": model,
            "group": name,
            "paired_n": int(valid.sum()),
            "baseline_mae": baseline_mae,
            "model_mae": model_mae,
            "MAE_improvement_pct": improvement
        })

comparison = pd.DataFrame(comparison)

# ==========================================
# 7. REPORT RESULTS
# ==========================================

columns = [
    "model", "group", "evaluated",
    "MAE", "RMSE", "coverage_pct",
    "mean_width", "winkler_score"
]

primary = metrics[
    (metrics["population"] == "CommonServed")
    & (metrics["calibration"] == "SqrtGap")
]

print("\nOVERALL MATCHED COMPARISON")
print("=" * 100)

print(
    primary[
        primary["group"] == "Overall"
    ][columns].round(5).to_string(index=False)
)

print("\nLONG-GAP MATCHED COMPARISON")
print("=" * 100)

long_groups = [
    ">= 7 days",
    ">= 14 days",
    ">= 30 days",
    ">= 60 days",
    ">= 90 days"
]

print(
    primary[
        primary["group"].isin(long_groups)
    ][columns].round(5).to_string(index=False)
)

print("\nDEFAULT MODEL VS PERSISTENCE")
print("=" * 100)

print(
    comparison[
        comparison["model"] == "MarketPersistence"
    ].round(5).to_string(index=False)
)

print("\nDEFAULT: GLOBAL VS ADAPTIVE")
print("=" * 100)

default_metrics = metrics[
    (metrics["model"] == "MarketPersistence")
    & (metrics["population"] == "Served")
]

print(
    default_metrics[
        [
            "group", "calibration", "evaluated",
            "coverage_pct", "mean_width",
            "winkler_score", "covered_request_pct"
        ]
    ].round(5).to_string(index=False)
)

# ==========================================
# 8. SAVE REPRODUCIBLE RESULTS
# ==========================================

assert sha256(ARTIFACT) == EXPECTED_ARTIFACT

OUTPUT.mkdir(parents=True, exist_ok=False)

metrics.to_csv(
    OUTPUT / "metrics.csv",
    index=False
)

comparison.to_csv(
    OUTPUT / "paired_comparison.csv",
    index=False
)

prediction_table.to_parquet(
    OUTPUT / "predictions.parquet",
    index=False,
    compression="snappy"
)

(OUTPUT / "status_counts.json").write_text(
    json.dumps(status_summary, indent=2)
)

metadata = {
    "frozen_commit": commit,
    "artifact_sha256": EXPECTED_ARTIFACT,
    "research_sha256": EXPECTED_RESEARCH,
    "evaluation_rows": n,
    "evaluation_bonds": len(research_ids),
    "reference_bonds": len(reference_ids),
    "common_served": int(common_served.sum()),
    "chunk_size": CHUNK_SIZE,
    "initialization_seconds": init_seconds,
    "model_execution_seconds": timings,
    "training_performed": False,
    "recalibration_performed": False,
    "reserved_holdout_evaluated": False,
    "elapsed_seconds": time.perf_counter() - START
}

(OUTPUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nGENERALIZATION EXPERIMENT COMPLETED")
print("=" * 65)
print("Total model-request evaluations:", n * len(MODEL_NAMES))
print("Common served requests:", common_served.sum())
print("Frozen artifact unchanged: True")
print("No retraining performed.")
print("No recalibration performed.")
print("Reserved holdout not evaluated.")
print("Elapsed seconds:", round(time.perf_counter() - START, 2))
print("Results:", OUTPUT)
