"""Frozen, bond-disjoint final evaluation of BondIQ V2."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from collections import Counter

import joblib
import numpy as np
import pandas as pd

from bondiq.inference import ValuationEngine
from bondiq.inference_v2 import ValuationEngineV2
from bondiq.evaluation import interval_metrics


ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--holdout", type=Path, required=True
)

parser.add_argument(
    "--output", type=Path, required=True
)

args = parser.parse_args()

START = time.perf_counter()

OUTPUT = args.output.resolve()

if OUTPUT.exists():
    raise FileExistsError("Final results already exist")

if OUTPUT.is_relative_to(ROOT):
    raise ValueError("Use an external results directory")

SEED = 20261211
BOOTSTRAP_REPEATS = 2000
CHUNK_SIZE = 50000
ALPHA = 0.1


def git(*args):
    return subprocess.check_output(
        ["git", "-C", str(ROOT), *args],
        text=True
    ).strip()


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(8 * 1024**2), b""
        ):
            digest.update(block)

    return digest.hexdigest()


# ==========================================
# 1. ENFORCE THE SCIENTIFIC FREEZE
# ==========================================

commit = git("rev-parse", "HEAD")

frozen_commit = git(
    "rev-parse", "v2-candidate-frozen^{commit}"
)

assert commit == frozen_commit, (
    "HEAD is not the frozen candidate"
)

assert git("status", "--porcelain") == "", (
    "Working tree is not clean"
)

print("Frozen candidate:", commit)

reference_path = ROOT / "data/bond_sample.parquet"

v1_path = ROOT / "artifacts/bondiq.joblib"

v2_path = ROOT / "artifacts/bondiq_v2.joblib"

expected_v1 = (
    "65d20783df5812f670aa1a136ba73478c2"
    "b41b7224693a2d79c030192706e42e"
)

expected_v2 = (
    "0311be4a57f3b32e7abb8f3e21242557c7"
    "027d6390507556aa6006c1a7889d30"
)

expected_reference = (
    "51bc8ae000a8a91748e7cefdb87681b65"
    "cf02943ecd78eda3305d2fc56c62fc6"
)

expected_holdout = (
    "59917c1587ed58f8fbdabb89313705a438"
    "fdf08e853b6cc2597bd1a6fed9f2a4"
)

assert sha256(v1_path) == expected_v1
assert sha256(v2_path) == expected_v2

assert sha256(reference_path) == expected_reference

# ==========================================
# 2. ACCESS THE RESERVED HOLDOUT
# ==========================================

assert sha256(args.holdout) == expected_holdout

print("All input fingerprints verified.")

manifest = json.loads(
    (
        ROOT / "research_v2/partition_manifest.json"
    ).read_text()
)

partitions = manifest["partitions"]

reference = pd.read_parquet(reference_path)

holdout = pd.read_parquet(
    args.holdout
).sort_values(
    ["cusip_id", "trd_exctn_dt"]
).reset_index(drop=True)

holdout_ids = set(holdout["cusip_id"])

assert len(holdout) == 590892
assert len(holdout_ids) == 1000

assert holdout_ids == set(
    partitions["reserved_holdout"]
)

assert not holdout_ids.intersection(
    partitions["recent_research"]
)

assert not holdout_ids.intersection(
    partitions["historical_research"]
)

assert not holdout_ids.intersection(
    reference["cusip_id"]
)

assert not holdout.duplicated(
    ["cusip_id", "trd_exctn_dt"]
).any()

assert np.isfinite(holdout["pr"]).all()
assert (holdout["pr"] > 0).all()

previous = holdout.groupby(
    "cusip_id"
)["trd_exctn_dt"].shift(1)

eligible = (
    (
        holdout["trd_exctn_dt"]
        >= "2022-01-01"
    )
    & previous.notna()
)

targets = holdout.loc[
    eligible
].reset_index(drop=True)

previous = previous.loc[
    eligible
].reset_index(drop=True)

requests = targets[
    ["cusip_id", "trd_exctn_dt"]
].rename(
    columns={"trd_exctn_dt": "valuation_date"}
)

actual = targets["pr"].to_numpy(dtype=float)

gaps = (
    requests["valuation_date"] - previous
).dt.days.to_numpy()

n = len(requests)

assert n == 311766
assert requests["cusip_id"].nunique() == 1000
assert (gaps > 0).all()

expected_gaps = {
    7: 13891,
    14: 5322,
    30: 2077,
    60: 933,
    90: 543
}

for g, count in expected_gaps.items():
    assert (gaps >= g).sum() == count

print("\nFINAL HOLDOUT POPULATION")
print("Historical observations:", len(holdout))
print("Distinct instruments:", len(holdout_ids))
print("Valuation requests:", n)
print("Development population overlap: 0")

# ==========================================
# 3. INITIALIZE FROZEN ENGINES
# ==========================================

v1_bundle = joblib.load(v1_path)
v2_bundle = joblib.load(v2_path)

assert v1_bundle["data_sha256"] == expected_reference

assert v2_bundle["reference_sha256"] == expected_reference

assert v2_bundle["quantile"] == 1.2912240669445938

engine_v1 = ValuationEngine(
    observations=holdout,
    reference=reference,
    bundle=v1_bundle
)

engine_v2 = ValuationEngineV2(
    observations=holdout,
    reference=reference,
    bundle=v2_bundle
)

models = {
    "Persistence": lambda batch: engine_v1.value(
        batch, model_name="Persistence"
    ),
    "BondIQ_V1": lambda batch: engine_v1.value(
        batch, model_name="MarketPersistence"
    ),
    "BondIQ_V2": engine_v2.value
}

outputs = {}
status_summary = {}
timings = {}

predictions = requests.copy()

predictions["previous_date"] = previous
predictions["actual_price"] = actual
predictions["days_since_trade"] = gaps

# ==========================================
# 4. EXECUTE FROZEN INFERENCE
# ==========================================

for model, predict in models.items():

    print("\nMODEL:", model, flush=True)

    point = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    upper = np.full(n, np.nan)

    served = np.zeros(n, dtype=bool)

    statuses = Counter()
    warnings = Counter()
    methods = Counter()

    start = time.perf_counter()

    for left in range(0, n, CHUNK_SIZE):

        right = min(left + CHUNK_SIZE, n)

        batch = requests.iloc[left:right]

        result = predict(batch)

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
            previous.iloc[left:right].to_numpy()
        )

        np.testing.assert_array_equal(
            result["days_since_trade"].to_numpy(),
            gaps[left:right]
        )

        point[left:right] = result["estimated_price"]
        lower[left:right] = result["lower_bound"]
        upper[left:right] = result["upper_bound"]

        served[left:right] = (
            result["status"] != "ABSTAIN"
        ).to_numpy()

        statuses.update(result["status"])

        warnings.update(
            flag
            for flags in result["warnings"]
            for flag in flags
        )

        if "valuation_method" in result:
            methods.update(result["valuation_method"])

        print(f"Processed {right:,}/{n:,}", flush=True)

    assert np.isfinite(point[served]).all()
    assert np.isfinite(lower[served]).all()
    assert np.isfinite(upper[served]).all()

    assert (lower[served] >= 0).all()

    assert (lower[served] <= point[served]).all()
    assert (point[served] <= upper[served]).all()

    assert np.isnan(point[~served]).all()
    assert np.isnan(lower[~served]).all()
    assert np.isnan(upper[~served]).all()

    timings[model] = time.perf_counter() - start

    outputs[model] = {
        "point": point,
        "lower": lower,
        "upper": upper,
        "served": served
    }

    for key, values in outputs[model].items():
        predictions[f"{model}_{key}"] = values

    status_summary[model] = {
        "statuses": dict(statuses),
        "warnings": dict(warnings),
        "methods": dict(methods)
    }

    print("Statuses:", dict(statuses))
    print("Warnings:", dict(warnings))
    print("Methods:", dict(methods))
    print("Elapsed seconds:", timings[model])

common = np.logical_and.reduce([
    result["served"]
    for result in outputs.values()
])

assert common.any()

# ==========================================
# 5. PREDECLARED EVALUATION GROUPS
# ==========================================

groups = {
    "Overall": np.ones(n, dtype=bool),
    "1-3 days": gaps <= 3,
    "4-7 days": (gaps >= 4) & (gaps <= 7),
    "8-14 days": (gaps >= 8) & (gaps <= 14),
    "15-30 days": (gaps >= 15) & (gaps <= 30),
    "31+ days": gaps >= 31
}

for g in [7, 14, 30, 60, 90]:
    groups[f">= {g} days"] = gaps >= g

years = requests["valuation_date"].dt.year.to_numpy()

for year in [2022, 2023, 2024, 2025]:
    groups[str(year)] = years == year

rows = []

# ==========================================
# 6. ACCURACY, COVERAGE AND SERVICE METRICS
# ==========================================

for name, group in groups.items():

    if not group.any():
        continue

    for model, result in outputs.items():

        own_served = result["served"]

        covered = (
            own_served
            & (actual >= result["lower"])
            & (actual <= result["upper"])
        )

        for population, accepted in [
            ("Served", own_served),
            ("CommonServed", common)
        ]:

            mask = group & accepted

            if not mask.any():
                continue

            error = actual[mask] - result["point"][mask]

            m = interval_metrics(
                actual[mask],
                result["lower"][mask],
                result["upper"][mask],
                alpha=ALPHA
            )

            rows.append({
                "group": name,
                "model": model,
                "population": population,
                "requests": int(group.sum()),
                "evaluated": int(mask.sum()),
                "distinct_bonds": int(
                    requests.loc[mask, "cusip_id"].nunique()
                ),
                "service_pct":
                    100 * (group & own_served).sum()
                    / group.sum(),
                "MAE": np.abs(error).mean(),
                "RMSE": np.sqrt(np.mean(error**2)),
                "coverage_pct": 100 * m["coverage"],
                "covered_request_pct":
                    100 * (group & accepted & covered).sum()
                    / group.sum(),
                "mean_width": m["mean_width"],
                "winkler_score": m["winkler_score"]
            })

metrics = pd.DataFrame(rows)

matched = metrics[
    metrics["population"] == "CommonServed"
]

print("\nFINAL MATCHED METRICS")
print("=" * 100)

print(matched.round(5).to_string(index=False))

# ==========================================
# 7. PAIRED MODEL COMPARISON
# ==========================================

comparisons = []

for name, part in matched.groupby(
    "group", sort=False
):

    p = part.set_index("model")

    v1 = p.loc["BondIQ_V1"]
    v2 = p.loc["BondIQ_V2"]
    persistence = p.loc["Persistence"]

    comparisons.append({
        "group": name,
        "n": int(v2["evaluated"]),
        "V1_MAE": v1["MAE"],
        "V2_MAE": v2["MAE"],
        "MAE_improvement_vs_V1_pct":
            100 * (1 - v2["MAE"]/v1["MAE"])
            if v1["MAE"] > 0 else np.nan,
        "MAE_improvement_vs_persistence_pct":
            100 * (1 - v2["MAE"]/persistence["MAE"])
            if persistence["MAE"] > 0 else np.nan,
        "V1_coverage": v1["coverage_pct"],
        "V2_coverage": v2["coverage_pct"],
        "width_reduction_pct":
            100 * (1 - v2["mean_width"]/v1["mean_width"])
            if v1["mean_width"] > 0 else np.nan,
        "winkler_improvement_pct":
            100 * (
                1 - v2["winkler_score"]/v1["winkler_score"]
            ) if v1["winkler_score"] > 0 else np.nan
    })

comparisons = pd.DataFrame(comparisons)

print("\nV2 IMPROVEMENTS")
print("=" * 100)

print(
    comparisons.round(5).to_string(index=False)
)

# ==========================================
# 8. PAIRED BOND-LEVEL BOOTSTRAP
# ==========================================

rng = np.random.default_rng(SEED)

v1 = outputs["BondIQ_V1"]
v2 = outputs["BondIQ_V2"]


def winkler_per_request(y, lo, hi):

    return (
        hi - lo
        + (2 / ALPHA) * np.maximum(lo - y, 0)
        + (2 / ALPHA) * np.maximum(y - hi, 0)
    )


bootstrap_rows = []

for name in [
    "Overall",
    ">= 7 days",
    ">= 30 days",
    ">= 90 days"
]:

    mask = groups[name] & common

    if not mask.any():
        continue

    y = actual[mask]

    mae_delta = (
        np.abs(y - v2["point"][mask])
        - np.abs(y - v1["point"][mask])
    )

    winkler_delta = (
        winkler_per_request(
            y, v2["lower"][mask], v2["upper"][mask]
        )
        - winkler_per_request(
            y, v1["lower"][mask], v1["upper"][mask]
        )
    )

    frame = pd.DataFrame({
        "cusip_id":
            requests.loc[mask, "cusip_id"].to_numpy(),
        "n": np.ones(mask.sum(), dtype=int),
        "mae_delta": mae_delta,
        "winkler_delta": winkler_delta
    })

    aggregated = frame.groupby(
        "cusip_id"
    ).sum(numeric_only=True)

    bond_count = len(aggregated)

    counts = aggregated["n"].to_numpy()

    for metric in ["mae_delta", "winkler_delta"]:

        values = aggregated[metric].to_numpy()

        estimate = values.sum() / counts.sum()

        if bond_count < 2:

            lo = hi = np.nan

        else:

            samples = np.empty(BOOTSTRAP_REPEATS)

            for r in range(BOOTSTRAP_REPEATS):

                selected = rng.integers(
                    0, bond_count, size=bond_count
                )

                samples[r] = (
                    values[selected].sum()
                    / counts[selected].sum()
                )

            lo, hi = np.quantile(
                samples, [0.025, 0.975]
            )

        bootstrap_rows.append({
            "group": name,
            "metric": metric,
            "bonds": bond_count,
            "requests": int(mask.sum()),
            "V2_minus_V1": estimate,
            "CI95_lower": lo,
            "CI95_upper": hi,
            "repetitions": BOOTSTRAP_REPEATS
        })

bootstrap = pd.DataFrame(bootstrap_rows)

print("\nPAIRED BOND BOOTSTRAP")
print("Negative differences favour V2.")
print("=" * 100)

print(
    bootstrap.round(6).to_string(index=False)
)

# ==========================================
# 9. VERIFY UNCHANGED CANDIDATE
# ==========================================

assert git("rev-parse", "HEAD") == commit

assert git("status", "--porcelain") == ""

assert sha256(v1_path) == expected_v1
assert sha256(v2_path) == expected_v2

# ==========================================
# 10. PRESERVE ALL FINAL RESULTS
# ==========================================

OUTPUT.mkdir(parents=True, exist_ok=False)

metrics.to_csv(
    OUTPUT / "metrics.csv", index=False
)

comparisons.to_csv(
    OUTPUT / "paired_comparison.csv", index=False
)

bootstrap.to_csv(
    OUTPUT / "bootstrap.csv", index=False
)

predictions.to_parquet(
    OUTPUT / "predictions.parquet",
    index=False,
    compression="snappy"
)

(OUTPUT / "status_counts.json").write_text(
    json.dumps(status_summary, indent=2)
)

metadata = {
    "frozen_commit": commit,
    "v1_artifact_sha256": expected_v1,
    "v2_artifact_sha256": expected_v2,
    "reference_sha256": expected_reference,
    "holdout_sha256": expected_holdout,
    "holdout_bonds": len(holdout_ids),
    "holdout_historical_rows": len(holdout),
    "requests": n,
    "common_served": int(common.sum()),
    "alpha": ALPHA,
    "bootstrap_seed": SEED,
    "bootstrap_repetitions": BOOTSTRAP_REPEATS,
    "training_performed": False,
    "recalibration_performed": False,
    "holdout_evaluated": True,
    "model_execution_seconds": timings,
    "elapsed_seconds": time.perf_counter() - START
}

(OUTPUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nFINAL HOLDOUT EVALUATION COMPLETED")
print("=" * 100)

print(json.dumps(metadata, indent=2))

print("Frozen candidate unchanged.")
print("Results:", OUTPUT)
