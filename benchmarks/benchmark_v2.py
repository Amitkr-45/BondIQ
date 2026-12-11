"""Controlled performance comparison of BondIQ V1 and V2."""

import argparse
import cProfile
import hashlib
import io
import json
import platform
import pstats
import resource
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from bondiq.inference import ValuationEngine
from bondiq.inference_v2 import ValuationEngineV2


ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--research-root",
    type=Path,
    required=True
)

args = parser.parse_args()

RESEARCH = args.research_root.resolve()

OUTPUT = RESEARCH / "results/benchmark_v2"

if OUTPUT.exists():
    raise FileExistsError("Benchmark already exists")

SEED = 42
REPEATS = 7
CHUNK = 50000

START = time.perf_counter()


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(8 * 1024**2), b""
        ):
            digest.update(block)

    return digest.hexdigest()


# ==========================================
# 1. VERIFY INPUTS
# ==========================================

reference_path = ROOT / "data/bond_sample.parquet"

v1_path = ROOT / "artifacts/bondiq.joblib"

v2_path = ROOT / "artifacts/bondiq_v2.joblib"

research_path = (
    RESEARCH
    / "datasets/v2/recent_research.parquet"
)

assert sha256(v1_path) == (
    "65d20783df5812f670aa1a136ba73478c2"
    "b41b7224693a2d79c030192706e42e"
)

assert sha256(v2_path) == (
    "0311be4a57f3b32e7abb8f3e21242557c7"
    "027d6390507556aa6006c1a7889d30"
)

assert sha256(research_path) == (
    "b1e6c8ef0be51338d5dc3d3a81713a0c9"
    "b372e29f38fc1ca05ccca72d05cb287"
)

v1_bundle = joblib.load(v1_path)
v2_bundle = joblib.load(v2_path)

assert sha256(reference_path) == (
    v1_bundle["data_sha256"]
)

assert sha256(reference_path) == (
    v2_bundle["reference_sha256"]
)

reference = pd.read_parquet(reference_path)

research = pd.read_parquet(research_path)

targets = pd.read_parquet(
    RESEARCH
    / "results/frozen_generalization/predictions.parquet",
    columns=[
        "cusip_id",
        "valuation_date",
        "days_since_trade",
        "MarketPersistence_served"
    ]
)

assert len(targets) == 644667

requests = targets[
    ["cusip_id", "valuation_date"]
].copy()

print("Input fingerprints verified.")
print("Historical rows:", len(research))
print("Reference rows:", len(reference))
print("Evaluation requests:", len(requests))

# ==========================================
# 2. ENGINE INITIALIZATION BENCHMARK
# ==========================================

def make_engine(version, observations):

    if version == "V1":

        return ValuationEngine(
            observations=observations,
            bundle=v1_bundle,
            reference=reference
        )

    return ValuationEngineV2(
        observations=observations,
        bundle=v2_bundle,
        reference=reference
    )


init_rows = []

for name, observations in [
    ("Original", reference),
    ("Expanded", research)
]:

    for repeat in range(3):

        order = (
            ["V1", "V2"]
            if repeat % 2 == 0
            else ["V2", "V1"]
        )

        for version in order:

            start = time.perf_counter()

            temporary = make_engine(
                version, observations
            )

            elapsed = time.perf_counter() - start

            init_rows.append({
                "version": version,
                "population": name,
                "historical_rows": len(observations),
                "repeat": repeat,
                "initialization_ms": elapsed * 1000
            })

            del temporary

init_results = pd.DataFrame(init_rows)

print("\nENGINE INITIALIZATION")
print("=" * 75)

print(
    init_results.groupby(
        ["population", "version", "historical_rows"]
    )["initialization_ms"]
    .agg(["median", "max"])
    .round(3)
    .to_string()
)

engines = {
    version: make_engine(version, research)
    for version in ["V1", "V2"]
}

# ==========================================
# 3. CONSTRUCT IDENTICAL WORKLOADS
# ==========================================

rng = np.random.default_rng(SEED)

selection = rng.permutation(len(requests))

workloads = {
    str(n): requests.iloc[
        selection[:n]
    ].reset_index(drop=True)

    for n in [1, 100, 1000, 10000, 100000]
}

stale_indices = np.flatnonzero(
    (
        targets["days_since_trade"] >= 30
    ).to_numpy()
    & targets["MarketPersistence_served"].to_numpy(
        dtype=bool
    )
)

assert len(stale_indices) == 3725

# Sampling with replacement gives us an
# ML-intensive workload of exactly 10,000.
# This is a performance workload, not a new
# statistical evaluation sample.

stale_selection = rng.choice(
    stale_indices,
    size=10000,
    replace=True
)

workloads["Stale10000"] = requests.iloc[
    stale_selection
].reset_index(drop=True)

print("\nWORKLOADS")

for name, batch in workloads.items():
    print(name, ":", len(batch))

# ==========================================
# 4. IDENTICAL SERIALIZATION
# ==========================================

def serialize(frame):

    return frame.to_json(
        orient="records",
        date_format="iso",
        double_precision=12,
        force_ascii=False
    )


# ==========================================
# 5. REPEATED LATENCY BENCHMARK
# ==========================================

rows = []

for workload, batch in workloads.items():

    print(
        "\nBenchmarking:", workload,
        flush=True
    )

    # Warm both engines before measurement.

    for engine in engines.values():

        warm = engine.value(batch)
        serialize(warm)
        del warm

    for repeat in range(REPEATS):

        order = (
            ["V1", "V2"]
            if repeat % 2 == 0
            else ["V2", "V1"]
        )

        for version in order:

            engine = engines[version]

            start = time.perf_counter()

            result = engine.value(batch)

            inference_end = time.perf_counter()

            payload = serialize(result)

            serialization_end = time.perf_counter()

            assert len(result) == len(batch)

            inference = (
                inference_end - start
            )

            serialization = (
                serialization_end - inference_end
            )

            total = (
                serialization_end - start
            )

            served = (
                result["status"] != "ABSTAIN"
            )

            rows.append({
                "version": version,
                "workload": workload,
                "requests": len(batch),
                "repeat": repeat,
                "inference_ms": inference * 1000,
                "serialization_ms":
                    serialization * 1000,
                "total_ms": total * 1000,
                "inference_rps": len(batch)/inference,
                "total_rps": len(batch)/total,
                "served": int(served.sum()),
                "json_bytes": len(
                    payload.encode("utf-8")
                ),
                "hybrid_activations": (
                    int(result["hybrid_used"].sum())
                    if version == "V2"
                    else 0
                )
            })

            del result, payload

trials = pd.DataFrame(rows)

summary = (
    trials.groupby(
        ["workload", "requests", "version"],
        sort=False
    )
    .agg(
        inference_ms=("inference_ms", "median"),
        serialization_ms=(
            "serialization_ms", "median"
        ),
        total_ms=("total_ms", "median"),
        max_total_ms=("total_ms", "max"),
        inference_rps=("inference_rps", "median"),
        total_rps=("total_rps", "median"),
        json_bytes=("json_bytes", "median"),
        served=("served", "median"),
        hybrid_activations=(
            "hybrid_activations", "median"
        )
    )
    .reset_index()
)

print("\nCONTROLLED BENCHMARK RESULTS")
print("=" * 115)

print(
    summary.round(4).to_string(index=False)
)

# ==========================================
# 6. COMPUTE PAIRED SPEEDUPS
# ==========================================

speedup_rows = []

for workload, part in summary.groupby(
    "workload", sort=False
):

    by_version = part.set_index("version")

    a = by_version.loc["V1"]
    b = by_version.loc["V2"]

    speedup_rows.append({
        "workload": workload,
        "requests": int(a["requests"]),
        "inference_speedup":
            a["inference_ms"] / b["inference_ms"],
        "total_speedup":
            a["total_ms"] / b["total_ms"],
        "inference_latency_reduction_pct":
            100 * (
                1 - b["inference_ms"]
                / a["inference_ms"]
            ),
        "total_latency_reduction_pct":
            100 * (
                1 - b["total_ms"]
                / a["total_ms"]
            )
    })

speedups = pd.DataFrame(speedup_rows)

print("\nV2 SPEEDUP OVER V1")
print("=" * 100)

print(
    speedups.round(4).to_string(index=False)
)

# ==========================================
# 7. FULL RESEARCH WORKLOAD
# ==========================================

full_rows = []

for repeat in range(3):

    order = (
        ["V1", "V2"]
        if repeat % 2 == 0
        else ["V2", "V1"]
    )

    for version in order:

        engine = engines[version]

        served = 0

        start = time.perf_counter()

        for left in range(
            0, len(requests), CHUNK
        ):

            result = engine.value(
                requests.iloc[left:left + CHUNK]
            )

            served += int(
                (result["status"] != "ABSTAIN").sum()
            )

            del result

        elapsed = time.perf_counter() - start

        assert served == 644542

        full_rows.append({
            "version": version,
            "repeat": repeat,
            "requests": len(requests),
            "served": served,
            "seconds": elapsed,
            "requests_per_second":
                len(requests) / elapsed
        })

        print(
            "Full workload:", version,
            "seconds:", round(elapsed, 4),
            flush=True
        )

full_results = pd.DataFrame(full_rows)

print("\nFULL WORKLOAD THROUGHPUT")
print("=" * 75)

print(
    full_results.groupby("version")[
        ["seconds", "requests_per_second"]
    ].median().round(4).to_string()
)

# ==========================================
# 8. PROFILE BOTH ENGINES
# ==========================================

profiles = {}

for version, engine in engines.items():

    profiler = cProfile.Profile()

    profiler.enable()

    result = engine.value(
        workloads["10000"]
    )

    profiler.disable()

    del result

    stream = io.StringIO()

    pstats.Stats(
        profiler,
        stream=stream
    ).strip_dirs().sort_stats(
        "cumulative"
    ).print_stats(25)

    profiles[version] = stream.getvalue()

    print("\nCPU PROFILE:", version)

    print(profiles[version])

# ==========================================
# 9. ENVIRONMENT AND MEMORY
# ==========================================

rss = resource.getrusage(
    resource.RUSAGE_SELF
).ru_maxrss

# macOS reports bytes; Linux reports KiB.

rss_mib = (
    rss / 1024**2
    if sys.platform == "darwin"
    else rss / 1024
)

metadata = {
    "platform": platform.platform(),
    "machine": platform.machine(),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scikit_learn": sklearn.__version__,
    "reference_rows": len(reference),
    "historical_rows": len(research),
    "reference_bonds":
        reference["cusip_id"].nunique(),
    "target_bonds":
        research["cusip_id"].nunique(),
    "repetitions": REPEATS,
    "full_workload_repetitions": 3,
    "full_workload_chunk_size": CHUNK,
    "seed": SEED,
    "process_peak_rss_mib": rss_mib,
    "v1_artifact_bytes": v1_path.stat().st_size,
    "v2_artifact_bytes": v2_path.stat().st_size,
    "reserved_holdout_evaluated": False,
    "elapsed_seconds": time.perf_counter() - START
}

# ==========================================
# 10. SAVE ALL BENCHMARK RESULTS
# ==========================================

OUTPUT.mkdir(parents=True, exist_ok=False)

for name, frame in [
    ("initialization", init_results),
    ("trials", trials),
    ("summary", summary),
    ("speedups", speedups),
    ("full_workload", full_results)
]:

    frame.to_csv(
        OUTPUT / f"{name}.csv",
        index=False
    )

for version, profile in profiles.items():

    (
        OUTPUT / f"profile_{version}.txt"
    ).write_text(profile)

(OUTPUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nBENCHMARK COMPLETED")
print("=" * 75)
print(json.dumps(metadata, indent=2))
print("Results:", OUTPUT)
print("Reserved holdout not accessed.")
