"""Cold-start and warm-inference performance benchmarks."""

import gc
import hashlib
import json
import os
import platform
import resource
import time

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from bondiq.inference import ValuationEngine
from bondiq.cli import serialize_result


DATA_PATH = Path("data/bond_sample.parquet")
ARTIFACT_PATH = Path("artifacts/bondiq.joblib")

SIZES = [1, 1000, 10000]

MODELS = [
    "MarketPersistence",
    "MarketBoost"
]

REPEATS = 5
COLD_REPEATS = 3
SEED = 42


print("BENCHMARK ENVIRONMENT")
print("=" * 75)

environment = {
    "platform": platform.platform(),
    "architecture": platform.machine(),
    "logical_cpus": os.cpu_count(),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scikit_learn": sklearn.__version__,
    "omp_num_threads": os.environ.get(
        "OMP_NUM_THREADS", "default"
    )
}

print(json.dumps(environment, indent=2))


# ==========================================
# 1. MEASURE ENGINE INITIALIZATION
# ==========================================

cold_results = []

for repetition in range(COLD_REPEATS):

    gc.collect()

    start = time.perf_counter()

    bundle = joblib.load(ARTIFACT_PATH)

    assert hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest() == bundle["data_sha256"]

    data = pd.read_parquet(DATA_PATH)

    engine = ValuationEngine(
        observations=data,
        bundle=bundle,
        reference=data
    )

    elapsed = time.perf_counter() - start

    cold_results.append(elapsed)

print("\nINITIALIZATION")
print("=" * 75)

print("Dataset rows:", len(data))

print(
    "Median initialization time (ms):",
    round(
        1000 * np.median(cold_results),
        3
    )
)

print(
    "Maximum initialization time (ms):",
    round(
        1000 * max(cold_results),
        3
    )
)


# ==========================================
# 2. CONSTRUCT REPRODUCIBLE REQUESTS
# ==========================================

ordered = data.sort_values(
    ["cusip_id", "trd_exctn_dt"]
).copy()

previous = ordered.groupby(
    "cusip_id"
)["trd_exctn_dt"].shift(1)

eligible = ordered[
    (
        ordered["trd_exctn_dt"]
        >= bundle["calibration_end"]
    )
    & previous.notna()
]

request_pool = eligible[
    ["cusip_id", "trd_exctn_dt"]
].rename(
    columns={
        "trd_exctn_dt": "valuation_date"
    }
)

assert len(request_pool) >= max(SIZES)

sample = request_pool.sample(
    n=max(SIZES),
    random_state=SEED
).reset_index(drop=True)

results = []


# ==========================================
# 3. BENCHMARK BOTH VALUATION MODELS
# ==========================================

for name in MODELS:

    for size in SIZES:

        query = sample.iloc[:size].copy()

        # Warm-up outside measurement.
        engine.value(
            query,
            model_name=name
        )

        inference_times = []
        serialization_times = []
        total_times = []

        for repetition in range(REPEATS):

            gc.collect()

            start = time.perf_counter()

            output = engine.value(
                query,
                model_name=name
            )

            inference_end = time.perf_counter()

            encoded = serialize_result(
                output,
                single=(size == 1)
            )

            end = time.perf_counter()

            inference_times.append(
                inference_end - start
            )

            serialization_times.append(
                end - inference_end
            )

            total_times.append(end - start)

            assert len(output) == size

            served = (
                output["status"] != "ABSTAIN"
            )

            valid = output.loc[served]

            assert np.isfinite(
                valid["estimated_price"]
            ).all()

            assert (
                valid["lower_bound"]
                <= valid["estimated_price"]
            ).all()

            assert (
                valid["estimated_price"]
                <= valid["upper_bound"]
            ).all()

        median_total = float(
            np.median(total_times)
        )

        results.append({
            "model": name,
            "batch_size": size,
            "repetitions": REPEATS,
            "median_inference_ms": (
                1000 * np.median(inference_times)
            ),
            "median_serialization_ms": (
                1000 * np.median(serialization_times)
            ),
            "median_total_ms": (
                1000 * median_total
            ),
            "max_total_ms": (
                1000 * max(total_times)
            ),
            "requests_per_second": (
                size / median_total
            ),
            "served": int(served.sum()),
            "abstained": int((~served).sum()),
            "json_size_bytes": len(
                encoded.encode("utf-8")
            )
        })


# ==========================================
# 4. REPORT SCALABILITY
# ==========================================

results = pd.DataFrame(results)

print("\nWARM BENCHMARK RESULTS")
print("=" * 100)

print(
    results.round(4).to_string(index=False)
)

print("\n10X WORKLOAD SCALING")
print("=" * 75)

scaling = []

for name in MODELS:

    rows = results[
        results["model"] == name
    ].set_index("batch_size")

    small = rows.loc[
        1000, "median_total_ms"
    ]

    large = rows.loc[
        10000, "median_total_ms"
    ]

    ratio = float(large / small)

    scaling.append({
        "model": name,
        "workload_multiplier": 10,
        "runtime_multiplier": ratio
    })

    print(f"\n{name}")
    print("1,000 requests:", round(small, 3), "ms")
    print("10,000 requests:", round(large, 3), "ms")
    print("Runtime multiplier:", round(ratio, 3))


# ==========================================
# 5. REPORT PROCESS MEMORY
# ==========================================

rss = resource.getrusage(
    resource.RUSAGE_SELF
).ru_maxrss

if platform.system() == "Darwin":

    peak_rss_mib = rss / (1024 ** 2)

else:

    peak_rss_mib = rss / 1024

print("\nPROCESS MEMORY")
print("=" * 75)

print(
    "Process lifetime peak RSS (MiB):",
    round(peak_rss_mib, 2)
)

print(
    "Dataset size (MiB):",
    round(
        DATA_PATH.stat().st_size / 1024**2,
        4
    )
)

print(
    "Model artifact size (KiB):",
    round(
        ARTIFACT_PATH.stat().st_size / 1024,
        4
    )
)


# ==========================================
# 6. SAVE BENCHMARK RESULTS
# ==========================================

results.to_csv(
    "results/benchmark_results.csv",
    index=False
)

summary = {
    "environment": environment,
    "initialization_times_seconds": cold_results,
    "peak_process_rss_mib": peak_rss_mib,
    "scaling": scaling,
    "dataset_rows": len(data),
    "dataset_bytes": DATA_PATH.stat().st_size,
    "artifact_bytes": ARTIFACT_PATH.stat().st_size
}

Path(
    "results/benchmark_summary.json"
).write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nBenchmark completed successfully.")
print("Reserved holdout was not accessed.")
