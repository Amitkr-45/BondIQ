"""Compare global and staleness-aware conformal calibration."""

import time
import runpy

import numpy as np
import pandas as pd

from bondiq.calibration import (
    conformal_quantile,
    assign_gap_groups,
    fit_group_calibrator,
    GAP_LABELS
)

from bondiq.evaluation import interval_metrics


ALPHA = 0.1
MIN_GROUP_SIZE = 50


# ==========================================
# 1. REPRODUCE EXISTING EXPERIMENT
# ==========================================

print("Reproducing baseline experiment...")

state = runpy.run_path(
    "experiments/04_baseline_experiment.py"
)

calibration = state["calibration"]
test = state["test"]

actual_cal = state["actual_cal"]
actual_test = state["actual_test"]

boost_cal = state["boost_cal"]
boost_test = state["boost_test"]

cal_gaps = calibration[
    "days_since_trade"
].to_numpy()

test_gaps = test[
    "days_since_trade"
].to_numpy()

residuals = np.abs(
    actual_cal - boost_cal
)

assert len(residuals) == len(cal_gaps)

print("\n" + "=" * 72)
print("GROUP-CONDITIONAL CALIBRATION EXPERIMENT")
print("=" * 72)


# ==========================================
# 2. GLOBAL CALIBRATION
# ==========================================

start = time.perf_counter()

global_q = conformal_quantile(
    residuals,
    alpha=ALPHA
)

global_fit_time = time.perf_counter() - start

global_lower = boost_test - global_q
global_upper = boost_test + global_q

print("\nGLOBAL CALIBRATION")
print("Quantile:", global_q)
print("Fit time:", global_fit_time, "seconds")


# ==========================================
# 3. GROUP-CONDITIONAL CALIBRATION
# ==========================================

start = time.perf_counter()

group_model = fit_group_calibrator(
    residuals,
    cal_gaps,
    alpha=ALPHA,
    min_group_size=MIN_GROUP_SIZE
)

group_fit_time = time.perf_counter() - start

start = time.perf_counter()

group_lower, group_upper, fallback = (
    group_model.intervals(
        boost_test,
        test_gaps
    )
)

group_inference_time = (
    time.perf_counter() - start
)

assert np.all(group_lower <= boost_test)
assert np.all(boost_test <= group_upper)

print("\nGROUP CALIBRATION")
print("Fit time:", group_fit_time, "seconds")
print("Inference time:", group_inference_time, "seconds")
print("Fallback predictions:", fallback.sum())


# ==========================================
# 4. INSPECT LEARNED QUANTILES
# ==========================================

quantile_rows = []

for group, label in enumerate(GAP_LABELS):

    count = group_model.group_counts[group]

    q = group_model.group_quantiles.get(
        group,
        group_model.global_quantile
    )

    quantile_rows.append({
        "gap_group": label,
        "calibration_count": count,
        "quantile": q,
        "interval_width": 2 * q,
        "fallback": (
            group not in group_model.group_quantiles
        )
    })

quantile_df = pd.DataFrame(quantile_rows)

print("\nLEARNED GROUP QUANTILES")
print("=" * 72)

print(
    quantile_df.round(6).to_string(index=False)
)


# ==========================================
# 5. EVALUATION FUNCTION
# ==========================================

results = []

methods = {
    "Global": (
        global_lower,
        global_upper
    ),
    "Mondrian": (
        group_lower,
        group_upper
    )
}


def compare(group_name, mask):

    if not np.any(mask):
        return

    for method, (lower, upper) in methods.items():

        metrics = interval_metrics(
            actual_test[mask],
            lower[mask],
            upper[mask],
            alpha=ALPHA
        )

        results.append({
            "group": group_name,
            "method": method,
            **metrics
        })


# ==========================================
# 6. OVERALL EVALUATION
# ==========================================

compare(
    "Overall",
    np.ones(len(actual_test), dtype=bool)
)


# ==========================================
# 7. DISJOINT STALENESS GROUPS
# ==========================================

test_groups = assign_gap_groups(test_gaps)

for group, label in enumerate(GAP_LABELS):

    compare(
        label + " days",
        test_groups == group
    )


# ==========================================
# 8. CUMULATIVE STALENESS GROUPS
# ==========================================

for minimum_gap in [7, 14, 30, 60, 90]:

    compare(
        f">= {minimum_gap} days",
        test_gaps >= minimum_gap
    )


# ==========================================
# 9. FORMAT RESULTS
# ==========================================

result_df = pd.DataFrame(results)

display = result_df.copy()

display["coverage_pct"] = (
    100 * display["coverage"]
)

display["coverage_error_pct"] = (
    100 * display["coverage_error"]
)

columns = [
    "group",
    "method",
    "n",
    "coverage_pct",
    "mean_width",
    "winkler_score",
    "coverage_error_pct"
]

print("\nINTERVAL EVALUATION")
print("=" * 72)

print(
    display[columns]
    .round(4)
    .to_string(index=False)
)


# ==========================================
# 10. DIRECT METHOD COMPARISON
# ==========================================

print("\nDIRECT COMPARISON")
print("=" * 72)

for group in result_df["group"].unique():

    rows = result_df[
        result_df["group"] == group
    ].set_index("method")

    global_result = rows.loc["Global"]
    mondrian_result = rows.loc["Mondrian"]

    coverage_gain = 100 * (
        mondrian_result["coverage"]
        - global_result["coverage"]
    )

    width_change = (
        mondrian_result["mean_width"]
        - global_result["mean_width"]
    )

    baseline_score = global_result["winkler_score"]

    score_improvement = (
        100 * (
            baseline_score
            - mondrian_result["winkler_score"]
        ) / baseline_score
        if baseline_score > 0
        else np.nan
    )

    print(f"\n{group}")

    print(
        f"Coverage: "
        f"{100 * global_result['coverage']:.2f}%"
        f" -> "
        f"{100 * mondrian_result['coverage']:.2f}%"
    )

    print(
        f"Coverage gain: "
        f"{coverage_gain:+.2f} percentage points"
    )

    print(
        f"Width change: {width_change:+.4f}"
    )

    print(
        f"Winkler improvement: "
        f"{score_improvement:+.2f}%"
    )


# ==========================================
# 11. SAVE RESULTS
# ==========================================

result_df.to_csv(
    "results/group_calibration_results.csv",
    index=False
)

quantile_df.to_csv(
    "results/group_calibration_quantiles.csv",
    index=False
)

pd.DataFrame({
    "cusip_id": test["cusip_id"].to_numpy(),
    "valuation_date": test[
        "trd_exctn_dt"
    ].to_numpy(),
    "days_since_trade": test_gaps,
    "actual_price": actual_test,
    "predicted_price": boost_test,
    "global_lower": global_lower,
    "global_upper": global_upper,
    "mondrian_lower": group_lower,
    "mondrian_upper": group_upper,
    "fallback": fallback
}).to_parquet(
    "results/development_predictions.parquet",
    index=False
)

print("\nRESULTS SAVED")
print("=" * 72)

print("results/group_calibration_results.csv")
print("results/group_calibration_quantiles.csv")
print("results/development_predictions.parquet")

print("\nExperiment completed successfully.")
