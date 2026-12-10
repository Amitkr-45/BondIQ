"""Controlled valuation experiment under artificial staleness."""

import hashlib

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from bondiq.inference import ValuationEngine
from bondiq.models import MODEL_NAMES
from bondiq.evaluation import interval_metrics


SEED = 42
MAX_BONDS = 100
HORIZONS = [0, 7, 30, 90]

# Require historical observations reasonably close
# to each intended masking horizon.
MAX_EXTRA_GAP = 14

DATA_PATH = Path("data/bond_sample.parquet")

data = pd.read_parquet(DATA_PATH)

bundle = joblib.load(
    "artifacts/bondiq.joblib"
)

assert hashlib.sha256(
    DATA_PATH.read_bytes()
).hexdigest() == bundle["data_sha256"]

data["trd_exctn_dt"] = pd.to_datetime(
    data["trd_exctn_dt"]
)

data = data.sort_values(
    ["cusip_id", "trd_exctn_dt"]
).reset_index(drop=True)

rng = np.random.default_rng(SEED)

# ==========================================
# 1. SELECT MATCHED EVALUATION TARGETS
# ==========================================

cases = []

for bond, history in data.groupby(
    "cusip_id",
    sort=True
):

    dates = history[
        "trd_exctn_dt"
    ].to_numpy(dtype="datetime64[D]")

    if len(dates) < 2:
        continue

    eligible = dates >= np.datetime64(
        bundle["calibration_end"]
    )

    natural_gaps = np.full(
        len(dates), np.inf
    )

    natural_gaps[1:] = (
        np.diff(dates)
        / np.timedelta64(1, "D")
    )

    # Select originally frequently observed targets.
    eligible &= (
        (natural_gaps >= 1)
        & (natural_gaps <= 3)
    )

    # Ensure every target can be evaluated under
    # all three artificial staleness horizons.

    for horizon in HORIZONS[1:]:

        cutoffs = (
            dates
            - np.timedelta64(horizon, "D")
        )

        indices = np.searchsorted(
            dates,
            cutoffs,
            side="right"
        ) - 1

        valid = indices >= 0

        anchors = dates[
            np.maximum(indices, 0)
        ]

        gaps = (
            dates - anchors
        ) / np.timedelta64(1, "D")

        eligible &= (
            valid
            & (gaps >= horizon)
            & (
                gaps
                <= horizon + MAX_EXTRA_GAP
            )
        )

    candidates = np.flatnonzero(eligible)

    if len(candidates) == 0:
        continue

    # Target selection does not depend on prices
    # or any model's prediction errors.

    selected = int(
        rng.choice(candidates)
    )

    row = history.iloc[selected]

    cases.append({
        "cusip_id": bond,
        "valuation_date": row[
            "trd_exctn_dt"
        ],
        "actual_price": float(row["pr"])
    })

cases = pd.DataFrame(cases)

if cases.empty:
    raise RuntimeError(
        "No eligible masking targets"
    )

if len(cases) > MAX_BONDS:

    selected = rng.choice(
        len(cases),
        size=MAX_BONDS,
        replace=False
    )

    cases = cases.iloc[selected]

cases = cases.sort_values(
    "cusip_id"
).reset_index(drop=True)

assert cases["cusip_id"].is_unique

target_ids = set(cases["cusip_id"])

print("\nMATCHED EVALUATION TARGETS")
print("=" * 70)

print("Target bonds:", len(target_ids))
print("Target observations:", len(cases))
print("Earliest target:", cases["valuation_date"].min())
print("Latest target:", cases["valuation_date"].max())

# ==========================================
# 2. SEPARATE TARGET AND REFERENCE DATA
# ==========================================

reference = data[
    ~data["cusip_id"].isin(target_ids)
].copy()

target_history = data[
    data["cusip_id"].isin(target_ids)
].copy()

assert not (
    set(reference["cusip_id"])
    & target_ids
)

print(
    "Reference bonds:",
    reference["cusip_id"].nunique()
)

print(
    "Target/reference overlap:",
    len(
        set(reference["cusip_id"])
        & target_ids
    )
)

requests = cases[
    ["cusip_id", "valuation_date"]
].copy()

actual = cases[
    "actual_price"
].to_numpy()

results = []
prediction_frames = []

# ==========================================
# 3. SIMULATE INFORMATION STALENESS
# ==========================================

for horizon in HORIZONS:

    scenario = (
        "Natural"
        if horizon == 0
        else f"Masked-{horizon}"
    )

    schedule = requests.copy()

    schedule["cutoff"] = (
        schedule["valuation_date"]
        - pd.to_timedelta(
            max(horizon, 1),
            unit="D"
        )
    )

    joined = target_history.merge(
        schedule,
        on="cusip_id",
        validate="many_to_one"
    )

    hidden = (
        (
            joined["trd_exctn_dt"]
            > joined["cutoff"]
        )
        & (
            joined["trd_exctn_dt"]
            < joined["valuation_date"]
        )
    )

    masked_history = joined.loc[
        joined["trd_exctn_dt"]
        <= joined["cutoff"],
        data.columns
    ].copy()

    # Verify no target-date prices or hidden
    # recent observations remain in history.

    audit = masked_history.merge(
        schedule,
        on="cusip_id",
        validate="many_to_one"
    )

    assert (
        audit["trd_exctn_dt"]
        <= audit["cutoff"]
    ).all()

    assert (
        audit["trd_exctn_dt"]
        < audit["valuation_date"]
    ).all()

    assert not (
        set(masked_history["cusip_id"])
        & set(reference["cusip_id"])
    )

    engine = ValuationEngine(
        observations=masked_history,
        bundle=bundle,
        reference=reference
    )

    features = engine.store.features(
        requests
    )

    assert features["has_history"].all()

    expected_dates = (
        masked_history.groupby("cusip_id")[
            "trd_exctn_dt"
        ].max().reindex(
            requests["cusip_id"]
        )
    )

    np.testing.assert_array_equal(
        features["previous_date"].to_numpy(),
        expected_dates.to_numpy()
    )

    gaps = features[
        "days_since_trade"
    ].to_numpy()

    if horizon == 0:
        assert (gaps <= 3).all()
    else:
        assert (gaps >= horizon).all()
        assert (
            gaps <= horizon + MAX_EXTRA_GAP
        ).all()

    print(f"\nSCENARIO: {scenario}")
    print("=" * 70)

    print(
        "Hidden recent observations:",
        int(hidden.sum())
    )

    print(
        "Actual gap range:",
        int(gaps.min()),
        "to",
        int(gaps.max())
    )

    print(
        "Median gap:",
        float(np.median(gaps))
    )

    # ======================================
    # 4. EVALUATE FROZEN MODELS
    # ======================================

    for name in MODEL_NAMES:

        output = engine.value(
            requests,
            model_name=name
        )

        served = (
            output["status"] != "ABSTAIN"
        ).to_numpy()

        prediction = output[
            "estimated_price"
        ].to_numpy()

        lower = output[
            "lower_bound"
        ].to_numpy()

        upper = output[
            "upper_bound"
        ].to_numpy()

        assert np.isnan(
            prediction[~served]
        ).all()

        frame = output.copy()

        frame["actual_price"] = actual
        frame["scenario"] = scenario
        frame["masking_horizon"] = horizon

        prediction_frames.append(frame)

        # Compare each estimator's square-root
        # interval against its own global interval.

        global_q = bundle[
            "global_quantiles"
        ][name]

        global_lower = np.maximum(
            prediction - global_q,
            0
        )

        global_upper = (
            prediction + global_q
        )

        interval_methods = {
            "SqrtGap": (lower, upper),
            "Global": (
                global_lower,
                global_upper
            )
        }

        for method, (lo, hi) in (
            interval_methods.items()
        ):

            row = {
                "scenario": scenario,
                "horizon": horizon,
                "model": name,
                "calibration": method,
                "requests": len(output),
                "served": int(served.sum()),
                "abstained": int(
                    (~served).sum()
                ),
                "median_gap": float(
                    np.median(gaps)
                )
            }

            if served.any():

                errors = (
                    actual[served]
                    - prediction[served]
                )

                row["MAE"] = float(
                    np.abs(errors).mean()
                )

                row["RMSE"] = float(
                    np.sqrt(
                        np.mean(errors ** 2)
                    )
                )

                metrics = interval_metrics(
                    actual[served],
                    lo[served],
                    hi[served],
                    alpha=bundle["alpha"]
                )

                row.update(metrics)

            results.append(row)

# ==========================================
# 5. SAVE AND SUMMARIZE RESULTS
# ==========================================

results = pd.DataFrame(results)

results["coverage_pct"] = (
    100 * results["coverage"]
)

results["service_pct"] = (
    100 * results["served"]
    / results["requests"]
)

columns = [
    "scenario",
    "model",
    "calibration",
    "requests",
    "served",
    "abstained",
    "median_gap",
    "MAE",
    "RMSE",
    "coverage_pct",
    "mean_width",
    "winkler_score"
]

print("\nMASKED-TRADE EVALUATION")
print("=" * 80)

print(
    results[columns]
    .round(4)
    .to_string(index=False)
)

primary = results[
    results["calibration"] == "SqrtGap"
]

for metric in [
    "MAE",
    "coverage_pct",
    "mean_width",
    "winkler_score",
    "service_pct"
]:

    print(f"\n{metric.upper()} COMPARISON")
    print("=" * 80)

    table = primary.pivot(
        index="scenario",
        columns="model",
        values=metric
    ).reindex([
        "Natural",
        "Masked-7",
        "Masked-30",
        "Masked-90"
    ])

    print(table.round(4).to_string())

default = results[
    results["model"] == "MarketPersistence"
]

print("\nDEFAULT MODEL: GLOBAL VS SQRT")
print("=" * 80)

print(
    default[columns]
    .round(4)
    .to_string(index=False)
)

results.to_csv(
    "results/masked_trade_results.csv",
    index=False
)

cases.to_csv(
    "results/masked_trade_cases.csv",
    index=False
)

pd.concat(
    prediction_frames,
    ignore_index=True
).to_json(
    "results/masked_trade_predictions.json",
    orient="records",
    date_format="iso",
    indent=2
)

print("\nAll masking invariants passed.")
print("Results saved successfully.")
print("No model retraining or recalibration performed.")
print("Reserved holdout was not accessed.")
