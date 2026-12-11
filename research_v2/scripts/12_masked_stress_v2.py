"""Matched masked-trade stress evaluation of BondIQ."""

import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from bondiq.inference import ValuationEngine
from bondiq.inference_v2 import ValuationEngineV2
from bondiq.evaluation import interval_metrics

START = time.perf_counter()

PROJECT = Path.home() / "Desktop/BondIQ"

OUTPUT = Path("results/masked_stress_v2")

if OUTPUT.exists():
    raise FileExistsError("Experiment already exists")

SEED = 42
TARGET_BONDS = 500
HORIZONS = [0, 7, 30, 90]

rng = np.random.default_rng(SEED)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ==========================================
# 1. VERIFY AND LOAD FROZEN INPUTS
# ==========================================

reference_path = PROJECT / "data/bond_sample.parquet"

v1_path = PROJECT / "artifacts/bondiq.joblib"

v2_path = PROJECT / "artifacts/bondiq_v2.joblib"

research_path = Path(
    "datasets/v2/recent_research.parquet"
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

research = pd.read_parquet(
    research_path
).sort_values(
    ["cusip_id", "trd_exctn_dt"]
).reset_index(drop=True)

manifest = json.loads(
    Path("datasets/partition_manifest.json").read_text()
)

reference_ids = set(reference["cusip_id"])
research_ids = set(research["cusip_id"])

reserved_ids = set(
    manifest["partitions"]["reserved_holdout"]
)

assert not reference_ids.intersection(research_ids)
assert not reserved_ids.intersection(research_ids)

assert len(research) == 1308121
assert len(research_ids) == 2000

assert not research.duplicated(
    ["cusip_id", "trd_exctn_dt"]
).any()

reference_end = reference["trd_exctn_dt"].max()

print("Input fingerprints verified.")
print("Target/reference overlap: 0")
print("Reserved holdout overlap: 0")

# ==========================================
# 2. SELECT MATCHED STRESS TARGETS
# ==========================================

candidates = []

for bond, frame in research.groupby(
    "cusip_id", sort=True
):

    dates = frame["trd_exctn_dt"].to_numpy(
        dtype="datetime64[D]"
    )

    if len(dates) < 2:
        continue

    positions = np.arange(len(dates))

    previous = np.maximum(positions - 1, 0)

    natural_gap = (
        dates - dates[previous]
    ).astype("timedelta64[D]").astype(int)

    eligible = (
        (positions > 0)
        & (natural_gap >= 1)
        & (natural_gap <= 3)
        & (dates >= np.datetime64("2022-01-01"))
        & (
            dates <= np.datetime64(
                reference_end.date()
            )
        )
    )

    anchors = {0: previous}

    for horizon in HORIZONS[1:]:

        cutoff = (
            dates
            - np.timedelta64(horizon, "D")
        )

        anchor = np.searchsorted(
            dates,
            cutoff,
            side="right"
        ) - 1

        safe_anchor = np.maximum(anchor, 0)

        actual_gap = (
            dates - dates[safe_anchor]
        ).astype("timedelta64[D]").astype(int)

        eligible &= (
            (anchor >= 0)
            & (actual_gap >= horizon)
            & (actual_gap <= horizon + 14)
        )

        anchors[horizon] = safe_anchor

    choices = np.flatnonzero(eligible)

    if not len(choices):
        continue

    # Select one target per eligible instrument.
    # No price error or model performance is used.

    i = int(rng.choice(choices))

    row = {
        "cusip_id": bond,
        "valuation_date": pd.Timestamp(dates[i]),
        "actual_price": float(frame.iloc[i]["pr"])
    }

    for horizon in HORIZONS:

        j = int(anchors[horizon][i])

        row[f"anchor_{horizon}"] = (
            pd.Timestamp(dates[j])
        )

        row[f"lag_price_{horizon}"] = float(
            frame.iloc[j]["pr"]
        )

        row[f"hidden_{horizon}"] = i - j - 1

    candidates.append(row)

pool = pd.DataFrame(candidates)

assert len(pool) > 0

selected_n = min(TARGET_BONDS, len(pool))

selection = rng.choice(
    len(pool),
    size=selected_n,
    replace=False
)

targets = pool.iloc[selection].sort_values(
    "cusip_id"
).reset_index(drop=True)

assert targets["cusip_id"].is_unique

target_ids = set(targets["cusip_id"])

assert not target_ids.intersection(reference_ids)
assert not target_ids.intersection(reserved_ids)

requests = targets[
    ["cusip_id", "valuation_date"]
].copy()

actual = targets["actual_price"].to_numpy(
    dtype=float
)

target_history = research[
    research["cusip_id"].isin(target_ids)
].copy()

print("\nSTRESS POPULATION")
print("=" * 70)
print("Eligible distinct bonds:", len(pool))
print("Selected distinct bonds:", selected_n)
print("Earliest valuation:", targets["valuation_date"].min())
print("Latest valuation:", targets["valuation_date"].max())

# ==========================================
# 3. MASK TARGET HISTORIES
# ==========================================

rows = []
diagnostics = []
prediction_frames = []

for horizon in HORIZONS:

    name = (
        "Natural"
        if horizon == 0
        else str(horizon)
    )

    print("\nHORIZON:", name, flush=True)

    cutoffs = targets.set_index(
        "cusip_id"
    )[f"anchor_{horizon}"]

    cutoff_by_row = target_history[
        "cusip_id"
    ].map(cutoffs)

    # Remove all target observations after
    # the selected historical anchor.

    masked = target_history.loc[
        target_history["trd_exctn_dt"]
        <= cutoff_by_row
    ].copy()

    latest = masked.groupby(
        "cusip_id"
    )["trd_exctn_dt"].max()

    np.testing.assert_array_equal(
        latest.reindex(targets["cusip_id"]).to_numpy(),
        targets[f"anchor_{horizon}"].to_numpy()
    )

    engine_v1 = ValuationEngine(
        observations=masked,
        reference=reference,
        bundle=v1_bundle
    )

    engine_v2 = ValuationEngineV2(
        observations=masked,
        reference=reference,
        bundle=v2_bundle
    )

    outputs = {
        "Persistence": engine_v1.value(
            requests,
            model_name="Persistence"
        ),
        "BondIQ_V1": engine_v1.value(
            requests,
            model_name="MarketPersistence"
        ),
        "BondIQ_V2": engine_v2.value(requests)
    }

    served_masks = {}

    for model, result in outputs.items():

        np.testing.assert_array_equal(
            result["cusip_id"].to_numpy(),
            targets["cusip_id"].to_numpy()
        )

        np.testing.assert_array_equal(
            result["valuation_date"].to_numpy(),
            targets["valuation_date"].to_numpy()
        )

        np.testing.assert_array_equal(
            result["previous_date"].to_numpy(),
            targets[f"anchor_{horizon}"].to_numpy()
        )

        np.testing.assert_allclose(
            result["lag_pr"].to_numpy(dtype=float),
            targets[f"lag_price_{horizon}"],
            rtol=1e-7,
            atol=1e-7
        )

        served_masks[model] = (
            result["status"] != "ABSTAIN"
        ).to_numpy()

        frame = result.copy()

        frame["comparison_model"] = model
        frame["mask_horizon"] = name
        frame["actual_price"] = actual

        frame["hidden_observations"] = targets[
            f"hidden_{horizon}"
        ].to_numpy()

        prediction_frames.append(frame)

    common = np.logical_and.reduce(
        list(served_masks.values())
    )

    assert common.any()

    gap = (
        targets["valuation_date"]
        - targets[f"anchor_{horizon}"]
    ).dt.days.to_numpy()

    if horizon == 0:
        assert np.all((gap >= 1) & (gap <= 3))
    else:
        assert np.all(
            (gap >= horizon)
            & (gap <= horizon + 14)
        )

    diagnostics.append({
        "horizon": name,
        "requests": len(targets),
        "common_served": int(common.sum()),
        "minimum_gap": int(gap.min()),
        "median_gap": float(np.median(gap)),
        "maximum_gap": int(gap.max()),
        "hidden_observations": int(
            targets[f"hidden_{horizon}"].sum()
        )
    })

    # ======================================
    # 4. MATCHED ACCURACY AND UNCERTAINTY
    # ======================================

    persistence = outputs["Persistence"][
        "estimated_price"
    ].to_numpy(dtype=float)

    v1 = outputs["BondIQ_V1"][
        "estimated_price"
    ].to_numpy(dtype=float)

    persistence_mae = np.abs(
        actual[common] - persistence[common]
    ).mean()

    v1_mae = np.abs(
        actual[common] - v1[common]
    ).mean()

    for model, result in outputs.items():

        point = result[
            "estimated_price"
        ].to_numpy(dtype=float)

        lower = result[
            "lower_bound"
        ].to_numpy(dtype=float)

        upper = result[
            "upper_bound"
        ].to_numpy(dtype=float)

        error = actual[common] - point[common]

        mae = np.abs(error).mean()

        m = interval_metrics(
            actual[common],
            lower[common],
            upper[common],
            alpha=0.1
        )

        own_served = served_masks[model]

        covered_requests = (
            own_served
            & (actual >= lower)
            & (actual <= upper)
        )

        rows.append({
            "horizon": name,
            "model": model,
            "requests": len(targets),
            "evaluated": int(common.sum()),
            "service_pct":
                100 * own_served.mean(),
            "MAE": mae,
            "RMSE": np.sqrt(
                np.mean(error**2)
            ),
            "coverage_pct":
                100 * m["coverage"],
            "covered_request_pct":
                100 * covered_requests.mean(),
            "mean_width": m["mean_width"],
            "winkler_score": m["winkler_score"],
            "improvement_vs_persistence_pct":
                100 * (1 - mae/persistence_mae)
                if persistence_mae > 0 else np.nan,
            "improvement_vs_v1_pct":
                100 * (1 - mae/v1_mae)
                if v1_mae > 0 else np.nan
        })

    del engine_v1, engine_v2


# ==========================================
# 5. REPORT AND SAVE
# ==========================================

metrics = pd.DataFrame(rows)

diagnostics = pd.DataFrame(diagnostics)

print("\nMASKING DIAGNOSTICS")
print("=" * 100)

print(
    diagnostics.to_string(index=False)
)

print("\nMASKED-TRADE VALUATION ACCURACY")
print("=" * 100)

print(
    metrics[
        [
            "horizon", "model", "evaluated",
            "MAE", "RMSE",
            "improvement_vs_persistence_pct",
            "improvement_vs_v1_pct"
        ]
    ].round(5).to_string(index=False)
)

print("\nMASKED-TRADE UNCERTAINTY")
print("=" * 100)

print(
    metrics[
        [
            "horizon", "model", "service_pct",
            "coverage_pct", "covered_request_pct",
            "mean_width", "winkler_score"
        ]
    ].round(5).to_string(index=False)
)

OUTPUT.mkdir(parents=True, exist_ok=False)

metrics.to_csv(
    OUTPUT / "metrics.csv",
    index=False
)

diagnostics.to_csv(
    OUTPUT / "diagnostics.csv",
    index=False
)

targets.to_parquet(
    OUTPUT / "targets.parquet",
    index=False
)

pd.concat(
    prediction_frames,
    ignore_index=True
).to_parquet(
    OUTPUT / "predictions.parquet",
    index=False
)

metadata = {
    "seed": SEED,
    "eligible_bonds": len(pool),
    "selected_bonds": selected_n,
    "horizons": HORIZONS,
    "anchor_tolerance_days": 14,
    "reference_bonds": len(reference_ids),
    "v1_artifact_sha256": sha256(v1_path),
    "v2_artifact_sha256": sha256(v2_path),
    "training_performed": False,
    "recalibration_performed": False,
    "reserved_holdout_evaluated": False,
    "elapsed_seconds": time.perf_counter() - START
}

(OUTPUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nMASKED STRESS EXPERIMENT COMPLETED")
print("=" * 70)
print(json.dumps(metadata, indent=2))
print("Results:", OUTPUT)
