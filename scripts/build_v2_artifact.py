"""Package the selected BondIQ V2 research candidate."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from bondiq.financial import FINANCIAL_FEATURES


parser = argparse.ArgumentParser()

parser.add_argument(
    "--research-root",
    type=Path,
    required=True
)

args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[1]

RESEARCH = args.research_root.resolve()

HYBRID = RESEARCH / "results/financial_hybrid"
RISK = RESEARCH / "results/risk_calibration"

OUTPUT = ROOT / "artifacts/bondiq_v2.joblib"

if OUTPUT.exists():
    raise FileExistsError("V2 artifact already exists")


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(8 * 1024**2), b""
        ):
            digest.update(block)

    return digest.hexdigest()


reference = ROOT / "data/bond_sample.parquet"

reference_hash = sha256(reference)

assert reference_hash == (
    "51bc8ae000a8a91748e7cefdb87681b65"
    "cf02943ecd78eda3305d2fc56c62fc6"
)

experimental = joblib.load(
    HYBRID / "experimental_models.joblib"
)

risk = json.loads(
    (RISK / "metadata.json").read_text()
)

training = json.loads(
    (HYBRID / "metadata.json").read_text()
)

assert experimental["features"] == FINANCIAL_FEATURES

assert risk["reserved_holdout_evaluated"] is False

assert training["reserved_holdout_evaluated"] is False

assert risk["gate_days"] == 4
assert risk["gap_power"] == 0.35
assert risk["alpha"] == 0.1
assert risk["window"] == 20
assert risk["min_periods"] == 5
assert risk["min_bonds"] == 5
assert risk["market_clip"] == [0.5, 2.5]
assert risk["instrument_clip"] == [0.5, 2.0]

q = risk["quantiles"][
    "GatedHybrid"
]["InstrumentRisk"]

assert np.isfinite(q) and q > 0

assert q == 1.2912240669445938

bundle = {
    "schema_version": 2,
    "model_name": "GatedHybrid",
    "calibration_method": "InstrumentRisk",
    "hybrid_model": experimental["hybrid"],
    "features": FINANCIAL_FEATURES.copy(),
    "quantile": q,
    "alpha": risk["alpha"],
    "risk_normalizer":
        risk["historical_risk_normalizer"],
    "min_market_bonds": 5,
    "gate_days": 4,
    "gap_power": 0.35,
    "train_end": experimental["train_end"],
    "calibration_end":
        experimental["calibration_end"],
    "training_rows": training["training_rows"],
    "calibration_rows":
        training["calibration_rows"],
    "reference_sha256": reference_hash,
    "experimental_model_sha256": sha256(
        HYBRID / "experimental_models.joblib"
    ),
    "calibration_metadata_sha256": sha256(
        RISK / "metadata.json"
    ),
    "calibration_features_sha256": sha256(
        HYBRID / "calibration_features.parquet"
    ),
    "historical_data_sha256": sha256(
        RESEARCH
        / "datasets/v2/historical_research.parquet"
    )
}

joblib.dump(
    bundle,
    OUTPUT,
    compress=3
)

metadata = {
    k: v for k, v in bundle.items()
    if k != "hybrid_model"
}

metadata["artifact_sha256"] = sha256(OUTPUT)

metadata["artifact_bytes"] = OUTPUT.stat().st_size

metadata["selection_status"] = (
    "candidate_pending_final_holdout"
)

metadata["reserved_holdout_evaluated"] = False

(ROOT / "artifacts/bondiq_v2_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("BONDIQ V2 ARTIFACT")
print("=" * 65)

print(json.dumps(metadata, indent=2))

print("\nArtifact created:", OUTPUT)

print("No retraining performed.")
print("No recalibration performed.")
print("Reserved holdout not accessed.")
