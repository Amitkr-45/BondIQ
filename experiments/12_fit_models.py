"""Fit and serialize the selected BondIQ algorithms."""

import hashlib
import json
import platform
import time

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from bondiq.models import fit_models


DATA_PATH = Path("data/bond_sample.parquet")
OUTPUT = Path("artifacts/bondiq.joblib")

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

start = time.perf_counter()

data = pd.read_parquet(DATA_PATH)

print("Development observations:", len(data))

bundle = fit_models(data)

bundle["data_sha256"] = hashlib.sha256(
    DATA_PATH.read_bytes()
).hexdigest()

bundle["versions"] = {
    "python": platform.python_version(),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scikit_learn": sklearn.__version__,
    "joblib": joblib.__version__
}

print("\nFITTED MODEL PARAMETERS")
print("=" * 65)

print("Training rows:", bundle["training_rows"])
print("Calibration rows:", bundle["calibration_rows"])
print("Default model:", bundle["default_model"])

for model, q in bundle["quantiles"].items():

    print(f"{model:22s} q = {q:.10f}")

joblib.dump(
    bundle,
    OUTPUT,
    compress=3
)

metadata = {
    key: value
    for key, value in bundle.items()
    if key != "models"
}

Path(
    "artifacts/model_metadata.json"
).write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8"
)

print("\nARTIFACTS SAVED")
print("=" * 65)

print("Model file:", OUTPUT)

print(
    "Artifact size:",
    round(OUTPUT.stat().st_size / 1024, 2),
    "KiB"
)

print(
    "Total training pipeline time:",
    round(time.perf_counter() - start, 4),
    "seconds"
)

print("Reserved holdout was not accessed.")
