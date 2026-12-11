#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$ROOT"

export PYTHONPATH="$ROOT/src"

WORK="$(mktemp -d)"

trap 'rm -rf "$WORK"' EXIT

echo "========================================"
echo "BondIQ 2.0"
echo "Financial hybrid valuation engine"
echo "Reproducible offline demonstration"
echo "========================================"

echo
echo "[1/5] Verify frozen artifacts and reference data"

python - <<'PY'
import hashlib
from pathlib import Path

expected = {
    "artifacts/bondiq.joblib":
        "65d20783df5812f670aa1a136ba73478"
        "c2b41b7224693a2d79c030192706e42e",

    "artifacts/bondiq_v2.joblib":
        "0311be4a57f3b32e7abb8f3e21242557c7"
        "027d6390507556aa6006c1a7889d30",

    "data/bond_sample.parquet":
        "51bc8ae000a8a91748e7cefdb87681b65"
        "cf02943ecd78eda3305d2fc56c62fc6"
}

for path, digest in expected.items():

    actual = hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

    if actual != digest:
        raise ValueError(
            f"Fingerprint mismatch: {path}"
        )

    print("Verified:", path)

PY

echo
echo "[2/5] Run complete correctness and regression suite"

python -m pytest tests/ -q

echo
echo "[3/5] Execute single-instrument V2 valuation"

python -m bondiq.cli_v2 value \
    --bond 00077TAA2 \
    --date 2022-02-07

echo
echo "[4/5] Execute batch valuation using both versions"

python -m bondiq.cli batch \
    --input data/sample_requests.csv \
    --output "$WORK/v1.json"

python -m bondiq.cli_v2 batch \
    --input data/sample_requests.csv \
    --output "$WORK/v2.json"

echo
echo "[5/5] Verify valuation invariants"

python - "$WORK/v1.json" "$WORK/v2.json" <<'PY'
import json
import math
import sys

from pathlib import Path
from collections import Counter


def reject_constant(value):
    raise ValueError(
        f"Invalid JSON constant: {value}"
    )


def load(path):

    return json.loads(
        Path(path).read_text(),
        parse_constant=reject_constant
    )


v1 = load(sys.argv[1])
v2 = load(sys.argv[2])

assert len(v1) == len(v2) == 5

for a, b in zip(v1, v2):

    assert a["cusip_id"] == b["cusip_id"]

    assert (
        a["valuation_date"]
        == b["valuation_date"]
    )

    assert b["model"] == "GatedHybrid"

    assert b["nominal_coverage"] == 0.9

    assert isinstance(b["warnings"], list)

    assert b["status"] in {
        "OK", "WARNING", "ABSTAIN"
    }

    price = b["estimated_price"]
    lower = b["lower_bound"]
    upper = b["upper_bound"]

    if b["status"] == "ABSTAIN":

        assert price is None
        assert lower is None
        assert upper is None

    else:

        assert all(
            math.isfinite(x)
            for x in [price, lower, upper]
        )

        assert 0 <= lower <= price <= upper

        assert b["uncertainty_scale"] > 0

        assert b["previous_date"] < (
            b["valuation_date"]
        )

    print()
    print("Bond:", b["cusip_id"])
    print("Date:", b["valuation_date"][:10])

    print(
        "V1:",
        a["estimated_price"],
        [a["lower_bound"], a["upper_bound"]]
    )

    print(
        "V2:",
        price,
        [lower, upper]
    )

    print("Method:", b["valuation_method"])
    print("Status:", b["status"])
    print("Warnings:", b["warnings"])


counts = Counter(
    row["status"] for row in v2
)

assert counts == {
    "OK": 1,
    "WARNING": 1,
    "ABSTAIN": 3
}

print()
print("V2 status counts:", dict(counts))
print("All demonstration invariants passed.")
PY

echo
echo "BondIQ 2.0 demonstration completed successfully."
