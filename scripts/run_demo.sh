#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT/src"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo "========================================"
echo "BondIQ: Reproducible offline demonstration"
echo "========================================"

echo
echo "[1/4] Verify frozen model artifact"

python - <<'PY'
import hashlib
from pathlib import Path

expected = (
    "65d20783df5812f670aa1a136ba73478"
    "c2b41b7224693a2d79c030192706e42e"
)

actual = hashlib.sha256(
    Path("artifacts/bondiq.joblib").read_bytes()
).hexdigest()

assert actual == expected, "Artifact fingerprint mismatch"

print("Frozen artifact verified.")
PY

echo
echo "[2/4] Run automated correctness tests"

python -m pytest tests/ -q

echo
echo "[3/4] Execute batch valuation"

python -m bondiq.cli batch \
    --input data/sample_requests.csv \
    --output "$WORK/valuations.json"

echo
echo "[4/4] Verify structured valuation responses"

python - "$WORK/valuations.json" <<'PY'
import json
import sys
import math

from pathlib import Path
from collections import Counter

records = json.loads(
    Path(sys.argv[1]).read_text()
)

assert len(records) == 5

for row in records:

    status = row["status"]

    assert status in (
        "OK", "WARNING", "ABSTAIN"
    )

    price = row["estimated_price"]
    lower = row["lower_bound"]
    upper = row["upper_bound"]

    if status == "ABSTAIN":

        assert price is None
        assert lower is None
        assert upper is None

    else:

        assert all(
            math.isfinite(x)
            for x in [price, lower, upper]
        )

        assert 0 <= lower <= price <= upper

    print(
        row["cusip_id"],
        row["valuation_date"][:10],
        "price=", price,
        "interval=", [lower, upper],
        "status=", status
    )

counts = Counter(
    row["status"] for row in records
)

assert counts == {
    "OK": 1,
    "WARNING": 1,
    "ABSTAIN": 3
}

print("\nStatus counts:", dict(counts))
print("All demonstration invariants passed.")
PY

echo
echo "BondIQ demonstration completed successfully."
