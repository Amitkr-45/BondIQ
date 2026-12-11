import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261211

N_RECENT = 2000
N_HISTORICAL = 1000
N_HOLDOUT = 1000

CUTOFF = pd.Timestamp("2022-01-01")

OUTPUT = Path("datasets/partition_manifest.json")

if OUTPUT.exists():
    raise FileExistsError(
        "Partition already reserved. Do not overwrite."
    )

inventory = pd.read_parquet(
    "datasets/bond_inventory.parquet"
)

project = Path.home() / "Desktop" / "BondIQ"

old_dev = pd.read_parquet(
    project / "data/bond_sample.parquet",
    columns=["cusip_id"]
)

old_holdout = pd.read_parquet(
    project / "data/evaluation/holdout_bonds.parquet",
    columns=["cusip_id"]
)

excluded = (
    set(old_dev["cusip_id"])
    | set(old_holdout["cusip_id"])
)

assert len(excluded) == 800

available = inventory[
    ~inventory["cusip_id"].isin(excluded)
    & (inventory["observations"] >= 2)
    & (inventory["first_date"] < inventory["last_date"])
].copy()

recent = available[
    available["last_date"] >= CUTOFF
]

historical = available[
    available["last_date"] < CUTOFF
]

rng = np.random.default_rng(SEED)

recent_candidates = sorted(recent["cusip_id"])
historical_candidates = sorted(historical["cusip_id"])

assert len(recent_candidates) >= N_RECENT + N_HOLDOUT
assert len(historical_candidates) >= N_HISTORICAL

recent_selection = rng.choice(
    recent_candidates,
    size=N_RECENT + N_HOLDOUT,
    replace=False
)

holdout_ids = sorted(
    recent_selection[:N_HOLDOUT].tolist()
)

research_ids = sorted(
    recent_selection[N_HOLDOUT:].tolist()
)

historical_ids = sorted(
    rng.choice(
        historical_candidates,
        size=N_HISTORICAL,
        replace=False
    ).tolist()
)

partitions = {
    "recent_research": research_ids,
    "historical_research": historical_ids,
    "reserved_holdout": holdout_ids
}

all_selected = []

for name, ids in partitions.items():
    assert not set(ids).intersection(excluded)
    all_selected.extend(ids)

assert len(all_selected) == len(set(all_selected))
assert len(all_selected) == 4000

source = json.loads(
    Path("source_metadata.json").read_text()
)

manifest = {
    "seed": SEED,
    "source_revision": source["revision"],
    "source_sha256": source["sha256"],
    "evaluation_start": str(CUTOFF.date()),
    "excluded_original_bonds": len(excluded),
    "holdout_status": "reserved_not_evaluated",
    "partitions": partitions
}

with OUTPUT.open("x") as f:
    json.dump(manifest, f, indent=2)

print("PARTITION SUMMARY")
print("=" * 65)

print("Previously examined bonds:", len(excluded))
print("Recent candidates:", len(recent_candidates))
print("Historical candidates:", len(historical_candidates))

for name, ids in partitions.items():

    summary = inventory[
        inventory["cusip_id"].isin(ids)
    ]

    print()
    print("Partition:", name)
    print("Bonds:", len(ids))

    print(
        "Source observations:",
        int(summary["observations"].sum())
    )

    print(
        "Bonds spanning row groups:",
        int((summary["row_groups"] > 1).sum())
    )

print("\nTotal new bonds:", len(all_selected))
print("Partition overlap: zero")
print("Overlap with original samples: zero")
print("Manifest:", OUTPUT)
print("Fresh holdout identifiers reserved.")
