import json
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

start = time.perf_counter()

metadata = json.loads(
    Path("source_metadata.json").read_text()
)

pf = pq.ParquetFile(metadata["local_path"])

print("Total source rows:", pf.metadata.num_rows)
print("Total row groups:", pf.num_row_groups)
print("Total source columns:", pf.metadata.num_columns)

parts = []

for group in range(pf.num_row_groups):

    df = pf.read_row_group(
        group,
        columns=["cusip_id", "trd_exctn_dt"]
    ).to_pandas()

    df["trd_exctn_dt"] = pd.to_datetime(
        df["trd_exctn_dt"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["cusip_id", "trd_exctn_dt"]
    )

    summary = (
        df.groupby("cusip_id", observed=True)
        .agg(
            observations=("trd_exctn_dt", "size"),
            first_date=("trd_exctn_dt", "min"),
            last_date=("trd_exctn_dt", "max")
        )
        .reset_index()
    )

    summary["row_group"] = group

    parts.append(summary)

    print(
        f"Group {group:02d}: "
        f"rows={len(df):,}, "
        f"bonds={len(summary):,}",
        flush=True
    )

    del df

group_inventory = pd.concat(parts, ignore_index=True)

inventory = (
    group_inventory.groupby("cusip_id", observed=True)
    .agg(
        observations=("observations", "sum"),
        first_date=("first_date", "min"),
        last_date=("last_date", "max"),
        row_groups=("row_group", "nunique")
    )
    .reset_index()
)

inventory = inventory.sort_values(
    "cusip_id"
).reset_index(drop=True)

inventory.to_parquet(
    "datasets/bond_inventory.parquet",
    index=False
)

group_inventory.to_parquet(
    "datasets/row_group_inventory.parquet",
    index=False
)

print("\nCOMPLETE SOURCE INVENTORY")
print("=" * 65)

print("Distinct bonds:", len(inventory))

print(
    "Total valid identifier/date rows:",
    inventory["observations"].sum()
)

print("First date:", inventory["first_date"].min())
print("Last date:", inventory["last_date"].max())

multiple_groups = inventory["row_groups"] > 1

print(
    "Bonds spanning multiple row groups:",
    multiple_groups.sum()
)

print(
    "Percentage spanning multiple groups:",
    round(multiple_groups.mean() * 100, 4)
)

print("\nROW GROUPS PER BOND")
print(
    inventory["row_groups"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nOBSERVATIONS PER BOND")
print(
    inventory["observations"].describe(
        percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    )
)

recent = inventory[
    (inventory["last_date"] >= "2022-01-01")
    & (inventory["observations"] >= 2)
    & (inventory["first_date"] < inventory["last_date"])
]

print("\nBONDS WITH RECENT OBSERVATIONS:", len(recent))

project = Path.home() / "Desktop" / "BondIQ"

old_samples = {
    "Development": project / "data/bond_sample.parquet",
    "Original holdout":
        project / "data/evaluation/holdout_bonds.parquet"
}

print("\nORIGINAL SAMPLE HISTORY AUDIT")
print("=" * 65)

for name, path in old_samples.items():

    old = pd.read_parquet(
        path,
        columns=["cusip_id"]
    )

    counts = (
        old.groupby("cusip_id")
        .size()
        .rename("sample_observations")
        .reset_index()
    )

    audit = counts.merge(
        inventory,
        on="cusip_id",
        how="left",
        validate="one_to_one"
    )

    assert audit["observations"].notna().all()

    print("\nSample:", name)
    print("Bonds:", len(audit))

    print(
        "Bonds spanning source row groups:",
        (audit["row_groups"] > 1).sum()
    )

    print(
        "Sample rows:", audit["sample_observations"].sum()
    )

    print(
        "Full-source identifier/date rows:",
        audit["observations"].sum()
    )

    print(
        "Difference:",
        (
            audit["observations"]
            - audit["sample_observations"]
        ).sum()
    )

print("\nElapsed seconds:", round(time.perf_counter() - start, 2))

print("Inventory construction completed.")
