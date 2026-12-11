import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

start = time.perf_counter()

source = json.loads(
    Path("source_metadata.json").read_text()
)

manifest_path = Path(
    "datasets/partition_manifest.json"
)

manifest = json.loads(
    manifest_path.read_text()
)

assert manifest["source_sha256"] == source["sha256"]
assert manifest["source_revision"] == source["revision"]

OUTPUT = Path("datasets/v2")

if OUTPUT.exists():
    raise FileExistsError(
        "Extracted partitions already exist."
    )

partitions = manifest["partitions"]

COLUMNS = [
    "cusip_id",
    "trd_exctn_dt",
    "pr",
    "ytm",
    "credit_spread",
    "bond_maturity",
    "mod_dur",
    "convexity",
    "trade_count",
    "qvolume",
    "bond_age",
    "bond_amt_outstanding",
    "ff12num"
]

selected_ids = sorted(
    bond
    for ids in partitions.values()
    for bond in ids
)

assert len(selected_ids) == 4000
assert len(set(selected_ids)) == 4000

pf = pq.ParquetFile(source["local_path"])

id_type = pf.schema_arrow.field("cusip_id").type

selected_arrow = pa.array(
    selected_ids,
    type=id_type
)

partition_sets = {
    name: set(ids)
    for name, ids in partitions.items()
}

parts = {
    name: []
    for name in partitions
}

raw_counts = {
    name: 0
    for name in partitions
}

print("Extracting complete instrument histories...")
print("=" * 65)

for group in range(pf.num_row_groups):

    table = pf.read_row_group(
        group,
        columns=COLUMNS
    )

    mask = pc.is_in(
        table["cusip_id"],
        value_set=selected_arrow
    )

    filtered = table.filter(mask)

    df = filtered.to_pandas()

    df["trd_exctn_dt"] = pd.to_datetime(
        df["trd_exctn_dt"],
        errors="coerce"
    )

    for name, ids in partition_sets.items():

        subset = df[
            df["cusip_id"].isin(ids)
        ].copy()

        raw_counts[name] += len(subset)

        subset = subset.dropna(
            subset=[
                "cusip_id",
                "trd_exctn_dt",
                "pr"
            ]
        )

        subset = subset[
            np.isfinite(subset["pr"])
            & (subset["pr"] > 0)
        ].copy()

        if len(subset):
            parts[name].append(subset)

    print(
        f"Group {group:02d}: "
        f"source={len(table):,}, "
        f"selected={len(filtered):,}",
        flush=True
    )

    del table, mask, filtered, df

inventory = pd.read_parquet(
    "datasets/bond_inventory.parquet"
)

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(8 * 1024**2), b""
        ):
            digest.update(block)

    return digest.hexdigest()

metadata = {
    "source_revision": source["revision"],
    "source_sha256": source["sha256"],
    "partition_manifest_sha256":
        sha256_file(manifest_path),
    "holdout_status": "reserved_not_evaluated",
    "partitions": {}
}

print("\nEXTRACTION VALIDATION")
print("=" * 65)

with tempfile.TemporaryDirectory(
    dir="datasets"
) as temporary:

    stage = Path(temporary) / "v2"
    stage.mkdir()

    for name, ids in partition_sets.items():

        expected = int(
            inventory.loc[
                inventory["cusip_id"].isin(ids),
                "observations"
            ].sum()
        )

        assert raw_counts[name] == expected, (
            f"Incomplete extraction: {name}"
        )

        df = pd.concat(
            parts.pop(name),
            ignore_index=True
        )

        df = df.sort_values(
            ["cusip_id", "trd_exctn_dt"]
        ).reset_index(drop=True)

        assert not df.duplicated(
            ["cusip_id", "trd_exctn_dt"]
        ).any(), f"Duplicate bond-date pairs: {name}"

        observed_ids = set(df["cusip_id"])

        assert observed_ids.issubset(ids)

        missing_ids = ids - observed_ids

        assert not missing_ids, (
            f"Bonds lost during validation: {name}"
        )

        assert np.isfinite(df["pr"]).all()
        assert (df["pr"] > 0).all()

        path = stage / f"{name}.parquet"

        df.to_parquet(
            path,
            index=False,
            compression="snappy"
        )

        previous_date = (
            df.groupby("cusip_id")["trd_exctn_dt"]
            .shift(1)
        )

        gaps = (
            df["trd_exctn_dt"] - previous_date
        ).dt.days

        eligible = (
            (df["trd_exctn_dt"] >= "2022-01-01")
            & previous_date.notna()
        )

        info = {
            "file": path.name,
            "bonds": len(observed_ids),
            "source_rows": expected,
            "valid_rows": len(df),
            "filtered_rows": expected - len(df),
            "eligible_evaluation_rows":
                int(eligible.sum()),
            "eligible_evaluation_bonds":
                int(df.loc[eligible, "cusip_id"].nunique()),
            "gap_counts": {
                str(g): int(
                    (eligible & (gaps >= g)).sum()
                )
                for g in [7, 14, 30, 60, 90]
            },
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size
        }

        metadata["partitions"][name] = info

        print("\nPartition:", name)
        print("Bonds:", len(observed_ids))
        print("Expected source rows:", expected)
        print("Extracted source rows:", raw_counts[name])
        print("Valid rows:", len(df))
        print("Filtered rows:", expected - len(df))

        print(
            "Eligible evaluation rows:",
            info["eligible_evaluation_rows"]
        )

        print(
            "Eligible evaluation bonds:",
            info["eligible_evaluation_bonds"]
        )

        for gap, count in info["gap_counts"].items():
            print(f"Gaps >= {gap} days: {count}")

        print(
            "File size (MiB):",
            round(path.stat().st_size / 1024**2, 2)
        )

        print("SHA256:", info["sha256"])

        del df, previous_date, gaps, eligible

    (stage / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    stage.rename(OUTPUT)

print("\nAll partitions extracted successfully.")
print("Output directory:", OUTPUT)
print("Elapsed seconds:", round(time.perf_counter() - start, 2))
print("Reserved holdout has not been evaluated.")
