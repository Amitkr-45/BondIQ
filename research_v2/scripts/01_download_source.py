from pathlib import Path
from huggingface_hub import hf_hub_download
import hashlib
import json
import time

REPO = "OpenBondAssetPricing/CorporateBonds"

REVISION = "a287eef0d09d12bd37d9d176fb9e39d6389b6e8a"

FILENAME = "daily/daily_panel/stage1_daily_panel_2026.parquet"

EXPECTED_SHA256 = (
    "1972c1be8c717b1234412175ea90cbfb5"
    "e7c1d01375e0956585e5cc4568beb29"
)

print("Downloading pinned source dataset...", flush=True)

start = time.perf_counter()

path = Path(
    hf_hub_download(
        repo_id=REPO,
        repo_type="dataset",
        filename=FILENAME,
        revision=REVISION,
        local_dir="source"
    )
).resolve()

download_time = time.perf_counter() - start

print("\nVerifying source fingerprint...", flush=True)

digest = hashlib.sha256()

with path.open("rb") as f:
    for block in iter(lambda: f.read(8 * 1024**2), b""):
        digest.update(block)

actual = digest.hexdigest()

assert actual == EXPECTED_SHA256, (
    "Source fingerprint mismatch: " + actual
)

metadata = {
    "repo": REPO,
    "revision": REVISION,
    "source_filename": FILENAME,
    "local_path": str(path),
    "sha256": actual,
    "bytes": path.stat().st_size
}

Path("source_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nSOURCE VERIFICATION")
print("=" * 60)
print("File:", path)
print("Size (GiB):", round(path.stat().st_size / 1024**3, 3))
print("SHA256:", actual)
print("Download seconds:", round(download_time, 2))
print("Source fingerprint verified.")
