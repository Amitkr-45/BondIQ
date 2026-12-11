# BondIQ V2 Reproducibility

## 1. Environment

Tested Python version: 3.11.9.

Runtime and test dependencies are pinned in requirements.txt.

The Docker demonstration requires neither training nor access
to the full upstream dataset.

## 2. Offline demonstration

From the repository root:

    docker build -t bondiq:v2 . && docker run --rm --network none bondiq:v2

Observed cached build: 14.960 seconds.
Observed offline runtime: 8.553 seconds.
141 tests passed inside Linux ARM64 Docker.

The initial successful build reused dependency layers.

Additional validation:

    docker build --no-cache -t bondiq:v2-clean .
    docker run --rm --network none bondiq:v2-clean

ARM64 uncached build: 62.520 seconds.
ARM64 offline execution: 8.507 seconds.
Combined: 71.027 seconds.

    docker build --platform linux/amd64 -t bondiq:v2-amd64 .
    docker run --platform linux/amd64 --rm --network none bondiq:v2-amd64

AMD64 build: 101.430 seconds.
AMD64 offline execution: 19.891 seconds.
Combined: 121.321 seconds.

All 141 tests passed on both architectures.

AMD64 compatibility was validated on an Apple Silicon host.
These timings are not native x86-64 performance benchmarks.
The ARM64 uncached build reused the available base image.

## 3. Reproduce final holdout evaluation

The scientific freeze predates the final holdout evaluation.

Commit:

0b3d0aecae8dc9253d4744e742e06ebd21e13bf7

Tag:

v2-candidate-frozen

The evaluator requires this commit and a clean working tree.

From the final repository root, using the pinned Python
environment:

    ROOT="$PWD"
    WORK=$(mktemp -d)

    git worktree add --detach "$WORK/frozen" \
        0b3d0aecae8dc9253d4744e742e06ebd21e13bf7

    (
        cd "$WORK/frozen"

        PYTHONPATH=src python experiments/16_final_v2_holdout.py \
            --holdout "$ROOT/data/evaluation/v2_holdout_bonds.parquet" \
            --output "$WORK/final_results"
    )

The evaluator verifies the frozen commit, fitted artifacts,
reference panel, holdout fingerprint, partition separation,
request ordering and interval invariants.

Expected evaluation population:

- 590,892 historical observations.
- 1,000 distinct instruments.
- 311,766 valuation requests.
- 311,716 commonly served requests.
- 50 abstentions.

Expected V2 overall MAE: approximately 0.47179.
Expected V2 overall empirical coverage: approximately 94.76928%.
Expected V2 >=30-day MAE: approximately 1.78586.
Expected V2 >=90-day MAE: approximately 2.26016.

Small floating-point differences may occur across architectures.

The output directory contains metrics, paired comparisons,
bootstrap intervals, metadata, warning counts and per-request
predictions.

Preserved aggregate results are in:

research_v2/results/final_v2_holdout/

## 4. Expanded research provenance

Upstream dataset:

https://huggingface.co/datasets/OpenBondAssetPricing/CorporateBonds

Pinned repository revision:

a287eef0d09d12bd37d9d176fb9e39d6389b6e8a

Source object:

daily/daily_panel/stage1_daily_panel_2026.parquet

Source SHA-256:

1972c1be8c717b1234412175ea90cbfb5e7c1d01375e0956585e5cc4568beb29

Partition seed: 20261211.

The partition manifest contains exact instrument identifiers.

Archived experimental scripts:

research_v2/scripts/01_download_source.py
research_v2/scripts/02_inventory_source.py
research_v2/scripts/03_partition_bonds.py
research_v2/scripts/04_extract_partitions.py
research_v2/scripts/05_frozen_generalization.py
research_v2/scripts/06_duration_experiment.py
research_v2/scripts/07_adaptive_sensitivity.py
research_v2/scripts/08_financial_hybrid.py
research_v2/scripts/09_risk_calibration.py
research_v2/scripts/10_financial_parity.py
research_v2/scripts/11_engine_v2_parity.py
research_v2/scripts/12_masked_stress_v2.py

These files preserve the original experimental implementations.

They were executed in an external research workspace and
contain original workspace paths and stage-specific freeze
checks. Replaying the complete training and development
sequence requires recreating the workspace and corresponding
repository states.

They are research provenance, not a verified portable
one-command training pipeline.

The full upstream dataset and expanded training/research
Parquet files are not bundled.

The original reference sample and both final evaluation
datasets are bundled with their fingerprints.

## 5. Performance reproduction

The controlled benchmark requires the reconstructed recent
research dataset and original generalization predictions.

    PYTHONPATH=src python benchmarks/benchmark_v2.py \
        --research-root /path/to/research-workspace

Recorded trial measurements and CPU profiles are available in:

research_v2/results/benchmark_v2/

The benchmark uses identical inputs for both engines,
seven repetitions for latency measurements, and three
full-workload repetitions.

## 6. Frozen artifact integrity

V2 artifact SHA-256:

0311be4a57f3b32e7abb8f3e21242557c7027d6390507556aa6006c1a7889d30

Reference dataset SHA-256:

51bc8ae000a8a91748e7cefdb87681b65cf02943ecd78eda3305d2fc56c62fc6

Final holdout SHA-256:

59917c1587ed58f8fbdabb89313705a438fdf08e853b6cc2597bd1a6fed9f2a4

The artifact metadata retains its original pre-holdout state.
Final evaluation metadata records the subsequent completed
holdout evaluation.

No model fitting or calibration occurred after the freeze.

Only load trusted Joblib artifacts.

## 7. Evolution from V1 to V2

The original V1 holdout results informed subsequent V2
research. In particular, weaker extreme-staleness
performance motivated improved financial modelling and
uncertainty calibration.

The original V1 holdout is therefore not treated as
independent validation evidence for V2.

A fresh 1,000-bond holdout, disjoint from the original
800 V1 instruments and expanded research populations,
was reserved for final V2 evaluation.

The V2 candidate and evaluation protocol were committed
before examining this new holdout's prediction errors.

No model selection, fitting or recalibration was performed
using its outcomes.
