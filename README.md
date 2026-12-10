# BondIQ

### Liquidity-Aware Bond Valuation and Adaptive Uncertainty Calibration

Yubi Engineering Campus Challenge
Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

**Author:** Amit Kumar | IIT Delhi

## Overview

BondIQ is a CPU-based financial inference engine for estimating
the clean price of infrequently traded corporate bonds.

It combines historical bond observations, intervening market
movements, machine learning alternatives, and staleness-aware
conformal prediction intervals.

The system supports arbitrary-date historical valuations,
single and batch requests, structured JSON output, explicit
reliability warnings, and abstention when information is
insufficient.

## Key results

Final bond-disjoint holdout: 32,638 observations from 74
evaluation bonds excluded from model fitting and selection.

| Metric | Result |
|---|---:|
| Overall MAE reduction vs persistence | 4.49% |
| MAE reduction for gaps >= 7 days | 21.23% |
| MAE reduction for gaps >= 14 days | 24.48% |
| MAE reduction for gaps >= 30 days | 24.69% |
| Overall empirical interval coverage | 92.84% |
| Coverage for served gaps >= 30 days | 94.53% |
| Holdout requests served | 99.9877% |
| Automated tests | 100 passed |
| Feature parity comparisons | 5,378,448 |
| Raw prediction parity comparisons | 386,516 |
| Warm 10,000-request batch latency | 148.36 ms |
| Warm batch throughput | 67,406 requests/s |
| Docker build and offline demonstration | 88.14 seconds |

All coverage values refer to nominal 90% prediction intervals.
The reported holdout accuracy and coverage metrics are conditional
on service unless otherwise specified.

## Quick start

### Recommended: Docker

From the repository root, execute:

```bash
docker build -t bondiq:1.0 . && docker run --rm --network none bondiq:1.0
```

The demonstration verifies the frozen model artifact, runs
100 automated tests, executes sample batch valuations, and
checks financial and JSON output invariants.

Measured Linux ARM64 environment:

- Initial Docker build: 84.41 seconds.
- Network-disabled execution: 3.728 seconds.
- All 100 tests passed.

The initial image build requires internet connectivity to
download dependencies and the base image. The resulting image
requires no network connection for inference or testing.

Linux x86-64 compatibility has not been independently verified.

### Local Python execution

Python 3.11.9 is the tested version.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/run_demo.sh
```

The local demonstration completed in 3.661 seconds after
dependency installation on the development MacBook Air.

## Example usage

### Single valuation

```bash
PYTHONPATH=src python -m bondiq.cli value \
    --bond 00077TAA2 \
    --date 2022-02-07
```

Selected fields from the actual output:

```json
{
  "cusip_id": "00077TAA2",
  "model": "MarketPersistence",
  "estimated_price": 102.952649182471,
  "lower_bound": 97.65962534744,
  "upper_bound": 108.245673017503,
  "nominal_coverage": 0.9,
  "days_since_trade": 34,
  "status": "WARNING",
  "warnings": ["STALE_PRICE"]
}
```

Prices are quoted per 100 units of face value.

This is an inferred valuation on a date without an observed
target-bond transaction, not a verified fair-value label.

### Machine learning alternative

```bash
PYTHONPATH=src python -m bondiq.cli value \
    --bond 00077TAA2 \
    --date 2022-02-07 \
    --model MarketBoost
```

Supported estimators:

- Persistence
- HistoricalBoost
- MarketPersistence (default)
- MarketBoost

### Batch valuation

```bash
PYTHONPATH=src python -m bondiq.cli batch \
    --input data/sample_requests.csv \
    --output results/sample_valuations.json
```

Input CSV schema:

```csv
cusip_id,valuation_date
00077TAA2,2022-02-07
UNKNOWN_BOND,2024-01-01
```

## System architecture

```mermaid
flowchart TD
    A[Bond identifier and valuation date] --> B[Input validation]
    B --> C[Historical feature store]
    C --> D[Historical predecessor lookup]
    C --> E[Market prefix-sum features]
    D --> F[Point estimator]
    E --> F
    G[Frozen fitted artifacts] --> F
    F --> H[Staleness-aware conformal interval]
    G --> H
    H --> I[Reliability and numerical checks]
    I --> J[OK / WARNING / ABSTAIN]
    J --> K[Structured JSON response]
```

Training and calibration are separate from inference. Valuation
requests never trigger model fitting or recalibration.

## Mathematical approach

Let s be the last observed date strictly preceding valuation
date t, P_s the last clean price, and g = t - s in calendar days.

For each intervening reference-panel session, estimate market
movement using the median log-price change of bonds observed
on consecutive panel sessions.

The default point estimate is:

$$
\widehat P_t=P_s\exp\left(\sum_{s<d<t}M_d\right).
$$

The alternative ML model predicts a residual price change
using histogram gradient boosting over 16 historical and
market-aware features.

For each point estimator, fit a separate conformal quantile
using normalized calibration residuals:

$$
r_k=\frac{|P_k-\widehat P_k|}{\sqrt{g_k}}.
$$

The prediction interval is:

$$
[\widehat P_t-q\sqrt g,\ \widehat P_t+q\sqrt g].
$$

The lower bound is intersected with the non-negative price
domain. Invalid numerical outputs cause abstention.

See [technical design](docs/DESIGN.md) for details.

## Data and evaluation methodology

Source: Open Source Bond Asset Pricing corporate bond panel.

The bundled development sample contains 336,653 observations
from 500 bond identifiers. Historical feature generation
produces 336,153 usable observations.

| Partition | Dates | Observations |
|---|---|---:|
| Training | 2002-2017 | 152,158 |
| Calibration | 2018-2021 | 87,366 |
| Development evaluation | 2022-2025 | 96,629 |
| Reserved bond-disjoint evaluation | 2022-2025 | 32,638 |

All prediction features use observations strictly earlier
than the valuation date.

Final holdout bond identifiers were excluded from model
training, calibration, model selection, and development
market-reference construction.

The holdout evaluation allows earlier observations of unseen
target instruments and uses the development market panel.

See [data documentation](data/README.md),
[evaluation protocol](docs/EXPERIMENTAL_PROTOCOL.md), and
[model freeze](docs/MODEL_FREEZE.md).

## Final holdout comparison

All four estimators served the same 32,634 observations.
The remaining four were rejected by the maximum-staleness policy.

| Estimator | MAE | RMSE | Coverage (%) | Winkler |
|---|---:|---:|---:|---:|
| Persistence | 0.43739 | 0.77853 | 92.60 | 3.39103 |
| HistoricalBoost | 0.44287 | 0.78307 | 92.15 | 3.41459 |
| **MarketPersistence** | **0.41773** | **0.70318** | 92.84 | **3.25713** |
| MarketBoost | 0.42425 | 0.72332 | 92.29 | 3.29808 |

### Effect of information staleness

| Minimum gap | Paired served observations | Baseline MAE | Default MAE | Improvement |
|---|---:|---:|---:|---:|
| 7 days | 1,241 | 1.52339 | 1.19996 | 21.23% |
| 14 days | 438 | 2.16342 | 1.63371 | 24.48% |
| 30 days | 128 | 3.11903 | 2.34898 | 24.69% |
| 60 days | 36 | 2.61453 | 2.36272 | 9.63% |
| 90 days | 15 | 3.19871 | 3.32065 | -3.81% |

The default estimator is not universally superior. Extreme
staleness remains difficult, and the >=90-day subgroup is small.

### Adaptive versus global uncertainty

Same default point estimator and same served holdout requests:

| Minimum gap | Global coverage | Adaptive coverage |
|---|---:|---:|
| Overall | 92.91% | 92.84% |
| 7 days | 62.69% | 94.52% |
| 14 days | 47.72% | 95.89% |
| 30 days | 35.16% | 94.53% |

For the >=30-day subgroup, the adaptive method reduces the
Winkler score from 30.0080 to 15.7152, while increasing mean
interval width from 2.3190 to 13.2824.

Including abstentions, 121 of 132 requests in this subgroup
receive an interval covering the observed target (91.67%).

### Simulated illiquidity

A matched experiment selected one target per bond from
100 previously active development bonds.

Artificially hiding recent observations created gaps of
7, 30 and 90 days. All target bonds were excluded from the
400-bond reference panel during this experiment.

Default-model MAE decreased by 33.88% relative to persistence
in the 90-day masking scenario.

The adaptive intervals achieved 99% coverage in the 30- and
90-day scenarios, suggesting over-conservatism under this
artificial missingness distribution.

## Reliability policy

| Status | Meaning |
|---|---|
| OK | Valuation produced without triggered warnings |
| WARNING | Valuation produced with reliability qualifications |
| ABSTAIN | No numerical valuation is returned |

The engine checks for insufficient history, unsupported dates,
stale prices, limited market information, possible maturity,
invalid predictions, and numerical interval failures.

Staleness above 365 calendar days causes abstention.

For the bundled dataset, supported calibrated valuation dates
are January 1, 2022 through November 28, 2025.

The engine is a historical inference prototype, not a live
market-data service.

## Performance

Measured on Apple ARM64, 10 logical CPUs, Python 3.11.9,
NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1.

Median warm latency over five repetitions, including JSON:

| Requests | MarketPersistence | MarketBoost |
|---|---:|---:|
| 1 | 14.37 ms | 17.00 ms |
| 1,000 | 27.95 ms | 31.77 ms |
| 10,000 | 148.36 ms | 157.51 ms |

A 10x batch increase produces a 5.31x runtime increase for
MarketPersistence and 4.96x for MarketBoost.

JSON serialization dominates the 10,000-request workload,
representing approximately 73% of default-model component
timings.

Process lifetime peak RSS: 538.53 MiB.
Serialized artifact: 161.36 KiB.
Median engine initialization: 177.97 ms.

These are local in-process benchmarks, not network-service
latency or concurrent production capacity measurements.

## Testing and verification

```bash
PYTHONPATH=src python -m pytest tests/ -q
```

The 100-test suite covers numerical calibration, historical
feature construction, temporal exclusion, request ordering,
batch/single consistency, invalid inputs, missing history,
artifact/data fingerprint checks, interval overflow isolation
and limited concurrent read-only inference.

Feature parity was verified across all 336,153 usable
development observations and 16 features.

Raw prediction parity was verified across 96,629 observations
and four estimators, with zero maximum difference.

## Repository layout

```text
BondIQ/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── requirements.txt
├── src/bondiq/
│   ├── calibration.py
│   ├── evaluation.py
│   ├── features.py
│   ├── market_features.py
│   ├── models.py
│   ├── inference.py
│   └── cli.py
├── tests/
├── scripts/run_demo.sh
├── benchmarks/
├── experiments/
├── artifacts/
├── data/
│   └── evaluation/
├── results/
└── docs/
```

## Reproducing the experiments

Use the pinned Python environment from the repository root.

```bash
PYTHONPATH=src python experiments/11_feature_parity.py
PYTHONPATH=src python experiments/13_prediction_parity.py
PYTHONPATH=src python experiments/14_masked_trades.py
PYTHONPATH=src python benchmarks/benchmark_engine.py
```

These commands reproduce development experiments and may update
their corresponding result files. They do not overwrite the
frozen fitted artifact.

The fitting procedure is available in
`experiments/12_fit_models.py`. Running that script replaces
the fitted artifact, so use a separate working copy for
retraining experiments.

Only load trusted, locally generated Joblib artifacts.

### Reproducing the final holdout

The original evaluation results are in:

`results/holdout_evaluation/`

The full per-request prediction JSON is reproducible but is
excluded from Git because of its size.

To reproduce the evaluation without modifying the submitted
implementation or overwriting the original results, use a
separate Git worktree:

```bash
ROOT="$PWD"
git worktree add --detach ../BondIQ-frozen \
    098ce65cc2e387cba73e87099c8d00e6714ed48b

(
    cd ../BondIQ-frozen
    PYTHONPATH=src python experiments/15_holdout_evaluation.py \
        --holdout "$ROOT/data/evaluation/holdout_bonds.parquet"
)
```

Run this from the repository root with the pinned environment
activated and a non-existing `../BondIQ-frozen` directory.

The evaluation verifies dataset fingerprints and preserves
the frozen artifact without refitting.

## Limitations

- The data represents a limited historical US corporate bond
  sample rather than the entire fixed-income market.
- Trading gaps are proxies for information staleness and
  illiquidity, not direct liquidity measurements.
- Transaction prices are observable evaluation targets, not
  necessarily true fair values.
- The model requires historical observations of the instrument.
- Retrospective data may differ from real-time information
  availability.
- Conformal finite-sample marginal coverage guarantees require
  exchangeability assumptions that financial time series may
  violate.
- Conditional subgroup coverage is measured empirically,
  not guaranteed.
- Extreme staleness can produce conservative intervals or
  weaker point-estimation performance.
- Coupon schedules and contractual cash flows are not modelled;
  this is statistical price inference, not a cash-flow pricer.

## Data attribution

Open Source Bond Asset Pricing CorporateBonds dataset.

Dickerson, Robotti and Rossetti (2026).
The Corporate Bond Factor Replication Crisis. Working paper.
https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6088966

Source dataset license: CC BY 4.0.

See the data README files for source provenance, sampling
details and fingerprints.

## AI assistance

ChatGPT was used as an AI-assisted development tool.
Observed defects, technical diagnoses, corrections and
regression evidence are documented in
[AI_ASSISTANCE_LOG.md](docs/AI_ASSISTANCE_LOG.md).

## Scientific freeze

Pre-holdout implementation commit:

`098ce65cc2e387cba73e87099c8d00e6714ed48b`

Fitted artifact SHA-256:

`65d20783df5812f670aa1a136ba73478c2b41b7224693a2d79c030192706e42e`

No training, recalibration or model selection was performed
after examining the reserved holdout outcomes.
