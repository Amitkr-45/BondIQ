# BondIQ 2.0

### Financially Informed Illiquid Bond Valuation and Risk-Adaptive Uncertainty Calibration

Yubi Engineering Campus Challenge  
Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

**Author:** Amit Kumar | IIT Delhi

## Overview

BondIQ is a CPU-based historical corporate bond valuation engine
that estimates prices when recent transaction information is
unavailable.

BondIQ V2 combines financial sensitivity modelling, selective
machine learning residual correction, market-risk adaptation,
instrument-specific uncertainty scaling, and explicit reliability
policies.

It supports single-instrument and portfolio valuation through
a command-line interface with structured JSON responses.

The original BondIQ V1 implementation remains available as a
verified comparison baseline.

## Highlights

Independent holdout: 1,000 previously unseen bond identifiers,
590,892 historical observations, and 311,766 valuation requests.

| Metric | Final result |
|---|---:|
| Overall MAE reduction vs persistence | 6.26% |
| MAE reduction vs persistence, gaps >=30 days | 30.54% |
| MAE reduction vs persistence, gaps >=90 days | 34.44% |
| MAE reduction vs V1, gaps >=30 days | 18.63% |
| Interval width reduction vs V1, gaps >=90 days | 45.85% |
| Winkler improvement vs V1, gaps >=90 days | 31.18% |
| Empirical coverage, served gaps >=90 days | 92.90% |
| Overall service availability | 99.984% |
| 100,000-request inference speedup vs V1 | 2.02x |
| Sustained V2 inference throughput | 448,709 requests/s |
| Automated tests | 141 passed |
| V2 model artifact | 88,394 bytes |

Accuracy and uncertainty results use the frozen independent
holdout. Performance results use controlled local benchmarks
on the separate recent research population.

## Quick start

### Docker

From the repository root:

```bash
docker build -t bondiq:v2 . && docker run --rm --network none bondiq:v2
```

The demonstration verifies artifact and reference fingerprints,
runs all 141 tests, executes single and batch valuations,
and validates JSON and numerical invariants.

Measured Linux ARM64 results:

- Cached Docker build: 14.960 seconds.
- Network-disabled demonstration: 8.553 seconds.
- All 141 tests passed.

The initial build requires access to the base image and Python
dependencies. Runtime requires no external network services.

Additional cross-platform validation:

| Platform | Build | Offline demonstration | Tests |
|---|---:|---:|---:|
| Linux ARM64, uncached | 62.520 s | 8.507 s | 141 passed |
| Linux AMD64, Apple Silicon host | 101.430 s | 19.891 s | 141 passed |

The ARM64 uncached build reinstalls dependencies but reuses
the available base image. AMD64 execution validates
compatibility through cross-architecture execution, not
native x86-64 performance.

### Local execution

Tested Python version: 3.11.9.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/run_demo_v2.sh
```

The complete local demonstration took 8.886 seconds after
dependency installation.

## Usage

### Single-instrument valuation

```bash
PYTHONPATH=src python -m bondiq.cli_v2 value \
    --bond 00077TAA2 \
    --date 2022-02-07
```

Selected fields from the actual output record:

```json
{
  "cusip_id": "00077TAA2",
  "previous_date": "2022-01-04T00:00:00.000",
  "days_since_trade": 34,
  "estimated_price": 105.517348625502,
  "lower_bound": 104.006202090442,
  "upper_bound": 107.028495160563,
  "nominal_coverage": 0.9,
  "valuation_method": "FinancialHybrid",
  "hybrid_used": true,
  "status": "WARNING",
  "warnings": ["STALE_PRICE"]
}
```

Prices are expressed per 100 units of face value.

This is an inferred historical valuation, not an independently
verified fair-value observation.

### Portfolio valuation

```bash
PYTHONPATH=src python -m bondiq.cli_v2 batch \
    --input data/sample_requests.csv \
    --output /tmp/bondiq_v2_valuations.json
```

The output path must not already exist.

Input CSV:

```csv
cusip_id,valuation_date
00077TAA2,2022-02-07
UNKNOWN_BOND,2024-01-01
```

### Custom target histories

The target dataset can be supplied independently of the
verified market-reference panel.

```bash
PYTHONPATH=src python -m bondiq.cli_v2 \
    --data data/evaluation/v2_holdout_bonds.parquet \
    --reference data/bond_sample.parquet \
    batch \
    --input /path/to/requests.csv \
    --output /path/to/valuations.json
```

Use requests corresponding to the target dataset.

The model artifact and reference fingerprints are verified
before deserialization. Only load trusted Joblib artifacts.

## Architecture

```mermaid
flowchart TD
    A[Bond identifier and valuation date] --> B[Historical feature store]
    B --> C[Eligibility checks]
    C --> D[Market and financial factors]
    D --> E[Duration-convexity estimator]
    E --> F{Gap >= 4 days?}
    F -->|Yes| G[Residual gradient boosting]
    F -->|No| H[Structural estimate]
    G --> I[Final point estimate]
    H --> I
    J[Market risk and instrument sensitivity] --> K[Normalized prediction interval]
    I --> K
    K --> L[Numerical checks and reliability policy]
    L --> M[Structured JSON response]
```

The system separates model training, calibration and inference.
No fitting or recalibration occurs during valuation requests.

## Mathematical approach

Let s be the last observation date strictly before valuation
date t, P_s the last observed clean price, and g = t-s the
calendar-day observation gap.

### 1. Financial market factors

Median consecutive-session log-price and yield changes are
computed from a 500-bond reference panel.

Only intervening sessions strictly between s and t contribute
to cumulative price and yield movement.

Prefix sums and binary search support efficient aggregation.

### 2. Duration-convexity estimate

Using modified duration D and convexity C:

$$
P_{DC}=P_s\left(1-D\Delta y+\frac12 C(\Delta y)^2\right).
$$

The calculation approximates sensitivity to a common
reference-panel yield movement.

When the financial inputs or approximation are invalid,
the engine falls back to duration-only or market-adjusted
persistence, as applicable.

### 3. Selective machine learning correction

A histogram gradient boosting regressor learns residual
price errors using 20 historical, market and financial features.

$$
\widehat P_t=P_{DC}+h(x)\mathbf{1}_{g\geq4}.
$$

Here P_DC denotes the selected structural estimate, including
fallbacks. Invalid ML corrections revert to that estimate.

The four-day gate was selected using development evidence
before the independent holdout evaluation.

### 4. Risk-adaptive uncertainty

The positive uncertainty scale is:

$$
a(x)=g^{0.35}m_t b_s.
$$

The market multiplier m_t is based on a trailing mean of
daily median absolute reference-bond log returns, normalized
using pre-2018 reference history and clipped to [0.5, 2.5].

Only risk information strictly earlier than t is used.

The instrument multiplier is:

$$
b_s=\operatorname{clip}
\left(\sqrt{\frac{D}{5}\frac{P_s}{100}},0.5,2\right).
$$

Unavailable risk components use neutral fallback multipliers.

Calibration residuals are normalized by a(x):

$$
r_i=\frac{|P_i-\widehat P_i|}{a(x_i)}.
$$

For nominal coverage 1-alpha, the conformal-style quantile
uses corrected rank ceil((n+1)(1-alpha)).

The frozen quantile is 1.2912240669445938.

The prediction interval is:

$$
[\max(0,\widehat P_t-qa(x)),\widehat P_t+qa(x)].
$$

Coverage is evaluated empirically because exchangeability
is not established for this financial dataset.

## Data and evaluation methodology

Source: Open Source Bond Asset Pricing corporate bond panel.

| Population | Bonds | Historical rows | Purpose |
|---|---:|---:|---|
| Original reference | 500 | 336,653 | Market factors |
| Historical research | 1,000 | 345,599 | Training and calibration |
| Recent research | 2,000 | 1,308,121 | Model selection and stress testing |
| Final reserved holdout | 1,000 | 590,892 | Independent evaluation |

The expanded populations exclude all 800 instruments sampled
during the original V1 development and evaluation process.

V2 training: 303,800 requests before 2018.

V2 calibration: 40,704 requests during 2018-2021.

Recent research and final evaluation: 2022-2025.

The original V1 holdout informed V2 development and is
therefore not independent validation evidence for V2.

The fresh V2 holdout was excluded from training, calibration,
reference construction and model selection.

Only 0.67% of final requests have observation gaps of at
least 30 days, motivating separate staleness-stratified
evaluation.

The candidate and evaluation protocol were committed before
final holdout performance was examined.

## Final independent holdout

All three estimators served 311,716 of 311,766 requests.

| Estimator | MAE | RMSE | Coverage (%) | Winkler |
|---|---:|---:|---:|---:|
| Persistence | 0.50330 | 0.89095 | 90.58 | 3.85297 |
| BondIQ V1 | 0.48553 | 0.82730 | 90.78 | 3.73732 |
| BondIQ V2 | 0.47179 | 0.79265 | 94.77 | 3.51021 |

### Accuracy by staleness

| Minimum gap | Served | Persistence MAE | V1 MAE | V2 MAE |
|---|---:|---:|---:|---:|
| 7 days | 13,841 | 1.47411 | 1.28493 | 1.11716 |
| 14 days | 5,272 | 2.01060 | 1.74454 | 1.45303 |
| 30 days | 2,027 | 2.57115 | 2.19467 | 1.78586 |
| 60 days | 883 | 3.15995 | 2.66723 | 2.05727 |
| 90 days | 493 | 3.44771 | 2.77711 | 2.26016 |

### Uncertainty efficiency

| Gap | V1 coverage | V2 coverage | Width reduction | Winkler improvement |
|---|---:|---:|---:|---:|
| Overall | 90.78% | 94.77% | -10.32% | 6.08% |
| >=7 days | 93.65% | 93.72% | 17.67% | 15.96% |
| >=30 days | 96.00% | 93.64% | 37.95% | 26.74% |
| >=90 days | 97.36% | 92.90% | 45.85% | 31.18% |

Overall intervals are wider and conservative. Long-gap
intervals are narrower but have lower coverage than V1,
while remaining above the nominal target among served requests.

### Annual empirical coverage

| Year | V1 | V2 |
|---|---:|---:|
| 2022 | 83.99% | 94.45% |
| 2023 | 88.96% | 95.31% |
| 2024 | 94.06% | 94.90% |
| 2025 | 94.81% | 94.41% |

### Paired statistical analysis

A 2,000-repetition bond-level bootstrap estimates uncertainty
in paired V2-minus-V1 metric differences.

For the primary >=30-day comparison:

- MAE difference: -0.408809.
- 95% bootstrap interval: [-0.519792, -0.301760].
- Winkler difference: -4.578657.
- 95% bootstrap interval: [-5.355203, -3.702108].

Both intervals favour V2 under the bond-resampling assumptions.

Issuer dependence and market-wide dependence are not fully
captured by this procedure.

## Controlled masked-trade stress test

The same 500 research instruments and target dates were
evaluated under progressively masked historical observations.

| Horizon | V1 MAE | V2 MAE | V2 coverage |
|---|---:|---:|---:|
| Natural | 0.40913 | 0.40807 | 93.4% |
| 7 days | 0.73284 | 0.67694 | 95.6% |
| 30 days | 1.39347 | 1.34875 | 95.2% |
| 90 days | 2.08477 | 2.00445 | 92.6% |

At the 90-day masking horizon, V2 reduces interval width
by 42.21% and Winkler score by 29.09% relative to V1.

This selected, previously well-observed cohort is not
representative of every naturally illiquid instrument.

## Reliability policy

| Status | Meaning |
|---|---|
| OK | Numerical valuation without triggered warnings |
| WARNING | Valuation with reliability qualifications |
| ABSTAIN | No numerical valuation returned |

Missing history, unsupported dates, observation gaps above
365 calendar days and invalid numerical results cause abstention.

Warnings include staleness, insufficient market information,
possible maturity and financial-model fallbacks.

The bundled reference panel supports calibrated historical
valuation dates from 2022-01-01 through 2025-11-28.

On the final holdout, 50 requests were rejected because
the observation gap exceeded 365 days.

For >=90-day requests, service availability is 90.79%.
Coverage among served requests is 92.90%, but coverage across
all requests including abstentions is 84.35%.

## Performance

Apple ARM64, 10 logical CPUs, Python 3.11.9,
NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1.

Median warm inference over seven repetitions with 1,308,121
target-history rows and identical inputs for both engines:

| Batch size | V1 inference | V2 inference |
|---|---:|---:|
| 1 | 43.31 ms | 44.54 ms |
| 100 | 48.53 ms | 52.31 ms |
| 1,000 | 49.13 ms | 51.85 ms |
| 10,000 | 73.45 ms | 61.83 ms |
| 100,000 | 343.16 ms | 169.65 ms |

At 100,000 requests, inference is 2.02x faster.
Including identical compact JSON serialization methods,
total latency decreases from 465.46 ms to 338.94 ms.

Increasing V2 batch size from 10,000 to 100,000 increases
total latency approximately 4.31x.

Three full-workload repetitions over 644,667 requests
in 50,000-request chunks achieve median V2 throughput
of approximately 448,709 requests/s, excluding serialization.

The combined benchmark process peaks at 1,375.36 MiB RSS.
This includes both engines and is not isolated V2 memory.

Small-batch latency is slightly worse than V1.

CPU profiling identifies historical as-of joins and identifier
factorization as remaining bottlenecks. Proposed improvements
include persistent instrument-specific predecessor indices
and more compact or columnar output serialization.

These are local benchmarks, not network-service SLAs.

## Correctness

```bash
PYTHONPATH=src python -m pytest tests/ -q
```

141 automated tests cover mathematical formulas, temporal
exclusion, fallback behaviour, batch ordering, invalid
inputs, numerical overflow isolation, artifact integrity,
serialization and read-only concurrent inference.

The V2 engine reproduced development predictions across
644,667 requests, including 125 abstentions, with zero
observed maximum point-prediction difference on served rows.

## Repository structure

- `src/bondiq/financial.py`: financial factors and gated prediction.
- `src/bondiq/inference_v2.py`: V2 valuation engine.
- `src/bondiq/cli_v2.py`: V2 command-line interface.
- `src/bondiq/inference.py`: original V1 engine.
- `artifacts/`: frozen fitted models and metadata.
- `tests/`: automated correctness and regression tests.
- `research_v2/`: research code, manifests and aggregate results.
- `experiments/16_final_v2_holdout.py`: frozen final evaluator.
- `benchmarks/benchmark_v2.py`: comparative performance benchmark.
- `scripts/run_demo_v2.sh`: reproducible demonstration.
- `docs/`: technical documentation and AI assistance audit.

## Reproducibility

See [V2 reproducibility](docs/V2_REPRODUCIBILITY.md).

The final evaluation dataset is included under
`data/evaluation/v2_holdout_bonds.parquet`.

Aggregate results are stored under
`research_v2/results/final_v2_holdout/`.

The V2 scientific freeze commit is:

`0b3d0aecae8dc9253d4744e742e06ebd21e13bf7`

Tagged `v2-candidate-frozen`.

No retraining or recalibration was performed after the
independent holdout evaluation.

## Limitations

- Transaction-derived observed prices are proxies for latent fair value.
- Trading gaps are proxies for information staleness, not direct liquidity measures.
- The dataset contains historical US corporate bonds.
- Issuer-level independence is not established.
- Dependence and nonstationarity limit formal conformal guarantees.
- Overall prediction intervals are conservative.
- Extreme staleness increases abstention rates.
- Cold-start instruments without historical prices are unsupported.
- The fixed reference panel does not provide live market valuations.
- Coupon schedules and contractual cash flows are not modelled.
- Retrospective data availability may differ from live availability.

## Data attribution

Open Source Bond Asset Pricing CorporateBonds dataset,
licensed under CC BY 4.0.

https://huggingface.co/datasets/OpenBondAssetPricing/CorporateBonds

Dickerson, Robotti and Rossetti (2026).
The Corporate Bond Factor Replication Crisis. Working paper.

https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6088966

See [dataset documentation](data/README.md).

## AI assistance

ChatGPT assisted with mathematical design, implementation,
tests, debugging, experiments and documentation.

Actual errors, technical diagnoses, corrections and regression
evidence are recorded in [AI Assistance Log](docs/AI_ASSISTANCE_LOG.md).
