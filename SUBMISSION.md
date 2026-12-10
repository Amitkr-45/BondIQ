# Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

**Project:** BondIQ

**Candidate Name:** Amit Kumar

**Institution & Roll Identifier:** IIT Delhi | 2010CS10266

**GitHub Repository Link:** https://github.com/Amitkr-45/BondIQ

**Target Commit Hash:** 098ce65cc2e387cba73e87099c8d00e6714ed48b
(pre-holdout implementation freeze; final submission SHA supplied separately)

## 1. Problem Definition

Infrequently traded bonds lack reliable contemporaneous prices.
Carrying forward the last observed price ignores intervening
market movements, while constant-width uncertainty intervals
can underestimate risk as information becomes stale.

BondIQ estimates historical corporate bond clean prices and
provides empirically evaluated uncertainty intervals, reliability
warnings, and explicit abstention.

## 2. Solution Approach and Use Case

A user supplies a bond identifier and valuation date. BondIQ
retrieves strictly earlier observations, constructs historical
and market features, estimates the price, constructs its
uncertainty interval, and validates the result.

Four estimators are supported: persistence, historical gradient
boosting, market-adjusted persistence, and market-aware gradient
boosting.

Market-adjusted persistence was selected before final evaluation
because its stale-bond accuracy and interpretability outweighed
the ML alternative's small aggregate development advantages.

## 3. User Interface Design

A CLI supports single and CSV-batch requests. JSON responses
include the estimate, nominal 90% prediction interval, previous
price, staleness, market adjustment, status, and warnings.

Statuses are OK, WARNING, and ABSTAIN. Abstentions return null
prices rather than fabricated estimates.

## 4. System Architecture and Technical Approach

Pandas ordered as-of joins implement strict historical predecessor
lookup. Median consecutive-session reference-bond log-price
changes estimate intervening market movement.

The default estimator is P_hat = P_s * exp(R), where P_s is
the last observed price and R is cumulative intervening market
movement. Prefix sums and binary search support efficient range
aggregation.

Histogram gradient boosting provides residual-price estimators
using 12 historical or 16 augmented features.

For staleness g, normalized calibration scores are absolute
prediction errors divided by sqrt(g). The conformal quantile
uses rank ceil((n+1)(1-alpha)). Intervals are P_hat +/- q*sqrt(g),
with separately fitted quantiles for each estimator.

Square-root scaling addresses staleness-dependent uncertainty
without requiring an additional learned error-scale model.

## 5. Invariants, Concurrency and Edge Conditions

Served valuations satisfy strict temporal ordering, finite
outputs, non-negative lower bounds, and ordered interval
endpoints. Missing history, unsupported dates, staleness above
365 days, and invalid numerical outputs trigger abstention.

The 100-test suite covers temporal exclusion, batch ordering,
missing data, calibration ranks, fingerprint validation,
numerical overflow isolation, and limited four-thread read-only
inference consistency.

Feature parity passed across 5,378,448 values. All 386,516
raw prediction comparisons matched exactly.

## 6. Empirical Benchmarks and Performance Metrics

The CC BY 4.0 Open Source Bond Asset Pricing sample contains
336,653 observations from 500 US corporate bonds. Training
uses 2002-2017, calibration 2018-2021, and development
evaluation 2022-2025.

The frozen bond-disjoint holdout contains 32,638 eligible
observations from 74 unseen bond identifiers with prior history.

On 32,634 served requests, default MAE was 0.41773 versus
0.43739 for persistence. Overall empirical coverage was 92.84%.

For gaps >=30 days, MAE decreased 24.69%. Adaptive coverage
improved from 35.16% to 94.53%, and Winkler score decreased
from 30.0080 to 15.7152.

Four requests abstained. For >=90-day gaps, MAE worsened
3.81% across 15 served observations.

A 100-bond artificial masking experiment reduced 90-day
MAE by 33.88% relative to persistence, but produced
conservative 99% coverage.

Environment: Apple ARM64, 10 logical CPUs, macOS, Python
3.11.9, NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1.

Median warm latency including JSON: 14.37 ms for one
request and 148.36 ms for 10,000 requests, equivalent to
67,406 requests/s. Process lifetime peak RSS: 538.53 MiB.

Linux ARM64 Docker build plus offline demonstration:
88.14 seconds; all 100 tests passed.

## 7. Trade-Off Analysis and Scalability Limits

Increasing batch size from 1,000 to 10,000 increased default
runtime 5.31x. JSON serialization accounts for approximately
73% of large-batch component timings.

Proposed remediation includes eliminating redundant JSON
conversions, caching prefix sums, persistent historical indices,
partitioned storage, and bounded-memory batch processing.

The limited historical sample, trading-gap liquidity proxy,
unobserved fair values, and financial dependence restrict
generalization. Conformal exchangeability cannot be assumed;
coverage is evaluated empirically. Cold-start instruments
without price history remain unsupported.

## 8. AI Assistance Audit Log

ChatGPT assisted with mathematical design, implementation,
tests, debugging, and documentation.

Its original batch interval logic raised an exception when
one finite-input calculation overflowed. An adversarial
test reproduced the failure.

Per-request finite-bound validation and isolated abstention
corrected the defect. All 100 tests subsequently passed,
with unchanged prediction parity.

Additional decisions and verification evidence appear in
docs/AI_ASSISTANCE_LOG.md.
