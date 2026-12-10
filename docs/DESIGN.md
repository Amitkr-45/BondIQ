# BondIQ Technical Design

## 1. Problem formulation

Given a bond i, valuation date t, and information available
strictly before t, estimate its clean price and uncertainty.

The last available observation date is:

s_i(t) = max {u : u < t and bond i is observed at u}.

The information staleness is g = t - s in calendar days.

The problem is statistical inference from historical prices
and market observations rather than contractual cash-flow
discounting.

## 2. Historical feature store

HistoricalFeatureStore implements ordered predecessor lookup
using pandas.merge_asof with:

- by = cusip_id
- direction = backward
- allow_exact_matches = False

These settings prevent matching observations from different
instruments or using valuation-day prices.

The feature store preserves request order, handles duplicate
requests, and identifies missing history.

Twelve bond-specific features are derived from prior prices,
yields, credit spreads, duration, convexity, maturity, volume,
age, outstanding amount, and historical price changes.

Four additional features represent market movement, usable
market sessions, market-panel coverage, and the resulting
price adjustment.

## 3. Market movement estimation

For each reference-panel date d, compute the median log-price
change among instruments observed on both d and the immediately
preceding panel session.

At least five eligible reference instruments are required.

The median reduces sensitivity to isolated price outliers.
It is not immune to systematic shocks or composition changes.

Define M_d as this median movement.

Unavailable market movements contribute zero and are tracked
through availability indicators.

For a bond last observed at s and valued at t:

R(s,t) = sum of M_d for s < d < t.

The structural point estimate is:

P_hat = P_s * exp(R(s,t)).

It assumes the reference-panel movement is a useful proxy for
the target bond's unobserved market movement.

It does not model instrument-specific interest-rate or credit
sensitivities explicitly.

## 4. Prefix-sum algorithm

For T ordered panel dates, construct cumulative market returns
and cumulative availability counts.

A range sum can be recovered by subtracting two cumulative
values.

Binary search identifies the positions corresponding to s
and t while excluding both endpoints.

Prefix-sum construction costs O(T) time and space.

Range lookup costs O(log T) per request for boundary searches
and O(1) for the subsequent subtraction.

For N requests, this market aggregation stage costs:

O(T + N log T)

because prefix arrays are currently reconstructed per call.

Caching immutable prefix arrays would remove repeated O(T)
construction overhead.

This complexity describes the market aggregation stage, not
the complete DataFrame-based inference pipeline.

## 5. Point estimators

Persistence:
P_hat = P_s.

HistoricalBoost:
P_hat = P_s + f(X_history).

MarketPersistence:
P_hat = P_s * exp(R(s,t)).

MarketBoost:
P_hat = P_s + f(X_history, X_market).

The ML estimators use histogram gradient boosting with
100 iterations, 15 maximum leaf nodes, learning rate 0.05,
minimum leaf size 50, L2 regularization 1.0 and random seed 42.

The ML target is the observed price change relative to the
previous recorded clean price.

MarketPersistence was selected before holdout evaluation
because it achieved stronger stale-bond MAE and provided
a transparent structural explanation.

## 6. Uncertainty calibration

Ordinary split conformal prediction computes absolute
calibration residuals:

e_k = |P_k - P_hat_k|.

Using a single residual quantile yields a constant-width
interval, which can under-cover stale instruments.

BondIQ instead uses normalized nonconformity scores:

r_k = e_k / sqrt(g_k).

For n calibration scores and nominal coverage 1-alpha:

k = ceil((n+1)(1-alpha)).

The fitted quantile q is the kth smallest calibration score.

The prediction interval is:

[P_hat - q sqrt(g), P_hat + q sqrt(g)].

Each point estimator is calibrated separately.

Square-root scaling is motivated by variance accumulation
under independent, constant-variance increments.

It is an approximation, not an established stochastic model
of corporate bond prices.

Exchangeability is needed for standard conformal coverage
guarantees. Financial time series and repeated observations
of the same bond may violate that assumption.

Therefore, temporal and subgroup coverage are evaluated
empirically.

## 7. Calibration alternatives

The development experiments compare:

- Global split conformal prediction.
- Gap-group (Mondrian) calibration.
- Square-root normalized conformal prediction.
- Learned residual-scale normalization.

The learned normalization uses forward-chaining out-of-sample
residuals for its scale model.

Although it improved aggregate interval scores, it under-covered
long-gap instruments.

Square-root normalization was selected for better reliability
in the intended stale-instrument use case.

## 8. Evaluation metrics

Point-estimation metrics:

MAE = mean absolute error.
RMSE = root mean squared error.
R-squared = supplementary explanatory metric.

Interval metrics:

Coverage = fraction of observed targets inside the interval.

Width = upper bound minus lower bound.

For nominal miscoverage alpha, the Winkler score is:

W = U - L

If y < L, add (2/alpha)(L-y).
If y > U, add (2/alpha)(y-U).

Lower Winkler score is preferred because it penalizes both
wide intervals and missed targets.

Service rate and covered-request rate are reported separately
from coverage conditional on service.

## 9. Reliability and invariants

For every served request:

- The previous observation date is strictly earlier than t.
- The trading gap is positive.
- Price and interval bounds are finite.
- 0 <= lower <= estimated_price <= upper.
- The output remains aligned with its input request.

For abstentions:

- No numerical point estimate or interval is returned.
- An explicit reason is recorded.

Unknown bonds, unsupported dates, excessive staleness, invalid
predictions and invalid intervals can trigger abstention.

Negative lower bounds are intersected with the non-negative
price domain.

This does not reduce coverage for non-negative target prices.

Per-request interval validation isolates numerical failures
within otherwise valid batches.

Malformed request schemas may still cause batch-level rejection.

## 10. Concurrency

The inference engine does not fit models during request handling.

The intended usage is read-only inference against initialized
historical data and fitted artifacts.

A test executes 32 read-only structural-model requests using
four threads and checks numerical consistency.

This is limited concurrency validation, not a formal proof
of thread safety for all estimators or arbitrary concurrent
workloads.

## 11. Experimental validity

Training ends before 2018-01-01.

Calibration uses 2018-2021 observations.

Development evaluation uses 2022-2025 observations.

The reserved holdout contains bond identifiers absent from
the development dataset.

Earlier holdout observations are available at inference time,
but the market reference remains the development panel.

Target-date prices are used only for evaluation.

No holdout-based retraining, calibration, or model selection
was performed.

Artificial masking provides complementary controlled stress
evaluation, but cannot reveal genuinely unobserved fair value.

## 12. Deployment and scalability

The inference engine is organized into independent feature,
point-estimation, calibration, reliability, evaluation, and
CLI modules.

The bundled sample and artifact allow offline operation after
dependency installation.

At 10,000 requests, JSON serialization dominates measured
execution time.

Proposed improvements:

- Avoid redundant JSON parsing and serialization.
- Offer compact or streaming responses.
- Cache immutable market prefix arrays.
- Maintain persistent per-bond historical indices.
- Vectorize reliability-policy masks.
- Partition large historical datasets by instrument and date.
- Process large batches in bounded-memory chunks.

These are proposed optimizations, not implemented or
benchmarked improvements.

## 13. Scope and limitations

BondIQ estimates historical corporate bond clean prices.

It is not a live trading system, contractual cash-flow pricer,
credit-rating engine, or investment recommendation service.

Its interval calibration and point-estimation accuracy can
deteriorate under market regime changes, novel instrument
characteristics, prolonged staleness, and data-quality failures.

The frozen evaluation quantifies these limitations rather
than claiming universal generalization.
