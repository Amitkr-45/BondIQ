# Experimental Protocol

## Research Questions

RQ1: Can machine learning improve stale bond valuations
relative to the last-observed-price baseline?

RQ2: Does global uncertainty calibration deteriorate
as the time since the previous observed trade increases?

RQ3: Can staleness-aware uncertainty calibration improve
subgroup coverage while maintaining informative intervals?

## Development Dataset

500 bonds, 336653 observations.

Training:
2002-07-01 to 2017-12-31

Calibration:
2018-01-01 to 2021-12-31

Development Evaluation:
2022-01-01 to 2025-11-28

The development evaluation results have already been
inspected and are not treated as an untouched test set.

## Reserved Final Holdout

300 bonds, 126151 total observations.
Zero bond identifier overlap with development data.

Final evaluation period:
2022-01-01 to 2025-11-28

Eligible evaluation observations: 32638
Eligible evaluation bonds: 74

Source row group: 16
Sampling seed: 2026

Source revision:
a287eef0d09d12bd37d9d176fb9e39d6389b6e8a

SHA-256:
417264cdfa5ee341f829b0b951c49dbc5c453f62f658ac81f5f22343eced5dbc

Holdout data must not be used for training,
calibration, feature selection or hyperparameter tuning.

## Point Estimation Metrics

- Mean Absolute Error
- Root Mean Squared Error
- R-squared
- Improvement relative to persistence

## Uncertainty Metrics

- Empirical prediction interval coverage
- Mean prediction interval width
- Coverage deviation from nominal target
- Winkler interval score

## Staleness Groups

1-3 calendar days
4-7 calendar days
8-14 calendar days
15-30 calendar days
31+ calendar days

## Information Availability

Only observations strictly preceding the valuation
date may be used to construct historical features.

Target-date prices and price-derived features are
unavailable to the inference engine.

Previous test-period observations may become available
as historical information for subsequent valuation dates.

## Statistical Limitations

Chronological splitting does not establish exchangeability.

Conformal coverage guarantees are conditional on their
mathematical assumptions. Financial time-series coverage
must be evaluated empirically.

Evaluation on observed transactions does not directly
establish accuracy on dates without observable trades.

Model selection and all calibration parameters must be
frozen before accessing final holdout performance.
