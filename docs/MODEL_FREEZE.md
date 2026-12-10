# BondIQ Model Freeze

## Selected algorithms

Default: MarketPersistence
Alternative: MarketBoost
Baselines: Persistence and HistoricalBoost

Uncertainty:
Model-specific square-root normalized conformal
prediction with nominal 90% coverage.

Training cutoff: 2018-01-01 (exclusive)
Calibration cutoff: 2022-01-01 (exclusive)

## Reliability policy

- Strictly earlier historical observations.
- Minimum five eligible reference bonds.
- Staleness warning at 30 days.
- Extreme staleness warning at 90 days.
- Abstention beyond 365 days.
- Low market coverage threshold of 80%.
- Unsupported dates and missing history cause abstention.
- Non-finite or negative predictions cause abstention.
- Non-finite intervals cause isolated abstention.
- Negative lower interval bounds are clipped to zero.

## Pre-freeze validation

- 100 automated tests passed.
- 5,378,448 feature comparisons passed.
- 386,516 raw prediction comparisons passed.
- Maximum raw prediction difference: 0.0.
- Synthetic masking evaluated 100 matched target bonds.
- Performance benchmark evaluated 1, 1000 and 10000
  request workloads.

## Holdout protocol

The reserved dataset contains 300 bond identifiers,
of which 74 have eligible evaluation observations.

The expected evaluation population is 32,638
observations dated from 2022 onward with prior history.

No holdout identifiers were used for training,
calibration, model selection or development reference
panel construction.

Earlier observations of holdout instruments may be
used for historical feature construction.

The development dataset remains the market reference.

Report all model results, including negative findings,
abstentions, empirical coverage, interval width,
MAE, RMSE and Winkler interval score.

Report results on the full raw prediction population
and on requests accepted by the reliability policy.

No retraining, recalibration or model selection
is permitted after holdout outcomes are examined.

The Git commit containing this protocol and the
evaluation script records the frozen implementation.
