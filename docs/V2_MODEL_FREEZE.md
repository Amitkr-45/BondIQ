# BondIQ V2 — Scientific Freeze

## Selected candidate

- Point estimator: GatedHybrid
- Financial estimator: DurationConvexity
- ML activation: observation gap >= 4 calendar days
- Uncertainty method: InstrumentRisk
- Gap exponent: 0.35
- Nominal coverage: 90%
- Conformal quantile: 1.2912240669445938
- Historical risk normalizer: 0.003682941417581261
- Market risk window: 20 reference sessions
- Minimum rolling observations: 5
- Minimum reference bonds: 5
- Market risk multiplier bounds: [0.5, 2.5]
- Instrument risk multiplier bounds: [0.5, 2.0]
- Maximum supported staleness: 365 calendar days

## Artifact

SHA-256:

0311be4a57f3b32e7abb8f3e21242557c7027d6390507556aa6006c1a7889d30

## Data partitions

- Original reference population: 500 bonds.
- Historical research population: 1,000 bonds.
- Recent research population: 2,000 bonds.
- Reserved final holdout: 1,000 bonds.

The four populations are bond-identifier disjoint.
Issuer-level independence is not established.

Training used observations before 2018.
Calibration used observations from 2018 through 2021.
Recent research evaluation used observations from
2022 onward.

The recent research population was used for model
selection. Its results are development evidence.

## Final holdout

Expected SHA-256:

59917c1587ed58f8fbdabb89313705a438fdf08e853b6cc2597bd1a6fed9f2a4

Expected population:

- 590,892 historical observations.
- 1,000 distinct bonds.
- 311,766 eligible valuation requests.

The holdout has not been used for model fitting,
calibration, prediction-error analysis or model selection.

## Predeclared evaluation protocol

Compare frozen Persistence, BondIQ V1 and BondIQ V2
on identical holdout requests.

Report:

- MAE and RMSE.
- Empirical coverage.
- Mean interval width.
- Winkler score.
- Service availability.
- Coverage across all requests, including abstentions.
- Matched-support model comparisons.
- Annual and staleness-stratified results.

Primary comparisons:

1. MAE for observation gaps >= 30 days.
2. Winkler score for observation gaps >= 30 days.

Desired outcome: lower MAE and Winkler score than V1,
with at least 90% empirical coverage among served
requests with gaps >= 30 and >= 90 days.

Secondary outcomes include overall accuracy,
interval efficiency and service availability.

Paired bond-level percentile bootstrap intervals use
2,000 repetitions with seed 20261211.

The bootstrap accounts for within-bond dependence but
does not fully account for market-wide dependence.

## Restrictions

No retraining, recalibration, threshold selection or
model modification based on final holdout outcomes.

All results, including unfavorable outcomes, must be
reported.

The frozen engine may use strictly earlier observations
of the target bond as historical inference inputs.
Same-day and future observations are excluded.

## Limitations

Observed transaction-derived clean prices are used as
evaluation targets, not independently observed latent
fair values.

Observation gaps are proxies for staleness, not
complete measures of market liquidity.

Classical conformal coverage guarantees require
assumptions not established for this dependent and
nonstationary financial dataset.

Overall development coverage is approximately 95%,
above the nominal 90% target.
