# AI Assistance Audit Log

## Tools Used

- Claude: external technical review, methodological
  criticism and reported independent validation.

- ChatGPT: problem analysis, architecture suggestions,
  Python implementation assistance, mathematical
  explanations and experimental review.

## Entry 001: Global uncertainty calibration

Initial AI-assisted approach:
Use a single global conformal residual quantile
to construct prediction intervals.

Observed limitation:
The gradient boosting model achieved 91.12% overall
coverage, but only 31.62% coverage for observations
following trading gaps of at least 30 days.

Diagnosis:
The global residual distribution is dominated by
short-gap observations and does not account for
heterogeneous prediction-error magnitudes.

Proposed correction:
Compare global calibration against group-conditional
and normalized conformal calibration.

Status:
Correction pending implementation and evaluation.

## Entry 002: Dataset revision pinning

Initial AI-assisted extraction script accessed the
Hugging Face main branch without pinning its revision.

Diagnosis:
A mutable branch creates a reproducibility risk.

Correction:
Subsequent holdout extraction explicitly pinned the
repository commit SHA. The original development sample
was fingerprinted, and its revision uncertainty
was documented.

Status:
Corrected for holdout extraction. Original development
source revision remains unverified.

## Future Entries

Record actual AI-generated errors, incorrect assumptions,
diagnosis, fixes and associated tests as development proceeds.

## Entry 003: Numerical fault isolation

Initial AI-assisted implementation:
The batch inference engine called normalized_intervals
on all eligible predictions simultaneously.

Failure mode:
Extreme finite calibration parameters could produce
non-finite interval bounds, causing one invalid
valuation to raise an exception for the entire batch.

Diagnosis:
Numerical validation operated at batch level rather
than isolating individual invalid intervals.

Correction:
Validate interval bounds per request, abstain for
invalid intervals, and preserve other valid outputs.

Verification:
Record the observed failing test, subsequent passing
test results, and prediction parity results here.

## Entry 004: Learned uncertainty model selection

Initial hypothesis:
A learned error-scale model would improve on simple
staleness-based uncertainty estimation.

Observed result:
The learned model improved aggregate interval scores
but achieved only 66.07% coverage for natural gaps
of at least 30 days.

Square-root normalization achieved 88.17% coverage
for the same point estimator and subgroup.

Decision:
Prefer square-root normalization for the target
illiquid-instrument use case.

## Entry 005: Masking experiment limitation

Observation:
The default estimator achieved 99% coverage in the
30-day and 90-day artificial masking scenarios,
compared with the nominal target of 90%.

Interpretation:
The selected intervals may be conservative for
artificially masked, previously active instruments.

Decision:
Report the limitation without tuning the model
against the reserved final holdout.

## Verified regression evidence: Numerical fault isolation

AI tool: ChatGPT

Before correction:
- 6 stress tests passed.
- 1 stress test failed.
- test_interval_overflow_isolation raised
  ValueError: Non-finite prediction intervals.

Root cause:
The AI-assisted implementation rejected the entire
batch when any individual interval overflowed.

Correction:
Implemented per-request interval validation and
isolated abstention using INVALID_INTERVAL.

After correction:
- All 100 automated tests passed in 2.17 seconds.
- All 386,516 raw prediction comparisons passed.
- Maximum point prediction difference was 0.0.
- Served predictions and interval parity passed
  for all four estimators.

The defect and correction were verified on the
candidate's local machine before holdout evaluation.

## Entry 006: Adaptive financial sensitivity

AI-assisted hypothesis:
Instrument-specific rolling beta adjustment might improve
the common-yield duration-convexity estimator.

Observed result:
Adaptive beta worsened overall research MAE from 0.44894
to 0.45057 and >=30-day MAE from 1.98980 to 2.08151.

Decision:
Reject adaptive beta. Preserve the negative experimental
results instead of including unnecessary model complexity.

Evidence:
research_v2/results/adaptive_sensitivity/

## Entry 007: Unconditional residual machine learning

AI-assisted hypothesis:
Residual boosting would improve the structural financial
estimator across all requests.

Observed result:
Unconditional FinancialHybrid improved RMSE but worsened
overall MAE relative to DurationConvexity.

Development results showed better residual learning
performance for longer observation gaps.

Correction:
Gate residual ML at gaps of at least four days.

Verification:
The selected GatedHybrid achieved 0.44770 research MAE
and was independently evaluated after the scientific freeze.

The gating threshold is a development-selected configuration,
not a theoretically optimal universal threshold.

## Entry 008: Market and instrument risk calibration

AI-assisted proposal:
Compare global, square-root gap, market-adjusted and
instrument-specific uncertainty scales.

Observed trade-off:
InstrumentRisk improved long-gap interval efficiency but
produced conservative overall research coverage.

Decision:
Preserve the conservative calibration and report both
served-request and all-request coverage.

No tuning was performed after final holdout evaluation.

## Entry 009: V2 verification

Financial module parity passed across 40,704 calibration
requests and 644,542 served research requests.

The complete V2 inference pipeline reproduced predictions
across 644,667 research requests, including 125 abstentions.

Maximum observed served point-prediction difference: 0.0.

The complete 141-test suite passed both locally and inside
network-disabled Linux ARM64 Docker.

V2-specific tests retain numerical overflow isolation,
temporal perturbation invariance, financial fallback and
invalid ML correction checks.

## Entry 010: External AI review using Claude

Claude was used for independent technical review,
methodological criticism and reported external validation.

Its feedback included bond-clustered bootstrap analysis,
holdout independence, fresh-build reproducibility,
submission commit identification and technical defense.

Claude reported 141 passing tests on x86-64 Linux
using Python 3.12.3 and the pinned dependencies,
without Docker.

It also reported matching model and holdout fingerprints
and consistency between the submission report and
preserved evaluation metrics.

Its review identified the need to disclose the influence
of V1 holdout results on V2 development and distinguish
cached Docker timing from an uncached build.

External validation results are reported separately from
the author's locally executed experiments.
