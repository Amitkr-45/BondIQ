# AI Assistance Audit Log

## Tools Used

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
