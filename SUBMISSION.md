# Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

**Project:** BondIQ 2.0

**Candidate:** Amit Kumar

**Institution and Roll Identifier:** IIT Delhi | 2010CS10266

**Repository:** https://github.com/Amitkr-45/BondIQ

**Target implementation commit:** 0b3d0aecae8dc9253d4744e742e06ebd21e13bf7

Scientific freeze; final packaging commit supplied separately.

## 1. Problem Definition

Illiquid bonds lack reliable contemporaneous prices. Persistence ignores intervening market movements, while constant-width intervals ignore staleness-dependent uncertainty.

BondIQ estimates historical corporate bond clean prices with empirically calibrated prediction intervals, reliability warnings and explicit abstention.

## 2. Solution and Use Case

Given a bond identifier and valuation date, BondIQ retrieves strictly earlier observations and estimates price using financial sensitivity modelling and selective machine learning.

The CLI supports individual and portfolio requests. JSON responses include estimates, nominal 90% intervals, previous observation dates, financial diagnostics, uncertainty multipliers and reliability status.

## 3. Architecture and Mathematical Approach

Ordered as-of joins retrieve historical predecessors. Median consecutive-session reference-bond price and yield changes estimate market movements. Prefix sums and binary search aggregate intervening sessions.

For previous price P, modified duration D, convexity C and cumulative yield movement dy, the structural approximation is P(1-D*dy+0.5*C*dy^2). Invalid financial inputs trigger duration-only or market-persistence fallback.

Histogram gradient boosting learns residual errors using 20 features. ML correction activates only for observation gaps of at least four days.

Uncertainty scale a(x)=g^0.35*m*b combines calendar-day staleness g, trailing market risk m and instrument sensitivity b. Market and instrument multipliers are clipped to bounded ranges.

Normalized calibration scores are absolute residuals divided by a(x). The corrected conformal rank is ceil((n+1)(1-alpha)). Intervals use prediction +/- q*a(x), with frozen q=1.2912240669 and non-negative lower bounds.

## 4. Invariants, Concurrency and Edge Cases

Served outputs require strictly earlier observations, finite estimates and ordered non-negative intervals. Missing history, unsupported dates, gaps above 365 days and invalid numerical results cause abstention.

The 141-test suite covers financial formulas, gating boundaries, temporal perturbation invariance, fallbacks, overflow isolation, request ordering, fingerprint checks, JSON serialization and 32 concurrent calls across four threads.

End-to-end parity passed for 644,667 research requests with zero observed maximum served point-prediction difference.

## 5. Empirical Evaluation

The CC BY 4.0 OSBAP dataset supplies a 500-bond reference panel and disjoint historical, research and holdout populations of 1,000, 2,000 and 1,000 bonds respectively.

Training uses 303,800 pre-2018 requests; calibration uses 40,704 requests from 2018-2021. Model selection uses recent research data. Final evaluation follows a committed scientific freeze.

The original V1 holdout informed V2 development. Independent V2 evidence uses a fresh, disjoint 1,000-bond holdout. Gaps of at least 30 days constitute approximately 0.67% of requests, motivating stratified evaluation.

On 311,716 served holdout requests, V2 MAE is 0.47179 versus persistence 0.50330 and V1 0.48553.

For gaps >=30 days, MAE decreases 30.54% versus persistence and 18.63% versus V1. Winkler score decreases 26.74% versus V1.

For gaps >=90 days, intervals are 45.85% narrower than V1, with 92.90% empirical served coverage and 31.18% lower Winkler score.

The primary >=30-day paired bond-bootstrap MAE difference is -0.40881, with 95% interval [-0.51979,-0.30176], using 2,000 repetitions.

A matched 500-bond masking experiment reduces 90-day interval width by 42.21% and Winkler score by 29.09% versus V1.

## 6. Performance and Scalability

Environment: Apple ARM64, 10 logical CPUs, Python 3.11.9, NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1.

Seven-repetition median 100,000-request inference latency decreases from 343.16 ms to 169.65 ms: 2.02x speedup. Including compact JSON serialization, latency decreases 27.18%.

Sustained chunked throughput is 448,709 requests/s. Small batches are slightly slower than V1.

A 10x workload increase from 10,000 to 100,000 requests increases V2 total latency 4.31x. Historical joins dominate profiled inference; serialization accounts for approximately half of large-batch total latency.

Persistent per-instrument predecessor indices and columnar serialization are proposed remedies.

Linux ARM64 uncached Docker build plus offline demonstration takes 71.027 seconds; AMD64 cross-architecture execution takes 121.321 seconds including build. All 141 tests pass on both architectures.

## 7. Trade-Offs and Limitations

Overall coverage is conservative at 94.77%, with 10.32% wider intervals than V1. All models abstain on 50 requests. For gaps >=90 days, coverage including abstentions is only 84.35%.

Observed prices approximate latent fair value; trading gaps approximate illiquidity. Issuer dependence, shared shocks and nonstationarity limit bootstrap and conformal guarantees. Cold-start and live-market valuation remain unsupported.

## 8. AI Assistance Audit

ChatGPT assisted with design, implementation, debugging and documentation. Claude contributed methodological criticism and external technical review.

An AI-generated batch interval implementation originally raised an exception when one request overflowed. An adversarial test exposed this defect. Per-request finite-bound validation and isolated abstention corrected it.

Regression tests and prediction parity verified the correction. V2 retains explicit overflow-isolation tests.

The detailed audit and rejected modelling alternatives are preserved in docs/AI_ASSISTANCE_LOG.md.
