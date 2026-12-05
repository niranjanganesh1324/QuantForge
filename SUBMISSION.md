**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Niranjan Ganesh

**Institution & Roll Identifier:** Vellore Institute of Technology, Vellore | 23BBS0044  

**GitHub Repository Link:** https://github.com/niranjanganesh1324/QuantForge

**Target Commit Hash:** e820ffab03a5e5922b9d63419f08b56a5f0c3eb0

## 1. Problem Definition

Bond valuation requires deterministic cash-flow scheduling, convention-exact day-count fractions, curve discounting, and safeguarded yield-to-maturity (YTM) root finding. Minor discrepancies in stub periods, month-end clamping, holiday rules, or accrued-interest boundaries produce material pricing drift. Evaluators also require an isolated observational price-elasticity module and verifiable calculation traces.

## 2. Solution Approach with Use Case

An analyst or automated batch runner supplies normalized bond terms, a market-data snapshot, and optional price/quantity observations:

1. Validate schemas and reject ambiguous conventions (e.g., bare `ACT/ACT`).
2. Resolve settlement dates and generate unadjusted/adjusted schedules with stub and EOM metadata.
3. Compute exact `Decimal` accrual fractions, coupon/principal cash flows, ex-coupon adjustments, and accrued interest.
4. Interpolate positive discount factors from the immutable market snapshot and sum present values.
5. Solve YTM via bracketed Brent root finding, derive duration/convexity/DV01, and emit a full trace.
6. Estimate descriptive log-log price elasticity independently from valuation.

**Trade-off:** We use `Decimal` for contractual accruals/prices and `float` for transcendental discounting/root finding, bounding rounding to output boundaries so `Dirty = Clean + Accrued` reconciles identically.

## 3. User Interface Design

QuantForge is CLI-first (`make run` / `quantforge evaluate`) with an optional FastAPI + single-file offline web workbench (`quantforge serve`) providing convention selectors, valuation KPI cards, a cash-flow discount trace table, and an elasticity scenario workbench.

## 4. System Architecture & Technical Approach

The domain core (`src/quantforge/`) separates conventions, scheduling, cash flows, curve interpolation, pricing, YTM/risk, elasticity, and batch orchestration from thin CLI/REST adapters:

- **Valuation:** $\text{Dirty}(s) = \sum_i CF_i \cdot DF(s, t_i)$, $DF(s, t_i) = DF(t_0, t_i) / DF(t_0, s)$, $\text{Clean} = \text{Dirty} - \text{Accrued}$.
- **Calendars & Day Counts:** Algorithmic holiday calculators (`US_FED`, `US_SIFMA`, `TARGET2`, `UK_GILT`, `WEEKEND_ONLY`) with `@lru_cache` avoid lookup tables and generalize to any year. `ACT/ACT_ICMA` splits long stubs across notional regular periods.
- **YTM & Risk:** `scipy.optimize.brentq` over domain-checked brackets guarantees convergence or returns explicit `NOT_BRACKETED`/`INVALID_CASH_FLOWS` diagnostics. Analytical modified duration and convexity are cross-checked against central finite differences.
- **Elasticity:** SVD-backed OLS fits $\log Q = \alpha + \beta \log P + \varepsilon$ with t-distribution confidence intervals, outlier flags, and non-causal labeling.

## 5. Invariants, Concurrency & Edge Conditions

Non-negotiable invariants verified via Hypothesis property tests and unit tests:

- Strictly ordered payment dates without duplicates; single redemption equal to `redemption_value`.
- Exact post-rounding identity `Dirty Price == Clean Price + Accrued Interest`.
- Strictly positive, finite discount factors; duplicate/unsorted nodes, stale snapshots, and unconfigured extrapolation fail explicitly.
- Row-level batch error isolation: malformed rows emit `ERROR` entries without aborting valid instruments.
- Serial and `ProcessPoolExecutor` parallel batches produce bit-identical, input-ordered results.

## 6. Empirical Benchmarks & Performance Metrics

Environment: Linux x86_64, Python 3.14.8, 16 CPU cores, 5 measured repetitions after warm-up:

- **Single 10Y Semi-Annual Bond Latency:** p50 `0.323 ms`, p95 `0.338 ms`, p99 `0.353 ms`.
- **1,000-Bond Mixed Batch Throughput:** `1,706.2 bonds/s` serial (`586.1 ms`); `5,471.6 bonds/s` with 4 worker processes.
- **Solver Robustness:** `100%` convergence (`1000/1000`), mean `6.68` iterations, max residual `2.34e-09`.
- **Memory & Elasticity:** `4.06 MiB` peak traced heap; synthetic elasticity recovery `-1.3349` vs true `-1.35` (`R² = 0.9824`, covered by 95% CI).

## 7. Trade-Off Analysis & Scalability Limits

Choosing Python (`Decimal` + `scipy`) over Rust traded single-core raw speed for rapid iteration while still clearing the `500 bonds/s` target by >3× serially and >10× across 4 workers. At 10× scale (10,000+ bonds), repeated Pydantic validation, `SchedulePeriod` object creation, and JSON trace serialization become the primary bottlenecks. Remediation: pre-validate schemas into compact `slots` structs, cache immutable schedules by `(dated, maturity, frequency, stub, calendar)` tuples, and stream NDJSON/Arrow outputs.

## 8. AI Assistance Audit Log (Mandatory)

**Tools Used:** Antigravity AI coding assistant (Gemini 4 Hydrogen).

**Diagnosed Flawed Output & Fix:** During benchmark harness construction, the AI-generated `benchmark.py` wrapped the serial batch timing loop inside `tracemalloc.start()` / `tracemalloc.stop()`, while leaving parallel batch execution untraced. That instrumentation bug artificially depressed measured serial throughput from `1,706.2 bonds/s` to `370.1 bonds/s` (~4.6× slower) due to per-allocation tracing overhead. Separating memory profiling into an isolated post-timing pass eliminated the measurement distortion. Additionally, an AI-authored test assumed `SIMPLE` compounding could not bracket a high target price (`50,000`), overlooking the vertical asymptote as $1 + yt \to 0^+$; updating the test to `CONTINUOUS` compounding over bounded domain $[-5.0, 50.0]$ properly exercised `NOT_BRACKETED`.
