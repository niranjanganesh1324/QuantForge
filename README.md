# QuantForge

**Deterministic, Convention-Aware High-Precision Bond Pricing & Analytics Engine**

> **Yubi Engineering Campus Challenge — Problem Statement 1:** High-Precision Bond Pricing Engine  
> *Deterministic valuation · Versioned market conventions · Explainable cash-flow traces · Safeguarded YTM & risk analytics · Observational price elasticity*

| Property | Value |
|---|---|
| **Engine Version** | `0.1.0` |
| **Convention Registry Version** | `1.0.0` |
| **Calendar Rules Version** | `2026.1` |
| **Python Runtime** | `3.14` (pinned via `uv.lock`, requires `>=3.12,<3.15`) |
| **Execution Mode** | CLI-first (`make run`) · Offline Docker (`--network none`) · Optional FastAPI + Web UI |

---

## Table of Contents

1. [Quick Start & One-Command Execution](#quick-start--one-command-execution)
2. [System Architecture & Execution Flow](#system-architecture--execution-flow)
3. [Repository Structure](#repository-structure)
4. [Convention Registry & Financial Model](#convention-registry--financial-model)
5. [CLI, REST API & Web Workbench](#cli-rest-api--web-workbench)
6. [Invariants & Automated Test Suite](#invariants--automated-test-suite)
7. [Empirical Benchmarks](#empirical-benchmarks)
8. [Submission Write-Up](#submission-write-up)

---

## Quick Start & One-Command Execution

### Prerequisites

- **Local execution:** [`uv`](https://docs.astral.sh/uv/) (`0.12.16+`), Python `3.12–3.14`, and `make`
- **Container execution:** Docker (`docker build` / `docker run`)

### 1. Local Setup & One-Command Run

```bash
# Single command: sync pinned dependencies into .venv, run full test suite, sample evaluation & benchmarks (< 15s)
make run
```

`make run` executes:
1. `uv sync --frozen --extra dev` — builds/verifies the `.venv` environment from the pinned `uv.lock` lockfile.
2. `uv run --no-sync pytest -q` — all unit, edge-case, API/CLI, and Hypothesis property-based invariant tests.
3. `uv run --no-sync quantforge evaluate --benchmark` — validates [data/sample_market_snapshot.json](data/sample_market_snapshot.json), prices [data/sample_bonds.json](data/sample_bonds.json) (demonstrating row-level error isolation), calibrates price elasticity on [data/sample_elasticity.json](data/sample_elasticity.json), runs 5-repetition warm-up + measured benchmarks, and writes artifacts to `outputs/`.

### 2. Reproducible Offline Container Execution

```bash
# Build production container from pinned uv.lock
make docker-build

# Run full test suite, sample evaluation, and benchmarks with network disabled
make docker-run
```

`make docker-run` runs `docker run --rm --network none quantforge:latest`, confirming zero runtime network dependencies.

---

## System Architecture & Execution Flow

QuantForge enforces strict separation between the pure numerical/convention core (`src/quantforge/`) and thin interface adapters (CLI and FastAPI). Every entry point invokes the exact same deterministic pricing path.

```mermaid
flowchart TB
    classDef iface fill:#1e293b,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
    classDef valid fill:#1e293b,stroke:#a78bfa,stroke-width:1.5px,color:#f8fafc
    classDef core fill:#0f172a,stroke:#34d399,stroke-width:1.5px,color:#f8fafc
    classDef analyt fill:#1e293b,stroke:#fbbf24,stroke-width:1.5px,color:#f8fafc
    classDef out fill:#1e293b,stroke:#94a3b8,stroke-width:1.5px,color:#f8fafc

    subgraph L1["1. Interface & Ingestion Layer"]
        direction LR
        CLI["CLI Entrypoint (cli.py)"]:::iface
        API["FastAPI REST & Web UI (app.py)"]:::iface
        BATCH["Batch Runner & Isolation (batch.py)"]:::iface
    end

    subgraph L2["2. Validation & Versioned Convention Registry"]
        direction LR
        VAL["Schema & Cross-Field Validator (models.py)"]:::valid
        REG["Convention Registry v1.0.0 (registry.py)"]:::valid
        CAL["Algorithmic Calendars (calendars.py)"]:::valid
        DCF["Decimal Day-Count Engine (daycount.py)"]:::valid
    end

    subgraph L3["3. Deterministic Valuation Core"]
        direction TB
        SCHED["Schedule Engine (schedule.py)"]:::core
        CF["Cash-Flow & Ex-Coupon Engine (cashflows.py)"]:::core
        CURVE["Immutable Discount Curve (curve.py)"]:::core
        PRICER["Pricer & Calculation Trace (pricer.py)"]:::core
        YTM["Safeguarded Brent YTM Solver (ytm.py)"]:::core
        RISK["Duration, Convexity & DV01 (risk.py)"]:::core

        SCHED -->|"Unadjusted / Adjusted Periods"| CF
        CF -->|"Eligible Cash Flows & Accrued"| PRICER
        CURVE -->|"DF(s, t_i)"| PRICER
        PRICER -->|"Target Dirty Price"| YTM
        YTM -->|"Converged Yield or Failure Status"| RISK
    end

    subgraph L4["4. Independent Analytics & Outputs"]
        direction LR
        ELAS["Descriptive Price Elasticity OLS (elasticity.py)"]:::analyt
        OUT["Deterministic JSON / CSV & Trace Outputs"]:::out
        ERR["Isolated Row-Level Error Records"]:::out
    end

    CLI --> BATCH
    API --> VAL
    BATCH -->|"Validates Global Curve Once"| CURVE
    BATCH -->|"Per-Instrument Validation"| VAL
    VAL -->|"Invalid Row"| ERR
    VAL -->|"Normalized BondInput"| REG
    REG --> CAL
    REG --> DCF
    CAL --> SCHED
    DCF --> CF
    PRICER --> OUT
    RISK --> OUT
    CLI -->|"Observations"| ELAS
    API -->|"Observations"| ELAS
    ELAS -->|"Elasticity, CI & Scenarios"| OUT
```

### Core Modules

| Module | Responsibility | Key Design Choice |
|---|---|---|
| `conventions/` | Explicit convention enums, algorithmic holiday calendars, day-count fractions, EOM date arithmetic | Exact `Decimal` accruals; `@lru_cache` algorithmic calendars with no lookup tables; bare `ACT/ACT` rejected |
| `domain/` | Typed `BondInput`, `MarketSnapshotInput`, `PricingOutput`, and structured `QuantForgeValidationError` | Strict Pydantic v2 validation; fails fast on invalid global curve snapshots; isolates bad batch rows |
| `engine/schedule.py` | Coupon/principal period generation with `SHORT_FIRST`, `LONG_FIRST`, `SHORT_LAST`, `LONG_LAST`, `NONE` | Pure functions; steps from anchor date to eliminate month-end clamping drift; emits notional ICMA boundaries |
| `engine/cashflows.py` | Coupon/principal amounts, accrued interest, and ex-coupon settlement exclusions | Internal `Decimal` precision; negative accrued interest inside ex-coupon windows |
| `engine/curve.py` | Discount-factor calculation and interpolation (`LOG_LINEAR_DF`, `LINEAR_ZERO`) | Rejects unsorted, duplicate, non-finite, or non-positive nodes; explicit `REJECT` / `FLAT_ZERO` / `FLAT_FORWARD` extrapolation |
| `engine/pricer.py` | Valuation orchestrator and full per-period `CalculationTrace` builder | Rounds `dirty_price` and `accrued_interest` at output boundary; derives `clean_price = dirty_price - accrued_interest` |
| `engine/ytm.py` | Safeguarded YTM root finding | `scipy.optimize.brentq` over domain-checked brackets; returns explicit `CONVERGED` / `NOT_BRACKETED` / `INVALID_CASH_FLOWS` status |
| `engine/risk.py` | Yield-based Macaulay duration, modified duration, convexity, and central finite-difference DV01 | Analytical formulas cross-checked against finite-difference repricing in automated tests |
| `analytics/elasticity.py` | Descriptive log-log OLS demand response ($\log Q = \alpha + \beta \log P + \gamma X + \varepsilon$) | SVD-backed least squares, $t$-distribution CIs, outlier detection, non-causal labeling, completely decoupled from pricing |
| `pipeline/` | JSON/CSV batch runner with serial & `ProcessPoolExecutor` modes; multi-rep benchmark harness | Preserves deterministic input ordering and bit-identical outputs across serial and parallel execution |

---

## Repository Structure

```text
QuantForge/
├── README.md                                  # Architecture, run commands, and benchmarks
├── SUBMISSION.md                              # Yubi Challenge 8-section technical report (<= 800 words)
├── Dockerfile                                 # Pinned Python 3.14 + uv container definition
├── .dockerignore
├── Makefile                                   # One-command run, test, benchmark, serve, and Docker targets
├── pyproject.toml                             # Package metadata and dependency bounds
├── uv.lock                                    # Pinned dependency lockfile
├── data/
│   ├── sample_market_snapshot.json            # Sample USD zero-rate curve snapshot
│   ├── sample_bonds.json                      # Mixed-convention sample bonds (+ 1 invalid row for isolation demo)
│   ├── sample_bonds.csv                       # Sample CSV batch fixture
│   └── sample_elasticity.json                 # Sample price/quantity observational dataset
├── src/quantforge/
│   ├── __init__.py
│   ├── cli.py                                 # CLI entrypoint (`quantforge`)
│   ├── conventions/
│   │   ├── calendars.py                       # Algorithmic US_FED, US_SIFMA, TARGET2, UK_GILT, WEEKEND_ONLY
│   │   ├── dates.py                           # EOM-preserving month arithmetic
│   │   ├── daycount.py                        # ACT/360, ACT/365F, 30/360_US, 30E/360, ACT/ACT_ICMA, ACT/ACT_ISDA
│   │   └── registry.py                        # Versioned convention enums & metadata
│   ├── domain/
│   │   ├── models.py                          # Pydantic input/output contracts
│   │   └── validation.py                      # Structured error codes
│   ├── engine/
│   │   ├── schedule.py                        # Coupon & principal schedule engine
│   │   ├── cashflows.py                       # Cash flows, accruals, ex-coupon logic
│   │   ├── curve.py                           # Discount curve validation & interpolation
│   │   ├── pricer.py                          # Deterministic PV & calculation trace
│   │   ├── ytm.py                             # Bracketed Brent YTM solver
│   │   └── risk.py                            # Duration, convexity, DV01
│   ├── analytics/
│   │   └── elasticity.py                      # Observational price elasticity OLS & scenario projections
│   ├── pipeline/
│   │   ├── batch.py                           # Row-isolated JSON/CSV batch processor
│   │   └── benchmark.py                       # Warm-up + 5-rep latency/throughput/memory benchmark suite
│   └── api/
│       ├── app.py                             # FastAPI REST service
│       └── static/index.html                  # Offline single-file web workbench
└── tests/
    ├── test_conventions_and_schedule.py       # Calendar, day-count, EOM, and stub tests
    ├── test_pricing_ytm_and_risk.py           # Par/zero/ex-coupon, negative yields, FD parity, adversarial curves
    ├── test_invariants_and_properties.py      # Hypothesis property-based invariants & serial/parallel parity
    └── test_elasticity_and_api.py             # Elasticity recovery/edges, FastAPI endpoints, CLI smoke tests
```

---

## Convention Registry & Financial Model

### Supported Conventions (v1.0.0)

| Area | Supported Identifiers | Rules & Safeguards |
|---|---|---|
| **Day-Count Basis** | `ACT/360`, `ACT/365F`, `30/360_US`, `30E/360`, `ACT/ACT_ICMA`, `ACT/ACT_ISDA` | `ACT/ACT_ICMA` supports regular, short-stub, and multi-period long-stub Rule 251 splitting. Bare `"ACT/ACT"` is explicitly rejected. |
| **Coupon Frequency** | `ANNUAL`, `SEMI_ANNUAL`, `QUARTERLY`, `MONTHLY`, `ZERO` | `ZERO` requires `coupon_rate == 0`. |
| **Business-Day Rules** | `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`, `UNADJUSTED` | Applied to payment dates; accrual periods remain unadjusted unless `adjust_accrual_dates: true`. |
| **Holiday Calendars** | `WEEKEND_ONLY`, `US_FED`, `US_SIFMA`, `TARGET2`, `UK_GILT` | Purely algorithmic (Meeus/Jones/Butcher Easter + observed rules) for arbitrary years. |
| **Stub Rules** | `SHORT_FIRST`, `LONG_FIRST`, `SHORT_LAST`, `LONG_LAST`, `NONE` | Optional `first_coupon_date` / `last_coupon_date` overrides and `eom_rule` preservation. |
| **Yield Compounding** | `COMPOUNDED` (requires `yield_compounding_frequency`), `CONTINUOUS`, `SIMPLE` | Never silently inferred from coupon frequency. |
| **Curve Policy** | Interpolation: `LOG_LINEAR_DF`, `LINEAR_ZERO`<br>Extrapolation: `REJECT` (default), `FLAT_ZERO`, `FLAT_FORWARD` | Rejects negative/zero/non-finite DFs, duplicate/unsorted nodes, and stale snapshots exceeding `max_stale_days`. |

### Core Formulations

- **Present Value & Price Reconciliation:**
  $$\text{Dirty Price}(s) = \sum_{i} CF_i \cdot DF(s, t_i), \qquad DF(s, t_i) = \frac{DF(t_0, t_i)}{DF(t_0, s)}$$
  $$\text{Clean Price} = \text{Dirty Price} - \text{Accrued Interest}$$
  Internal accruals use full `Decimal` precision. Output rounding (`output_scale`, `rounding_mode`) is applied at the output boundary to `dirty_price` and `accrued_interest`, with `clean_price` derived from their difference to guarantee exact reconciliation.

- **Observational Price Elasticity:**
  $$\log(Q) = \alpha + \beta \log(P) + \gamma^\top X + \varepsilon$$
  Filters non-finite and non-positive $(P, Q)$ entries, rejects zero-variance or rank-deficient inputs with explicit diagnostics (`INSUFFICIENT_DATA`, `UNIDENTIFIABLE_COLLINEAR`), flags high-residual outliers ($|r_i| > 3$), and explicitly marks all outputs `is_causal: false` (descriptive observational association only).

---

## CLI, REST API & Web Workbench

### CLI Commands

| Command | Purpose |
|---|---|
| `uv run quantforge evaluate [--data-dir data] [--out-dir outputs] [--benchmark]` | Runs the sample pricing batch, elasticity estimation, and optional benchmarks |
| `uv run quantforge price --bonds <path> [--snapshot <path>] [--out-json <path>] [--out-csv <path>] [--workers N] [--no-trace]` | Prices JSON or CSV bond batches with row-level error isolation |
| `uv run quantforge elasticity --input <path> [--shocks -10,-5,5,10] [--out <path>]` | Estimates log-log OLS elasticity and scenario projections |
| `uv run quantforge benchmark [--single-samples 200] [--batch-size 1000] [--reps 5] [--out <path>]` | Runs warm-up + measured latency, throughput, memory, and calibration benchmarks |
| `uv run quantforge serve [--host 127.0.0.1] [--port 8000]` | Starts the optional FastAPI REST server and offline web UI |

### REST API & Web UI

Start the optional workbench via `make serve` (or `uv run quantforge serve`), then open:
- **Web Workbench:** `http://127.0.0.1:8000` (interactive Bond Pricer, Cash-Flow Trace Inspector, and Elasticity Workbench — zero external CDN dependencies)
- **OpenAPI Docs:** `http://127.0.0.1:8000/docs`

| Endpoint | Method | Description |
|---|---|---|
| `/health` | `GET` | Engine and convention registry version health check |
| `/conventions` | `GET` | Supported convention registry inventory |
| `/api/sample` | `GET` | Sample snapshot, bonds, and elasticity payload |
| `/api/price` | `POST` | Price a single bond with full calculation trace |
| `/api/batch` | `POST` | Price a batch of bonds with row-level error isolation |
| `/api/elasticity` | `POST` | Fit price elasticity and evaluate price-shock scenarios |

---

## Invariants & Automated Test Suite

The test suite (`tests/`) verifies **19 test suites** (including **60 Hypothesis property-based examples** across randomized conventions, schedules, stubs, rounding modes, and settlement offsets):

- **Schedule & Cash-Flow Invariants:** Strictly ordered payment dates without duplicates; single principal redemption at maturity equal to `redemption_value`; coupon cash flows equal to $\text{face} \times \text{rate} \times \text{DCF}$.
- **Valuation & Solver Invariants:** Exact post-rounding `Dirty Price == Clean Price + Accrued Interest`; PV equals sum of discounted eligible cash flows; YTM either converges within tolerance or emits `NOT_BRACKETED` / `INVALID_CASH_FLOWS` with `ytm = null`.
- **Finite-Difference Parity:** Analytical modified duration and convexity cross-checked against central finite differences across `COMPOUNDED`, `CONTINUOUS`, and `SIMPLE` yield conventions.
- **Adversarial & Batch Isolation:** Duplicate/unsorted curve nodes, negative/zero/NaN discount factors, stale snapshots, unconfigured extrapolation, ex-coupon boundary continuity, and bit-identical serial vs. parallel (`ProcessPoolExecutor`) batch parity.

---

## Empirical Benchmarks

Measured following the PRD protocol (**1 warm-up pass + 5 measured repetitions**) on Linux x86_64 (`Python 3.14.8`, 16 CPU cores):

### Local Execution (`make run`)

| Metric | Measured Result | PRD Target |
|---|---|---|
| **Single 10Y Semi-Annual Bond Latency** | `p50 = 0.323 ms`, `p95 = 0.338 ms`, `p99 = 0.353 ms` | `p95 < 10 ms` |
| **1,000-Bond Mixed Batch (Serial)** | `1,706.2 bonds/s` (`586.1 ms` median) | `>= 500 bonds/s` |
| **1,000-Bond Mixed Batch (4 Workers)** | `5,471.6 bonds/s` | `>= 500 bonds/s` |
| **YTM Solver Robustness (1,000 Mixed Bonds)** | `100%` convergence (`1000/1000`), mean `6.68` iters, max `10` iters, max residual `2.34e-09` | Explicit status / residual |
| **Memory Footprint** | `4.06 MiB` traced peak Python heap (`125.89 MiB` process max RSS) | Bounded |
| **Elasticity Synthetic Recovery (`beta = -1.35`)** | Estimated `-1.3349`, 95% CI `[-1.3818, -1.2879]` (covered), `R² = 0.9824` | Covered by CI |

### Offline Docker Container (`docker run --rm --network none quantforge:latest`)

- **Full Test Suite + Evaluation + Benchmarks:** Completed end-to-end in `18s` (under the 3-minute limit)
- **Single-Bond Latency:** `p50 = 0.380 ms`, `p95 = 0.407 ms`
- **1,000-Bond Mixed Batch Throughput:** `1,448.8 bonds/s` serial, `4,832.1 bonds/s` parallel (4 workers)

---

## Submission Write-Up

See [SUBMISSION.md](SUBMISSION.md) for the concise technical report (problem definition, mathematical formulation, invariants, empirical metrics, 10× scalability analysis, and AI assistance audit log).
