"""Reproducible benchmark harness following PRD Section 10 protocol."""

from __future__ import annotations

import os
import platform
import resource
import subprocess
import sys
import time
import tracemalloc
from datetime import date
from decimal import Decimal
from typing import Any

import numpy as np

from quantforge.analytics.elasticity import estimate_price_elasticity
from quantforge.conventions.registry import (
    BusinessDayRule,
    CalendarId,
    CompoundingBasis,
    CouponFrequency,
    DayCountBasis,
    ExtrapolationPolicy,
    InterpolationMethod,
    StubRule,
)
from quantforge.domain.models import BondInput, CurveNodeInput, MarketSnapshotInput
from quantforge.engine.curve import DiscountCurve
from quantforge.engine.pricer import price_bond
from quantforge.pipeline.batch import run_batch


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def _sample_benchmark_curve() -> MarketSnapshotInput:
    as_of = date(2026, 1, 15)
    tenors = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0]
    rates = [0.041, 0.042, 0.043, 0.044, 0.045, 0.0465, 0.0475, 0.0485, 0.050, 0.051]
    return MarketSnapshotInput(
        snapshot_id="BENCH_USD_20260115",
        as_of=as_of,
        curve_id="USD_TREASURY_BENCH",
        curve_nodes=[
            CurveNodeInput(tenor_years=t, zero_rate=r) for t, r in zip(tenors, rates)
        ],
        interpolation_method=InterpolationMethod.LOG_LINEAR_DF,
        compounding_basis=CompoundingBasis.CONTINUOUS,
        curve_day_count=DayCountBasis.ACT_365F,
        extrapolation_policy=ExtrapolationPolicy.FLAT_FORWARD,
        source_label="benchmark_synthetic",
    )


def _generate_mixed_bonds(count: int) -> list[dict[str, Any]]:
    """Generate deterministic mixed-convention fixed-rate and zero-coupon bonds."""
    freqs = [
        CouponFrequency.SEMI_ANNUAL.value,
        CouponFrequency.ANNUAL.value,
        CouponFrequency.QUARTERLY.value,
        CouponFrequency.MONTHLY.value,
        CouponFrequency.ZERO.value,
    ]
    dcs = [
        DayCountBasis.ACT_ACT_ICMA.value,
        DayCountBasis.THIRTY_360_US.value,
        DayCountBasis.ACT_365F.value,
        DayCountBasis.ACT_360.value,
        DayCountBasis.THIRTY_E_360.value,
    ]
    bonds: list[dict[str, Any]] = []
    for i in range(count):
        freq = freqs[i % len(freqs)]
        dc = DayCountBasis.ACT_365F.value if freq == CouponFrequency.ZERO.value else dcs[i % len(dcs)]
        mat_year = 2028 + (i % 15)
        mat_month = 1 + (i % 12)
        coupon = "0" if freq == CouponFrequency.ZERO.value else f"{0.025 + (i % 9) * 0.005:.4f}"
        bonds.append(
            {
                "instrument_id": f"BENCH_BOND_{i:04d}",
                "currency": "USD",
                "face_value": "1000",
                "issue_date": "2024-01-15",
                "dated_date": "2024-01-15",
                "maturity_date": f"{mat_year}-{mat_month:02d}-15",
                "coupon_rate": coupon,
                "frequency": freq,
                "day_count": dc,
                "calendar_id": CalendarId.US_FED.value,
                "business_day_rule": BusinessDayRule.MODIFIED_FOLLOWING.value,
                "settlement_date": "2026-01-16",
                "stub_rule": StubRule.SHORT_FIRST.value,
                "yield_compounding_basis": CompoundingBasis.COMPOUNDED.value,
                "yield_compounding_frequency": 2,
                "yield_day_count": DayCountBasis.ACT_365F.value if freq == CouponFrequency.ZERO.value else dc,
            }
        )
    return bonds


def run_benchmarks(
    *,
    single_samples: int = 200,
    batch_size: int = 1000,
    repetitions: int = 5,
) -> dict[str, Any]:
    """Run warm-up + measured single-bond latency, batch throughput, memory, solver, and elasticity benchmarks."""
    snapshot = _sample_benchmark_curve()
    curve = DiscountCurve.from_snapshot(snapshot)

    plain_bond = BondInput(
        instrument_id="PLAIN_10Y_SEMI",
        currency="USD",
        face_value=Decimal("1000"),
        issue_date=date(2024, 1, 15),
        dated_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        coupon_rate=Decimal("0.045"),
        frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountBasis.ACT_ACT_ICMA,
        calendar_id=CalendarId.US_FED,
        business_day_rule=BusinessDayRule.MODIFIED_FOLLOWING,
        settlement_date=date(2026, 1, 16),
        stub_rule=StubRule.SHORT_FIRST,
        yield_compounding_basis=CompoundingBasis.COMPOUNDED,
        yield_compounding_frequency=2,
    )

    # Warm-up
    for _ in range(25):
        price_bond(plain_bond, curve, include_trace=True)

    # Single-instrument latency across repetitions
    latencies_ms: list[float] = []
    for _ in range(single_samples):
        t0 = time.perf_counter()
        price_bond(plain_bond, curve, include_trace=True)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)

    # Batch throughput benchmark (warm-up + repetitions)
    raw_batch = _generate_mixed_bonds(batch_size)
    _ = run_batch(raw_batch[:100], snapshot, include_trace=False, workers=1)

    serial_tps: list[float] = []
    serial_ms: list[float] = []
    last_batch_res = None
    for _ in range(repetitions):
        t0 = time.perf_counter()
        last_batch_res = run_batch(raw_batch, snapshot, include_trace=False, workers=1)
        dt = time.perf_counter() - t0
        serial_ms.append(dt * 1000.0)
        serial_tps.append(batch_size / dt)

    # Dedicated pass for memory profiling without distorting throughput timing
    tracemalloc.start()
    _ = run_batch(raw_batch, snapshot, include_trace=False, workers=1)
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    workers = min(4, os.cpu_count() or 1)
    parallel_tps: list[float] = []
    if workers > 1:
        _ = run_batch(raw_batch, snapshot, include_trace=False, workers=workers)
        for _ in range(repetitions):
            t0 = time.perf_counter()
            run_batch(raw_batch, snapshot, include_trace=False, workers=workers)
            dt = time.perf_counter() - t0
            parallel_tps.append(batch_size / dt)

    # Solver robustness stats from batch
    assert last_batch_res is not None
    ytm_iters = [
        r.ytm_result.iterations
        for r in last_batch_res.results
        if r.ytm_result and r.ytm_result.status == "CONVERGED"
    ]
    ytm_resids = [
        abs(r.ytm_result.residual)
        for r in last_batch_res.results
        if r.ytm_result and r.ytm_result.residual is not None
    ]
    converged_count = len(ytm_iters)

    # Elasticity synthetic recovery check
    rng = np.random.default_rng(42)
    true_beta = -1.35
    prices = np.linspace(80.0, 125.0, 60)
    noise = rng.normal(0.0, 0.03, size=len(prices))
    quantities = np.exp(7.5 + true_beta * np.log(prices) + noise)
    obs = [{"price": float(p), "quantity": float(q)} for p, q in zip(prices, quantities)]
    el_res = estimate_price_elasticity(obs)

    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    return {
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "commit_sha": _git_sha(),
        },
        "single_instrument_latency_ms": {
            "samples": single_samples,
            "p50": float(np.percentile(lat_arr, 50)),
            "p95": float(np.percentile(lat_arr, 95)),
            "p99": float(np.percentile(lat_arr, 99)),
            "mean": float(np.mean(lat_arr)),
        },
        "batch_throughput": {
            "batch_size": batch_size,
            "repetitions": repetitions,
            "serial_median_bonds_per_sec": float(np.median(serial_tps)),
            "serial_median_ms": float(np.median(serial_ms)),
            "parallel_workers": workers,
            "parallel_median_bonds_per_sec": float(np.median(parallel_tps))
            if parallel_tps
            else None,
        },
        "memory": {
            "tracemalloc_peak_mib": peak_py_bytes / (1024.0 * 1024.0),
            "process_max_rss_mib": rss_kb / 1024.0,
        },
        "solver_robustness": {
            "total_bonds": last_batch_res.summary.total,
            "succeeded": last_batch_res.summary.succeeded,
            "ytm_converged": converged_count,
            "convergence_rate": converged_count / max(1, last_batch_res.summary.succeeded),
            "mean_iterations": float(np.mean(ytm_iters)) if ytm_iters else 0.0,
            "max_iterations": int(np.max(ytm_iters)) if ytm_iters else 0,
            "max_abs_residual": float(np.max(ytm_resids)) if ytm_resids else 0.0,
        },
        "elasticity_calibration": {
            "true_beta": true_beta,
            "estimated_beta": el_res.elasticity,
            "abs_error": abs((el_res.elasticity or 0.0) - true_beta),
            "confidence_interval": el_res.confidence_interval,
            "true_beta_in_ci": bool(
                el_res.confidence_interval is not None
                and el_res.confidence_interval[0] <= true_beta <= el_res.confidence_interval[1]
            ),
            "r_squared": el_res.r_squared,
        },
    }
