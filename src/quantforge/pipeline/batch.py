"""Batch bond pricing pipeline with row-level error isolation and deterministic output."""

from __future__ import annotations

import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from quantforge import CONVENTION_REGISTRY_VERSION, ENGINE_VERSION
from quantforge.domain.models import BondInput, MarketSnapshotInput, PricingOutput
from quantforge.domain.validation import QuantForgeValidationError
from quantforge.engine.curve import DiscountCurve
from quantforge.engine.pricer import price_bond

_WORKER_CURVE: DiscountCurve | None = None
_WORKER_INCLUDE_TRACE: bool = True


def _init_worker(curve: DiscountCurve | None, include_trace: bool) -> None:
    global _WORKER_CURVE, _WORKER_INCLUDE_TRACE
    _WORKER_CURVE = curve
    _WORKER_INCLUDE_TRACE = include_trace


def _worker_price_one(raw_bond: dict[str, Any]) -> PricingOutput:
    return price_single_raw(raw_bond, _WORKER_CURVE, include_trace=_WORKER_INCLUDE_TRACE)


def price_single_raw(
    raw_bond: dict[str, Any],
    curve: DiscountCurve | None,
    *,
    include_trace: bool = True,
) -> PricingOutput:
    """Validate and price one raw bond payload, isolating errors into PricingOutput(status='ERROR')."""
    inst_id = str(raw_bond.get("instrument_id") or "<unknown>")
    try:
        bond = BondInput.model_validate(raw_bond)
        return price_bond(bond, curve, include_trace=include_trace)
    except QuantForgeValidationError as exc:
        return PricingOutput(
            status="ERROR",
            instrument_id=inst_id,
            convention_version=CONVENTION_REGISTRY_VERSION,
            engine_version=ENGINE_VERSION,
            error_code=exc.detail.code,
            error_message=str(exc),
        )
    except ValidationError as exc:
        return PricingOutput(
            status="ERROR",
            instrument_id=inst_id,
            convention_version=CONVENTION_REGISTRY_VERSION,
            engine_version=ENGINE_VERSION,
            error_code="SCHEMA_VALIDATION_ERROR",
            error_message=exc.errors()[0]["msg"] if exc.errors() else str(exc),
        )
    except Exception as exc:
        return PricingOutput(
            status="ERROR",
            instrument_id=inst_id,
            convention_version=CONVENTION_REGISTRY_VERSION,
            engine_version=ENGINE_VERSION,
            error_code="PRICING_ERROR",
            error_message=str(exc),
        )


class BatchSummary(BaseModel):
    """Summary metadata for a batch valuation run."""

    total: int
    succeeded: int
    failed: int
    elapsed_ms: float
    throughput_bonds_per_sec: float
    workers: int
    snapshot_id: str | None
    convention_version: str
    engine_version: str


class BatchPricingResult(BaseModel):
    """Full batch pricing response with deterministic result ordering."""

    summary: BatchSummary
    results: list[PricingOutput] = Field(default_factory=list)


def run_batch(
    raw_bonds: list[dict[str, Any]],
    snapshot: MarketSnapshotInput | dict[str, Any] | None,
    *,
    include_trace: bool = True,
    workers: int = 1,
) -> BatchPricingResult:
    """Price a batch of raw bond records against a validated MarketSnapshot."""
    if workers < 1:
        raise ValueError("workers must be >= 1.")

    # Fail fast on invalid global market snapshot settings
    curve: DiscountCurve | None = None
    if snapshot is not None:
        snap_model = (
            snapshot
            if isinstance(snapshot, MarketSnapshotInput)
            else MarketSnapshotInput.model_validate(snapshot)
        )
        curve = DiscountCurve.from_snapshot(snap_model)

    t0 = time.perf_counter()
    if workers == 1 or len(raw_bonds) < 64:
        results = [
            price_single_raw(raw, curve, include_trace=include_trace) for raw in raw_bonds
        ]
    else:
        chunk = max(1, len(raw_bonds) // (workers * 4))
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(curve, include_trace),
        ) as pool:
            results = list(pool.map(_worker_price_one, raw_bonds, chunksize=chunk))
    elapsed_s = max(1e-9, time.perf_counter() - t0)

    succeeded = sum(1 for r in results if r.status == "OK")
    failed = len(results) - succeeded

    return BatchPricingResult(
        summary=BatchSummary(
            total=len(results),
            succeeded=succeeded,
            failed=failed,
            elapsed_ms=elapsed_s * 1000.0,
            throughput_bonds_per_sec=len(results) / elapsed_s,
            workers=workers,
            snapshot_id=curve.snapshot_id if curve is not None else None,
            convention_version=CONVENTION_REGISTRY_VERSION,
            engine_version=ENGINE_VERSION,
        ),
        results=results,
    )


def load_bonds_file(path: Path) -> list[dict[str, Any]]:
    """Load bond records from JSON or CSV, converting empty CSV cells to None."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "bonds" in data:
            return list(data["bonds"])
        if isinstance(data, list):
            return data
        raise ValueError("JSON bond file must be a list of bond objects or {'bonds': [...]}.")

    if suffix == ".csv":
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cleaned: dict[str, Any] = {}
                for k, v in row.items():
                    if k is None:
                        continue
                    val = v.strip() if isinstance(v, str) else v
                    if val == "":
                        continue
                    if k in {"eom_rule", "adjust_accrual_dates"}:
                        cleaned[k] = val.lower() in {"true", "1", "yes"}
                    else:
                        cleaned[k] = val
                records.append(cleaned)
        return records

    raise ValueError(f"Unsupported bond file format: {path.suffix}")


def write_batch_csv(result: BatchPricingResult, out_path: Path) -> None:
    """Write flat summary CSV of batch pricing outputs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "instrument_id",
        "status",
        "currency",
        "settlement_date",
        "clean_price",
        "dirty_price",
        "accrued_interest",
        "clean_price_pct",
        "dirty_price_pct",
        "ytm",
        "ytm_status",
        "macaulay_duration",
        "modified_duration",
        "convexity",
        "dv01",
        "error_code",
        "error_message",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in result.results:
            writer.writerow(
                {
                    "instrument_id": r.instrument_id,
                    "status": r.status,
                    "currency": r.currency or "",
                    "settlement_date": r.settlement_date.isoformat() if r.settlement_date else "",
                    "clean_price": r.clean_price or "",
                    "dirty_price": r.dirty_price or "",
                    "accrued_interest": r.accrued_interest or "",
                    "clean_price_pct": r.clean_price_pct or "",
                    "dirty_price_pct": r.dirty_price_pct or "",
                    "ytm": f"{r.ytm_result.ytm:.8f}" if r.ytm_result and r.ytm_result.ytm is not None else "",
                    "ytm_status": r.ytm_result.status if r.ytm_result else "",
                    "macaulay_duration": f"{r.risk_metrics.macaulay_duration:.6f}"
                    if r.risk_metrics and r.risk_metrics.macaulay_duration is not None
                    else "",
                    "modified_duration": f"{r.risk_metrics.modified_duration:.6f}"
                    if r.risk_metrics and r.risk_metrics.modified_duration is not None
                    else "",
                    "convexity": f"{r.risk_metrics.convexity:.6f}"
                    if r.risk_metrics and r.risk_metrics.convexity is not None
                    else "",
                    "dv01": f"{r.risk_metrics.dv01:.6f}"
                    if r.risk_metrics and r.risk_metrics.dv01 is not None
                    else "",
                    "error_code": r.error_code or "",
                    "error_message": r.error_message or "",
                }
            )
