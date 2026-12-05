"""Optional FastAPI REST adapter and lightweight offline Web UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, ValidationError

from quantforge import CONVENTION_REGISTRY_VERSION, ENGINE_VERSION
from quantforge.analytics.elasticity import (
    ElasticityObservation,
    ElasticityOutput,
    estimate_price_elasticity,
)
from quantforge.conventions.registry import get_convention_registry
from quantforge.domain.models import BondInput, MarketSnapshotInput, PricingOutput
from quantforge.domain.validation import QuantForgeValidationError
from quantforge.engine.curve import DiscountCurve
from quantforge.engine.pricer import price_bond
from quantforge.pipeline.batch import BatchPricingResult, run_batch

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SinglePriceRequest(BaseModel):
    bond: BondInput
    snapshot: MarketSnapshotInput | None = None
    include_trace: bool = True


class BatchPriceRequest(BaseModel):
    bonds: list[dict[str, Any]]
    snapshot: MarketSnapshotInput | None = None
    include_trace: bool = False
    workers: int = Field(default=1, ge=1, le=16)


class ElasticityRequest(BaseModel):
    observations: list[ElasticityObservation]
    price_shocks_pct: list[float] | None = None
    confidence_level: float = Field(default=0.95, gt=0.5, lt=1.0)


def create_app() -> FastAPI:
    app = FastAPI(
        title="QuantForge API",
        version=ENGINE_VERSION,
        description="Deterministic, convention-aware bond pricing and elasticity analytics engine",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "engine_version": ENGINE_VERSION,
            "convention_version": CONVENTION_REGISTRY_VERSION,
        }

    @app.get("/conventions")
    def conventions() -> dict[str, Any]:
        meta = get_convention_registry()
        return {
            "registry_version": meta.registry_version,
            "day_counts": meta.day_counts,
            "frequencies": meta.frequencies,
            "business_day_rules": meta.business_day_rules,
            "stub_rules": meta.stub_rules,
            "calendars": meta.calendars,
            "compounding_bases": meta.compounding_bases,
            "interpolation_methods": meta.interpolation_methods,
            "extrapolation_policies": meta.extrapolation_policies,
            "rounding_modes": meta.rounding_modes,
        }

    @app.get("/api/sample")
    def sample_payload() -> dict[str, Any]:
        data_dir = Path(__file__).resolve().parents[3] / "data"
        snap_path = data_dir / "sample_market_snapshot.json"
        bonds_path = data_dir / "sample_bonds.json"
        el_path = data_dir / "sample_elasticity.json"
        if not (snap_path.exists() and bonds_path.exists() and el_path.exists()):
            raise HTTPException(status_code=404, detail="Sample fixtures not found.")
        return {
            "snapshot": json.loads(snap_path.read_text(encoding="utf-8")),
            "bonds": json.loads(bonds_path.read_text(encoding="utf-8")),
            "elasticity": json.loads(el_path.read_text(encoding="utf-8")),
        }

    @app.post("/api/price", response_model=PricingOutput)
    def api_price(req: SinglePriceRequest) -> PricingOutput:
        try:
            curve = DiscountCurve.from_snapshot(req.snapshot) if req.snapshot else None
            return price_bond(req.bond, curve, include_trace=req.include_trace)
        except (QuantForgeValidationError, ValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/batch", response_model=BatchPricingResult)
    def api_batch(req: BatchPriceRequest) -> BatchPricingResult:
        try:
            return run_batch(
                req.bonds,
                req.snapshot,
                include_trace=req.include_trace,
                workers=req.workers,
            )
        except (QuantForgeValidationError, ValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/elasticity", response_model=ElasticityOutput)
    def api_elasticity(req: ElasticityRequest) -> ElasticityOutput:
        try:
            return estimate_price_elasticity(
                req.observations,
                price_shocks_pct=req.price_shocks_pct,
                confidence_level=req.confidence_level,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    return app


app = create_app()
