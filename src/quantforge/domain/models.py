"""Typed domain schemas for QuantForge inputs, traces, outputs, and errors."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from quantforge.conventions.calendars import add_business_days
from quantforge.conventions.registry import (
    BusinessDayRule,
    CalendarId,
    CompoundingBasis,
    CouponFrequency,
    DayCountBasis,
    ExtrapolationPolicy,
    InterpolationMethod,
    RoundingMode,
    StubRule,
)


def _reject_ambiguous_day_count(value: Any) -> Any:
    if isinstance(value, str) and value.strip().upper() in {"ACT/ACT", "ACTUAL/ACTUAL"}:
        raise ValueError(
            "Ambiguous day_count 'ACT/ACT' is rejected. Specify 'ACT/ACT_ICMA' or 'ACT/ACT_ISDA'."
        )
    return value


def _check_finite_decimal(val: Decimal, name: str) -> Decimal:
    if not val.is_finite():
        raise ValueError(f"{name} must be a finite decimal.")
    return val


class BondInput(BaseModel):
    """Canonical normalized bond instrument specification."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    instrument_id: str = Field(min_length=1, max_length=128)
    currency: str = Field(min_length=3, max_length=3, pattern=r"^[A-Z]{3}$")
    face_value: Decimal
    issue_date: date
    dated_date: date | None = None
    maturity_date: date
    coupon_rate: Decimal
    frequency: CouponFrequency
    day_count: DayCountBasis
    calendar_id: CalendarId
    business_day_rule: BusinessDayRule
    settlement_date: date | None = None
    trade_date: date | None = None
    settlement_lag_days: int | None = Field(default=None, ge=0, le=30)
    stub_rule: StubRule = StubRule.SHORT_FIRST
    redemption_value: Decimal | None = None
    first_coupon_date: date | None = None
    last_coupon_date: date | None = None
    eom_rule: bool = True
    adjust_accrual_dates: bool = False
    ex_coupon_days: int = Field(default=0, ge=0, le=60)
    yield_compounding_basis: CompoundingBasis
    yield_compounding_frequency: int | None = Field(default=None, ge=1, le=365)
    yield_day_count: DayCountBasis | None = None
    target_clean_price: Decimal | None = None
    target_dirty_price: Decimal | None = None
    output_scale: int = Field(default=6, ge=0, le=12)
    rounding_mode: RoundingMode = RoundingMode.HALF_UP

    @field_validator("day_count", "yield_day_count", mode="before")
    @classmethod
    def _validate_day_count_explicit(cls, v: Any) -> Any:
        return _reject_ambiguous_day_count(v)

    @field_validator(
        "face_value",
        "coupon_rate",
        "redemption_value",
        "target_clean_price",
        "target_dirty_price",
    )
    @classmethod
    def _validate_decimals(cls, v: Decimal | None, info: Any) -> Decimal | None:
        if v is None:
            return None
        return _check_finite_decimal(v, info.field_name)

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> "BondInput":
        if self.face_value <= 0:
            raise ValueError("face_value must be strictly positive.")
        if self.coupon_rate < 0:
            raise ValueError("coupon_rate cannot be negative for fixed-rate bonds.")
        if self.frequency == CouponFrequency.ZERO and self.coupon_rate != 0:
            raise ValueError("Zero-coupon frequency requires coupon_rate == 0.")

        eff_dated = self.dated_date if self.dated_date is not None else self.issue_date
        if self.maturity_date <= eff_dated:
            raise ValueError("maturity_date must be strictly after dated_date.")
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date.")

        if self.redemption_value is not None and self.redemption_value <= 0:
            raise ValueError("redemption_value must be strictly positive.")

        if self.first_coupon_date is not None:
            if not (eff_dated < self.first_coupon_date <= self.maturity_date):
                raise ValueError("first_coupon_date must lie in (dated_date, maturity_date].")
        if self.last_coupon_date is not None:
            if not (eff_dated <= self.last_coupon_date < self.maturity_date):
                raise ValueError("last_coupon_date must lie in [dated_date, maturity_date).")
        if (
            self.first_coupon_date is not None
            and self.last_coupon_date is not None
            and self.first_coupon_date > self.last_coupon_date
        ):
            raise ValueError("first_coupon_date cannot exceed last_coupon_date.")

        if self.settlement_date is None and self.trade_date is None:
            raise ValueError("Either settlement_date or trade_date (with settlement_lag_days) is required.")
        if self.settlement_date is None and self.settlement_lag_days is None:
            raise ValueError("settlement_lag_days is required when settlement_date is omitted.")
        if self.settlement_date is not None and self.trade_date is not None:
            if self.settlement_date < self.trade_date:
                raise ValueError("settlement_date cannot precede trade_date.")

        if (
            self.yield_compounding_basis == CompoundingBasis.COMPOUNDED
            and self.yield_compounding_frequency is None
        ):
            raise ValueError(
                "yield_compounding_frequency must be explicitly provided when yield_compounding_basis is COMPOUNDED."
            )

        if self.target_clean_price is not None and self.target_dirty_price is not None:
            raise ValueError("Provide at most one of target_clean_price or target_dirty_price.")
        if self.target_clean_price is not None and self.target_clean_price <= 0:
            raise ValueError("target_clean_price must be strictly positive.")
        if self.target_dirty_price is not None and self.target_dirty_price <= 0:
            raise ValueError("target_dirty_price must be strictly positive.")

        return self

    @property
    def effective_dated_date(self) -> date:
        return self.dated_date if self.dated_date is not None else self.issue_date

    @property
    def effective_redemption_value(self) -> Decimal:
        return self.redemption_value if self.redemption_value is not None else self.face_value

    @property
    def effective_yield_day_count(self) -> DayCountBasis:
        return self.yield_day_count if self.yield_day_count is not None else self.day_count

    def resolve_settlement_date(self) -> date:
        if self.settlement_date is not None:
            return self.settlement_date
        assert self.trade_date is not None and self.settlement_lag_days is not None
        return add_business_days(self.trade_date, self.settlement_lag_days, self.calendar_id)


class CurveNodeInput(BaseModel):
    """Single node in a market discount or zero-rate curve."""

    model_config = ConfigDict(extra="forbid")

    node_date: date | None = None
    tenor_years: float | None = None
    discount_factor: float | None = None
    zero_rate: float | None = None

    @model_validator(mode="after")
    def _validate_node(self) -> "CurveNodeInput":
        if self.node_date is None and self.tenor_years is None:
            raise ValueError("Curve node must specify either node_date or tenor_years.")
        if self.tenor_years is not None:
            if not math.isfinite(self.tenor_years) or self.tenor_years < 0:
                raise ValueError("tenor_years must be finite and >= 0.")
        if self.discount_factor is None and self.zero_rate is None:
            raise ValueError("Curve node must specify either discount_factor or zero_rate.")
        if self.discount_factor is not None and self.zero_rate is not None:
            raise ValueError("Curve node cannot specify both discount_factor and zero_rate.")
        if self.discount_factor is not None:
            if not math.isfinite(self.discount_factor) or self.discount_factor <= 0:
                raise ValueError("discount_factor must be finite and strictly positive.")
        if self.zero_rate is not None:
            if not math.isfinite(self.zero_rate):
                raise ValueError("zero_rate must be finite.")
        return self


class MarketSnapshotInput(BaseModel):
    """Immutable market-data snapshot for discounting."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    snapshot_id: str = Field(min_length=1, max_length=128)
    as_of: date
    curve_id: str = Field(min_length=1, max_length=128)
    curve_nodes: list[CurveNodeInput] = Field(min_length=1)
    interpolation_method: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF
    compounding_basis: CompoundingBasis = CompoundingBasis.CONTINUOUS
    compounding_frequency: int | None = Field(default=None, ge=1, le=365)
    curve_day_count: DayCountBasis = DayCountBasis.ACT_365F
    extrapolation_policy: ExtrapolationPolicy = ExtrapolationPolicy.REJECT
    source_label: str = Field(default="fixture", min_length=1, max_length=128)
    max_stale_days: int | None = Field(default=None, ge=0)

    @field_validator("curve_day_count", mode="before")
    @classmethod
    def _validate_curve_dc(cls, v: Any) -> Any:
        return _reject_ambiguous_day_count(v)

    @model_validator(mode="after")
    def _validate_curve(self) -> "MarketSnapshotInput":
        if (
            self.compounding_basis == CompoundingBasis.COMPOUNDED
            and self.compounding_frequency is None
        ):
            raise ValueError(
                "compounding_frequency must be specified when curve compounding_basis is COMPOUNDED."
            )
        return self


class TraceCashFlowRow(BaseModel):
    """Per-period calculation trace row."""

    period_index: int
    period_start: date
    period_end: date
    unadjusted_payment_date: date
    adjusted_payment_date: date
    is_stub: bool
    stub_type: str | None
    eligible_for_buyer: bool
    ex_coupon_applied: bool
    accrual_fraction: str
    coupon_cash_flow: str
    principal_cash_flow: str
    total_cash_flow: str
    discount_factor: float | None
    present_value: str


class YTMResult(BaseModel):
    """Safeguarded YTM solver output with explicit convergence status."""

    status: Literal["CONVERGED", "NOT_BRACKETED", "MAX_ITERATIONS", "INVALID_CASH_FLOWS", "SKIPPED"]
    ytm: float | None
    iterations: int
    residual: float | None
    compounding_basis: str
    compounding_frequency: int | None
    day_count: str
    message: str


class RiskMetrics(BaseModel):
    """Yield-based fixed-income risk analytics."""

    macaulay_duration: float | None
    modified_duration: float | None
    convexity: float | None
    dv01: float | None
    dv01_per_100_par: float | None


class PricingOutput(BaseModel):
    """Complete deterministic valuation output for a single bond."""

    status: Literal["OK", "ERROR"] = "OK"
    instrument_id: str
    currency: str | None = None
    settlement_date: date | None = None
    valuation_as_of: date | None = None
    snapshot_id: str | None = None
    convention_version: str
    engine_version: str
    clean_price: str | None = None
    dirty_price: str | None = None
    accrued_interest: str | None = None
    clean_price_pct: str | None = None
    dirty_price_pct: str | None = None
    accrued_interest_pct: str | None = None
    ytm_result: YTMResult | None = None
    risk_metrics: RiskMetrics | None = None
    warnings: list[str] = Field(default_factory=list)
    trace: list[TraceCashFlowRow] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
