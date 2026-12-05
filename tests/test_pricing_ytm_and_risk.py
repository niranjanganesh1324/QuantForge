"""Pricing edge cases, YTM solver robustness, market-data adversarial cases, and risk parity."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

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
from quantforge.domain.validation import QuantForgeValidationError
from quantforge.engine.cashflows import generate_cash_flows
from quantforge.engine.curve import DiscountCurve
from quantforge.engine.pricer import price_bond
from quantforge.engine.schedule import generate_schedule
from quantforge.engine.ytm import pv_from_yield, yield_times_and_amounts


def _flat_snapshot(
    as_of: date,
    cont_rate: float,
    *,
    max_tenor: float = 30.0,
    extrapolation: ExtrapolationPolicy = ExtrapolationPolicy.REJECT,
    max_stale_days: int | None = None,
) -> MarketSnapshotInput:
    return MarketSnapshotInput(
        snapshot_id="FLAT_TEST",
        as_of=as_of,
        curve_id="FLAT_CURVE",
        curve_nodes=[
            CurveNodeInput(tenor_years=1.0, zero_rate=cont_rate),
            CurveNodeInput(tenor_years=max_tenor, zero_rate=cont_rate),
        ],
        interpolation_method=InterpolationMethod.LOG_LINEAR_DF,
        compounding_basis=CompoundingBasis.CONTINUOUS,
        curve_day_count=DayCountBasis.ACT_365F,
        extrapolation_policy=extrapolation,
        max_stale_days=max_stale_days,
    )


def test_par_bond_ytm_and_clean_price_exactness() -> None:
    # Semi-annual 6% bond settled on coupon date priced at 1000 -> YTM == 0.06 exactly
    bond = BondInput(
        instrument_id="PAR_SEMI",
        currency="USD",
        face_value=Decimal("1000"),
        issue_date=date(2024, 1, 15),
        dated_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=Decimal("0.06"),
        frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountBasis.ACT_ACT_ICMA,
        calendar_id=CalendarId.WEEKEND_ONLY,
        business_day_rule=BusinessDayRule.UNADJUSTED,
        settlement_date=date(2026, 1, 15),
        target_clean_price=Decimal("1000"),
        yield_compounding_basis=CompoundingBasis.COMPOUNDED,
        yield_compounding_frequency=2,
        yield_day_count=DayCountBasis.ACT_ACT_ICMA,
    )
    out = price_bond(bond, curve=None)
    assert Decimal(out.accrued_interest) == Decimal("0.000000")
    assert Decimal(out.clean_price) == Decimal("1000.000000")
    assert Decimal(out.dirty_price) == Decimal("1000.000000")
    assert out.ytm_result is not None and out.ytm_result.status == "CONVERGED"
    assert abs(out.ytm_result.ytm - 0.06) < 1e-11


def test_zero_coupon_bond_and_negative_yield() -> None:
    as_of = date(2026, 1, 15)
    # Negative yield (-1% continuous) -> DF > 1 -> price > par
    curve = DiscountCurve.from_snapshot(_flat_snapshot(as_of, -0.01))
    bond = BondInput(
        instrument_id="ZERO_NEG_YLD",
        currency="EUR",
        face_value=Decimal("1000"),
        issue_date=as_of,
        maturity_date=date(2031, 1, 15),
        coupon_rate=Decimal("0"),
        frequency=CouponFrequency.ZERO,
        day_count=DayCountBasis.ACT_365F,
        calendar_id=CalendarId.WEEKEND_ONLY,
        business_day_rule=BusinessDayRule.UNADJUSTED,
        settlement_date=as_of,
        yield_compounding_basis=CompoundingBasis.CONTINUOUS,
    )
    out = price_bond(bond, curve)
    assert Decimal(out.dirty_price) > Decimal("1000")
    assert out.ytm_result is not None and out.ytm_result.status == "CONVERGED"
    assert abs(out.ytm_result.ytm - (-0.01)) < 1e-9


def test_ex_coupon_boundary_continuity() -> None:
    as_of = date(2026, 5, 1)
    curve = DiscountCurve.from_snapshot(_flat_snapshot(as_of, 0.04))
    # Payment date 2026-05-25 (Monday; ex_coupon_days=5 business days -> ex-date = 2026-05-18)
    common = dict(
        instrument_id="EX_CPN",
        currency="GBP",
        face_value=Decimal("1000"),
        issue_date=date(2024, 5, 25),
        maturity_date=date(2029, 5, 25),
        coupon_rate=Decimal("0.05"),
        frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountBasis.ACT_ACT_ICMA,
        calendar_id=CalendarId.WEEKEND_ONLY,
        business_day_rule=BusinessDayRule.UNADJUSTED,
        ex_coupon_days=5,
        yield_compounding_basis=CompoundingBasis.COMPOUNDED,
        yield_compounding_frequency=2,
    )
    cum_out = price_bond(BondInput(**{**common, "settlement_date": date(2026, 5, 15)}), curve)
    ex_out = price_bond(BondInput(**{**common, "settlement_date": date(2026, 5, 18)}), curve)

    assert Decimal(cum_out.accrued_interest) > 0
    assert Decimal(ex_out.accrued_interest) < 0
    assert ex_out.trace[3].ex_coupon_applied is True
    assert Decimal(ex_out.trace[3].total_cash_flow) == Decimal("0")
    # Clean price remains close across the ex-coupon drop while dirty price drops by ~coupon
    assert abs(Decimal(cum_out.clean_price) - Decimal(ex_out.clean_price)) < Decimal("1.5")
    assert Decimal(cum_out.dirty_price) - Decimal(ex_out.dirty_price) > Decimal("20")


@pytest.mark.parametrize(
    "basis,freq",
    [
        (CompoundingBasis.COMPOUNDED, 2),
        (CompoundingBasis.CONTINUOUS, None),
        (CompoundingBasis.SIMPLE, None),
    ],
)
def test_risk_metrics_finite_difference_parity(basis: CompoundingBasis, freq: int | None) -> None:
    as_of = date(2026, 1, 15)
    curve = DiscountCurve.from_snapshot(_flat_snapshot(as_of, 0.048))
    bond = BondInput(
        instrument_id=f"RISK_{basis.value}",
        currency="USD",
        face_value=Decimal("1000"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2031, 1, 15),
        coupon_rate=Decimal("0.0525"),
        frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountBasis.ACT_365F,
        calendar_id=CalendarId.US_FED,
        business_day_rule=BusinessDayRule.MODIFIED_FOLLOWING,
        settlement_date=date(2026, 1, 16),
        yield_compounding_basis=basis,
        yield_compounding_frequency=freq,
    )
    out = price_bond(bond, curve)
    assert out.ytm_result is not None and out.ytm_result.ytm is not None
    assert out.risk_metrics is not None

    y = out.ytm_result.ytm
    sched = generate_schedule(bond)
    cfs = generate_cash_flows(bond, sched)
    times, amounts = yield_times_and_amounts(bond, cfs)

    h = 1e-5
    p0 = pv_from_yield(y, times, amounts, basis, freq)
    p_up = pv_from_yield(y + h, times, amounts, basis, freq)
    p_dn = pv_from_yield(y - h, times, amounts, basis, freq)

    fd_mod_dur = -(p_up - p_dn) / (2.0 * h * p0)
    fd_conv = (p_up - 2.0 * p0 + p_dn) / (h * h * p0)

    assert abs(out.risk_metrics.modified_duration - fd_mod_dur) < 1e-5
    assert abs(out.risk_metrics.convexity - fd_conv) < 1e-4
    assert abs(out.risk_metrics.dv01 - fd_mod_dur * p0 * 1e-4) < 1e-4


def test_ytm_unbracketed_explicit_failure() -> None:
    # Target dirty price far above maximum attainable PV in continuous search domain [-5.0, 50.0]
    bond = BondInput(
        instrument_id="UNBRACKETED",
        currency="USD",
        face_value=Decimal("1000"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 7, 15),
        coupon_rate=Decimal("0.04"),
        frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountBasis.ACT_365F,
        calendar_id=CalendarId.WEEKEND_ONLY,
        business_day_rule=BusinessDayRule.UNADJUSTED,
        settlement_date=date(2026, 1, 15),
        target_dirty_price=Decimal("50000"),
        yield_compounding_basis=CompoundingBasis.CONTINUOUS,
    )
    out = price_bond(bond, curve=None)
    assert out.ytm_result is not None
    assert out.ytm_result.status == "NOT_BRACKETED"
    assert out.ytm_result.ytm is None


def test_market_data_adversarial_cases() -> None:
    as_of = date(2026, 1, 15)

    # Duplicate nodes
    with pytest.raises(QuantForgeValidationError, match="DUPLICATE_CURVE_NODE"):
        DiscountCurve.from_snapshot(
            MarketSnapshotInput(
                snapshot_id="DUP",
                as_of=as_of,
                curve_id="C",
                curve_nodes=[
                    CurveNodeInput(tenor_years=1.0, discount_factor=0.95),
                    CurveNodeInput(tenor_years=1.0, discount_factor=0.94),
                ],
            )
        )

    # Unsorted nodes
    with pytest.raises(QuantForgeValidationError, match="UNSORTED_CURVE_NODES"):
        DiscountCurve.from_snapshot(
            MarketSnapshotInput(
                snapshot_id="UNSORTED",
                as_of=as_of,
                curve_id="C",
                curve_nodes=[
                    CurveNodeInput(tenor_years=2.0, discount_factor=0.90),
                    CurveNodeInput(tenor_years=1.0, discount_factor=0.95),
                ],
            )
        )

    # Negative / zero DF
    with pytest.raises(ValidationError):
        CurveNodeInput(tenor_years=1.0, discount_factor=0.0)
    with pytest.raises(ValidationError):
        CurveNodeInput(tenor_years=1.0, discount_factor=math.nan)

    # Extrapolation rejected by default
    short_curve = DiscountCurve.from_snapshot(_flat_snapshot(as_of, 0.04, max_tenor=2.0))
    with pytest.raises(QuantForgeValidationError, match="CURVE_EXTRAPOLATION_REJECTED"):
        short_curve.df_at_tenor(5.0)

    # Stale snapshot rejected
    stale_curve = DiscountCurve.from_snapshot(_flat_snapshot(as_of, 0.04, max_stale_days=5))
    with pytest.raises(QuantForgeValidationError, match="STALE_MARKET_SNAPSHOT"):
        stale_curve.forward_df(date(2026, 2, 1), date(2026, 6, 1))
