"""Property-based and system-invariant verification tests (PRD Section 9.1)."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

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
from quantforge.domain.models import BondInput, CurveNodeInput, MarketSnapshotInput
from quantforge.engine.curve import DiscountCurve
from quantforge.engine.pricer import price_bond
from quantforge.pipeline.batch import run_batch


def _make_curve(as_of: date, rate: float = 0.045) -> MarketSnapshotInput:
    return MarketSnapshotInput(
        snapshot_id="INV_SNAP",
        as_of=as_of,
        curve_id="INV_CURVE",
        curve_nodes=[
            CurveNodeInput(tenor_years=0.25, zero_rate=rate),
            CurveNodeInput(tenor_years=5.0, zero_rate=rate + 0.005),
            CurveNodeInput(tenor_years=35.0, zero_rate=rate + 0.01),
        ],
        interpolation_method=InterpolationMethod.LOG_LINEAR_DF,
        compounding_basis=CompoundingBasis.CONTINUOUS,
        curve_day_count=DayCountBasis.ACT_365F,
        extrapolation_policy=ExtrapolationPolicy.FLAT_FORWARD,
    )


@settings(max_examples=60, deadline=None)
@given(
    face=st.sampled_from([Decimal("100"), Decimal("1000"), Decimal("50000")]),
    coupon=st.decimals(min_value=Decimal("0"), max_value=Decimal("0.15"), places=4),
    freq=st.sampled_from(
        [
            CouponFrequency.ANNUAL,
            CouponFrequency.SEMI_ANNUAL,
            CouponFrequency.QUARTERLY,
            CouponFrequency.MONTHLY,
        ]
    ),
    dc=st.sampled_from(
        [
            DayCountBasis.ACT_360,
            DayCountBasis.ACT_365F,
            DayCountBasis.THIRTY_360_US,
            DayCountBasis.THIRTY_E_360,
            DayCountBasis.ACT_ACT_ISDA,
            DayCountBasis.ACT_ACT_ICMA,
        ]
    ),
    bday=st.sampled_from(list(BusinessDayRule)),
    stub=st.sampled_from([StubRule.SHORT_FIRST, StubRule.LONG_FIRST, StubRule.SHORT_LAST, StubRule.LONG_LAST]),
    rmode=st.sampled_from(list(RoundingMode)),
    years=st.integers(min_value=2, max_value=12),
    settle_offset=st.integers(min_value=0, max_value=400),
)
def test_non_negotiable_pricing_invariants(
    face: Decimal,
    coupon: Decimal,
    freq: CouponFrequency,
    dc: DayCountBasis,
    bday: BusinessDayRule,
    stub: StubRule,
    rmode: RoundingMode,
    years: int,
    settle_offset: int,
) -> None:
    as_of = date(2026, 1, 15)
    issue = date(2024, 3, 20)
    maturity = date(2024 + years, 6, 30)
    settlement = as_of + timedelta(days=settle_offset)
    if settlement >= maturity:
        settlement = maturity - timedelta(days=5)

    bond = BondInput(
        instrument_id="HYP_BOND",
        currency="USD",
        face_value=face,
        issue_date=issue,
        dated_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=freq,
        day_count=dc,
        calendar_id=CalendarId.US_FED,
        business_day_rule=bday,
        settlement_date=settlement,
        stub_rule=stub,
        redemption_value=face,
        yield_compounding_basis=CompoundingBasis.COMPOUNDED,
        yield_compounding_frequency=2,
        rounding_mode=rmode,
    )
    curve = DiscountCurve.from_snapshot(_make_curve(as_of))
    out = price_bond(bond, curve, include_trace=True)

    assert out.status == "OK"
    assert len(out.trace) >= 1

    # Invariant 1: Payment dates strictly ordered, no duplicates
    pay_dates = [row.adjusted_payment_date for row in out.trace]
    assert pay_dates == sorted(pay_dates)
    assert len(pay_dates) == len(set(pay_dates))

    # Invariant 2: Principal redeemed exactly once at maturity, equals redemption_value
    principals = [Decimal(row.principal_cash_flow) for row in out.trace]
    assert sum(1 for p in principals if p > 0) == 1
    assert principals[-1] == face
    assert sum(principals) == face

    # Invariant 3: Coupon cash flows reconcile to coupon_rate * accrual_fraction * face_value
    for row in out.trace:
        expected_cpn = face * coupon * Decimal(row.accrual_fraction)
        assert abs(Decimal(row.coupon_cash_flow) - expected_cpn) < Decimal("1e-12")
        if row.discount_factor is not None:
            assert row.discount_factor > 0.0

    # Invariant 4: Dirty price = Clean price + Accrued interest exactly after output rounding
    clean = Decimal(out.clean_price)
    dirty = Decimal(out.dirty_price)
    accrued = Decimal(out.accrued_interest)
    assert dirty == clean + accrued

    # Invariant 5: PV reconciles to sum of discounted eligible cash flows
    pv_sum = sum((Decimal(row.present_value) for row in out.trace), Decimal(0))
    assert abs(dirty - pv_sum) <= Decimal("1e-5")

    # Invariant 6: YTM either converged with tiny residual or returned explicit non-converged status
    assert out.ytm_result is not None
    if out.ytm_result.status == "CONVERGED":
        assert out.ytm_result.ytm is not None
        assert out.ytm_result.residual is not None
        assert abs(out.ytm_result.residual) < 1e-5
    else:
        assert out.ytm_result.ytm is None


def test_batch_isolation_determinism_and_parallel_parity() -> None:
    as_of = date(2026, 5, 15)
    snapshot = _make_curve(as_of)

    valid_template = {
        "currency": "USD",
        "face_value": "1000",
        "issue_date": "2024-05-15",
        "dated_date": "2024-05-15",
        "maturity_date": "2030-05-15",
        "coupon_rate": "0.045",
        "frequency": "SEMI_ANNUAL",
        "day_count": "ACT/ACT_ICMA",
        "calendar_id": "US_FED",
        "business_day_rule": "MODIFIED_FOLLOWING",
        "settlement_date": "2026-05-18",
        "stub_rule": "SHORT_FIRST",
        "yield_compounding_basis": "COMPOUNDED",
        "yield_compounding_frequency": 2,
    }

    batch_rows = []
    for i in range(80):
        row = dict(valid_template)
        row["instrument_id"] = f"BOND_{i:03d}"
        if i in {5, 27, 63}:
            row["day_count"] = "ACT/ACT"  # Invalid row
        batch_rows.append(row)

    res_serial_1 = run_batch(batch_rows, snapshot, include_trace=True, workers=1)
    res_serial_2 = run_batch(batch_rows, snapshot, include_trace=True, workers=1)
    res_parallel = run_batch(batch_rows, snapshot, include_trace=True, workers=2)

    assert res_serial_1.summary.total == 80
    assert res_serial_1.summary.succeeded == 77
    assert res_serial_1.summary.failed == 3

    # Exact ordering and deterministic byte-identical results (excluding timing fields)
    assert [r.instrument_id for r in res_serial_1.results] == [f"BOND_{i:03d}" for i in range(80)]
    assert res_serial_1.results == res_serial_2.results
    assert res_serial_1.results == res_parallel.results
