"""Unit and edge-case tests for calendars, day-count conventions, and schedule generation."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from quantforge.conventions.calendars import adjust_date, is_business_day
from quantforge.conventions.daycount import day_count_fraction
from quantforge.conventions.registry import (
    BusinessDayRule,
    CalendarId,
    CompoundingBasis,
    CouponFrequency,
    DayCountBasis,
    StubRule,
)
from quantforge.domain.models import BondInput
from quantforge.domain.validation import QuantForgeValidationError
from quantforge.engine.schedule import generate_schedule


def test_modified_following_crosses_month_boundary() -> None:
    # 2026-05-31 is Sunday -> Following is 2026-06-01 (next month), so Modified Following -> 2026-05-29 (Friday)
    d = date(2026, 5, 31)
    assert adjust_date(d, BusinessDayRule.FOLLOWING, CalendarId.WEEKEND_ONLY) == date(2026, 6, 1)
    assert adjust_date(d, BusinessDayRule.MODIFIED_FOLLOWING, CalendarId.WEEKEND_ONLY) == date(2026, 5, 29)
    assert adjust_date(d, BusinessDayRule.PRECEDING, CalendarId.WEEKEND_ONLY) == date(2026, 5, 29)
    assert adjust_date(d, BusinessDayRule.UNADJUSTED, CalendarId.WEEKEND_ONLY) == date(2026, 5, 31)


def test_algorithmic_holidays() -> None:
    # 2026 Good Friday is April 3; Easter Monday is April 6
    assert not is_business_day(date(2026, 4, 3), CalendarId.TARGET2)
    assert not is_business_day(date(2026, 4, 6), CalendarId.TARGET2)
    assert not is_business_day(date(2026, 4, 3), CalendarId.US_SIFMA)
    assert is_business_day(date(2026, 4, 3), CalendarId.US_FED)
    # Jul 4, 2026 is Saturday -> US Fed observes Friday Jul 3
    assert not is_business_day(date(2026, 7, 3), CalendarId.US_FED)
    # UK Early May bank holiday 2026: first Monday of May -> May 4
    assert not is_business_day(date(2026, 5, 4), CalendarId.UK_GILT)


def test_day_count_reference_values() -> None:
    # ACT/360 & ACT/365F across leap Feb
    s, e = date(2024, 1, 31), date(2024, 3, 1)
    assert day_count_fraction(s, e, DayCountBasis.ACT_360) == Decimal(30) / Decimal(360)
    assert day_count_fraction(s, e, DayCountBasis.ACT_365F) == Decimal(30) / Decimal(365)

    # 30/360 US Feb EOM to Mar 31 -> 30 days
    assert day_count_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCountBasis.THIRTY_360_US) == Decimal(30) / Decimal(360)
    # 30/360 US Feb EOM to Feb EOM next year -> 360 days = 1
    assert day_count_fraction(date(2024, 2, 29), date(2025, 2, 28), DayCountBasis.THIRTY_360_US) == Decimal(1)

    # 30E/360: 2024-01-31 to 2024-02-29 -> 30*(1) + (29 - 30) = 29 days
    assert day_count_fraction(date(2024, 1, 31), date(2024, 2, 29), DayCountBasis.THIRTY_E_360) == Decimal(29) / Decimal(360)

    # ACT/ACT ISDA spanning leap 2024 and non-leap 2025
    isda = day_count_fraction(date(2024, 7, 1), date(2025, 7, 1), DayCountBasis.ACT_ACT_ISDA)
    expected_isda = Decimal(184) / Decimal(366) + Decimal(181) / Decimal(365)
    assert abs(isda - expected_isda) < Decimal("1e-18")

    # ACT/ACT ICMA regular semi-annual period = exact 0.5
    icma = day_count_fraction(
        date(2024, 5, 15),
        date(2024, 11, 15),
        DayCountBasis.ACT_ACT_ICMA,
        frequency=CouponFrequency.SEMI_ANNUAL,
        ref_start=date(2024, 5, 15),
        ref_end=date(2024, 11, 15),
    )
    assert icma == Decimal("0.5")

    # ACT/ACT ICMA long first stub: 2024-01-15 to 2024-11-15 (notional ref [2024-05-15, 2024-11-15])
    icma_long = day_count_fraction(
        date(2024, 1, 15),
        date(2024, 11, 15),
        DayCountBasis.ACT_ACT_ICMA,
        frequency=CouponFrequency.SEMI_ANNUAL,
        ref_start=date(2024, 5, 15),
        ref_end=date(2024, 11, 15),
    )
    notional_prev_days = (date(2024, 5, 15) - date(2023, 11, 15)).days
    sub_days = (date(2024, 5, 15) - date(2024, 1, 15)).days
    expected_long = Decimal(sub_days) / (Decimal(2) * Decimal(notional_prev_days)) + Decimal("0.5")
    assert abs(icma_long - expected_long) < Decimal("1e-18")


def test_ambiguous_act_act_rejected() -> None:
    with pytest.raises(ValidationError, match="ACT/ACT_ICMA"):
        BondInput(
            instrument_id="BAD_DC",
            currency="USD",
            face_value=Decimal("1000"),
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            coupon_rate=Decimal("0.04"),
            frequency=CouponFrequency.SEMI_ANNUAL,
            day_count="ACT/ACT",  # type: ignore[arg-type]
            calendar_id=CalendarId.US_FED,
            business_day_rule=BusinessDayRule.FOLLOWING,
            settlement_date=date(2025, 1, 15),
            yield_compounding_basis=CompoundingBasis.COMPOUNDED,
            yield_compounding_frequency=2,
        )


def test_schedule_eom_leap_and_stubs() -> None:
    base_kwargs = dict(
        instrument_id="EOM_QUART",
        currency="USD",
        face_value=Decimal("1000"),
        issue_date=date(2024, 2, 29),
        dated_date=date(2024, 2, 29),
        maturity_date=date(2025, 2, 28),
        coupon_rate=Decimal("0.04"),
        frequency=CouponFrequency.QUARTERLY,
        day_count=DayCountBasis.ACT_365F,
        calendar_id=CalendarId.WEEKEND_ONLY,
        business_day_rule=BusinessDayRule.UNADJUSTED,
        settlement_date=date(2024, 6, 1),
        eom_rule=True,
        yield_compounding_basis=CompoundingBasis.COMPOUNDED,
        yield_compounding_frequency=4,
    )
    sched = generate_schedule(BondInput(**base_kwargs))
    ends = [p.unadjusted_end for p in sched]
    assert ends == [
        date(2024, 5, 31),
        date(2024, 8, 31),
        date(2024, 11, 30),
        date(2025, 2, 28),
    ]
    assert all(not p.is_stub for p in sched)

    # Irregular start with stub_rule=NONE must fail explicitly
    with pytest.raises(QuantForgeValidationError, match="INVALID_SCHEDULE"):
        generate_schedule(
            BondInput(
                **{
                    **base_kwargs,
                    "issue_date": date(2024, 3, 15),
                    "dated_date": date(2024, 3, 15),
                    "stub_rule": StubRule.NONE,
                }
            )
        )

    # SHORT_FIRST and LONG_FIRST stubs
    s_short = generate_schedule(
        BondInput(
            **{
                **base_kwargs,
                "issue_date": date(2024, 3, 15),
                "dated_date": date(2024, 3, 15),
                "stub_rule": StubRule.SHORT_FIRST,
            }
        )
    )
    assert s_short[0].is_stub and s_short[0].stub_type == "SHORT_FIRST"
    assert s_short[0].unadjusted_end == date(2024, 5, 31)

    s_long = generate_schedule(
        BondInput(
            **{
                **base_kwargs,
                "issue_date": date(2024, 3, 15),
                "dated_date": date(2024, 3, 15),
                "stub_rule": StubRule.LONG_FIRST,
            }
        )
    )
    assert s_long[0].is_stub and s_long[0].stub_type == "LONG_FIRST"
    assert s_long[0].unadjusted_end == date(2024, 8, 31)

    # SHORT_LAST and LONG_LAST stubs
    s_sl = generate_schedule(
        BondInput(
            **{
                **base_kwargs,
                "maturity_date": date(2025, 4, 15),
                "stub_rule": StubRule.SHORT_LAST,
            }
        )
    )
    assert s_sl[-1].is_stub and s_sl[-1].stub_type == "SHORT_LAST"
    assert s_sl[-1].unadjusted_end == date(2025, 4, 15)

    s_ll = generate_schedule(
        BondInput(
            **{
                **base_kwargs,
                "maturity_date": date(2025, 4, 15),
                "stub_rule": StubRule.LONG_LAST,
            }
        )
    )
    assert s_ll[-1].is_stub and s_ll[-1].stub_type == "LONG_LAST"
    assert s_ll[-1].unadjusted_end == date(2025, 4, 15)
    assert s_ll[-1].unadjusted_start == date(2024, 11, 30)
