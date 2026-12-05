"""Deterministic coupon and principal payment schedule engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from quantforge.conventions.calendars import adjust_date
from quantforge.conventions.dates import add_months, is_last_day_of_month
from quantforge.conventions.registry import (
    BusinessDayRule,
    CalendarId,
    CouponFrequency,
    StubRule,
)
from quantforge.domain.models import BondInput
from quantforge.domain.validation import QuantForgeValidationError


@dataclass(frozen=True, slots=True)
class SchedulePeriod:
    """Single contractual accrual and payment period."""

    period_index: int
    unadjusted_start: date
    unadjusted_end: date
    adjusted_start: date
    adjusted_end: date
    unadjusted_payment_date: date
    adjusted_payment_date: date
    ref_start: date
    ref_end: date
    is_stub: bool
    stub_type: str | None


def _build_period(
    idx: int,
    u_start: date,
    u_end: date,
    ref_start: date,
    ref_end: date,
    is_stub: bool,
    stub_type: str | None,
    bday_rule: BusinessDayRule,
    calendar_id: CalendarId,
) -> SchedulePeriod:
    adj_start = adjust_date(u_start, bday_rule, calendar_id)
    adj_end = adjust_date(u_end, bday_rule, calendar_id)
    return SchedulePeriod(
        period_index=idx,
        unadjusted_start=u_start,
        unadjusted_end=u_end,
        adjusted_start=adj_start,
        adjusted_end=adj_end,
        unadjusted_payment_date=u_end,
        adjusted_payment_date=adj_end,
        ref_start=ref_start,
        ref_end=ref_end,
        is_stub=is_stub,
        stub_type=stub_type,
    )


def _generate_backward(
    dated_date: date,
    maturity_date: date,
    months: int,
    stub_rule: StubRule,
    preserve_eom: bool,
) -> list[tuple[date, date, date, date, bool, str | None]]:
    """Generate (u_start, u_end, ref_start, ref_end, is_stub, stub_type) stepping backward."""
    anchor_day = maturity_date.day
    dates: list[date] = [maturity_date]
    k = 1
    while True:
        prev_d = add_months(
            maturity_date, -k * months, preserve_eom=preserve_eom, anchor_day=anchor_day
        )
        if prev_d <= dated_date:
            break
        dates.append(prev_d)
        k += 1

    # Step one further back for notional reference period of the first boundary
    notional_before_first = add_months(
        maturity_date, -k * months, preserve_eom=preserve_eom, anchor_day=anchor_day
    )
    dates.reverse()

    if notional_before_first == dated_date and len(dates) >= 1:
        # Exact alignment: prepend dated_date, zero stubs
        full_dates = [dated_date, *dates]
        return [
            (full_dates[i], full_dates[i + 1], full_dates[i], full_dates[i + 1], False, None)
            for i in range(len(full_dates) - 1)
        ]

    # There is a front remainder between dated_date and dates[0]
    if stub_rule == StubRule.NONE:
        raise QuantForgeValidationError(
            "INVALID_SCHEDULE",
            "stub_rule",
            f"Schedule from {dated_date} to {maturity_date} does not align to regular "
            f"{months}-month periods and stub_rule is NONE.",
        )

    if stub_rule == StubRule.LONG_FIRST and len(dates) >= 2:
        # Merge [dated_date, dates[0]] and [dates[0], dates[1]] into [dated_date, dates[1]]
        periods: list[tuple[date, date, date, date, bool, str | None]] = [
            (dated_date, dates[1], dates[0], dates[1], True, StubRule.LONG_FIRST.value)
        ]
        for i in range(1, len(dates) - 1):
            periods.append((dates[i], dates[i + 1], dates[i], dates[i + 1], False, None))
        return periods

    # SHORT_FIRST (or LONG_FIRST when total bond life < 2 periods)
    stub_label = (
        StubRule.LONG_FIRST.value
        if stub_rule == StubRule.LONG_FIRST
        else StubRule.SHORT_FIRST.value
    )
    periods = [
        (dated_date, dates[0], notional_before_first, dates[0], True, stub_label)
    ]
    for i in range(len(dates) - 1):
        periods.append((dates[i], dates[i + 1], dates[i], dates[i + 1], False, None))
    return periods


def _generate_forward(
    dated_date: date,
    maturity_date: date,
    months: int,
    stub_rule: StubRule,
    preserve_eom: bool,
) -> list[tuple[date, date, date, date, bool, str | None]]:
    """Generate (u_start, u_end, ref_start, ref_end, is_stub, stub_type) stepping forward."""
    anchor_day = dated_date.day
    dates: list[date] = [dated_date]
    k = 1
    while True:
        next_d = add_months(
            dated_date, k * months, preserve_eom=preserve_eom, anchor_day=anchor_day
        )
        if next_d >= maturity_date:
            break
        dates.append(next_d)
        k += 1

    notional_after_last = add_months(
        dated_date, k * months, preserve_eom=preserve_eom, anchor_day=anchor_day
    )

    if notional_after_last == maturity_date:
        full_dates = [*dates, maturity_date]
        return [
            (full_dates[i], full_dates[i + 1], full_dates[i], full_dates[i + 1], False, None)
            for i in range(len(full_dates) - 1)
        ]

    if stub_rule == StubRule.LONG_LAST and len(dates) >= 2:
        periods: list[tuple[date, date, date, date, bool, str | None]] = []
        for i in range(len(dates) - 2):
            periods.append((dates[i], dates[i + 1], dates[i], dates[i + 1], False, None))
        periods.append(
            (
                dates[-2],
                maturity_date,
                dates[-2],
                dates[-1],
                True,
                StubRule.LONG_LAST.value,
            )
        )
        return periods

    # SHORT_LAST (or LONG_LAST when total life < 2 periods)
    stub_label = (
        StubRule.LONG_LAST.value
        if stub_rule == StubRule.LONG_LAST
        else StubRule.SHORT_LAST.value
    )
    periods = []
    for i in range(len(dates) - 1):
        periods.append((dates[i], dates[i + 1], dates[i], dates[i + 1], False, None))
    periods.append(
        (dates[-1], maturity_date, dates[-1], notional_after_last, True, stub_label)
    )
    return periods


def generate_schedule(bond: BondInput) -> list[SchedulePeriod]:
    """Build ordered contractual coupon/principal periods for a bond."""
    dated = bond.effective_dated_date
    maturity = bond.maturity_date
    bday_rule = bond.business_day_rule
    cal = bond.calendar_id

    if bond.frequency == CouponFrequency.ZERO:
        return [
            _build_period(
                idx=1,
                u_start=dated,
                u_end=maturity,
                ref_start=dated,
                ref_end=maturity,
                is_stub=False,
                stub_type=None,
                bday_rule=bday_rule,
                calendar_id=cal,
            )
        ]

    months = bond.frequency.months_per_period

    # Handle explicit first_coupon_date / last_coupon_date overrides if supplied
    if bond.first_coupon_date is not None or bond.last_coupon_date is not None:
        raw_periods = _generate_explicit_boundary_schedule(
            dated=dated,
            maturity=maturity,
            months=months,
            first_coupon_date=bond.first_coupon_date,
            last_coupon_date=bond.last_coupon_date,
            eom_rule=bond.eom_rule,
        )
    elif bond.stub_rule in (StubRule.SHORT_LAST, StubRule.LONG_LAST):
        preserve_eom = bond.eom_rule and is_last_day_of_month(dated)
        raw_periods = _generate_forward(dated, maturity, months, bond.stub_rule, preserve_eom)
    else:
        preserve_eom = bond.eom_rule and is_last_day_of_month(maturity)
        raw_periods = _generate_backward(dated, maturity, months, bond.stub_rule, preserve_eom)

    schedule = [
        _build_period(
            idx=i + 1,
            u_start=u_s,
            u_end=u_e,
            ref_start=r_s,
            ref_end=r_e,
            is_stub=is_stub,
            stub_type=stub_type,
            bday_rule=bday_rule,
            calendar_id=cal,
        )
        for i, (u_s, u_e, r_s, r_e, is_stub, stub_type) in enumerate(raw_periods)
    ]

    # Invariant check: strictly ordered payment dates, no duplicate coupon periods
    for prev_p, cur_p in zip(schedule, schedule[1:]):
        if cur_p.adjusted_payment_date <= prev_p.adjusted_payment_date:
            raise QuantForgeValidationError(
                "SCHEDULE_COLLISION",
                "business_day_rule",
                f"Adjusted payment date {cur_p.adjusted_payment_date} does not strictly "
                f"follow {prev_p.adjusted_payment_date}.",
            )
    if schedule[-1].unadjusted_end != maturity:
        raise QuantForgeValidationError(
            "SCHEDULE_TERMINATION_ERROR",
            "maturity_date",
            "Schedule failed to terminate at contractual maturity_date.",
        )
    return schedule


def _generate_explicit_boundary_schedule(
    dated: date,
    maturity: date,
    months: int,
    first_coupon_date: date | None,
    last_coupon_date: date | None,
    eom_rule: bool,
) -> list[tuple[date, date, date, date, bool, str | None]]:
    """Generate schedule when first_coupon_date and/or last_coupon_date are explicitly fixed."""
    inner_start = first_coupon_date if first_coupon_date is not None else dated
    inner_end = last_coupon_date if last_coupon_date is not None else maturity
    preserve_eom = eom_rule and is_last_day_of_month(inner_end)

    periods: list[tuple[date, date, date, date, bool, str | None]] = []

    if first_coupon_date is not None:
        expected_prev = add_months(
            first_coupon_date, -months, preserve_eom=preserve_eom, anchor_day=first_coupon_date.day
        )
        if dated == expected_prev:
            periods.append((dated, first_coupon_date, dated, first_coupon_date, False, None))
        elif dated > expected_prev:
            periods.append(
                (dated, first_coupon_date, expected_prev, first_coupon_date, True, StubRule.SHORT_FIRST.value)
            )
        else:
            periods.append(
                (dated, first_coupon_date, expected_prev, first_coupon_date, True, StubRule.LONG_FIRST.value)
            )

    if inner_start < inner_end:
        mid_periods = _generate_backward(
            inner_start, inner_end, months, StubRule.SHORT_FIRST, preserve_eom
        )
        periods.extend(mid_periods)

    if last_coupon_date is not None:
        expected_next = add_months(
            last_coupon_date, months, preserve_eom=preserve_eom, anchor_day=last_coupon_date.day
        )
        if maturity == expected_next:
            periods.append((last_coupon_date, maturity, last_coupon_date, maturity, False, None))
        elif maturity < expected_next:
            periods.append(
                (last_coupon_date, maturity, last_coupon_date, expected_next, True, StubRule.SHORT_LAST.value)
            )
        else:
            periods.append(
                (last_coupon_date, maturity, last_coupon_date, expected_next, True, StubRule.LONG_LAST.value)
            )

    return periods
