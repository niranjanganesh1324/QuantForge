"""High-precision day-count fraction implementations using Decimal arithmetic."""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal

from quantforge.conventions.dates import add_months, is_last_day_of_month
from quantforge.conventions.registry import CouponFrequency, DayCountBasis


def _is_end_of_feb(d: date) -> bool:
    return d.month == 2 and is_last_day_of_month(d)


def _thirty_360_us(start: date, end: date) -> Decimal:
    """30/360 US (Bond Basis / ISDA 2006 Section 4.16(f))."""
    d1 = start.day
    d2 = end.day
    m1, y1 = start.month, start.year
    m2, y2 = end.month, end.year

    if _is_end_of_feb(start):
        if _is_end_of_feb(end):
            d2 = 30
        d1 = 30
    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30

    days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    return Decimal(days) / Decimal(360)


def _thirty_e_360(start: date, end: date) -> Decimal:
    """30E/360 (Eurobond Basis / ISDA 2006 Section 4.16(g))."""
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
    return Decimal(days) / Decimal(360)


def _act_act_isda(start: date, end: date) -> Decimal:
    """ACT/ACT ISDA: splits interval by calendar year with 365/366 denominators."""
    if start.year == end.year:
        denom = 366 if calendar.isleap(start.year) else 365
        return Decimal((end - start).days) / Decimal(denom)

    total = Decimal(0)
    year_end = date(start.year + 1, 1, 1)
    denom_first = 366 if calendar.isleap(start.year) else 365
    total += Decimal((year_end - start).days) / Decimal(denom_first)

    for yr in range(start.year + 1, end.year):
        total += Decimal(1)  # Full year (365/365 or 366/366)

    year_start = date(end.year, 1, 1)
    denom_last = 366 if calendar.isleap(end.year) else 365
    total += Decimal((end - year_start).days) / Decimal(denom_last)
    return total


def _act_act_icma(
    start: date,
    end: date,
    frequency: CouponFrequency | None,
    ref_start: date | None,
    ref_end: date | None,
    preserve_eom: bool = False,
) -> Decimal:
    """ACT/ACT ICMA (Rule 251) supporting regular, short stub, and long stub periods."""
    if frequency is None or frequency == CouponFrequency.ZERO:
        raise ValueError("ACT/ACT_ICMA requires a non-zero coupon frequency.")
    if ref_start is None or ref_end is None:
        raise ValueError("ACT/ACT_ICMA requires explicit ref_start and ref_end period boundaries.")
    if ref_end <= ref_start:
        raise ValueError("ACT/ACT_ICMA requires ref_end > ref_start.")

    freq = Decimal(frequency.periods_per_year)
    months = frequency.months_per_period

    # Standard case: [start, end] fits within [ref_start, ref_end]
    if start >= ref_start and end <= ref_end:
        ref_days = (ref_end - ref_start).days
        return Decimal((end - start).days) / (freq * Decimal(ref_days))

    # Long-stub / multi-notional-period case: split by stepping from ref_start/ref_end
    # Ensure we step forward from ref_start if start >= ref_start, or backward from ref_end if end <= ref_end.
    notional_periods: list[tuple[date, date]] = []
    if start < ref_start:
        # Step backward from ref_end until <= start
        cur_end = ref_end
        cur_start = ref_start
        anchor = cur_end.day
        while cur_start > start:
            prev = add_months(cur_start, -months, preserve_eom=preserve_eom, anchor_day=anchor)
            notional_periods.append((prev, cur_start))
            cur_start = prev
        notional_periods.reverse()
        notional_periods.append((ref_start, ref_end))
        # Also include forward periods if end > ref_end
        cur_s = ref_end
        while cur_s < end:
            nxt = add_months(cur_s, months, preserve_eom=preserve_eom, anchor_day=anchor)
            notional_periods.append((cur_s, nxt))
            cur_s = nxt
    else:
        # start >= ref_start and end > ref_end: step forward from ref_start
        notional_periods.append((ref_start, ref_end))
        cur_s = ref_end
        anchor = ref_start.day
        while cur_s < end:
            nxt = add_months(cur_s, months, preserve_eom=preserve_eom, anchor_day=anchor)
            notional_periods.append((cur_s, nxt))
            cur_s = nxt

    total = Decimal(0)
    for n_start, n_end in notional_periods:
        overlap_start = max(start, n_start)
        overlap_end = min(end, n_end)
        if overlap_end > overlap_start:
            ref_days = (n_end - n_start).days
            total += Decimal((overlap_end - overlap_start).days) / (freq * Decimal(ref_days))
    return total


def day_count_fraction(
    start: date,
    end: date,
    basis: DayCountBasis,
    *,
    frequency: CouponFrequency | None = None,
    ref_start: date | None = None,
    ref_end: date | None = None,
    preserve_eom: bool = False,
) -> Decimal:
    """Compute exact or high-precision Decimal day-count fraction for [start, end)."""
    if end < start:
        raise ValueError(f"end date ({end}) cannot precede start date ({start}).")
    if end == start:
        return Decimal(0)

    if basis == DayCountBasis.ACT_360:
        return Decimal((end - start).days) / Decimal(360)
    if basis == DayCountBasis.ACT_365F:
        return Decimal((end - start).days) / Decimal(365)
    if basis == DayCountBasis.THIRTY_360_US:
        return _thirty_360_us(start, end)
    if basis == DayCountBasis.THIRTY_E_360:
        return _thirty_e_360(start, end)
    if basis == DayCountBasis.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if basis == DayCountBasis.ACT_ACT_ICMA:
        return _act_act_icma(start, end, frequency, ref_start, ref_end, preserve_eom=preserve_eom)

    raise ValueError(f"Unsupported day-count basis: {basis}")
