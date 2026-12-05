"""Calendar date arithmetic helpers with explicit End-of-Month (EOM) preservation."""

from __future__ import annotations

import calendar
from datetime import date


def is_last_day_of_month(d: date) -> bool:
    """Return True if d is the final calendar day of its month."""
    _, last_day = calendar.monthrange(d.year, d.month)
    return d.day == last_day


def add_months(d: date, months: int, preserve_eom: bool = False, anchor_day: int | None = None) -> date:
    """Shift a date by signed months, clamping or snapping to month-end if preserve_eom is True."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year, month_zero = divmod(total_months, 12)
    target_month = month_zero + 1
    _, max_day = calendar.monthrange(target_year, target_month)
    if preserve_eom:
        return date(target_year, target_month, max_day)
    desired_day = anchor_day if anchor_day is not None else d.day
    return date(target_year, target_month, min(desired_day, max_day))
