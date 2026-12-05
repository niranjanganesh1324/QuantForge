"""Algorithmic, versioned holiday calendars and business-day adjustment rules."""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

from quantforge.conventions.registry import BusinessDayRule, CalendarId

CALENDAR_VERSION = "2026.1"


def _easter_sunday(year: int) -> date:
    """Compute Gregorian Easter Sunday using the Meeus/Jones/Butcher algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th occurrence (1-indexed) of weekday (0=Mon..6=Sun) in month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + (n - 1) * 7)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    """Return the last occurrence of weekday (0=Mon..6=Sun) in month."""
    if month == 12:
        next_month = date(year + 1, 1, 1)
    else:
        next_month = date(year, month + 1, 1)
    last = next_month - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _us_observed(d: date) -> date:
    """US federal holiday observed date rule: Sat->Fri, Sun->Mon."""
    wd = d.weekday()
    if wd == 5:
        return d - timedelta(days=1)
    if wd == 6:
        return d + timedelta(days=1)
    return d


def _uk_observed(d: date) -> date:
    """UK bank holiday substitute rule: Sat/Sun -> following Monday."""
    wd = d.weekday()
    if wd == 5:
        return d + timedelta(days=2)
    if wd == 6:
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=1024)
def holidays_for_year(calendar_id: CalendarId, year: int) -> frozenset[date]:
    """Return all non-weekend holiday dates for a calendar and year."""
    if calendar_id == CalendarId.WEEKEND_ONLY:
        return frozenset()

    if calendar_id in (CalendarId.US_FED, CalendarId.US_SIFMA):
        holidays = {
            _us_observed(date(year, 1, 1)),              # New Year's Day
            _nth_weekday(year, 1, 0, 3),                 # MLK Day
            _nth_weekday(year, 2, 0, 3),                 # Washington's Birthday
            _last_weekday(year, 5, 0),                   # Memorial Day
            _us_observed(date(year, 7, 4)),              # Independence Day
            _nth_weekday(year, 9, 0, 1),                 # Labor Day
            _nth_weekday(year, 10, 0, 2),                # Columbus Day
            _us_observed(date(year, 11, 11)),            # Veterans Day
            _nth_weekday(year, 11, 3, 4),                # Thanksgiving
            _us_observed(date(year, 12, 25)),            # Christmas Day
        }
        if year >= 2021:
            holidays.add(_us_observed(date(year, 6, 19)))  # Juneteenth
        # Handle Dec 31 observed when Jan 1 of year+1 falls on Saturday
        jan1_next = date(year + 1, 1, 1)
        if jan1_next.weekday() == 5:
            holidays.add(date(year, 12, 31))
        if calendar_id == CalendarId.US_SIFMA:
            holidays.add(_easter_sunday(year) - timedelta(days=2))  # Good Friday
        return frozenset(holidays)

    if calendar_id == CalendarId.TARGET2:
        easter = _easter_sunday(year)
        return frozenset(
            {
                date(year, 1, 1),
                easter - timedelta(days=2),  # Good Friday
                easter + timedelta(days=1),  # Easter Monday
                date(year, 5, 1),            # Labour Day
                date(year, 12, 25),
                date(year, 12, 26),
            }
        )

    if calendar_id == CalendarId.UK_GILT:
        easter = _easter_sunday(year)
        boxing = date(year, 12, 26)
        xmas = date(year, 12, 25)
        xmas_obs = _uk_observed(xmas)
        boxing_obs = _uk_observed(boxing)
        if boxing_obs == xmas_obs:
            boxing_obs = xmas_obs + timedelta(days=1)
        return frozenset(
            {
                _uk_observed(date(year, 1, 1)),
                easter - timedelta(days=2),
                easter + timedelta(days=1),
                _nth_weekday(year, 5, 0, 1),
                _last_weekday(year, 5, 0),
                _last_weekday(year, 8, 0),
                xmas_obs,
                boxing_obs,
            }
        )

    raise ValueError(f"Unsupported calendar_id: {calendar_id}")


def is_business_day(d: date, calendar_id: CalendarId) -> bool:
    """Return True if d is neither a weekend nor a calendar holiday."""
    if d.weekday() >= 5:
        return False
    return d not in holidays_for_year(calendar_id, d.year)


def adjust_date(d: date, rule: BusinessDayRule, calendar_id: CalendarId) -> date:
    """Adjust a date according to the configured business-day rule and calendar."""
    if rule == BusinessDayRule.UNADJUSTED:
        return d

    if rule == BusinessDayRule.FOLLOWING:
        cur = d
        while not is_business_day(cur, calendar_id):
            cur += timedelta(days=1)
        return cur

    if rule == BusinessDayRule.PRECEDING:
        cur = d
        while not is_business_day(cur, calendar_id):
            cur -= timedelta(days=1)
        return cur

    if rule == BusinessDayRule.MODIFIED_FOLLOWING:
        cur = d
        while not is_business_day(cur, calendar_id):
            cur += timedelta(days=1)
        if cur.month != d.month:
            cur = d
            while not is_business_day(cur, calendar_id):
                cur -= timedelta(days=1)
        return cur

    raise ValueError(f"Unsupported business_day_rule: {rule}")


def add_business_days(d: date, offset: int, calendar_id: CalendarId) -> date:
    """Shift a date by a signed number of business days."""
    if offset == 0:
        return d
    step = 1 if offset > 0 else -1
    remaining = abs(offset)
    cur = d
    while remaining > 0:
        cur += timedelta(days=step)
        if is_business_day(cur, calendar_id):
            remaining -= 1
    return cur
