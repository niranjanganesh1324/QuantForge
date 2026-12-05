"""Conventions package: explicit registry, calendars, date arithmetic, and day-count fractions."""

from quantforge.conventions.calendars import (
    CALENDAR_VERSION,
    add_business_days,
    adjust_date,
    holidays_for_year,
    is_business_day,
)
from quantforge.conventions.dates import add_months, is_last_day_of_month
from quantforge.conventions.daycount import day_count_fraction
from quantforge.conventions.registry import (
    BusinessDayRule,
    CalendarId,
    CompoundingBasis,
    ConventionMetadata,
    CouponFrequency,
    DayCountBasis,
    ExtrapolationPolicy,
    InterpolationMethod,
    RoundingMode,
    StubRule,
    get_convention_registry,
)

__all__ = [
    "BusinessDayRule",
    "CALENDAR_VERSION",
    "CalendarId",
    "CompoundingBasis",
    "ConventionMetadata",
    "CouponFrequency",
    "DayCountBasis",
    "ExtrapolationPolicy",
    "InterpolationMethod",
    "RoundingMode",
    "StubRule",
    "add_business_days",
    "add_months",
    "adjust_date",
    "day_count_fraction",
    "get_convention_registry",
    "holidays_for_year",
    "is_business_day",
    "is_last_day_of_month",
]
