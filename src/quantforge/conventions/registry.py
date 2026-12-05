"""Convention registry: enums, explicit identifiers, and versioned configuration."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, ROUND_DOWN, ROUND_UP
from enum import StrEnum

from quantforge import CONVENTION_REGISTRY_VERSION


class DayCountBasis(StrEnum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"


class CouponFrequency(StrEnum):
    ANNUAL = "ANNUAL"
    SEMI_ANNUAL = "SEMI_ANNUAL"
    QUARTERLY = "QUARTERLY"
    MONTHLY = "MONTHLY"
    ZERO = "ZERO"

    @property
    def periods_per_year(self) -> int:
        return _FREQUENCY_MAP[self]

    @property
    def months_per_period(self) -> int:
        if self == CouponFrequency.ZERO:
            return 0
        return 12 // _FREQUENCY_MAP[self]


_FREQUENCY_MAP: dict[CouponFrequency, int] = {
    CouponFrequency.ANNUAL: 1,
    CouponFrequency.SEMI_ANNUAL: 2,
    CouponFrequency.QUARTERLY: 4,
    CouponFrequency.MONTHLY: 12,
    CouponFrequency.ZERO: 0,
}


class BusinessDayRule(StrEnum):
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    UNADJUSTED = "UNADJUSTED"


class StubRule(StrEnum):
    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"
    NONE = "NONE"


class CalendarId(StrEnum):
    WEEKEND_ONLY = "WEEKEND_ONLY"
    US_FED = "US_FED"
    US_SIFMA = "US_SIFMA"
    TARGET2 = "TARGET2"
    UK_GILT = "UK_GILT"


class CompoundingBasis(StrEnum):
    COMPOUNDED = "COMPOUNDED"
    CONTINUOUS = "CONTINUOUS"
    SIMPLE = "SIMPLE"


class InterpolationMethod(StrEnum):
    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    LINEAR_ZERO = "LINEAR_ZERO"


class ExtrapolationPolicy(StrEnum):
    REJECT = "REJECT"
    FLAT_ZERO = "FLAT_ZERO"
    FLAT_FORWARD = "FLAT_FORWARD"


class RoundingMode(StrEnum):
    HALF_UP = "HALF_UP"
    HALF_EVEN = "HALF_EVEN"
    DOWN = "DOWN"
    UP = "UP"

    @property
    def decimal_mode(self) -> str:
        return _ROUNDING_MAP[self]


_ROUNDING_MAP: dict[RoundingMode, str] = {
    RoundingMode.HALF_UP: ROUND_HALF_UP,
    RoundingMode.HALF_EVEN: ROUND_HALF_EVEN,
    RoundingMode.DOWN: ROUND_DOWN,
    RoundingMode.UP: ROUND_UP,
}


@dataclass(frozen=True, slots=True)
class ConventionMetadata:
    registry_version: str
    day_counts: tuple[str, ...]
    frequencies: tuple[str, ...]
    business_day_rules: tuple[str, ...]
    stub_rules: tuple[str, ...]
    calendars: tuple[str, ...]
    compounding_bases: tuple[str, ...]
    interpolation_methods: tuple[str, ...]
    extrapolation_policies: tuple[str, ...]
    rounding_modes: tuple[str, ...]


def get_convention_registry() -> ConventionMetadata:
    """Return the versioned inventory of explicitly supported conventions."""
    return ConventionMetadata(
        registry_version=CONVENTION_REGISTRY_VERSION,
        day_counts=tuple(e.value for e in DayCountBasis),
        frequencies=tuple(e.value for e in CouponFrequency),
        business_day_rules=tuple(e.value for e in BusinessDayRule),
        stub_rules=tuple(e.value for e in StubRule),
        calendars=tuple(e.value for e in CalendarId),
        compounding_bases=tuple(e.value for e in CompoundingBasis),
        interpolation_methods=tuple(e.value for e in InterpolationMethod),
        extrapolation_policies=tuple(e.value for e in ExtrapolationPolicy),
        rounding_modes=tuple(e.value for e in RoundingMode),
    )
