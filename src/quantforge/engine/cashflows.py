"""Contractual cash-flow generation, accrual fractions, and accrued interest."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from quantforge.conventions.calendars import add_business_days
from quantforge.conventions.daycount import day_count_fraction
from quantforge.conventions.registry import CouponFrequency
from quantforge.domain.models import BondInput
from quantforge.engine.schedule import SchedulePeriod


@dataclass(frozen=True, slots=True)
class CashFlowItem:
    """Single period cash-flow line item."""

    period: SchedulePeriod
    accrual_start: date
    accrual_end: date
    accrual_fraction: Decimal
    coupon_cash_flow: Decimal
    principal_cash_flow: Decimal
    eligible_coupon: Decimal
    eligible_principal: Decimal
    eligible_total: Decimal
    eligible_for_buyer: bool
    ex_coupon_applied: bool


@dataclass(frozen=True, slots=True)
class CashFlowSchedule:
    """Full contractual cash-flow schedule and settlement accrued interest."""

    settlement_date: date
    accrued_interest: Decimal
    ex_coupon_applied: bool
    items: tuple[CashFlowItem, ...]


def generate_cash_flows(
    bond: BondInput,
    schedule: list[SchedulePeriod],
    settlement_date: date | None = None,
) -> CashFlowSchedule:
    """Generate contractual cash flows and compute exact Decimal accrued interest."""
    settlement = settlement_date if settlement_date is not None else bond.resolve_settlement_date()
    is_zero = bond.frequency == CouponFrequency.ZERO
    redemption = bond.effective_redemption_value
    last_idx = len(schedule) - 1

    items: list[CashFlowItem] = []
    accrued_interest = Decimal(0)
    any_ex_coupon = False

    for i, period in enumerate(schedule):
        accrual_start = period.adjusted_start if bond.adjust_accrual_dates else period.unadjusted_start
        accrual_end = period.adjusted_end if bond.adjust_accrual_dates else period.unadjusted_end
        payment_date = period.adjusted_payment_date

        if is_zero:
            dcf = Decimal(0)
            coupon_cf = Decimal(0)
        else:
            dcf = day_count_fraction(
                accrual_start,
                accrual_end,
                bond.day_count,
                frequency=bond.frequency,
                ref_start=period.ref_start,
                ref_end=period.ref_end,
                preserve_eom=bond.eom_rule,
            )
            coupon_cf = bond.face_value * bond.coupon_rate * dcf

        principal_cf = redemption if i == last_idx else Decimal(0)

        after_settlement = payment_date > settlement
        ex_coupon = False
        if not is_zero and after_settlement and bond.ex_coupon_days > 0:
            ex_date = add_business_days(payment_date, -bond.ex_coupon_days, bond.calendar_id)
            if settlement >= ex_date:
                ex_coupon = True
                any_ex_coupon = True

        eligible_coupon = coupon_cf if (after_settlement and not ex_coupon) else Decimal(0)
        eligible_principal = principal_cf if after_settlement else Decimal(0)
        eligible_total = eligible_coupon + eligible_principal
        eligible_for_buyer = after_settlement and (not ex_coupon or eligible_principal > 0)

        items.append(
            CashFlowItem(
                period=period,
                accrual_start=accrual_start,
                accrual_end=accrual_end,
                accrual_fraction=dcf,
                coupon_cash_flow=coupon_cf,
                principal_cash_flow=principal_cf,
                eligible_coupon=eligible_coupon,
                eligible_principal=eligible_principal,
                eligible_total=eligible_total,
                eligible_for_buyer=eligible_for_buyer,
                ex_coupon_applied=ex_coupon,
            )
        )

        # Compute accrued interest if settlement falls in this accrual period
        if not is_zero and accrual_start < settlement < payment_date:
            capped_settlement = min(settlement, accrual_end)
            if ex_coupon:
                rem_dcf = day_count_fraction(
                    capped_settlement,
                    accrual_end,
                    bond.day_count,
                    frequency=bond.frequency,
                    ref_start=period.ref_start,
                    ref_end=period.ref_end,
                    preserve_eom=bond.eom_rule,
                )
                accrued_interest = -(bond.face_value * bond.coupon_rate * rem_dcf)
            else:
                accrued_dcf = day_count_fraction(
                    accrual_start,
                    capped_settlement,
                    bond.day_count,
                    frequency=bond.frequency,
                    ref_start=period.ref_start,
                    ref_end=period.ref_end,
                    preserve_eom=bond.eom_rule,
                )
                accrued_interest = bond.face_value * bond.coupon_rate * accrued_dcf

    return CashFlowSchedule(
        settlement_date=settlement,
        accrued_interest=accrued_interest,
        ex_coupon_applied=any_ex_coupon,
        items=tuple(items),
    )
