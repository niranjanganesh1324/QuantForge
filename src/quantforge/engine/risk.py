"""Yield-based risk analytics: Macaulay duration, modified duration, convexity, and DV01."""

from __future__ import annotations

import math

from quantforge.conventions.registry import CompoundingBasis
from quantforge.domain.models import BondInput, RiskMetrics
from quantforge.engine.cashflows import CashFlowSchedule
from quantforge.engine.ytm import pv_from_yield, yield_times_and_amounts


def compute_risk_metrics(
    bond: BondInput,
    cf_schedule: CashFlowSchedule,
    ytm: float | None,
) -> RiskMetrics:
    """Compute Macaulay duration, modified duration, convexity, and DV01 at solved YTM."""
    if ytm is None or not math.isfinite(ytm):
        return RiskMetrics(
            macaulay_duration=None,
            modified_duration=None,
            convexity=None,
            dv01=None,
            dv01_per_100_par=None,
        )

    times, amounts = yield_times_and_amounts(bond, cf_schedule)
    if not times:
        return RiskMetrics(
            macaulay_duration=0.0,
            modified_duration=0.0,
            convexity=0.0,
            dv01=0.0,
            dv01_per_100_par=0.0,
        )

    basis = bond.yield_compounding_basis
    freq = bond.yield_compounding_frequency
    price = pv_from_yield(ytm, times, amounts, basis, freq)
    if not math.isfinite(price) or price <= 0.0:
        return RiskMetrics(
            macaulay_duration=None,
            modified_duration=None,
            convexity=None,
            dv01=None,
            dv01_per_100_par=None,
        )

    if basis == CompoundingBasis.CONTINUOUS:
        pvs = [cf * math.exp(-ytm * t) for t, cf in zip(times, amounts)]
        mac_dur = sum(t * pv for t, pv in zip(times, pvs)) / price
        mod_dur = mac_dur
        convexity = sum((t * t) * pv for t, pv in zip(times, pvs)) / price

    elif basis == CompoundingBasis.COMPOUNDED:
        assert freq is not None
        base = 1.0 + ytm / freq
        pvs = [cf * (base ** (-freq * t)) for t, cf in zip(times, amounts)]
        mac_dur = sum(t * pv for t, pv in zip(times, pvs)) / price
        mod_dur = mac_dur / base
        convexity = (
            sum(t * (t + 1.0 / freq) * pv for t, pv in zip(times, pvs))
            / (price * base * base)
        )

    elif basis == CompoundingBasis.SIMPLE:
        pvs = [cf / (1.0 + ytm * t) for t, cf in zip(times, amounts)]
        mac_dur = sum(t * pv for t, pv in zip(times, pvs)) / price
        mod_dur = sum(t * cf / ((1.0 + ytm * t) ** 2) for t, cf in zip(times, amounts)) / price
        convexity = (
            sum(2.0 * (t * t) * cf / ((1.0 + ytm * t) ** 3) for t, cf in zip(times, amounts))
            / price
        )
    else:
        raise ValueError(f"Unsupported compounding basis: {basis}")

    # Central finite-difference DV01 (price drop for +1bp yield increase, positive for long bond)
    bp = 0.0001
    p_up = pv_from_yield(ytm + bp, times, amounts, basis, freq)
    p_dn = pv_from_yield(ytm - bp, times, amounts, basis, freq)
    if math.isfinite(p_up) and math.isfinite(p_dn):
        dv01 = -(p_up - p_dn) / 2.0
    else:
        dv01 = mod_dur * price * bp

    dv01_per_100 = dv01 * 100.0 / float(bond.face_value)

    return RiskMetrics(
        macaulay_duration=float(mac_dur),
        modified_duration=float(mod_dur),
        convexity=float(convexity),
        dv01=float(dv01),
        dv01_per_100_par=float(dv01_per_100),
    )
