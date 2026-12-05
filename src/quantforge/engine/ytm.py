"""Safeguarded Yield-to-Maturity (YTM) solver and yield-time calculation."""

from __future__ import annotations

import math
from datetime import date

from scipy.optimize import brentq

from quantforge.conventions.daycount import day_count_fraction
from quantforge.conventions.registry import CompoundingBasis, CouponFrequency, DayCountBasis
from quantforge.domain.models import BondInput, YTMResult
from quantforge.engine.cashflows import CashFlowSchedule


def yield_times_and_amounts(
    bond: BondInput,
    cf_schedule: CashFlowSchedule,
) -> tuple[list[float], list[float]]:
    """Compute (time_in_years_from_settlement, eligible_cash_flow) vectors for YTM and risk."""
    settlement = cf_schedule.settlement_date
    ydc = bond.effective_yield_day_count
    times: list[float] = []
    amounts: list[float] = []

    if ydc == DayCountBasis.ACT_ACT_ICMA:
        if bond.frequency == CouponFrequency.ZERO:
            # Zero-coupon bond cannot use periodic ICMA; fallback time computation would conflate conventions,
            # so compute using ACT/365F only if explicit; wait—reject if zero-coupon + ACT/ACT_ICMA!
            raise ValueError("ACT/ACT_ICMA yield_day_count is invalid for ZERO coupon frequency.")

        cum_t = 0.0
        prev_point: date | None = None
        for item in cf_schedule.items:
            p = item.period
            pay_date = p.adjusted_payment_date
            if pay_date <= settlement:
                continue

            if prev_point is None:
                # First cash flow after settlement: fraction from settlement to period end
                start_pt = max(settlement, item.accrual_start)
                frac = day_count_fraction(
                    start_pt,
                    item.accrual_end,
                    DayCountBasis.ACT_ACT_ICMA,
                    frequency=bond.frequency,
                    ref_start=p.ref_start,
                    ref_end=p.ref_end,
                    preserve_eom=bond.eom_rule,
                )
                cum_t = float(frac)
            else:
                frac = day_count_fraction(
                    item.accrual_start,
                    item.accrual_end,
                    DayCountBasis.ACT_ACT_ICMA,
                    frequency=bond.frequency,
                    ref_start=p.ref_start,
                    ref_end=p.ref_end,
                    preserve_eom=bond.eom_rule,
                )
                cum_t += float(frac)
            prev_point = item.accrual_end

            cf_val = float(item.eligible_total)
            if cf_val != 0.0:
                times.append(cum_t)
                amounts.append(cf_val)
        return times, amounts

    for item in cf_schedule.items:
        pay_date = item.period.adjusted_payment_date
        if pay_date <= settlement:
            continue
        cf_val = float(item.eligible_total)
        if cf_val == 0.0:
            continue
        t = float(day_count_fraction(settlement, pay_date, ydc))
        times.append(t)
        amounts.append(cf_val)

    return times, amounts


def pv_from_yield(
    y: float,
    times: list[float],
    amounts: list[float],
    basis: CompoundingBasis,
    freq: int | None,
) -> float:
    """Compute present value of cash flows at yield y under explicit compounding basis."""
    if basis == CompoundingBasis.CONTINUOUS:
        return sum(cf * math.exp(-y * t) for t, cf in zip(times, amounts))

    if basis == CompoundingBasis.COMPOUNDED:
        assert freq is not None
        base = 1.0 + y / freq
        if base <= 0.0:
            return math.nan
        return sum(cf * (base ** (-freq * t)) for t, cf in zip(times, amounts))

    if basis == CompoundingBasis.SIMPLE:
        total = 0.0
        for t, cf in zip(times, amounts):
            denom = 1.0 + y * t
            if denom <= 0.0:
                return math.nan
            total += cf / denom
        return total

    raise ValueError(f"Unsupported compounding basis: {basis}")


def _domain_lower_bound(
    times: list[float],
    basis: CompoundingBasis,
    freq: int | None,
) -> float:
    if basis == CompoundingBasis.CONTINUOUS:
        return -5.0
    if basis == CompoundingBasis.COMPOUNDED:
        assert freq is not None
        return -float(freq) * 0.999
    # SIMPLE: 1 + y * t_max > 0 -> y > -1 / t_max
    t_max = max(times) if times else 1.0
    if t_max <= 0.0:
        return -0.999
    return -0.999 / t_max


def solve_ytm(
    bond: BondInput,
    cf_schedule: CashFlowSchedule,
    target_dirty_price: float,
    tol: float = 1e-11,
    max_iter: int = 100,
) -> YTMResult:
    """Solve YTM for target_dirty_price using safeguarded Brent root finding."""
    basis = bond.yield_compounding_basis
    freq = bond.yield_compounding_frequency
    ydc = bond.effective_yield_day_count

    try:
        times, amounts = yield_times_and_amounts(bond, cf_schedule)
    except ValueError as exc:
        return YTMResult(
            status="INVALID_CASH_FLOWS",
            ytm=None,
            iterations=0,
            residual=None,
            compounding_basis=basis.value,
            compounding_frequency=freq,
            day_count=ydc.value,
            message=str(exc),
        )

    if not times or target_dirty_price <= 0.0 or not math.isfinite(target_dirty_price):
        return YTMResult(
            status="INVALID_CASH_FLOWS",
            ytm=None,
            iterations=0,
            residual=None,
            compounding_basis=basis.value,
            compounding_frequency=freq,
            day_count=ydc.value,
            message="No positive future cash flows or non-positive target dirty price.",
        )

    if any(cf < 0.0 for cf in amounts) or sum(amounts) <= 0.0:
        return YTMResult(
            status="INVALID_CASH_FLOWS",
            ytm=None,
            iterations=0,
            residual=None,
            compounding_basis=basis.value,
            compounding_frequency=freq,
            day_count=ydc.value,
            message="Cash flows must be non-negative with positive sum for unique YTM.",
        )

    def obj(y: float) -> float:
        return pv_from_yield(y, times, amounts, basis, freq) - target_dirty_price

    y_min_domain = _domain_lower_bound(times, basis, freq)
    y_max_domain = 50.0
    guess = min(max(float(bond.coupon_rate), 0.0), 1.0)

    # Expand brackets around initial guess cleanly
    candidate_lows = [guess - 0.05, guess - 0.25, -0.05, -0.25, -0.5, -0.9, y_min_domain + 1e-6]
    candidate_highs = [guess + 0.05, guess + 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, y_max_domain]

    low_pts = sorted({max(y_min_domain + 1e-9, min(guess, p)) for p in candidate_lows}, reverse=True)
    high_pts = sorted({min(y_max_domain, max(guess, p)) for p in candidate_highs})

    f_guess = obj(guess)
    if math.isfinite(f_guess) and abs(f_guess) <= tol * max(1.0, target_dirty_price):
        return YTMResult(
            status="CONVERGED",
            ytm=guess,
            iterations=0,
            residual=f_guess,
            compounding_basis=basis.value,
            compounding_frequency=freq,
            day_count=ydc.value,
            message="Converged at initial guess.",
        )

    bracket: tuple[float, float] | None = None
    if math.isfinite(f_guess):
        if f_guess > 0.0:
            # PV(guess) > target -> need higher y to lower PV
            for hi in high_pts:
                f_hi = obj(hi)
                if math.isfinite(f_hi) and f_hi <= 0.0:
                    bracket = (guess, hi)
                    break
        else:
            # PV(guess) < target -> need lower y to raise PV
            for lo in low_pts:
                f_lo = obj(lo)
                if math.isfinite(f_lo) and f_lo >= 0.0:
                    bracket = (lo, guess)
                    break

    if bracket is None:
        return YTMResult(
            status="NOT_BRACKETED",
            ytm=None,
            iterations=0,
            residual=None,
            compounding_basis=basis.value,
            compounding_frequency=freq,
            day_count=ydc.value,
            message=(
                f"Target dirty price {target_dirty_price:.6f} is not bracketed within "
                f"yield domain [{y_min_domain:.4f}, {y_max_domain:.1f}]."
            ),
        )

    try:
        root, res = brentq(obj, bracket[0], bracket[1], xtol=1e-12, rtol=1e-12, maxiter=max_iter, full_output=True)
    except RuntimeError as exc:
        return YTMResult(
            status="MAX_ITERATIONS",
            ytm=None,
            iterations=max_iter,
            residual=None,
            compounding_basis=basis.value,
            compounding_frequency=freq,
            day_count=ydc.value,
            message=f"Brent solver failed to converge: {exc}",
        )

    residual = obj(float(root))
    if not res.converged or not math.isfinite(residual) or abs(residual) > 1e-6 * max(1.0, target_dirty_price):
        return YTMResult(
            status="MAX_ITERATIONS",
            ytm=None,
            iterations=int(res.iterations),
            residual=residual if math.isfinite(residual) else None,
            compounding_basis=basis.value,
            compounding_frequency=freq,
            day_count=ydc.value,
            message="Solver terminated without meeting residual tolerance.",
        )

    return YTMResult(
        status="CONVERGED",
        ytm=float(root),
        iterations=int(res.iterations),
        residual=float(residual),
        compounding_basis=basis.value,
        compounding_frequency=freq,
        day_count=ydc.value,
        message="Converged via safeguarded Brent method.",
    )
