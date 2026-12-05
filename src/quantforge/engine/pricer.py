"""Deterministic bond valuation orchestrator and calculation trace builder."""

from __future__ import annotations

from decimal import Decimal

from quantforge import CONVENTION_REGISTRY_VERSION, ENGINE_VERSION
from quantforge.domain.models import BondInput, PricingOutput, TraceCashFlowRow
from quantforge.engine.cashflows import generate_cash_flows
from quantforge.engine.curve import DiscountCurve
from quantforge.engine.risk import compute_risk_metrics
from quantforge.engine.schedule import generate_schedule
from quantforge.engine.ytm import solve_ytm


def _quantize(val: Decimal, scale: int, rounding_mode: str) -> Decimal:
    quant = Decimal(1) if scale == 0 else Decimal(1).scaleb(-scale)
    return val.quantize(quant, rounding=rounding_mode)


def price_bond(
    bond: BondInput,
    curve: DiscountCurve | None = None,
    *,
    include_trace: bool = True,
) -> PricingOutput:
    """Price a bond deterministically with full convention trace, YTM, and risk metrics."""
    if curve is None and bond.target_clean_price is None and bond.target_dirty_price is None:
        raise ValueError(
            "Pricing requires either a market DiscountCurve or an explicit target_clean_price / target_dirty_price."
        )

    settlement = bond.resolve_settlement_date()
    schedule = generate_schedule(bond)
    cf_schedule = generate_cash_flows(bond, schedule, settlement_date=settlement)

    warnings: list[str] = []
    if cf_schedule.ex_coupon_applied:
        warnings.append(
            f"Settlement {settlement} falls in ex-coupon window ({bond.ex_coupon_days} business days); "
            "upcoming coupon excluded and accrued interest is negative."
        )
    if settlement < bond.effective_dated_date:
        warnings.append(
            f"Settlement {settlement} precedes dated_date {bond.effective_dated_date}; accrued interest is zero."
        )

    trace_rows: list[TraceCashFlowRow] = []
    pv_total = Decimal(0)

    for item in cf_schedule.items:
        p = item.period
        if curve is not None and item.eligible_for_buyer and item.eligible_total != 0:
            df = curve.forward_df(settlement, p.adjusted_payment_date)
            pv_item = item.eligible_total * Decimal.from_float(df)
            pv_total += pv_item
        elif curve is not None and p.adjusted_payment_date > settlement:
            # Eligible date but zero cash flow (e.g. ex-coupon stripped coupon with no principal)
            df = curve.forward_df(settlement, p.adjusted_payment_date)
            pv_item = Decimal(0)
        else:
            df = None
            pv_item = Decimal(0)

        if include_trace:
            trace_rows.append(
                TraceCashFlowRow(
                    period_index=p.period_index,
                    period_start=item.accrual_start,
                    period_end=item.accrual_end,
                    unadjusted_payment_date=p.unadjusted_payment_date,
                    adjusted_payment_date=p.adjusted_payment_date,
                    is_stub=p.is_stub,
                    stub_type=p.stub_type,
                    eligible_for_buyer=item.eligible_for_buyer,
                    ex_coupon_applied=item.ex_coupon_applied,
                    accrual_fraction=str(item.accrual_fraction),
                    coupon_cash_flow=str(item.coupon_cash_flow),
                    principal_cash_flow=str(item.principal_cash_flow),
                    total_cash_flow=str(item.eligible_total),
                    discount_factor=df,
                    present_value=str(pv_item),
                )
            )

    accrued_raw = cf_schedule.accrued_interest
    if curve is not None:
        dirty_raw = pv_total
    elif bond.target_dirty_price is not None:
        dirty_raw = bond.target_dirty_price
        warnings.append("Priced from explicit target_dirty_price without a discount curve.")
    else:
        assert bond.target_clean_price is not None
        dirty_raw = bond.target_clean_price + accrued_raw
        warnings.append("Priced from explicit target_clean_price without a discount curve.")

    scale = bond.output_scale
    rmode = bond.rounding_mode.decimal_mode

    dirty_out = _quantize(dirty_raw, scale, rmode)
    accrued_out = _quantize(accrued_raw, scale, rmode)
    # Derive clean_out from quantized dirty - accrued so Clean + Accrued == Dirty identically
    clean_out = dirty_out - accrued_out

    pct_factor = Decimal(100) / bond.face_value
    dirty_pct_out = _quantize(dirty_raw * pct_factor, scale, rmode)
    accrued_pct_out = _quantize(accrued_raw * pct_factor, scale, rmode)
    clean_pct_out = dirty_pct_out - accrued_pct_out

    # Determine YTM target dirty price
    if bond.target_dirty_price is not None:
        ytm_target = float(bond.target_dirty_price)
        if curve is not None:
            warnings.append("YTM solved against explicit target_dirty_price rather than curve PV.")
    elif bond.target_clean_price is not None:
        ytm_target = float(bond.target_clean_price + accrued_raw)
        if curve is not None:
            warnings.append("YTM solved against explicit target_clean_price rather than curve PV.")
    else:
        ytm_target = float(dirty_raw)

    ytm_res = solve_ytm(bond, cf_schedule, ytm_target)
    if ytm_res.status != "CONVERGED":
        warnings.append(f"YTM solver status={ytm_res.status}: {ytm_res.message}")

    risk = compute_risk_metrics(bond, cf_schedule, ytm_res.ytm)

    return PricingOutput(
        status="OK",
        instrument_id=bond.instrument_id,
        currency=bond.currency,
        settlement_date=settlement,
        valuation_as_of=curve.as_of if curve is not None else settlement,
        snapshot_id=curve.snapshot_id if curve is not None else None,
        convention_version=CONVENTION_REGISTRY_VERSION,
        engine_version=ENGINE_VERSION,
        clean_price=f"{clean_out:.{scale}f}",
        dirty_price=f"{dirty_out:.{scale}f}",
        accrued_interest=f"{accrued_out:.{scale}f}",
        clean_price_pct=f"{clean_pct_out:.{scale}f}",
        dirty_price_pct=f"{dirty_pct_out:.{scale}f}",
        accrued_interest_pct=f"{accrued_pct_out:.{scale}f}",
        ytm_result=ytm_res,
        risk_metrics=risk,
        warnings=warnings,
        trace=trace_rows,
    )
