"""Immutable discount curve and deterministic discount-factor interpolation."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date

from quantforge.conventions.daycount import day_count_fraction
from quantforge.conventions.registry import (
    CompoundingBasis,
    DayCountBasis,
    ExtrapolationPolicy,
    InterpolationMethod,
)
from quantforge.domain.models import MarketSnapshotInput
from quantforge.domain.validation import QuantForgeValidationError


def _rate_to_df(
    rate: float,
    t: float,
    basis: CompoundingBasis,
    freq: int | None,
) -> float:
    if t == 0.0:
        return 1.0
    if basis == CompoundingBasis.CONTINUOUS:
        val = math.exp(-rate * t)
    elif basis == CompoundingBasis.COMPOUNDED:
        assert freq is not None
        base = 1.0 + rate / freq
        if base <= 0.0:
            raise QuantForgeValidationError(
                "INVALID_CURVE_RATE",
                "curve_nodes",
                f"Zero rate {rate} produces non-positive compounding base {base}.",
            )
        val = base ** (-freq * t)
    elif basis == CompoundingBasis.SIMPLE:
        denom = 1.0 + rate * t
        if denom <= 0.0:
            raise QuantForgeValidationError(
                "INVALID_CURVE_RATE",
                "curve_nodes",
                f"Simple zero rate {rate} produces non-positive denominator {denom}.",
            )
        val = 1.0 / denom
    else:
        raise ValueError(f"Unsupported curve compounding_basis: {basis}")

    if not math.isfinite(val) or val <= 0.0:
        raise QuantForgeValidationError(
            "INVALID_DISCOUNT_FACTOR",
            "curve_nodes",
            f"Derived discount factor {val} is not finite and positive.",
        )
    return val


@dataclass(frozen=True, slots=True)
class DiscountCurve:
    """Validated, immutable discount curve with explicit interpolation/extrapolation policy."""

    snapshot_id: str
    as_of: date
    curve_id: str
    curve_day_count: DayCountBasis
    interpolation_method: InterpolationMethod
    extrapolation_policy: ExtrapolationPolicy
    tenors: tuple[float, ...]
    dfs: tuple[float, ...]
    log_dfs: tuple[float, ...]
    zero_rates_cont: tuple[float, ...]
    max_stale_days: int | None

    @classmethod
    def from_snapshot(cls, snapshot: MarketSnapshotInput) -> "DiscountCurve":
        if snapshot.curve_day_count == DayCountBasis.ACT_ACT_ICMA:
            raise QuantForgeValidationError(
                "UNSUPPORTED_CURVE_DAY_COUNT",
                "curve_day_count",
                "ACT/ACT_ICMA requires coupon period boundaries and cannot be used as a curve day-count.",
            )

        raw_t: list[float] = []
        raw_df: list[float] = []

        for idx, node in enumerate(snapshot.curve_nodes):
            if node.node_date is not None:
                if node.node_date < snapshot.as_of:
                    raise QuantForgeValidationError(
                        "INVALID_CURVE_NODE",
                        f"curve_nodes[{idx}].node_date",
                        f"Curve node date {node.node_date} precedes snapshot as_of {snapshot.as_of}.",
                    )
                t = float(
                    day_count_fraction(
                        snapshot.as_of, node.node_date, snapshot.curve_day_count
                    )
                )
            else:
                assert node.tenor_years is not None
                t = float(node.tenor_years)

            if node.discount_factor is not None:
                df = float(node.discount_factor)
            else:
                assert node.zero_rate is not None
                df = _rate_to_df(
                    float(node.zero_rate),
                    t,
                    snapshot.compounding_basis,
                    snapshot.compounding_frequency,
                )

            if not math.isfinite(df) or df <= 0.0:
                raise QuantForgeValidationError(
                    "INVALID_DISCOUNT_FACTOR",
                    f"curve_nodes[{idx}]",
                    f"Discount factor must be finite and strictly positive, got {df}.",
                )

            if raw_t:
                if abs(t - raw_t[-1]) <= 1e-12:
                    raise QuantForgeValidationError(
                        "DUPLICATE_CURVE_NODE",
                        f"curve_nodes[{idx}]",
                        f"Duplicate curve node at tenor {t:.6f} years.",
                    )
                if t < raw_t[-1]:
                    raise QuantForgeValidationError(
                        "UNSORTED_CURVE_NODES",
                        f"curve_nodes[{idx}]",
                        f"Curve nodes must be strictly sorted in ascending order (got {t:.6f} after {raw_t[-1]:.6f}).",
                    )

            if t == 0.0 and abs(df - 1.0) > 1e-9:
                raise QuantForgeValidationError(
                    "INVALID_ANCHOR_DF",
                    f"curve_nodes[{idx}]",
                    f"Discount factor at tenor 0 must equal 1.0, got {df}.",
                )

            raw_t.append(t)
            raw_df.append(df)

        # Ensure t=0.0 anchor exists internally
        if raw_t[0] > 0.0:
            raw_t.insert(0, 0.0)
            raw_df.insert(0, 1.0)

        log_dfs = tuple(math.log(d) for d in raw_df)
        zeros: list[float] = []
        for t_val, ldf in zip(raw_t, log_dfs):
            if t_val == 0.0:
                zeros.append(0.0)
            else:
                zeros.append(-ldf / t_val)
        if len(zeros) > 1:
            zeros[0] = zeros[1]

        return cls(
            snapshot_id=snapshot.snapshot_id,
            as_of=snapshot.as_of,
            curve_id=snapshot.curve_id,
            curve_day_count=snapshot.curve_day_count,
            interpolation_method=snapshot.interpolation_method,
            extrapolation_policy=snapshot.extrapolation_policy,
            tenors=tuple(raw_t),
            dfs=tuple(raw_df),
            log_dfs=log_dfs,
            zero_rates_cont=tuple(zeros),
            max_stale_days=snapshot.max_stale_days,
        )

    def df_at_tenor(self, t: float) -> float:
        """Compute DF(as_of, t) in years."""
        if not math.isfinite(t) or t < 0.0:
            raise QuantForgeValidationError(
                "NEGATIVE_TENOR",
                "curve_tenor",
                f"Cannot evaluate curve at negative or non-finite tenor {t}.",
            )
        if t == 0.0:
            return 1.0

        max_t = self.tenors[-1]
        if t > max_t + 1e-12:
            if self.extrapolation_policy == ExtrapolationPolicy.REJECT:
                raise QuantForgeValidationError(
                    "CURVE_EXTRAPOLATION_REJECTED",
                    "curve_nodes",
                    f"Requested tenor {t:.6f}y exceeds curve horizon {max_t:.6f}y and extrapolation_policy is REJECT.",
                )
            if self.extrapolation_policy == ExtrapolationPolicy.FLAT_ZERO:
                z_last = self.zero_rates_cont[-1]
                return math.exp(-z_last * t)
            if self.extrapolation_policy == ExtrapolationPolicy.FLAT_FORWARD:
                if len(self.tenors) >= 2:
                    dt = self.tenors[-1] - self.tenors[-2]
                    fwd = -(self.log_dfs[-1] - self.log_dfs[-2]) / dt
                else:
                    fwd = self.zero_rates_cont[-1]
                return math.exp(self.log_dfs[-1] - fwd * (t - max_t))

        if t >= max_t - 1e-12:
            return self.dfs[-1]

        idx = bisect_right(self.tenors, t)
        i0 = idx - 1
        i1 = idx
        t0, t1 = self.tenors[i0], self.tenors[i1]
        w = (t - t0) / (t1 - t0)

        if self.interpolation_method == InterpolationMethod.LOG_LINEAR_DF:
            ldf = self.log_dfs[i0] + w * (self.log_dfs[i1] - self.log_dfs[i0])
            return math.exp(ldf)

        if self.interpolation_method == InterpolationMethod.LINEAR_ZERO:
            z0, z1 = self.zero_rates_cont[i0], self.zero_rates_cont[i1]
            z = z0 + w * (z1 - z0)
            return math.exp(-z * t)

        raise ValueError(f"Unsupported interpolation_method: {self.interpolation_method}")

    def df_on_date(self, target_date: date) -> float:
        """Compute DF(as_of, target_date)."""
        if target_date < self.as_of:
            raise QuantForgeValidationError(
                "DATE_BEFORE_AS_OF",
                "settlement_date",
                f"Target date {target_date} precedes curve as_of date {self.as_of}.",
            )
        if target_date == self.as_of:
            return 1.0
        t = float(day_count_fraction(self.as_of, target_date, self.curve_day_count))
        return self.df_at_tenor(t)

    def forward_df(self, settlement_date: date, payment_date: date) -> float:
        """Compute DF(settlement_date, payment_date) = DF(as_of, payment) / DF(as_of, settlement)."""
        if self.max_stale_days is not None:
            age = (settlement_date - self.as_of).days
            if age > self.max_stale_days:
                raise QuantForgeValidationError(
                    "STALE_MARKET_SNAPSHOT",
                    "snapshot_id",
                    f"Market snapshot {self.snapshot_id} is {age} days old (limit {self.max_stale_days}).",
                )
        df_settle = self.df_on_date(settlement_date)
        df_pay = self.df_on_date(payment_date)
        return df_pay / df_settle
