"""Independent price elasticity estimation module (log-log OLS with diagnostics)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats


class ElasticityObservation(BaseModel):
    """Single price/quantity market observation."""

    model_config = ConfigDict(extra="forbid")

    price: float
    quantity: float
    timestamp: str | None = None
    controls: dict[str, float] = Field(default_factory=dict)


class ElasticityScenario(BaseModel):
    """Projected demand response under a hypothetical price shock."""

    price_change_pct: float
    baseline_price: float
    scenario_price: float
    baseline_quantity: float
    projected_quantity: float
    projected_quantity_pct_change: float
    projected_quantity_ci_low: float | None
    projected_quantity_ci_high: float | None


class ElasticityOutput(BaseModel):
    """Descriptive price-elasticity estimate, fit diagnostics, and scenario projections."""

    status: Literal["OK", "INSUFFICIENT_DATA", "UNIDENTIFIABLE_COLLINEAR"]
    model_specification: str
    is_causal: bool = False
    interpretation_note: str
    sample_count: int
    total_input_count: int
    filtered_count: int
    data_filters: dict[str, int]
    estimation_window: dict[str, str | None]
    elasticity: float | None = None
    intercept: float | None = None
    standard_error: float | None = None
    t_statistic: float | None = None
    p_value: float | None = None
    confidence_level: float = 0.95
    confidence_interval: tuple[float, float] | None = None
    r_squared: float | None = None
    adjusted_r_squared: float | None = None
    residual_std_error: float | None = None
    control_coefficients: dict[str, float] = Field(default_factory=dict)
    outlier_observation_indices: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    scenario_results: list[ElasticityScenario] = Field(default_factory=list)


def estimate_price_elasticity(
    observations: list[ElasticityObservation] | list[dict[str, Any]],
    *,
    price_shocks_pct: list[float] | None = None,
    confidence_level: float = 0.95,
) -> ElasticityOutput:
    """Estimate descriptive log-log price elasticity log(Q) = alpha + beta * log(P) + controls."""
    if not (0.5 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie in (0.5, 1.0).")

    parsed: list[ElasticityObservation] = [
        obs if isinstance(obs, ElasticityObservation) else ElasticityObservation.model_validate(obs)
        for obs in observations
    ]

    filter_counts = {
        "non_finite": 0,
        "non_positive_price": 0,
        "non_positive_quantity": 0,
        "inconsistent_controls": 0,
    }

    # Determine expected control keys from first observation that has controls, or union
    control_keys: list[str] = sorted({k for obs in parsed for k in obs.controls.keys()})

    valid_indices: list[int] = []
    valid_prices: list[float] = []
    valid_quantities: list[float] = []
    valid_timestamps: list[str] = []
    valid_controls: list[list[float]] = []

    for idx, obs in enumerate(parsed):
        if not (math.isfinite(obs.price) and math.isfinite(obs.quantity)):
            filter_counts["non_finite"] += 1
            continue
        if obs.price <= 0.0:
            filter_counts["non_positive_price"] += 1
            continue
        if obs.quantity <= 0.0:
            filter_counts["non_positive_quantity"] += 1
            continue

        ctrl_row: list[float] = []
        bad_ctrl = False
        for k in control_keys:
            if k not in obs.controls or not math.isfinite(obs.controls[k]):
                bad_ctrl = True
                break
            ctrl_row.append(float(obs.controls[k]))
        if bad_ctrl:
            filter_counts["inconsistent_controls"] += 1
            continue

        valid_indices.append(idx)
        valid_prices.append(float(obs.price))
        valid_quantities.append(float(obs.quantity))
        if obs.timestamp is not None:
            valid_timestamps.append(obs.timestamp)
        valid_controls.append(ctrl_row)

    n = len(valid_prices)
    filtered_count = len(parsed) - n
    window = {
        "start_timestamp": min(valid_timestamps) if valid_timestamps else None,
        "end_timestamp": max(valid_timestamps) if valid_timestamps else None,
    }

    spec = "log(Q) = alpha + beta * log(P)" + (
        f" + controls({', '.join(control_keys)})" if control_keys else ""
    ) + " + eps"
    interp_note = (
        "Descriptive OLS association from observational inputs; NOT a causal elasticity estimate "
        "without an explicit identification strategy. Scenario outputs are model projections."
    )

    warnings: list[str] = []
    if filtered_count > 0:
        warnings.append(f"Filtered {filtered_count} invalid/non-positive observations prior to log-log fit.")

    n_params = 2 + len(control_keys)
    if n < max(3, n_params + 1):
        warnings.append(
            f"Insufficient valid observations (n={n}) for {n_params} model parameters; need at least {max(3, n_params + 1)}."
        )
        return ElasticityOutput(
            status="INSUFFICIENT_DATA",
            model_specification=spec,
            interpretation_note=interp_note,
            sample_count=n,
            total_input_count=len(parsed),
            filtered_count=filtered_count,
            data_filters=filter_counts,
            estimation_window=window,
            confidence_level=confidence_level,
            warnings=warnings,
        )

    log_p = np.log(np.asarray(valid_prices, dtype=np.float64))
    log_q = np.log(np.asarray(valid_quantities, dtype=np.float64))

    if float(np.std(log_p)) < 1e-12:
        warnings.append("Zero variance in log(price); elasticity slope cannot be identified.")
        return ElasticityOutput(
            status="UNIDENTIFIABLE_COLLINEAR",
            model_specification=spec,
            interpretation_note=interp_note,
            sample_count=n,
            total_input_count=len(parsed),
            filtered_count=filtered_count,
            data_filters=filter_counts,
            estimation_window=window,
            confidence_level=confidence_level,
            warnings=warnings,
        )

    cols = [np.ones(n, dtype=np.float64), log_p]
    if control_keys:
        ctrl_mat = np.asarray(valid_controls, dtype=np.float64)
        for j in range(ctrl_mat.shape[1]):
            cols.append(ctrl_mat[:, j])
    X = np.column_stack(cols)

    rank = int(np.linalg.matrix_rank(X))
    if rank < X.shape[1]:
        warnings.append("Design matrix is rank-deficient (collinear predictors); slope cannot be uniquely identified.")
        return ElasticityOutput(
            status="UNIDENTIFIABLE_COLLINEAR",
            model_specification=spec,
            interpretation_note=interp_note,
            sample_count=n,
            total_input_count=len(parsed),
            filtered_count=filtered_count,
            data_filters=filter_counts,
            estimation_window=window,
            confidence_level=confidence_level,
            warnings=warnings,
        )

    coef, _, _, _ = np.linalg.lstsq(X, log_q, rcond=None)
    alpha = float(coef[0])
    beta = float(coef[1])
    ctrl_coefs = {k: float(coef[2 + j]) for j, k in enumerate(control_keys)}

    fitted = X @ coef
    resid = log_q - fitted
    df_resid = n - X.shape[1]
    rss = float(np.dot(resid, resid))
    tss = float(np.dot(log_q - np.mean(log_q), log_q - np.mean(log_q)))

    s2 = rss / df_resid
    rse = math.sqrt(s2)

    if tss < 1e-15:
        r2 = 0.0
        adj_r2 = 0.0
        warnings.append("Zero variance in log(quantity) (constant demand); R^2 is 0.0.")
    else:
        r2 = 1.0 - (rss / tss)
        adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_resid
        if r2 < 0.2:
            warnings.append(f"Low explanatory power (R^2 = {r2:.4f}); price explains limited variation in quantity.")

    if n < 15:
        warnings.append(f"Small sample size (n={n}); confidence intervals may be wide or sensitive to outliers.")

    # Covariance matrix (X^T X)^-1 * s2
    xtx_inv = np.linalg.inv(X.T @ X)
    se_beta = math.sqrt(max(0.0, float(xtx_inv[1, 1] * s2)))

    if se_beta > 0.0:
        t_stat = beta / se_beta
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_resid))
    else:
        t_stat = 0.0 if abs(beta) < 1e-15 else math.copysign(math.inf, beta)
        p_val = 1.0 if abs(beta) < 1e-15 else 0.0

    t_crit = float(stats.t.ppf(0.5 + confidence_level / 2.0, df=df_resid))
    ci_low = beta - t_crit * se_beta
    ci_high = beta + t_crit * se_beta

    # Outlier diagnostics using leverage & standardized residuals
    outliers: list[int] = []
    if rse > 1e-12:
        hat_diag = np.sum((X @ xtx_inv) * X, axis=1)
        denom = np.sqrt(np.maximum(1e-12, 1.0 - hat_diag)) * rse
        std_resid = np.abs(resid) / denom
        outliers = [valid_indices[i] for i in range(n) if float(std_resid[i]) > 3.0]
        if outliers:
            warnings.append(
                f"Detected {len(outliers)} potential outlier observation(s) with |standardized residual| > 3."
            )

    # Scenario projections around median price/fitted baseline
    shocks = price_shocks_pct if price_shocks_pct is not None else [-10.0, -5.0, 5.0, 10.0]
    p0 = float(np.median(valid_prices))
    q0 = float(np.median(valid_quantities))
    scenarios: list[ElasticityScenario] = []
    for shock in shocks:
        factor = 1.0 + shock / 100.0
        if factor <= 0.0:
            continue
        p_new = p0 * factor
        q_new = q0 * (factor ** beta)
        pct_q = (factor ** beta - 1.0) * 100.0
        q_ci_a = q0 * (factor ** ci_low)
        q_ci_b = q0 * (factor ** ci_high)
        scenarios.append(
            ElasticityScenario(
                price_change_pct=float(shock),
                baseline_price=p0,
                scenario_price=p_new,
                baseline_quantity=q0,
                projected_quantity=q_new,
                projected_quantity_pct_change=pct_q,
                projected_quantity_ci_low=min(q_ci_a, q_ci_b),
                projected_quantity_ci_high=max(q_ci_a, q_ci_b),
            )
        )

    return ElasticityOutput(
        status="OK",
        model_specification=spec,
        interpretation_note=interp_note,
        sample_count=n,
        total_input_count=len(parsed),
        filtered_count=filtered_count,
        data_filters=filter_counts,
        estimation_window=window,
        elasticity=beta,
        intercept=alpha,
        standard_error=se_beta,
        t_statistic=float(t_stat) if math.isfinite(t_stat) else None,
        p_value=p_val,
        confidence_level=confidence_level,
        confidence_interval=(ci_low, ci_high),
        r_squared=r2,
        adjusted_r_squared=adj_r2,
        residual_std_error=rse,
        control_coefficients=ctrl_coefs,
        outlier_observation_indices=outliers,
        warnings=warnings,
        scenario_results=scenarios,
    )
