"""Convex Mean-Variance Portfolio Optimizer with Ledoit-Wolf Shrinkage Covariance."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize

TRADING_DAYS_PER_YEAR = 252
WEIGHT_DECIMALS = 6
ObjectiveName = Literal["max_return", "max_sharpe", "min_variance"]


class OptimizationError(ValueError):
    """Raised when constraints are infeasible or optimization cannot converge."""

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.details = details or {}


@dataclass(frozen=True)
class PortfolioMetrics:
    expected_annual_return: float
    annualized_volatility: float
    sharpe_ratio: float
    daily_cvar_95: float
    effective_positions: float
    active_assets: int
    shrinkage_intensity: float
    min_achievable_volatility: float
    observations_used: int
    objective: str


@dataclass(frozen=True)
class OptimizationResult:
    optimal_portfolio: dict[str, float]
    metrics: PortfolioMetrics


def _clean_zero(val: float, decimals: int) -> float:
    return round(float(val), decimals) + 0.0


def _validate_max_weight(n_assets: int, max_weight: float) -> None:
    if not math.isfinite(max_weight) or max_weight <= 0.0 or max_weight > 1.0:
        raise OptimizationError("max_weight must be a finite number in the interval (0, 1].")
    if n_assets * max_weight < 1.0 - 1e-9:
        min_req = math.ceil((1.0 / n_assets) * 10000) / 10000.0
        raise OptimizationError(
            f"Infeasible max_weight={max_weight} for {n_assets} assets: "
            f"maximum total allocation is {n_assets * max_weight:.4f} < 1.0.",
            details={"n_assets": n_assets, "min_feasible_max_weight": min_req},
        )
    scale = 10**WEIGHT_DECIMALS
    max_units = int(math.floor(max_weight * scale + 1e-9))
    if n_assets * max_units < scale:
        min_req = math.ceil((1.0 / n_assets) * scale) / scale
        raise OptimizationError(
            f"max_weight={max_weight} cannot sum to 1.0 at {WEIGHT_DECIMALS}-decimal precision "
            f"across {n_assets} assets (minimum feasible max_weight is {min_req:.6f}).",
            details={"n_assets": n_assets, "min_feasible_max_weight": min_req},
        )


def ledoit_wolf_covariance(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute Ledoit-Wolf (2004) linear shrinkage covariance toward scaled identity.

    Computes the scale-invariant optimal shrinkage intensity delta in [0, 1] on the MLE
    sample covariance S = (1/T) X^T X using the identity sum_t x_t^T S x_t = T ||S||_F^2,
    then applies delta to the Bessel-corrected (T/(T-1)) unbiased sample covariance so the
    variance scale matches standard ddof=1 volatility as delta -> 0.
    """
    n_obs, n_assets = returns.shape
    if n_obs < 2:
        raise OptimizationError("At least 2 return observations are required to estimate covariance.")
    if not np.all(np.isfinite(returns)):
        raise OptimizationError("Return matrix contains non-finite values.")

    demeaned = returns - np.mean(returns, axis=0, keepdims=True)
    max_abs = float(np.max(np.abs(demeaned)))

    if max_abs == 0.0:
        return 1e-12 * np.eye(n_assets, dtype=np.float64), 1.0

    # Scale-invariant normalization prevents 4th-power overflow (huge returns) and
    # underflow (low-volatility money-market returns) when evaluating delta.
    scaled = demeaned / max_abs
    sample_mle_scaled = (scaled.T @ scaled) / float(n_obs)

    if n_assets == 1:
        unbiased_var = float(sample_mle_scaled[0, 0]) * (max_abs * max_abs) * (n_obs / (n_obs - 1.0))
        return np.array([[max(unbiased_var, 1e-12)]], dtype=np.float64), 0.0

    mu_target_scaled = float(np.trace(sample_mle_scaled)) / float(n_assets)
    diff = sample_mle_scaled - mu_target_scaled * np.eye(n_assets, dtype=np.float64)
    d2 = float(np.sum(diff * diff)) / float(n_assets)

    if d2 <= 1e-30:
        delta = 1.0
    else:
        # Exact identity: sum_t ||x_t x_t^T - S||_F^2 = sum_t ||x_t||_2^4 - T * ||S||_F^2
        row_norm_sq = np.sum(scaled * scaled, axis=1)
        s_frob_sq = float(np.sum(sample_mle_scaled * sample_mle_scaled))
        b2_bar = (float(np.sum(row_norm_sq * row_norm_sq)) - float(n_obs) * s_frob_sq) / (
            float(n_assets) * float(n_obs) * float(n_obs)
        )
        b2 = min(max(b2_bar, 0.0), d2)
        delta = float(b2 / d2)

    scale_sq = max_abs * max_abs
    sample_unbiased = sample_mle_scaled * scale_sq * (n_obs / (n_obs - 1.0))
    mu_unbiased = float(np.trace(sample_unbiased)) / float(n_assets)
    cov_shrunk = (1.0 - delta) * sample_unbiased + delta * mu_unbiased * np.eye(
        n_assets, dtype=np.float64
    )
    cov_shrunk = 0.5 * (cov_shrunk + cov_shrunk.T)

    if not np.all(np.isfinite(cov_shrunk)):
        raise OptimizationError("Covariance estimation overflowed to non-finite values.")

    min_eig = float(np.min(np.linalg.eigvalsh(cov_shrunk)))
    if not math.isfinite(min_eig):
        raise OptimizationError("Covariance eigenvalue decomposition failed.")
    if min_eig < 1e-12:
        cov_shrunk = cov_shrunk + (1e-12 - min_eig) * np.eye(n_assets, dtype=np.float64)

    return cov_shrunk, _clean_zero(delta, 6)


def _project_capped_simplex(v: np.ndarray, max_weight: float) -> np.ndarray:
    """Euclidean projection onto {w : 0 <= w_i <= max_weight, sum(w) = 1} via bisection."""
    n = len(v)
    if n * max_weight < 1.0 - 1e-12:
        raise OptimizationError("Cannot project onto an empty capped simplex.")
    lo = float(np.min(v)) - max_weight - 1.0
    hi = float(np.max(v)) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        s = float(np.sum(np.clip(v - mid, 0.0, max_weight)))
        if s > 1.0:
            lo = mid
        else:
            hi = mid
    return np.clip(v - 0.5 * (lo + hi), 0.0, max_weight)


def _solve_min_variance(cov_ann: np.ndarray, max_weight: float) -> tuple[np.ndarray, float]:
    n = cov_ann.shape[0]
    if n == 1:
        w1 = np.array([1.0], dtype=np.float64)
        return w1, math.sqrt(max(0.0, float(cov_ann[0, 0])))

    bounds = [(0.0, max_weight)] * n
    w0 = np.full(n, 1.0 / n, dtype=np.float64)
    constraints = [
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(n)}
    ]

    diag = np.maximum(np.diag(cov_ann), 1e-12)
    w_inv_var = _project_capped_simplex((1.0 / diag) / np.sum(1.0 / diag), max_weight)

    best_w: np.ndarray = w0
    best_var = float(w0 @ cov_ann @ w0)
    if float(w_inv_var @ cov_ann @ w_inv_var) < best_var:
        best_w = w_inv_var
        best_var = float(w_inv_var @ cov_ann @ w_inv_var)

    for start in (w0, w_inv_var):
        res = minimize(
            fun=lambda w: 0.5 * float(w @ cov_ann @ w),
            x0=start,
            jac=lambda w: cov_ann @ w,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 600},
        )
        if not np.all(np.isfinite(res.x)):
            continue
        w_cand = np.clip(res.x, 0.0, max_weight)
        if abs(float(np.sum(w_cand)) - 1.0) <= 1e-4:
            w_cand = _project_capped_simplex(w_cand, max_weight)
            var_val = float(w_cand @ cov_ann @ w_cand)
            if math.isfinite(var_val) and var_val >= 0.0 and var_val < best_var:
                best_var = var_val
                best_w = w_cand

    if not math.isfinite(best_var):
        raise OptimizationError("Minimum-variance solver failed to find a finite portfolio.")

    return best_w, math.sqrt(max(0.0, best_var))


def _greedy_max_return_start(mu_ann: np.ndarray, max_weight: float) -> np.ndarray:
    n = len(mu_ann)
    w = np.zeros(n, dtype=np.float64)
    order = np.argsort(-mu_ann)
    remaining = 1.0
    for idx in order:
        alloc = min(max_weight, remaining)
        w[idx] = alloc
        remaining -= alloc
        if remaining <= 1e-12:
            break
    return w


def _pull_inside_risk_budget(
    w: np.ndarray, w_mvp: np.ndarray, cov_ann: np.ndarray, max_var: float
) -> np.ndarray:
    """Convexly blend w toward w_mvp if numerical tolerance left w slightly above max_var."""
    cur_var = float(w @ cov_ann @ w)
    if cur_var <= max_var:
        return w
    mvp_var = float(w_mvp @ cov_ann @ w_mvp)
    if mvp_var >= max_var:
        return w_mvp
    # Solve ||(1-a)w + a*w_mvp||_Sigma^2 = max_var via exact quadratic in a in [0, 1]
    d = w_mvp - w
    a_coef = float(d @ cov_ann @ d)
    b_coef = 2.0 * float(w @ cov_ann @ d)
    c_coef = cur_var - max_var
    disc = max(0.0, b_coef * b_coef - 4.0 * a_coef * c_coef)
    if a_coef <= 1e-18:
        return w_mvp
    alpha = (-b_coef - math.sqrt(disc)) / (2.0 * a_coef)
    alpha = min(max(alpha + 1e-9, 0.0), 1.0)
    return (1.0 - alpha) * w + alpha * w_mvp


def _round_weights_preserving_invariants(
    tickers: list[str],
    weights: np.ndarray,
    cov_ann: np.ndarray,
    max_weight: float,
    risk_level: float,
    risk_binding: bool,
    decimals: int = WEIGHT_DECIMALS,
) -> dict[str, float]:
    """Round weights using Hamilton largest-remainder method while strictly preserving:
    1) sum(w) == 1.0
    2) 0.0 <= w_i <= max_weight
    3) sqrt(w^T cov_ann w) <= risk_level (when risk constraint can bind)
    """
    scale = 10**decimals
    max_units = int(math.floor(max_weight * scale + 1e-9))

    cleaned = np.where(weights < 1e-9, 0.0, np.clip(weights, 0.0, max_weight))
    cleaned = _project_capped_simplex(cleaned, max_weight)

    raw_units = cleaned * scale
    int_units = np.floor(raw_units).astype(np.int64)
    int_units = np.minimum(int_units, max_units)
    deficit = scale - int(np.sum(int_units))

    remainders = raw_units - int_units
    if deficit > 0:
        # True Hamilton / largest-remainder pass: +1 unit per asset in descending remainder order
        order = np.argsort(-remainders)
        for idx in order:
            if deficit == 0:
                break
            if int(int_units[idx]) < max_units:
                int_units[idx] += 1
                deficit -= 1
        # Only if residual remains (rare when many assets are capped), fill remaining headroom
        if deficit > 0:
            for idx in order:
                if deficit == 0:
                    break
                headroom = max_units - int(int_units[idx])
                if headroom > 0:
                    add = min(headroom, deficit)
                    int_units[idx] += add
                    deficit -= add
    elif deficit < 0:
        excess = -deficit
        order = np.argsort(remainders)
        for idx in order:
            if excess == 0:
                break
            if int(int_units[idx]) > 0:
                int_units[idx] -= 1
                excess -= 1
        if excess > 0:
            for idx in order:
                if excess == 0:
                    break
                take = min(int(int_units[idx]), excess)
                int_units[idx] -= take
                excess -= take

    # Post-rounding strict volatility repair: if 1e-6 quantization nudged vol > risk_level,
    # shift 1 unit from highest marginal-risk active asset to lowest marginal-risk uncapped asset.
    if risk_binding:
        max_var = risk_level * risk_level
        for _ in range(200):
            w_cur = int_units.astype(np.float64) / scale
            if float(w_cur @ cov_ann @ w_cur) <= max_var:
                break
            grad = cov_ann @ w_cur
            donors = [i for i in range(len(int_units)) if int_units[i] > 0]
            receivers = [i for i in range(len(int_units)) if int_units[i] < max_units]
            if not donors or not receivers:
                break
            best_donor = max(donors, key=lambda i: grad[i])
            best_recv = min(receivers, key=lambda i: grad[i])
            if best_donor == best_recv or grad[best_donor] <= grad[best_recv]:
                break
            int_units[best_donor] -= 1
            int_units[best_recv] += 1

    return {ticker: _clean_zero(int(u) / scale, decimals) for ticker, u in zip(tickers, int_units)}


def _compute_daily_cvar_95(returns: np.ndarray, weights: np.ndarray) -> float:
    port_returns = returns @ weights
    cutoff = float(np.quantile(port_returns, 0.05))
    tail = port_returns[port_returns <= cutoff]
    if len(tail) == 0:
        return _clean_zero(max(0.0, -cutoff), 6)
    return _clean_zero(max(0.0, -float(np.mean(tail))), 6)


def _solve_from_precomputed(
    tickers: list[str],
    returns: np.ndarray,
    mu_ann: np.ndarray,
    cov_ann: np.ndarray,
    shrinkage_delta: float,
    w_mvp: np.ndarray,
    min_vol: float,
    *,
    risk_level: float,
    max_weight: float,
    objective: ObjectiveName,
    risk_free_rate: float,
    extra_start: np.ndarray | None = None,
) -> OptimizationResult:
    n_obs, n_assets = returns.shape

    if risk_level < min_vol - 1e-6:
        raise OptimizationError(
            f"Infeasible risk_level={risk_level:.6f}: minimum achievable annualized volatility "
            f"with max_weight={max_weight} is {min_vol:.6f}.",
            details={
                "requested_risk_level": risk_level,
                "min_achievable_volatility": _clean_zero(min_vol, 6),
                "max_weight": max_weight,
            },
        )

    # By Cauchy-Schwarz, for long-only simplex weights: sqrt(w^T Sigma w) <= max_i sqrt(Sigma_ii).
    # When risk_level exceeds this exact upper bound, omit the quadratic inequality to avoid
    # unnecessary numerical friction or float overflow (e.g. risk_level=1e200).
    max_possible_vol = math.sqrt(max(float(np.max(np.diag(cov_ann))), 0.0))
    risk_binding = risk_level < max_possible_vol * 1.0001
    max_var = (risk_level * risk_level) if risk_binding else float("inf")

    bounds = [(0.0, max_weight)] * n_assets
    constraints: list[dict] = [
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(n_assets)}
    ]
    if risk_binding:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w: max_var - float(w @ cov_ann @ w),
                "jac": lambda w: -2.0 * (cov_ann @ w),
            }
        )

    w_greedy = _greedy_max_return_start(mu_ann, max_weight)
    effective_objective: ObjectiveName = objective
    # If all feasible portfolios have negative excess return, standard Sharpe maximization
    # is quasi-convex and would blow up volatility; fall back to maximizing expected return.
    if objective == "max_sharpe" and float(mu_ann @ w_greedy) <= risk_free_rate + 1e-12:
        effective_objective = "max_return"

    if n_assets == 1 or effective_objective == "min_variance" or abs(risk_level - min_vol) <= 1e-6:
        best_w = w_mvp
    else:
        w_equal = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
        starts: list[np.ndarray] = [w_mvp]
        if extra_start is not None:
            starts.append(extra_start)
        if not risk_binding or float(w_equal @ cov_ann @ w_equal) <= max_var:
            starts.append(w_equal)
        if not risk_binding or float(w_greedy @ cov_ann @ w_greedy) <= max_var:
            starts.append(w_greedy)
        else:
            starts.append(0.5 * w_mvp + 0.5 * w_greedy)

        if effective_objective == "max_return":
            eps = 1e-5

            def obj_fn(w: np.ndarray) -> float:
                return -float(mu_ann @ w) + eps * float(w @ cov_ann @ w)

            def obj_jac(w: np.ndarray) -> np.ndarray:
                return -mu_ann + 2.0 * eps * (cov_ann @ w)

        elif effective_objective == "max_sharpe":

            def obj_fn(w: np.ndarray) -> float:
                vol = math.sqrt(max(float(w @ cov_ann @ w), 1e-12))
                return -(float(mu_ann @ w) - risk_free_rate) / vol

            def obj_jac(w: np.ndarray) -> np.ndarray:
                var = max(float(w @ cov_ann @ w), 1e-12)
                vol = math.sqrt(var)
                excess = float(mu_ann @ w) - risk_free_rate
                return -(mu_ann * vol - excess * (cov_ann @ w) / vol) / var

        else:
            raise OptimizationError(f"Unsupported objective '{objective}'.")

        best_w = w_mvp
        best_score = obj_fn(w_mvp)

        # Evaluate direct feasible starts first (guarantees optimal corner even if SLSQP stalls)
        for s in starts:
            s_proj = _project_capped_simplex(s, max_weight)
            if not risk_binding or float(s_proj @ cov_ann @ s_proj) <= max_var:
                sc = obj_fn(s_proj)
                if sc < best_score - 1e-10:
                    best_score = sc
                    best_w = s_proj

        for start in starts:
            res = minimize(
                fun=obj_fn,
                x0=start,
                jac=obj_jac,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"ftol": 1e-12, "maxiter": 800},
            )
            if not np.all(np.isfinite(res.x)):
                continue
            w_cand = np.clip(res.x, 0.0, max_weight)
            if abs(float(np.sum(w_cand)) - 1.0) > 1e-4:
                continue
            w_cand = _project_capped_simplex(w_cand, max_weight)
            if risk_binding:
                vol_cand = math.sqrt(max(0.0, float(w_cand @ cov_ann @ w_cand)))
                if vol_cand > risk_level + 1e-4:
                    continue
                if vol_cand > risk_level:
                    w_cand = _pull_inside_risk_budget(w_cand, w_mvp, cov_ann, max_var)
            score = obj_fn(w_cand)
            if score < best_score - 1e-10:
                best_score = score
                best_w = w_cand

    rounded_map = _round_weights_preserving_invariants(
        tickers, best_w, cov_ann, max_weight, risk_level, risk_binding
    )
    final_w = np.asarray([rounded_map[t] for t in tickers], dtype=np.float64)

    port_ret = float(mu_ann @ final_w)
    port_vol = math.sqrt(max(0.0, float(final_w @ cov_ann @ final_w)))
    sharpe = (port_ret - risk_free_rate) / port_vol if port_vol > 1e-12 else 0.0
    hhi = float(np.sum(final_w * final_w))
    eff_n = (1.0 / hhi) if hhi > 1e-12 else 0.0
    cvar_95 = _compute_daily_cvar_95(returns, final_w)

    metrics = PortfolioMetrics(
        expected_annual_return=_clean_zero(port_ret, 6),
        annualized_volatility=_clean_zero(port_vol, 6),
        sharpe_ratio=_clean_zero(sharpe, 4),
        daily_cvar_95=cvar_95,
        effective_positions=_clean_zero(eff_n, 2),
        active_assets=int(sum(1 for w in rounded_map.values() if w > 0.0)),
        shrinkage_intensity=shrinkage_delta,
        min_achievable_volatility=_clean_zero(min_vol, 6),
        observations_used=n_obs,
        objective=effective_objective,
    )

    return OptimizationResult(optimal_portfolio=rounded_map, metrics=metrics)


def optimize_portfolio(
    tickers: list[str],
    returns: np.ndarray,
    *,
    risk_level: float,
    max_weight: float,
    objective: ObjectiveName = "max_return",
    risk_free_rate: float = 0.0,
) -> OptimizationResult:
    """Compute an optimal long-only portfolio under volatility and weight-cap constraints."""
    _, n_assets = returns.shape

    if not math.isfinite(risk_level) or risk_level <= 0.0:
        raise OptimizationError("risk_level must be a finite positive number (annualized volatility cap).")
    _validate_max_weight(n_assets, max_weight)

    cov_daily, shrinkage_delta = ledoit_wolf_covariance(returns)
    cov_ann = cov_daily * float(TRADING_DAYS_PER_YEAR)
    mu_ann = np.mean(returns, axis=0) * float(TRADING_DAYS_PER_YEAR)
    w_mvp, min_vol = _solve_min_variance(cov_ann, max_weight)

    return _solve_from_precomputed(
        tickers,
        returns,
        mu_ann,
        cov_ann,
        shrinkage_delta,
        w_mvp,
        min_vol,
        risk_level=risk_level,
        max_weight=max_weight,
        objective=objective,
        risk_free_rate=risk_free_rate,
    )


def build_efficient_frontier(
    tickers: list[str], returns: np.ndarray, *, max_weight: float, points: int = 12
) -> list[dict[str, float]]:
    """Sample points along the constrained Markowitz Efficient Frontier, reusing covariance & MVP."""
    _, n_assets = returns.shape
    _validate_max_weight(n_assets, max_weight)

    cov_daily, shrinkage_delta = ledoit_wolf_covariance(returns)
    cov_ann = cov_daily * float(TRADING_DAYS_PER_YEAR)
    mu_ann = np.mean(returns, axis=0) * float(TRADING_DAYS_PER_YEAR)

    w_mvp, min_vol = _solve_min_variance(cov_ann, max_weight)
    w_greedy = _greedy_max_return_start(mu_ann, max_weight)
    max_vol = math.sqrt(max(0.0, float(w_greedy @ cov_ann @ w_greedy)))

    n_pts = max(3, min(int(points), 25))
    if max_vol <= min_vol + 1e-5:
        grid = [min_vol]
    else:
        grid = [float(v) for v in np.linspace(min_vol + 1e-5, max_vol, n_pts)]

    curve: list[dict[str, float]] = []
    prev_w = w_mvp
    for target_vol in grid:
        res = _solve_from_precomputed(
            tickers,
            returns,
            mu_ann,
            cov_ann,
            shrinkage_delta,
            w_mvp,
            min_vol,
            risk_level=target_vol,
            max_weight=max_weight,
            objective="max_return",
            risk_free_rate=0.0,
            extra_start=prev_w,
        )
        prev_w = np.asarray([res.optimal_portfolio[t] for t in tickers], dtype=np.float64)
        curve.append(
            {
                "risk": res.metrics.annualized_volatility,
                "expected_return": res.metrics.expected_annual_return,
                "sharpe": res.metrics.sharpe_ratio,
            }
        )
    return curve
