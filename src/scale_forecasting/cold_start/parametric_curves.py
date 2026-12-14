"""Bass diffusion, Weibull lifecycle, Arps decline, and seasonal index curves."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import least_squares, minimize

from .contracts import EPS as _EPS

if TYPE_CHECKING:
    pass
from ..errors import get_logger

_log = get_logger(__name__)


def _extract_seasonal_indices(y: np.ndarray, period: int) -> np.ndarray:
    """Compute multiplicative/additive normalized seasonal ratios of length ``period``."""
    m = max(1, int(period))
    if m <= 1 or y.size < m:
        return np.ones(m, dtype=float)
    mean_y = float(np.mean(np.maximum(y, 0.0)))
    if mean_y <= _EPS:
        return np.ones(m, dtype=float)
    indices = np.ones(m, dtype=float)
    for pos in range(m):
        vals = y[pos::m]
        vals = vals[np.isfinite(vals)]
        if vals.size > 0:
            indices[pos] = max(0.05, float(np.mean(np.maximum(vals, 0.0))) / mean_y)
    idx_mean = float(np.mean(indices))
    if idx_mean > _EPS:
        indices = indices / idx_mean
    return np.clip(indices, 0.1, 4.0)


def _bass_rate_curve(t: np.ndarray, p: float, q: float, m_pot: float) -> np.ndarray:
    """Evaluate the discrete-time Bass (1969) adoption rate $S(t)$ at $t \\ge 1$."""
    p_safe = max(float(p), 1e-5)
    q_safe = max(float(q), 0.0)
    m_safe = max(float(m_pot), 0.0)
    pq = p_safe + q_safe
    exp_term = np.exp(-np.clip(pq * t, -50.0, 50.0))
    denom = (1.0 + (q_safe / p_safe) * exp_term) ** 2
    rate = m_safe * ((pq**2) / p_safe) * exp_term / np.maximum(denom, _EPS)
    return np.maximum(0.0, rate)


def fit_bass_diffusion(
    y: np.ndarray,
    horizon: int,
    *,
    seasonal_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit Bass (1969) innovation ($p$) and imitation ($q$) diffusion parameters and forecast.

    Parameters
    ----------
    y:
        Observed launch history (1-D array of non-negative demand observations). May be empty or
        short; falls back to canonical NPI diffusion priors when $n < 3$.
    horizon:
        Number of future steps $H \\ge 1$ to forecast after ``len(y)``.
    seasonal_indices:
        Optional multiplicative seasonal profile of length $m$.

    Returns
    -------
    tuple[np.ndarray, dict[str, float]]
        ``(future_yhat, {"p": p, "q": q, "m": m_pot})``.
    """
    arr = np.asarray(y, dtype=float)
    arr = arr[np.isfinite(arr)]
    arr = np.maximum(0.0, arr)
    n = int(arr.size)
    h = max(1, int(horizon))

    if n == 0:
        p_hat, q_hat, m_hat = 0.03, 0.38, 100.0
    elif n < 3:
        mean_val = max(float(np.mean(arr)), 1.0)
        p_hat, q_hat = 0.04, 0.35
        # Choose m_hat so initial adoption rate matches mean_val: S(1) ~ m * p
        m_hat = max(mean_val / max(p_hat, 1e-3), float(np.sum(arr)) * 4.0)
    else:
        # Deseasonalize if seasonal_indices provided.
        if seasonal_indices is not None and seasonal_indices.size > 1:
            m_per = seasonal_indices.size
            s_factors = np.array([seasonal_indices[i % m_per] for i in range(n)], dtype=float)
            y_deseas = arr / np.maximum(s_factors, 0.1)
        else:
            y_deseas = arr

        t_obs = np.arange(1, n + 1, dtype=float)
        mean_y = max(float(np.mean(y_deseas)), 1e-3)
        cum_y = float(np.sum(y_deseas))
        m_init = max(cum_y * 2.5, mean_y * (n + h) * 1.5, 1.0)

        def _obj(theta: np.ndarray) -> float:
            p_v, q_v, log_m = float(theta[0]), float(theta[1]), float(theta[2])
            m_v = math.exp(np.clip(log_m, -10.0, 25.0))
            pred = _bass_rate_curve(t_obs, p_v, q_v, m_v)
            resid = (pred - y_deseas) / mean_y
            # Mild prior regularization keeping (p, q) in realistic NPI territory on tiny prefixes
            reg = 0.05 * ((p_v - 0.03) ** 2 + 0.1 * (q_v - 0.35) ** 2)
            return float(np.mean(resid**2) + reg)

        best_x = np.array([0.03, 0.35, math.log(m_init)], dtype=float)
        best_val = _obj(best_x)
        for p0, q0, m_mult in (
            (0.02, 0.30, 2.0),
            (0.05, 0.45, 3.0),
            (0.08, 0.20, 1.8),
        ):
            cand = np.array([p0, q0, math.log(max(cum_y * m_mult, mean_y * 10.0, 1.0))])
            val = _obj(cand)
            if val < best_val:
                best_val = val
                best_x = cand

        res = minimize(
            _obj,
            best_x,
            method="L-BFGS-B",
            bounds=[
                (0.002, 0.45),
                (0.01, 1.20),
                (math.log(max(cum_y * 0.5, 1e-2)), math.log(max(cum_y * 50.0, 1e6))),
            ],
            options={"maxiter": 80},
        )
        p_hat = float(res.x[0])
        q_hat = float(res.x[1])
        m_hat = float(math.exp(np.clip(float(res.x[2]), -10.0, 25.0)))

    t_fut = np.arange(n + 1, n + h + 1, dtype=float)
    fut_curve = _bass_rate_curve(t_fut, p_hat, q_hat, m_hat)
    if seasonal_indices is not None and seasonal_indices.size > 1:
        m_per = seasonal_indices.size
        fut_s = np.array([seasonal_indices[(n + i) % m_per] for i in range(h)], dtype=float)
        fut_curve = fut_curve * fut_s

    return np.maximum(0.0, fut_curve), {
        "p": round(float(p_hat), 6),
        "q": round(float(q_hat), 6),
        "m": round(float(m_hat), 4),
    }


def _weibull_rate_curve(
    t: np.ndarray, k: float, lam: float, amp: float, baseline: float
) -> np.ndarray:
    """Evaluate the Weibull product lifecycle curve at $t \\ge 1$."""
    k_safe = max(float(k), 0.15)
    lam_safe = max(float(lam), 0.5)
    amp_safe = max(float(amp), 0.0)
    base_safe = max(float(baseline), 0.0)
    scaled_t = np.maximum(t, 0.1) / lam_safe
    log_kernel = (
        math.log(k_safe / lam_safe)
        + (k_safe - 1.0) * np.log(scaled_t)
        - np.power(scaled_t, np.clip(k_safe, 0.15, 8.0))
    )
    kernel = np.exp(np.clip(log_kernel, -50.0, 30.0))
    return np.maximum(0.0, amp_safe * kernel + base_safe)


def fit_weibull_lifecycle(
    y: np.ndarray,
    horizon: int,
    *,
    seasonal_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit a Weibull surge-and-decay product lifecycle curve and project forward.

    Models product launches with rapid early peak and post-launch decay:
    $$f(t) = A (k / \\lambda) (t / \\lambda)^{k-1} e^{-(t/\\lambda)^k} + b_{\\text{steady}}$$

    Parameters
    ----------
    y:
        Observed launch history (1-D array).
    horizon:
        Number of future steps $H \\ge 1$ to forecast.
    seasonal_indices:
        Optional multiplicative seasonal profile of length $m$.

    Returns
    -------
    tuple[np.ndarray, dict[str, float]]
        ``(future_yhat, {"k": k, "lambda": lam, "amplitude": amp, "baseline": baseline})``.
    """
    arr = np.asarray(y, dtype=float)
    arr = arr[np.isfinite(arr)]
    arr = np.maximum(0.0, arr)
    n = int(arr.size)
    h = max(1, int(horizon))

    if n == 0:
        k_hat, lam_hat, amp_hat, base_hat = 1.6, 10.0, 250.0, 10.0
    elif n < 3:
        mean_val = max(float(np.mean(arr)), 1.0)
        k_hat, lam_hat = 1.5, float(max(n + h // 2, 6))
        base_hat = 0.25 * mean_val
        amp_hat = mean_val * lam_hat * 2.0
    else:
        if seasonal_indices is not None and seasonal_indices.size > 1:
            m_per = seasonal_indices.size
            s_factors = np.array([seasonal_indices[i % m_per] for i in range(n)], dtype=float)
            y_deseas = arr / np.maximum(s_factors, 0.1)
        else:
            y_deseas = arr

        t_obs = np.arange(1, n + 1, dtype=float)
        mean_y = max(float(np.mean(y_deseas)), 1e-3)
        min_y = float(np.min(y_deseas))
        peak_idx = int(np.argmax(y_deseas)) + 1
        lam_init = float(max(peak_idx * 1.25, 3.0))
        amp_init = max(float(np.sum(y_deseas)) * 1.5, mean_y * lam_init * 2.0, 1.0)
        base_init = max(0.0, min_y * 0.5)

        def _obj(theta: np.ndarray) -> float:
            k_v = float(theta[0])
            lam_v = float(theta[1])
            amp_v = math.exp(np.clip(float(theta[2]), -10.0, 25.0))
            base_v = float(theta[3])
            pred = _weibull_rate_curve(t_obs, k_v, lam_v, amp_v, base_v)
            resid = (pred - y_deseas) / mean_y
            reg = 0.02 * ((k_v - 1.6) ** 2 + ((lam_v - lam_init) / max(lam_init, 5.0)) ** 2)
            return float(np.mean(resid**2) + reg)

        x0 = np.array([1.6, lam_init, math.log(amp_init), base_init], dtype=float)
        res = minimize(
            _obj,
            x0,
            method="L-BFGS-B",
            bounds=[
                (0.5, 5.0),
                (1.5, float(max(n + h * 2, 20))),
                (math.log(max(mean_y * 0.1, 1e-3)), math.log(max(amp_init * 30.0, 1e6))),
                (0.0, float(max(mean_y * 1.5, 1.0))),
            ],
            options={"maxiter": 80},
        )
        k_hat = float(res.x[0])
        lam_hat = float(res.x[1])
        amp_hat = float(math.exp(np.clip(float(res.x[2]), -10.0, 25.0)))
        base_hat = float(res.x[3])

    t_fut = np.arange(n + 1, n + h + 1, dtype=float)
    fut_curve = _weibull_rate_curve(t_fut, k_hat, lam_hat, amp_hat, base_hat)
    if seasonal_indices is not None and seasonal_indices.size > 1:
        m_per = seasonal_indices.size
        fut_s = np.array([seasonal_indices[(n + i) % m_per] for i in range(h)], dtype=float)
        fut_curve = fut_curve * fut_s

    return np.maximum(0.0, fut_curve), {
        "k": round(float(k_hat), 6),
        "lambda": round(float(lam_hat), 6),
        "amplitude": round(float(amp_hat), 4),
        "baseline": round(float(base_hat), 4),
    }


def _arps_unit_basis(t: np.ndarray, b: float, d_i: float) -> np.ndarray:
    """Evaluate the unit Arps (1945) decline curve $(1 + b D_i t)^{-1/b}$ (or $e^{-D_i t}$)."""
    b_safe = float(np.clip(b, 0.0, 1.0))
    d_safe = max(float(d_i), 0.0)
    t_safe = np.maximum(0.0, np.asarray(t, dtype=float))
    if d_safe <= 1e-12:
        return np.ones_like(t_safe)
    if b_safe < 1e-5:
        return np.exp(-np.clip(d_safe * t_safe, 0.0, 60.0))
    base = np.maximum(1.0 + b_safe * d_safe * t_safe, 1e-12)
    return np.exp(-np.clip(np.log(base) / b_safe, 0.0, 60.0))


def _arps_rate_curve(t: np.ndarray, q_i: float, b: float, d_i: float) -> np.ndarray:
    """Evaluate the Arps (1945) decline rate $q(t)$ at $t \\ge 0$."""
    q_safe = max(float(q_i), 0.0)
    return np.maximum(0.0, q_safe * _arps_unit_basis(t, b, d_i))


def _arps_cumulative_at(t_end: float, q_i: float, b: float, d_i: float) -> float:
    """Analytical cumulative production $N_p(T) = \\int_0^T q(t)\\,dt$ under Arps decline."""
    t_val = max(0.0, float(t_end))
    q_val = max(0.0, float(q_i))
    b_val = float(np.clip(b, 0.0, 1.0))
    d_val = max(0.0, float(d_i))
    if t_val <= 0.0 or q_val <= 0.0:
        return 0.0
    if d_val <= 1e-12:
        return float(q_val * t_val)
    if b_val < 1e-4:
        return float((q_val / d_val) * (1.0 - math.exp(-min(d_val * t_val, 60.0))))
    if abs(b_val - 1.0) < 1e-4:
        return float((q_val / d_val) * math.log1p(d_val * t_val))
    term = (1.0 + b_val * d_val * t_val) ** (1.0 - (1.0 / b_val))
    return float((q_val / ((1.0 - b_val) * d_val)) * (1.0 - term))


def _arps_cumulative_eur(
    q_i: float,
    b: float,
    d_i: float,
    *,
    n_obs: int = 0,
    q_econ: float = 1.0,
    max_eur_steps: float = 3650.0,
) -> tuple[float, float]:
    """Compute ``(eur_total, eur_remaining)`` from $t=0$ to $q(T) = q_{\\text{econ}}$.

    Integrates $q(t) = q_i (1 + b D_i t)^{-1/b}$ up to $T_{\\text{lim}} = \\min(T_{\\text{econ}},
    T_{\\max})$, ensuring $T_{\\text{lim}} \\ge n_{\\text{obs}}$ so ``eur_total >= cumulative``.
    """
    q_val = max(0.0, float(q_i))
    b_val = float(np.clip(b, 0.0, 1.0))
    d_val = max(0.0, float(d_i))
    t_max = max(float(max_eur_steps), float(max(0, n_obs)), 1.0)
    q_lim = max(0.0, float(q_econ))

    if q_val <= 0.0:
        return 0.0, 0.0
    if d_val <= 1e-9 or q_lim <= 0.0:
        t_lim = t_max
    elif q_val <= q_lim:
        t_lim = float(max(0, n_obs))
    elif b_val < 1e-4:
        t_econ = math.log(q_val / q_lim) / d_val
        t_lim = min(t_econ, t_max)
    else:
        t_econ = (((q_val / q_lim) ** b_val) - 1.0) / (b_val * d_val)
        t_lim = min(t_econ, t_max)

    t_obs = float(max(0, int(n_obs)))
    t_total = max(t_lim, t_obs)
    eur_total = _arps_cumulative_at(t_total, q_val, b_val, d_val)
    cum_obs = _arps_cumulative_at(min(t_obs, t_total), q_val, b_val, d_val)
    eur_rem = max(0.0, eur_total - cum_obs)
    return float(eur_total), float(eur_rem)


def fit_arps_decline(
    y: np.ndarray,
    horizon: int,
    *,
    seasonal_indices: np.ndarray | None = None,
    q_econ: float = 1.0,
    max_eur_steps: float = 3650.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit Arps (1945) hyperbolic/harmonic/exponential decline curve and compute analytical EUR.

    Models physics-constrained depleting assets (oil/gas wells, geothermal reservoirs, battery
    capacity degradation, legacy SaaS cohort decay):

    $$q(t) = \\frac{q_i}{(1 + b D_i t)^{1/b}}, \\qquad 0 \\le b \\le 1, \\quad D_i > 0$$

    with $b = 0$ reducing to exponential decline $q_i e^{-D_i t}$ and $b = 1$ to harmonic decline
    $q_i / (1 + D_i t)$ for $t = 0, 1, \\dots, n-1$.

    Returns
    -------
    tuple[np.ndarray, dict[str, float]]
        ``(future_yhat, {"q_i": q_i, "b": b, "d_i": d_i, "eur_total": eur_total,
        "eur_remaining": eur_rem})``.
    """
    arr = np.asarray(y, dtype=float)
    arr = arr[np.isfinite(arr)]
    arr = np.maximum(0.0, arr)
    n = int(arr.size)
    h = max(1, int(horizon))

    if n == 0:
        qi_hat, b_hat, di_hat = 100.0, 0.5, 0.05
    elif n == 1:
        qi_hat = max(float(arr[0]), 1.0)
        b_hat, di_hat = 0.5, 0.05
    elif n == 2:
        qi_hat = max(float(arr[0]), 1e-3)
        b_hat = 0.5
        if arr[0] > arr[1] > 0.0:
            di_hat = float(np.clip(((arr[0] / arr[1]) ** b_hat - 1.0) / b_hat, 1e-4, 2.0))
        else:
            di_hat = 0.05
    else:
        if seasonal_indices is not None and seasonal_indices.size > 1:
            m_per = seasonal_indices.size
            s_factors = np.array([seasonal_indices[i % m_per] for i in range(n)], dtype=float)
            y_deseas = arr / np.maximum(s_factors, 0.1)
        else:
            y_deseas = arr

        t_obs = np.arange(0, n, dtype=float)
        scale_y = max(float(np.max(y_deseas)), 1e-6)

        def _solve_qi_and_resid(b_v: float, d_v: float) -> tuple[float, np.ndarray]:
            g = _arps_unit_basis(t_obs, b_v, d_v)
            denom = float(np.dot(g, g))
            q_opt = max(float(np.dot(y_deseas, g) / max(denom, 1e-12)), 1e-6)
            return q_opt, (q_opt * g - y_deseas) / scale_y

        # 1. Coarse 2D grid search over (b, d_i) with variable projection for q_i
        b_grid = (0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0)
        d_grid = np.logspace(-3.5, 0.3, 18)
        best_b, best_d = 0.5, 0.05
        _, r0 = _solve_qi_and_resid(best_b, best_d)
        best_loss = float(np.mean(r0**2))
        for b_cand in b_grid:
            for d_cand in d_grid:
                _, r_vec = _solve_qi_and_resid(b_cand, float(d_cand))
                loss = float(np.mean(r_vec**2))
                if loss < best_loss:
                    best_loss = loss
                    best_b = b_cand
                    best_d = float(d_cand)

        # 2. Polish (b, d_i) jointly via Trust-Region Reflective nonlinear least squares
        res_2d = least_squares(
            lambda theta: _solve_qi_and_resid(float(theta[0]), float(theta[1]))[1],
            x0=np.array([best_b, best_d], dtype=float),
            bounds=([0.0, 1e-6], [1.0, 5.0]),
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            max_nfev=200,
        )
        b_hat = float(np.clip(res_2d.x[0], 0.0, 1.0))
        di_hat = float(max(res_2d.x[1], 1e-6))
        qi_hat, r_2d = _solve_qi_and_resid(b_hat, di_hat)
        best_mse = float(np.mean(r_2d**2))

        # 3. Also test exact boundary regimes b=0.0 (exponential) and b=1.0 (harmonic)
        for b_bound in (0.0, 1.0):
            res_1d = least_squares(
                lambda d_arr, _b=b_bound: _solve_qi_and_resid(_b, float(d_arr[0]))[1],
                x0=np.array([di_hat], dtype=float),
                bounds=([1e-6], [5.0]),
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
                max_nfev=100,
            )
            d_b = float(max(res_1d.x[0], 1e-6))
            q_b, r_b = _solve_qi_and_resid(b_bound, d_b)
            mse_b = float(np.mean(r_b**2))
            if mse_b <= best_mse + 1e-11:
                best_mse = mse_b
                b_hat = b_bound
                di_hat = d_b
                qi_hat = q_b

    t_fut = np.arange(n, n + h, dtype=float)
    fut_curve = _arps_rate_curve(t_fut, qi_hat, b_hat, di_hat)
    if seasonal_indices is not None and seasonal_indices.size > 1:
        m_per = seasonal_indices.size
        fut_s = np.array([seasonal_indices[(n + i) % m_per] for i in range(h)], dtype=float)
        fut_curve = fut_curve * fut_s

    eur_tot, eur_rem = _arps_cumulative_eur(
        qi_hat,
        b_hat,
        di_hat,
        n_obs=n,
        q_econ=q_econ,
        max_eur_steps=max_eur_steps,
    )
    return np.maximum(0.0, fut_curve), {
        "q_i": round(float(qi_hat), 4),
        "b": round(float(b_hat), 6),
        "d_i": round(float(di_hat), 6),
        "eur_total": round(float(eur_tot), 4),
        "eur_remaining": round(float(eur_rem), 4),
    }


extract_seasonal_indices = _extract_seasonal_indices
bass_rate_curve = _bass_rate_curve
weibull_rate_curve = _weibull_rate_curve
arps_unit_basis = _arps_unit_basis
arps_rate_curve = _arps_rate_curve
arps_cumulative_at = _arps_cumulative_at
arps_cumulative_eur = _arps_cumulative_eur
