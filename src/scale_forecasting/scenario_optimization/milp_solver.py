"""Phase 1 HiGHS sparse MILP promo/price calendar solver and feasibility check."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from ..errors import GoalSeekInfeasibleError, get_logger

_log = get_logger(__name__)


def _solve_phase1_milp(
    *,
    n_bottom: int,
    h_steps: int,
    base_yhat: np.ndarray,
    base_price: np.ndarray,
    base_promo: np.ndarray,
    cost_vec: np.ndarray,
    promo_cost_vec: np.ndarray,
    eps_vec: np.ndarray,
    promo_lift_rate: np.ndarray,
    lag_dip_rates: np.ndarray,
    cannib_matrix: np.ndarray,
    sigma_mat: np.ndarray,
    price_candidates_per_sku: list[np.ndarray],
    promo_bounds: tuple[float, float],
    binary_promo: bool,
    max_promo_per_sku: np.ndarray,
    cooldown_days: int,
    min_margin_pct: float | None,
    min_gross_margin: float | None,
    min_total_units: float | None,
    max_total_units: float | None,
    max_promo_budget: float | None,
    obj_norm: str,
    risk_lambda: float,
    cvar_alpha: float,
    strict_feasibility: bool,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Solve Phase 1 Mixed-Integer Linear Program via C++ `HiGHS` (`scipy.optimize.milp`)."""
    n_lags = lag_dip_rates.shape[1]
    # Variable indexing:
    # 1. One-hot price choice variables w_{i,h,k} for i in 0..n_bottom-1, h in 0..h_steps-1
    # 2. Promo variables z_{i,h} for i in 0..n_bottom-1, h in 0..h_steps-1
    w_offsets: dict[tuple[int, int], tuple[int, int]] = {}
    idx_cursor = 0
    for i in range(n_bottom):
        k_len = len(price_candidates_per_sku[i])
        for h in range(h_steps):
            w_offsets[(i, h)] = (idx_cursor, k_len)
            idx_cursor += k_len
    n_w_vars = idx_cursor
    n_z_vars = n_bottom * h_steps
    n_vars = n_w_vars + n_z_vars

    def _z_idx(i: int, h: int) -> int:
        return n_w_vars + i * h_steps + h

    # Downside tail risk factor z_alpha for CVaR approximation in linear objective
    tail_prob = max(1.0 - float(cvar_alpha), 0.01)
    from scipy import stats as _sp_stats

    phi_inv = float(_sp_stats.norm.ppf(tail_prob))
    cvar_sigma_mult = float(_sp_stats.norm.pdf(phi_inv) / tail_prob)

    # Precompute linear unit, revenue, and gross margin coefficients for every variable
    unit_coeff = np.zeros(n_vars, dtype=float)
    rev_coeff = np.zeros(n_vars, dtype=float)
    gm_coeff = np.zeros(n_vars, dtype=float)
    risk_gm_coeff = np.zeros(n_vars, dtype=float)

    # Constant offset from (-base_promo) term in promo lift
    const_units = float(np.sum(-base_yhat * promo_lift_rate[:, None] * base_promo))
    const_rev = float(np.sum(-base_price * base_yhat * promo_lift_rate[:, None] * base_promo))
    const_gm = float(
        np.sum(
            -(base_price - cost_vec[:, None]) * base_yhat * promo_lift_rate[:, None] * base_promo
        )
    )

    lb = np.zeros(n_vars, dtype=float)
    ub = np.ones(n_vars, dtype=float)
    integrality = np.ones(n_vars, dtype=int)

    for i in range(n_bottom):
        rel_grid = price_candidates_per_sku[i]
        c_i = cost_vec[i]
        eps_i = eps_vec[i]
        # Evaluate candidate price points across horizon steps
        for h in range(h_steps):
            start_idx, k_len = w_offsets[(i, h)]
            y0 = base_yhat[i, h]
            p0 = base_price[i, h]
            sig_ih = sigma_mat[i, h]
            for k in range(k_len):
                v_idx = start_idx + k
                delta_k = float(rel_grid[k])
                p_k = p0 * (1.0 + delta_k)
                q_k = max(0.05 * y0, y0 * (1.0 + eps_i * delta_k))
                r_k = p_k * q_k
                gm_k = (p_k - c_i) * q_k
                # CVaR downside profit on step (i, h): E[GM] - cvar_sigma_mult * |p_k - c_i| * sig
                # Plus quadratic risk penalty on extreme price hikes that amplify profit variance
                downside_pen = (
                    cvar_sigma_mult * max(0.0, p_k - c_i) * sig_ih * (1.0 + 1.5 * max(0.0, delta_k))
                )
                cvar_k = gm_k - downside_pen

                unit_coeff[v_idx] = q_k
                rev_coeff[v_idx] = r_k
                gm_coeff[v_idx] = gm_k
                risk_gm_coeff[v_idx] = (1.0 - risk_lambda) * gm_k + risk_lambda * cvar_k

    # Promo variable coefficients (including direct lift at step h, future pull-forward dips
    # at h+1..h+L, and concurrent cannibalization on peers j != i at step h)
    use_int_promo = bool(binary_promo or (max_promo_per_sku < h_steps).any() or cooldown_days > 0)
    p_lo, p_hi = float(promo_bounds[0]), float(promo_bounds[1])
    for i in range(n_bottom):
        for h in range(h_steps):
            z_v = _z_idx(i, h)
            lb[z_v] = p_lo if max_promo_per_sku[i] > 0 else 0.0
            ub[z_v] = p_hi if max_promo_per_sku[i] > 0 else 0.0
            integrality[z_v] = 1 if use_int_promo else 0

            # Direct lift on SKU i at step h
            dq_direct = base_yhat[i, h] * promo_lift_rate[i]
            p0_ih = base_price[i, h]
            c_i = cost_vec[i]
            dr_direct = p0_ih * dq_direct
            dgm_direct = (p0_ih - c_i) * dq_direct - promo_cost_vec[i]

            # Lagged pull-forward dips on SKU i at steps h + 1 .. h + L:
            # `dq_lags` / `dr_lags` / `dgm_lags` track in-horizon steps (`h_fut < h_steps`) for
            # exact in-horizon constraint accounting, while `obj_*_lags` also include steady-state
            # post-horizon carryover (`h_fut >= h_steps`) so end-of-horizon promotions are never
            # artificially exempted from their post-promo dip in the objective.
            dq_lags = 0.0
            dr_lags = 0.0
            dgm_lags = 0.0
            obj_dq_lags = 0.0
            obj_dr_lags = 0.0
            obj_dgm_lags = 0.0
            for lag_idx in range(n_lags):
                h_fut = h + lag_idx + 1
                h_ref = min(h_fut, h_steps - 1)
                dq_l = base_yhat[i, h_ref] * lag_dip_rates[i, lag_idx]
                p0_fut = base_price[i, h_ref]
                obj_dq_lags += dq_l
                obj_dr_lags += p0_fut * dq_l
                obj_dgm_lags += (p0_fut - c_i) * dq_l
                if h_fut < h_steps:
                    dq_lags += dq_l
                    dr_lags += p0_fut * dq_l
                    dgm_lags += (p0_fut - c_i) * dq_l

            # Concurrent cannibalization on peer SKUs j != i at step h
            dq_cannib = 0.0
            dr_cannib = 0.0
            dgm_cannib = 0.0
            if n_bottom >= 2:
                for j in range(n_bottom):
                    if j != i and cannib_matrix[j, i] != 0.0:
                        dq_c = base_yhat[j, h] * cannib_matrix[j, i]
                        p0_jh = base_price[j, h]
                        c_j = cost_vec[j]
                        dq_cannib += dq_c
                        dr_cannib += p0_jh * dq_c
                        dgm_cannib += (p0_jh - c_j) * dq_c

            tot_dq = dq_direct + dq_lags + dq_cannib
            tot_dr = dr_direct + dr_lags + dr_cannib
            tot_dgm = dgm_direct + dgm_lags + dgm_cannib
            obj_tot_dgm = dgm_direct + obj_dgm_lags + dgm_cannib
            promo_risk_pen = cvar_sigma_mult * 0.25 * max(0.0, p0_ih - c_i) * sigma_mat[i, h]

            unit_coeff[z_v] = tot_dq
            rev_coeff[z_v] = tot_dr
            gm_coeff[z_v] = tot_dgm
            risk_gm_coeff[z_v] = obj_tot_dgm - risk_lambda * promo_risk_pen
            if obj_tot_dgm < 0.0 and tot_dgm > obj_tot_dgm:
                # Net-negative lifecycle promotion: reflect full lifecycle dip in objective
                gm_coeff[z_v] = obj_tot_dgm

    # Objective vector for minimization (`milp` minimizes `c @ x`)
    if obj_norm == "gross_profit":
        c_obj = -(risk_gm_coeff if risk_lambda > 0.0 else gm_coeff)
    elif obj_norm == "revenue":
        c_obj = -rev_coeff - 1e-4 * gm_coeff
    elif obj_norm == "units":
        c_obj = -unit_coeff - 1e-4 * gm_coeff
    elif obj_norm == "risk_adjusted_profit":
        c_obj = -risk_gm_coeff
    else:
        c_obj = -gm_coeff

    # Assemble linear constraints:
    # Base constraints: one-hot price choice, max_promo_days, min_cooldown_days, max_promo_budget
    base_rows: list[np.ndarray] = []
    base_lb: list[float] = []
    base_ub: list[float] = []

    # 1. One-hot price choice per (i, h): sum_k w_{i,h,k} == 1
    for i in range(n_bottom):
        for h in range(h_steps):
            start_idx, k_len = w_offsets[(i, h)]
            row = np.zeros(n_vars, dtype=float)
            row[start_idx : start_idx + k_len] = 1.0
            base_rows.append(row)
            base_lb.append(1.0)
            base_ub.append(1.0)

    # 2. Max promo days per SKU i: sum_h z_{i,h} <= max_promo_per_sku[i]
    for i in range(n_bottom):
        if max_promo_per_sku[i] < h_steps:
            row = np.zeros(n_vars, dtype=float)
            for h in range(h_steps):
                row[_z_idx(i, h)] = 1.0
            base_rows.append(row)
            base_lb.append(-np.inf)
            base_ub.append(float(max_promo_per_sku[i]))

    # 3. Minimum cooldown days between promo pulses: sum_{tau=h}^{h+cooldown_days} z_{i,tau} <= 1
    if cooldown_days >= 1:
        for i in range(n_bottom):
            for h in range(h_steps):
                end_h = min(h_steps, h + int(cooldown_days) + 1)
                if end_h - h >= 2:
                    row = np.zeros(n_vars, dtype=float)
                    for tau in range(h, end_h):
                        row[_z_idx(i, tau)] = 1.0
                    base_rows.append(row)
                    base_lb.append(-np.inf)
                    base_ub.append(1.0)

    # 4. Max promo budget: sum_{i,h} promo_cost_i * z_{i,h} <= max_promo_budget
    if max_promo_budget is not None:
        row = np.zeros(n_vars, dtype=float)
        for i in range(n_bottom):
            for h in range(h_steps):
                row[_z_idx(i, h)] = promo_cost_vec[i]
        base_rows.append(row)
        base_lb.append(-np.inf)
        base_ub.append(float(max_promo_budget))

    # Optional portfolio guardrails (margin floor, unit bounds)
    extra_rows: list[np.ndarray] = []
    extra_lb: list[float] = []
    extra_ub: list[float] = []

    if min_margin_pct is not None:
        # Portfolio gross margin >= min_margin_pct * portfolio revenue
        # <=> (gm_coeff - m * rev_coeff) @ x >= m * const_rev - const_gm
        m_val = float(min_margin_pct)
        row_m = gm_coeff - m_val * rev_coeff
        rhs_m = m_val * const_rev - const_gm
        extra_rows.append(row_m)
        extra_lb.append(float(rhs_m))
        extra_ub.append(np.inf)

    if min_gross_margin is not None:
        extra_rows.append(gm_coeff.copy())
        extra_lb.append(float(min_gross_margin) - const_gm)
        extra_ub.append(np.inf)

    if min_total_units is not None or max_total_units is not None:
        u_lo = float(min_total_units) - const_units if min_total_units is not None else -np.inf
        u_hi = float(max_total_units) - const_units if max_total_units is not None else np.inf
        extra_rows.append(unit_coeff.copy())
        extra_lb.append(u_lo)
        extra_ub.append(u_hi)

    all_rows = base_rows + extra_rows
    all_lb = base_lb + extra_lb
    all_ub = base_ub + extra_ub

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(
            csc_matrix(np.vstack(all_rows)),
            np.asarray(all_lb, dtype=float),
            np.asarray(all_ub, dtype=float),
        ),
    )

    status = "optimal"
    if not res.success or res.x is None:
        if strict_feasibility:
            raise GoalSeekInfeasibleError(
                "Scenario optimization constraints (min_margin_pct / unit bounds / price_bounds) "
                "are jointly infeasible."
            )
        # Solve with hard operational constraints (price grid, max_promo_days, cooldown_days,
        # promo_budget) and soft penalty on margin/unit guardrails
        status = "infeasible_relaxed"
        c_pen = c_obj.copy()
        if min_margin_pct is not None:
            c_pen = c_pen - 10.0 * (gm_coeff - float(min_margin_pct) * rev_coeff)
        if min_total_units is not None:
            c_pen = c_pen - 10.0 * unit_coeff
        if max_total_units is not None:
            c_pen = c_pen + 10.0 * unit_coeff
        res = milp(
            c=c_pen,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(
                csc_matrix(np.vstack(base_rows)),
                np.asarray(base_lb, dtype=float),
                np.asarray(base_ub, dtype=float),
            ),
        )

    rel_p_out = np.zeros((n_bottom, h_steps), dtype=float)
    promo_out = np.zeros((n_bottom, h_steps), dtype=float)
    if res.success and res.x is not None:
        x_sol = np.asarray(res.x, dtype=float)
        for i in range(n_bottom):
            rel_grid = price_candidates_per_sku[i]
            for h in range(h_steps):
                start_idx, k_len = w_offsets[(i, h)]
                w_slice = x_sol[start_idx : start_idx + k_len]
                best_k = int(np.argmax(w_slice))
                rel_p_out[i, h] = float(rel_grid[best_k])
                z_val = float(x_sol[_z_idx(i, h)])
                promo_out[i, h] = (
                    round(z_val) if use_int_promo else float(np.clip(z_val, p_lo, p_hi))
                )
    return rel_p_out, promo_out, status


def _is_schedule_feasible(
    eval_dict: Mapping[str, Any],
    *,
    min_margin_pct: float | None,
    min_gross_margin: float | None,
    min_total_units: float | None,
    max_total_units: float | None,
    tol: float = 1e-5,
) -> bool:
    """Return True if `eval_dict` satisfies portfolio margin and unit guardrails within `tol`."""
    if min_margin_pct is not None and float(eval_dict["margin_pct"]) < float(min_margin_pct) - tol:
        return False
    if min_gross_margin is not None and float(eval_dict["tot_gm"]) < float(min_gross_margin) - tol:
        return False
    if min_total_units is not None and float(eval_dict["tot_units"]) < float(min_total_units) - tol:
        return False
    return not (
        max_total_units is not None and float(eval_dict["tot_units"]) > float(max_total_units) + tol
    )


solve_phase1_milp = _solve_phase1_milp
is_schedule_feasible = _is_schedule_feasible
