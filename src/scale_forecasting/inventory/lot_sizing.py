"""Sparse discrete MOQ, case-pack, and fixed-order-cost MILP solver (P0-25)."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from .policy_inputs import normal_loss as _normal_loss


def _expected_shortage_for_sku(
    safety_stock: float,
    protection_demand: float,
    total_std: float,
    copula_draws: np.ndarray | None,
) -> float:
    """Compute expected shortage $E[\\max(0, D_P - (\\mu_P + SS))]$ analytically or via copula."""
    z = float(safety_stock) / max(float(total_std), 1e-9)
    es_norm = float(total_std) * _normal_loss(z)
    if copula_draws is None or copula_draws.size == 0:
        return es_norm
    order_up_to = float(protection_demand) + float(safety_stock)
    es_emp = float(np.mean(np.maximum(0.0, copula_draws - order_up_to)))
    return 0.5 * es_emp + 0.5 * es_norm


def _solve_discrete_lot_sizing_milp(
    *,
    q_cont: np.ndarray,
    q_unconstrained: np.ndarray,
    c_vec: np.ndarray,
    v_vec: np.ndarray,
    h_vec: np.ndarray,
    s_vec: np.ndarray,
    p_eff_vec: np.ndarray,
    moq_vec: np.ndarray,
    mult_vec: np.ndarray,
    prot_dem_vec: np.ndarray,
    inv_pos_vec: np.ndarray,
    tot_std_vec: np.ndarray,
    max_budget: float | None,
    max_volume: float | None,
    max_total_units: float | None,
) -> np.ndarray:
    """Solve Stage 2 discrete MOQ and case-pack lot-sizing via C++ `HiGHS` (`scipy.optimize.milp`).

    For each SKU $i$, represents the discrete order quantity $Q_i$ using a binary MOQ activation
    indicator $u_i \\in \\{0, 1\\}$ and a non-negative variable $n_i$ (integer case-pack count when
    ``mult_vec[i] > 0``, or continuous excess above MOQ when ``mult_vec[i] == 0``):

    $$Q_i = \\text{base}_i u_i + \\text{step}_i n_i, \\quad 0 \\le n_i \\le N_{\\max, i} u_i$$

    where $\\text{base}_i = \\lceil \\text{MOQ}_i / m_i \\rceil m_i$ when $m_i > 0$
    (or $\\text{MOQ}_i$ when $m_i = 0$). Whenever $u_i = 0$, $Q_i = 0$; whenever $u_i = 1$,
    $Q_i \\ge \\text{MOQ}_i$ and $Q_i$ is an exact multiple of $m_i$.
    """
    n_skus = len(q_cont)
    base_vec = np.zeros(n_skus, dtype=float)
    step_vec = np.zeros(n_skus, dtype=float)
    n_max_vec = np.zeros(n_skus, dtype=float)
    is_int_step = np.zeros(n_skus, dtype=bool)

    for i in range(n_skus):
        moq = float(moq_vec[i])
        mult = float(mult_vec[i])
        q_target = max(float(q_cont[i]), float(q_unconstrained[i]))
        if mult > 1e-9:
            step_i = mult
            base_i = math.ceil(max(moq, mult) / mult - 1e-12) * mult if moq > 1e-9 else mult
            q_hi = max(base_i, math.ceil(q_target / mult + 1.0) * mult)
            if max_budget is not None and c_vec[i] > 0:
                q_hi = min(q_hi, math.floor(float(max_budget) / c_vec[i] / mult + 1e-9) * mult)
            if max_volume is not None and v_vec[i] > 0:
                q_hi = min(q_hi, math.floor(float(max_volume) / v_vec[i] / mult + 1e-9) * mult)
            if max_total_units is not None:
                q_hi = min(q_hi, math.floor(float(max_total_units) / mult + 1e-9) * mult)
            n_max_i = max(0.0, math.floor((q_hi - base_i) / mult + 1e-9))
            base_vec[i] = base_i
            step_vec[i] = step_i
            n_max_vec[i] = float(n_max_i)
            is_int_step[i] = True
        elif moq > 1e-9:
            base_i = moq
            q_hi = max(base_i, q_target * 1.25 + base_i)
            if max_budget is not None and c_vec[i] > 0:
                q_hi = min(q_hi, float(max_budget) / c_vec[i])
            if max_volume is not None and v_vec[i] > 0:
                q_hi = min(q_hi, float(max_volume) / v_vec[i])
            if max_total_units is not None:
                q_hi = min(q_hi, float(max_total_units))
            n_max_i = max(0.0, q_hi - base_i)
            base_vec[i] = base_i
            step_vec[i] = 1.0
            n_max_vec[i] = float(n_max_i)
            is_int_step[i] = False
        else:
            base_vec[i] = 0.0
            step_vec[i] = 1.0
            q_hi = max(q_target * 1.25, 1.0)
            if max_budget is not None and c_vec[i] > 0:
                q_hi = min(q_hi, float(max_budget) / c_vec[i])
            if max_volume is not None and v_vec[i] > 0:
                q_hi = min(q_hi, float(max_volume) / v_vec[i])
            if max_total_units is not None:
                q_hi = min(q_hi, float(max_total_units))
            n_max_vec[i] = max(0.0, q_hi)
            is_int_step[i] = False

    # Decision variables x = [u_0..u_{N-1}, n_0..n_{N-1}, d_pos_0..d_pos_{N-1},
    # d_neg_0..d_neg_{N-1}] where Q_i = base_i * u_i + step_i * n_i, and
    # Q_i - q_cont_i = d_pos_i - d_neg_i.
    # Minimizes weighted deviation from Stage-1 KKT target `q_cont_i` while rewarding valid order
    # fulfillment on high marginal-stockout-value SKUs.
    n_vars = 4 * n_skus
    obj = np.zeros(n_vars, dtype=float)
    integrality = np.zeros(n_vars, dtype=int)
    lb = np.zeros(n_vars, dtype=float)
    ub = np.zeros(n_vars, dtype=float)

    for i in range(n_skus):
        # Priority weight = marginal stockout penalty per unit
        priority_w = float(p_eff_vec[i] + s_vec[i]) / max(float(tot_std_vec[i]), 1.0)
        priority_w = float(np.clip(priority_w, 0.1, 1e4))

        # u_i in {0, 1}
        integrality[i] = 1
        lb[i] = 0.0
        ub[i] = 1.0
        # If even `base_i` alone violates a global cap, force u_i = 0
        if (
            (max_budget is not None and c_vec[i] * base_vec[i] > float(max_budget) + 1e-9)
            or (max_volume is not None and v_vec[i] * base_vec[i] > float(max_volume) + 1e-9)
            or (max_total_units is not None and base_vec[i] > float(max_total_units) + 1e-9)
            or (q_cont[i] <= 1e-9 and q_unconstrained[i] <= 1e-9)
        ):
            ub[i] = 0.0

        # n_i in [0, n_max_i]
        integrality[n_skus + i] = 1 if is_int_step[i] else 0
        lb[n_skus + i] = 0.0
        ub[n_skus + i] = n_max_vec[i] if ub[i] > 0.0 else 0.0

        # d_pos_i >= 0 (over-ordering relative to q_cont_i)
        lb[2 * n_skus + i] = 0.0
        ub[2 * n_skus + i] = np.inf
        obj[2 * n_skus + i] = priority_w * 1.05 + h_vec[i] * 0.01

        # d_neg_i >= 0 (under-ordering relative to q_cont_i — penalized more heavily than
        # over-ordering when budget allows, proportional to marginal stockout priority)
        lb[3 * n_skus + i] = 0.0
        ub[3 * n_skus + i] = np.inf
        obj[3 * n_skus + i] = priority_w * 2.50 + s_vec[i] * 0.05

    rows_A: list[np.ndarray] = []
    rows_lb: list[float] = []
    rows_ub: list[float] = []

    # 1. Linking constraint: n_i - n_max_i * u_i <= 0
    for i in range(n_skus):
        row = np.zeros(n_vars, dtype=float)
        row[i] = -max(n_max_vec[i], 0.0)
        row[n_skus + i] = 1.0
        rows_A.append(row)
        rows_lb.append(-np.inf)
        rows_ub.append(0.0)

    # 2. Target deviation identity: base_i * u_i + step_i * n_i - d_pos_i + d_neg_i == q_cont_i
    for i in range(n_skus):
        row = np.zeros(n_vars, dtype=float)
        row[i] = base_vec[i]
        row[n_skus + i] = step_vec[i]
        row[2 * n_skus + i] = -1.0
        row[3 * n_skus + i] = 1.0
        rows_A.append(row)
        rows_lb.append(float(q_cont[i]))
        rows_ub.append(float(q_cont[i]))

    # 3. Working-capital budget constraint: sum_i c_i * (base_i * u_i + step_i * n_i) <= max_budget
    if max_budget is not None:
        row_b = np.zeros(n_vars, dtype=float)
        for i in range(n_skus):
            row_b[i] = c_vec[i] * base_vec[i]
            row_b[n_skus + i] = c_vec[i] * step_vec[i]
        rows_A.append(row_b)
        rows_lb.append(-np.inf)
        rows_ub.append(float(max_budget))

    # 4. Warehouse volume constraint: sum_i v_i * (base_i * u_i + step_i * n_i) <= max_volume
    if max_volume is not None:
        row_v = np.zeros(n_vars, dtype=float)
        for i in range(n_skus):
            row_v[i] = v_vec[i] * base_vec[i]
            row_v[n_skus + i] = v_vec[i] * step_vec[i]
        rows_A.append(row_v)
        rows_lb.append(-np.inf)
        rows_ub.append(float(max_volume))

    # 5. Total units constraint: sum_i (base_i * u_i + step_i * n_i) <= max_total_units
    if max_total_units is not None:
        row_u = np.zeros(n_vars, dtype=float)
        for i in range(n_skus):
            row_u[i] = base_vec[i]
            row_u[n_skus + i] = step_vec[i]
        rows_A.append(row_u)
        rows_lb.append(-np.inf)
        rows_ub.append(float(max_total_units))

    A_mat = csc_matrix(np.vstack(rows_A))
    constraints = LinearConstraint(
        A_mat, np.asarray(rows_lb, dtype=float), np.asarray(rows_ub, dtype=float)
    )
    bounds = Bounds(lb, ub)

    res_milp = milp(c=obj, integrality=integrality, bounds=bounds, constraints=constraints)
    if res_milp.success and res_milp.x is not None:
        x_sol = np.asarray(res_milp.x, dtype=float)
        u_sol = np.round(x_sol[:n_skus])
        n_sol = x_sol[n_skus : 2 * n_skus]
        for i in range(n_skus):
            if is_int_step[i]:
                n_sol[i] = round(float(n_sol[i]))
        q_out = base_vec * u_sol + step_vec * n_sol
        q_out = np.where(u_sol > 0.5, q_out, 0.0)
        return np.maximum(0.0, q_out)

    # Greedy fallback if MILP solver ever reports non-convergence
    q_fallback = np.zeros(n_skus, dtype=float)
    order_idx = np.argsort(-p_eff_vec / np.maximum(c_vec, 1e-6))
    rem_b = float(max_budget) if max_budget is not None else np.inf
    rem_v = float(max_volume) if max_volume is not None else np.inf
    rem_u = float(max_total_units) if max_total_units is not None else np.inf
    for i in order_idx:
        if q_cont[i] <= 1e-9:
            continue
        q_cand = float(q_cont[i])
        if moq_vec[i] > 0.0:
            q_cand = max(q_cand, float(moq_vec[i]))
        if mult_vec[i] > 0.0:
            q_cand = math.floor(q_cand / float(mult_vec[i]) + 1e-9) * float(mult_vec[i])
            if moq_vec[i] > 0.0 and q_cand < float(moq_vec[i]):
                q_cand = math.ceil(float(moq_vec[i]) / float(mult_vec[i]) - 1e-12) * float(
                    mult_vec[i]
                )
        if (
            c_vec[i] * q_cand <= rem_b + 1e-9
            and v_vec[i] * q_cand <= rem_v + 1e-9
            and q_cand <= rem_u + 1e-9
        ):
            q_fallback[i] = q_cand
            rem_b -= c_vec[i] * q_cand
            rem_v -= v_vec[i] * q_cand
            rem_u -= q_cand
    return q_fallback


expected_shortage_for_sku = _expected_shortage_for_sku
solve_discrete_lot_sizing_milp = _solve_discrete_lot_sizing_milp
