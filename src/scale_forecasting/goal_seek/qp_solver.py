"""Bounded simplex projection and constrained Mahalanobis QP solver."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from ..errors import GoalSeekInfeasibleError, get_logger
from .contracts import FEAS_TOL as _FEAS_TOL
from .contracts import VAR_FLOOR as _VAR_FLOOR

_log = get_logger(__name__)


def _solve_bounded_simplex_projection(
    b_unconstrained: np.ndarray,
    weights_diag: np.ndarray,
    a_row: np.ndarray,
    target_val: float,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Exact water-filling projection for `a^T b = target` under `lo <= b <= hi`."""
    x = np.clip(b_unconstrained.copy(), lo, hi)
    w = np.maximum(weights_diag, _VAR_FLOOR)
    a = np.asarray(a_row, dtype=float)
    active = np.abs(a) > 1e-12
    if not np.any(active):
        return x

    for _ in range(100):
        curr = float(a @ x)
        residual = target_val - curr
        if abs(residual) <= 1e-11 * max(1.0, abs(target_val)):
            break
        if residual > 0:
            free = active & (((a > 0) & (x < hi - 1e-12)) | ((a < 0) & (x > lo + 1e-12)))
        else:
            free = active & (((a > 0) & (x > lo + 1e-12)) | ((a < 0) & (x < hi - 1e-12)))
        if not np.any(free):
            break
        denom = float(np.sum((a[free] ** 2) * w[free]))
        if denom <= 1e-18:
            break
        lam = residual / denom
        x_new = x.copy()
        x_new[free] = np.clip(x[free] + lam * w[free] * a[free], lo[free], hi[free])
        x = x_new
    return x


def _solve_constrained_qp(
    b_hat_flat: np.ndarray,
    w_blocks: list[np.ndarray],
    a_eq: np.ndarray,
    c_eq: np.ndarray,
    lo_flat: np.ndarray,
    hi_flat: np.ndarray,
    *,
    smoothness_weight: float = 0.0,
) -> np.ndarray:
    """Solve `min_b 0.5 (b - b_hat)^T W^{-1} (b - b_hat)` s.t. `A_eq b = c_eq`, `lo <= b <= hi`."""
    n_total = len(b_hat_flat)
    n_b = w_blocks[0].shape[0]
    h_steps = len(w_blocks)
    smooth_w = float(smoothness_weight)
    use_smooth = smooth_w > 0.0 and h_steps >= 2

    # Pre-check per-variable box bounds.
    bad_box = np.flatnonzero(lo_flat > hi_flat + 1e-7)
    if len(bad_box) > 0:
        idx0 = int(bad_box[0])
        raise GoalSeekInfeasibleError(
            f"Infeasible goal-seek bounds at flat index {idx0}: "
            f"lower_bound ({lo_flat[idx0]:.4f}) > upper_bound ({hi_flat[idx0]:.4f})"
        )

    # Pre-check each equality constraint against box bounds [lo_flat, hi_flat].
    n_eq = a_eq.shape[0]
    for r in range(n_eq):
        row = a_eq[r]
        target_r = float(c_eq[r])
        pos = row > 0
        neg = row < 0
        min_possible = float(np.sum(row[pos] * lo_flat[pos]) + np.sum(row[neg] * hi_flat[neg]))
        max_possible = float(np.sum(row[pos] * hi_flat[pos]) + np.sum(row[neg] * lo_flat[neg]))
        tol = _FEAS_TOL * max(1.0, abs(target_r))
        if target_r < min_possible - tol or target_r > max_possible + tol:
            raise GoalSeekInfeasibleError(
                f"Target {target_r:.4f} is mathematically infeasible under box bounds and locked "
                f"nodes; feasible range is [{min_possible:.4f}, {max_possible:.4f}]."
            )

    # Pairwise subset/difference feasibility check (e.g., locked child nodes under a parent target).
    if n_eq >= 2:
        for r1 in range(n_eq):
            for r2 in range(n_eq):
                if r1 == r2:
                    continue
                diff_row = a_eq[r1] - a_eq[r2]
                if np.all(diff_row >= -1e-12) and np.any(diff_row > 1e-12):
                    pos_d = diff_row > 1e-12
                    diff_target = float(c_eq[r1] - c_eq[r2])
                    min_d = float(np.sum(diff_row[pos_d] * lo_flat[pos_d]))
                    max_d = float(np.sum(diff_row[pos_d] * hi_flat[pos_d]))
                    tol = _FEAS_TOL * max(1.0, abs(diff_target))
                    if diff_target < min_d - tol or diff_target > max_d + tol:
                        raise GoalSeekInfeasibleError(
                            f"Conflicting equality / locked-node constraints: residual target "
                            f"{diff_target:.4f} lies outside unlocked feasible range "
                            f"[{min_d:.4f}, {max_d:.4f}]."
                        )
                elif np.all(np.abs(diff_row) <= 1e-12) and abs(
                    float(c_eq[r1] - c_eq[r2])
                ) > _FEAS_TOL * max(1.0, abs(float(c_eq[r1]))):
                    raise GoalSeekInfeasibleError(
                        f"Contradictory equality constraints on identical node set: "
                        f"{c_eq[r1]:.4f} != {c_eq[r2]:.4f}."
                    )

    # Build block-diagonal W and W_inv across the H horizon steps.
    w_inv_blocks: list[np.ndarray] = []
    w_diag_flat = np.empty(n_total, dtype=float)
    for t_idx, w_t in enumerate(w_blocks):
        reg = 1e-8 * max(float(np.trace(w_t)) / max(1, n_b), 1.0)
        w_reg = w_t + reg * np.eye(n_b, dtype=float)
        w_inv_blocks.append(np.linalg.inv(w_reg))
        w_diag_flat[t_idx * n_b : (t_idx + 1) * n_b] = np.maximum(np.diag(w_reg), _VAR_FLOOR)

    # Fast closed-form KKT + water-filling path when there is a single linear equality constraint
    # and diagonal W (or as an exact warm-start for SLSQP).
    def _apply_w(vec: np.ndarray) -> np.ndarray:
        out = np.empty_like(vec)
        for t_idx, w_t in enumerate(w_blocks):
            sl = slice(t_idx * n_b, (t_idx + 1) * n_b)
            out[sl] = w_t @ vec[sl]
        return out

    def _apply_winv(vec: np.ndarray) -> np.ndarray:
        out = np.empty_like(vec)
        for t_idx, winv_t in enumerate(w_inv_blocks):
            sl = slice(t_idx * n_b, (t_idx + 1) * n_b)
            out[sl] = winv_t @ vec[sl]
        return out

    # Solve Q_FF v = rhs_F blockwise across horizon steps (Q = block_diag(W_0^-1, ..., W_{H-1}^-1)).
    def _solve_q_ff(free_vec: np.ndarray, rhs_free: np.ndarray) -> np.ndarray:
        out_free = np.empty_like(rhs_free)
        pos = 0
        for t_idx, q_t in enumerate(w_inv_blocks):
            f_t = free_vec[t_idx * n_b : (t_idx + 1) * n_b]
            k_t = int(np.sum(f_t))
            if k_t == 0:
                continue
            q_ff = q_t[np.ix_(f_t, f_t)]
            rhs_t = rhs_free[pos : pos + k_t]
            try:
                out_free[pos : pos + k_t] = np.linalg.solve(q_ff, rhs_t)
            except np.linalg.LinAlgError:
                out_free[pos : pos + k_t] = np.linalg.lstsq(q_ff, rhs_t, rcond=None)[0]
            pos += k_t
        return out_free

    def _schur_kkt_free_step(
        active_free: np.ndarray,
        x_locked_full: np.ndarray,
    ) -> np.ndarray | None:
        """Solve exact equality-constrained QP on ``active_free`` with Schur-complement shift.

        Minimizes ``0.5 * (x - b_hat)^T Q (x - b_hat)`` s.t. ``A_F x_F = c - A_L x_L``:
        ``x_F = b_hat_F - Q_FF^{-1} Q_FL (x_L - b_hat_L) + Q_FF^{-1} A_F^T lam`` (P0-75).
        """
        locked_now = ~active_free
        c_rem = c_eq - a_eq[:, locked_now] @ x_locked_full[locked_now]
        # Compute Q_FL (x_L - b_hat_L) blockwise.
        delta_locked = np.zeros(n_total, dtype=float)
        delta_locked[locked_now] = x_locked_full[locked_now] - b_hat_flat[locked_now]
        q_fl_delta = _apply_winv(delta_locked)[active_free]
        x_f0 = b_hat_flat[active_free] - _solve_q_ff(active_free, q_fl_delta)
        a_f = a_eq[:, active_free]
        qinv_af_t = np.column_stack([_solve_q_ff(active_free, a_f[r]) for r in range(n_eq)])
        gram = a_f @ qinv_af_t
        g_scale = max(float(np.trace(gram)) / max(1, n_eq), 1e-30)
        res_rhs = c_rem - a_f @ x_f0
        try:
            lam_vec = np.linalg.lstsq(gram + 1e-12 * g_scale * np.eye(n_eq), res_rhs, rcond=None)[0]
        except np.linalg.LinAlgError:
            return None
        x_cand = x_locked_full.copy()
        x_cand[active_free] = x_f0 + qinv_af_t @ lam_vec
        return x_cand

    # Compute unconstrained KKT solution on free variables (including Schur-complement shift).
    free_mask = (hi_flat - lo_flat) > 1e-11
    x0 = np.clip(b_hat_flat.copy(), lo_flat, hi_flat)
    if np.any(free_mask) and n_eq > 0:
        x_kkt_opt = _schur_kkt_free_step(free_mask, x0)
        x_kkt = x_kkt_opt if x_kkt_opt is not None else x0.copy()
    else:
        x_kkt = x0.copy()

    if (
        not use_smooth
        and n_eq > 0
        and np.all(x_kkt >= lo_flat - 1e-9)
        and np.all(x_kkt <= hi_flat + 1e-9)
        and float(np.max(np.abs(a_eq @ x_kkt - c_eq)))
        <= 1e-9 * max(1.0, float(np.max(np.abs(c_eq))))
    ):
        return np.clip(x_kkt, lo_flat, hi_flat)

    # Iterative active-set covariance-weighted KKT projection with exact Schur-complement shifts.
    x_act = np.clip(x_kkt.copy(), lo_flat, hi_flat)
    act_free = free_mask.copy()
    for _ in range(12):
        if not np.any(act_free) or n_eq == 0:
            break
        x_cand = _schur_kkt_free_step(act_free, x_act)
        if x_cand is None:
            break
        viol_lo = act_free & (x_cand < lo_flat - 1e-9)
        viol_hi = act_free & (x_cand > hi_flat + 1e-9)
        if not np.any(viol_lo) and not np.any(viol_hi):
            x_act = np.clip(x_cand, lo_flat, hi_flat)
            break
        x_act[viol_lo] = lo_flat[viol_lo]
        x_act[viol_hi] = hi_flat[viol_hi]
        act_free[viol_lo | viol_hi] = False

    if (
        not use_smooth
        and n_eq > 0
        and np.all(x_act >= lo_flat - 1e-9)
        and np.all(x_act <= hi_flat + 1e-9)
        and float(np.max(np.abs(a_eq @ x_act - c_eq)))
        <= 1e-9 * max(1.0, float(np.max(np.abs(c_eq))))
    ):
        return x_act

    if n_eq == 1:
        x_init = _solve_bounded_simplex_projection(
            x_kkt, w_diag_flat, a_eq[0], float(c_eq[0]), lo_flat, hi_flat
        )
    else:
        x_init = np.clip(x_kkt, lo_flat, hi_flat)
        for _ in range(25):
            for r in range(n_eq):
                x_init = _solve_bounded_simplex_projection(
                    x_init, w_diag_flat, a_eq[r], float(c_eq[r]), lo_flat, hi_flat
                )

    # Check if x_init already satisfies all equality and box constraints to machine precision
    # when W is diagonal and smoothness regularization is not active.
    is_all_diag = all(np.allclose(w_t, np.diag(np.diag(w_t)), atol=1e-10) for w_t in w_blocks)
    if (
        not use_smooth
        and is_all_diag
        and n_eq == 1
        and float(np.max(np.abs(a_eq @ x_init - c_eq)))
        <= 1e-9 * max(1.0, float(np.max(np.abs(c_eq))))
    ):
        return x_init

    # Solve full covariance-weighted QP via SLSQP on free variables.
    free_idx = np.flatnonzero(free_mask)
    if len(free_idx) == 0:
        err = float(np.max(np.abs(a_eq @ x_init - c_eq))) if n_eq > 0 else 0.0
        if err > _FEAS_TOL * max(1.0, float(np.max(np.abs(c_eq)) if n_eq > 0 else 1.0)):
            raise GoalSeekInfeasibleError(
                f"All nodes are locked, leaving an unresolvable discrepancy of {err:.4f} "
                "against target constraints."
            )
        return x_init

    # Reduce linear equality rows to linearly independent rows over free_idx.
    a_sub = a_eq[:, free_idx]
    c_sub = c_eq - a_eq[:, ~free_mask] @ x_init[~free_mask]
    u_svd, s_svd, vt_svd = np.linalg.svd(a_sub, full_matrices=False)
    rank = int(np.sum(s_svd > 1e-9))
    if rank < len(s_svd):
        # Check consistency in nullspace of u_svd[:, rank:].
        null_proj = u_svd[:, rank:].T @ c_sub
        if float(np.max(np.abs(null_proj))) > _FEAS_TOL * max(1.0, float(np.max(np.abs(c_sub)))):
            raise GoalSeekInfeasibleError(
                "Target and locked-node equality constraints are linearly inconsistent."
            )
        a_sub_ind = np.diag(s_svd[:rank]) @ vt_svd[:rank, :]
        c_sub_ind = u_svd[:, :rank].T @ c_sub
    else:
        a_sub_ind = a_sub
        c_sub_ind = c_sub

    scale_factor = max(1.0, float(np.mean(w_diag_flat[free_idx])))
    mean_winv_scaled = (
        float(np.mean([np.mean(np.diag(w_inv)) for w_inv in w_inv_blocks])) * scale_factor
    )
    # When the unpenalized lift (x_init - b_hat_flat) already has zero first-difference across
    # time (e.g. uniform time-invariant W without active per-step bounds), penalize temporal
    # roughness of the allocated trajectory b_{i,t} - b_{i,t-1} as well as lift roughness.
    init_lift_mat = (x_init - b_hat_flat).reshape(h_steps, n_b)
    penalize_level = use_smooth and float(np.max(np.abs(np.diff(init_lift_mat, axis=0)))) <= 1e-7
    ref_flat = np.zeros_like(b_hat_flat) if penalize_level else b_hat_flat

    def _obj(z_free: np.ndarray) -> float:
        full_vec = x_init.copy()
        full_vec[free_idx] = z_free
        diff = full_vec - b_hat_flat
        winv_diff = _apply_winv(diff)
        val = 0.5 * float(diff @ winv_diff) * scale_factor
        if use_smooth:
            s_diff = (full_vec - ref_flat).reshape(h_steps, n_b)
            d_step = s_diff[1:, :] - s_diff[:-1, :]
            val += 0.5 * smooth_w * mean_winv_scaled * float(np.sum(d_step * d_step))
        return val

    def _jac(z_free: np.ndarray) -> np.ndarray:
        full_vec = x_init.copy()
        full_vec[free_idx] = z_free
        diff = full_vec - b_hat_flat
        winv_diff = _apply_winv(diff)
        grad = winv_diff * scale_factor
        if use_smooth:
            s_diff = (full_vec - ref_flat).reshape(h_steps, n_b)
            d_step = s_diff[1:, :] - s_diff[:-1, :]
            g_smooth = np.zeros((h_steps, n_b), dtype=float)
            g_smooth[:-1, :] -= d_step
            g_smooth[1:, :] += d_step
            grad = grad + (smooth_w * mean_winv_scaled) * g_smooth.reshape(-1)
        return grad[free_idx]

    bounds_list = [
        (
            float(lo_flat[i]) if np.isfinite(lo_flat[i]) else None,
            float(hi_flat[i]) if np.isfinite(hi_flat[i]) else None,
        )
        for i in free_idx
    ]
    constraints = {
        "type": "eq",
        "fun": lambda z: a_sub_ind @ z - c_sub_ind,
        "jac": lambda _z: a_sub_ind,
    }
    res = minimize(
        _obj,
        x_init[free_idx],
        method="SLSQP",
        jac=_jac,
        bounds=bounds_list,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 250 if len(free_idx) > 80 else 500},
    )

    x_sol = x_init.copy()
    if res.x is not None and np.all(np.isfinite(res.x)):
        x_sol[free_idx] = np.clip(res.x, lo_flat[free_idx], hi_flat[free_idx])

    # Only run diagonal water-filling polish if SLSQP left an equality residual above tolerance
    # (never overwrite an exact converged non-diagonal covariance QP optimum — P0-75).
    max_scale = max(1.0, float(np.max(np.abs(c_eq))) if n_eq > 0 else 1.0)
    pre_polish_err = float(np.max(np.abs(a_eq @ x_sol - c_eq))) if n_eq > 0 else 0.0
    if not res.success or pre_polish_err > 1e-8 * max_scale:
        for _ in range(40):
            for r in range(n_eq):
                x_sol = _solve_bounded_simplex_projection(
                    x_sol, w_diag_flat, a_eq[r], float(c_eq[r]), lo_flat, hi_flat
                )

    max_eq_err = float(np.max(np.abs(a_eq @ x_sol - c_eq))) if n_eq > 0 else 0.0
    if max_eq_err > 1e-4 * max_scale:
        raise GoalSeekInfeasibleError(
            f"Goal-seek QP could not satisfy equality constraints within bounds "
            f"(max discrepancy {max_eq_err:.4f}); check locked_nodes and "
            "[lower_bounds, upper_bounds]."
        )
    return x_sol


solve_bounded_simplex_projection = _solve_bounded_simplex_projection
solve_constrained_qp = _solve_constrained_qp
