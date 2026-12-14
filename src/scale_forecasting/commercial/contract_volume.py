"""Vendor contract volume & tiered rebate sparse MILP optimizer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, milp

from .contracts import (
    CONTRACT_VOLUME_COLUMNS,
    CONTRACT_VOLUME_SUMMARY_COLUMNS,
    ContractVolumeOptimizationResult,
)
from .elasticity_priors import (
    build_hierarchy_rollup_df as _build_hierarchy_rollup_df,
)
from .elasticity_priors import (
    demand_at_discount as _demand_at_discount,
)
from .elasticity_priors import (
    estimate_cvar_downside_fraction as _estimate_cvar_downside_fraction,
)
from .elasticity_priors import (
    prepare_forecast_frame as _prepare_forecast_frame,
)
from .elasticity_priors import (
    resolve_price_elasticities_and_similarity as _resolve_price_elasticities_and_similarity,
)
from .elasticity_priors import (
    resolve_sku_param as _resolve_sku_param,
)


def optimize_contract_volume(
    predictions_df: pd.DataFrame,
    *,
    history_df: pd.DataFrame | None = None,
    oof_df: pd.DataFrame | None = None,
    trajectories_df: pd.DataFrame | None = None,
    contract_tiers: Sequence[tuple[float, float]] | Mapping[float, float] | None = None,
    min_contract_volume: float | None = None,
    shortfall_penalty_per_unit: float = 5.0,
    discount_ladder: Sequence[float] = (0.0, 0.05, 0.10, 0.15, 0.25),
    max_discount_pct: float | None = None,
    base_price: float | Mapping[str, float] | str = 20.0,
    unit_cost: float | Mapping[str, float] | str = 8.0,
    initial_inventory: float | Mapping[str, float] | None = None,
    price_elasticity: float | Mapping[str, float] | None = None,
    price_col: str | None = None,
    covariate_cols: Sequence[str] | None = None,
    elasticity_df: pd.DataFrame | None = None,
    use_digital_twin_elasticity: bool = True,
    default_elasticity: float = -1.8,
    risk_aversion_lambda: float = 0.0,
    cvar_alpha: float = 0.95,
    similarity_df: pd.DataFrame | None = None,
    similarity_method: str = "hybrid",
    model_type: str | None = None,
    reconciliation_method: str | None = None,
    prefer_reconciled: bool = True,
    hierarchy_cols: Sequence[str] | str | None = "auto",
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    horizon: int = 14,
    freq: str = "D",
) -> ContractVolumeOptimizationResult:
    """Solve multi-SKU vendor contract volume, tiered rebate, and Take-or-Pay commitment MILP.

    Allocates promotional discounts across a portfolio of SKUs (or energy Take-or-Pay / Cloud
    FinOps commitment lines) to maximize total gross profit plus unlocked all-units vendor rebates
    $R_m$ minus Take-or-Pay volume shortfall penalties and Copula $\\text{CVaR}_{\\alpha}$ tail
    shortfall risk.
    """
    fc_df, eff_hist = _prepare_forecast_frame(
        predictions_df,
        history_df=history_df,
        oof_df=oof_df,
        model_type=model_type,
        reconciliation_method=reconciliation_method,
        prefer_reconciled=prefer_reconciled,
        ts_id_col=ts_id_col,
        date_col=date_col,
        target_col=target_col,
        horizon=horizon,
        freq=freq,
    )
    if fc_df.empty:
        return ContractVolumeOptimizationResult(
            schedule_df=pd.DataFrame(columns=CONTRACT_VOLUME_COLUMNS),
            summary_df=pd.DataFrame(columns=CONTRACT_VOLUME_SUMMARY_COLUMNS),
            status="empty",
            is_feasible=True,
            baseline_portfolio_units=0.0,
            optimal_portfolio_units=0.0,
            target_contract_units=0.0,
            achieved_tier_units=0.0,
            rebate_earned=0.0,
            shortfall_units=0.0,
            shortfall_penalty=0.0,
            cvar_shortfall_units=0.0,
            baseline_net_value=0.0,
            optimal_net_value=0.0,
            net_value_lift=0.0,
        )

    ladder = sorted({float(np.clip(d, 0.0, 0.90)) for d in discount_ladder})
    if max_discount_pct is not None:
        ladder = [d for d in ladder if d <= float(max_discount_pct) + 1e-9]
    if not ladder or ladder[0] > 0.0:
        ladder = [0.0, *ladder]
    n_rungs = len(ladder)

    ts_ids = list(dict.fromkeys(fc_df["ts_id"].astype(str)))
    ref_df = eff_hist if (eff_hist is not None and not eff_hist.empty) else fc_df
    price_map = _resolve_sku_param(base_price, ts_ids, 20.0, df=ref_df, ts_id_col="ts_id")
    cost_map = _resolve_sku_param(unit_cost, ts_ids, 8.0, df=ref_df, ts_id_col="ts_id")
    inv_map = (
        None
        if initial_inventory is None
        else _resolve_sku_param(initial_inventory, ts_ids, 1e9, df=ref_df, ts_id_col="ts_id")
    )

    elast_map, source_map, _ = _resolve_price_elasticities_and_similarity(
        ts_ids,
        history_df=eff_hist,
        price_elasticity=price_elasticity,
        price_col=price_col,
        covariate_cols=covariate_cols,
        elasticity_df=elasticity_df,
        use_digital_twin_elasticity=use_digital_twin_elasticity,
        default_elasticity=default_elasticity,
        similarity_df=similarity_df,
        similarity_method=similarity_method,
        ts_id_col=ts_id_col,
        date_col=date_col,
        target_col=target_col,
    )

    sku_groups: dict[str, pd.DataFrame] = {}
    d_hat: dict[str, np.ndarray] = {}
    base_portfolio_units = 0.0
    max_portfolio_units = 0.0

    grouped_fc = {
        str(k): g.sort_values("ds").reset_index(drop=True)
        for k, g in fc_df.groupby("ts_id", sort=False)
    }
    for ts in ts_ids:
        grp = grouped_fc[ts]
        sku_groups[ts] = grp
        h_i = len(grp)
        mat = np.zeros((h_i, n_rungs), dtype=float)
        for t_idx in range(h_i):
            base_u = float(grp["yhat"].iloc[t_idx])
            for k_idx, disc in enumerate(ladder):
                mat[t_idx, k_idx] = _demand_at_discount(base_u, disc, elast_map[ts])
        # Keep d_hat unscaled and enforce per-SKU inventory caps via explicit sales variables
        # so 0% baseline demand is never shrunk by max-discount demand ratios (P0-70).
        d_hat[ts] = mat
        raw_base_sum = float(mat[:, 0].sum())
        raw_max_sum = float(mat[:, -1].sum())
        if inv_map is not None:
            base_portfolio_units += min(inv_map[ts], raw_base_sum)
            max_portfolio_units += min(inv_map[ts], raw_max_sum)
        else:
            base_portfolio_units += raw_base_sum
            max_portfolio_units += raw_max_sum

    # Normalize contract_tiers into sorted list of (target_units, rebate_usd).
    tiers: list[tuple[float, float]] = []
    if contract_tiers is not None:
        raw_items = (
            list(contract_tiers.items())
            if isinstance(contract_tiers, Mapping)
            else list(contract_tiers)
        )
        for q_t, reb in raw_items:
            if float(q_t) > 0.0 and float(reb) >= 0.0:
                tiers.append((float(q_t), float(reb)))
        tiers.sort(key=lambda item: item[0])
    elif min_contract_volume is None:
        # Default 2-tier vendor rebate ladder at +10% and +20% above baseline volume.
        avg_margin = float(np.mean([max(1.0, price_map[ts] - cost_map[ts]) for ts in ts_ids]))
        tiers = [
            (
                round(1.10 * base_portfolio_units, 2),
                round(0.08 * base_portfolio_units * avg_margin, 2),
            ),
            (
                round(1.22 * base_portfolio_units, 2),
                round(0.18 * base_portfolio_units * avg_margin, 2),
            ),
        ]

    n_tiers = len(tiers)
    q_min = float(min_contract_volume) if min_contract_volume is not None else 0.0
    penalty_rate = max(0.0, float(shortfall_penalty_per_unit))

    # Estimate stochastic Copula / ACI / Conformal / OOF CVaR downside buffer.
    cvar_downside_frac = _estimate_cvar_downside_fraction(
        fc_df=fc_df,
        trajectories_df=trajectories_df,
        oof_df=oof_df,
        cvar_alpha=cvar_alpha,
        risk_aversion_lambda=risk_aversion_lambda,
    )

    risk_lam = max(0.0, float(risk_aversion_lambda))
    eff_q_min = q_min * (1.0 + risk_lam * cvar_downside_frac)

    relaxation_hint: str | None = None
    is_feasible = True
    if q_min > max_portfolio_units + 1e-6:
        is_feasible = False
        relaxation_hint = (
            f"min_contract_volume={q_min:.2f} exceeds maximum achievable portfolio demand "
            f"{max_portfolio_units:.2f} at max discount {ladder[-1]:.0%}; minimum unavoidable "
            f"shortfall is {q_min - max_portfolio_units:.2f} units."
        )

    # Build MILP variables:
    # - binary z_{ts, t, k} in {0, 1} for discount selection
    # - continuous s_{ts, t, k} in [0, d_hat[ts][t, k]] for inventory-capped sales (if inv_map)
    # - binary u_m in {0, 1} for contract tier m achievement
    # - continuous shortfall xi >= 0 for Take-or-Pay commitment
    use_inv_sales = inv_map is not None
    idx_z: dict[tuple[str, int, int], int] = {}
    idx_s: dict[tuple[str, int, int], int] = {}
    var_count = 0
    for ts in ts_ids:
        for t_idx in range(len(sku_groups[ts])):
            for k_idx in range(n_rungs):
                idx_z[(ts, t_idx, k_idx)] = var_count
                var_count += 1
                if use_inv_sales:
                    idx_s[(ts, t_idx, k_idx)] = var_count
                    var_count += 1
    idx_u: list[int] = []
    for _ in range(n_tiers):
        idx_u.append(var_count)
        var_count += 1
    idx_xi = var_count
    var_count += 1

    c_obj = np.zeros(var_count, dtype=float)
    integrality = np.zeros(var_count, dtype=float)
    lb_vec = np.zeros(var_count, dtype=float)
    ub_vec = np.ones(var_count, dtype=float)

    for ts in ts_ids:
        p0 = price_map[ts]
        c_i = cost_map[ts]
        for t_idx in range(len(sku_groups[ts])):
            for k_idx, disc in enumerate(ladder):
                col = idx_z[(ts, t_idx, k_idx)]
                integrality[col] = 1.0
                dem_tk = float(d_hat[ts][t_idx, k_idx])
                unit_m = p0 * (1.0 - disc) - c_i
                if use_inv_sales:
                    s_col = idx_s[(ts, t_idx, k_idx)]
                    integrality[s_col] = 0.0
                    ub_vec[s_col] = dem_tk
                    c_obj[s_col] = -unit_m
                    c_obj[col] = 1e-4 * disc
                else:
                    c_obj[col] = -(unit_m * dem_tk) + 1e-4 * disc

    for m_idx, (_, reb_val) in enumerate(tiers):
        u_col = idx_u[m_idx]
        integrality[u_col] = 1.0
        c_obj[u_col] = -float(reb_val)

    integrality[idx_xi] = 0.0
    ub_vec[idx_xi] = max(eff_q_min, max_portfolio_units, 1.0) * 2.0
    c_obj[idx_xi] = penalty_rate

    from ..prescriptive_frames import SparseConstraintBuilder

    builder = SparseConstraintBuilder(var_count)

    def _add_row(coeffs: dict[int, float], lower: float, upper: float) -> None:
        builder.add_row(list(coeffs.items()), lower, upper)

    # 1. One discount rung per (ts, t), plus inventory caps when initial_inventory is supplied.
    for ts in ts_ids:
        for t_idx in range(len(sku_groups[ts])):
            _add_row(
                {idx_z[(ts, t_idx, k_idx)]: 1.0 for k_idx in range(n_rungs)},
                1.0,
                1.0,
            )
            if use_inv_sales:
                for k_idx in range(n_rungs):
                    dem_tk = float(d_hat[ts][t_idx, k_idx])
                    if dem_tk > 0.0:
                        _add_row(
                            {
                                idx_s[(ts, t_idx, k_idx)]: 1.0,
                                idx_z[(ts, t_idx, k_idx)]: -dem_tk,
                            },
                            -np.inf,
                            0.0,
                        )
        if use_inv_sales and inv_map is not None:
            _add_row(
                {
                    idx_s[(ts, t_idx, k_idx)]: 1.0
                    for t_idx in range(len(sku_groups[ts]))
                    for k_idx in range(n_rungs)
                },
                -np.inf,
                float(inv_map[ts]),
            )

    def _volume_coeffs() -> dict[int, float]:
        if use_inv_sales:
            return {
                idx_s[(ts, t_idx, k_idx)]: 1.0
                for ts in ts_ids
                for t_idx in range(len(sku_groups[ts]))
                for k_idx in range(n_rungs)
            }
        return {
            idx_z[(ts, t_idx, k_idx)]: float(d_hat[ts][t_idx, k_idx])
            for ts in ts_ids
            for t_idx in range(len(sku_groups[ts]))
            for k_idx in range(n_rungs)
        }

    # 2. At most one rebate tier selected, and portfolio units >= sum_m tau_m * u_m.
    if n_tiers > 0:
        _add_row(dict.fromkeys(idx_u, 1.0), -np.inf, 1.0)
        tier_link = _volume_coeffs()
        for m_idx, (tau_m, _) in enumerate(tiers):
            tier_link[idx_u[m_idx]] = -float(tau_m)
        _add_row(tier_link, 0.0, np.inf)

    # 3. Take-or-Pay minimum volume constraint: portfolio_units + xi >= eff_q_min.
    if eff_q_min > 0.0:
        top_link = _volume_coeffs()
        top_link[idx_xi] = 1.0
        _add_row(top_link, eff_q_min, np.inf)

    constraints = builder.to_linear_constraint() if len(builder) > 0 else None
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb_vec, ub_vec),
        constraints=constraints,
    )
    sol_x = res.x if (res.success and res.x is not None) else np.zeros(var_count, dtype=float)
    solver_ok = bool(res.success and res.x is not None)

    schedule_rows: list[dict[str, Any]] = []
    sku_stats: dict[str, dict[str, Any]] = {}
    opt_portfolio_units = 0.0
    base_margin_tot = 0.0
    opt_margin_tot = 0.0

    for ts in ts_ids:
        grp = sku_groups[ts]
        p0 = price_map[ts]
        c_i = cost_map[ts]
        rem_base_inv = float(inv_map[ts]) if inv_map is not None else float("inf")
        rem_opt_inv = float(inv_map[ts]) if inv_map is not None else float("inf")
        base_u_i = 0.0
        opt_u_i = 0.0
        base_m_i = 0.0
        opt_m_i = 0.0
        discs_i: list[float] = []

        for t_idx in range(len(grp)):
            if solver_ok:
                z_vals = [float(sol_x[idx_z[(ts, t_idx, k_idx)]]) for k_idx in range(n_rungs)]
                best_k = int(np.argmax(z_vals))
            else:
                best_k = 0
            disc = float(ladder[best_k])
            discs_i.append(disc)
            opt_p = p0 * (1.0 - disc)
            b_u = min(float(d_hat[ts][t_idx, 0]), rem_base_inv)
            rem_base_inv = (
                max(0.0, rem_base_inv - b_u) if np.isfinite(rem_base_inv) else rem_base_inv
            )
            o_u = min(float(d_hat[ts][t_idx, best_k]), rem_opt_inv)
            rem_opt_inv = max(0.0, rem_opt_inv - o_u) if np.isfinite(rem_opt_inv) else rem_opt_inv
            b_m = (p0 - c_i) * b_u
            o_m = (opt_p - c_i) * o_u

            base_u_i += b_u
            opt_u_i += o_u
            base_m_i += b_m
            opt_m_i += o_m
            opt_portfolio_units += o_u

            schedule_rows.append(
                {
                    "ts_id": ts,
                    "ds": grp["ds"].iloc[t_idx],
                    "horizon_step": t_idx + 1,
                    "baseline_price": float(p0),
                    "optimal_discount_pct": float(disc),
                    "optimal_price": float(opt_p),
                    "baseline_units": float(b_u),
                    "expected_units": float(o_u),
                    "incremental_units": float(o_u - b_u),
                    "cumulative_portfolio_units": float(opt_portfolio_units),
                    "unit_cost": float(c_i),
                    "baseline_margin": float(b_m),
                    "optimal_margin": float(o_m),
                }
            )

        base_margin_tot += base_m_i
        opt_margin_tot += opt_m_i
        sku_stats[ts] = {
            "baseline_units": base_u_i,
            "optimal_units": opt_u_i,
            "mean_discount_pct": float(np.mean(discs_i)) if discs_i else 0.0,
            "max_discount_pct": float(np.max(discs_i)) if discs_i else 0.0,
            "baseline_margin": base_m_i,
            "optimal_margin": opt_m_i,
        }

    # Evaluate earned rebate & shortfall on both baseline and optimal volume.
    base_rebate = 0.0
    achieved_tier_u = 0.0
    opt_rebate = 0.0
    for tau_m, reb_m in tiers:
        if base_portfolio_units + 1e-6 >= tau_m:
            base_rebate = max(base_rebate, reb_m)
        if opt_portfolio_units + 1e-6 >= tau_m and reb_m >= opt_rebate:
            opt_rebate = reb_m
            achieved_tier_u = tau_m

    base_shortfall = max(0.0, q_min - base_portfolio_units)
    opt_shortfall = max(0.0, q_min - opt_portfolio_units)
    base_penalty = base_shortfall * penalty_rate
    opt_penalty = opt_shortfall * penalty_rate
    cvar_shortfall = max(0.0, q_min - opt_portfolio_units * (1.0 - cvar_downside_frac))

    base_net_val = base_margin_tot + base_rebate - base_penalty
    opt_net_val = opt_margin_tot + opt_rebate - opt_penalty

    summary_rows: list[dict[str, Any]] = []
    for ts in ts_ids:
        st = sku_stats[ts]
        share = (
            st["optimal_units"] / opt_portfolio_units
            if opt_portfolio_units > 0
            else 1.0 / max(len(ts_ids), 1)
        )
        reb_alloc = opt_rebate * share
        pen_alloc = opt_penalty * share
        summary_rows.append(
            {
                "ts_id": ts,
                "baseline_units": float(st["baseline_units"]),
                "optimal_units": float(st["optimal_units"]),
                "incremental_units": float(st["optimal_units"] - st["baseline_units"]),
                "mean_discount_pct": float(st["mean_discount_pct"]),
                "max_discount_pct": float(st["max_discount_pct"]),
                "baseline_margin": float(st["baseline_margin"]),
                "optimal_margin": float(st["optimal_margin"]),
                "rebate_allocated": float(reb_alloc),
                "shortfall_penalty_allocated": float(pen_alloc),
                "net_contract_value": float(st["optimal_margin"] + reb_alloc - pen_alloc),
                "price_elasticity": float(elast_map[ts]),
                "elasticity_source": source_map[ts],
            }
        )

    target_u = max([q_min, *[t[0] for t in tiers]], default=0.0)
    status_str = "infeasible" if not is_feasible else ("optimal" if solver_ok else "feasible")
    summary_df_out = pd.DataFrame(summary_rows, columns=CONTRACT_VOLUME_SUMMARY_COLUMNS)
    rollup_df = _build_hierarchy_rollup_df(
        summary_df_out,
        source_df=ref_df,
        hierarchy_cols=hierarchy_cols,
        ts_id_col="ts_id",
    )

    return ContractVolumeOptimizationResult(
        schedule_df=pd.DataFrame(schedule_rows, columns=CONTRACT_VOLUME_COLUMNS),
        summary_df=summary_df_out,
        status=status_str,
        is_feasible=is_feasible,
        baseline_portfolio_units=float(base_portfolio_units),
        optimal_portfolio_units=float(opt_portfolio_units),
        target_contract_units=float(target_u),
        achieved_tier_units=float(achieved_tier_u),
        rebate_earned=float(opt_rebate),
        shortfall_units=float(opt_shortfall),
        shortfall_penalty=float(opt_penalty),
        cvar_shortfall_units=float(cvar_shortfall),
        baseline_net_value=float(base_net_val),
        optimal_net_value=float(opt_net_val),
        net_value_lift=float(opt_net_val - base_net_val),
        relaxation_hint=relaxation_hint,
        hierarchy_rollup_df=rollup_df,
    )


def optimize_contract_volume_df(
    predictions_df: pd.DataFrame,
    *,
    summary: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    """Convenience wrapper around :func:`optimize_contract_volume` returning a tidy DataFrame.

    Returns ``result.summary_df`` when ``summary=True`` and ``result.schedule_df`` otherwise, with
    the full :class:`ContractVolumeOptimizationResult` attached to ``df.attrs["contract_result"]``.
    """
    res = optimize_contract_volume(predictions_df, **kwargs)
    out = res.summary_df.copy() if summary else res.schedule_df.copy()
    out.attrs["contract_result"] = res
    out.attrs["status"] = res.status
    out.attrs["is_feasible"] = res.is_feasible
    out.attrs["relaxation_hint"] = res.relaxation_hint
    out.attrs["hierarchy_rollup_df"] = res.hierarchy_rollup_df
    return out
