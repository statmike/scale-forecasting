"""Lifecycle markdown & perishable clearance sparse MILP optimizer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, milp

from .contracts import (
    CLEARANCE_SCHEDULE_COLUMNS,
    CLEARANCE_SUMMARY_COLUMNS,
    DEFAULT_DISCOUNT_LADDER,
    ClearanceOptimizationResult,
)
from .elasticity_priors import (
    build_hierarchy_rollup_df as _build_hierarchy_rollup_df,
)
from .elasticity_priors import (
    demand_at_discount as _demand_at_discount,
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


def optimize_clearance(
    predictions_df: pd.DataFrame,
    *,
    history_df: pd.DataFrame | None = None,
    oof_df: pd.DataFrame | None = None,
    initial_inventory: float | Mapping[str, float] | str | None = None,
    expiry_step: int | Mapping[str, int] | None = None,
    shelf_life_days: int | Mapping[str, int] | None = None,
    discount_ladder: Sequence[float] = DEFAULT_DISCOUNT_LADDER,
    monotone_markdown: bool = True,
    allow_price_rebound: bool = False,
    base_price: float | Mapping[str, float] | str = 20.0,
    unit_cost: float | Mapping[str, float] | str = 8.0,
    salvage_value: float | Mapping[str, float] | str = 2.0,
    spoilage_cost: float | Mapping[str, float] | str = 0.0,
    target_sell_through_pct: float | Mapping[str, float] | None = None,
    unit_volume: float | Mapping[str, float] | str = 1.0,
    target_space_freed: float | None = None,
    reclaim_by_step: int | None = None,
    price_elasticity: float | Mapping[str, float] | None = None,
    price_col: str | None = None,
    covariate_cols: Sequence[str] | None = None,
    elasticity_df: pd.DataFrame | None = None,
    use_digital_twin_elasticity: bool = True,
    default_elasticity: float = -1.8,
    cannibalization_penalty: float = 0.15,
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
    strict_feasibility: bool = False,
) -> ClearanceOptimizationResult:
    """Solve the multi-SKU lifecycle markdown, perishable expiry, and shelf-space reclamation MILP.

    Formulates a Mixed-Integer Linear Program (`scipy.optimize.milp` / `HiGHS`) that selects a
    discount rung $d_{i,t} \\in \\text{discount\\_ladder}$ for each SKU $i$ and horizon step
    $t = 1 \\dots H$, subject to:

    - **Monotone markdown ladder:** $d_{i,t} \\le d_{i,t+1}$ when ``monotone_markdown=True`` and
      ``allow_price_rebound=False``.
    - **Finite initial inventory & expiry deadline:** Cumulative sales up to ``expiry_step``
      cannot exceed ``initial_inventory`` $I_{i,0}$, and demand after $T_{\\text{expiry},i}$ is 0.
    - **Minimum sell-through target:** Optional per-SKU ``target_sell_through_pct`` $\\in [0, 1]$.
    - **Warehouse / shelf space reclamation:** Optional portfolio capacity target
      $\\sum_i v_i \\sum_{t=1}^{T_{\\text{reclaim}}} q_{i,t} \\ge \\text{target\\_space\\_freed}$.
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
        return ClearanceOptimizationResult(
            schedule_df=pd.DataFrame(columns=CLEARANCE_SCHEDULE_COLUMNS),
            summary_df=pd.DataFrame(columns=CLEARANCE_SUMMARY_COLUMNS),
            status="empty",
            is_feasible=True,
            total_baseline_profit=0.0,
            total_optimal_profit=0.0,
            total_profit_lift=0.0,
            total_space_freed=0.0,
            target_space_freed=target_space_freed,
            overall_sell_through_pct=0.0,
        )

    ladder = sorted({float(np.clip(d, 0.0, 0.95)) for d in discount_ladder})
    if not ladder or ladder[0] > 0.0:
        ladder = [0.0, *ladder]
    n_rungs = len(ladder)

    ts_ids = list(dict.fromkeys(fc_df["ts_id"].astype(str)))
    ref_df = eff_hist if (eff_hist is not None and not eff_hist.empty) else fc_df
    price_map = _resolve_sku_param(base_price, ts_ids, 20.0, df=ref_df, ts_id_col="ts_id")
    cost_map = _resolve_sku_param(unit_cost, ts_ids, 8.0, df=ref_df, ts_id_col="ts_id")
    salvage_map = _resolve_sku_param(salvage_value, ts_ids, 2.0, df=ref_df, ts_id_col="ts_id")
    spoil_map = _resolve_sku_param(spoilage_cost, ts_ids, 0.0, df=ref_df, ts_id_col="ts_id")
    vol_map = _resolve_sku_param(unit_volume, ts_ids, 1.0, df=ref_df, ts_id_col="ts_id")

    elast_map, source_map, peer_sim_map = _resolve_price_elasticities_and_similarity(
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

    # Group forecast horizon steps per SKU in a single O(N) pass (P0-85).
    sku_groups: dict[str, pd.DataFrame] = {}
    sku_horizon: dict[str, int] = {}
    default_inv_map: dict[str, float] = {}
    grouped_fc = {
        str(k): g.sort_values("ds").reset_index(drop=True)
        for k, g in fc_df.groupby("ts_id", sort=False)
    }
    for ts in ts_ids:
        grp = grouped_fc[ts]
        sku_groups[ts] = grp
        sku_horizon[ts] = len(grp)
        base_sum = float(grp["yhat"].sum())
        default_inv_map[ts] = max(1.0, 0.85 * base_sum) if base_sum > 0 else 0.0

    inv_map = (
        {ts: default_inv_map[ts] for ts in ts_ids}
        if initial_inventory is None
        else _resolve_sku_param(initial_inventory, ts_ids, 100.0, df=ref_df, ts_id_col="ts_id")
    )
    for ts in ts_ids:
        inv_map[ts] = max(0.0, float(inv_map[ts]))

    raw_expiry = expiry_step if expiry_step is not None else shelf_life_days
    expiry_map: dict[str, int] = {}
    for ts in ts_ids:
        h_i = sku_horizon[ts]
        if raw_expiry is None:
            expiry_map[ts] = h_i
        elif isinstance(raw_expiry, Mapping):
            val = raw_expiry.get(ts, h_i)
            expiry_map[ts] = int(np.clip(int(val if val is not None else h_i), 1, h_i))
        else:
            expiry_map[ts] = int(np.clip(int(raw_expiry), 1, h_i))

    sell_through_map: dict[str, float] = {}
    if target_sell_through_pct is not None:
        raw_st = _resolve_sku_param(target_sell_through_pct, ts_ids, 0.0)
        for ts, st_val in raw_st.items():
            if st_val > 0.0:
                sell_through_map[ts] = float(np.clip(st_val, 0.0, 1.0))

    # Precompute demand table d_hat[ts][t, k] and check feasibility of sell-through & space targets.
    d_hat: dict[str, np.ndarray] = {}
    max_sellable_by_expiry: dict[str, float] = {}
    max_sellable_by_reclaim: dict[str, float] = {}

    for ts in ts_ids:
        grp = sku_groups[ts]
        h_i = sku_horizon[ts]
        exp_i = expiry_map[ts]
        rec_i = min(h_i, int(reclaim_by_step)) if reclaim_by_step is not None else h_i
        elast_i = elast_map[ts]
        mat = np.zeros((h_i, n_rungs), dtype=float)
        for t_idx in range(h_i):
            if t_idx + 1 <= exp_i:
                base_u = float(grp["yhat"].iloc[t_idx])
                for k_idx, disc in enumerate(ladder):
                    mat[t_idx, k_idx] = _demand_at_discount(base_u, disc, elast_i)
        d_hat[ts] = mat
        max_dem_exp = float(mat[:exp_i, -1].sum())
        max_dem_rec = float(mat[: min(exp_i, rec_i), -1].sum())
        max_sellable_by_expiry[ts] = min(inv_map[ts], max_dem_exp)
        max_sellable_by_reclaim[ts] = min(inv_map[ts], max_dem_rec)

    relaxation_notes: list[str] = []
    eff_sell_through_units: dict[str, float] = {}
    for ts, st_pct in sell_through_map.items():
        req_u = st_pct * inv_map[ts]
        max_u = max_sellable_by_expiry[ts]
        if req_u > max_u + 1e-6:
            max_pct = (max_u / inv_map[ts]) if inv_map[ts] > 0 else 0.0
            relaxation_notes.append(
                f"Infeasible target_sell_through_pct={st_pct:.1%} for '{ts}': maximum achievable "
                f"sell-through by expiry_step={expiry_map[ts]} at max discount "
                f"{ladder[-1]:.0%} is {max_pct:.1%} ({max_u:.2f} / {inv_map[ts]:.2f} units)."
            )
            eff_sell_through_units[ts] = max(0.0, 0.9999 * max_u)
        else:
            eff_sell_through_units[ts] = req_u

    max_possible_space = sum(max(0.0, vol_map[ts]) * max_sellable_by_reclaim[ts] for ts in ts_ids)
    eff_target_space: float | None = None
    if target_space_freed is not None and float(target_space_freed) > 0.0:
        req_space = float(target_space_freed)
        if req_space > max_possible_space + 1e-6:
            rec_label = reclaim_by_step if reclaim_by_step is not None else "horizon end"
            relaxation_notes.append(
                f"Infeasible target_space_freed={req_space:.2f}: maximum achievable space freed "
                f"by step {rec_label} at max discount {ladder[-1]:.0%} is "
                f"{max_possible_space:.2f} (capped by initial_inventory and demand elasticity). "
                f"Lower target_space_freed to <= {max_possible_space:.2f}, extend reclaim_by_step, "
                f"or add a deeper discount rung."
            )
            eff_target_space = max(0.0, 0.9999 * max_possible_space)
        else:
            eff_target_space = req_space

    if relaxation_notes and strict_feasibility:
        raise ValueError(" ".join(relaxation_notes))

    # Build MILP:
    # For each (ts, t, k), we have:
    # - binary rung choice z_{ts, t, k} in {0, 1}
    # - continuous realized sales s_{ts, t, k} in [0, d_hat[ts][t, k]]
    idx_z: dict[tuple[str, int, int], int] = {}
    idx_s: dict[tuple[str, int, int], int] = {}
    var_count = 0
    for ts in ts_ids:
        for t_idx in range(sku_horizon[ts]):
            for k_idx in range(n_rungs):
                idx_z[(ts, t_idx, k_idx)] = var_count
                var_count += 1
                idx_s[(ts, t_idx, k_idx)] = var_count
                var_count += 1

    c_obj = np.zeros(var_count, dtype=float)
    integrality = np.zeros(var_count, dtype=float)
    lb_vec = np.zeros(var_count, dtype=float)
    ub_vec = np.ones(var_count, dtype=float)

    enforce_monotone = bool(monotone_markdown) and not bool(allow_price_rebound)
    cannib_weight = max(0.0, float(cannibalization_penalty))

    for ts in ts_ids:
        p0 = price_map[ts]
        c_i = cost_map[ts]
        v_term = salvage_map[ts] - spoil_map[ts]
        base_unit_margin = max(0.0, p0 - c_i)
        sim_i = peer_sim_map[ts]
        exp_i = expiry_map[ts]
        h_i = sku_horizon[ts]
        for t_idx in range(h_i):
            fifo_bonus = 1e-4 * float(h_i - t_idx) / float(max(h_i, 1))
            for k_idx, disc in enumerate(ladder):
                z_col = idx_z[(ts, t_idx, k_idx)]
                s_col = idx_s[(ts, t_idx, k_idx)]
                integrality[z_col] = 1.0
                ub_vec[z_col] = 1.0
                dem_tk = float(d_hat[ts][t_idx, k_idx])
                ub_vec[s_col] = dem_tk

                if t_idx + 1 > exp_i:
                    # Expired steps have zero sales; lock discount to terminal rung or 0.
                    ub_vec[s_col] = 0.0
                    c_obj[z_col] = 1e-5 * disc
                    continue

                p_disc = p0 * (1.0 - disc)
                # Initial inventory COGS (inv_0 * c_i) is a sunk cost; the marginal gain of
                # clearing 1 unit at p_disc vs. leaving it unsold at terminal value v_term is
                # strictly (p_disc - v_term) (P0-68).
                net_unit_gain = p_disc - v_term
                base_u = float(sku_groups[ts]["yhat"].iloc[t_idx])
                cannib_tk = cannib_weight * sim_i * disc * base_unit_margin * base_u
                # Small markdown signaling penalty prevents redundant markdowns after stockout.
                z_penalty = cannib_tk + 1e-3 * disc * max(p0, 1.0) * max(base_u, 1.0)
                # Negate for minimization in scipy.optimize.milp:
                c_obj[s_col] = -(net_unit_gain + fifo_bonus)
                c_obj[z_col] = z_penalty

    from ..prescriptive_frames import SparseConstraintBuilder

    builder = SparseConstraintBuilder(var_count)

    def _add_constraint(coeffs: dict[int, float], lower: float, upper: float) -> None:
        builder.add_row(list(coeffs.items()), lower, upper)

    for ts in ts_ids:
        h_i = sku_horizon[ts]
        exp_i = expiry_map[ts]
        # 1. Exactly one discount rung chosen per (ts, t), and s_{ts, t, k} <= d_hat * z_{ts, t, k}.
        for t_idx in range(h_i):
            _add_constraint(
                {idx_z[(ts, t_idx, k_idx)]: 1.0 for k_idx in range(n_rungs)},
                1.0,
                1.0,
            )
            for k_idx in range(n_rungs):
                dem_tk = float(d_hat[ts][t_idx, k_idx])
                if dem_tk > 0.0:
                    _add_constraint(
                        {
                            idx_s[(ts, t_idx, k_idx)]: 1.0,
                            idx_z[(ts, t_idx, k_idx)]: -dem_tk,
                        },
                        -np.inf,
                        0.0,
                    )

        # 2. Monotone non-decreasing markdown ladder across horizon steps:
        # sum_{m >= k} z_{t, m} - sum_{m >= k} z_{t+1, m} <= 0 for all k >= 1.
        if enforce_monotone and h_i >= 2:
            for t_idx in range(h_i - 1):
                for k_idx in range(1, n_rungs):
                    coeffs: dict[int, float] = {}
                    for m_idx in range(k_idx, n_rungs):
                        coeffs[idx_z[(ts, t_idx, m_idx)]] = 1.0
                        coeffs[idx_z[(ts, t_idx + 1, m_idx)]] = -1.0
                    _add_constraint(coeffs, -np.inf, 0.0)

        # 3. Finite initial inventory cap and optional minimum sell-through target:
        inv_coeffs = {
            idx_s[(ts, t_idx, k_idx)]: 1.0 for t_idx in range(exp_i) for k_idx in range(n_rungs)
        }
        min_st_u = eff_sell_through_units.get(ts, 0.0)
        _add_constraint(inv_coeffs, min_st_u, inv_map[ts])

    # 4. Portfolio warehouse / shelf space reclamation constraint by reclaim_by_step:
    if eff_target_space is not None and eff_target_space > 0.0:
        space_coeffs: dict[int, float] = {}
        for ts in ts_ids:
            v_i = max(0.0, vol_map[ts])
            if v_i <= 0.0:
                continue
            exp_i = expiry_map[ts]
            h_i = sku_horizon[ts]
            rec_i = min(exp_i, int(reclaim_by_step)) if reclaim_by_step is not None else exp_i
            rec_i = min(rec_i, h_i)
            for t_idx in range(rec_i):
                for k_idx in range(n_rungs):
                    space_coeffs[idx_s[(ts, t_idx, k_idx)]] = v_i
        if space_coeffs:
            _add_constraint(space_coeffs, eff_target_space, np.inf)

    constraints = builder.to_linear_constraint() if len(builder) > 0 else None
    bounds = Bounds(lb_vec, ub_vec)
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
    )

    sol_x = res.x if (res.success and res.x is not None) else np.zeros(var_count, dtype=float)
    solver_ok = bool(res.success and res.x is not None)

    # Extract chosen discount rungs and roll forward exact chronological inventory depletion.
    schedule_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    total_base_profit = 0.0
    total_opt_profit = 0.0
    total_space_by_reclaim = 0.0
    total_initial_inv = 0.0
    total_opt_sold = 0.0

    for ts in ts_ids:
        grp = sku_groups[ts]
        h_i = sku_horizon[ts]
        exp_i = expiry_map[ts]
        rec_i = min(h_i, int(reclaim_by_step)) if reclaim_by_step is not None else h_i
        p0 = price_map[ts]
        c_i = cost_map[ts]
        salv_i = salvage_map[ts]
        spoil_i = spoil_map[ts]
        v_i = max(0.0, vol_map[ts])
        inv_0 = inv_map[ts]
        elast_i = elast_map[ts]
        src_i = source_map[ts]
        sim_i = peer_sim_map[ts]
        base_unit_margin = max(0.0, p0 - c_i)

        rem_base_inv = inv_0
        rem_opt_inv = inv_0
        cum_opt_units = 0.0
        cum_space_freed = 0.0
        space_freed_by_reclaim_i = 0.0
        base_sold_total = 0.0
        base_margin_total = 0.0
        opt_margin_total = 0.0
        cannib_total = 0.0
        chosen_discounts: list[float] = []
        first_md_step: int | None = None

        for t_idx in range(h_i):
            step_num = t_idx + 1
            ds_val = grp["ds"].iloc[t_idx]
            base_dem = float(grp["yhat"].iloc[t_idx])
            is_expired = step_num > exp_i

            if solver_ok:
                z_vals = [float(sol_x[idx_z[(ts, t_idx, k_idx)]]) for k_idx in range(n_rungs)]
                best_k = int(np.argmax(z_vals))
            else:
                best_k = 0
            if enforce_monotone and chosen_discounts:
                prev_d = chosen_discounts[-1]
                if ladder[best_k] < prev_d - 1e-9:
                    best_k = next(
                        (k_idx for k_idx, d in enumerate(ladder) if d >= prev_d - 1e-9),
                        n_rungs - 1,
                    )
            disc = float(ladder[best_k])
            chosen_discounts.append(disc)
            if disc > 0.0 and first_md_step is None and not is_expired:
                first_md_step = step_num

            opt_price = p0 * (1.0 - disc)
            if is_expired:
                base_u_step = 0.0
                opt_u_step = 0.0
                cannib_step = 0.0
            else:
                base_u_step = min(base_dem, rem_base_inv)
                rem_base_inv = max(0.0, rem_base_inv - base_u_step)
                dem_opt = float(d_hat[ts][t_idx, best_k])
                opt_u_step = min(dem_opt, rem_opt_inv)
                rem_opt_inv = max(0.0, rem_opt_inv - opt_u_step)
                cannib_step = (
                    cannib_weight * sim_i * disc * base_unit_margin * base_dem
                    if opt_u_step > 0.0
                    else 0.0
                )

            cum_opt_units += opt_u_step
            space_step = v_i * opt_u_step
            cum_space_freed += space_step
            if step_num <= rec_i:
                space_freed_by_reclaim_i += space_step

            base_rev = p0 * base_u_step
            opt_rev = opt_price * opt_u_step
            base_m = (p0 - c_i) * base_u_step
            opt_m = (opt_price - c_i) * opt_u_step
            net_contrib = opt_m - cannib_step

            base_sold_total += base_u_step
            base_margin_total += base_m
            opt_margin_total += opt_m
            cannib_total += cannib_step

            schedule_rows.append(
                {
                    "ts_id": ts,
                    "ds": ds_val,
                    "horizon_step": step_num,
                    "baseline_price": float(p0),
                    "optimal_discount_pct": float(disc),
                    "optimal_price": float(opt_price),
                    "baseline_units": float(base_u_step),
                    "expected_units": float(opt_u_step),
                    "incremental_units": float(opt_u_step - base_u_step),
                    "cumulative_units": float(cum_opt_units),
                    "remaining_inventory": float(rem_opt_inv),
                    "unit_cost": float(c_i),
                    "salvage_value": float(salv_i),
                    "unit_volume": float(v_i),
                    "space_freed_step": float(space_step),
                    "cumulative_space_freed": float(cum_space_freed),
                    "baseline_revenue": float(base_rev),
                    "optimal_revenue": float(opt_rev),
                    "baseline_margin": float(base_m),
                    "optimal_margin": float(opt_m),
                    "cannibalization_loss": float(cannib_step),
                    "net_profit_contribution": float(net_contrib),
                    "is_expired_step": bool(is_expired),
                    "price_elasticity": float(elast_i),
                    "elasticity_source": src_i,
                }
            )

        unsold_base = max(0.0, inv_0 - base_sold_total)
        unsold_opt = max(0.0, inv_0 - cum_opt_units)
        salv_rec_opt = unsold_opt * salv_i
        spoil_cost_opt = unsold_opt * spoil_i
        # Deduct sunk COGS (inv_0 * c_i) uniformly from both baseline and optimal net profit
        # (equivalently deducting c_i on unsold units too — P0-68).
        base_net_profit = base_margin_total - unsold_base * c_i + unsold_base * (salv_i - spoil_i)
        opt_net_profit = (
            opt_margin_total - unsold_opt * c_i - cannib_total + salv_rec_opt - spoil_cost_opt
        )
        st_pct_achieved = (cum_opt_units / inv_0) if inv_0 > 0 else 1.0

        sku_status = "infeasible" if relaxation_notes else ("optimal" if solver_ok else "feasible")
        summary_rows.append(
            {
                "ts_id": ts,
                "initial_inventory": float(inv_0),
                "expiry_step": int(exp_i),
                "baseline_sell_through_units": float(base_sold_total),
                "optimal_sell_through_units": float(cum_opt_units),
                "sell_through_pct": float(st_pct_achieved),
                "unsold_terminal_units": float(unsold_opt),
                "salvage_recovery": float(salv_rec_opt),
                "spoilage_cost_incurred": float(spoil_cost_opt),
                "total_space_freed": float(space_freed_by_reclaim_i),
                "max_discount_pct": float(max(chosen_discounts) if chosen_discounts else 0.0),
                "first_markdown_step": int(first_md_step) if first_md_step is not None else 0,
                "baseline_gross_profit": float(base_net_profit),
                "optimal_gross_profit": float(opt_net_profit),
                "net_profit_lift": float(opt_net_profit - base_net_profit),
                "price_elasticity": float(elast_i),
                "elasticity_source": src_i,
                "status": sku_status,
            }
        )

        total_base_profit += base_net_profit
        total_opt_profit += opt_net_profit
        total_space_by_reclaim += space_freed_by_reclaim_i
        total_initial_inv += inv_0
        total_opt_sold += cum_opt_units

    is_feasible = len(relaxation_notes) == 0 and solver_ok
    overall_status = "infeasible" if not is_feasible else "optimal"
    overall_st = (total_opt_sold / total_initial_inv) if total_initial_inv > 0 else 1.0
    hint_str = " ".join(relaxation_notes) if relaxation_notes else None
    summary_df_out = pd.DataFrame(summary_rows, columns=CLEARANCE_SUMMARY_COLUMNS)
    rollup_df = _build_hierarchy_rollup_df(
        summary_df_out,
        source_df=ref_df,
        hierarchy_cols=hierarchy_cols,
        ts_id_col="ts_id",
    )

    return ClearanceOptimizationResult(
        schedule_df=pd.DataFrame(schedule_rows, columns=CLEARANCE_SCHEDULE_COLUMNS),
        summary_df=summary_df_out,
        status=overall_status,
        is_feasible=is_feasible,
        total_baseline_profit=float(total_base_profit),
        total_optimal_profit=float(total_opt_profit),
        total_profit_lift=float(total_opt_profit - total_base_profit),
        total_space_freed=float(total_space_by_reclaim),
        target_space_freed=float(target_space_freed) if target_space_freed is not None else None,
        overall_sell_through_pct=float(overall_st),
        relaxation_hint=hint_str,
        hierarchy_rollup_df=rollup_df,
    )


def optimize_clearance_df(
    predictions_df: pd.DataFrame,
    *,
    summary: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    """Convenience wrapper around :func:`optimize_clearance` returning a tidy DataFrame.

    Returns ``result.summary_df`` when ``summary=True`` and ``result.schedule_df`` otherwise, with
    solver metadata attached to ``df.attrs["clearance_result"]``.
    """
    res = optimize_clearance(predictions_df, **kwargs)
    out = res.summary_df.copy() if summary else res.schedule_df.copy()
    out.attrs["clearance_result"] = res
    out.attrs["status"] = res.status
    out.attrs["is_feasible"] = res.is_feasible
    out.attrs["relaxation_hint"] = res.relaxation_hint
    out.attrs["hierarchy_rollup_df"] = res.hierarchy_rollup_df
    return out
