"""Lateral store-to-store inventory rebalancing sparse MILP."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, linprog, milp

from ..errors import ConfigError, get_logger
from ..prescriptive_frames import resolve_upper_bound_col
from .contracts import (
    REBALANCING_NODE_COLUMNS,
    REBALANCING_TRANSFER_COLUMNS,
    RebalancingOptimizationResult,
)
from .prepacks import filter_leaf_and_select_model as _filter_leaf_and_select_model

_log = get_logger(__name__)


def optimize_rebalancing(
    predictions_df: pd.DataFrame,
    *,
    oof_df: pd.DataFrame | None = None,
    initial_inventory: float | Mapping[str, float] | str | None = None,
    current_inventory: float | Mapping[str, float] | str | None = None,
    target_position: float | Mapping[str, float] | str | None = None,
    safety_stock: float | Mapping[str, float] | str | None = 0.0,
    underage_cost: float | Mapping[str, float] | str = 20.0,
    overage_cost: float | Mapping[str, float] | str = 5.0,
    transfer_cost: float | Mapping[tuple[str, str], float] | pd.DataFrame = 2.5,
    transfer_lead_time: float | Mapping[tuple[str, str], float] | pd.DataFrame = 2.0,
    max_transfer_lead_time: float = 5.0,
    max_transfer_budget: float | None = None,
    max_transfer_units: float | None = None,
    max_lane_capacity: float | None = None,
    min_transfer_qty: float = 0.0,
    min_network_fill_rate: float | None = None,
    protection_steps: int | None = None,
    protect_origin_demand: bool = True,
    integer_transfers: bool = False,
    model_type: str | None = None,
    reconciliation_method: str | None = None,
    prefer_reconciled: bool = True,
    item_col: str | None = None,
    location_col: str | None = None,
    ts_id_col: str = "ts_id",
    allow_synthetic_inventory: bool = True,
) -> RebalancingOptimizationResult:
    """Solve the Hitchcock–Koopmans Lateral Store-to-Store / Depot Inventory Rebalancing LP/MILP.

    Finds the minimum-cost transshipment plan $x_{k, o \\to d} \\ge 0$ moving excess inventory from
    over-stocked origins ($I_{o,0} > S_o^{\\text{target}}$) to stockout-risk destinations
    ($I_{d,0} < S_d^{\\text{target}}$) whenever unit transfer cost $c_{o \\to d}^{\\text{trans}}$ is
    strictly lower than the combined stockout-avoidance plus holding-cost savings
    ($p_d + h_o$) and transit lead time $L_{o \\to d} \\le L_{\\max}^{\\text{transfer}}$.
    """
    if initial_inventory is None and current_inventory is not None:
        initial_inventory = current_inventory
    if initial_inventory is None:
        if not allow_synthetic_inventory:
            raise ConfigError(
                "optimize_rebalancing requires explicit initial_inventory when "
                "allow_synthetic_inventory=False."
            )
        _log.warning(
            "optimize_rebalancing called with initial_inventory=None; fabricating alternating "
            "synthetic 1.45x/0.55x target balances for demonstration. Pass explicit "
            "initial_inventory (or set allow_synthetic_inventory=False to fail closed)."
        )
    if predictions_df is None or predictions_df.empty:
        return RebalancingOptimizationResult(
            transfers_df=pd.DataFrame(columns=REBALANCING_TRANSFER_COLUMNS),
            node_summary_df=pd.DataFrame(columns=REBALANCING_NODE_COLUMNS),
            status="optimal",
            is_feasible=True,
            total_transferred_units=0.0,
            total_transfer_cost=0.0,
            stockout_units_avoided=0.0,
            baseline_network_cost=0.0,
            optimal_network_cost=0.0,
            net_cost_savings=0.0,
        )

    work = predictions_df.copy()
    if ts_id_col != "ts_id" and ts_id_col in work.columns and "ts_id" not in work.columns:
        work = work.rename(columns={ts_id_col: "ts_id"})
    if "ts_id" not in work.columns:
        work["ts_id"] = "node_0"
    work["ts_id"] = work["ts_id"].astype(str)

    if "segment" in work.columns and (work["segment"] == "forecast").any():
        work = work[work["segment"] == "forecast"].copy()
    work = _filter_leaf_and_select_model(
        work,
        oof_df=oof_df,
        model_type=model_type,
        reconciliation_method=reconciliation_method,
        prefer_reconciled=prefer_reconciled,
    )

    val_col = (
        "yhat"
        if "yhat" in work.columns
        else (
            "protection_demand"
            if "protection_demand" in work.columns
            else ("y" if "y" in work.columns else None)
        )
    )
    if val_col is None:
        return RebalancingOptimizationResult(
            transfers_df=pd.DataFrame(columns=REBALANCING_TRANSFER_COLUMNS),
            node_summary_df=pd.DataFrame(columns=REBALANCING_NODE_COLUMNS),
            status="optimal",
            is_feasible=True,
            total_transferred_units=0.0,
            total_transfer_cost=0.0,
            stockout_units_avoided=0.0,
            baseline_network_cost=0.0,
            optimal_network_cost=0.0,
            net_cost_savings=0.0,
        )
    work[val_col] = pd.to_numeric(work[val_col], errors="coerce").fillna(0.0).clip(lower=0.0)

    # Pre-group work & OOF DataFrames in O(N) once rather than per-ts scans (P0-85).
    node_records: list[dict[str, Any]] = []
    ts_ids = sorted(work["ts_id"].unique().tolist())
    work_by_ts: dict[str, pd.DataFrame] = {str(k): g for k, g in work.groupby("ts_id", sort=False)}
    oof_target_col: str | None = None
    oof_by_ts: dict[str, pd.DataFrame] = {}
    if (
        oof_df is not None
        and not oof_df.empty
        and "ts_id" in oof_df.columns
        and "yhat" in oof_df.columns
    ):
        from ..prescriptive_frames import resolve_oof_target_col

        oof_target_col = resolve_oof_target_col(oof_df)
        if oof_target_col is not None:
            oof_by_ts = {
                str(k): g for k, g in oof_df.groupby(oof_df["ts_id"].astype(str), sort=False)
            }

    def _resolve_node_param(
        spec: float | Mapping[str, float] | str | None,
        ts: str,
        loc: str,
        default_val: float,
    ) -> float:
        if spec is None:
            return default_val
        if isinstance(spec, (int, float)):
            return float(spec) if np.isfinite(float(spec)) else default_val
        if isinstance(spec, str) and spec in work.columns:
            sub_df_ts = work_by_ts.get(ts)
            if sub_df_ts is not None:
                sub_s = pd.to_numeric(sub_df_ts[spec], errors="coerce").dropna()
                if not sub_s.empty:
                    return float(sub_s.iloc[-1])
            return default_val
        if isinstance(spec, Mapping):
            for k in (ts, loc):
                if k in spec and spec[k] is not None and np.isfinite(float(spec[k])):
                    return float(spec[k])
        return default_val

    for idx, ts in enumerate(ts_ids):
        sub = work_by_ts[ts]
        if protection_steps is not None and int(protection_steps) > 0:
            for d_col in ("ds", "forecast_date", "horizon_step"):
                if d_col in sub.columns:
                    sub = sub.sort_values(d_col)
                    break
            sub = sub.head(int(protection_steps))
        if item_col and item_col in sub.columns:
            it_id = (
                str(sub[item_col].dropna().iloc[0])
                if not sub[item_col].dropna().empty
                else "ITEM_ALL"
            )
        else:
            it_id = "ITEM_ALL"
        if location_col and location_col in sub.columns:
            loc_id = (
                str(sub[location_col].dropna().iloc[0])
                if not sub[location_col].dropna().empty
                else ts
            )
        else:
            loc_id = ts

        dem_u = float(sub[val_col].sum())
        if isinstance(safety_stock, str) and safety_stock == "auto":
            # Estimate node safety stock from conformal intervals (yhat_upper/yhat_hi) or OOF RMSE.
            auto_ss = 0.0
            hi_col = resolve_upper_bound_col(sub)
            if hi_col is not None and val_col in sub.columns:
                hi_s = pd.to_numeric(sub[hi_col], errors="coerce").fillna(sub[val_col])
                half_w = np.maximum(
                    0.0, hi_s.to_numpy(dtype=float) - sub[val_col].to_numpy(dtype=float)
                )
                auto_ss = float(np.sqrt(np.sum(half_w**2)))
            elif oof_target_col is not None and ts in oof_by_ts:
                sub_oof = oof_by_ts[ts]
                if not sub_oof.empty:
                    err = pd.to_numeric(sub_oof[oof_target_col], errors="coerce").fillna(
                        0.0
                    ).to_numpy(dtype=float) - pd.to_numeric(
                        sub_oof["yhat"], errors="coerce"
                    ).fillna(0.0).to_numpy(dtype=float)
                    rmse = float(np.sqrt(np.mean(err**2)))
                    n_steps = max(1, len(sub))
                    auto_ss = float(1.645 * rmse * np.sqrt(n_steps))
            ss_u = max(0.0, auto_ss)
        else:
            ss_u = max(0.0, _resolve_node_param(safety_stock, ts, loc_id, 0.0))
        default_tgt = dem_u + ss_u
        tgt_u = max(0.0, _resolve_node_param(target_position, ts, loc_id, default_tgt))
        # Default initial inventory when not specified: alternate surplus and deficit around target.
        default_init = tgt_u * (1.45 if idx % 2 == 0 else 0.55)
        init_u = max(0.0, _resolve_node_param(initial_inventory, ts, loc_id, default_init))
        u_cost = max(0.01, _resolve_node_param(underage_cost, ts, loc_id, 20.0))
        o_cost = max(0.0, _resolve_node_param(overage_cost, ts, loc_id, 5.0))

        node_records.append(
            {
                "ts_id": ts,
                "item_id": it_id,
                "location_id": loc_id,
                "protection_demand": dem_u,
                "safety_stock": ss_u,
                "target_position": tgt_u,
                "initial_inventory": init_u,
                "underage_cost": u_cost,
                "overage_cost": o_cost,
            }
        )

    nodes_df = pd.DataFrame(node_records)

    # Helper to look up pairwise (origin, dest) transfer cost and lead time.
    def _lane_lookup(
        spec: float | Mapping[tuple[str, str], float] | pd.DataFrame,
        orig_ts: str,
        orig_loc: str,
        dest_ts: str,
        dest_loc: str,
        default_val: float,
    ) -> float:
        if isinstance(spec, (int, float)):
            return float(spec) if np.isfinite(float(spec)) else default_val
        if isinstance(spec, pd.DataFrame) and not spec.empty:
            o_col = "origin_id" if "origin_id" in spec.columns else spec.columns[0]
            d_col = "destination_id" if "destination_id" in spec.columns else spec.columns[1]
            v_c = spec.columns[2]
            m = spec[
                spec[o_col].astype(str).isin({orig_ts, orig_loc})
                & spec[d_col].astype(str).isin({dest_ts, dest_loc})
            ]
            if not m.empty:
                val = float(pd.to_numeric(m[v_c], errors="coerce").dropna().iloc[0])
                if np.isfinite(val):
                    return val
            return default_val
        if isinstance(spec, Mapping):
            for k in (
                (orig_ts, dest_ts),
                (orig_loc, dest_loc),
                f"{orig_ts}->{dest_ts}",
                f"{orig_loc}->{dest_loc}",
            ):
                if k in spec and spec[k] is not None and np.isfinite(float(spec[k])):  # type: ignore[index]
                    return float(spec[k])  # type: ignore[index]
        return default_val

    # Build lane list grouped by item_id.
    lanes: list[dict[str, Any]] = []
    max_lt = float(max_transfer_lead_time)
    for it_id_val, grp in nodes_df.groupby("item_id", sort=False):
        it_id_str = str(it_id_val)
        idxs = [int(i) for i in grp.index.tolist()]
        for i_orig in idxs:
            for i_dest in idxs:
                if i_orig == i_dest:
                    continue
                r_o = node_records[i_orig]
                r_d = node_records[i_dest]
                lt = max(
                    0.0,
                    _lane_lookup(
                        transfer_lead_time,
                        str(r_o["ts_id"]),
                        str(r_o["location_id"]),
                        str(r_d["ts_id"]),
                        str(r_d["location_id"]),
                        2.0,
                    ),
                )
                if lt > max_lt + 1e-9:
                    continue
                t_cost = max(
                    0.0,
                    _lane_lookup(
                        transfer_cost,
                        str(r_o["ts_id"]),
                        str(r_o["location_id"]),
                        str(r_d["ts_id"]),
                        str(r_d["location_id"]),
                        2.5,
                    ),
                )
                lanes.append(
                    {
                        "item_id": it_id_str,
                        "orig_idx": int(i_orig),
                        "dest_idx": int(i_dest),
                        "origin_id": str(r_o["location_id"]),
                        "destination_id": str(r_d["location_id"]),
                        "unit_transfer_cost": t_cost,
                        "transfer_lead_time": lt,
                    }
                )

    n_nodes = len(node_records)
    n_lanes = len(lanes)
    min_qty = max(0.0, float(min_transfer_qty))
    use_semi_cont = min_qty > 0.0 and n_lanes > 0
    # Variables:
    # 0 .. n_lanes-1: x_l >= 0 (transfer units on lane l)
    # n_lanes .. n_lanes+n_nodes-1: u_i >= 0 (post-transfer shortfall at node i)
    # n_lanes+n_nodes .. n_lanes+2*n_nodes-1: e_i >= 0 (post-transfer excess at node i)
    # (optional) n_lanes+2*n_nodes .. 2*n_lanes+2*n_nodes-1: y_l in {0,1} (semi-continuous active)
    y_offset = n_lanes + 2 * n_nodes
    n_vars = y_offset + (n_lanes if use_semi_cont else 0)
    c_vec = np.zeros(n_vars, dtype=float)
    lb_vars = np.zeros(n_vars, dtype=float)
    ub_vars = np.full(n_vars, np.inf, dtype=float)

    lane_cap = (
        float(max(0.0, float(max_lane_capacity)))
        if max_lane_capacity is not None and np.isfinite(float(max_lane_capacity))
        else np.inf
    )
    max_export_by_node = np.array(
        [
            max(0.0, float(r["initial_inventory"]) - float(r["target_position"]))
            if protect_origin_demand
            else float(r["initial_inventory"])
            for r in node_records
        ],
        dtype=float,
    )
    for l_idx, lane in enumerate(lanes):
        c_vec[l_idx] = float(lane["unit_transfer_cost"])
        orig_cap = max_export_by_node[int(lane["orig_idx"])]
        ub_vars[l_idx] = min(lane_cap, orig_cap)
        if use_semi_cont:
            ub_vars[y_offset + l_idx] = 1.0

    for i_idx in range(n_nodes):
        c_vec[n_lanes + i_idx] = float(node_records[i_idx]["underage_cost"])
        c_vec[n_lanes + n_nodes + i_idx] = float(node_records[i_idx]["overage_cost"])

    # Pre-index outbound and inbound lane lists per node in O(L) (P0-85).
    out_lanes_by_node: list[list[int]] = [[] for _ in range(n_nodes)]
    in_lanes_by_node: list[list[int]] = [[] for _ in range(n_nodes)]
    for l_idx, lane in enumerate(lanes):
        out_lanes_by_node[int(lane["orig_idx"])].append(l_idx)
        in_lanes_by_node[int(lane["dest_idx"])].append(l_idx)

    from ..prescriptive_frames import SparseConstraintBuilder

    builder = SparseConstraintBuilder(n_vars)

    # 1. Node inventory balance:
    #    -out_i + in_i + u_i - e_i = target_i - init_i
    for i_idx in range(n_nodes):
        entries: list[tuple[int, float]] = [(l_idx, -1.0) for l_idx in out_lanes_by_node[i_idx]]
        entries.extend((l_idx, 1.0) for l_idx in in_lanes_by_node[i_idx])
        entries.append((n_lanes + i_idx, 1.0))
        entries.append((n_lanes + n_nodes + i_idx, -1.0))
        rhs = float(
            node_records[i_idx]["target_position"] - node_records[i_idx]["initial_inventory"]
        )
        builder.add_row(entries, rhs, rhs)

    # 2. Outbound transfer cap at origin i:
    for i_idx in range(n_nodes):
        out_lanes = out_lanes_by_node[i_idx]
        if not out_lanes:
            continue
        builder.add_row(
            [(l_idx, 1.0) for l_idx in out_lanes],
            -np.inf,
            float(max_export_by_node[i_idx]),
        )

    # 2b. Native semi-continuous min_transfer_qty linking (P0-74):
    #     min_qty * y_l <= x_l <= big_m_l * y_l
    if use_semi_cont:
        for l_idx in range(n_lanes):
            big_m = float(ub_vars[l_idx])
            if not np.isfinite(big_m):
                big_m = max(min_qty, float(nodes_df["initial_inventory"].sum()), 1.0)
            builder.add_row(((l_idx, 1.0), (y_offset + l_idx, -min_qty)), 0.0, np.inf)
            builder.add_row(((l_idx, 1.0), (y_offset + l_idx, -big_m)), -np.inf, 0.0)

    # 3. Optional max_transfer_budget: sum_l c_l x_l <= max_transfer_budget
    if max_transfer_budget is not None and np.isfinite(float(max_transfer_budget)) and n_lanes > 0:
        builder.add_row(
            [(l_idx, float(lane["unit_transfer_cost"])) for l_idx, lane in enumerate(lanes)],
            -np.inf,
            float(max(0.0, float(max_transfer_budget))),
        )

    # 4. Optional max_transfer_units: sum_l x_l <= max_transfer_units
    if max_transfer_units is not None and np.isfinite(float(max_transfer_units)) and n_lanes > 0:
        builder.add_row(
            [(l_idx, 1.0) for l_idx in range(n_lanes)],
            -np.inf,
            float(max(0.0, float(max_transfer_units))),
        )

    # 5. Optional min_network_fill_rate: sum_i u_i <= (1 - beta) * sum_i target_i
    total_target = float(nodes_df["target_position"].sum())
    if min_network_fill_rate is not None and total_target > 1e-9:
        beta = float(np.clip(min_network_fill_rate, 0.0, 1.0))
        builder.add_row(
            [(n_lanes + i_idx, 1.0) for i_idx in range(n_nodes)],
            -np.inf,
            (1.0 - beta) * total_target,
        )

    # Pre-check whether min_network_fill_rate is physically achievable given total network stock.
    is_feasible = True
    relaxation_hint: str | None = None
    total_init = float(nodes_df["initial_inventory"].sum())
    if min_network_fill_rate is not None and total_target > 1e-9:
        beta = float(np.clip(min_network_fill_rate, 0.0, 1.0))
        max_possible_fill = min(1.0, total_init / total_target)
        if beta > max_possible_fill + 1e-6:
            is_feasible = False
            relaxation_hint = (
                f"min_network_fill_rate={beta:.2f} exceeds maximum physically achievable "
                f"network fill rate {max_possible_fill:.2f} "
                f"(total initial inventory={total_init:.1f} "
                f"vs total target position={total_target:.1f}). Lower min_network_fill_rate to "
                f"<= {max_possible_fill:.2f} or replenish external stock via optimize_inventory_df."
            )

    x_sol = np.zeros(n_lanes, dtype=float)
    solver_ok = False

    if is_feasible:
        lc_sparse = builder.to_linear_constraint()
        integrality = np.zeros(n_vars, dtype=int)
        if integer_transfers:
            integrality[:n_lanes] = 1
        if use_semi_cont:
            integrality[y_offset : y_offset + n_lanes] = 1
        res = milp(
            c=c_vec,
            integrality=integrality,
            bounds=Bounds(lb_vars, ub_vars),
            constraints=lc_sparse,
        )
        if not res.success and not integer_transfers and not use_semi_cont:
            a_mat = lc_sparse.A
            rows_lb_arr = np.asarray(lc_sparse.lb, dtype=float)
            rows_ub_arr = np.asarray(lc_sparse.ub, dtype=float)
            eq_mask = np.isclose(rows_lb_arr, rows_ub_arr)
            ub_mask = ~eq_mask & np.isfinite(rows_ub_arr)
            res = linprog(
                c=c_vec,
                A_ub=a_mat[ub_mask] if np.any(ub_mask) else None,
                b_ub=rows_ub_arr[ub_mask] if np.any(ub_mask) else None,
                A_eq=a_mat[eq_mask] if np.any(eq_mask) else None,
                b_eq=rows_lb_arr[eq_mask] if np.any(eq_mask) else None,
                bounds=list(zip(lb_vars, ub_vars, strict=True)),
                method="highs",
            )

        if res.success and res.x is not None:
            solver_ok = True
            x_sol = np.clip(res.x[:n_lanes], 0.0, None)
            if integer_transfers:
                x_sol = np.round(x_sol)
            if use_semi_cont:
                x_sol = np.where(x_sol + 1e-6 >= min_qty, x_sol, 0.0)
        else:
            is_feasible = False
            relaxation_hint = (
                "Rebalancing LP/MILP constraints are infeasible (check min_network_fill_rate "
                "against min_transfer_qty, max_transfer_budget, max_transfer_units, and "
                "max_transfer_lead_time)."
            )

    status_str = "optimal" if (is_feasible and solver_ok) else "infeasible"

    # Compute node inventories and costs before and after transfers.
    outbound_vec = np.zeros(n_nodes, dtype=float)
    inbound_vec = np.zeros(n_nodes, dtype=float)
    transfer_rows: list[dict[str, Any]] = []

    for l_idx, lane in enumerate(lanes):
        qty = float(x_sol[l_idx])
        if qty > 1e-6:
            o_i = int(lane["orig_idx"])
            d_i = int(lane["dest_idx"])
            outbound_vec[o_i] += qty
            inbound_vec[d_i] += qty
            u_tcost = float(lane["unit_transfer_cost"])
            orig_ex = max(
                0.0,
                float(
                    node_records[o_i]["initial_inventory"] - node_records[o_i]["target_position"]
                ),
            )
            dest_sh = max(
                0.0,
                float(
                    node_records[d_i]["target_position"] - node_records[d_i]["initial_inventory"]
                ),
            )
            unit_saving = (
                float(node_records[d_i]["underage_cost"])
                + float(node_records[o_i]["overage_cost"])
                - u_tcost
            )
            transfer_rows.append(
                {
                    "item_id": str(lane["item_id"]),
                    "origin_id": str(lane["origin_id"]),
                    "destination_id": str(lane["destination_id"]),
                    "transfer_units": qty,
                    "unit_transfer_cost": u_tcost,
                    "total_transfer_cost": float(qty * u_tcost),
                    "transfer_lead_time": float(lane["transfer_lead_time"]),
                    "origin_excess_before": orig_ex,
                    "destination_shortfall_before": dest_sh,
                    "net_economic_benefit": float(qty * unit_saving),
                }
            )

    node_rows: list[dict[str, Any]] = []
    base_net_cost = 0.0
    post_node_cost_sum = 0.0
    base_shortfall_sum = 0.0
    post_shortfall_sum = 0.0

    for i_idx in range(n_nodes):
        r = node_records[i_idx]
        init_i = float(r["initial_inventory"])
        tgt_i = float(r["target_position"])
        out_i = float(outbound_vec[i_idx])
        in_i = float(inbound_vec[i_idx])
        fin_i = init_i - out_i + in_i
        u_cost = float(r["underage_cost"])
        o_cost = float(r["overage_cost"])

        unbal_short = max(0.0, tgt_i - init_i)
        post_short = max(0.0, tgt_i - fin_i)
        unbal_ex = max(0.0, init_i - tgt_i)
        post_ex = max(0.0, fin_i - tgt_i)

        b_cost = unbal_short * u_cost + unbal_ex * o_cost
        p_cost = post_short * u_cost + post_ex * o_cost
        base_net_cost += b_cost
        post_node_cost_sum += p_cost
        base_shortfall_sum += unbal_short
        post_shortfall_sum += post_short

        node_rows.append(
            {
                "ts_id": str(r["ts_id"]),
                "item_id": str(r["item_id"]),
                "location_id": str(r["location_id"]),
                "initial_inventory": init_i,
                "target_position": tgt_i,
                "protection_demand": float(r["protection_demand"]),
                "safety_stock": float(r["safety_stock"]),
                "outbound_transfer_units": out_i,
                "inbound_transfer_units": in_i,
                "final_inventory": fin_i,
                "unbalanced_shortfall_units": unbal_short,
                "post_transfer_shortfall_units": post_short,
                "unbalanced_excess_units": unbal_ex,
                "post_transfer_excess_units": post_ex,
                "underage_cost": u_cost,
                "overage_cost": o_cost,
                "baseline_node_cost": b_cost,
                "post_transfer_node_cost": p_cost,
                "status": status_str,
            }
        )

    tot_trans_u = float(sum(r["transfer_units"] for r in transfer_rows))
    tot_trans_c = float(sum(r["total_transfer_cost"] for r in transfer_rows))
    opt_net_cost = float(post_node_cost_sum + tot_trans_c)

    return RebalancingOptimizationResult(
        transfers_df=pd.DataFrame(transfer_rows, columns=REBALANCING_TRANSFER_COLUMNS),
        node_summary_df=pd.DataFrame(node_rows, columns=REBALANCING_NODE_COLUMNS),
        status=status_str,
        is_feasible=is_feasible,
        total_transferred_units=tot_trans_u,
        total_transfer_cost=tot_trans_c,
        stockout_units_avoided=float(max(0.0, base_shortfall_sum - post_shortfall_sum)),
        baseline_network_cost=float(base_net_cost),
        optimal_network_cost=opt_net_cost,
        net_cost_savings=float(base_net_cost - opt_net_cost),
        relaxation_hint=relaxation_hint,
    )


def optimize_rebalancing_df(
    predictions_df: pd.DataFrame,
    *,
    summary: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    """Convenience wrapper around :func:`optimize_rebalancing` returning a tidy DataFrame.

    Returns ``result.node_summary_df`` when ``summary=True`` and ``result.transfers_df`` otherwise,
    with the full :class:`RebalancingOptimizationResult` attached to
    ``df.attrs["rebalancing_result"]``.
    """
    res = optimize_rebalancing(predictions_df, **kwargs)
    out = res.node_summary_df.copy() if summary else res.transfers_df.copy()
    out.attrs["rebalancing_result"] = res
    out.attrs["status"] = res.status
    out.attrs["is_feasible"] = res.is_feasible
    out.attrs["relaxation_hint"] = res.relaxation_hint
    return out
