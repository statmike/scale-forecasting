"""Hierarchy reconciliation, inventory delta, and result assembly for scenario optimization."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..diagnostics import compute_inventory_policy
from ..errors import get_logger
from .contracts import (
    SCENARIO_OPTIMIZATION_COLUMNS,
    SCENARIO_OPTIMIZATION_SUMMARY_COLUMNS,
    ScenarioOptimizationResult,
)

_log = get_logger(__name__)


def assemble_scenario_result(ctx: Mapping[str, Any]) -> ScenarioOptimizationResult:
    """Assemble reconciled step-level schedule, inventory impact, and summary result."""
    base_hi = ctx["base_hi"]
    base_lo = ctx["base_lo"]
    base_price = ctx["base_price"]
    base_promo = ctx["base_promo"]
    base_yhat = ctx["base_yhat"]
    baseline_eval = ctx["baseline_eval"]
    best_eval = ctx["best_eval"]
    bottom_ids = ctx["bottom_ids"]
    chosen_model_type = ctx["chosen_model_type"]
    cost_vec = ctx["cost_vec"]
    dates_grid = ctx["dates_grid"]
    eff_price_col = ctx["eff_price_col"]
    eff_promo_col = ctx["eff_promo_col"]
    feasibility_status = ctx["feasibility_status"]
    h_steps = ctx["h_steps"]
    include_inventory_impact = ctx["include_inventory_impact"]
    lead_time = ctx["lead_time"]
    lead_time_std = ctx["lead_time_std"]
    n_bottom = ctx["n_bottom"]
    obj_norm = ctx["obj_norm"]
    promo_cost_vec = ctx["promo_cost_vec"]
    reconcile = ctx["reconcile"]
    resolved_hier = ctx["resolved_hier"]
    resolved_oof = ctx["resolved_oof"]
    service_level = ctx["service_level"]
    temp_spec = ctx["temp_spec"]

    # Build bottom-level and reconciled hierarchy rows
    opt_yhat_b = best_eval["opt_yhat"]
    opt_price_b = best_eval["price_m"]
    opt_promo_b = best_eval["promo_m"]
    rel_p_b = best_eval["rel_p"]
    price_lift_b = best_eval["price_lift_m"]
    promo_lift_b = best_eval["promo_lift_m"]
    pf_dip_b = best_eval["pf_dip_m"]
    cannib_b = best_eval["cannib_m"]
    opt_rev_b = best_eval["rev_m"]
    opt_gm_b = best_eval["gm_m"]
    base_rev_b = base_price * base_yhat
    base_gm_b = (base_price - cost_vec[:, None]) * base_yhat - (
        promo_cost_vec[:, None] * base_promo
    )

    # Assemble step-level records for bottom-level series and (when reconcile=True)
    # exact bottom-up reconciled aggregate hierarchy nodes (`S @ b_t`)
    if reconcile and resolved_hier is not None and resolved_hier.n_aggregated > 0:
        s_mat = np.asarray(resolved_hier.summing_matrix, dtype=float)
        # Ensure s_mat columns match bottom_ids
        if s_mat.shape[1] == n_bottom:
            all_node_ids = list(resolved_hier.node_ids)
            full_base_yhat = s_mat @ base_yhat
            full_opt_yhat = s_mat @ opt_yhat_b
            full_base_lo = s_mat @ base_lo
            full_base_hi = s_mat @ base_hi
            full_price_lift = s_mat @ price_lift_b
            full_promo_lift = s_mat @ promo_lift_b
            full_pf_dip = s_mat @ pf_dip_b
            full_cannib = s_mat @ cannib_b
            full_base_rev = s_mat @ base_rev_b
            full_opt_rev = s_mat @ opt_rev_b
            full_base_gm = s_mat @ base_gm_b
            full_opt_gm = s_mat @ opt_gm_b
            node_counts = np.maximum(s_mat.sum(axis=1), 1.0)
            full_base_promo = (s_mat @ base_promo) / node_counts[:, None]
            full_opt_promo = (s_mat @ opt_promo_b) / node_counts[:, None]
            full_cost = (s_mat @ cost_vec) / node_counts
            full_base_price = np.where(
                full_base_yhat > 1e-9,
                full_base_rev / np.maximum(full_base_yhat, 1e-9),
                (s_mat @ base_price) / node_counts[:, None],
            )
            full_opt_price = np.where(
                full_opt_yhat > 1e-9,
                full_opt_rev / np.maximum(full_opt_yhat, 1e-9),
                (s_mat @ opt_price_b) / node_counts[:, None],
            )
            full_rel_p = np.where(
                full_base_price > 1e-9,
                (full_opt_price - full_base_price) / np.maximum(full_base_price, 1e-9),
                0.0,
            )
        else:
            all_node_ids = list(bottom_ids)
            full_base_yhat = base_yhat
            full_opt_yhat = opt_yhat_b
            full_base_lo = base_lo
            full_base_hi = base_hi
            full_price_lift = price_lift_b
            full_promo_lift = promo_lift_b
            full_pf_dip = pf_dip_b
            full_cannib = cannib_b
            full_base_rev = base_rev_b
            full_opt_rev = opt_rev_b
            full_base_gm = base_gm_b
            full_opt_gm = opt_gm_b
            full_base_promo = base_promo
            full_opt_promo = opt_promo_b
            full_cost = cost_vec
            full_base_price = base_price
            full_opt_price = opt_price_b
            full_rel_p = rel_p_b
    else:
        all_node_ids = list(bottom_ids)
        full_base_yhat = base_yhat
        full_opt_yhat = opt_yhat_b
        full_base_lo = base_lo
        full_base_hi = base_hi
        full_price_lift = price_lift_b
        full_promo_lift = promo_lift_b
        full_pf_dip = pf_dip_b
        full_cannib = cannib_b
        full_base_rev = base_rev_b
        full_opt_rev = opt_rev_b
        full_base_gm = base_gm_b
        full_opt_gm = opt_gm_b
        full_base_promo = base_promo
        full_opt_promo = opt_promo_b
        full_cost = cost_vec
        full_base_price = base_price
        full_opt_price = opt_price_b
        full_rel_p = rel_p_b

    # Compute coherence error across hierarchy if applicable
    coherence_err = 0.0
    if (
        reconcile
        and resolved_hier is not None
        and resolved_hier.n_aggregated > 0
        and len(all_node_ids) == resolved_hier.n_nodes
    ):
        s_mat_check = np.asarray(resolved_hier.summing_matrix, dtype=float)
        reconstructed = s_mat_check @ full_opt_yhat[resolved_hier.n_aggregated :, :]
        coherence_err = float(np.max(np.abs(full_opt_yhat - reconstructed)))

    # Compute operational inventory policy deltas (`delta_reorder_point`, `delta_safety_stock`,
    # `delta_order_qty`)
    inv_delta_by_tid: dict[str, dict[str, float]] = {}
    inv_delta_records: list[dict[str, Any]] = []
    if include_inventory_impact:
        base_pred_rows: list[dict[str, Any]] = []
        opt_pred_rows: list[dict[str, Any]] = []
        for idx_n, nid in enumerate(all_node_ids):
            for h in range(h_steps):
                b_yh = float(full_base_yhat[idx_n, h])
                o_yh = float(full_opt_yhat[idx_n, h])
                half_b = max(
                    0.5 * float(full_base_hi[idx_n, h] - full_base_lo[idx_n, h]), 0.1 * b_yh
                )
                scale_ratio = o_yh / b_yh if b_yh > 1e-6 else 1.0
                half_o = half_b * max(0.5, scale_ratio)
                dt_val = dates_grid[h]
                base_pred_rows.append(
                    {
                        "ts_id": nid,
                        "model_type": chosen_model_type,
                        "ds": dt_val,
                        "forecast_date": dt_val,
                        "yhat": b_yh,
                        "yhat_lower": max(0.0, b_yh - half_b),
                        "yhat_upper": b_yh + half_b,
                    }
                )
                opt_pred_rows.append(
                    {
                        "ts_id": nid,
                        "model_type": chosen_model_type,
                        "ds": dt_val,
                        "forecast_date": dt_val,
                        "yhat": o_yh,
                        "yhat_lower": max(0.0, o_yh - half_o),
                        "yhat_upper": o_yh + half_o,
                    }
                )
        base_pol_df = compute_inventory_policy(
            pd.DataFrame.from_records(base_pred_rows),
            oof_df=resolved_oof,
            lead_time=float(lead_time),
            lead_time_std=float(lead_time_std),
            service_level=service_level,
        )
        opt_pol_df = compute_inventory_policy(
            pd.DataFrame.from_records(opt_pred_rows),
            oof_df=resolved_oof,
            lead_time=float(lead_time),
            lead_time_std=float(lead_time_std),
            service_level=service_level,
        )
        base_pol_map = {str(r["ts_id"]): r for r in base_pol_df.to_dict(orient="records")}
        opt_pol_map = {str(r["ts_id"]): r for r in opt_pol_df.to_dict(orient="records")}
        for nid in all_node_ids:
            br = base_pol_map.get(nid, {})
            orow = opt_pol_map.get(nid, {})
            b_rop = float(br.get("reorder_point", 0.0))
            o_rop = float(orow.get("reorder_point", 0.0))
            b_ss = float(br.get("safety_stock", 0.0))
            o_ss = float(orow.get("safety_stock", 0.0))
            b_q = float(br.get("recommended_order_qty", 0.0))
            o_q = float(orow.get("recommended_order_qty", 0.0))
            inv_delta_by_tid[nid] = {
                "baseline_reorder_point": b_rop,
                "optimal_reorder_point": o_rop,
                "delta_reorder_point": o_rop - b_rop,
                "baseline_safety_stock": b_ss,
                "optimal_safety_stock": o_ss,
                "delta_safety_stock": o_ss - b_ss,
                "baseline_order_qty": b_q,
                "optimal_order_qty": o_q,
                "delta_order_qty": o_q - b_q,
            }
            inv_delta_records.append(
                {
                    "ts_id": nid,
                    "model_type": chosen_model_type,
                    **inv_delta_by_tid[nid],
                }
            )
    else:
        for nid in all_node_ids:
            inv_delta_by_tid[nid] = {
                "baseline_reorder_point": 0.0,
                "optimal_reorder_point": 0.0,
                "delta_reorder_point": 0.0,
                "baseline_safety_stock": 0.0,
                "optimal_safety_stock": 0.0,
                "delta_safety_stock": 0.0,
                "baseline_order_qty": 0.0,
                "optimal_order_qty": 0.0,
                "delta_order_qty": 0.0,
            }
            inv_delta_records.append(
                {
                    "ts_id": nid,
                    "model_type": chosen_model_type,
                    **inv_delta_by_tid[nid],
                }
            )

    inventory_delta_df = pd.DataFrame.from_records(inv_delta_records)

    # Build `schedule_df` and `summary_df`
    sched_records: list[dict[str, Any]] = []
    summary_records: list[dict[str, Any]] = []

    for idx_n, nid in enumerate(all_node_ids):
        inv_d = inv_delta_by_tid[nid]
        uc_n = float(full_cost[idx_n])
        for h in range(h_steps):
            b_p = float(full_base_price[idx_n, h])
            o_p = float(full_opt_price[idx_n, h])
            p_pct = float(full_rel_p[idx_n, h] * 100.0)
            b_pr = float(full_base_promo[idx_n, h])
            o_pr = float(full_opt_promo[idx_n, h])
            b_y = float(full_base_yhat[idx_n, h])
            o_y = float(full_opt_yhat[idx_n, h])
            dy = o_y - b_y
            dy_pct = (100.0 * dy / b_y) if b_y > 1e-9 else 0.0

            half_b = max(0.5 * float(full_base_hi[idx_n, h] - full_base_lo[idx_n, h]), 0.1 * b_y)
            scale_r = o_y / b_y if b_y > 1e-6 else 1.0
            half_o = half_b * max(0.5, scale_r)

            plift = float(full_price_lift[idx_n, h])
            prlift = float(full_promo_lift[idx_n, h])
            pfdip = float(full_pf_dip[idx_n, h])
            candip = float(full_cannib[idx_n, h])
            net_inc = plift + prlift + pfdip + candip

            b_rev = float(full_base_rev[idx_n, h])
            o_rev = float(full_opt_rev[idx_n, h])
            d_rev = o_rev - b_rev
            d_rev_pct = (100.0 * d_rev / abs(b_rev)) if abs(b_rev) > 1e-9 else 0.0

            b_gm = float(full_base_gm[idx_n, h])
            o_gm = float(full_opt_gm[idx_n, h])
            d_gm = o_gm - b_gm
            d_gm_pct = (100.0 * d_gm / abs(b_gm)) if abs(b_gm) > 1e-9 else 0.0
            m_pct = (o_gm / o_rev) if o_rev > 1e-9 else ((o_p - uc_n) / max(o_p, 1e-9))

            dt_ts = pd.Timestamp(dates_grid[h])
            sched_records.append(
                {
                    "ts_id": nid,
                    "model_type": chosen_model_type,
                    "ds": dt_ts,
                    "forecast_date": dt_ts,
                    "horizon_step": int(h + 1),
                    "baseline_price": b_p,
                    "optimal_price": o_p,
                    "price": o_p,
                    "price_change_pct": p_pct,
                    "baseline_promo": b_pr,
                    "optimal_promo": o_pr,
                    "promo": o_pr,
                    "baseline_yhat": b_y,
                    "optimal_yhat": o_y,
                    "yhat": o_y,
                    "yhat_lower": max(0.0, o_y - half_o),
                    "yhat_upper": o_y + half_o,
                    "delta_yhat": dy,
                    "delta_pct": dy_pct,
                    "price_lift": plift,
                    "incremental_promo_lift": prlift,
                    "pull_forward_dip": pfdip,
                    "pull_forward_effect": pfdip,
                    "cannibalization_effect": candip,
                    "cannibalization_dip": candip,
                    "net_incremental_units": net_inc,
                    "unit_cost": uc_n,
                    "baseline_revenue": b_rev,
                    "optimal_revenue": o_rev,
                    "scenario_revenue": o_rev,
                    "revenue_delta": d_rev,
                    "revenue_delta_pct": d_rev_pct,
                    "baseline_gross_margin": b_gm,
                    "optimal_gross_margin": o_gm,
                    "scenario_gross_margin": o_gm,
                    "gross_margin_delta": d_gm,
                    "gross_margin_delta_pct": d_gm_pct,
                    "margin_pct": m_pct,
                    "baseline_reorder_point": inv_d["baseline_reorder_point"],
                    "optimal_reorder_point": inv_d["optimal_reorder_point"],
                    "delta_reorder_point": inv_d["delta_reorder_point"],
                    "baseline_safety_stock": inv_d["baseline_safety_stock"],
                    "optimal_safety_stock": inv_d["optimal_safety_stock"],
                    "delta_safety_stock": inv_d["delta_safety_stock"],
                    "baseline_order_qty": inv_d["baseline_order_qty"],
                    "optimal_order_qty": inv_d["optimal_order_qty"],
                    "delta_order_qty": inv_d["delta_order_qty"],
                }
            )

        b_tot_u = float(np.sum(full_base_yhat[idx_n, :]))
        o_tot_u = float(np.sum(full_opt_yhat[idx_n, :]))
        du = o_tot_u - b_tot_u
        du_pct = (100.0 * du / b_tot_u) if b_tot_u > 1e-9 else 0.0
        b_tot_r = float(np.sum(full_base_rev[idx_n, :]))
        o_tot_r = float(np.sum(full_opt_rev[idx_n, :]))
        dr = o_tot_r - b_tot_r
        dr_pct = (100.0 * dr / abs(b_tot_r)) if abs(b_tot_r) > 1e-9 else 0.0
        b_tot_gm = float(np.sum(full_base_gm[idx_n, :]))
        o_tot_gm = float(np.sum(full_opt_gm[idx_n, :]))
        dgm = o_tot_gm - b_tot_gm
        dgm_pct = (100.0 * dgm / abs(b_tot_gm)) if abs(b_tot_gm) > 1e-9 else 0.0
        summary_records.append(
            {
                "ts_id": nid,
                "model_type": chosen_model_type,
                "horizon": int(h_steps),
                "promo_days": int(np.sum(full_opt_promo[idx_n, :] >= 0.5)),
                "mean_baseline_price": float(np.mean(full_base_price[idx_n, :])),
                "mean_optimal_price": float(np.mean(full_opt_price[idx_n, :])),
                "mean_price_change_pct": float(np.mean(full_rel_p[idx_n, :]) * 100.0),
                "baseline_total_units": b_tot_u,
                "optimal_total_units": o_tot_u,
                "delta_units": du,
                "delta_units_pct": du_pct,
                "total_pull_forward_dip": float(np.sum(full_pf_dip[idx_n, :])),
                "total_cannibalization_effect": float(np.sum(full_cannib[idx_n, :])),
                "baseline_total_revenue": b_tot_r,
                "optimal_total_revenue": o_tot_r,
                "revenue_delta": dr,
                "revenue_delta_pct": dr_pct,
                "baseline_total_gross_margin": b_tot_gm,
                "optimal_total_gross_margin": o_tot_gm,
                "gross_margin_delta": dgm,
                "gross_margin_delta_pct": dgm_pct,
                "optimal_margin_pct": (o_tot_gm / o_tot_r) if o_tot_r > 1e-9 else 0.0,
                "delta_reorder_point": inv_d["delta_reorder_point"],
                "delta_safety_stock": inv_d["delta_safety_stock"],
                "delta_order_qty": inv_d["delta_order_qty"],
            }
        )

    schedule_df = pd.DataFrame.from_records(sched_records, columns=SCENARIO_OPTIMIZATION_COLUMNS)
    summary_df = pd.DataFrame.from_records(
        summary_records, columns=SCENARIO_OPTIMIZATION_SUMMARY_COLUMNS
    )

    # Construct `recommended_shocks` compatible with `simulate_scenarios`
    mean_rel_p = float(np.mean(rel_p_b))
    promo_rules: list[dict[str, Any]] = []
    for h in range(h_steps):
        if float(np.mean(opt_promo_b[:, h])) >= 0.5:
            dt_str = str(pd.Timestamp(dates_grid[h]).date())
            promo_rules.append(
                {"op": "set", "value": 1.0, "start_date": dt_str, "end_date": dt_str}
            )
    recommended_shocks: dict[str, Any] = {
        "optimal_scenario": {
            eff_price_col: {"op": "mul", "value": round(1.0 + mean_rel_p, 6)},
            **(
                {eff_promo_col: promo_rules}
                if promo_rules
                else {eff_promo_col: {"op": "set", "value": 0.0}}
            ),
        }
    }

    base_obj = float(baseline_eval["obj_val"])
    opt_obj = float(best_eval["obj_val"])
    obj_imp = opt_obj - base_obj
    obj_imp_pct = (100.0 * obj_imp / abs(base_obj)) if abs(base_obj) > 1e-9 else 0.0

    b_u = float(baseline_eval["tot_units"])
    o_u = float(best_eval["tot_units"])
    du_pct_tot = (100.0 * (o_u - b_u) / b_u) if b_u > 1e-9 else 0.0

    b_r = float(baseline_eval["tot_rev"])
    o_r = float(best_eval["tot_rev"])
    dr_tot = o_r - b_r
    dr_pct_tot = (100.0 * dr_tot / abs(b_r)) if abs(b_r) > 1e-9 else 0.0

    b_gm = float(baseline_eval["tot_gm"])
    o_gm = float(best_eval["tot_gm"])
    dgm_tot = o_gm - b_gm
    dgm_pct_tot = (100.0 * dgm_tot / abs(b_gm)) if abs(b_gm) > 1e-9 else 0.0

    schedule_df.attrs["optimization_summary"] = {
        "objective": obj_norm,
        "feasibility_status": feasibility_status,
        "baseline_objective_value": base_obj,
        "optimal_objective_value": opt_obj,
        "objective_improvement": obj_imp,
        "coherence_max_abs_error": coherence_err,
    }
    if temp_spec is not None:
        schedule_df.attrs["temporal_spec"] = temp_spec

    return ScenarioOptimizationResult(
        schedule_df=schedule_df,
        summary_df=summary_df,
        inventory_delta_df=inventory_delta_df,
        objective=obj_norm,
        feasibility_status=feasibility_status,
        baseline_objective_value=base_obj,
        optimal_objective_value=opt_obj,
        objective_improvement=obj_imp,
        objective_improvement_pct=obj_imp_pct,
        baseline_total_units=b_u,
        optimal_total_units=o_u,
        delta_units_pct=du_pct_tot,
        baseline_total_revenue=b_r,
        optimal_total_revenue=o_r,
        revenue_delta=dr_tot,
        revenue_delta_pct=dr_pct_tot,
        baseline_total_gross_margin=b_gm,
        optimal_total_gross_margin=o_gm,
        gross_margin_delta=dgm_tot,
        gross_margin_delta_pct=dgm_pct_tot,
        cvar_profit=float(best_eval["cvar_profit"]),
        baseline_cvar_profit=float(baseline_eval["cvar_profit"]),
        promo_budget_used=float(best_eval["promo_spend"]),
        coherence_max_abs_error=coherence_err,
        recommended_shocks=recommended_shocks,
    )
