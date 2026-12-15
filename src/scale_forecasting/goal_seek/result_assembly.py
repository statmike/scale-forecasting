"""Hierarchy rollup, interval propagation, and GoalSeekResult DataFrame assembly."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .contracts import GoalSeekResult
from .hierarchy_inference import (
    canonicalize_sim_cluster_node_id as _canonicalize_sim_cluster_node_id,
)
from .summary_plots import summarize_goal_seek


def assemble_goal_seek_result(ctx: Mapping[str, Any]) -> GoalSeekResult | pd.DataFrame:
    """Assemble reconciled hierarchy rollups and GoalSeekResult."""
    a_eq = ctx["a_eq"]
    active_t_indices = ctx["active_t_indices"]
    all_dates = ctx["all_dates"]
    b_alloc = ctx["b_alloc"]
    b_alloc_flat = ctx["b_alloc_flat"]
    b_hat = ctx["b_hat"]
    b_to_idx = ctx["b_to_idx"]
    c_eq = ctx["c_eq"]
    cost_mat = ctx["cost_mat"]
    dcol = ctx["dcol"]
    df = ctx["df"]
    eff_model_type = ctx["eff_model_type"]
    eff_target_node = ctx["eff_target_node"]
    eq_rhs = ctx["eq_rhs"]
    has_cost = ctx["has_cost"]
    has_price = ctx["has_price"]
    hi_mat = ctx["hi_mat"]
    include_agg_in_out = ctx["include_agg_in_out"]
    include_inventory_impact = ctx["include_inventory_impact"]
    inventory_params = ctx["inventory_params"]
    lead_time = ctx["lead_time"]
    lead_time_std = ctx["lead_time_std"]
    lo_mat = ctx["lo_mat"]
    locked_mat = ctx["locked_mat"]
    n_b = ctx["n_b"]
    n_lock_eq = ctx["n_lock_eq"]
    node_to_idx = ctx["node_to_idx"]
    oof_df = ctx["oof_df"]
    price_mat = ctx["price_mat"]
    resolved_spec = ctx["resolved_spec"]
    return_result = ctx["return_result"]
    service_level = ctx["service_level"]
    smooth_w = ctx["smooth_w"]
    ts_id_col = ctx["ts_id_col"]
    w_cs = ctx["w_cs"]

    # Full hierarchy rollup Y_tilde = S @ B_alloc and Y_hat = S @ B_hat of shape (n_nodes, H).
    s_mat = resolved_spec.summing_matrix
    y_base_all = s_mat @ b_hat
    y_alloc_all = s_mat @ b_alloc
    lo_all = np.where(
        (s_mat @ np.where(np.isfinite(lo_mat), 0.0, 1.0)) > 0.0,
        -np.inf,
        s_mat @ np.where(np.isfinite(lo_mat), lo_mat, 0.0),
    )
    hi_all = np.where(
        (s_mat @ np.where(np.isfinite(hi_mat), 0.0, 1.0)) > 0.0,
        np.inf,
        s_mat @ np.where(np.isfinite(hi_mat), hi_mat, 0.0),
    )

    # Normalized bottom-series allocation weights for transparency.
    raw_series_w = np.diag(w_cs).copy()
    w_sum = float(np.sum(raw_series_w))
    norm_b_weights = raw_series_w / w_sum if w_sum > 1e-12 else np.full(n_b, 1.0 / n_b, dtype=float)
    node_weights = s_mat @ norm_b_weights

    # Determine which nodes to include in output DataFrame.
    output_node_ids = (
        list(resolved_spec.node_ids) if include_agg_in_out else list(resolved_spec.bottom_ids)
    )

    # Index original rows for interval extraction.
    orig_by_key: dict[tuple[str, Any], dict[str, Any]] = {}
    for r in df.to_dict(orient="records"):
        orig_by_key[(str(r[ts_id_col]), r[dcol])] = {str(k): v for k, v in r.items()}

    canon_tn = _canonicalize_sim_cluster_node_id(eff_target_node, bottom_ids=set(b_to_idx))
    if canon_tn in node_to_idx:
        target_node_idx = node_to_idx[canon_tn]
    else:
        target_node_idx = 0
        for cand_nid, r_idx in node_to_idx.items():
            if cand_nid.endswith(f"={canon_tn}") or cand_nid == canon_tn:
                target_node_idx = r_idx
                break
    records: list[dict[str, Any]] = []
    for nid in output_node_ids:
        n_idx = node_to_idx[nid]
        is_bottom = nid in b_to_idx
        b_idx_opt = b_to_idx.get(nid)
        for t_idx, dt_val in enumerate(all_dates):
            base_v = float(y_base_all[n_idx, t_idx])
            alloc_v = float(y_alloc_all[n_idx, t_idx])
            d_v = alloc_v - base_v
            d_pct = (100.0 * d_v / abs(base_v)) if abs(base_v) > 1e-12 else 0.0
            lo_v = (
                float(lo_mat[b_idx_opt, t_idx])
                if b_idx_opt is not None
                else float(lo_all[n_idx, t_idx])
            )
            hi_v = (
                float(hi_mat[b_idx_opt, t_idx])
                if b_idx_opt is not None
                else float(hi_all[n_idx, t_idx])
            )
            is_lck = bool(locked_mat[b_idx_opt, t_idx]) if b_idx_opt is not None else False

            if is_lck or abs(hi_v - lo_v) <= 1e-9:
                c_status = "LOCKED"
            elif np.isfinite(lo_v) and abs(alloc_v - lo_v) <= 1e-6 * max(1.0, abs(lo_v)):
                c_status = "AT_FLOOR"
            elif np.isfinite(hi_v) and abs(alloc_v - hi_v) <= 1e-6 * max(1.0, abs(hi_v)):
                c_status = "AT_CAP"
            else:
                c_status = "FREE"

            orig_r = orig_by_key.get((nid, dt_val), {})
            base_lo = float(
                orig_r.get(
                    "yhat_lower", orig_r.get("yhat_lower_80", base_v - 0.1 * max(abs(base_v), 1.0))
                )
            )
            base_hi = float(
                orig_r.get(
                    "yhat_upper", orig_r.get("yhat_upper_80", base_v + 0.1 * max(abs(base_v), 1.0))
                )
            )
            hw = max(0.0, 0.5 * (base_hi - base_lo))
            alloc_lo = alloc_v - hw
            alloc_hi = alloc_v + hw
            if np.isfinite(lo_v):
                alloc_lo = max(lo_v, alloc_lo)
            if np.isfinite(hi_v):
                alloc_hi = min(hi_v, alloc_hi)
            alloc_lo = min(alloc_lo, alloc_v)
            alloc_hi = max(alloc_hi, alloc_v)

            root_tot_t = float(y_alloc_all[target_node_idx, t_idx])
            share_t = (
                (alloc_v / root_tot_t)
                if abs(root_tot_t) > 1e-12
                else (
                    float(norm_b_weights[b_idx_opt])
                    if b_idx_opt is not None
                    else float(node_weights[n_idx])
                )
            )

            rec: dict[str, Any] = {
                ts_id_col: nid,
                "model_type": eff_model_type,
                "ds": pd.Timestamp(dt_val) if not isinstance(dt_val, (int, np.integer)) else dt_val,
                "forecast_date": pd.Timestamp(dt_val)
                if not isinstance(dt_val, (int, np.integer))
                else dt_val,
                "horizon_step": int(orig_r.get("horizon_step", t_idx + 1)),
                "baseline_yhat": base_v,
                "allocated_yhat": alloc_v,
                "yhat": alloc_v,
                "yhat_lower": alloc_lo,
                "yhat_upper": alloc_hi,
                "delta_yhat": d_v,
                "delta_units": d_v,
                "delta_pct": d_pct,
                "lower_bound": lo_v,
                "upper_bound": hi_v,
                "is_locked": is_lck,
                "allocation_weight": float(norm_b_weights[b_idx_opt])
                if b_idx_opt is not None
                else float(node_weights[n_idx]),
                "constraint_status": c_status,
                "yhat_baseline": base_v,
                "yhat_allocated": alloc_v,
                "y_allocated": alloc_v,
                "bound_active": c_status != "FREE",
                "allocation_share": share_t,
            }

            # Shift any explicit quantile columns (`yhat_lower_80`, `yhat_upper_95`, etc.).
            for col_k, col_v in orig_r.items():
                if col_k.startswith("yhat_lower_") and col_v is not None and pd.notna(col_v):
                    q_suf = col_k[len("yhat_lower_") :]
                    u_k = f"yhat_upper_{q_suf}"
                    u_v = orig_r.get(u_k)
                    if u_v is not None and pd.notna(u_v):
                        q_hw = max(0.0, 0.5 * (float(u_v) - float(col_v)))
                        q_lo = min(
                            alloc_v, max(lo_v if np.isfinite(lo_v) else -np.inf, alloc_v - q_hw)
                        )
                        q_hi = max(
                            alloc_v, min(hi_v if np.isfinite(hi_v) else np.inf, alloc_v + q_hw)
                        )
                        rec[col_k] = q_lo
                        rec[u_k] = q_hi
                        rec[f"allocated_{col_k}"] = q_lo
                        rec[f"allocated_{u_k}"] = q_hi

            if has_price or has_cost:
                s_row_n = s_mat[n_idx]
                b_rev_vec = price_mat[:, t_idx] * b_hat[:, t_idx]
                a_rev_vec = price_mat[:, t_idx] * b_alloc[:, t_idx]
                b_rev = (
                    float(b_rev_vec[b_idx_opt])
                    if is_bottom and b_idx_opt is not None
                    else float(s_row_n @ b_rev_vec)
                )
                a_rev = (
                    float(a_rev_vec[b_idx_opt])
                    if is_bottom and b_idx_opt is not None
                    else float(s_row_n @ a_rev_vec)
                )
                rev_d = a_rev - b_rev
                rev_pct = (100.0 * rev_d / abs(b_rev)) if abs(b_rev) > 1e-12 else 0.0
                eff_p = (
                    float(price_mat[b_idx_opt, t_idx])
                    if is_bottom and b_idx_opt is not None
                    else ((a_rev / alloc_v) if abs(alloc_v) > 1e-12 else 1.0)
                )
                rec.update(
                    {
                        "price": eff_p,
                        "baseline_revenue": b_rev,
                        "allocated_revenue": a_rev,
                        "scenario_revenue": a_rev,
                        "revenue_delta": rev_d,
                        "delta_revenue": rev_d,
                        "revenue_delta_pct": rev_pct,
                    }
                )
                if has_cost:
                    b_gm_vec = (price_mat[:, t_idx] - cost_mat[:, t_idx]) * b_hat[:, t_idx]
                    a_gm_vec = (price_mat[:, t_idx] - cost_mat[:, t_idx]) * b_alloc[:, t_idx]
                    b_gm = (
                        float(b_gm_vec[b_idx_opt])
                        if is_bottom and b_idx_opt is not None
                        else float(s_row_n @ b_gm_vec)
                    )
                    a_gm = (
                        float(a_gm_vec[b_idx_opt])
                        if is_bottom and b_idx_opt is not None
                        else float(s_row_n @ a_gm_vec)
                    )
                    gm_d = a_gm - b_gm
                    gm_pct = (100.0 * gm_d / abs(b_gm)) if abs(b_gm) > 1e-12 else 0.0
                    eff_c = (
                        float(cost_mat[b_idx_opt, t_idx])
                        if is_bottom and b_idx_opt is not None
                        else (((a_rev - a_gm) / alloc_v) if abs(alloc_v) > 1e-12 else 0.0)
                    )
                    rec.update(
                        {
                            "unit_cost": eff_c,
                            "baseline_gross_margin": b_gm,
                            "allocated_gross_margin": a_gm,
                            "scenario_gross_margin": a_gm,
                            "gross_margin_delta": gm_d,
                            "delta_gross_margin": gm_d,
                            "gross_margin_delta_pct": gm_pct,
                        }
                    )

            records.append(rec)

    out_df = pd.DataFrame.from_records(records)

    # Optional inventory replenishment policy delta via diagnostics.compute_inventory_policy.
    if (include_inventory_impact or inventory_params is not None) and not out_df.empty:
        from ..diagnostics import compute_inventory_policy

        inv_kw: dict[str, Any] = {
            "lead_time": float(lead_time),
            "lead_time_std": float(lead_time_std),
            "service_level": service_level,
        }
        if inventory_params:
            inv_kw.update(dict(inventory_params))

        base_for_inv = out_df.copy()
        base_for_inv["yhat"] = base_for_inv["baseline_yhat"]
        hw_curr = 0.5 * (
            out_df["yhat_upper"].to_numpy(dtype=float) - out_df["yhat_lower"].to_numpy(dtype=float)
        )
        base_for_inv["yhat_lower"] = base_for_inv["baseline_yhat"] - hw_curr
        base_for_inv["yhat_upper"] = base_for_inv["baseline_yhat"] + hw_curr

        base_pol = compute_inventory_policy(base_for_inv, oof_df=oof_df, **inv_kw)
        alloc_pol = compute_inventory_policy(out_df, oof_df=oof_df, **inv_kw)

        base_inv_map = {str(r["ts_id"]): r for r in base_pol.to_dict(orient="records")}
        alloc_inv_map = {str(r["ts_id"]): r for r in alloc_pol.to_dict(orient="records")}

        b_rop: list[float] = []
        a_rop: list[float] = []
        d_rop: list[float] = []
        b_ss: list[float] = []
        a_ss: list[float] = []
        d_ss: list[float] = []
        b_q: list[float] = []
        a_q: list[float] = []
        d_q: list[float] = []

        for tid_val in out_df[ts_id_col].astype(str):
            br = base_inv_map.get(tid_val, {})
            ar = alloc_inv_map.get(tid_val, {})
            rop_0 = float(br.get("reorder_point", 0.0))
            rop_1 = float(ar.get("reorder_point", rop_0))
            ss_0 = float(br.get("safety_stock", 0.0))
            ss_1 = float(ar.get("safety_stock", ss_0))
            q_0 = float(br.get("recommended_order_qty", 0.0))
            q_1 = float(ar.get("recommended_order_qty", q_0))
            b_rop.append(rop_0)
            a_rop.append(rop_1)
            d_rop.append(rop_1 - rop_0)
            b_ss.append(ss_0)
            a_ss.append(ss_1)
            d_ss.append(ss_1 - ss_0)
            b_q.append(q_0)
            a_q.append(q_1)
            d_q.append(q_1 - q_0)

        out_df["baseline_reorder_point"] = b_rop
        out_df["allocated_reorder_point"] = a_rop
        out_df["scenario_reorder_point"] = a_rop
        out_df["delta_reorder_point"] = d_rop
        out_df["baseline_safety_stock"] = b_ss
        out_df["allocated_safety_stock"] = a_ss
        out_df["scenario_safety_stock"] = a_ss
        out_df["delta_safety_stock"] = d_ss
        out_df["baseline_order_qty"] = b_q
        out_df["allocated_order_qty"] = a_q
        out_df["scenario_order_qty"] = a_q
        out_df["delta_order_qty"] = d_q

    coh_err = float(np.max(np.abs(a_eq @ b_alloc_flat - c_eq)))
    target_eq_rhs = eq_rhs[n_lock_eq:]
    target_tot_val = float(np.sum(target_eq_rhs)) if target_eq_rhs else float(np.sum(c_eq))
    use_revenue_weights = bool(ctx.get("use_revenue_weights", False))
    if use_revenue_weights:
        y_base_metric = s_mat @ (b_hat * price_mat)
        y_alloc_metric = s_mat @ (b_alloc * price_mat)
    else:
        y_base_metric = y_base_all
        y_alloc_metric = y_alloc_all
    out_df.attrs["hierarchy_spec"] = resolved_spec
    out_df.attrs["target_node"] = eff_target_node
    out_df.attrs["target_total"] = target_tot_val
    out_df.attrs["coherence_max_abs_error"] = coh_err
    out_df.attrs["smoothness_weight"] = smooth_w
    if return_result:
        sum_df = summarize_goal_seek(out_df, ts_id_col=ts_id_col)
        return GoalSeekResult(
            allocations=out_df,
            summary=sum_df,
            target_node=eff_target_node,
            target_total=target_tot_val,
            baseline_total=float(np.sum(y_base_metric[target_node_idx, active_t_indices])),
            allocated_total=float(np.sum(y_alloc_metric[target_node_idx, active_t_indices])),
            coherence_max_abs_error=coh_err,
            active_bound_count=int(np.sum(out_df["bound_active"])),
            locked_count=int(np.sum(out_df["is_locked"])),
        )
    return out_df
