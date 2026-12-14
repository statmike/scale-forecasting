"""MCP handlers for standalone workbench and prescriptive optimization tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import RunConfig
from ..errors import ScaleForecastError
from .validation import parse_run_config_input


def handle_workbench_tool(
    name: str,
    args: dict[str, Any],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Execute standalone elasticity, scenario, goal-seek, temporal, inventory, and clearance "
    "tools."""
    _ = repo_root
    if name == "promo_elasticity":
        import pandas as pd

        from ..elasticity import (
            PROMO_ELASTICITY_COLUMNS,
            compute_promo_elasticity_decomposition,
            make_confounded_promo_dgp,
            summarize_promo_elasticity,
        )

        records_arg = args.get("records")
        if isinstance(records_arg, list) and records_arg:
            el_input = pd.DataFrame.from_records(records_arg)
        else:
            el_input, _ = make_confounded_promo_dgp(
                n_series=int(args.get("n_series", 2)),
                n_days=int(args.get("n_days", 120)),
            )
        decomp_df = compute_promo_elasticity_decomposition(
            el_input,
            promo_col=args.get("promo_col"),
            price_col=args.get("price_col"),
        )
        sum_df = summarize_promo_elasticity(decomp_df)
        return {
            "status": "ok",
            "columns": list(PROMO_ELASTICITY_COLUMNS),
            "summary": sum_df.to_dict(orient="records"),
            "sample_rows": decomp_df.head(10).to_dict(orient="records"),
        }

    if name == "simulate_scenarios":
        import pandas as pd

        from .. import playground
        from ..scenarios import simulate_scenarios, summarize_scenarios

        records_arg = args.get("records")
        if isinstance(records_arg, list) and records_arg:
            sim_panel = pd.DataFrame.from_records(records_arg)
        else:
            sim_panel = playground.sample_data(
                n_series=int(args.get("n_series", 2)),
                with_exog=True,
            )
        models_arg = args.get("models") or ["regression_lags@monotone"]
        if args.get("config"):
            sim_cfg = parse_run_config_input(args["config"], repo_root)
        else:
            covs = [
                c for c in ("price", "promo", "price_index", "promo_flag") if c in sim_panel.columns
            ]
            sim_cfg = RunConfig.model_validate(
                {
                    "run_name": "mcp-scenarios",
                    "data": {
                        "source_table": "playground",
                        "horizon": int(args.get("horizon", 7)),
                        "freq": str(args.get("freq", "D")),
                    },
                    "features": {"future_covariates": covs},
                    "models": list(models_arg),
                    "ensemble": {"enabled": len(models_arg) >= 2},
                }
            )
        scen_map = args.get("scenarios") or {
            "price_cut_10pct": {
                ("price" if "price" in sim_panel.columns else "price_index"): "-10%"
            }
        }
        sim_df = simulate_scenarios(
            sim_panel,
            sim_cfg,
            scen_map,
            models=list(models_arg),
            price_col=args.get("price_col"),
            unit_cost=args.get("unit_cost"),
            include_inventory_impact=bool(args.get("include_inventory_impact", False)),
        )
        return {
            "status": "ok",
            "summary": summarize_scenarios(sim_df).to_dict(orient="records"),
            "sample_rows": sim_df.head(10).to_dict(orient="records"),
        }

    if name in ("allocate_target", "allocate_forecast_target"):
        import pandas as pd

        from .. import playground
        from ..goal_seek import GOAL_SEEK_COLUMNS, allocate_target, summarize_goal_seek

        records_gs = args.get("records") or args.get("predictions")
        if isinstance(records_gs, list) and records_gs:
            pred_gs = pd.DataFrame.from_records(records_gs)
            oof_gs = (
                pd.DataFrame.from_records(args["oof"])
                if isinstance(args.get("oof"), list) and args["oof"]
                else None
            )
        else:
            pg_gs = playground.run_model(
                str(args.get("model", "holtwinters")),
                horizon=int(args.get("horizon", 7)),
                backtest=True,
            )
            pred_gs = pg_gs.predictions.assign(
                ts_id=pg_gs.result.ts_id, model_type=pg_gs.result.model_type
            )
            oof_gs = (
                pg_gs.oof.assign(ts_id=pg_gs.result.ts_id, model_type=pg_gs.result.model_type)
                if pg_gs.oof is not None and not pg_gs.oof.empty
                else None
            )
        target_gs = args.get("target_total")
        if target_gs is None:
            target_gs = float(pd.to_numeric(pred_gs["yhat"], errors="coerce").sum() * 1.15)
        gs_out = allocate_target(
            pred_gs,
            target_total=target_gs,
            oof_df=oof_gs,
            weights=str(args.get("weights", "inverse_variance")),
            locked_nodes=args.get("locked_nodes") or args.get("locked_series"),
            bounds=args.get("bounds"),
            nonneg=bool(args.get("nonneg", args.get("non_negative", True))),
        )
        if not isinstance(gs_out, pd.DataFrame):
            raise ScaleForecastError("Expected DataFrame output from workbench helper.")
        return {
            "status": "ok",
            "columns": list(GOAL_SEEK_COLUMNS),
            "summary": summarize_goal_seek(gs_out).to_dict(orient="records"),
            "allocations": gs_out.to_dict(orient="records"),
        }

    if name == "temporal_reconcile":
        import pandas as pd

        from .. import playground
        from ..temporal_reconciliation import reconcile_temporal_forecasts

        records_tr = args.get("records") or args.get("predictions")
        method_tr = str(args.get("method", "wls_struct"))
        freq_tr = str(args.get("freq", "D"))
        if isinstance(records_tr, list) and records_tr:
            pred_tr = pd.DataFrame.from_records(records_tr)
            oof_tr = (
                pd.DataFrame.from_records(args["oof"])
                if isinstance(args.get("oof"), list) and args["oof"]
                else None
            )
            trec_out = reconcile_temporal_forecasts(
                pred_tr,
                oof_df=oof_tr,
                freq=freq_tr,
                method=method_tr,
                temporal_aggregations=args.get("aggregations"),
            )
        else:
            pg_tr = playground.run_model(
                str(args.get("model", "holtwinters")),
                horizon=int(args.get("horizon", 14)),
                backtest=True,
            )
            trec_out = pg_tr.temporal_reconcile_df(
                method=method_tr,
                aggregations=args.get("aggregations"),
            )
        if not isinstance(trec_out, pd.DataFrame):
            raise ScaleForecastError("Expected DataFrame output from workbench helper.")
        return {
            "status": "ok",
            "method": method_tr,
            "rows": trec_out.to_dict(orient="records"),
        }

    if name in ("optimize_inventory", "sf_optimize_inventory", "optimize_inventory_df"):
        import pandas as pd

        from .. import playground
        from ..inventory_optimizer import optimize_inventory_portfolio

        records_inv = args.get("records") or args.get("predictions")
        inv_kwargs = {
            k: v
            for k, v in args.items()
            if k
            not in (
                "records",
                "predictions",
                "oof",
                "trajectories",
                "model",
                "horizon",
            )
        }
        if isinstance(records_inv, list) and records_inv:
            pred_inv = pd.DataFrame.from_records(records_inv)
            oof_inv = (
                pd.DataFrame.from_records(args["oof"])
                if isinstance(args.get("oof"), list) and args["oof"]
                else None
            )
            traj_inv = (
                pd.DataFrame.from_records(args["trajectories"])
                if isinstance(args.get("trajectories"), list) and args["trajectories"]
                else None
            )
            inv_df_out = optimize_inventory_portfolio(
                pred_inv,
                oof_df=oof_inv,
                trajectories_df=traj_inv,
                **inv_kwargs,
            )
        else:
            pg_inv = playground.run_model(
                str(args.get("model", "holtwinters")),
                horizon=int(args.get("horizon", 14)),
                backtest=True,
            )
            inv_df_out = pg_inv.optimize_inventory_df(**inv_kwargs)
        if not isinstance(inv_df_out, pd.DataFrame):
            raise ScaleForecastError("Expected DataFrame output from workbench helper.")
        return {
            "status": "ok",
            "rows": inv_df_out.to_dict(orient="records"),
        }

    if name in ("optimize_scenario", "sf_optimize_scenario"):
        import pandas as pd

        from .. import playground
        from ..scenario_optimizer import optimize_scenario

        records_scen = args.get("records") or args.get("predictions")
        scen_kwargs = {
            k: v
            for k, v in args.items()
            if k
            not in (
                "records",
                "predictions",
                "history",
                "oof",
                "model",
                "horizon",
            )
        }
        if isinstance(records_scen, list) and records_scen:
            pred_scen = pd.DataFrame.from_records(records_scen)
            hist_scen = (
                pd.DataFrame.from_records(args["history"])
                if isinstance(args.get("history"), list) and args["history"]
                else None
            )
            oof_scen = (
                pd.DataFrame.from_records(args["oof"])
                if isinstance(args.get("oof"), list) and args["oof"]
                else None
            )
            scen_res_out = optimize_scenario(
                pred_scen,
                history_df=hist_scen,
                oof_df=oof_scen,
                **scen_kwargs,
            )
        else:
            pg_scen = playground.run_model(
                str(args.get("model", "holtwinters")),
                horizon=int(args.get("horizon", 14)),
                backtest=True,
            )
            scen_res_out = pg_scen.optimize_scenario(**scen_kwargs)
        sched_df: pd.DataFrame = (
            scen_res_out.schedule_df
            if hasattr(scen_res_out, "schedule_df")
            else pd.DataFrame(scen_res_out)
        )
        return {
            "status": "ok",
            "objective": getattr(
                scen_res_out, "objective", scen_kwargs.get("objective", "gross_profit")
            ),
            "optimal_total_gross_margin": getattr(scen_res_out, "optimal_total_gross_margin", None),
            "optimal_total_revenue": getattr(scen_res_out, "optimal_total_revenue", None),
            "optimal_total_units": getattr(scen_res_out, "optimal_total_units", None),
            "rows": sched_df.to_dict(orient="records"),
        }

    if name in (
        "optimize_inventory_clearance",
        "sf_optimize_inventory_clearance",
        "optimize_clearance_and_contracts",
        "optimize_clearance",
        "optimize_contract_volume",
        "optimize_assortment",
        "optimize_prepacks",
        "optimize_rebalancing",
    ):
        import pandas as pd

        from .. import playground
        from ..clearance_optimizer import (
            optimize_assortment,
            optimize_clearance,
            optimize_contract_volume,
        )
        from ..inventory_optimizer import optimize_prepacks, optimize_rebalancing

        if name == "optimize_contract_volume":
            eff_mode = "contract_volume"
        elif name == "optimize_assortment":
            eff_mode = "assortment"
        elif name == "optimize_prepacks":
            eff_mode = "prepacks"
        elif name == "optimize_rebalancing":
            eff_mode = "rebalancing"
        else:
            eff_mode = str(args.get("mode", "clearance"))
        records_cl = args.get("records") or args.get("predictions")
        hist_cl_raw = args.get("history")
        hist_cl = (
            pd.DataFrame.from_records(hist_cl_raw)
            if isinstance(hist_cl_raw, list) and hist_cl_raw
            else None
        )
        oof_cl_raw = args.get("oof")
        oof_cl = (
            pd.DataFrame.from_records(oof_cl_raw)
            if isinstance(oof_cl_raw, list) and oof_cl_raw
            else None
        )
        traj_cl_raw = args.get("trajectories")
        traj_cl = (
            pd.DataFrame.from_records(traj_cl_raw)
            if isinstance(traj_cl_raw, list) and traj_cl_raw
            else None
        )
        elast_cl_raw = args.get("elasticity_records")
        elast_cl = (
            pd.DataFrame.from_records(elast_cl_raw)
            if isinstance(elast_cl_raw, list) and elast_cl_raw
            else None
        )
        if isinstance(records_cl, list) and records_cl:
            input_df = pd.DataFrame.from_records(records_cl)
        else:
            input_df = playground.sample_data(
                n_series=int(args.get("n_series", 3)),
                with_exog=True,
            )
            if hist_cl is None:
                hist_cl = input_df

        common_kw: dict[str, Any] = {
            "history_df": hist_cl,
            "oof_df": oof_cl,
            "elasticity_df": elast_cl,
            "covariate_cols": args.get("covariate_cols"),
            "model_type": args.get("model_type"),
            "reconciliation_method": args.get("reconciliation_method"),
            "prefer_reconciled": bool(args.get("prefer_reconciled", True)),
            "hierarchy_cols": args.get("hierarchy_cols"),
            "base_price": args.get("base_price", 20.0),
            "unit_cost": args.get("unit_cost", 8.0),
            "initial_inventory": args.get("initial_inventory"),
            "price_elasticity": args.get("price_elasticity"),
            "use_digital_twin_elasticity": bool(args.get("use_digital_twin_elasticity", True)),
            "horizon": int(args.get("horizon", 14)),
        }
        if args.get("discount_ladder") is not None:
            common_kw["discount_ladder"] = list(args["discount_ladder"])

        if eff_mode == "assortment":
            as_res = optimize_assortment(
                input_df,
                history_df=hist_cl,
                oof_df=oof_cl,
                max_skus=(int(args["max_skus"]) if args.get("max_skus") is not None else None),
                max_shelf_space=(
                    float(args["max_shelf_space"])
                    if args.get("max_shelf_space") is not None
                    else None
                ),
                base_price=args.get("base_price", 20.0),
                unit_cost=args.get("unit_cost", 8.0),
                walk_rate=args.get("walk_rate"),
                hierarchy_cols=args.get("hierarchy_cols"),
                model_type=args.get("model_type"),
                reconciliation_method=args.get("reconciliation_method"),
                prefer_reconciled=bool(args.get("prefer_reconciled", True)),
                horizon=int(args.get("horizon", 14)),
            )
            return {
                "mode": "assortment",
                "status": as_res.status,
                "is_feasible": as_res.is_feasible,
                "total_candidate_skus": as_res.total_candidate_skus,
                "retained_skus": as_res.retained_skus,
                "delisted_skus": as_res.delisted_skus,
                "baseline_category_units": as_res.baseline_category_units,
                "post_assortment_units": as_res.post_assortment_units,
                "transferred_units": as_res.transferred_units,
                "lost_walk_units": as_res.lost_walk_units,
                "category_retention_pct": as_res.category_retention_pct,
                "mean_walk_rate": as_res.mean_walk_rate,
                "baseline_net_profit": as_res.baseline_net_profit,
                "optimal_net_profit": as_res.optimal_net_profit,
                "net_profit_lift": as_res.net_profit_lift,
                "shelf_space_used": as_res.shelf_space_used,
                "relaxation_hint": as_res.relaxation_hint,
                "assortment": as_res.assortment_df.to_dict(orient="records"),
                "transference": as_res.transference_df.to_dict(orient="records"),
            }

        if eff_mode == "prepacks":
            pp_res = optimize_prepacks(
                input_df,
                history_df=hist_cl,
                prepacks=args.get("prepacks"),
                initial_inventory=args.get("initial_inventory", 0.0) or 0.0,
                unit_cost=1.0 if args.get("unit_cost") is None else float(args["unit_cost"]),
            )
            return {
                "mode": "prepacks",
                "status": pp_res.status,
                "is_feasible": pp_res.is_feasible,
                "total_demand_units": pp_res.total_demand_units,
                "total_allocated_units": pp_res.total_allocated_units,
                "total_under_units": pp_res.total_under_units,
                "total_over_units": pp_res.total_over_units,
                "fill_rate": pp_res.fill_rate,
                "size_curve_l1_error": pp_res.size_curve_l1_error,
                "total_cost": pp_res.total_cost,
                "relaxation_hint": pp_res.relaxation_hint,
                "allocation": pp_res.allocation_df.to_dict(orient="records"),
                "pack_orders": pp_res.pack_orders_df.to_dict(orient="records"),
                "size_curves": pp_res.size_curves_df.to_dict(orient="records"),
            }

        if eff_mode == "rebalancing":
            rb_res = optimize_rebalancing(
                input_df,
                oof_df=oof_cl,
                initial_inventory=args.get("initial_inventory"),
                transfer_cost=args.get("transfer_cost", 2.5),
                max_transfer_lead_time=float(args.get("max_transfer_lead_time", 5.0)),
            )
            return {
                "mode": "rebalancing",
                "status": rb_res.status,
                "is_feasible": rb_res.is_feasible,
                "total_transferred_units": rb_res.total_transferred_units,
                "total_transfer_cost": rb_res.total_transfer_cost,
                "stockout_units_avoided": rb_res.stockout_units_avoided,
                "baseline_network_cost": rb_res.baseline_network_cost,
                "optimal_network_cost": rb_res.optimal_network_cost,
                "net_cost_savings": rb_res.net_cost_savings,
                "relaxation_hint": rb_res.relaxation_hint,
                "transfers": rb_res.transfers_df.to_dict(orient="records"),
                "node_summary": rb_res.node_summary_df.to_dict(orient="records"),
            }

        if eff_mode == "contract_volume":
            raw_tiers = args.get("contract_tiers")
            tiers_arg: Any = None
            if isinstance(raw_tiers, list):
                tiers_arg = [
                    (float(pair[0]), float(pair[1]))
                    for pair in raw_tiers
                    if isinstance(pair, (list, tuple)) and len(pair) >= 2
                ]
            elif isinstance(raw_tiers, dict):
                tiers_arg = {float(k): float(v) for k, v in raw_tiers.items()}
            cv_res = optimize_contract_volume(
                input_df,
                trajectories_df=traj_cl,
                contract_tiers=tiers_arg,
                min_contract_volume=(
                    float(args["min_contract_volume"])
                    if args.get("min_contract_volume") is not None
                    else None
                ),
                shortfall_penalty_per_unit=float(args.get("shortfall_penalty_per_unit", 5.0)),
                risk_aversion_lambda=float(args.get("risk_aversion_lambda", 0.25)),
                cvar_alpha=float(args.get("cvar_alpha", 0.90)),
                **common_kw,
            )
            return {
                "mode": "contract_volume",
                "status": cv_res.status,
                "is_feasible": cv_res.is_feasible,
                "baseline_portfolio_units": cv_res.baseline_portfolio_units,
                "optimal_portfolio_units": cv_res.optimal_portfolio_units,
                "target_contract_units": cv_res.target_contract_units,
                "achieved_tier_units": cv_res.achieved_tier_units,
                "rebate_earned": cv_res.rebate_earned,
                "shortfall_units": cv_res.shortfall_units,
                "shortfall_penalty": cv_res.shortfall_penalty,
                "cvar_shortfall_units": cv_res.cvar_shortfall_units,
                "baseline_net_value": cv_res.baseline_net_value,
                "optimal_net_value": cv_res.optimal_net_value,
                "net_value_lift": cv_res.net_value_lift,
                "relaxation_hint": cv_res.relaxation_hint,
                "summary": cv_res.summary_df.to_dict(orient="records"),
                "schedule": cv_res.schedule_df.head(30).to_dict(orient="records"),
                "hierarchy_rollup": (
                    cv_res.hierarchy_rollup_df.to_dict(orient="records")
                    if cv_res.hierarchy_rollup_df is not None
                    else None
                ),
            }

        cl_res = optimize_clearance(
            input_df,
            expiry_step=args.get("expiry_step"),
            monotone_markdown=bool(args.get("monotone_markdown", True)),
            salvage_value=args.get("salvage_value", 2.0),
            spoilage_cost=args.get("spoilage_cost", 0.0),
            target_sell_through_pct=args.get("target_sell_through_pct"),
            unit_volume=args.get("unit_volume", 1.0),
            target_space_freed=(
                float(args["target_space_freed"])
                if args.get("target_space_freed") is not None
                else None
            ),
            reclaim_by_step=(
                int(args["reclaim_by_step"]) if args.get("reclaim_by_step") is not None else None
            ),
            cannibalization_penalty=float(args.get("cannibalization_penalty", 0.15)),
            **common_kw,
        )
        return {
            "mode": "clearance",
            "status": cl_res.status,
            "is_feasible": cl_res.is_feasible,
            "total_baseline_profit": cl_res.total_baseline_profit,
            "total_optimal_profit": cl_res.total_optimal_profit,
            "total_profit_lift": cl_res.total_profit_lift,
            "total_space_freed": cl_res.total_space_freed,
            "target_space_freed": cl_res.target_space_freed,
            "overall_sell_through_pct": cl_res.overall_sell_through_pct,
            "relaxation_hint": cl_res.relaxation_hint,
            "summary": cl_res.summary_df.to_dict(orient="records"),
            "schedule": cl_res.schedule_df.head(30).to_dict(orient="records"),
            "hierarchy_rollup": (
                cl_res.hierarchy_rollup_df.to_dict(orient="records")
                if cl_res.hierarchy_rollup_df is not None
                else None
            ),
        }

    raise ValueError(f"Unknown workbench tool: {name!r}")
