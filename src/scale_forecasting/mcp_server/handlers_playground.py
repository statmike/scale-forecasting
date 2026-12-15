"""MCP handler for offline ``run_playground`` execution and workbench enrichments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..errors import MissingExtraError
from ..models import get_model
from .validation import resolve_safe_write_path


def handle_playground_tool(
    name: str,
    args: dict[str, Any],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Execute ``run_playground`` with optional bakeoff, scenarios, and prescriptive optimizers."""
    if name == "run_playground":
        from .. import playground

        models_list = args.get("models")
        default_model = (
            str(models_list[0]) if isinstance(models_list, list) and models_list else "holtwinters"
        )
        model_name = str(args.get("model", default_model))
        horizon = int(args.get("horizon", 14))
        n_series = int(args.get("n_series", 3))
        backtest = bool(args.get("backtest", True))

        mcls = get_model(model_name)
        if mcls.runtime != "python":
            raise ValueError(
                f"Model {model_name!r} uses runtime={mcls.runtime!r} and cannot run in the "
                "offline Python playground. Choose a Python model or use `plan_execution`."
            )
        if not mcls.is_available():
            ext = mcls.optional_extra or "models"
            raise MissingExtraError(
                f"Model {model_name!r} requires package {mcls.package!r} from extra [{ext}]. "
                f'Install with: pip install "scale-forecasting[{ext}]"'
            )

        scenarios_arg = args.get("scenarios")
        price_col = args.get("price_col")
        unit_cost_arg = args.get("unit_cost")
        inc_inv_impact = bool(args.get("include_inventory_impact", False))
        inc_promo_elast = bool(args.get("include_promo_elasticity", False))
        opt_scen_params = args.get("optimize_scenario_params")
        opt_clear_pg = args.get("optimize_clearance_params")
        opt_cv_pg = args.get("optimize_contract_volume_params")
        with_exog = bool(
            scenarios_arg
            or price_col
            or inc_promo_elast
            or isinstance(opt_scen_params, dict)
            or bool(args.get("include_clearance", False))
            or isinstance(opt_clear_pg, dict)
            or bool(args.get("include_contract_volume", False))
            or isinstance(opt_cv_pg, dict)
        )
        panel = playground.sample_data(n_series=n_series, with_exog=with_exog)
        if bool(args.get("include_aci", False)) and not backtest:
            backtest = True
        n_folds_arg = args.get("n_folds")
        eff_n_folds = int(n_folds_arg) if n_folds_arg is not None else 3
        if isinstance(models_list, list) and len(models_list) > 1 and "model" not in args:
            bo_models = [str(m) for m in models_list]
            for bm in bo_models:
                bm_cls = get_model(bm)
                if bm_cls.runtime != "python":
                    raise ValueError(
                        f"Model {bm!r} uses runtime={bm_cls.runtime!r} and cannot run offline."
                    )
                if not bm_cls.is_available():
                    ext = bm_cls.optional_extra or "models"
                    raise MissingExtraError(f"Model {bm!r} requires extra [{ext}].")
            bo = playground.bakeoff(
                data=panel,
                models=bo_models,
                horizon=horizon,
                n_folds=eff_n_folds if backtest else 1,
                with_exog=with_exog,
            )
            champ = (
                str(bo.leaderboard.iloc[0]["model"]) if not bo.leaderboard.empty else bo_models[0]
            )
            bo_runs = getattr(bo, "runs", None)
            if isinstance(bo_runs, dict) and bo_runs:
                run = bo_runs[champ] if champ in bo_runs else next(iter(bo_runs.values()))
            else:
                run = playground.run_model(
                    champ,
                    data=panel,
                    horizon=horizon,
                    backtest=backtest,
                    with_exog=with_exog,
                )
        else:
            run = playground.run_model(
                model_name,
                data=panel,
                horizon=horizon,
                backtest=backtest,
                with_exog=with_exog,
            )
        summary_text = playground.summarize(run)
        res = run.result
        sample_preds: list[dict[str, Any]] = []
        if not res.predictions.empty:
            head_df = res.predictions.head(5).copy()
            head_df["ts_id"] = res.ts_id
            sample_preds = [
                {str(k): v for k, v in row.items()} for row in head_df.to_dict(orient="records")
            ]
        metrics_clean = {k: float(v) for k, v in res.metrics.items() if v is not None and v == v}
        out_pg: dict[str, Any] = {
            "model": model_name,
            "family": mcls.family,
            "ts_id": res.ts_id,
            "status": res.status,
            "n_series_in_panel": n_series,
            "horizon": horizon,
            "backtest": backtest,
            "demand_profile": res.demand_profile,
            "metrics": metrics_clean,
            "summary": summary_text,
            "sample_predictions": sample_preds,
        }
        if bool(args.get("include_fva", False)) and res.oof is not None and not res.oof.empty:
            from ..diagnostics import compute_fva

            oof_fva = res.oof.assign(ts_id=res.ts_id, model_type=res.model_type)
            out_pg["fva"] = compute_fva(oof_fva).to_dict(orient="records")
        if scenarios_arg and isinstance(scenarios_arg, dict):
            from ..scenarios import simulate_scenarios, summarize_scenarios

            cfg_pg = playground.build_config(
                model_name, horizon=horizon, backtest=backtest, with_exog=True
            )
            sim_df = simulate_scenarios(
                run.series,
                cfg_pg,
                scenarios_arg,
                models=[model_name],
                price_col=str(price_col) if price_col else None,
                unit_cost=unit_cost_arg,
                include_inventory_impact=inc_inv_impact,
            )
            out_pg["scenario_summary"] = summarize_scenarios(sim_df).to_dict(orient="records")
        if inc_promo_elast:
            out_pg["promo_elasticity"] = run.promo_elasticity_df(summary=True).to_dict(
                orient="records"
            )
        inv_params_pg = args.get("inventory_params")
        if bool(args.get("include_inventory_policy", False)) or isinstance(inv_params_pg, dict):
            inv_kw_pg = dict(inv_params_pg) if isinstance(inv_params_pg, dict) else {}
            out_pg["inventory_policy"] = run.inventory_policy_df(**inv_kw_pg).to_dict(
                orient="records"
            )
        if bool(args.get("reconcile_temporal", False)):
            t_method_pg = str(args.get("temporal_reconciliation_method", "wls_struct"))
            trec_pg = run.temporal_reconcile_df(method=t_method_pg)
            out_pg["temporal_reconciled_predictions"] = trec_pg.head(10).to_dict(orient="records")
        gs_df_pg = None
        if bool(args.get("include_goal_seek", False)) or args.get("target_total") is not None:
            from ..goal_seek import summarize_goal_seek

            raw_target_pg = args.get("target_total")
            eff_target_pg = (
                raw_target_pg
                if raw_target_pg is not None
                else float(run.predictions["yhat"].sum() * 1.15)
            )
            gs_df_pg = run.allocate_target(target_total=eff_target_pg)
            out_pg["goal_seek"] = gs_df_pg.to_dict(orient="records")
            out_pg["goal_seek_summary"] = summarize_goal_seek(gs_df_pg).to_dict(orient="records")
        cs_df_pg = None
        if bool(args.get("include_cold_start", False)):
            cs_arch_pg = str(args.get("cold_start_archetype") or "auto")
            cs_df_pg = run.cold_start_transfer_df(
                donor_pool_df=panel if len(panel["ts_id"].unique()) > 1 else None,
                method=cs_arch_pg,
            )
            out_pg["cold_start_transfer"] = cs_df_pg.head(10).to_dict(orient="records")
        aci_df_pg = None
        if bool(args.get("include_aci", False)):
            aci_df_pg = run.aci_df()
            out_pg["aci_coverage"] = aci_df_pg.head(10).to_dict(orient="records")
        copula_pg = str(args.get("copula_type", "gaussian"))
        n_traj_pg = int(args.get("n_trajectories", 50))
        traj_df_pg = None
        if bool(args.get("include_trajectories", False)) or bool(
            args.get("include_tail_risk", False)
        ):
            traj_df_pg = run.sample_trajectories(
                n_paths=n_traj_pg,
                copula_type=copula_pg,
            )
            if bool(args.get("include_trajectories", False)):
                out_pg["trajectories_sample"] = traj_df_pg.head(10).to_dict(orient="records")
        tail_df_pg = None
        if bool(args.get("include_tail_risk", False)):
            tail_df_pg = run.tail_risk_df(
                trajectories_df=traj_df_pg,
                copula_type=copula_pg,
                n_paths=n_traj_pg,
            )
            out_pg["tail_risk"] = tail_df_pg.to_dict(orient="records")
        opt_inv_params_pg = args.get("optimize_inventory_params")
        inv_opt_df_pg = None
        if isinstance(opt_inv_params_pg, dict):
            inv_opt_df_pg = run.optimize_inventory_df(**opt_inv_params_pg)
            out_pg["inventory_optimization"] = inv_opt_df_pg.to_dict(orient="records")
        scen_opt_df_pg = None
        if isinstance(opt_scen_params, dict):
            scen_opt_res_pg = run.optimize_scenario(**opt_scen_params)
            scen_opt_df_pg = (
                scen_opt_res_pg.schedule_df
                if hasattr(scen_opt_res_pg, "schedule_df")
                else scen_opt_res_pg
            )
            out_pg["scenario_optimization"] = scen_opt_df_pg.head(15).to_dict(orient="records")
        subs_df_pg = None
        trends_df_pg = None
        want_sim_pg = bool(args.get("include_similarity", False))
        want_subs_pg = bool(args.get("include_substitutes", False))
        want_trends_pg = bool(args.get("include_emerging_trends", False))
        sim_m_pg = str(args.get("similarity_method", "hybrid"))
        inv_recs_pg = args.get("inventory_records")
        inv_df_pg = None
        if isinstance(inv_recs_pg, list) and inv_recs_pg:
            import pandas as pd

            inv_df_pg = pd.DataFrame.from_records(inv_recs_pg)
        if want_sim_pg:
            sim_df_pg = run.similarity_df(
                method=sim_m_pg,
                text_cols=args.get("text_cols"),
                attribute_cols=args.get("attribute_cols"),
                hierarchy_cols=args.get("hierarchy_cols"),
                within_hierarchy_level=args.get("within_hierarchy_level"),
            )
            sim_cl_pg = run.similarity_clusters_df(
                method=sim_m_pg,
                text_cols=args.get("text_cols"),
                attribute_cols=args.get("attribute_cols"),
                hierarchy_cols=args.get("hierarchy_cols"),
            )
            out_pg["similarity"] = {
                "method": sim_m_pg,
                "pairs": sim_df_pg.head(15).to_dict(orient="records"),
                "clusters": sim_cl_pg.to_dict(orient="records"),
            }
        if want_subs_pg:
            subs_df_pg = run.recommend_substitutes_df(
                inventory_df=inv_df_pg,
                method=sim_m_pg,
                text_cols=args.get("text_cols"),
                attribute_cols=args.get("attribute_cols"),
                hierarchy_cols=args.get("hierarchy_cols"),
                within_hierarchy_level=args.get("within_hierarchy_level"),
            )
            out_pg["substitutes"] = subs_df_pg.head(15).to_dict(orient="records")
        if want_trends_pg:
            trends_df_pg = run.emerging_trends_df(
                method=sim_m_pg,
                text_cols=args.get("text_cols"),
                attribute_cols=args.get("attribute_cols"),
                hierarchy_cols=args.get("hierarchy_cols"),
            )
            out_pg["emerging_trends"] = trends_df_pg.to_dict(orient="records")
        if bool(args.get("include_clearance", False)) or isinstance(opt_clear_pg, dict):
            clear_kw_pg = dict(opt_clear_pg) if isinstance(opt_clear_pg, dict) else {}
            clear_res_pg = run.optimize_clearance(**clear_kw_pg)
            out_pg["clearance_optimization"] = {
                "status": clear_res_pg.status,
                "is_feasible": clear_res_pg.is_feasible,
                "total_profit_lift": clear_res_pg.total_profit_lift,
                "total_space_freed": clear_res_pg.total_space_freed,
                "overall_sell_through_pct": clear_res_pg.overall_sell_through_pct,
                "relaxation_hint": clear_res_pg.relaxation_hint,
                "summary": clear_res_pg.summary_df.to_dict(orient="records"),
                "schedule": clear_res_pg.schedule_df.head(15).to_dict(orient="records"),
                "hierarchy_rollup": (
                    clear_res_pg.hierarchy_rollup_df.to_dict(orient="records")
                    if clear_res_pg.hierarchy_rollup_df is not None
                    else None
                ),
            }
        if bool(args.get("include_contract_volume", False)) or isinstance(opt_cv_pg, dict):
            cv_kw_pg = dict(opt_cv_pg) if isinstance(opt_cv_pg, dict) else {}
            cv_res_pg = run.optimize_contract_volume(**cv_kw_pg)
            out_pg["contract_volume_optimization"] = {
                "status": cv_res_pg.status,
                "is_feasible": cv_res_pg.is_feasible,
                "baseline_portfolio_units": cv_res_pg.baseline_portfolio_units,
                "optimal_portfolio_units": cv_res_pg.optimal_portfolio_units,
                "target_contract_units": cv_res_pg.target_contract_units,
                "achieved_tier_units": cv_res_pg.achieved_tier_units,
                "rebate_earned": cv_res_pg.rebate_earned,
                "shortfall_units": cv_res_pg.shortfall_units,
                "cvar_shortfall_units": cv_res_pg.cvar_shortfall_units,
                "net_value_lift": cv_res_pg.net_value_lift,
                "relaxation_hint": cv_res_pg.relaxation_hint,
                "summary": cv_res_pg.summary_df.to_dict(orient="records"),
                "schedule": cv_res_pg.schedule_df.head(15).to_dict(orient="records"),
                "hierarchy_rollup": (
                    cv_res_pg.hierarchy_rollup_df.to_dict(orient="records")
                    if cv_res_pg.hierarchy_rollup_df is not None
                    else None
                ),
            }
        rep_path = args.get("export_report_path")
        if rep_path:
            safe_rep = resolve_safe_write_path(
                str(rep_path), repo_root=repo_root, allowed_suffixes=frozenset({".html", ".json"})
            )
            written = run.export_report(
                str(safe_rep),
                goal_seek_df=gs_df_pg,
                aci_df=aci_df_pg,
                tail_risk_df=tail_df_pg,
                cold_start_df=cs_df_pg,
                inventory_opt_df=inv_opt_df_pg,
                scenario_opt_df=scen_opt_df_pg,
            )
            out_pg["report_path"] = str(written)
        return out_pg

    raise ValueError(f"Unknown playground tool: {name!r}")
