"""MCP handlers for ``inspect_registry``, ``review_run``, and ``launch_or_repair_run``."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from ..errors import ScaleForecastError
from ..registry.ids import make_run_id
from .validation import parse_run_config_input, resolve_safe_write_path

_MAX_REVIEW_RECORDS = 500


def handle_registry_tool(
    name: str,
    args: dict[str, Any],
    *,
    allow_launch: bool,
    repo_root: Path,
) -> dict[str, Any]:
    """Execute registry inspection, post-run review, and gated launch/repair MCP tools."""
    if name == "inspect_registry":
        from ..errors import require_extra
        from ..registry import ops, reads
        from ..settings import Settings

        require_extra("gcp", purpose="inspect_registry")
        settings = Settings.resolve()
        action = str(args.get("action", "doctor"))

        if action == "doctor":
            doc = ops.doctor(settings=settings)
            return {
                "action": "doctor",
                "registry": doc.registry,
                "artifact_root": doc.artifact_root,
                "healthy": doc.healthy,
                "missing_tables": list(doc.missing_tables),
                "tables": [dataclasses.asdict(t) for t in doc.tables],
                "views": list(doc.views),
                "live_runs": [{"run_id": r_id, "status": r_st} for r_id, r_st in doc.live_runs],
                "orphans": [dataclasses.asdict(p) for p in doc.orphans],
                "formatted_report": ops.format_doctor(doc),
            }

        if action == "recent_runs":
            limit = int(args.get("limit", 20))
            rows = reads.read_recent_runs(limit=limit, settings=settings)
            return {
                "action": "recent_runs",
                "dataset": settings.registry_dataset_ref,
                "count": len(rows),
                "runs": rows,
            }

        if action == "probe_run":
            from ..probes.reconcile import probe_run

            run_id = str(args.get("run_id") or "")
            if not run_id:
                raise ValueError("run_id is required for action='probe_run'")
            probe_rep = probe_run(run_id, job=args.get("job"), settings=settings)
            return {
                "action": "probe_run",
                "report": dataclasses.asdict(probe_rep),
            }

        if action == "retry_preview":
            from ..retry_run import config_for_run, format_retry_plan, retry_run

            run_id = str(args.get("run_id") or "")
            if not run_id:
                raise ValueError("run_id is required for action='retry_preview'")
            cfg = config_for_run(run_id, settings=settings)
            rep = retry_run(cfg, confirm=False, settings=settings)
            return {
                "action": "retry_preview",
                "run_id": rep.run_id,
                "executed": rep.executed,
                "submittable": rep.plan.submittable,
                "plan": dataclasses.asdict(rep.plan),
                "formatted_plan": format_retry_plan(rep.plan),
            }

        raise ValueError(f"Unknown inspect_registry action: {action!r}")

    if name == "review_run":
        from .. import review
        from ..errors import require_extra
        from ..settings import Settings

        rep_path_rev = args.get("export_report_path")
        safe_rep_path_rev = (
            resolve_safe_write_path(
                str(rep_path_rev),
                repo_root=repo_root,
                allowed_suffixes=frozenset({".html", ".htm", ".json"}),
            )
            if rep_path_rev
            else None
        )
        require_extra("gcp", purpose="review_run")
        settings = Settings.resolve()
        run_id = str(args["run_id"])
        rev = review.review_run(run_id, settings=settings)
        out: dict[str, Any] = {
            "run_id": rev.run_id,
            "status": rev.status,
            "n_series": rev.n_series,
            "decision_metric": rev.decision_metric,
            "best_overall": dataclasses.asdict(rev.best_overall) if rev.best_overall else None,
            "best_per_family": {k: dataclasses.asdict(v) for k, v in rev.best_per_family.items()},
            "ensemble_lift": [dataclasses.asdict(e) for e in rev.ensemble_lift],
        }
        if bool(args.get("include_leaderboard", True)):
            out["models"] = [dataclasses.asdict(m) for m in rev.models]
        if bool(args.get("include_calibration", True)):
            cal = review.calibration_report(run_id, settings=settings)
            out["calibration"] = dataclasses.asdict(cal)
        want_fva = bool(args.get("include_fva", False))
        want_decay = bool(args.get("include_horizon_decay", False))
        want_bias = bool(args.get("include_bias_report", False))
        want_exc = bool(args.get("include_exceptions", False))
        want_promo = bool(args.get("include_promo_elasticity", False))
        want_cs = bool(args.get("include_cold_start", False))
        inv_params_rev = args.get("inventory_params")
        want_inv = bool(args.get("include_inventory_policy", False)) or isinstance(
            inv_params_rev, dict
        )
        want_gs = bool(args.get("include_goal_seek", False)) or (
            args.get("target_total") is not None
        )
        want_trec = bool(args.get("reconcile_temporal", False))
        want_aci = bool(args.get("include_aci", False))
        want_traj = bool(args.get("include_trajectories", False))
        want_tail = bool(args.get("include_tail_risk", False))
        want_sim = bool(args.get("include_similarity", False))
        want_subs = bool(args.get("include_substitutes", False))
        want_trends = bool(args.get("include_emerging_trends", False))
        opt_inv_rev = args.get("optimize_inventory_params")
        opt_scen_rev = args.get("optimize_scenario_params")
        opt_clear_rev = args.get("optimize_clearance_params")
        want_clear = bool(args.get("include_clearance", False)) or isinstance(opt_clear_rev, dict)
        opt_cv_rev = args.get("optimize_contract_volume_params")
        want_cv = bool(args.get("include_contract_volume", False)) or isinstance(opt_cv_rev, dict)
        if (
            want_fva
            or want_decay
            or want_bias
            or want_exc
            or want_promo
            or want_cs
            or want_inv
            or want_gs
            or want_trec
            or want_aci
            or want_traj
            or want_tail
            or want_sim
            or want_subs
            or want_trends
            or want_clear
            or want_cv
            or isinstance(opt_inv_rev, dict)
            or isinstance(opt_scen_rev, dict)
            or rep_path_rev
        ):
            import pandas as pd

            from ..aci import compute_aci_df
            from ..clearance_optimizer import optimize_clearance, optimize_contract_volume
            from ..cold_start import cold_start_transfer_df
            from ..copula import compute_tail_risk, sample_trajectories
            from ..diagnostics import (
                compute_bias_report,
                compute_exceptions_queue,
                compute_fva,
                compute_horizon_decay,
                compute_inventory_policy,
                compute_promo_elasticity,
            )
            from ..goal_seek import allocate_target, summarize_goal_seek
            from ..inventory_optimizer import optimize_inventory_portfolio
            from ..registry.reads import read_oof, read_predictions
            from ..report import export_report
            from ..scenario_optimizer import optimize_scenario
            from ..similarity import (
                cluster_by_similarity_df,
                compute_similarity_matrix,
                detect_emerging_trends_df,
                recommend_substitutes_df,
            )
            from ..temporal_reconciliation import reconcile_temporal_forecasts

            oof_rows = read_oof(run_id, limit=20000, settings=settings)
            oof_df = pd.DataFrame.from_records(oof_rows) if oof_rows else pd.DataFrame()
            metric = rev.decision_metric or "wape"
            if want_fva:
                out["fva"] = compute_fva(oof_df, metric=metric).to_dict(orient="records")
            if want_decay:
                out["horizon_decay"] = compute_horizon_decay(oof_df, metric=metric).to_dict(
                    orient="records"
                )
            if want_bias:
                out["bias_report"] = compute_bias_report(oof_df).to_dict(orient="records")
            if want_exc:
                out["exceptions"] = compute_exceptions_queue(oof_df=oof_df, metric=metric).to_dict(
                    orient="records"
                )
            if want_promo and not oof_df.empty:
                hist_promo = oof_df.rename(
                    columns={
                        c: "ds"
                        for c in ("val_date", "forecast_date")
                        if c in oof_df.columns and "ds" not in oof_df.columns
                    }
                ).copy()
                if "y" not in hist_promo.columns and "y_true" in hist_promo.columns:
                    hist_promo["y"] = hist_promo["y_true"]
                out["promo_elasticity"] = compute_promo_elasticity(hist_promo).to_dict(
                    orient="records"
                )
            pred_df: pd.DataFrame | None = None
            if (
                want_inv
                or want_gs
                or want_trec
                or want_cs
                or want_aci
                or want_traj
                or want_tail
                or want_sim
                or want_subs
                or want_trends
                or want_clear
                or want_cv
                or isinstance(opt_inv_rev, dict)
                or isinstance(opt_scen_rev, dict)
                or rep_path_rev
            ):
                pred_rows = read_predictions(run_id, limit=20000, settings=settings)
                pred_df = pd.DataFrame.from_records(pred_rows) if pred_rows else pd.DataFrame()
            if want_clear and pred_df is not None and not pred_df.empty:
                clear_kw_rev = dict(opt_clear_rev) if isinstance(opt_clear_rev, dict) else {}
                clear_res_rev = optimize_clearance(
                    pred_df,
                    oof_df=oof_df if not oof_df.empty else None,
                    **clear_kw_rev,
                )
                out["clearance_optimization"] = {
                    "status": clear_res_rev.status,
                    "is_feasible": clear_res_rev.is_feasible,
                    "total_profit_lift": clear_res_rev.total_profit_lift,
                    "total_space_freed": clear_res_rev.total_space_freed,
                    "overall_sell_through_pct": clear_res_rev.overall_sell_through_pct,
                    "relaxation_hint": clear_res_rev.relaxation_hint,
                    "summary": clear_res_rev.summary_df.to_dict(orient="records"),
                    "schedule": clear_res_rev.schedule_df.head(20).to_dict(orient="records"),
                    "hierarchy_rollup": (
                        clear_res_rev.hierarchy_rollup_df.to_dict(orient="records")
                        if clear_res_rev.hierarchy_rollup_df is not None
                        else None
                    ),
                }
            if want_cv and pred_df is not None and not pred_df.empty:
                cv_kw_rev = dict(opt_cv_rev) if isinstance(opt_cv_rev, dict) else {}
                cv_res_rev = optimize_contract_volume(
                    pred_df,
                    oof_df=oof_df if not oof_df.empty else None,
                    **cv_kw_rev,
                )
                out["contract_volume_optimization"] = {
                    "status": cv_res_rev.status,
                    "is_feasible": cv_res_rev.is_feasible,
                    "baseline_portfolio_units": cv_res_rev.baseline_portfolio_units,
                    "optimal_portfolio_units": cv_res_rev.optimal_portfolio_units,
                    "target_contract_units": cv_res_rev.target_contract_units,
                    "achieved_tier_units": cv_res_rev.achieved_tier_units,
                    "rebate_earned": cv_res_rev.rebate_earned,
                    "shortfall_units": cv_res_rev.shortfall_units,
                    "cvar_shortfall_units": cv_res_rev.cvar_shortfall_units,
                    "net_value_lift": cv_res_rev.net_value_lift,
                    "relaxation_hint": cv_res_rev.relaxation_hint,
                    "summary": cv_res_rev.summary_df.to_dict(orient="records"),
                    "schedule": cv_res_rev.schedule_df.head(20).to_dict(orient="records"),
                    "hierarchy_rollup": (
                        cv_res_rev.hierarchy_rollup_df.to_dict(orient="records")
                        if cv_res_rev.hierarchy_rollup_df is not None
                        else None
                    ),
                }
            if want_sim or want_subs or want_trends:
                sim_m_rev = str(args.get("similarity_method", "hybrid"))
                sim_src = (
                    oof_df.rename(columns={"val_date": "ds", "y_true": "y"})
                    if not oof_df.empty
                    else (
                        pred_df.rename(columns={"forecast_date": "ds", "yhat": "y"})
                        if pred_df is not None and not pred_df.empty
                        else pd.DataFrame()
                    )
                )
                if not sim_src.empty:
                    rev_text_cols = (
                        [str(x) for x in args["text_cols"]]
                        if isinstance(args.get("text_cols"), list)
                        else None
                    )
                    rev_attr_cols = (
                        [str(x) for x in args["attribute_cols"]]
                        if isinstance(args.get("attribute_cols"), list)
                        else None
                    )
                    rev_hier_cols = (
                        [str(x) for x in args["hierarchy_cols"]]
                        if isinstance(args.get("hierarchy_cols"), list)
                        else None
                    )
                    sim_res_rev = None
                    if want_sim:
                        sim_res_rev = compute_similarity_matrix(
                            sim_src,
                            method=sim_m_rev,
                            text_cols=rev_text_cols,
                            attribute_cols=rev_attr_cols,
                            hierarchy_cols=rev_hier_cols,
                        )
                        sim_cl_rev = cluster_by_similarity_df(
                            sim_src, method=sim_m_rev, similarity_result=sim_res_rev
                        )
                        out["similarity"] = {
                            "method": sim_m_rev,
                            "pairs": sim_res_rev.pairs_df.head(20).to_dict(orient="records"),
                            "clusters": sim_cl_rev.to_dict(orient="records"),
                        }
                    if want_subs:
                        inv_recs_rev = args.get("inventory_records")
                        inv_df_rev = (
                            pd.DataFrame.from_records(inv_recs_rev)
                            if isinstance(inv_recs_rev, list) and inv_recs_rev
                            else None
                        )
                        out["substitutes"] = recommend_substitutes_df(
                            sim_src,
                            inventory_df=inv_df_rev,
                            method=sim_m_rev,
                            text_cols=rev_text_cols,
                            attribute_cols=rev_attr_cols,
                            hierarchy_cols=rev_hier_cols,
                            within_hierarchy_level=str(args["within_hierarchy_level"])
                            if args.get("within_hierarchy_level")
                            else None,
                            similarity_result=sim_res_rev,
                        ).to_dict(orient="records")
                    if want_trends:
                        out["emerging_trends"] = detect_emerging_trends_df(
                            sim_src,
                            method=sim_m_rev,
                            similarity_result=sim_res_rev,
                        ).to_dict(orient="records")
            if want_cs and pred_df is not None and not pred_df.empty:
                hist_cs = (
                    oof_df.rename(
                        columns={
                            "val_date": "ds",
                            "y_true": "y",
                        }
                    )
                    if not oof_df.empty
                    else pred_df.rename(columns={"forecast_date": "ds", "yhat": "y"})
                )
                cs_rev = cold_start_transfer_df(
                    hist_cs,
                    oof_df=oof_df if not oof_df.empty else None,
                )
                if not isinstance(cs_rev, pd.DataFrame):
                    raise ScaleForecastError("Expected DataFrame output from workbench helper.")
                out["cold_start_transfer"] = cs_rev.head(20).to_dict(orient="records")
            if want_inv and pred_df is not None:
                inv_kw_rev = dict(inv_params_rev) if isinstance(inv_params_rev, dict) else {}
                out["inventory_policy"] = compute_inventory_policy(
                    pred_df,
                    oof_df=oof_df if not oof_df.empty else None,
                    **inv_kw_rev,
                ).to_dict(orient="records")
            if isinstance(opt_inv_rev, dict) and pred_df is not None and not pred_df.empty:
                inv_opt_res = optimize_inventory_portfolio(
                    pred_df,
                    oof_df=oof_df if not oof_df.empty else None,
                    **opt_inv_rev,
                )
                if not isinstance(inv_opt_res, pd.DataFrame):
                    raise ScaleForecastError("Expected DataFrame output from workbench helper.")
                out["inventory_optimization"] = inv_opt_res.to_dict(orient="records")
            if isinstance(opt_scen_rev, dict) and pred_df is not None and not pred_df.empty:
                scen_opt_rev = optimize_scenario(
                    pred_df,
                    oof_df=oof_df if not oof_df.empty else None,
                    **opt_scen_rev,
                )
                scen_df_rev = (
                    scen_opt_rev.schedule_df
                    if hasattr(scen_opt_rev, "schedule_df")
                    else scen_opt_rev
                )
                out["scenario_optimization"] = scen_df_rev.head(20).to_dict(orient="records")
            if want_aci and pred_df is not None and not pred_df.empty:
                aci_res_rev = compute_aci_df(
                    oof_df if not oof_df.empty else pred_df,
                    predictions_df=pred_df,
                )
                if not isinstance(aci_res_rev, pd.DataFrame):
                    raise ScaleForecastError("Expected DataFrame output from workbench helper.")
                out["aci_coverage"] = aci_res_rev.head(20).to_dict(orient="records")
            if (want_traj or want_tail) and pred_df is not None and not pred_df.empty:
                cop_rev = str(args.get("copula_type", "gaussian"))
                traj_rev = sample_trajectories(
                    pred_df,
                    oof_df=oof_df if not oof_df.empty else None,
                    copula_type=cop_rev,
                    n_paths=100,
                )
                if not isinstance(traj_rev, pd.DataFrame):
                    raise ScaleForecastError("Expected DataFrame output from workbench helper.")
                if want_traj:
                    out["trajectories_sample"] = traj_rev.head(20).to_dict(orient="records")
                if want_tail:
                    tail_rev = compute_tail_risk(traj_rev)
                    if not isinstance(tail_rev, pd.DataFrame):
                        raise ScaleForecastError("Expected DataFrame output from workbench helper.")
                    out["tail_risk"] = tail_rev.to_dict(orient="records")
            if want_trec and pred_df is not None and not pred_df.empty:
                t_method_rev = str(args.get("temporal_reconciliation_method", "wls_struct"))
                trec_rev = reconcile_temporal_forecasts(
                    pred_df,
                    oof_df=oof_df if not oof_df.empty else None,
                    method=t_method_rev,
                )
                if not isinstance(trec_rev, pd.DataFrame):
                    raise ScaleForecastError("Expected DataFrame output from workbench helper.")
                out["temporal_reconciled_predictions"] = trec_rev.head(20).to_dict(orient="records")
            gs_df_rev: pd.DataFrame | None = None
            if want_gs and pred_df is not None and not pred_df.empty:
                raw_target_rev = args.get("target_total")
                eff_target_rev = (
                    raw_target_rev
                    if raw_target_rev is not None
                    else float(pd.to_numeric(pred_df["yhat"], errors="coerce").sum() * 1.15)
                )
                gs_res_rev = allocate_target(
                    pred_df,
                    target_total=eff_target_rev,
                    oof_df=oof_df if not oof_df.empty else None,
                )
                if not isinstance(gs_res_rev, pd.DataFrame):
                    raise ScaleForecastError("Expected DataFrame output from workbench helper.")
                gs_df_rev = gs_res_rev
                out["goal_seek"] = gs_df_rev.to_dict(orient="records")
                out["goal_seek_summary"] = summarize_goal_seek(gs_df_rev).to_dict(orient="records")
            if safe_rep_path_rev is not None and pred_df is not None:
                written_r = export_report(
                    {"run_id": run_id, "oof_df": oof_df, "predictions_df": pred_df},
                    str(safe_rep_path_rev),
                    metric=metric,
                    goal_seek_df=gs_df_rev,
                )
                out["report_path"] = str(written_r)
        return out

    if name == "launch_or_repair_run":
        action = str(args["action"])
        if not allow_launch:
            return {
                "allowed": False,
                "action": action,
                "message": (
                    "Cloud job submission and mutating registry repairs are locked by default. "
                    "Restart the MCP server with `python -m scale_forecasting.mcp "
                    "--allow-launch` or run the corresponding CLI command directly."
                ),
            }
        from .. import main as main_mod
        from ..errors import require_extra
        from ..probes.cancel import cancel_run
        from ..probes.settle import settle_run
        from ..registry import ops
        from ..retry_run import config_for_run, retry_run
        from ..settings import Settings

        require_extra("gcp", purpose=f"launch_or_repair_run ({action})")
        settings = Settings.resolve()
        force = bool(args.get("force", False))
        reason = str(args.get("reason", ""))

        if action == "run":
            if "config" not in args or args["config"] is None:
                raise ValueError("config is required for action='run'")
            cfg = parse_run_config_input(args["config"], repo_root)
            run_id = main_mod.run(
                cfg,
                settings=settings,
                force=force,
                n_series=args.get("n_series"),
            )
            return {"allowed": True, "action": "run", "run_id": run_id}

        if action == "retry":
            if args.get("config") is not None:
                cfg = parse_run_config_input(args["config"], repo_root)
            elif args.get("run_id"):
                cfg = config_for_run(str(args["run_id"]), settings=settings)
            else:
                raise ValueError("Either config or run_id is required for action='retry'")
            rep = retry_run(cfg, confirm=True, reason=reason, settings=settings)
            return {
                "allowed": True,
                "action": "retry",
                "run_id": rep.run_id,
                "executed": rep.executed,
                "plan": dataclasses.asdict(rep.plan),
                "outcome": dataclasses.asdict(rep.outcome) if rep.outcome else None,
            }

        if action == "settle":
            run_id = str(args.get("run_id") or "")
            if not run_id and args.get("config") is not None:
                run_id = make_run_id(parse_run_config_input(args["config"], repo_root))
            if not run_id:
                raise ValueError("Either run_id or config is required for action='settle'")
            s_rep = settle_run(
                run_id, job=args.get("job"), yes=True, reason=reason, settings=settings
            )
            return {
                "allowed": True,
                "action": "settle",
                "report": dataclasses.asdict(s_rep),
            }

        if action == "cancel":
            run_id = str(args.get("run_id") or "")
            if not run_id and args.get("config") is not None:
                run_id = make_run_id(parse_run_config_input(args["config"], repo_root))
            if not run_id:
                raise ValueError("Either run_id or config is required for action='cancel'")
            c_rep = cancel_run(
                run_id, job=args.get("job"), confirm=True, reason=reason, settings=settings
            )
            return {
                "allowed": True,
                "action": "cancel",
                "report": dataclasses.asdict(c_rep),
            }

        if action == "close_runs":
            closed = ops.close_runs(yes=True, settings=settings)
            return {
                "allowed": True,
                "action": "close_runs",
                "plan": dataclasses.asdict(closed),
            }

        raise ValueError(f"Unknown launch_or_repair_run action: {action!r}")

    raise ValueError(f"Unknown registry tool: {name!r}")
