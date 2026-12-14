"""MCP handlers for ``build_auto_config`` and ``run_auto_forecast``."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from ..errors import ScaleForecastError
from .validation import resolve_safe_read_path, resolve_safe_write_path


def handle_auto_tool(
    name: str,
    args: dict[str, Any],
    *,
    allow_launch: bool,
    repo_root: Path,
) -> dict[str, Any]:
    """Execute Auto-Forecaster config compilation and bounded autofocus/evolution tools."""
    if name == "build_auto_config":
        import pandas as pd

        from .. import playground
        from ..autoforecast.blueprint import build_config as build_auto_cfg
        from ..benchmarks import BENCHMARK_NAMES, load_benchmark

        src_arg = str(
            args.get("benchmark") or args.get("source_table") or args.get("source", "playground")
        )
        n_series_bp = int(args.get("n_series", 4))
        horizon_auto = int(args.get("horizon", 14))
        tier_auto = str(args.get("tier", "wide_field"))
        where_auto = str(args.get("where", "auto"))
        goal_auto = str(args.get("goal", "accuracy"))
        max_wc = args.get("max_minutes") or args.get("max_wall_clock_minutes")
        max_usd_auto = args.get("max_usd")
        only_avail = bool(args.get("only_available_models", True))

        data_input: Any
        if src_arg == "playground":
            data_input = playground.sample_data(n_series=n_series_bp, with_exog=True)
        elif src_arg in BENCHMARK_NAMES:
            ds_bench = load_benchmark(src_arg, n_series=n_series_bp)
            data_input = ds_bench.panel_df
            if "horizon" not in args:
                horizon_auto = ds_bench.spec.horizon
        elif args.get("source_table"):
            data_input = str(args["source_table"])
        else:
            raw_cand = Path(src_arg).expanduser()
            looks_like_path = (
                "/" in src_arg
                or "\\" in src_arg
                or src_arg.startswith((".", "~"))
                or raw_cand.suffix.lower() in (".csv", ".parquet", ".json", ".txt", ".tsv")
                or raw_cand.exists()
                or (repo_root / src_arg).exists()
            )
            if looks_like_path:
                safe_read = resolve_safe_read_path(
                    src_arg,
                    repo_root=repo_root,
                    allowed_suffixes=frozenset({".csv", ".parquet"}),
                )
                data_input = (
                    pd.read_parquet(safe_read)
                    if safe_read.suffix.lower() == ".parquet"
                    else pd.read_csv(safe_read)
                )
            else:
                data_input = src_arg

        bp = build_auto_cfg(
            data_input,
            horizon=horizon_auto,
            tier=tier_auto,
            where=where_auto,
            goal=goal_auto,
            baselines=args.get("baselines", "auto"),
            holidays=args.get("holidays"),
            decision_metric=args.get("decision_metric"),
            n_folds=int(args["n_folds"]) if args.get("n_folds") is not None else None,
            allowed_families=args.get("allowed_families"),
            models=args.get("models"),
            include_models=args.get("include_models"),
            exclude_models=args.get("exclude_models"),
            max_minutes=float(max_wc) if max_wc is not None else None,
            max_usd=float(max_usd_auto) if max_usd_auto is not None else None,
            only_available_models=only_avail,
        )
        written_cfg_path: str | None = None
        if args.get("write_config_path"):
            safe_cfg_out = resolve_safe_write_path(
                str(args["write_config_path"]),
                repo_root=repo_root,
                allowed_suffixes=frozenset({".json"}),
            )
            written_cfg_path = str(bp.to_file(str(safe_cfg_out)))
        emitted_airflow_path: str | None = None
        if args.get("emit_airflow_path"):
            safe_dag_out = resolve_safe_write_path(
                str(args["emit_airflow_path"]),
                repo_root=repo_root,
                allowed_suffixes=frozenset({".py"}),
            )
            emitted_airflow_path = str(safe_dag_out)
            bp.emit_airflow_dag(
                written_cfg_path,
                out_path=emitted_airflow_path,
                autofocus=bool(args.get("autofocus", False)),
            )
        return {
            "run_id": bp.run_id,
            "tier": bp.tier,
            "where": bp.where,
            "goal": bp.goal,
            "estimated_minutes_p50": bp.estimated_minutes_p50,
            "estimated_minutes_p90": bp.estimated_minutes_p90,
            "duration_estimate": bp.duration_estimate.to_dict(),
            "profile_table": bp.profile_df().to_dict(orient="records"),
            "rationale": dict(bp.rationale),
            "explain": bp.explain(),
            "written_config_path": written_cfg_path,
            "emitted_airflow_path": emitted_airflow_path,
            "config": bp.config.model_dump(mode="json"),
        }

    if name in ("run_auto_forecast", "auto_forecast"):
        import pandas as pd

        from .. import playground
        from ..benchmarks import BENCHMARK_NAMES, load_benchmark
        from ..sdk import Forecaster

        where_run = str(args.get("where", "local"))
        evolve_target = args.get("evolve_target")
        evolve_from_run_ids = args.get("evolve_from_run_ids")
        evolve_backend = str(args.get("evolve_backend", "alphaevolve"))
        needs_cloud_evolve = bool(evolve_from_run_ids) or (
            bool(evolve_target) and evolve_backend.strip().lower() != "mock"
        )
        if (
            args.get("source_table") or where_run not in ("local", "auto") or needs_cloud_evolve
        ) and not allow_launch:
            return {
                "allowed": False,
                "message": (
                    "Cloud auto-forecast and managed evolution execution are locked by default. "
                    "Start the MCP server with `python -m scale_forecasting.mcp --allow-launch` "
                    "to submit cloud runs or billed evolution jobs."
                ),
            }
        if not allow_launch and where_run == "auto":
            where_run = "local"

        src_run = str(
            args.get("benchmark") or args.get("source_table") or args.get("source", "playground")
        )
        horizon_run = int(args.get("horizon", 14))
        tier_run = str(args.get("tier", "wide_field"))
        goal_run = str(args.get("goal", "accuracy"))
        autofocus_run = bool(args.get("autofocus", True))
        autofocus_mode_run = str(args.get("autofocus_mode", "dag"))
        max_passes_arg = args.get("max_passes")
        max_af_passes_run = int(args.get("max_autofocus_passes", 1))
        n_series_run = int(args.get("n_series", 3))

        panel_run: Any
        fut_run: pd.DataFrame | None = None
        if src_run == "playground":
            panel_run = playground.sample_data(n_series=n_series_run, with_exog=True)
        elif src_run in BENCHMARK_NAMES:
            ds_b = load_benchmark(src_run, n_series=n_series_run)
            panel_run = ds_b.df
            fut_run = ds_b.future_df if not ds_b.future_df.empty else None
            if "horizon" not in args:
                horizon_run = ds_b.spec.horizon
        elif args.get("source_table"):
            panel_run = str(args["source_table"])
        else:
            c_path = resolve_safe_read_path(
                src_run,
                repo_root=repo_root,
                allowed_suffixes=frozenset({".csv", ".parquet"}),
            )
            panel_run = (
                pd.read_parquet(c_path)
                if c_path.suffix.lower() == ".parquet"
                else pd.read_csv(c_path)
            )

        if evolve_target or evolve_from_run_ids:
            evolve_max_evals = int(args.get("evolve_max_evaluations", 10))
            evolve_model_name = str(args.get("evolve_model_name", "gemini-3.8-flash"))
            eff_target = str(evolve_target or "ensemble")
            ev_res = Forecaster.evolve(
                None if evolve_from_run_ids else panel_run,
                from_run_ids=list(evolve_from_run_ids) if evolve_from_run_ids else None,
                target=eff_target,
                backend=evolve_backend,
                tier=tier_run,
                where=where_run,
                horizon=horizon_run,
                max_evaluations=evolve_max_evals,
                model_name=evolve_model_name,
            )
            lb_records = (
                ev_res.leaderboard_df.to_dict(orient="records")
                if hasattr(ev_res, "leaderboard_df") and ev_res.leaderboard_df is not None
                else []
            )
            return {
                "target": ev_res.target,
                "backend_used": ev_res.backend_used,
                "model_name": getattr(ev_res, "model_name", evolve_model_name),
                "promoted": ev_res.promoted,
                "rejection_reason": ev_res.rejection_reason,
                "baseline_score": ev_res.baseline_score,
                "inner_cv_score": ev_res.inner_cv_score,
                "lockdown_baseline_score": ev_res.lockdown_baseline_score,
                "lockdown_candidate_score": ev_res.lockdown_candidate_score,
                "fva_pct": ev_res.fva_pct,
                "dm_pvalue": ev_res.dm_pvalue,
                "worst_decile_fva_pct": ev_res.worst_decile_fva_pct,
                "champion_code": ev_res.champion_code,
                "export_path": ev_res.export_path,
                "diagnostics": getattr(ev_res, "diagnostics", {}),
                "leaderboard": lb_records,
            }

        f_res = Forecaster.auto(
            panel_run,
            future_df=fut_run,
            horizon=horizon_run,
            tier=tier_run,
            where=where_run,
            goal=goal_run,
            baselines=args.get("baselines", "auto"),
            holidays=args.get("holidays"),
            decision_metric=args.get("decision_metric"),
            n_folds=int(args["n_folds"]) if args.get("n_folds") is not None else None,
            allowed_families=args.get("allowed_families"),
            models=args.get("models"),
            include_models=args.get("include_models"),
            exclude_models=args.get("exclude_models"),
            autofocus=autofocus_run,
            autofocus_mode=autofocus_mode_run,
            max_passes=int(max_passes_arg) if max_passes_arg is not None else None,
            max_autofocus_passes=max_af_passes_run if max_passes_arg is None else None,
            execute=True,
        )
        sess = f_res.auto_session
        if sess is None:
            raise ScaleForecastError("AutoForecastSession was not initialized.")
        preview = f_res.preview_next_loop()
        report_written: str | None = None
        if args.get("export_report_path"):
            safe_auto_rep = resolve_safe_write_path(
                str(args["export_report_path"]),
                repo_root=repo_root,
                allowed_suffixes=frozenset({".html", ".json"}),
            )
            report_written = str(f_res.export_report(str(safe_auto_rep)))
        ledger_records = f_res.autofocus_ledger_df().to_dict(orient="records")
        baseline_records = f_res.baseline_value_df().to_dict(orient="records")
        hierarchy_records = f_res.hierarchy_value_df().to_dict(orient="records")
        assess_records = f_res.practitioner_assessment_df().to_dict(orient="records")
        compare_records = f_res.compare_models().to_dict(orient="records")
        return {
            "run_id": sess.run_id,
            "tier": sess.blueprint.tier,
            "best_model": sess.best_model,
            "best_metric": sess.best_metric,
            "decision_metric": sess.decision_metric,
            "profile_table": f_res.profile_df().to_dict(orient="records"),
            "autofocus_ledger": ledger_records,
            "autofocus_passes": [dataclasses.asdict(p) for p in sess.passes],
            "baseline_value": baseline_records,
            "hierarchy_value": hierarchy_records,
            "practitioner_assessment": assess_records,
            "model_comparison": compare_records,
            "next_loop_preview": preview.to_dict(),
            "leaderboard": sess.leaderboard_df.to_dict(orient="records"),
            "sample_predictions": sess.predictions_df.head(10).to_dict(orient="records"),
            "report_path": report_written,
        }

    raise ValueError(f"Unknown auto tool: {name!r}")
