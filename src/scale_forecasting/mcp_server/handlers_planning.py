"""MCP handler for ``plan_execution`` (dry-run, Airflow emission, feasibility, quota, stage)."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Any

from ..dag import plan_dag
from ..registry.ids import make_run_id
from .validation import parse_run_config_input, resolve_safe_write_path

logger = logging.getLogger(__name__)


def handle_planning_tool(
    name: str,
    args: dict[str, Any],
    *,
    allow_launch: bool,
    repo_root: Path,
) -> dict[str, Any]:
    """Execute ``plan_execution`` across dry-run, Airflow, feasibility, quota, and staging."""
    if name == "plan_execution":
        from .. import airflow_emit, launch_plan

        cfg = parse_run_config_input(args["config"], repo_root)
        mode = str(args.get("mode", "dry_run"))
        force = bool(args.get("force", False))

        if mode == "emit_airflow":
            with_retry = bool(args.get("with_retry", False))
            run_id = make_run_id(cfg)
            config_uri = f"gs://<warehouse>/staging/{run_id}/config.json"
            dag_src = airflow_emit.emit_airflow_dag(cfg, config_uri, with_retry=with_retry)
            emit_out = args.get("emit_out")
            written_path: str | None = None
            if emit_out:
                out_p = resolve_safe_write_path(
                    str(emit_out), repo_root=repo_root, allowed_suffixes=frozenset({".py"})
                )
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(dag_src, encoding="utf-8")
                written_path = str(out_p)
            return {
                "mode": "emit_airflow",
                "run_id": run_id,
                "with_retry": with_retry,
                "written_path": written_path,
                "dag_source": dag_src,
            }

        if mode == "dry_run":
            plan = launch_plan.plan_run(cfg, force=force)
            return {
                "mode": "dry_run",
                "run_id": plan.run_id,
                "python_runtime": plan.python_runtime,
                "python_models": plan.python_models,
                "bq_models": plan.bq_models,
                "fanout": dataclasses.asdict(plan.fanout),
                "duration_estimate": (
                    plan.duration_estimate.to_dict() if plan.duration_estimate is not None else None
                ),
                "staged": plan.staged,
                "config_uri": plan.config_uri,
                "idempotency": dataclasses.asdict(plan.idempotency),
                "nodes": [dataclasses.asdict(n) for n in plan.nodes],
                "commands": (
                    {k: dataclasses.asdict(v) for k, v in plan.commands.items()}
                    if plan.commands
                    else None
                ),
            }

        if mode == "feasibility":
            import re

            from ..profiling.duration import predict_run_duration

            lines = launch_plan.feasibility_report(cfg)
            parsed_n: int | None = None
            parsed_obs: float | None = None
            parsed_bq_bytes: int | None = None
            byte_units = {
                "B": 1,
                "KiB": 1024,
                "MiB": 1024**2,
                "GiB": 1024**3,
                "TiB": 1024**4,
            }
            for line in lines:
                text = str(line)
                m_n = re.match(r"^feasibility:\s+(\d+)\s+series\b", text)
                if m_n:
                    parsed_n = int(m_n.group(1))
                m_obs = re.search(r"median_obs=([0-9.]+)", text)
                if m_obs:
                    parsed_obs = float(m_obs.group(1))
                m_bq = re.search(r"bq dry-run\s+([0-9.]+)\s*(B|KiB|MiB|GiB|TiB)\b", text)
                if m_bq:
                    parsed_bq_bytes = round(float(m_bq.group(1)) * byte_units[m_bq.group(2)])
            from ..router import split_by_runtime

            if parsed_bq_bytes is None and parsed_n is not None and split_by_runtime(cfg)[1]:
                try:
                    parsed_bq_bytes = launch_plan.dry_run_source_bytes(cfg)
                except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
                    logger.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)
            return {
                "mode": "feasibility",
                "run_id": make_run_id(cfg),
                "report_lines": list(lines),
                "duration_estimate": predict_run_duration(
                    cfg,
                    n_series=parsed_n,
                    median_n_obs=parsed_obs,
                    bq_dry_run_bytes=parsed_bq_bytes,
                ).to_dict(),
            }

        if mode == "quota":
            from ..dag import gpu_usefulness_report
            from ..quota import report_for_run

            q_lines = report_for_run(cfg)
            gpu_lines = gpu_usefulness_report(cfg, plan_dag(cfg).jobs)
            return {
                "mode": "quota",
                "run_id": make_run_id(cfg),
                "quota_report": list(q_lines),
                "gpu_usefulness_warnings": list(gpu_lines),
            }

        if mode == "stage_only":
            if not allow_launch:
                return {
                    "allowed": False,
                    "mode": "stage_only",
                    "run_id": make_run_id(cfg),
                    "message": (
                        "stage_only uploads artifacts to GCS and writes a STAGED row to "
                        "BigQuery. Start the MCP server with `--allow-launch` or run: "
                        "python -m scale_forecasting.main --config <path> --stage-only"
                    ),
                }
            staged = launch_plan.stage_run(cfg, force=force)
            return {
                "allowed": True,
                "mode": "stage_only",
                "run_id": staged.run_id,
                "config_uri": staged.config_uri,
                "commands": (
                    {k: dataclasses.asdict(v) for k, v in staged.commands.items()}
                    if staged.commands
                    else None
                ),
            }

        raise ValueError(f"Unsupported plan_execution mode: {mode!r}")

    raise ValueError(f"Unknown planning tool: {name!r}")
