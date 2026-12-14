"""MCP handler for ``ask_forecast_registry`` with strict ``--allow-launch`` gating.

Fixes P0-03:
- ``mode="ensure"`` requires ``allow_launch=True`` unconditionally (even when
  ``run_scans=False``), because it executes BigQuery DDL, patches metadata, and
  upserts Dataplex Glossaries and DataAgents.
- ``mode="bigquery_agent"`` / ``"auto"`` coerces ``auto_ensure_agent=False``
  and ``stateful=False`` whenever ``not allow_launch`` so read-only chat never
  mutates GCP resources or creates persistent conversations.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..surfaces.env_probe import probe_environment


def handle_bq_agent_tool(
    name: str,
    args: dict[str, Any],
    *,
    allow_launch: bool,
    repo_root: Path,
) -> dict[str, Any]:
    """Execute ``ask_forecast_registry`` across probe, ensure, offline, and cloud modes."""
    _ = name
    req_mode = str(args.get("mode", "auto")).strip().lower()
    proj_arg = args.get("project_id") or os.environ.get("SF_PROJECT_ID")
    ds_arg = (
        args.get("dataset_id")
        or os.environ.get("SF_REGISTRY_DATASET_ID")
        or os.environ.get("SF_DATASET_ID")
    )
    if req_mode == "probe":
        from ..bq_agent.probe import probe_bq_agent_access

        return probe_bq_agent_access(
            project_id=str(proj_arg) if proj_arg else None,
            dataset_id=str(ds_arg) if ds_arg else None,
        ).to_dict()

    if req_mode == "ensure":
        run_scans_flag = bool(args.get("run_scans", False))
        if not allow_launch:
            return {
                "allowed": False,
                "mode": "ensure",
                "message": (
                    "Provisioning or updating BigQuery views, Knowledge Catalog glossaries, "
                    "DataProfile scans, or DataAgents (`mode='ensure'`) is locked by default. "
                    "Start the MCP server with `--allow-launch` to enable mutating cloud ops."
                ),
            }
        from ..bq_agent.client import ensure_registry_agent
        from ..errors import require_extra

        require_extra("gcp", purpose="BigQuery Conversational Analytics Agent")
        reg = ensure_registry_agent(
            project_id=str(proj_arg) if proj_arg else None,
            dataset_id=str(ds_arg) if ds_arg else None,
            sync_glossary=bool(args.get("sync_glossary", True)),
            run_scans=run_scans_flag,
        )
        return reg.to_dict()

    question = str(args.get("question", "")).strip()
    if not question:
        raise ValueError("question must be a non-empty string")
    conv_id = args.get("conversation_id")

    eff_mode = "offline_playground" if req_mode == "offline" else req_mode
    if eff_mode == "auto":
        if proj_arg and probe_environment(repo_root)["extras"]["gcp"]["installed"]:
            from ..bq_agent.probe import probe_bq_agent_access

            eff_mode = (
                "bigquery_agent"
                if probe_bq_agent_access(
                    project_id=str(proj_arg),
                    dataset_id=str(ds_arg) if ds_arg else None,
                ).ready
                else "offline_playground"
            )
        else:
            eff_mode = "offline_playground"

    if eff_mode == "offline_playground":
        from .. import playground
        from ..bq_agent.offline import ask_offline

        model_name = str(args.get("model", "holtwinters"))
        horizon = int(args.get("horizon", 14))
        n_series = int(args.get("n_series", 3))
        panel = playground.sample_data(n_series=max(1, n_series), with_exog=True)
        bakeoff_models: list[str] = (
            ["naive_seasonal", model_name]
            if model_name != "naive_seasonal"
            else ["naive_seasonal", "holtwinters"]
        )
        bo = playground.bakeoff(data=panel, models=bakeoff_models, horizon=horizon)
        resp = ask_offline(bo, question, conversation_id=conv_id)
        return resp.to_dict()

    if eff_mode == "bigquery_agent":
        from ..bq_agent.client import ask_registry
        from ..errors import require_extra

        require_extra("gcp", purpose="BigQuery Conversational Analytics Agent")
        eff_auto_ensure = bool(args.get("auto_ensure_agent", True)) and allow_launch
        eff_stateful = bool(args.get("stateful", True)) and allow_launch
        resp = ask_registry(
            question,
            run_id=str(args.get("run_id", "latest")),
            conversation_id=conv_id,
            stateful=eff_stateful,
            auto_ensure_agent=eff_auto_ensure,
            project_id=str(proj_arg) if proj_arg else None,
            dataset_id=str(ds_arg) if ds_arg else None,
        )
        return resp.to_dict()

    raise ValueError(
        f"Unknown ask_forecast_registry mode {req_mode!r}; expected "
        "'auto', 'probe', 'ensure', 'bigquery_agent', 'offline', or 'offline_playground'."
    )
