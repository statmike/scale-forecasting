"""Zero-dependency MCP resource & tool specification registry (Layer-0 leaf).

Exposes ``RESOURCE_COUNT`` and ``TOOL_COUNT`` without importing ``surfaces`` or
instantiating ``McpServer``, permanently severing SCC #10.
"""

from __future__ import annotations

from typing import Any

from .tool_specs_auto import build_auto_and_agent_tool_specs
from .tool_specs_workbench import build_workbench_tool_specs

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOL_NAMES: tuple[str, ...] = (
    "probe_environment",
    "list_catalog",
    "inspect_config_schema",
    "validate_and_dry_run",
    "run_playground",
    "plan_execution",
    "inspect_registry",
    "review_run",
    "launch_or_repair_run",
    "build_auto_config",
    "run_auto_forecast",
    "compute_time_series_similarity",
    "optimize_inventory_clearance",
    "ask_forecast_registry",
)


def build_resource_specs() -> list[dict[str, str]]:
    """Return the 7 MCP resource descriptors exposed by this server."""
    return [
        {
            "uri": "forecast://environment",
            "name": "Active Environment & Readiness Report",
            "description": (
                "Installed extras (13), available vs. missing models (37), SF_* environment "
                "variables, ADC status, and readiness across all 5 execution paths."
            ),
            "mimeType": "application/json",
        },
        {
            "uri": "forecast://schema/run-config",
            "name": "RunConfig JSON Schema (Draft 2020-12)",
            "description": "Complete JSON Schema for RunConfig and all nested blocks.",
            "mimeType": "application/schema+json",
        },
        {
            "uri": "forecast://catalog/models",
            "name": "Forecasting Models Catalog (37 Models)",
            "description": (
                "All 37 registered models across 5 families with runtime, package, extra, "
                "covariate flags, explainability, and local availability."
            ),
            "mimeType": "application/json",
        },
        {
            "uri": "forecast://catalog/metrics",
            "name": "Evaluation Metrics Catalog (21 Metrics)",
            "description": (
                "All 16 point and 5 interval evaluation metrics with direction and requirements."
            ),
            "mimeType": "application/json",
        },
        {
            "uri": "forecast://catalog/runtimes",
            "name": "Compute Runtimes & GPU Catalog (7 Runtimes, 4 GPUs)",
            "description": (
                "All 7 Google Cloud runtimes, sub-modes, scaling models, and 4 GPU types."
            ),
            "mimeType": "application/json",
        },
        {
            "uri": "forecast://catalog/configs",
            "name": "Shipped Demo & Smoke Configurations (63 Configs)",
            "description": (
                "All 21 root demo configs and 42 smoke configs with run_ids and models."
            ),
            "mimeType": "application/json",
        },
        {
            "uri": "forecast://catalog/views",
            "name": "BigQuery Source Tables, Registry Tables & Views",
            "description": ("The 4 source tables, 5 registry tables, and 11 analytical SQL views."),
            "mimeType": "application/json",
        },
    ]


RESOURCE_COUNT: int = len(build_resource_specs())
TOOL_COUNT: int = len(TOOL_NAMES)


def _build_core_tool_specs() -> dict[str, dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {
            "name": "probe_environment",
            "description": (
                "Inspect the active Python environment: installed optional extras (out of 13), "
                "locally available vs. missing-extra models (out of 37), SF_* environment "
                "variables, .env.infra presence, ADC credentials, and readiness across all 5 "
                "execution paths. Call this first to adapt recommendations to the machine."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
        {
            "name": "list_catalog",
            "description": (
                "Query the canonical catalogs of models (37), metrics (21), runtimes (7), "
                "GPUs (4), dependency extras (13), BigQuery views (11), shipped configs (63), "
                "synthetic DGP benchmarks (20), or Auto-Forecaster exposure tiers & scale "
                "regimes."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": [
                            "all",
                            "models",
                            "metrics",
                            "runtimes",
                            "gpus",
                            "extras",
                            "views",
                            "configs",
                            "benchmarks",
                            "auto_tiers",
                        ],
                        "default": "all",
                    },
                    "family": {
                        "type": "string",
                        "description": (
                            "Optional model family filter "
                            "(statistical, ml, deep_learning, automl, native)."
                        ),
                    },
                    "available_only": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, filter models to those installed in the active environment."
                        ),
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "inspect_config_schema",
            "description": (
                "Inspect the JSON Schema and validation rules for RunConfig or a specific "
                "nested config block (DataConfig, FeaturesConfig, BacktestConfig, "
                "OutputConfig, HpoConfig, EnsembleConfig, HierarchyConfig, "
                "ComputeConfig, FamilyCompute, EnsembleCompute, ProfileConfig, CapacityConfig, "
                "CapacityServicePolicy, RetryResources)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string",
                        "description": (
                            "Optional section or Pydantic class name to inspect (e.g., "
                            "'compute', 'backtest', 'FamilyCompute'). "
                            "Omit for overview."
                        ),
                    }
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "validate_and_dry_run",
            "description": (
                "Validate a RunConfig (dict, JSON string, or file path) offline, compute its "
                "deterministic content-addressed run_id, estimate cell/fit workload and "
                "approximate wall-clock/USD duration_estimate (not a quote), resolve "
                "per-family compute placement and DAG nodes, and check whether any requested "
                "models require an uninstalled optional extra."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "config": {
                        "description": (
                            "RunConfig dict, JSON string, or relative/absolute file path."
                        ),
                    },
                    "n_series": {
                        "type": "integer",
                        "description": "Optional series_limit override.",
                    },
                    "ignore_unavailable_models": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Filter models to those installed locally before planning."
                        ),
                    },
                },
                "required": ["config"],
                "additionalProperties": False,
            },
        },
        {
            "name": "plan_execution",
            "description": (
                "Plan or emit execution artifacts across the platform's execution paths: "
                "'dry_run' (offline plan + duration/cost estimate + CLI/gcloud launch commands "
                "+ idempotency check when SF_* is configured), 'emit_airflow' (render Cloud "
                "Composer 3 / Airflow DAG Python source offline), 'feasibility' (query live "
                "BigQuery series lengths vs. backtest geometry + live-calibrated duration/cost "
                "estimate), 'quota' (query regional CPU/GPU quota meters), or 'stage_only' "
                "(upload config + code archive to GCS; requires --allow-launch)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "config": {
                        "description": "RunConfig dict, JSON string, or file path.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": [
                            "dry_run",
                            "emit_airflow",
                            "feasibility",
                            "quota",
                            "stage_only",
                        ],
                        "default": "dry_run",
                    },
                    "force": {
                        "type": "boolean",
                        "default": False,
                    },
                    "with_retry": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "For mode='emit_airflow': include the surgical retry node before "
                            "barrier ensembling."
                        ),
                    },
                    "emit_out": {
                        "type": "string",
                        "description": (
                            "Optional file path to write the rendered Airflow DAG when "
                            "mode='emit_airflow'."
                        ),
                    },
                },
                "required": ["config"],
                "additionalProperties": False,
            },
        },
        {
            "name": "inspect_registry",
            "description": (
                "Read-only inspection of the live BigQuery run registry (`[gcp]` + `SF_*`): "
                "'doctor' (table row counts, stuck RUNNING runs, orphaned GCS artifacts), "
                "'recent_runs' (latest runs from v_run_summary with time ledger and "
                "overhead_seconds), 'probe_run' (reconcile live runtime status for a run_id), "
                "or 'retry_preview' (preview surgical cell-repair decision table)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["doctor", "recent_runs", "probe_run", "retry_preview"],
                        "default": "doctor",
                    },
                    "run_id": {
                        "type": "string",
                        "description": (
                            "Target run_id (required for 'probe_run' and 'retry_preview')."
                        ),
                    },
                    "limit": {
                        "type": "integer",
                        "default": 20,
                        "description": "Maximum rows for 'recent_runs'.",
                    },
                    "job": {
                        "type": "string",
                        "description": "Optional family filter for 'probe_run'.",
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "launch_or_repair_run",
            "description": (
                "Safety-gated cloud execution and repair tool (requires the MCP server to be "
                "started with `--allow-launch`). Actions: 'run' (launch multi-family DAG), "
                "'retry' (submit surgical repair of failed/missing cells), 'settle' (repair "
                "stale job status rows from runtime probes), 'cancel' (stop in-flight cloud "
                "jobs), 'close_runs' (finalize abandoned RUNNING headers with terminal jobs)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["run", "retry", "settle", "cancel", "close_runs"],
                    },
                    "config": {
                        "description": (
                            "RunConfig dict, JSON string, or file path (for 'run', or for "
                            "'retry'/'settle'/'cancel' when run_id is not passed)."
                        ),
                    },
                    "run_id": {
                        "type": "string",
                        "description": "Target run_id (for 'retry', 'settle', or 'cancel').",
                    },
                    "force": {
                        "type": "boolean",
                        "default": False,
                    },
                    "reason": {
                        "type": "string",
                        "default": "",
                    },
                    "n_series": {
                        "type": "integer",
                    },
                    "job": {
                        "type": "string",
                    },
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
    ]
    return {str(spec["name"]): spec for spec in specs}


def build_tool_specs() -> list[dict[str, Any]]:
    """Return all 14 MCP tool schemas in canonical registration order."""
    merged: dict[str, dict[str, Any]] = {}
    merged.update(_build_core_tool_specs())
    merged.update(build_workbench_tool_specs())
    merged.update(build_auto_and_agent_tool_specs())
    return [merged[name] for name in TOOL_NAMES]
