"""Declarative MCP JSON Schema definitions for Auto-Forecaster, similarity, and BQ agent tools."""

from __future__ import annotations

from typing import Any


def build_auto_and_agent_tool_specs() -> dict[str, dict[str, Any]]:
    """Return declarative MCP tool specifications keyed by tool name."""
    from ..benchmarks import list_benchmarks

    specs: list[dict[str, Any]] = [
        {
            "name": "build_auto_config",
            "description": (
                "Synthesize a glass-box RunConfig and ConfigBlueprint via the Auto-Forecaster "
                "(`Forecaster.build_config`) across the 4 observational exposure tiers "
                "('first_light', 'wide_field', 'deep_sky', 'deep_field') and 5 n_series "
                f"scale regimes ('micro' to 'hyperscale'). Accepts any of the "
                f"{len(list_benchmarks())} synthetic DGP benchmark names "
                "('dgp_01_smooth_seasonal' .. 'dgp_20_monthly_regime_drift_damped'), "
                "'playground' sample data, a local CSV/Parquet path, or a BigQuery table name. "
                "Returns the Step 0 7-dimension data profile (`profile_table`), validated "
                "RunConfig JSON, deterministic run_id, field-by-field rationale table, "
                "4-anchor baseline ladder, and parametric wall-clock duration estimate."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "default": "playground",
                        "description": (
                            "Data source: 'playground', a synthetic benchmark name "
                            "('dgp_01_smooth_seasonal' .. "
                            "'dgp_20_monthly_regime_drift_damped'), a local CSV/Parquet file "
                            "path, or a BigQuery table name."
                        ),
                    },
                    "benchmark": {
                        "type": "string",
                        "description": (
                            "Optional alias for source when selecting a DGP benchmark."
                        ),
                    },
                    "source_table": {
                        "type": "string",
                        "description": "Optional BigQuery source table name.",
                    },
                    "n_series": {
                        "type": "integer",
                        "default": 4,
                        "description": (
                            "Series count when generating sample or DGP benchmark data."
                        ),
                    },
                    "horizon": {
                        "type": "integer",
                        "default": 14,
                        "description": "Forecast horizon H in native frequency steps.",
                    },
                    "tier": {
                        "type": "string",
                        "enum": [
                            "first_light",
                            "wide_field",
                            "deep_sky",
                            "deep_field",
                            "glimpse",
                            "starlight",
                            "survey",
                        ],
                        "default": "wide_field",
                        "description": "Observational exposure tier.",
                    },
                    "where": {
                        "type": "string",
                        "enum": ["auto", "local", "bigquery", "cloud_cpu", "cloud_all"],
                        "default": "auto",
                        "description": "Execution sandbox envelope.",
                    },
                    "goal": {
                        "type": "string",
                        "enum": ["accuracy", "probabilistic", "service_level", "fast"],
                        "default": "accuracy",
                        "description": "Optimization objective.",
                    },
                    "max_minutes": {
                        "type": "number",
                        "description": "Optional hard wall-clock budget in minutes.",
                    },
                    "max_wall_clock_minutes": {
                        "type": "number",
                        "description": "Optional hard wall-clock budget in minutes.",
                    },
                    "max_usd": {
                        "type": "number",
                        "description": "Optional cloud cost budget in USD.",
                    },
                    "only_available_models": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "Filter synthesized models to those installed in the active "
                            "environment."
                        ),
                    },
                    "baselines": {
                        "description": (
                            "Baseline anchor policy ('auto', 'none', or array of model names)."
                        ),
                    },
                    "holidays": {
                        "description": (
                            "Optional ISO country code or array of country codes (e.g. ['US'])."
                        ),
                    },
                    "decision_metric": {
                        "type": "string",
                        "description": "Optional pinned decision metric (e.g. 'wape', 'mase').",
                    },
                    "n_folds": {
                        "type": "integer",
                        "description": "Optional pinned expanding-window backtest fold count.",
                    },
                    "allowed_families": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of allowed model families.",
                    },
                    "models": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional exact model shortlist to pin.",
                    },
                    "include_models": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional models to union into the tier shortlist.",
                    },
                    "exclude_models": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional models to remove from the tier shortlist.",
                    },
                    "write_config_path": {
                        "type": "string",
                        "description": (
                            "Optional file path (.json) to write the synthesized RunConfig."
                        ),
                    },
                    "emit_airflow_path": {
                        "type": "string",
                        "description": (
                            "Optional file path (.py) to write an Airflow / Composer 3 DAG."
                        ),
                    },
                    "autofocus": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "With emit_airflow_path: emit a multi-pass autofocus Airflow DAG."
                        ),
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "run_auto_forecast",
            "description": (
                "Run the Glass-Box Auto-Forecaster (`auto_forecast` / `Forecaster.auto`) "
                f"on any of the {len(list_benchmarks())} synthetic DGP benchmarks "
                "('dgp_01_smooth_seasonal' .. 'dgp_20_monthly_regime_drift_damped'), "
                "'playground' sample panel, local CSV/Parquet file, or BigQuery table "
                "(with --allow-launch), with multi-branch autofocus refinement "
                "(`autofocus=True`, `autofocus_mode='dag'`). Returns the Step 0 data profile "
                "(`profile_table`), pass-by-pass `autofocus_ledger`, 4-anchor `baseline_value` "
                "ladder (plus beaten complex challengers when a univariate model wins), "
                "per-level `hierarchy_value`, head-to-head `model_comparison`, and the "
                "7-Question `practitioner_assessment`."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "default": "playground",
                        "description": (
                            "Offline data source: 'playground', a synthetic benchmark name "
                            "('dgp_01_smooth_seasonal' .. "
                            "'dgp_20_monthly_regime_drift_damped'), or a local CSV/Parquet "
                            "file path."
                        ),
                    },
                    "benchmark": {
                        "type": "string",
                        "description": (
                            "Optional DGP benchmark name ('dgp_01_smooth_seasonal' ..)."
                        ),
                    },
                    "source_table": {
                        "type": "string",
                        "description": (
                            "Optional BigQuery source table name (requires --allow-launch)."
                        ),
                    },
                    "horizon": {
                        "type": "integer",
                        "default": 14,
                        "description": "Forecast horizon H in native frequency steps.",
                    },
                    "tier": {
                        "type": "string",
                        "enum": [
                            "first_light",
                            "wide_field",
                            "deep_sky",
                            "deep_field",
                            "glimpse",
                            "starlight",
                            "survey",
                        ],
                        "default": "wide_field",
                        "description": "Initial observational exposure tier.",
                    },
                    "where": {
                        "type": "string",
                        "enum": ["auto", "local", "bigquery", "cloud_cpu", "cloud_all"],
                        "default": "local",
                        "description": "Execution sandbox envelope.",
                    },
                    "goal": {
                        "type": "string",
                        "enum": ["accuracy", "probabilistic", "service_level", "fast"],
                        "default": "accuracy",
                        "description": "Optimization objective.",
                    },
                    "autofocus": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "When true, run bounded residual-driven autofocus refinement "
                            "(reusing passing cells from Pass 0)."
                        ),
                    },
                    "autofocus_mode": {
                        "type": "string",
                        "enum": ["dag", "linear"],
                        "default": "dag",
                        "description": "Multi-branch 'dag' or single-path 'linear' autofocus.",
                    },
                    "max_passes": {
                        "type": "integer",
                        "description": "Maximum total passes (including Pass 1).",
                    },
                    "max_autofocus_passes": {
                        "type": "integer",
                        "default": 1,
                        "description": "Maximum refinement passes after Pass 0.",
                    },
                    "baselines": {
                        "description": (
                            "Baseline anchor policy ('auto', 'none', or array of model names)."
                        ),
                    },
                    "holidays": {
                        "description": (
                            "Optional ISO country code or array of country codes (e.g. ['US'])."
                        ),
                    },
                    "decision_metric": {
                        "type": "string",
                        "description": "Optional pinned decision metric (e.g. 'wape', 'mase').",
                    },
                    "n_folds": {
                        "type": "integer",
                        "description": "Optional pinned expanding-window backtest fold count.",
                    },
                    "allowed_families": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of allowed model families.",
                    },
                    "models": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional exact model shortlist to pin.",
                    },
                    "include_models": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional models to union into the tier shortlist.",
                    },
                    "exclude_models": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional models to remove from the tier shortlist.",
                    },
                    "n_series": {
                        "type": "integer",
                        "default": 3,
                        "description": "Series count when source='playground' or benchmark.",
                    },
                    "export_report_path": {
                        "type": "string",
                        "description": (
                            "Optional file path (.html) to export a self-contained "
                            "interactive HTML report including the Autofocus & Blueprint tab."
                        ),
                    },
                    "evolve_target": {
                        "type": ["string", "null"],
                        "enum": [
                            "features",
                            "ensemble",
                            "model",
                            "policy",
                            "similarity_kernel",
                            None,
                        ],
                        "default": None,
                        "description": (
                            "Optional # EVOLVE-BLOCK target ('features', 'ensemble', 'model', "
                            "'policy', 'similarity_kernel') to trigger Forecaster.evolve(...) "
                            "with the 3-Gate Anti-Overfitting Ratchet."
                        ),
                    },
                    "evolve_backend": {
                        "type": "string",
                        "enum": ["alphaevolve", "vertex_gemini", "mock"],
                        "default": "alphaevolve",
                        "description": (
                            "Evolution backend when evolve_target is set: 'alphaevolve' "
                            "(default, Gemini Enterprise Discovery Engine), 'vertex_gemini' "
                            "(backup Vertex AI Gemini mutator), or 'mock' (offline test)."
                        ),
                    },
                    "evolve_max_evaluations": {
                        "type": "integer",
                        "default": 10,
                        "description": ("Maximum candidate evaluations when evolve_target is set."),
                    },
                    "evolve_model_name": {
                        "type": "string",
                        "default": "gemini-3.8-flash",
                        "description": (
                            "Gemini / Vertex AI model identifier for code evolution "
                            "(default: 'gemini-3.8-flash')."
                        ),
                    },
                    "evolve_from_run_ids": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "default": None,
                        "description": (
                            "Optional list of completed BigQuery run_ids to pool for "
                            "post-run super-ensembling via Forecaster.evolve(from_run_ids=...)."
                        ),
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "compute_time_series_similarity",
            "description": (
                "Compute multi-lens and multi-modal time-series similarity (`hybrid`, "
                "`physics_attractor`, `spectral_phase`, `elastic_dtw`, `minirocket`, "
                "`structural_signature`, `foundation_latent`), Takens phase-space / dynamical "
                "invariants, Ward behavioral clusters, digital-twin analog matches "
                "(`full_history`, `launch_prefix`, `recent_window`), stockout-aware assortment "
                "substitutes (`substitutes`), and emerging trend breakouts (`emerging_trends`)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": ["string", "null"],
                        "default": "playground",
                        "description": (
                            "Data source: 'playground', a DGP benchmark name, or a local "
                            "CSV/Parquet/JSON path."
                        ),
                    },
                    "source_path_or_table": {
                        "type": ["string", "null"],
                        "default": None,
                        "description": (
                            "Optional alias for source path, benchmark name, or BigQuery table."
                        ),
                    },
                    "preset": {
                        "type": "string",
                        "default": "retail_daily",
                        "description": "Playground preset when source='playground'.",
                    },
                    "records": {
                        "type": ["array", "null"],
                        "items": {"type": "object"},
                        "default": None,
                        "description": ("Optional inline panel records (each with ts_id, ds, y)."),
                    },
                    "method": {
                        "type": "string",
                        "enum": [
                            "hybrid",
                            "physics_attractor",
                            "spectral_phase",
                            "elastic_dtw",
                            "minirocket",
                            "structural_signature",
                            "foundation_latent",
                        ],
                        "default": "hybrid",
                        "description": "Similarity kernel lens.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": [
                            "full_history",
                            "launch_prefix",
                            "recent_window",
                            "substitutes",
                            "emerging_trends",
                        ],
                        "default": "full_history",
                        "description": (
                            "Digital-twin matching or retail sensing mode "
                            "('full_history', 'launch_prefix', 'recent_window', "
                            "'substitutes', 'emerging_trends')."
                        ),
                    },
                    "query_ts_id": {
                        "type": ["string", "null"],
                        "default": None,
                        "description": (
                            "Optional query series ID for targeted k-NN digital-twin or "
                            "substitute search."
                        ),
                    },
                    "top_k": {
                        "type": "integer",
                        "default": 5,
                        "description": "Number of top neighbor or substitute pairs per series.",
                    },
                    "n_clusters": {
                        "type": ["integer", "string"],
                        "default": "auto",
                        "description": (
                            "Target cluster count K >= 2 or 'auto' for silhouette-optimal K*."
                        ),
                    },
                    "max_lag": {
                        "type": "integer",
                        "default": 0,
                        "description": "Maximum lead-lag cross-correlation shift tau.",
                    },
                    "window": {
                        "type": "integer",
                        "default": 14,
                        "description": (
                            "Recent observation window for emerging trend velocity and "
                            "acceleration sensing."
                        ),
                    },
                    "include_substitutes": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, compute stockout-aware assortment substitutes "
                            "(`recommend_substitutes_df`)."
                        ),
                    },
                    "include_emerging_trends": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, detect emerging trend breakouts and bellwether "
                            "lead-lag propagation (`detect_emerging_trends_df`)."
                        ),
                    },
                    "text_cols": {
                        "type": ["array", "string", "null"],
                        "default": None,
                        "description": (
                            "Optional text columns for N-gram TF-IDF + SVD semantic similarity."
                        ),
                    },
                    "attribute_cols": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "default": None,
                        "description": (
                            "Optional categorical/numeric attribute columns for Gower similarity."
                        ),
                    },
                    "hierarchy_cols": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "default": None,
                        "description": (
                            "Optional ordered hierarchy columns for Wu-Palmer LCA tree proximity."
                        ),
                    },
                    "within_hierarchy_level": {
                        "type": ["string", "array", "null"],
                        "default": None,
                        "description": (
                            "Optional hierarchy column(s) restricting matches to the same "
                            "taxonomy node."
                        ),
                    },
                    "inventory_records": {
                        "type": ["array", "null"],
                        "items": {"type": "object"},
                        "default": None,
                        "description": (
                            "Optional inline inventory records (ts_id, on_hand, safety_stock) "
                            "for assortment substitution."
                        ),
                    },
                    "require_in_stock": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "When true, exclude out-of-stock candidates in substitute "
                            "recommendations."
                        ),
                    },
                    "n_series": {
                        "type": "integer",
                        "default": 4,
                        "description": "Series count when generating playground data.",
                    },
                    "ts_id_col": {"type": "string", "default": "ts_id"},
                    "date_col": {"type": "string", "default": "ds"},
                    "target_col": {"type": "string", "default": "y"},
                    "freq": {"type": "string", "default": "D"},
                    "project_id": {"type": ["string", "null"], "default": None},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "ask_forecast_registry",
            "description": (
                "Ask a natural-language forecasting, diagnostic, FVA, horizon-decay, "
                "anomaly, feature-attribution, or S&OP rollup question against either a "
                "stateful BigQuery Conversational Analytics DataAgent (backed by Knowledge "
                "Catalog glossary & the 11 registry SQL views) or an offline Playground run."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": (
                            "Natural-language question about forecast runs (required except "
                            "when mode='probe' or mode='ensure')."
                        ),
                    },
                    "mode": {
                        "type": "string",
                        "enum": [
                            "auto",
                            "bigquery_agent",
                            "offline_playground",
                            "offline",
                            "probe",
                            "ensure",
                        ],
                        "default": "auto",
                        "description": (
                            "'bigquery_agent' queries the stateful BigQuery DataAgent; "
                            "'offline_playground' (or 'offline') runs offline on synthetic "
                            "panel data; 'probe' checks Conversational Analytics & Knowledge "
                            "Catalog API readiness without raising; 'ensure' provisions or "
                            "refreshes the BigQuery DataAgent & Knowledge Catalog glossary; "
                            "'auto' selects BigQuery when ready, else offline_playground."
                        ),
                    },
                    "run_id": {
                        "type": "string",
                        "default": "latest",
                        "description": (
                            "Target run_id ('latest' for newest COMPLETED run, 'all' for "
                            "cross-run queries, or an exact/prefix run_id)."
                        ),
                    },
                    "project_id": {
                        "type": "string",
                        "description": "Optional GCP project ID override.",
                    },
                    "dataset_id": {
                        "type": "string",
                        "description": "Optional BigQuery registry dataset ID override.",
                    },
                    "conversation_id": {
                        "type": "string",
                        "description": "Optional conversation_id for stateful follow-up turns.",
                    },
                    "stateful": {
                        "type": "boolean",
                        "default": True,
                        "description": "Persist multi-turn conversation state in BigQuery.",
                    },
                    "auto_ensure_agent": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "Provision/refresh the BigQuery DataAgent automatically if needed."
                        ),
                    },
                    "sync_glossary": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "Sync the 44 Knowledge Catalog Business Glossary terms when "
                            "mode='ensure'."
                        ),
                    },
                    "run_scans": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Trigger Knowledge Catalog DataProfile scan jobs on physical "
                            "tables when mode='ensure' (requires --allow-launch)."
                        ),
                    },
                    "model": {
                        "type": "string",
                        "default": "holtwinters",
                        "description": "Model name when mode='offline_playground'.",
                    },
                    "horizon": {
                        "type": "integer",
                        "default": 14,
                        "description": "Forecast horizon when mode='offline_playground'.",
                    },
                    "n_series": {
                        "type": "integer",
                        "default": 3,
                        "description": "Series count when mode='offline_playground'.",
                    },
                },
                "additionalProperties": False,
            },
        },
    ]
    return {str(spec["name"]): spec for spec in specs}
