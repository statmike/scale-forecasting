"""``docs/llms.txt`` and ``docs/llms-full.txt`` documentation bundle renderers."""

from __future__ import annotations

from pathlib import Path

from ..benchmarks import list_benchmarks
from ..config import RUN_CONFIG_SCHEMA_URI
from ..policy.constants import EXPOSURE_TIERS
from .catalogs import REPO_URL, SITE_BASE
from .env_probe import default_repo_root
from .skill_refs import (
    render_skill_catalog_reference,
    render_skill_config_reference,
    render_skill_execution_paths_reference,
)


def render_llms_txt() -> str:
    """Render ``docs/llms.txt`` following the standard ``llms.txt`` specification."""
    return "\n".join(
        [
            "# scale-forecasting",
            "",
            (
                "> Declarative, multi-runtime enterprise time-series forecasting platform for "
                "Google Cloud. One frozen Pydantic `RunConfig` orchestrates 37 models across 5 "
                "families (`statistical`, `ml`, `deep_learning`, `automl`, `native`), 21 "
                "evaluation metrics, 7 compute runtimes (`spark`, `ray`, `vertex`, `gce`, `gke`, "
                "`vertex_automl`, `bigquery`), rolling-origin backtesting, Optuna HPO, "
                "conformal/quantile calibration (`conformal`, `aci`, `aci_normalized`), FPP3 "
                "spatial/temporal/cross-temporal hierarchical reconciliation, and stacked "
                "ensembling into a self-documenting 5-table, 11-view BigQuery registry with "
                "Knowledge Catalog and a stateful BigQuery Conversational Analytics `DataAgent`."
            ),
            "",
            "## Agent-First Surfaces (MCP, Skills & Schemas)",
            "",
            (
                f"- [AI Agents, Skills & MCP Guide]({SITE_BASE}/agent_and_mcp_guide/): How to "
                "connect Google Antigravity (`agy` CLI & IDE), Claude Code, Cursor, VS Code "
                "Copilot, and Windsurf via the built-in MCP server (`python -m "
                "scale_forecasting.mcp`), `SKILL.md`, and JSON Schema."
            ),
            (
                f"- [RunConfig JSON Schema (Draft 2020-12)]"
                f"({SITE_BASE}/schemas/run_config.schema.json): Machine-readable schema for "
                f'`RunConfig` with editor autocomplete (`"$schema": "{RUN_CONFIG_SCHEMA_URI}"`).'
            ),
            (
                f"- [Comprehensive LLM Context Bundle (`llms-full.txt`)]"
                f"({SITE_BASE}/llms-full.txt): Single-file reference containing all `RunConfig` "
                "fields, all 37 models, 21 metrics, 7 runtimes, 13 extras, and 5 execution paths."
            ),
            (
                f"- [Repository Portable Skill (`skills/scale-forecasting/SKILL.md`)]"
                f"({REPO_URL}/blob/main/skills/scale-forecasting/SKILL.md): Portable Agent Skill "
                "with Progressive Disclosure reference tables."
            ),
            "",
            "## Start Here & Positioning",
            "",
            f"- [Documentation Home]({SITE_BASE}/): Navigation hub by role and goal.",
            (
                f"- [Platform Overview]({SITE_BASE}/overview/): End-to-end architecture, "
                "capabilities summary, and registry model."
            ),
            (
                f"- [Visual System Walkthrough]({SITE_BASE}/visual_architecture/): Progressive "
                "9-level (Levels 0-8 + Persona Map) color-coded diagram tour mapped directly to "
                "code, guides, notebooks, and tests."
            ),
            (
                f"- [Getting Started]({SITE_BASE}/getting_started/): 5-minute offline sandbox "
                "(`pip install scale-forecasting`) to first cloud run."
            ),
            (
                f"- [Forecaster Showcase]({SITE_BASE}/showcase/): "
                "End-to-end practitioner tour (`configs/forecaster_showcase.json`) from 5-second "
                "local baseline to hybrid Spark + BigQuery `TimesFM`, governed S&OP views, and "
                "multi-turn BigQuery `DataAgent` Q&A."
            ),
            (
                f"- [Choosing a Runtime]({SITE_BASE}/choosing_a_runtime/): Decision flow and fit "
                "matrix across all 7 Google Cloud runtimes."
            ),
            (
                f"- [Cost Estimates]({SITE_BASE}/cost_estimates/): Service-by-service cost "
                "drivers, zero-idle vs. always-on resources, and run cost bands."
            ),
            (
                f"- [Why Google Cloud]({SITE_BASE}/why_google_cloud/): Six architectural proof "
                "points with code and validation citations."
            ),
            (
                f"- [FAQ]({SITE_BASE}/faq/): Direct answers on installation, runtimes, pricing, "
                "covariates, and operations."
            ),
            (
                f"- [Glossary]({SITE_BASE}/glossary/): Definitions of platform, forecasting, and "
                "BigQuery registry terms."
            ),
            "",
            "## Reference & Operations",
            "",
            (
                f"- [Configuration Reference (`RunConfig`)]"
                f"({SITE_BASE}/configuration_reference/): Complete JSON configuration guide."
            ),
            (
                f"- [Forecaster's Workbench]({SITE_BASE}/forecaster_workbench/): Physical "
                "bounds, monotone quantiles, Newsvendor targets, SBC demand regimes, fold-safe "
                "hygiene, FVA, horizon decay, Trigg bias, AR(1) time rollup, THieF temporal & "
                "cross-temporal reconciliation, top-down Goal-Seek QP (`allocate_target`), "
                "compositional simplex (`clr`/`ilr`), Double-ML promo elasticity "
                "(`promo_elasticity_df`), cold-start NPI donor transfer "
                "(`cold_start_transfer_df`), online ACI conformal calibration (`aci_df`), joint "
                "copula trajectories & tail risk (`sample_trajectories`, `tail_risk_df`), "
                "multi-modal time-series similarity, donor matching, SKU substitutes & emerging "
                "trends (`similarity_df`, `find_similar_series_df`, `cluster_by_similarity_df`, "
                "`recommend_substitutes_df`, `detect_emerging_trends_df`, "
                "`compute_time_series_similarity`), portfolio inventory optimization "
                "(`optimize_inventory_df`), lifecycle markdown, space reclamation & vendor "
                "contract volume MILP (`optimize_clearance_df`, `optimize_contract_volume_df`), "
                "assortment delisting transference (`optimize_assortment_df`), simplex size-curve "
                "& integer pre-pack allocation (`optimize_prepacks_df`), lateral store-to-store "
                "rebalancing (`optimize_rebalancing_df`), "
                "prescriptive price & promo optimization (`optimize_scenario`), scenarios, and "
                "executive HTML/JSON reports."
            ),
            (
                f"- [Time-Series Similarity & Merchandising]"
                f"({SITE_BASE}/api/similarity/): "
                "7-lens mathematical similarity (`hybrid`, `physics_attractor`, `spectral_phase`, "
                "`elastic_dtw`, `minirocket`, `structural_signature`, `foundation_latent`), "
                "multi-modal text/attribute/hierarchy fusion, Day-0 to Day-14 cold-start donor "
                "transfer, inventory-aware SKU substitutes (`recommend_substitutes_df`), and "
                "emerging trend breakouts (`detect_emerging_trends_df`)."
            ),
            (
                f"- [Temporal & Cross-Temporal Reconciliation]"
                f"({SITE_BASE}/hierarchical_forecasting/): Mode 1 spatial (`BottomUp`, "
                "`WLS-Struct`, `MinT-Shrink`, `MinT-NonNeg`), Mode 2 temporal (`THieF`), and Mode "
                "3 cross-temporal (`cross_temporal_mint`) coherence plus compositional simplex "
                "(`@transform_clr`, `@transform_ilr`)."
            ),
            (
                f"- [Auto-Forecaster & Bounded `autofocus`]({SITE_BASE}/auto_forecaster/): "
                "Step 0 data profiling (`Forecaster.profile_data`), observational exposure tiers "
                f"({', '.join(f'`{t}`' for t in EXPOSURE_TIERS)}), multi-branch `autofocus` "
                "refinement with cell borrowing, 7-Question Practitioner Assessment "
                "(`f.practitioner_assessment_df()`, `f.compare_models()`), 7-runtime parametric "
                f"wall-clock predictor, {len(list_benchmarks())} synthetic DGP benchmarks, and "
                "AlphaEvolve calibration."
            ),
            (
                f"- [Auto-Forecaster Benchmarks (29 Datasets & AlphaEvolve)]"
                f"({SITE_BASE}/auto_forecaster_benchmarks/): Full 4-tier × `autofocus` "
                f"progression across {len(list_benchmarks())} synthetic DGP recipes, 8 "
                "AlphaEvolve evolution stages, and 9 public open-data benchmarks (`M5`, "
                "`Favorita`, `M4`, `Monash`, `ETT`)."
            ),
            (
                f"- [Auto-Forecaster Cloud Scale (7 Runtimes & AutoML)]"
                f"({SITE_BASE}/auto_forecaster_cloud_scale/): 70+ live Google Cloud runs "
                "(`10` -> `100,000` series) across `bigquery`, `spark`, `vertex` (`L4` GPU & "
                "CPU), `gce`, `gke`, `ray`, and `vertex_automl` (`vertex_tide`, `vertex_l2l`), "
                "plus cross-run cell borrowing."
            ),
            (
                f"- [AlphaEvolve Runtime Harness (Opt-In)]({SITE_BASE}/alphaevolve_runner/): "
                "Opt-in evolutionary code discovery (`Forecaster.evolve`, `python -m "
                "scale_forecasting.evolve`) across `# EVOLVE-BLOCK` targets (`features`, "
                "`ensemble`, `model`, `policy`, `similarity_kernel`) with AST security sandbox, "
                "temporal lookahead probe, and 3-Gate Anti-Overfitting Ratchet (default "
                "`backend='alphaevolve'` on Gemini Enterprise Discovery Engine + "
                "`backend='vertex_gemini'` backup on Vertex AI Gemini)."
            ),
            (
                f"- [Models Reference (37 Models)]({SITE_BASE}/models_reference/): All 37 "
                "models, covariate support, explainability, and granular extras."
            ),
            (
                f"- [Metrics Reference (21 Metrics)]({SITE_BASE}/metrics_reference/): All 16 "
                "point and 5 interval metrics."
            ),
            (
                f"- [Runtimes Reference (7 Runtimes)]({SITE_BASE}/runtimes_reference/): "
                "Dataproc, Ray, Vertex CustomJob, GCE, GKE, Vertex AutoML, and BigQuery ML."
            ),
            (
                f"- [Using the Python SDK (`Forecaster`)]({SITE_BASE}/using_the_sdk/): "
                "Programmatic execution, monitoring, review, and plotting."
            ),
            (
                f"- [Output Schemas & Views]({SITE_BASE}/output_schemas/): DDL and query "
                "recipes for the 5 registry tables, 11 self-documenting analytical views, and "
                "Knowledge Catalog / BigQuery DataAgent."
            ),
            (
                f"- [Operations & Surgical Repair]({SITE_BASE}/operations/): Probing, settling, "
                "canceling, and repairing runs (`retry_run`, `registry.ops`)."
            ),
            (
                f"- [Live Validation Ledger]({SITE_BASE}/validation/): Proven `run_id` records "
                "across 42 smokes, 21 demo configs, and 13 notebooks."
            ),
            "",
        ]
    )


def render_llms_full_txt(repo_root: Path | None = None) -> str:
    """Render ``docs/llms-full.txt`` combining all generated agent reference surfaces."""
    root = repo_root or default_repo_root()
    parts = [
        render_llms_txt().rstrip(),
        "",
        "================================================================================",
        "",
        render_skill_config_reference().rstrip(),
        "",
        "================================================================================",
        "",
        render_skill_catalog_reference(root).rstrip(),
        "",
        "================================================================================",
        "",
        render_skill_execution_paths_reference().rstrip(),
        "",
    ]
    return "\n".join(parts)
