"""Live repository inventory reflection and ``docs/visual_architecture.md`` sync.

Imports MCP resource/tool counts strictly from the zero-dependency leaf
``mcp_server.tool_specs`` (never ``mcp.py`` or ``McpServer``), permanently
severing SCC #10.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import get_args

from ..benchmarks import BENCHMARK_SPECS, PUBLIC_BENCHMARK_SPECS
from ..bq_agent.glossary_terms import GLOSSARY_TERMS
from ..bq_agent.golden_queries import build_golden_queries
from ..config import VALID_VARIANT_TAGS, RunConfig, Strategy
from ..mcp_server.tool_specs import RESOURCE_COUNT, TOOL_COUNT
from ..metrics import METRIC_NAMES, get_metric
from ..models import get_model, list_models
from ..policy.constants import EXPOSURE_TIERS, SCALE_REGIMES
from ..reconciliation import RECONCILIATION_METHODS
from ..registry.ddl import REGISTRY_TABLE_NAMES
from ..registry.metadata import COLUMN_DESCRIPTIONS, TABLE_DESCRIPTIONS, VIEW_DESCRIPTIONS
from ..registry.views import CORE_VIEW_NAMES, DIAGNOSTIC_VIEW_NAMES, VIEW_NAMES
from ..similarity import VALID_SIMILARITY_METHODS
from .catalogs import ALL_EXTRA_MODULES, GPU_CATALOG, REPO_URL, RUNTIME_CATALOG
from .env_probe import default_repo_root

VISUAL_INVENTORY_BEGIN = "<!-- BEGIN AUTO-SYNCED VISUAL INVENTORY -->"
VISUAL_INVENTORY_END = "<!-- END AUTO-SYNCED VISUAL INVENTORY -->"


def collect_visual_inventory_counts(repo_root: Path | None = None) -> dict[str, int]:
    """Collect live repository counts via Python reflection."""
    root = repo_root or default_repo_root()
    fam_counts: dict[str, int] = dict.fromkeys(
        ("statistical", "ml", "deep_learning", "automl", "native"), 0
    )
    for model_name in list_models():
        fam = get_model(model_name).family
        fam_counts[fam] = fam_counts.get(fam, 0) + 1

    n_metrics = len(METRIC_NAMES)
    n_interval = sum(1 for name in METRIC_NAMES if get_metric(name).needs_intervals)
    notebooks_dir = root / "notebooks"
    smokes_dir = root / "configs" / "smokes"
    configs_dir = root / "configs"
    tf_mods_dir = root / "terraform" / "main" / "modules"

    n_notebooks = len(list(notebooks_dir.glob("*.ipynb"))) if notebooks_dir.is_dir() else 13
    n_smokes = len(list(smokes_dir.glob("*.json"))) if smokes_dir.is_dir() else 42
    n_demos = (
        len([path for path in configs_dir.glob("*.json") if path.name != "compute_fallback.json"])
        if configs_dir.is_dir()
        else 21
    )
    n_tf_mods = (
        len([path for path in tf_mods_dir.iterdir() if path.is_dir()])
        if tf_mods_dir.is_dir()
        else 12
    )
    return {
        "n_models": len(list_models()),
        "n_stat": fam_counts["statistical"],
        "n_ml": fam_counts["ml"],
        "n_dl": fam_counts["deep_learning"],
        "n_automl": fam_counts["automl"],
        "n_native": fam_counts["native"],
        "n_metrics": n_metrics,
        "n_point_metrics": n_metrics - n_interval,
        "n_interval_metrics": n_interval,
        "n_runtimes": len(RUNTIME_CATALOG),
        "n_gpus": len(GPU_CATALOG),
        "n_run_fields": len(RunConfig.model_fields),
        "n_tiers": len(EXPOSURE_TIERS),
        "n_scale_regimes": len(SCALE_REGIMES),
        "n_dgps": len(BENCHMARK_SPECS),
        "n_pub_bench": len(PUBLIC_BENCHMARK_SPECS),
        "n_strategies": len(get_args(Strategy)),
        "n_reconcile": len(RECONCILIATION_METHODS),
        "n_variant_tags": len(VALID_VARIANT_TAGS),
        "n_sim_lenses": len(VALID_SIMILARITY_METHODS),
        "n_reg_tables": len(REGISTRY_TABLE_NAMES),
        "n_views": len(VIEW_NAMES),
        "n_core_views": len(CORE_VIEW_NAMES),
        "n_diag_views": len(DIAGNOSTIC_VIEW_NAMES),
        "n_meta_objs": len(TABLE_DESCRIPTIONS) + len(VIEW_DESCRIPTIONS),
        "n_meta_cols": sum(len(cols) for cols in COLUMN_DESCRIPTIONS.values()),
        "n_glossary": len(GLOSSARY_TERMS),
        "n_golden": len(build_golden_queries("proj", "ds")),
        "n_mcp_res": RESOURCE_COUNT,
        "n_mcp_tools": TOOL_COUNT,
        "n_extras": len(ALL_EXTRA_MODULES),
        "n_notebooks": n_notebooks,
        "n_smokes": n_smokes,
        "n_demos": n_demos,
        "n_tf_mods": n_tf_mods,
    }


def _render_inventory_from_counts(counts: dict[str, int]) -> str:
    src_blob = f"{REPO_URL}/blob/main/src/scale_forecasting"
    rows = [
        VISUAL_INVENTORY_BEGIN,
        "| System Surface | Live Code Count & Breakdown | Canonical Source of Truth |",
        "| :--- | :--- | :--- |",
        (
            f"| **Forecasting Models** | **{counts['n_models']} models** across **5 families** "
            f"(`{counts['n_stat']}` `statistical`, `{counts['n_ml']}` `ml`, "
            f"`{counts['n_dl']}` `deep_learning`, `{counts['n_automl']}` `automl`, "
            f"`{counts['n_native']}` `native`) + "
            f"**{counts['n_variant_tags']} `@tag` modifiers** | "
            f"[`models/__init__.py`]({src_blob}/models/__init__.py), "
            f"[`config.py`]({src_blob}/config.py) |"
        ),
        (
            f"| **Evaluation Metrics** | **{counts['n_metrics']} metrics** "
            f"(`{counts['n_point_metrics']}` point accuracy + "
            f"`{counts['n_interval_metrics']}` prediction interval) | "
            f"[`metrics/__init__.py`]({src_blob}/metrics/__init__.py) |"
        ),
        (
            f"| **Cloud Runtimes & GPUs** | **{counts['n_runtimes']} runtimes** (`spark`, `ray`, "
            "`vertex`, `gce`, `gke`, `vertex_automl`, `bigquery`) · "
            f"**{counts['n_gpus']} GPU types** (`T4`, `L4`, `A100`, `A100_80GB`) | "
            f"[`config.py`]({src_blob}/config.py), "
            f"[`resources/catalog.py`]({src_blob}/resources/catalog.py) |"
        ),
        (
            f"| **Config, Auto-Compiler & Benchmarks** | **{counts['n_run_fields']} root "
            f"`RunConfig` fields** · **{counts['n_tiers']} exposure tiers** · "
            f"**{counts['n_scale_regimes']} scale regimes** · **{counts['n_dgps']} synthetic "
            f"DGPs + {counts['n_pub_bench']} public benchmarks** | "
            f"[`auto.py`]({src_blob}/auto.py), "
            f"[`auto_policy.py`]({src_blob}/auto_policy.py), "
            f"[`benchmarks.py`]({src_blob}/benchmarks.py) |"
        ),
        (
            "| **Similarity, Ensembles & Coherence** | "
            f"**{counts['n_sim_lenses']} similarity lenses** · "
            f"**{counts['n_strategies']} ensemble strategies** · **{counts['n_reconcile']} "
            "reconciliation methods** (3-mode `THieF` & `cross_temporal_mint` + `clr`/`ilr` "
            "simplex) | "
            f"[`similarity/`]({src_blob}/similarity/__init__.py), "
            f"[`ensembler/`]({src_blob}/ensembler/__init__.py), "
            f"[`temporal_reconciliation.py`]({src_blob}/temporal_reconciliation.py) |"
        ),
        (
            f"| **Always-On BigQuery Registry & Views** | **{counts['n_reg_tables']} native "
            f"registry tables** · **{counts['n_views']} always-created SQL views** "
            f"(`{counts['n_core_views']}` core + `{counts['n_diag_views']}` diagnostic/S&OP) · "
            f"`{counts['n_meta_objs']}` object & `{counts['n_meta_cols']}` column descriptions | "
            f"[`registry/ddl.py`]({src_blob}/registry/ddl.py), "
            f"[`registry/views.py`]({src_blob}/registry/views.py), "
            f"[`registry/metadata.py`]({src_blob}/registry/metadata.py) |"
        ),
        (
            "| **Opt-In Knowledge Catalog & `DataAgent`** | "
            f"**{counts['n_glossary']} Business Glossary terms** · `DataProfile` scans · "
            f"**{counts['n_golden']} Golden SQL queries** · **5 chat surfaces** | "
            f"[`bq_agent/`]({REPO_URL}/tree/main/src/scale_forecasting/bq_agent) |"
        ),
        (
            "| **Forecaster Workbench & Solvers** | **6 Workbench pillars** · **7-Question "
            "`assess()`** · **Single-SKU `ROP`/`SS` + 7 SciPy/HiGHS LP & MILP optimizers** · "
            "**12-tab HTML/JSON report** | "
            f"[`workbench/`]({src_blob}/workbench/__init__.py), "
            f"[`inventory_optimizer.py`]({src_blob}/inventory_optimizer.py), "
            f"[`clearance_optimizer.py`]({src_blob}/clearance_optimizer.py) |"
        ),
        (
            "| **AI Agent & MCP Ecosystem** | **6 generated agent files** · **1 portable "
            f"`SKILL.md`** · **MCP server (`{counts['n_mcp_res']}` resources, "
            f"`{counts['n_mcp_tools']}` tools)** across 5 IDE/CLI clients | "
            f"[`agent_surfaces.py`]({src_blob}/agent_surfaces.py), "
            f"[`mcp.py`]({src_blob}/mcp.py) |"
        ),
        (
            "| **Infrastructure, Notebooks & Validation** | "
            f"**{counts['n_tf_mods']} Terraform modules** "
            f"· **{counts['n_extras']} packaging extras** · **{counts['n_notebooks']} notebooks** "
            f"· **{counts['n_smokes']} smoke + {counts['n_demos']} demo configs** | "
            f"[`terraform/`]({REPO_URL}/tree/main/terraform), "
            f"[`notebooks/`]({REPO_URL}/tree/main/notebooks), "
            f"[`configs/`]({REPO_URL}/tree/main/configs) |"
        ),
        VISUAL_INVENTORY_END,
    ]
    return "\n".join(rows)


def render_visual_architecture_inventory(repo_root: Path | None = None) -> str:
    """Render the auto-synced inventory table embedded in ``docs/visual_architecture.md``."""
    return _render_inventory_from_counts(collect_visual_inventory_counts(repo_root))


def sync_visual_architecture_text(text: str, repo_root: Path | None = None) -> str:
    """Sync the live inventory table and Mermaid counts in ``docs/visual_architecture.md``."""
    counts = collect_visual_inventory_counts(repo_root)
    inv_block = _render_inventory_from_counts(counts)
    updated = re.sub(
        rf"{re.escape(VISUAL_INVENTORY_BEGIN)}[\s\S]*?{re.escape(VISUAL_INVENTORY_END)}",
        lambda _: inv_block,
        text,
        count=1,
    )
    subs: tuple[tuple[str, str], ...] = (
        (r"\(\d+ Models Total\)", f"({counts['n_models']} Models Total)"),
        (r"statistical \(\d+\)", f"statistical ({counts['n_stat']})"),
        (r"ml \(\d+\)", f"ml ({counts['n_ml']})"),
        (r"deep_learning \(\d+\)", f"deep_learning ({counts['n_dl']})"),
        (r"automl \(\d+\)", f"automl ({counts['n_automl']})"),
        (r"native \(\d+\)", f"native ({counts['n_native']})"),
        (r"Across \d+ Metrics", f"Across {counts['n_metrics']} Metrics"),
        (r"\d+ Ensemble Strategies", f"{counts['n_strategies']} Ensemble Strategies"),
        (
            r"\(\d+ Strategies in ensembler\.py\)",
            f"({counts['n_strategies']} Strategies in ensembler.py)",
        ),
        (r"\d+ Reconciliation Methods", f"{counts['n_reconcile']} Reconciliation Methods"),
        (
            r"\d+ Composable @tag Modifiers",
            f"{counts['n_variant_tags']} Composable @tag Modifiers",
        ),
        (r"All \d+ Registered Metrics", f"All {counts['n_metrics']} Registered Metrics"),
        (
            r"\d+ Core Operational & Leaderboard Views",
            f"{counts['n_core_views']} Core Operational & Leaderboard Views",
        ),
        (
            r"\d+ Diagnostic & Executive S&OP Views",
            f"{counts['n_diag_views']} Diagnostic & Executive S&OP Views",
        ),
        (r"\d+ Domain Terms", f"{counts['n_glossary']} Domain Terms"),
        (
            r"\d+ Parameterized Golden SQL Queries",
            f"{counts['n_golden']} Parameterized Golden SQL Queries",
        ),
        # Narrowly anchored to the ask_forecast_registry MCP tool box so unrelated
        # mentions of MCP Tool #1..#13 are never rewritten.
        (
            r"MCP Tool #\d+(?=<br/>ask_forecast_registry)",
            f"MCP Tool #{counts['n_mcp_tools']}",
        ),
        (
            r"\d+ Resources, \d+ Tools",
            f"{counts['n_mcp_res']} Resources, {counts['n_mcp_tools']} Tools",
        ),
        (r"\d+ Terraform Modules", f"{counts['n_tf_mods']} Terraform Modules"),
        (r"\d+ Packaging Extras", f"{counts['n_extras']} Packaging Extras"),
        (r"\d+-Smoke Live Suite", f"{counts['n_smokes']}-Smoke Live Suite"),
        (
            r"\d+ Models · \d+ Metrics · \d+ Ensembles",
            f"{counts['n_models']} Models · {counts['n_metrics']} Metrics · "
            f"{counts['n_strategies']} Ensembles",
        ),
        (r"\d+ Glossary Terms", f"{counts['n_glossary']} Glossary Terms"),
        (r"\d+ Golden SQL", f"{counts['n_golden']} Golden SQL"),
        (
            r"\d+ Registry Tables · \d+ Always-On Views",
            f"{counts['n_reg_tables']} Registry Tables · {counts['n_views']} Always-On Views",
        ),
    )
    for pattern, repl in subs:
        updated = re.sub(pattern, repl, updated)
    return updated
