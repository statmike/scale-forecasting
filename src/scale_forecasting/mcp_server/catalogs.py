"""MCP resource catalog builders and ``resources/read`` dispatcher."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import RunConfig
from ..metrics import METRIC_NAMES, get_metric
from ..models import get_model, list_models
from ..registry.ddl import REGISTRY_TABLE_NAMES, SOURCE_TABLE_NAMES
from ..registry.ids import make_run_id
from ..registry.views import VIEW_NAMES
from ..surfaces.catalogs import GPU_CATALOG, RUNTIME_CATALOG
from ..surfaces.env_probe import probe_environment
from ..surfaces.json_schema import render_run_config_json_schema
from .framing import dumps_json


def build_models_catalog(
    *,
    family: str | None = None,
    available_only: bool = False,
) -> list[dict[str, Any]]:
    """Build the canonical catalog of all registered forecasting models."""
    items: list[dict[str, Any]] = []
    for name in list_models():
        cls = get_model(name)
        if family and cls.family != family:
            continue
        avail = cls.is_available()
        if available_only and not avail:
            continue
        extra = cls.optional_extra or ("gcp" if cls.runtime == "bigquery" else "core")
        items.append(
            {
                "model": name,
                "family": cls.family,
                "runtime": cls.runtime,
                "package": cls.package,
                "package_url": cls.package_url,
                "optional_extra": extra,
                "install_command": (
                    "pip install scale-forecasting"
                    if extra == "core"
                    else f'pip install "scale-forecasting[{extra}]"'
                ),
                "available": avail,
                "gpu_capable": cls.gpu_capable,
                "supports_future_covariates": cls.supports_future_covariates,
                "supports_past_covariates": cls.supports_past_covariates,
                "supports_static_covariates": cls.supports_static_covariates,
                "supports_explainability": cls.supports_explainability,
                "supports_monotonic_constraints": cls.supports_monotonic_constraints,
                "supports_global": cls.supports_global,
                "supports_hybrid": cls.supports_hybrid,
            }
        )
    return items


def build_metrics_catalog() -> list[dict[str, Any]]:
    """Build the canonical catalog of all registered evaluation metrics."""
    items: list[dict[str, Any]] = []
    for name in METRIC_NAMES:
        cls = get_metric(name)
        items.append(
            {
                "name": name,
                "kind": "interval" if cls.needs_intervals else "point",
                "direction": cls.direction,
                "needs_intervals": cls.needs_intervals,
                "needs_train_history": cls.needs_train_history,
                "needs_seasonal_period": cls.needs_seasonal_period,
                "mean_optimal": cls.mean_optimal,
            }
        )
    return items


def build_configs_catalog(repo_root: Path) -> dict[str, list[dict[str, Any]]]:
    """Build the catalog of shipped root demo and smoke configuration files."""
    configs_dir = repo_root / "configs"
    demo_rows: list[dict[str, Any]] = []
    smoke_rows: list[dict[str, Any]] = []
    if configs_dir.is_dir():
        for path in sorted(configs_dir.glob("*.json")):
            if path.name == "compute_fallback.json":
                continue
            cfg = RunConfig.model_validate_json(path.read_text(encoding="utf-8"))
            demo_rows.append(
                {
                    "path": f"configs/{path.name}",
                    "run_name": cfg.run_name,
                    "run_id": make_run_id(cfg),
                    "python_runtime": cfg.python_runtime,
                    "models": list(cfg.models),
                    "backtest_enabled": cfg.backtest.enabled,
                    "ensemble_enabled": cfg.ensemble.enabled,
                }
            )
    smokes_dir = configs_dir / "smokes"
    if smokes_dir.is_dir():
        for path in sorted(smokes_dir.glob("*.json")):
            cfg = RunConfig.model_validate_json(path.read_text(encoding="utf-8"))
            smoke_rows.append(
                {
                    "path": f"configs/smokes/{path.name}",
                    "run_name": cfg.run_name,
                    "run_id": make_run_id(cfg),
                    "python_runtime": cfg.python_runtime,
                    "models": list(cfg.models),
                    "family_overrides": {
                        fam: fc.runtime or cfg.python_runtime
                        for fam, fc in sorted(cfg.compute.families.items())
                    },
                }
            )
    return {"demo_configs": demo_rows, "smoke_configs": smoke_rows}


def build_views_catalog() -> dict[str, Any]:
    """Build the canonical BigQuery source, registry table, and SQL view catalog."""
    return {
        "source_tables": [
            *SOURCE_TABLE_NAMES,
            "source_series_covariates_iceberg",
            "source_series_covariates_native",
        ],
        "registry_tables": list(REGISTRY_TABLE_NAMES),
        "views": list(VIEW_NAMES),
    }


def read_mcp_resource(uri: str, *, repo_root: Path) -> dict[str, Any]:
    """Read one MCP resource payload by URI."""
    if uri == "forecast://environment":
        text = dumps_json(probe_environment(repo_root))
        mime = "application/json"
    elif uri == "forecast://schema/run-config":
        text = render_run_config_json_schema()
        mime = "application/schema+json"
    elif uri == "forecast://catalog/models":
        text = dumps_json(build_models_catalog())
        mime = "application/json"
    elif uri == "forecast://catalog/metrics":
        text = dumps_json(build_metrics_catalog())
        mime = "application/json"
    elif uri == "forecast://catalog/runtimes":
        text = dumps_json(
            {"runtimes": [dict(r) for r in RUNTIME_CATALOG], "gpus": [dict(g) for g in GPU_CATALOG]}
        )
        mime = "application/json"
    elif uri == "forecast://catalog/configs":
        text = dumps_json(build_configs_catalog(repo_root))
        mime = "application/json"
    elif uri == "forecast://catalog/views":
        text = dumps_json(build_views_catalog())
        mime = "application/json"
    else:
        raise ValueError(f"Unknown resource URI: {uri!r}")

    return {"contents": [{"uri": uri, "mimeType": mime, "text": text}]}
