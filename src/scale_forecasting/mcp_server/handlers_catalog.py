"""MCP handlers for environment probing, catalogs, config schema, and dry-run validation."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from ..benchmarks import benchmark_catalog
from ..config import estimate_workload
from ..dag import dag_nodes, group_models_by_family, plan_dag
from ..models import get_model
from ..policy.constants import EXPOSURE_TIERS, SCALE_REGIMES
from ..registry.ids import make_run_id
from ..surfaces.catalogs import ALL_EXTRA_MODULES, EXTRA_DESCRIPTIONS, GPU_CATALOG, RUNTIME_CATALOG
from ..surfaces.env_probe import probe_environment
from ..surfaces.json_schema import build_run_config_json_schema
from .catalogs import (
    build_configs_catalog,
    build_metrics_catalog,
    build_models_catalog,
    build_views_catalog,
)
from .validation import parse_run_config_input


def handle_catalog_tool(
    name: str,
    args: dict[str, Any],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Dispatch catalog, environment, schema, and dry-run validation MCP tools."""
    if name == "probe_environment":
        return probe_environment(repo_root)

    if name == "list_catalog":
        category = str(args.get("category", "all"))
        family = args.get("family")
        available_only = bool(args.get("available_only", False))
        models = build_models_catalog()
        if family:
            models = [m for m in models if m["family"] == family]
        if available_only:
            models = [m for m in models if m["available"]]

        extras_list = [
            {
                "extra": ext,
                "install_command": f'pip install "scale-forecasting[{ext}]"',
                "probe_modules": list(mods),
                "description": EXTRA_DESCRIPTIONS[ext],
            }
            for ext, mods in ALL_EXTRA_MODULES.items()
        ]
        catalog_map: dict[str, Any] = {
            "models": models,
            "metrics": build_metrics_catalog(),
            "runtimes": [dict(r) for r in RUNTIME_CATALOG],
            "gpus": [dict(g) for g in GPU_CATALOG],
            "extras": extras_list,
            "views": build_views_catalog(),
            "configs": build_configs_catalog(repo_root),
            "benchmarks": benchmark_catalog().to_dict(orient="records"),
            "auto_tiers": {
                "exposure_tiers": [{"tier": t, **meta} for t, meta in EXPOSURE_TIERS.items()],
                "scale_regimes": [{"scale_regime": s, **meta} for s, meta in SCALE_REGIMES.items()],
                "where_options": ["auto", "local", "bigquery", "cloud_cpu", "cloud_all"],
                "optimization_goals": ["accuracy", "probabilistic", "service_level", "fast"],
            },
        }
        if category == "all":
            return catalog_map
        if category not in catalog_map:
            raise ValueError(f"Unknown catalog category: {category!r}")
        return {category: catalog_map[category]}

    if name == "inspect_config_schema":
        schema = build_run_config_json_schema()
        section = args.get("section")
        if not section:
            return {
                "$id": schema["$id"],
                "top_level_properties": schema.get("properties", {}),
                "required": schema.get("required", []),
                "available_defs": sorted(schema.get("$defs", {}).keys()),
            }
        defs = schema.get("$defs", {})
        props = schema.get("properties", {})
        if section in defs:
            return {"section": section, "definition": defs[section]}
        if section in props:
            prop_def = props[section]
            ref = prop_def.get("$ref", "")
            def_name = ref.split("/")[-1] if ref.startswith("#/$defs/") else None
            return {
                "section": section,
                "property": prop_def,
                "definition": defs.get(def_name) if def_name else None,
            }
        for def_key, def_val in defs.items():
            if def_key.lower() == str(section).lower():
                return {"section": def_key, "definition": def_val}
        raise ValueError(
            f"Unknown schema section {section!r}; available properties={sorted(props)}, "
            f"$defs={sorted(defs)}"
        )

    if name == "validate_and_dry_run":
        from ..profiling.duration import predict_run_duration

        cfg = parse_run_config_input(args["config"], repo_root)
        n_series = args.get("n_series")
        if n_series is not None:
            cfg = cfg.with_series_limit(int(n_series))
        if args.get("ignore_unavailable_models"):
            cfg = cfg.with_available_models()
        run_id = make_run_id(cfg)
        workload = estimate_workload(cfg)
        duration_est = predict_run_duration(cfg)
        run_dag = plan_dag(cfg)
        nodes = dag_nodes(run_dag)
        by_family = group_models_by_family(cfg)
        missing_local = []
        for mname in cfg.models:
            mcls = get_model(mname)
            if not mcls.is_available():
                ext = mcls.optional_extra or ("gcp" if mcls.runtime == "bigquery" else "core")
                missing_local.append(
                    {
                        "model": mname,
                        "family": mcls.family,
                        "extra": ext,
                        "install_command": f'pip install "scale-forecasting[{ext}]"',
                    }
                )
        resolved_families = {
            job.family: (
                dataclasses.asdict(job.compute)
                if job.compute is not None
                else {"family": "native", "runtime": "bigquery", "hardware": "cpu"}
            )
            for job in run_dag.jobs
        }
        return {
            "valid": True,
            "run_id": run_id,
            "workload": dataclasses.asdict(workload),
            "duration_estimate": duration_est.to_dict(),
            "families": {fam: list(ms) for fam, ms in by_family.items()},
            "resolved_family_compute": resolved_families,
            "dag_nodes": [dataclasses.asdict(n) for n in nodes],
            "missing_local_model_extras": missing_local,
            "normalized_config": cfg.model_dump(mode="json"),
        }

    raise ValueError(f"Unknown catalog tool: {name!r}")
