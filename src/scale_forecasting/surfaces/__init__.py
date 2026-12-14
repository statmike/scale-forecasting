"""Canonical AI agent surfaces subpackage (schemas, llms bundles, skills, release tools).

Uses PEP 562 lazy ``__getattr__`` so importing lightweight leaves like
``surfaces.catalogs`` or ``surfaces.json_schema`` never triggers full
orchestrator initialization.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

_EXPORTS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "ALL_EXTRA_MODULES": (".catalogs", "ALL_EXTRA_MODULES"),
        "EXTRA_DESCRIPTIONS": (".catalogs", "EXTRA_DESCRIPTIONS"),
        "GPU_CATALOG": (".catalogs", "GPU_CATALOG"),
        "NORMALIZATION_RULES": (".catalogs", "NORMALIZATION_RULES"),
        "RUNTIME_CATALOG": (".catalogs", "RUNTIME_CATALOG"),
        "VARIANT_SYNTAX_ROWS": (".catalogs", "VARIANT_SYNTAX_ROWS"),
        "adc_present": (".env_probe", "adc_present"),
        "default_repo_root": (".env_probe", "default_repo_root"),
        "probe_environment": (".env_probe", "probe_environment"),
        "build_run_config_json_schema": (".json_schema", "build_run_config_json_schema"),
        "render_run_config_json_schema": (".json_schema", "render_run_config_json_schema"),
        "render_skill_catalog_reference": (".skill_refs", "render_skill_catalog_reference"),
        "render_skill_config_reference": (".skill_refs", "render_skill_config_reference"),
        "render_skill_execution_paths_reference": (
            ".skill_refs",
            "render_skill_execution_paths_reference",
        ),
        "render_llms_full_txt": (".llms_bundle", "render_llms_full_txt"),
        "render_llms_txt": (".llms_bundle", "render_llms_txt"),
        "collect_visual_inventory_counts": (".visual_sync", "collect_visual_inventory_counts"),
        "render_visual_architecture_inventory": (
            ".visual_sync",
            "render_visual_architecture_inventory",
        ),
        "sync_visual_architecture_text": (".visual_sync", "sync_visual_architecture_text"),
        "check_agent_surfaces": (".orchestrator", "check_agent_surfaces"),
        "expected_agent_surface_files": (".orchestrator", "expected_agent_surface_files"),
        "write_agent_surfaces": (".orchestrator", "write_agent_surfaces"),
        "bump_version": (".release", "bump_version"),
        "render_release_notes": (".release", "render_release_notes"),
        "run_cli": (".cli", "run_cli"),
    }
)

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Resolve surface exports lazily on first attribute access."""
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    mod_rel, attr = spec
    mod = importlib.import_module(mod_rel, __name__)
    return getattr(mod, attr)
