"""Backward-compatible facade for AI agent surfaces and release tooling.

Re-exports all public symbols from ``scale_forecasting.surfaces`` while
preserving module-level monkeypatch hooks (``_default_repo_root``,
``write_agent_surfaces``) expected by unit tests and CLI callers.
"""

from __future__ import annotations

from pathlib import Path

from .surfaces.catalogs import (
    ALL_EXTRA_MODULES,
    EXTRA_DESCRIPTIONS,
    GPU_CATALOG,
    RUNTIME_CATALOG,
)
from .surfaces.catalogs import (
    NORMALIZATION_RULES as _NORMALIZATION_RULES,
)
from .surfaces.catalogs import (
    VARIANT_SYNTAX_ROWS as _VARIANT_SYNTAX_ROWS,
)
from .surfaces.cli import run_cli
from .surfaces.env_probe import default_repo_root as _default_repo_root_impl
from .surfaces.env_probe import probe_environment as _probe_environment_impl
from .surfaces.json_schema import build_run_config_json_schema, render_run_config_json_schema
from .surfaces.llms_bundle import render_llms_full_txt, render_llms_txt
from .surfaces.orchestrator import (
    check_agent_surfaces as _check_agent_surfaces_impl,
)
from .surfaces.orchestrator import (
    expected_agent_surface_files as _expected_agent_surface_files_impl,
)
from .surfaces.orchestrator import (
    write_agent_surfaces as _write_agent_surfaces_impl,
)
from .surfaces.release import bump_version as _bump_version_impl
from .surfaces.release import render_release_notes as _render_release_notes_impl
from .surfaces.skill_refs import (
    render_skill_catalog_reference,
    render_skill_config_reference,
    render_skill_execution_paths_reference,
)
from .surfaces.visual_sync import (
    render_visual_architecture_inventory,
    sync_visual_architecture_text,
)

__all__ = [
    "ALL_EXTRA_MODULES",
    "EXTRA_DESCRIPTIONS",
    "GPU_CATALOG",
    "RUNTIME_CATALOG",
    "_NORMALIZATION_RULES",
    "_VARIANT_SYNTAX_ROWS",
    "build_run_config_json_schema",
    "bump_version",
    "check_agent_surfaces",
    "expected_agent_surface_files",
    "main",
    "probe_environment",
    "render_llms_full_txt",
    "render_llms_txt",
    "render_release_notes",
    "render_run_config_json_schema",
    "render_skill_catalog_reference",
    "render_skill_config_reference",
    "render_skill_execution_paths_reference",
    "render_visual_architecture_inventory",
    "sync_visual_architecture_text",
    "write_agent_surfaces",
]


def _default_repo_root() -> Path:
    return _default_repo_root_impl()


def probe_environment(repo_root: Path | None = None) -> dict[str, object]:
    """Inspect active Python environment, extras, models, and GCP readiness."""
    return _probe_environment_impl(repo_root or _default_repo_root())


def expected_agent_surface_files(repo_root: Path | None = None) -> dict[Path, str]:
    """Return ``{path: expected_content}`` for all 6 code-generated agent files."""
    return _expected_agent_surface_files_impl(repo_root or _default_repo_root())


def write_agent_surfaces(repo_root: Path | None = None) -> list[Path]:
    """Write all 6 generated agent surface files and sync ``docs/visual_architecture.md``."""
    return _write_agent_surfaces_impl(repo_root or _default_repo_root())


def check_agent_surfaces(repo_root: Path | None = None) -> list[str]:
    """Return a list of drift errors if any generated agent surface file is missing or stale."""
    return _check_agent_surfaces_impl(repo_root or _default_repo_root())


def bump_version(
    new_version: str,
    repo_root: Path | None = None,
    *,
    release_date: str | None = None,
) -> list[Path]:
    """Atomically update package version across all version-locked files."""
    return _bump_version_impl(
        new_version,
        repo_root or _default_repo_root(),
        release_date=release_date,
        write_surfaces_fn=write_agent_surfaces,
    )


def render_release_notes(version: str, repo_root: Path | None = None) -> str:
    """Render GitHub Release notes for ``version`` from ``CHANGELOG.md``."""
    if repo_root is None:
        root = _default_repo_root()
        if not (root / "CHANGELOG.md").is_file():
            cwd_changelog = Path.cwd() / "CHANGELOG.md"
            if cwd_changelog.is_file():
                root = Path.cwd()
        return _render_release_notes_impl(version, root)
    return _render_release_notes_impl(version, repo_root)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for generating, checking, or probing agent surfaces."""
    return run_cli(
        argv,
        repo_root_fn=_default_repo_root,
        write_surfaces_fn=write_agent_surfaces,
        bump_version_fn=bump_version,
        render_release_notes_fn=render_release_notes,
    )


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(main())
