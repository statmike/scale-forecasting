"""File-level generation and drift verification for AI agent surfaces."""

from __future__ import annotations

from pathlib import Path

from .env_probe import default_repo_root
from .json_schema import render_run_config_json_schema
from .llms_bundle import render_llms_full_txt, render_llms_txt
from .skill_refs import (
    render_skill_catalog_reference,
    render_skill_config_reference,
    render_skill_execution_paths_reference,
)
from .visual_sync import (
    VISUAL_INVENTORY_BEGIN,
    VISUAL_INVENTORY_END,
    sync_visual_architecture_text,
)


def expected_agent_surface_files(repo_root: Path | None = None) -> dict[Path, str]:
    """Return ``{path: expected_content}`` for all 6 code-generated agent files."""
    root = repo_root or default_repo_root()
    refs_dir = root / "skills" / "scale-forecasting" / "references"
    return {
        root / "docs" / "schemas" / "run_config.schema.json": render_run_config_json_schema(),
        root / "docs" / "llms.txt": render_llms_txt(),
        root / "docs" / "llms-full.txt": render_llms_full_txt(root),
        refs_dir / "config_reference.md": render_skill_config_reference(),
        refs_dir / "catalog_reference.md": render_skill_catalog_reference(root),
        refs_dir / "execution_paths_and_ops.md": render_skill_execution_paths_reference(),
    }


def write_agent_surfaces(repo_root: Path | None = None) -> list[Path]:
    """Write all 6 generated agent surface files and sync ``docs/visual_architecture.md``."""
    root = repo_root or default_repo_root()
    expected = expected_agent_surface_files(root)
    written: list[Path] = []
    for path, content in expected.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        written.append(path)
    visual_path = root / "docs" / "visual_architecture.md"
    if visual_path.is_file():
        raw = visual_path.read_text(encoding="utf-8")
        synced = sync_visual_architecture_text(raw, root)
        if synced != raw:
            visual_path.write_text(synced, encoding="utf-8")
    return written


def check_agent_surfaces(repo_root: Path | None = None) -> list[str]:
    """Return a list of drift errors if any generated agent surface file is missing or stale."""
    root = repo_root or default_repo_root()
    expected = expected_agent_surface_files(root)
    drifted: list[str] = []
    for path, content in expected.items():
        rel = path.relative_to(root)
        if not path.is_file():
            drifted.append(f"{rel}: missing on disk (run `make agent-surfaces`)")
            continue
        actual = path.read_text(encoding="utf-8")
        if actual != content:
            drifted.append(
                f"{rel}: out of sync with canonical code declarations (run `make agent-surfaces`)"
            )
    visual_path = root / "docs" / "visual_architecture.md"
    if visual_path.is_file():
        actual_visual = visual_path.read_text(encoding="utf-8")
        if (
            VISUAL_INVENTORY_BEGIN not in actual_visual
            or VISUAL_INVENTORY_END not in actual_visual
            or actual_visual != sync_visual_architecture_text(actual_visual, root)
        ):
            drifted.append(
                "docs/visual_architecture.md: out of sync with canonical code declarations "
                "(run `make agent-surfaces`)"
            )
    return drifted
