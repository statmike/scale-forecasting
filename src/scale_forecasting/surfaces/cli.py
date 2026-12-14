"""CLI entrypoint for ``scale_forecasting.agent_surfaces`` (Layer-5 leaf)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

from ..errors import configure_cli_logging
from .env_probe import default_repo_root, probe_environment
from .orchestrator import check_agent_surfaces, write_agent_surfaces
from .release import bump_version, render_release_notes


def run_cli(
    argv: list[str] | None = None,
    *,
    repo_root_fn: Callable[[], Path] | None = None,
    write_surfaces_fn: Callable[[Path | None], list[Path]] | None = None,
    bump_version_fn: Callable[..., list[Path]] | None = None,
    render_release_notes_fn: Callable[..., str] | None = None,
) -> int:
    """CLI entry point for generating, checking, or probing agent surfaces."""
    configure_cli_logging()
    parser = argparse.ArgumentParser(
        prog="scale_forecasting.agent_surfaces",
        description="Generate, verify, or probe scale-forecasting AI agent surfaces.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--write",
        action="store_true",
        help="Regenerate JSON Schema, llms.txt, llms-full.txt, and skill reference tables.",
    )
    group.add_argument(
        "--check",
        action="store_true",
        help="Verify all generated agent surface files match code declarations (exit 1 on drift).",
    )
    group.add_argument(
        "--probe-env",
        action="store_true",
        help="Print a JSON report of installed extras, available models, and SF_* readiness.",
    )
    group.add_argument(
        "--bump-version",
        metavar="X.Y.Z",
        help="Atomically bump package version across all version-locked files and surfaces.",
    )
    group.add_argument(
        "--release-notes",
        metavar="X.Y.Z",
        help="Render human-readable GitHub Release notes for version X.Y.Z from CHANGELOG.md.",
    )
    args = parser.parse_args(argv)
    root = repo_root_fn() if repo_root_fn is not None else default_repo_root()
    writer = write_surfaces_fn if write_surfaces_fn is not None else write_agent_surfaces
    notes_renderer = (
        render_release_notes_fn if render_release_notes_fn is not None else render_release_notes
    )

    if args.probe_env:
        print(json.dumps(probe_environment(root), indent=2, sort_keys=True))
        return 0

    if args.bump_version:
        updated = (
            bump_version_fn(args.bump_version, root)
            if bump_version_fn is not None
            else bump_version(args.bump_version, root, write_surfaces_fn=writer)
        )
        for path in updated:
            print(f"updated {path}")
        return 0

    if args.release_notes:
        print(notes_renderer(args.release_notes, root), end="")
        return 0

    if args.write:
        written = writer(root)
        for path in written:
            print(f"wrote {path}")
        return 0

    drifted = check_agent_surfaces(root)
    if drifted:
        for msg in drifted:
            print(f"DRIFT: {msg}", file=sys.stderr)
        return 1
    print("All agent surface files are in sync.")
    return 0
