"""Staged atomic version bumping and GitHub Release notes rendering."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from ..metrics import METRIC_NAMES
from ..models import get_model, list_models
from .catalogs import REPO_URL, RUNTIME_CATALOG, SITE_BASE
from .env_probe import default_repo_root
from .orchestrator import write_agent_surfaces

_SEMVER_RE = re.compile(
    r"^\d+\.\d+\.\d+(?:(?:a|b|rc)\d+|\.post\d+|\.dev\d+|-[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)?(?:\+[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)?$"
)


def _replace_in_toml_project_section(text: str, version: str) -> tuple[str, int]:
    """Replace ``version = "..."`` strictly inside ``[project]``."""
    section_match = re.search(r"(?ms)^\[project\]\s*\n(.*?)(?=^\[|\Z)", text)
    if section_match is None:
        return text, 0
    body = section_match.group(1)
    new_body, count = re.subn(
        r'(?m)^version\s*=\s*"[^"]+"',
        f'version = "{version}"',
        body,
        count=1,
    )
    if count == 0:
        return text, 0
    start, end = section_match.span(1)
    return text[:start] + new_body + text[end:], count


def _replace_in_yaml_frontmatter(text: str, version: str) -> tuple[str, int]:
    """Replace ``version: ...`` strictly inside leading YAML frontmatter."""
    fm_match = re.match(r"\A---\s*\n(.*?)\n---\s*\n", text, flags=re.DOTALL)
    if fm_match is None:
        return text, 0
    frontmatter = fm_match.group(1)
    new_fm, count = re.subn(
        r"(?m)^(\s*version:\s*)\S+",
        rf"\g<1>{version}",
        frontmatter,
        count=1,
    )
    if count == 0:
        return text, 0
    start, end = fm_match.span(1)
    return text[:start] + new_fm + text[end:], count


def bump_version(
    new_version: str,
    repo_root: Path | None = None,
    *,
    release_date: str | None = None,
    write_surfaces_fn: Callable[[Path | None], list[Path]] | None = None,
) -> list[Path]:
    """Stage and atomically apply package version updates across version-locked files."""
    ver = new_version.strip().removeprefix("v")
    if not _SEMVER_RE.match(ver):
        raise ValueError(f"Invalid semantic version {new_version!r}; expected 'MAJOR.MINOR.PATCH'.")
    root = repo_root or default_repo_root()
    rel_date = release_date or datetime.now(UTC).strftime("%Y-%m-%d")

    staged_writes: list[tuple[Path, str]] = []

    pyproject_path = root / "pyproject.toml"
    if pyproject_path.is_file():
        text = pyproject_path.read_text(encoding="utf-8")
        new_text, count = _replace_in_toml_project_section(text, ver)
        if count:
            staged_writes.append((pyproject_path, new_text))

    init_path = root / "src" / "scale_forecasting" / "__init__.py"
    if init_path.is_file():
        text = init_path.read_text(encoding="utf-8")
        new_text, count = re.subn(
            r'(?m)^(\s*__version__\s*=\s*)"[^"]+"',
            rf'\1"{ver}"',
            text,
            count=1,
        )
        if count:
            staged_writes.append((init_path, new_text))

    plugin_path = root / "plugin.json"
    if plugin_path.is_file():
        plugin_data = json.loads(plugin_path.read_text(encoding="utf-8"))
        plugin_data["version"] = ver
        staged_writes.append((plugin_path, json.dumps(plugin_data, indent=2) + "\n"))

    skill_path = root / "skills" / "scale-forecasting" / "SKILL.md"
    if skill_path.is_file():
        text = skill_path.read_text(encoding="utf-8")
        new_text, count = _replace_in_yaml_frontmatter(text, ver)
        if count:
            staged_writes.append((skill_path, new_text))

    citation_path = root / "CITATION.cff"
    if citation_path.is_file():
        text = citation_path.read_text(encoding="utf-8")
        new_text, c_ver = re.subn(
            r'(?m)^version:\s*"[^"]+"',
            f'version: "{ver}"',
            text,
            count=1,
        )
        new_text, c_date = re.subn(
            r'(?m)^date-released:\s*"[^"]+"',
            f'date-released: "{rel_date}"',
            new_text,
            count=1,
        )
        if c_ver or c_date:
            staged_writes.append((citation_path, new_text))

    changelog_path = root / "CHANGELOG.md"
    if changelog_path.is_file():
        text = changelog_path.read_text(encoding="utf-8")
        if f"## [{ver}]" not in text:
            stub = (
                f"## [Unreleased]\n\n---\n\n"
                f"## [{ver}] - {rel_date}\n\n"
                f"### Changed\n\n"
                f"- Release `{ver}`.\n\n---"
            )
            if "## [Unreleased]\n\n---" in text:
                new_text = text.replace("## [Unreleased]\n\n---", stub, 1)
            else:
                new_text = text + f"\n## [{ver}] - {rel_date}\n"
            staged_writes.append((changelog_path, new_text))

    cloudbuild_path = root / "docker" / "cloudbuild.yaml"
    if cloudbuild_path.is_file():
        text = cloudbuild_path.read_text(encoding="utf-8")
        new_text, count = re.subn(
            r'(?m)^(\s*_VERSION_TAG:\s*)"[^"]+"',
            rf'\1"v{ver}"',
            text,
            count=1,
        )
        if count:
            staged_writes.append((cloudbuild_path, new_text))

    # Commit all staged edits together only after every file validated cleanly.
    updated: list[Path] = []
    for path, content in staged_writes:
        path.write_text(content, encoding="utf-8")
        updated.append(path)

    if (root / "mkdocs.yml").is_file():
        writer = write_surfaces_fn if write_surfaces_fn is not None else write_agent_surfaces
        updated.extend(writer(root))

    return updated


def render_release_notes(version: str, repo_root: Path | None = None) -> str:
    """Render human-first GitHub Release notes for ``version`` from ``CHANGELOG.md``."""
    ver = version.strip().removeprefix("v")
    base_ver = re.sub(r"rc\d+$", "", ver)
    root = repo_root or default_repo_root()
    changelog_path = root / "CHANGELOG.md"
    if not changelog_path.is_file() and repo_root is None:
        cwd_changelog = Path.cwd() / "CHANGELOG.md"
        if cwd_changelog.is_file():
            changelog_path = cwd_changelog
    section_body = ""
    if changelog_path.is_file():
        text = changelog_path.read_text(encoding="utf-8")
        for candidate in (ver, base_ver):
            pattern = re.compile(
                rf"(?ms)^## \[{re.escape(candidate)}\][^\n]*\n(.*?)(?=^## \[|\Z)",
            )
            match = pattern.search(text)
            if match:
                section_body = match.group(1).strip().rstrip("-").strip()
                break

    if not section_body:
        section_body = f"Release `v{ver}` of `scale-forecasting`."

    highlights = [line for line in section_body.splitlines() if line.startswith("- **")]
    hl_block = (
        "\n".join(highlights[:6]) if highlights else f"- Release `v{ver}` of `scale-forecasting`."
    )

    all_models = list_models()
    n_core_models = sum(
        1
        for m in all_models
        if get_model(m).runtime == "python" and not get_model(m).optional_extra
    )
    n_models = len(all_models)
    n_metrics = len(METRIC_NAMES)
    n_runtimes = len(RUNTIME_CATALOG)

    lines = [
        f"# `scale-forecasting` v{ver}",
        "",
        "## Highlights at a Glance",
        "",
        hl_block,
        "",
        "## Installation & Upgrade",
        "",
        "```bash",
        (
            f"# Core offline package (playground, {n_core_models} statistical/ML models, "
            f"{n_metrics} metrics, Auto-Forecaster, MCP server)"
        ),
        f'pip install --upgrade "scale-forecasting=={ver}"',
        "",
        "# With Google Cloud runtimes (BigQuery, Dataproc Spark, Vertex AI, Ray, GCE, GKE)",
        f'pip install --upgrade "scale-forecasting[gcp]=={ver}"',
        "",
        (
            f"# Complete installation (all {n_models} models, "
            f"all {n_runtimes} cloud runtimes, notebooks)"
        ),
        f'pip install --upgrade "scale-forecasting[all]=={ver}"',
        "```",
        "",
        "---",
        "",
        f"## Detailed Release Notes (`v{ver}`)",
        "",
        section_body,
        "",
        "---",
        "",
        "## Documentation & Quick Links",
        "",
        f"- **Documentation Site:** {SITE_BASE}/",
        f"- **Auto-Forecaster & Bounded `autofocus`:** {SITE_BASE}/auto_forecaster/",
        f"- **Forecaster's Workbench:** {SITE_BASE}/forecaster_workbench/",
        f"- **AI Agents, Skills & MCP Guide:** {SITE_BASE}/agent_and_mcp_guide/",
        f"- **Live Cloud Validation Ledger:** {SITE_BASE}/validation/",
        f"- **Full Changelog:** {REPO_URL}/blob/main/CHANGELOG.md",
        "",
    ]
    return "\n".join(lines)
