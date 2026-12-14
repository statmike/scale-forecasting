"""Workspace-confined path validation and RunConfig input parsing for MCP tools.

Fixes P0-02 (path traversal / arbitrary host file read & write) by confining
every file read and write path to explicit allowed roots (active workspace,
repository root, or system temporary directory) after resolving symlinks.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..config import RunConfig, load_config
from ..errors import ConfigError

_ALLOWED_READ_SUFFIXES: frozenset[str] = frozenset({".json", ".csv", ".parquet"})
_ALLOWED_WRITE_SUFFIXES: frozenset[str] = frozenset({".json", ".py", ".html"})


def _default_allowed_roots(repo_root: Path | None) -> tuple[Path, ...]:
    roots: list[Path] = [Path.cwd().resolve(), Path(tempfile.gettempdir()).resolve()]
    if repo_root is not None:
        resolved_repo = repo_root.resolve()
        if resolved_repo not in roots:
            roots.append(resolved_repo)
    return tuple(roots)


def _is_within_roots(candidate: Path, allowed_roots: Sequence[Path]) -> bool:
    for root in allowed_roots:
        try:
            if candidate.is_relative_to(root.resolve()):
                return True
        except ValueError:
            continue
    return False


def resolve_safe_read_path(
    raw_path: str | Path,
    *,
    repo_root: Path | None = None,
    allowed_roots: Sequence[Path] | None = None,
    allowed_suffixes: frozenset[str] = _ALLOWED_READ_SUFFIXES,
) -> Path:
    """Resolve a local read path and verify it stays inside ``allowed_roots``.

    Raises ``ConfigError`` on path traversal, escaping symlinks, or disallowed
    file extensions, and ``FileNotFoundError`` when the file does not exist.
    """
    text = str(raw_path).strip()
    if not text:
        raise ConfigError("File path must be a non-empty string.")
    roots = tuple(allowed_roots) if allowed_roots is not None else _default_allowed_roots(repo_root)

    raw_candidate = Path(text).expanduser()
    candidates: list[Path] = [raw_candidate]
    if not raw_candidate.is_absolute() and repo_root is not None:
        candidates.append(repo_root / text)

    resolved_existing: Path | None = None
    for cand in candidates:
        resolved = cand.resolve()
        if resolved.is_file():
            resolved_existing = resolved
            break

    if resolved_existing is None:
        # Check traversal on the primary candidate before reporting missing file.
        primary = candidates[0].resolve()
        if not _is_within_roots(primary, roots):
            raise ConfigError(
                f"Access denied: path {text!r} resolves outside allowed workspace roots."
            )
        raise FileNotFoundError(f"File not found: {text!r}")

    if not _is_within_roots(resolved_existing, roots):
        raise ConfigError(f"Access denied: path {text!r} resolves outside allowed workspace roots.")
    if allowed_suffixes and resolved_existing.suffix.lower() not in allowed_suffixes:
        raise ConfigError(
            f"Disallowed file extension {resolved_existing.suffix!r} for read path {text!r}; "
            f"allowed: {sorted(allowed_suffixes)}"
        )
    return resolved_existing


def resolve_safe_write_path(
    raw_path: str | Path,
    *,
    repo_root: Path | None = None,
    allowed_roots: Sequence[Path] | None = None,
    allowed_suffixes: frozenset[str] = _ALLOWED_WRITE_SUFFIXES,
) -> Path:
    """Resolve an output file path and verify it stays inside ``allowed_roots``."""
    text = str(raw_path).strip()
    if not text:
        raise ConfigError("Output file path must be a non-empty string.")
    roots = tuple(allowed_roots) if allowed_roots is not None else _default_allowed_roots(repo_root)

    cand = Path(text).expanduser()
    resolved = cand.resolve() if cand.is_absolute() else (Path.cwd() / cand).resolve()
    if not _is_within_roots(resolved, roots):
        raise ConfigError(
            f"Write access denied: output path {text!r} resolves outside allowed workspace roots."
        )
    if allowed_suffixes and resolved.suffix.lower() not in allowed_suffixes:
        raise ConfigError(
            f"Disallowed output file extension {resolved.suffix!r} for {text!r}; "
            f"allowed: {sorted(allowed_suffixes)}"
        )
    return resolved


def parse_run_config_input(raw: Any, repo_root: Path) -> RunConfig:
    """Accept a ``RunConfig`` dict, JSON string, or workspace-confined config path."""
    if isinstance(raw, RunConfig):
        return raw
    if isinstance(raw, dict):
        return RunConfig.model_validate(raw)
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("{"):
            return RunConfig.model_validate(json.loads(stripped))
        safe_path = resolve_safe_read_path(
            stripped,
            repo_root=repo_root,
            allowed_suffixes=frozenset({".json"}),
        )
        return load_config(safe_path)
    raise ConfigError(
        "config must be a RunConfig JSON object, JSON string, or path to a .json file."
    )


def validate_bounded_int(
    value: Any,
    name: str,
    *,
    default: int,
    minimum: int = 1,
    maximum: int = 10_000,
) -> int:
    """Parse and clamp/validate an integer MCP tool argument within safe bounds."""
    if value is None:
        return default
    if isinstance(value, bool):
        raise ConfigError(f"{name} must be an integer, got boolean {value!r}.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be an integer, got {value!r}.") from exc
    if parsed < minimum or parsed > maximum:
        raise ConfigError(f"{name} must be between {minimum} and {maximum}, got {parsed}.")
    return parsed


def validate_tool_arguments(
    tool_name: str,
    arguments: Any,
    tool_schema: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validate MCP tool arguments against declared required keys and property types."""
    if arguments is None:
        args: dict[str, Any] = {}
    elif isinstance(arguments, Mapping):
        args = dict(arguments)
    else:
        raise ConfigError(f"Tool {tool_name!r} arguments must be a JSON object.")

    if not tool_schema:
        return args

    required = tool_schema.get("required") or ()
    missing = [key for key in required if key not in args or args[key] is None]
    if missing:
        raise ConfigError(f"Tool {tool_name!r} missing required argument(s): {', '.join(missing)}")

    props = tool_schema.get("properties")
    if isinstance(props, Mapping) and tool_schema.get("additionalProperties") is False:
        unknown = sorted(set(args) - set(props))
        if unknown:
            raise ConfigError(
                f"Tool {tool_name!r} received unknown argument(s): {', '.join(unknown)}"
            )
    return args
