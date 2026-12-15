"""Registry table snapshot (BigQuery CLONE) and GCS EXPORT DATA operations."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..errors import get_logger
from .ddl import REGISTRY_TABLE_NAMES
from .tables import bigquery_client, resolve_settings

if TYPE_CHECKING:
    from ..settings import Settings

_log = get_logger(__name__)

EXPORT_FORMATS: tuple[str, ...] = ("PARQUET", "JSON")
_SUFFIX_RE = re.compile(r"^[A-Za-z0-9_]{1,64}$")
_DATASET_REF_RE = re.compile(r"^[A-Za-z0-9_-]+\.[A-Za-z0-9_]{1,1024}$")
_TABLE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,1023}$")
_UNSAFE_URI_RE = re.compile(r"['\\\s\x00-\x1f\x7f;]")


def _validate_dataset_ref(ref: str, *, role: str) -> str:
    clean = ref.strip()
    if not _DATASET_REF_RE.fullmatch(clean):
        raise ValueError(
            f"{role} dataset must be 'project.dataset' with valid BigQuery characters, got {ref!r}"
        )
    return clean


def _validate_tables(tables: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for name in tables:
        if not isinstance(name, str) or not _TABLE_NAME_RE.fullmatch(name):
            raise ValueError(f"invalid BigQuery table name {name!r}")
        out.append(name)
    return tuple(out)


def render_snapshot_sql(
    source_dataset: str,
    target_dataset: str,
    suffix: str,
    *,
    tables: Sequence[str] = REGISTRY_TABLE_NAMES,
    expiration_days: int | None = None,
) -> dict[str, str]:
    """``{table: CREATE SNAPSHOT TABLE ...}`` — a point-in-time copy of the registry (pure)."""
    clean_source = _validate_dataset_ref(source_dataset, role="snapshot source")
    clean_target = _validate_dataset_ref(target_dataset, role="snapshot target")
    if not isinstance(suffix, str) or not _SUFFIX_RE.fullmatch(suffix.strip()):
        raise ValueError(f"snapshot suffix must match ^[A-Za-z0-9_]{{1,64}}$, got {suffix!r}")
    clean_suffix = suffix.strip()
    valid_tables = _validate_tables(tables)

    options = ""
    if expiration_days is not None:
        if (
            isinstance(expiration_days, bool)
            or not isinstance(expiration_days, int)
            or expiration_days <= 0
        ):
            raise ValueError(f"expiration_days must be positive, got {expiration_days}")
        options = (
            "\nOPTIONS (expiration_timestamp = "
            f"TIMESTAMP_ADD(CURRENT_TIMESTAMP(), INTERVAL {expiration_days} DAY))"
        )
    return {
        name: (
            f"CREATE SNAPSHOT TABLE IF NOT EXISTS `{clean_target}.{name}_{clean_suffix}`\n"
            f"CLONE `{clean_source}.{name}`{options};"
        )
        for name in valid_tables
    }


def render_export_sql(
    dataset: str,
    destination_root: str,
    *,
    fmt: str = "PARQUET",
    tables: Sequence[str] = REGISTRY_TABLE_NAMES,
) -> dict[str, str]:
    """``{table: EXPORT DATA ...}`` — dump the registry to GCS for offline analysis (pure)."""
    clean_dataset = _validate_dataset_ref(dataset, role="export source")
    fmt_up = fmt.upper()
    if fmt_up not in EXPORT_FORMATS:
        raise ValueError(f"unsupported export format {fmt!r}; expected one of {EXPORT_FORMATS}")
    clean_root = destination_root.strip().rstrip("/")
    if (
        not clean_root.startswith("gs://")
        or len(clean_root) <= 5
        or _UNSAFE_URI_RE.search(clean_root)
    ):
        raise ValueError(
            f"destination_root must be a valid gs:// URI without quotes, spaces, or control chars, "
            f"got {destination_root!r}"
        )
    valid_tables = _validate_tables(tables)
    bq_format = "NEWLINE_DELIMITED_JSON" if fmt_up == "JSON" else "PARQUET"
    ext = "json" if fmt_up == "JSON" else "parquet"
    return {
        name: (
            "EXPORT DATA OPTIONS (\n"
            f"  uri = '{clean_root}/{name}/{name}-*.{ext}',\n"
            f"  format = '{bq_format}',\n"
            "  overwrite = true\n"
            ") AS\n"
            f"SELECT * FROM `{clean_dataset}.{name}`;"
        )
        for name in valid_tables
    }


def snapshot(
    suffix: str,
    *,
    settings: Settings | None = None,
    into: str | None = None,
    expiration_days: int | None = None,
) -> dict[str, str]:  # pragma: no cover - GCP I/O, @gcp smoke
    """Take a BigQuery table snapshot of each registry table; return ``{table: snapshot ref}``."""
    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    target = into or resolved.registry_dataset_ref
    statements = render_snapshot_sql(
        resolved.registry_dataset_ref, target, suffix, expiration_days=expiration_days
    )
    client = bigquery_client(resolved.project_id)
    out: dict[str, str] = {}
    for name, statement in statements.items():
        try:
            client.query(statement).result()
        except Exception as exc:  # re-raised with table context
            raise RegistryError(f"snapshot failed on {name}: {exc}") from exc
        out[name] = f"{target}.{name}_{suffix}"
    _log.info("snapshotted %d tables into %s (*_%s)", len(out), target, suffix)
    return out


def export(
    destination_root: str,
    *,
    fmt: str = "PARQUET",
    settings: Settings | None = None,
) -> dict[str, str]:  # pragma: no cover - GCP I/O, @gcp smoke
    """Export every registry table to ``<destination_root>/<table>/`` as Parquet or JSON."""
    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    statements = render_export_sql(resolved.registry_dataset_ref, destination_root, fmt=fmt)
    client = bigquery_client(resolved.project_id)
    root = destination_root.rstrip("/")
    out: dict[str, str] = {}
    for name, statement in statements.items():
        try:
            client.query(statement).result()
        except Exception as exc:  # re-raised with table context
            raise RegistryError(f"export failed on {name}: {exc}") from exc
        out[name] = f"{root}/{name}/"
    _log.info("exported %d tables to %s (%s)", len(out), root, fmt.upper())
    return out
