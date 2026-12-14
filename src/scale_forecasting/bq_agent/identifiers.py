"""Strict BigQuery & Google Cloud resource identifier validators and slug helpers.

Pure Layer-0 leaf for ``scale_forecasting.bq_agent`` with zero internal
dependencies beyond ``errors`` and ``registry.tables.resolve_settings``.
"""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING

from ..errors import ConfigError
from ..registry.tables import resolve_settings

if TYPE_CHECKING:
    from ..settings import Settings

INVALID_BQ_IDENTIFIER_RE = re.compile(r"[`\s\x00-\x1f\x7f;\"'\\/]")
_INVALID_BQ_IDENTIFIER_RE = INVALID_BQ_IDENTIFIER_RE
_VALID_RESOURCE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._:-]+$")
_DEFAULT_REGION = "us-central1"


def validate_bq_identifier_part(value: str, label: str) -> str:
    """Reject empty strings, backticks, whitespace, control chars, or SQL delimiters."""
    if (
        not isinstance(value, str)
        or not value
        or _INVALID_BQ_IDENTIFIER_RE.search(value)
        or (label != "project_id" and "." in value)
    ):
        raise ConfigError(
            f"Invalid BigQuery {label} {value!r}: must be non-empty and must not contain "
            "backticks, whitespace, control characters, or SQL delimiters."
        )
    return value


def validate_resource_segment(value: str, label: str) -> str:
    """Validate a single Google Cloud REST URL path segment against traversal."""
    if (
        not isinstance(value, str)
        or not value
        or ".." in value
        or not _VALID_RESOURCE_SEGMENT_RE.match(value)
    ):
        raise ConfigError(
            f"Invalid {label} {value!r}: must match [A-Za-z0-9._:-]+ with no path traversal."
        )
    return value


def validate_conversation_reference(raw_conversation_id: str, parent: str) -> str:
    """Validate and resolve a conversation ID strictly within ``parent``.

    Rejects cross-project resource paths (e.g. ``projects/other/...``) and path
    traversal segments.
    """
    cleaned = raw_conversation_id.strip()
    if not cleaned:
        raise ConfigError("conversation_id must be a non-empty string.")
    expected_prefix = f"{parent}/conversations/"
    if cleaned.startswith("projects/"):
        if not cleaned.startswith(expected_prefix):
            raise ConfigError(
                f"Cross-project or cross-location conversation_id {cleaned!r} rejected; "
                f"expected prefix {expected_prefix!r}."
            )
        suffix = cleaned[len(expected_prefix) :]
        validate_resource_segment(suffix, "conversation_id")
        return cleaned
    validate_resource_segment(cleaned, "conversation_id")
    return f"{expected_prefix}{cleaned}"


def parse_table_fqn(
    raw_ref: str,
    *,
    default_project_id: str,
    default_dataset_id: str,
) -> tuple[str, str, str] | None:
    """Parse ``table``, ``dataset.table``, or ``project.dataset.table`` into a 3-tuple."""
    cleaned = raw_ref.strip()
    if not cleaned or cleaned.startswith("<") or _INVALID_BQ_IDENTIFIER_RE.search(cleaned):
        return None
    parts = cleaned.split(".")
    if any(not part for part in parts):
        return None
    if len(parts) == 1:
        parsed = (default_project_id, default_dataset_id, parts[0])
    elif len(parts) == 2:
        parsed = (default_project_id, parts[0], parts[1])
    elif len(parts) == 3:
        parsed = (parts[0], parts[1], parts[2])
    else:
        return None
    try:
        validate_bq_identifier_part(parsed[0], "project_id")
        validate_bq_identifier_part(parsed[1], "dataset_id")
        validate_bq_identifier_part(parsed[2], "table_id")
    except ConfigError:
        return None
    return parsed


def slug_resource_id(
    raw: str,
    *,
    fallback: str = "sf-resource",
    max_length: int = 60,
) -> str:
    """Normalize a string into a collision-resistant ``[a-z][a-z0-9-]*`` resource ID."""
    cleaned = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"sf-{cleaned}" if cleaned else fallback
    if len(cleaned) <= max_length:
        return cleaned.rstrip("-")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:6]
    prefix_len = max(1, max_length - 7)
    return f"{cleaned[:prefix_len].rstrip('-')}-{digest}"


def default_agent_id(dataset_id: str) -> str:
    """Return the deterministic ``DataAgent`` resource ID for ``dataset_id``."""
    slug = re.sub(r"[^a-z0-9-]+", "-", dataset_id.lower()).strip("-")
    base = f"sf-registry-{slug}" if slug else "sf-registry-agent"
    if not base[0].isalpha():
        base = f"sf-{base}"
    if len(base) <= 62:
        return base.rstrip("-")
    digest = hashlib.sha256(dataset_id.encode("utf-8")).hexdigest()[:6]
    return f"{base[:55].rstrip('-')}-{digest}"


def default_glossary_id(dataset_id: str) -> str:
    """Return the deterministic Knowledge Catalog glossary ID for ``dataset_id``."""
    return slug_resource_id(
        f"sf-glossary-{dataset_id}",
        fallback="sf-glossary",
        max_length=60,
    )


def default_profile_scan_id(dataset_id: str, table_id: str) -> str:
    """Return the deterministic Knowledge Catalog DataProfile scan ID for a table."""
    return slug_resource_id(
        f"sf-prof-{dataset_id}-{table_id}",
        fallback="sf-scan",
        max_length=62,
    )


def resolve_target_coordinates(
    *,
    project_id: str | None = None,
    dataset_id: str | None = None,
    region: str | None = None,
    settings: Settings | None = None,
) -> tuple[str, str, str, str]:
    """Resolve ``(project_id, registry_dataset_id, source_dataset_id, region)``."""
    if settings is None and project_id and dataset_id:
        return (project_id, dataset_id, dataset_id, region or _DEFAULT_REGION)
    resolved = resolve_settings(settings)
    effective_project = project_id or resolved.project_id
    effective_registry_ds = dataset_id or resolved.registry_dataset_id
    if dataset_id is None or (
        dataset_id == resolved.registry_dataset_id and effective_project == resolved.project_id
    ):
        effective_source_ds = resolved.dataset_id
    else:
        effective_source_ds = dataset_id
    effective_region = region or resolved.region
    return (effective_project, effective_registry_ds, effective_source_ds, effective_region)


def build_fallback_settings(
    *,
    project_id: str,
    registry_dataset_id: str,
    source_dataset_id: str | None = None,
    region: str = _DEFAULT_REGION,
    warehouse_uri: str | None = None,
    base_settings: Settings | None = None,
) -> Settings:
    """Construct a scoped ``Settings`` object reusing ``base_settings`` when aligned."""
    from ..settings import Settings as _Settings

    eff_source_ds = source_dataset_id or registry_dataset_id
    if (
        base_settings is not None
        and base_settings.project_id == project_id
        and base_settings.registry_dataset_id == registry_dataset_id
        and base_settings.dataset_id == eff_source_ds
        and base_settings.region == region
    ):
        return base_settings
    connection = (
        base_settings.connection
        if base_settings is not None
        and base_settings.project_id == project_id
        and base_settings.region == region
        else f"{project_id}.{region}.sf-iceberg"
    )
    eff_warehouse = (
        warehouse_uri
        if warehouse_uri
        else (
            base_settings.warehouse_uri
            if base_settings is not None and base_settings.project_id == project_id
            else f"gs://{project_id}-warehouse/warehouse"
        )
    )
    return _Settings(
        project_id=project_id,
        dataset_id=eff_source_ds,
        registry_dataset_id_override=(
            registry_dataset_id if registry_dataset_id != eff_source_ds else ""
        ),
        region=region,
        connection=connection,
        warehouse_uri=eff_warehouse,
    )
