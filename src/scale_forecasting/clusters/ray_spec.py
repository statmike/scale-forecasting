"""Pure Vertex AI Ray cluster labels, naming, and value objects (Layer-1 leaf).

Extracted from ``ray_cluster.py`` so ``ray_reaper.py`` and ``ray_cluster.py``
share the exact GCP label sanitizer and ``RayCluster`` contract without cycling.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..settings import Settings

APP_LABEL: tuple[str, str] = ("app", "scale-forecasting")
REGISTRY_LABEL_KEY = "registry"
_LABEL_SAFE_RE = re.compile(r"[^a-z0-9_-]")


def sanitize_gcp_label_value(raw: str) -> str:
    """Sanitize an arbitrary identifier (such as a BigQuery dataset ID) to GCP label rules."""
    return _LABEL_SAFE_RE.sub("-", raw.lower())[:63]


def cluster_labels(settings: Settings) -> dict[str, str]:
    """Return the ownership labels stamped onto every Ray cluster created by this deployment."""
    return {
        APP_LABEL[0]: APP_LABEL[1],
        REGISTRY_LABEL_KEY: sanitize_gcp_label_value(settings.registry_dataset_id),
    }


def region_from_resource_name(resource_name: str) -> str | None:
    """Extract the region from ``projects/<p>/locations/<region>/persistentResources/<n>``."""
    parts = resource_name.split("/")
    if len(parts) >= 4 and parts[2] == "locations":
        return parts[3]
    return None


def cluster_resource_path(project_id: str, region: str, cluster_name: str) -> str:
    """Build the canonical Vertex PersistentResource path for a Ray cluster."""
    return f"projects/{project_id}/locations/{region}/persistentResources/{cluster_name}"


def resolve_regions(
    settings: Settings,
    configured: Sequence[str] | None,
) -> tuple[str, ...]:
    """Resolve the ordered candidate region tuple for Ray cluster provisioning."""
    if configured:
        seen: list[str] = []
        for reg in configured:
            clean = str(reg).strip()
            if clean and clean not in seen:
                seen.append(clean)
        if seen:
            return tuple(seen)
    return (settings.region,)


@dataclass(frozen=True)
class RayCluster:
    """One Ray-on-Vertex persistent resource discovered via Vertex list API."""

    name: str
    region: str
    resource_name: str
    state: str
    labels: dict[str, str] = field(default_factory=dict)
    create_time: datetime | None = None
