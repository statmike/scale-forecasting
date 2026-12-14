"""Quota preflight metrics, reconciliation, per-runtime demands, and operator report.

Uses PEP 562 lazy ``__getattr__`` for ``report_for_run`` so submitters importing
``quota.demands`` / ``quota.reconcile`` / ``quota.metrics`` never load
``quota.report`` (eliminating all 6 submitter <-> quota edges in SCC #5).
"""

from __future__ import annotations

from typing import Any

from .demands import (
    apply_to_ray_plan,
    automl_demands,
    clamp_serverless_executors,
    clamp_worker_count,
    cluster_demands,
    gce_demands,
    gke_demands,
    gpu_type_from_accelerator,
    preflight_automl,
    preflight_cluster,
    preflight_gce,
    preflight_gke,
    preflight_ray,
    preflight_serverless,
    preflight_vertex,
    ray_demands,
    serverless_batch_concurrency,
    serverless_demands,
    vertex_demands,
)
from .metrics import (
    COMPUTE_SERVICE,
    DEFAULT_TIMEOUT_S,
    QUOTA_BLOCKED,
    QUOTA_CLAMPED,
    QUOTA_OK,
    QUOTA_STATUSES,
    QUOTA_UNKNOWN,
    SERVERLESS_SHUFFLE_DISK_GB,
    SERVICE_USAGE_BASE,
    UNMETERED_SERVICES,
    VERTEX_SERVICE,
    QuotaDemand,
    QuotaMetric,
    QuotaReading,
    compute_cpu_metric,
    compute_disk_metric,
    compute_gpu_metric,
    machine_family,
    parse_buckets,
    read_limits,
    vertex_cpu_metric,
    vertex_gpu_metric,
)
from .reconcile import (
    QuotaAdvice,
    QuotaOutcome,
    QuotaPreflight,
    advise,
    attachment_region,
    estimate_wall_seconds,
    format_duration,
    reconcile,
    regions_without_attachment,
)

__all__ = [
    "COMPUTE_SERVICE",
    "DEFAULT_TIMEOUT_S",
    "QUOTA_BLOCKED",
    "QUOTA_CLAMPED",
    "QUOTA_OK",
    "QUOTA_STATUSES",
    "QUOTA_UNKNOWN",
    "SERVERLESS_SHUFFLE_DISK_GB",
    "SERVICE_USAGE_BASE",
    "UNMETERED_SERVICES",
    "VERTEX_SERVICE",
    "QuotaAdvice",
    "QuotaDemand",
    "QuotaMetric",
    "QuotaOutcome",
    "QuotaPreflight",
    "QuotaReading",
    "advise",
    "apply_to_ray_plan",
    "attachment_region",
    "automl_demands",
    "clamp_serverless_executors",
    "clamp_worker_count",
    "cluster_demands",
    "compute_cpu_metric",
    "compute_disk_metric",
    "compute_gpu_metric",
    "estimate_wall_seconds",
    "format_duration",
    "gce_demands",
    "gke_demands",
    "gpu_type_from_accelerator",
    "machine_family",
    "parse_buckets",
    "preflight_automl",
    "preflight_cluster",
    "preflight_gce",
    "preflight_gke",
    "preflight_ray",
    "preflight_serverless",
    "preflight_vertex",
    "ray_demands",
    "read_limits",
    "reconcile",
    "regions_without_attachment",
    "report_for_run",
    "serverless_batch_concurrency",
    "serverless_demands",
    "vertex_cpu_metric",
    "vertex_demands",
    "vertex_gpu_metric",
]


def __getattr__(name: str) -> Any:
    """Resolve high-level report helpers lazily so submitters never pull ``report.py``."""
    if name == "report_for_run":
        from .report import report_for_run

        return report_for_run
    if name == "_describe_pools":
        from .report import describe_pools

        return describe_pools
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
