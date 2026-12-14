"""Quota metric definitions, Service Usage v1beta1 reader, and status constants (Layer 2)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from ..errors import get_logger

_log = get_logger(__name__)


# --- verdicts -----------------------------------------------------------------------------------

# The ask fits inside the allowance; nothing to do.
QUOTA_OK = "OK"
# The allowance is below the ceiling asked for. The run proceeds against a lowered ceiling, and the
# gap between what it wanted and what it got is exactly what `advise` reports.
QUOTA_CLAMPED = "CLAMPED"
# The allowance cannot host even the minimum. No create is worth attempting here — this is a
# `capacity.HARD_CEILING` established without spending an attempt on it.
QUOTA_BLOCKED = "BLOCKED"
# The meter could not be read, or read back absent. Bounds pass through untouched.
QUOTA_UNKNOWN = "UNKNOWN"

QUOTA_STATUSES: frozenset[str] = frozenset({QUOTA_OK, QUOTA_CLAMPED, QUOTA_BLOCKED, QUOTA_UNKNOWN})


# --- the vocabulary -----------------------------------------------------------------------------


@dataclass(frozen=True)
class QuotaMetric:
    """One meter: the service that owns it, its id, and what it counts.

    ``scope`` is the part that decides whether a shortfall may be *acted on* or only *reported*:

    * ``"pool"`` — the metric belongs to exactly one worker pool (a device count). Clamping it has
      an unambiguous meaning: make that pool smaller.
    * ``"shared"`` — several pools and the head node bill to it (vCPUs). Dividing a shortfall
      between them needs a policy nobody has asked for, and in practice it never binds: a Ray run
      is limited by 12 T4s long before it is limited by 2,200 vCPUs. So a shared metric reports,
      and blocks when even the minimum will not fit, but never silently reshapes a fleet.
    """

    service: str
    metric: str
    label: str
    unit: str  # "devices" | "vcpus"
    scope: str = "pool"  # "pool" | "shared"

    @property
    def console_name(self) -> str:
        """The id as the quota console and ``gcloud services quota`` spell it."""
        return f"{self.service}/{self.metric.split('/')[-1]}"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict for telemetry."""
        return {
            "service": self.service,
            "metric": self.metric,
            "label": self.label,
            "unit": self.unit,
            "scope": self.scope,
        }


_VERTEX = "aiplatform.googleapis.com"
_COMPUTE = "compute.googleapis.com"

# Short ``gpu_type`` (the config's spelling) → the metric *suffix* on each service. The two services
# name the same card differently only by prefix, but they are genuinely different allowances, which
# is the entire point of keeping both columns in one table where they can be seen together.
_GPU_METRIC_SUFFIX: Mapping[str, str] = MappingProxyType(
    {
        "T4": "nvidia_t4_gpus",
        "L4": "nvidia_l4_gpus",
        "V100": "nvidia_v100_gpus",
        "P100": "nvidia_p100_gpus",
        "P4": "nvidia_p4_gpus",
        "A100": "nvidia_a100_gpus",
        "A100_80GB": "nvidia_a100_80gb_gpus",
        "H100": "nvidia_h100_gpus",
    }
)

# GCE machine-type prefix → the Vertex training-CPU metric it bills to.
# ``custom_model_training_cpus`` is documented as "CPUs for N1/E2 machine types" — it is *not* the
# general Vertex vCPU meter, and reading it for a G2 pool reports a number about machines the run
# is not using. Anything untabulated falls back to the N1/E2 meter, which is what every default in
# this product uses.
_VERTEX_CPU_METRIC_BY_FAMILY: Mapping[str, str] = MappingProxyType(
    {
        "n1": "custom_model_training_cpus",
        "e2": "custom_model_training_cpus",
        "n2": "custom_model_training_n2_cpus",
        "n4": "custom_model_training_n4_cpus",
        "c2": "custom_model_training_c2_cpus",
        "g2": "custom_model_training_g2_cpus",
        "a2": "custom_model_training_a2_cpus",
        "a3": "custom_model_training_a3_cpus",
        "m1": "custom_model_training_m1_cpus",
    }
)
_DEFAULT_VERTEX_CPU_METRIC = "custom_model_training_cpus"

_FAMILY_RE = re.compile(r"^([a-z0-9]+)-")


def machine_family(machine_type: str) -> str:
    """The GCE family prefix of a machine type — ``n1-standard-8`` → ``n1`` (pure).

    Returns ``""`` for a name with no prefix, which routes to the default metric rather than to a
    lookup miss.
    """
    match = _FAMILY_RE.match(machine_type)
    return match.group(1) if match else ""


def vertex_gpu_metric(gpu_type: str) -> QuotaMetric | None:
    """The Vertex training meter for an accelerator, or ``None`` for one not tabulated (pure)."""
    suffix = _GPU_METRIC_SUFFIX.get(gpu_type.upper())
    if suffix is None:
        return None
    return QuotaMetric(
        service=_VERTEX,
        metric=f"{_VERTEX}/custom_model_training_{suffix}",
        label=f"Ray on Vertex — {gpu_type.upper()} devices",
        unit="devices",
        scope="pool",
    )


def compute_gpu_metric(gpu_type: str) -> QuotaMetric | None:
    """The Compute Engine meter for an accelerator, or ``None`` for one not tabulated (pure).

    What a **Dataproc** cluster's GPUs are billed to. Deliberately a different function from
    `vertex_gpu_metric` rather than a flag on one: the two are separate allowances with separate
    numbers, and a signature that made them a parameter is a signature that invites passing the
    wrong one.
    """
    suffix = _GPU_METRIC_SUFFIX.get(gpu_type.upper())
    if suffix is None:
        return None
    return QuotaMetric(
        service=_COMPUTE,
        metric=f"{_COMPUTE}/{suffix}",
        label=f"Dataproc / Compute Engine — {gpu_type.upper()} devices",
        unit="devices",
        scope="pool",
    )


def vertex_cpu_metric(machine_type: str) -> QuotaMetric:
    """The Vertex training-CPU meter for a machine type (pure; untabulated family → N1/E2)."""
    family = machine_family(machine_type)
    suffix = _VERTEX_CPU_METRIC_BY_FAMILY.get(family, _DEFAULT_VERTEX_CPU_METRIC)
    return QuotaMetric(
        service=_VERTEX,
        metric=f"{_VERTEX}/{suffix}",
        label=f"Ray on Vertex — vCPUs ({family or 'default'} machines)",
        unit="vcpus",
        scope="shared",
    )


def compute_cpu_metric() -> QuotaMetric:
    """The Compute Engine regional vCPU meter.

    Billed by Dataproc clusters *and* by Dataproc Serverless batches — Serverless has no meter of
    its own (every ``dataproc.googleapis.com`` quota is an API request rate), so a batch's vCPUs
    land here.
    """
    return QuotaMetric(
        service=_COMPUTE,
        metric=f"{_COMPUTE}/cpus",
        label="Compute Engine — regional vCPUs (Dataproc clusters and Serverless batches)",
        unit="vcpus",
        scope="shared",
    )


# Each Dataproc Serverless Spark node (1 driver + each executor) attaches a 400 GB shuffle disk.
SERVERLESS_SHUFFLE_DISK_GB: int = 400


def compute_disk_metric() -> QuotaMetric:
    """The Compute Engine regional persistent-disk-GB meter (`disks_total_gb`, pure).

    Dataproc Serverless provisions a 400 GB shuffle disk on the driver and on every executor; this
    meter is the primary pool ceiling that bounds ``spark.dynamicAllocation.maxExecutors`` when one
    or more Serverless batches run concurrently in a region.
    """
    return QuotaMetric(
        service=_COMPUTE,
        metric=f"{_COMPUTE}/disks_total_gb",
        label="Compute Engine — regional persistent disk GB (Serverless shuffle disks)",
        unit="gb",
        scope="pool",
    )


# Named so the omission is deliberate rather than forgotten, mirroring
# `capacity.UNMANAGED_SERVICES`.
# BigQuery capacity is slots, resolved BigQuery-side by reservations or on-demand queueing; there is
# no regional allowance a create could exceed, so there is nothing to preflight.
UNMETERED_SERVICES: frozenset[str] = frozenset({"bigquery"})


# --- the ask ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class QuotaDemand:
    """What one pool wants from one meter in one region (pure).

    ``per_unit`` is the metric's units consumed by a single node — accelerators per node for a
    device metric, vCPUs per node for a CPU metric. ``fixed`` is the units-independent share: the
    head node's vCPUs, which are spent whether or not a worker ever starts.

    ``min_units`` / ``max_units`` are the pool's autoscaling bounds *as the profiler sized them*,
    before any quota is consulted. The reconciler returns adjusted copies; these stay as the record
    of what was wanted.
    """

    metric: QuotaMetric
    region: str
    pool: str  # "cpu" | "gpu" — which worker pool this describes
    per_unit: int
    min_units: int
    max_units: int
    fixed: int = 0

    def amount(self, units: int) -> int:
        """Metric units consumed by a pool of ``units`` nodes (pure)."""
        return self.fixed + self.per_unit * max(0, units)

    @property
    def fixed_only(self) -> bool:
        """True when the ask does not scale with a node count.

        The shape a whole-cluster vCPU total takes: a Ray cluster's head node, CPU pool and GPU pool
        all bill to the same Vertex meter at different rates, so the total is a single number rather
        than a per-unit rate, and there is no ``units`` for which asking "how many fit" means
        anything. `reconcile` answers such a demand with a straight does-it-fit.
        """
        return self.per_unit <= 0

    def units_within(self, limit: int) -> int:
        """The largest node count whose consumption fits inside ``limit`` (pure, floored at 0).

        Meaningless for a `fixed_only` demand, which `reconcile` handles before reaching here.
        """
        if self.fixed_only:
            return self.max_units
        return max(0, (limit - self.fixed) // self.per_unit)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict for telemetry."""
        return {
            "metric": self.metric.to_dict(),
            "region": self.region,
            "pool": self.pool,
            "per_unit": self.per_unit,
            "min_units": self.min_units,
            "max_units": self.max_units,
            "fixed": self.fixed,
            "amount_at_min": self.amount(self.min_units),
            "amount_at_max": self.amount(self.max_units),
        }


# --- the reading --------------------------------------------------------------------------------


@dataclass(frozen=True)
class QuotaReading:
    """What the meter said, and how confidently (pure data).

    ``limit`` is ``None`` for every kind of "we do not know": the API was unreachable, the caller
    lacks ``serviceusage.services.get``, the metric has no bucket for this region, or the bucket
    came back with an absent ``effectiveLimit``. They are one value because they warrant one
    behaviour — report it, change nothing — and distinguishing them in the type would invite a
    caller to act on a distinction that does not survive contact with the API.

    ``detail`` keeps them apart for a human, which is where the difference actually matters.
    """

    metric: QuotaMetric
    region: str
    limit: int | None
    detail: str

    @property
    def known(self) -> bool:
        """True when a number was actually read."""
        return self.limit is not None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict for telemetry."""
        return {
            "metric": self.metric.metric,
            "region": self.region,
            "limit": self.limit,
            "detail": self.detail,
        }


# Service Usage returns int64 as a JSON string, and ``-1`` is the documented "unlimited".
_UNLIMITED = -1


def parse_buckets(payload: dict[str, Any], metric: QuotaMetric, region: str) -> QuotaReading:
    """Pull one region's ``effectiveLimit`` out of a ``consumerQuotaMetrics`` GET (pure).

    The response holds one or more ``consumerQuotaLimits``, each with a ``quotaBuckets`` list whose
    entries carry a ``dimensions`` map. The regional bucket is the one whose ``dimensions.region``
    matches; the bucket with no dimensions is the project-wide default and is used only as a
    fallback when no regional bucket exists.

    Every not-found path returns an unknown reading rather than raising — a preflight that can fail
    is a preflight that has to be wrapped in a try by every caller, and one of them will forget.
    """
    regional: Any = None
    default: Any = None
    for limit in payload.get("consumerQuotaLimits") or []:
        for bucket in limit.get("quotaBuckets") or []:
            dimensions = bucket.get("dimensions") or {}
            if dimensions.get("region") == region:
                regional = bucket
            elif not dimensions:
                default = bucket

    bucket = regional if regional is not None else default
    if bucket is None:
        return QuotaReading(metric, region, None, f"no quota bucket for {region}")

    raw = bucket.get("effectiveLimit")
    if raw is None:
        # Ambiguous by construction: the proto means "unlimited", but a region that simply does not
        # offer the accelerator reads exactly the same way (us-east4 for T4, while us-east1 reads
        # 2). Acting on either reading can be wrong, so neither is acted on.
        return QuotaReading(metric, region, None, f"{region} reports no explicit limit")
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return QuotaReading(metric, region, None, f"unparseable limit {raw!r}")
    if value == _UNLIMITED:
        return QuotaReading(metric, region, None, f"{region} is unlimited")
    source = "regional" if regional is not None else "project default"
    return QuotaReading(metric, region, value, f"{source} limit {value}")


def read_limits(
    project_id: str,
    metrics: list[QuotaMetric],
    regions: list[str],
    *,
    fetch: Any = None,
    timeout: float = 20.0,
) -> dict[tuple[str, str], QuotaReading]:
    """Read every ``(metric, region)`` pair, keyed by ``(metric.metric, region)``.

    One HTTP GET per *metric* — the response already carries every region's bucket, so asking per
    region would multiply the calls for no extra information.

    ``fetch(service, metric) -> dict`` is injected by tests; the default builds an
    ``AuthorizedSession`` from ADC, the same way `identity` does. **Nothing here raises.** A
    preflight is a diagnostic: when it cannot run, the run proceeds exactly as it did before this
    module existed, which is also what makes it safe to deploy under a service account that has not
    yet been granted ``serviceusage.services.get``.
    """
    readings: dict[tuple[str, str], QuotaReading] = {}
    try:
        reader = fetch if fetch is not None else _default_fetch(project_id, timeout)
    except Exception as exc:  # noqa: BLE001 - a diagnostic must never sink the run
        _log.debug("quota: could not initialize quota API reader (%r)", exc)
        detail = f"quota API unavailable ({type(exc).__name__})"
        for metric in metrics:
            for region in regions:
                readings[(metric.metric, region)] = QuotaReading(metric, region, None, detail)
        return readings
    for metric in metrics:
        try:
            payload = reader(metric.service, metric.metric)
        except Exception as exc:  # noqa: BLE001 - a diagnostic must never sink the run
            _log.debug("quota: could not read %s (%r)", metric.metric, exc)
            detail = f"quota API unavailable ({type(exc).__name__})"
            for region in regions:
                readings[(metric.metric, region)] = QuotaReading(metric, region, None, detail)
            continue
        for region in regions:
            readings[(metric.metric, region)] = parse_buckets(payload, metric, region)
    return readings


_SERVICE_USAGE = "https://serviceusage.googleapis.com/v1beta1"


def _default_fetch(project_id: str, timeout: float) -> Any:  # pragma: no cover - live HTTP
    """An ADC-authed reader for the Service Usage v1beta1 ``consumerQuotaMetrics`` GET.

    v1beta1 and not v1 because the bucket-level ``effectiveLimit`` — the only field that reflects an
    approved quota *increase* rather than the shipped default — exists only there.
    """
    import urllib.parse

    import google.auth
    import google.auth.transport.requests as gtr

    credentials, _ = google.auth.default()
    session = gtr.AuthorizedSession(credentials)

    def fetch(service: str, metric: str) -> dict[str, Any]:
        quoted = urllib.parse.quote(metric, safe="")
        base = f"{_SERVICE_USAGE}/projects/{project_id}/services/{service}"
        url = f"{base}/consumerQuotaMetrics/{quoted}"
        response = session.get(url, timeout=timeout)
        response.raise_for_status()
        return dict(response.json())

    return fetch


# Public aliases for sibling modules without private cross-module imports.
COMPUTE_SERVICE = _COMPUTE
VERTEX_SERVICE = _VERTEX
SERVICE_USAGE_BASE = _SERVICE_USAGE
DEFAULT_TIMEOUT_S = 20.0
GPU_METRIC_SUFFIX = _GPU_METRIC_SUFFIX
VERTEX_CPU_METRIC_BY_FAMILY = _VERTEX_CPU_METRIC_BY_FAMILY
ATTACHMENT_REGION_RE = re.compile(r"/regions/([^/]+)/networkAttachments/")
default_fetch = _default_fetch
