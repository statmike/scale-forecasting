"""GKE job plan, accelerator mappings, and cluster naming."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..batch_infra import BatchInfra
from ..config import RunConfig, resolve_vm_machine_type
from ..engines import ray_io
from ..engines.ray_io import RayClusterPlan, resolve_job_gpu
from ..engines.vertex_engine import effective_worker_count, plan_vertex_pool
from ..errors import ConfigError
from ..registry.ids import gke_job_id, make_run_id
from ..resources.fleet import RuntimeResourcePlan
from ..router import split_by_runtime

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..profiling.cost import ComputeProfile
from types import MappingProxyType

_GKE_API = "https://container.googleapis.com/v1"
_DEFAULT_BOOT_DISK_GB = 100
_POLL_INTERVAL_SECONDS = 10.0
_WATCHDOG_CHECK_SECONDS = 300.0
_HTTP_TIMEOUT_S = 30.0
_GKE_OP_TIMEOUT_S = 1800.0

_GKE_ACCELERATOR_TYPES = MappingProxyType(
    {
        "T4": "nvidia-tesla-t4",
        "L4": "nvidia-l4",
        "A100": "nvidia-tesla-a100",
        "A100_80GB": "nvidia-a100-80gb",
    }
)

# `RAY_GKE_BOOTSTRAP_CODE` and `RAY_GKE_WORKER_BOOTSTRAP_CODE` live in `code_delivery.py` and are
# re-exported here for callers.


def _ephemeral_cluster_name(job_name: str) -> str:
    """Derive a GKE-legal cluster name (<= 40 chars, RFC-1035) from ``job_name`` (pure)."""
    cleaned = re.sub(r"[^a-z0-9-]+", "-", job_name.lower()).strip("-")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"sf-{cleaned}"
    return cleaned[:40].rstrip("-")


@dataclass(frozen=True)
class GkeJobPlan:
    """Resolved execution plan for a Google Kubernetes Engine run (pure)."""

    job_name: str
    gke_mode: str
    cluster_name: str
    ephemeral_cluster: bool
    namespace: str
    machine_type: str
    accelerator_type: str
    accelerator_count: int
    worker_count: int
    requested_workers: int
    hardware: str
    gpu_type: str | None
    image_uri: str = ""
    package_uri: str = ""
    config_uri: str = ""
    service_account: str = ""
    subnetwork_uri: str = ""
    boot_disk_gb: int = _DEFAULT_BOOT_DISK_GB
    resource_plan: RuntimeResourcePlan | None = None
    ray_cluster_plan: RayClusterPlan | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe summary for `run_jobs.job_telemetry.$.gke_job`."""
        return {
            "job_name": self.job_name,
            "gke_mode": self.gke_mode,
            "cluster_name": self.cluster_name,
            "ephemeral_cluster": self.ephemeral_cluster,
            "namespace": self.namespace,
            "machine_type": self.machine_type,
            "accelerator_type": self.accelerator_type,
            "accelerator_count": self.accelerator_count,
            "worker_count": self.worker_count,
            "requested_workers": self.requested_workers,
            "hardware": self.hardware,
            "gpu_type": self.gpu_type,
            "image_uri": self.image_uri,
            "package_uri": self.package_uri,
            "config_uri": self.config_uri,
            "subnetwork_uri": self.subnetwork_uri,
            "boot_disk_gb": self.boot_disk_gb,
            "resource_plan": (
                self.resource_plan.to_dict() if self.resource_plan is not None else None
            ),
            "ray_cluster_plan": (
                {
                    "cluster_name": self.ray_cluster_plan.cluster_name,
                    "cpu_machine_type": self.ray_cluster_plan.cpu_machine_type,
                    "cpu_node_count": self.ray_cluster_plan.cpu_node_count,
                    "gpu_machine_type": self.ray_cluster_plan.gpu_machine_type,
                    "gpu_node_count": self.ray_cluster_plan.gpu_node_count,
                    "total_worker_nodes": self.ray_cluster_plan.total_worker_nodes,
                }
                if self.ray_cluster_plan is not None
                else None
            ),
        }


def plan_gke_job(
    cfg: RunConfig,
    models: Sequence[str] | None = None,
    *,
    run_id: str | None = None,
    job_id: str | None = None,
    gke_mode: str | None = None,
    cluster_name: str | None = None,
    namespace: str | None = None,
    hardware: str | None = None,
    gpu_type: str | None = None,
    machine_type: str | None = None,
    worker_count: int | None = None,
    accelerator_count: int | None = None,
    image_uri: str = "",
    package_uri: str = "",
    config_uri: str = "",
    service_account: str = "",
    subnetwork_uri: str = "",
    profile: ComputeProfile | None = None,
    infra: BatchInfra | None = None,
) -> GkeJobPlan:
    """Resolve a `GkeJobPlan` from `cfg` and per-family overrides (pure)."""
    rid = run_id or make_run_id(cfg)
    python_models, _ = split_by_runtime(cfg)
    selected_models = list(models) if models is not None else python_models

    resolved_mode = gke_mode or cfg.compute.gke_mode
    if resolved_mode not in ("job", "ray"):
        raise ConfigError(f"gke_mode must be 'job' or 'ray' (got {resolved_mode!r})")

    if hardware is None or gpu_type is None:
        inferred_gpu, inferred_type = resolve_job_gpu(cfg)
        resolved_hw = hardware or ("gpu" if inferred_gpu else "cpu")
        resolved_gpu_type = (gpu_type or inferred_type) if resolved_hw == "gpu" else None
    else:
        resolved_hw = hardware
        resolved_gpu_type = gpu_type if resolved_hw == "gpu" else None

    if resolved_gpu_type:
        resolved_gpu_type = resolved_gpu_type.upper()

    eff_accel = (
        (accelerator_count if accelerator_count is not None else cfg.compute.accelerator_count)
        if resolved_hw == "gpu"
        else 0
    )

    resolved_machine = resolve_vm_machine_type(
        resolved_hw,
        resolved_gpu_type,
        cfg.compute.machine_type,
        machine_type,
        accelerator_count=eff_accel if resolved_hw == "gpu" else 1,
    )

    if resolved_hw == "gpu" and resolved_gpu_type:
        accel_type = _GKE_ACCELERATOR_TYPES.get(
            resolved_gpu_type, f"nvidia-{resolved_gpu_type.lower()}"
        )
        accel_count = eff_accel
    else:
        accel_type = ""
        accel_count = 0

    resolved_job_name = gke_job_id(job_id) if job_id else gke_job_id(f"sf-{rid}-gke")
    standing_cluster = (
        cluster_name
        or cfg.compute.gke_cluster_name
        or (infra.gke_cluster_name if infra is not None else None)
        or (cfg.compute.ray_cluster_name if resolved_mode == "ray" else None)
    )
    ephemeral = standing_cluster is None
    resolved_cluster = (
        _ephemeral_cluster_name(resolved_job_name) if ephemeral else str(standing_cluster)
    )
    resolved_ns = namespace or cfg.compute.gke_namespace or "default"

    ray_plan: RayClusterPlan | None = None
    if resolved_mode == "ray":
        ray_plan = ray_io.plan_cluster(
            cfg,
            selected_models,
            run_id=rid,
            use_gpu=(resolved_hw == "gpu"),
            gpu_type=resolved_gpu_type,
            profile=profile,
        )
        requested = (
            worker_count
            if worker_count is not None
            else max(1, ray_plan.cpu_node_count + ray_plan.gpu_node_count)
        )
        effective = requested
        resource_plan = (
            ray_plan.gpu_pool
            if (resolved_hw == "gpu" and ray_plan.gpu_pool is not None)
            else ray_plan.cpu_pool
        )
    else:
        requested = worker_count if worker_count is not None else cfg.compute.workers
        effective = effective_worker_count(
            cfg,
            selected_models,
            requested,
            n_series=cfg.data.series_limit,
        )
        n_series = cfg.data.series_limit
        basis = n_series if n_series is not None else cfg.compute.max_parallelism
        resource_plan = plan_vertex_pool(
            cfg,
            selected_models,
            basis * len(selected_models),
            runtime="gke",
            gpu=(resolved_hw == "gpu"),
            gpu_type=resolved_gpu_type,
            machine_type=resolved_machine,
            worker_count=effective,
            profile=profile,
        )

    return GkeJobPlan(
        job_name=resolved_job_name,
        gke_mode=resolved_mode,
        cluster_name=resolved_cluster,
        ephemeral_cluster=ephemeral,
        namespace=resolved_ns,
        machine_type=resolved_machine,
        accelerator_type=accel_type,
        accelerator_count=accel_count,
        worker_count=effective,
        requested_workers=requested,
        hardware=resolved_hw,
        gpu_type=resolved_gpu_type,
        image_uri=image_uri,
        package_uri=package_uri,
        config_uri=config_uri,
        service_account=service_account,
        subnetwork_uri=subnetwork_uri,
        resource_plan=resource_plan,
        ray_cluster_plan=ray_plan,
    )


GKE_API = _GKE_API
DEFAULT_BOOT_DISK_GB = _DEFAULT_BOOT_DISK_GB
POLL_INTERVAL_SECONDS = _POLL_INTERVAL_SECONDS
WATCHDOG_CHECK_SECONDS = _WATCHDOG_CHECK_SECONDS
HTTP_TIMEOUT_S = _HTTP_TIMEOUT_S
GKE_OP_TIMEOUT_S = _GKE_OP_TIMEOUT_S
GKE_ACCELERATOR_TYPES = _GKE_ACCELERATOR_TYPES
ephemeral_cluster_name = _ephemeral_cluster_name
