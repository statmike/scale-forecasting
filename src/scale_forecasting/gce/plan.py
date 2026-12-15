"""GCE instance plan, machine/accelerator mappings, and status object naming."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..batch_infra import BatchInfra
from ..config import RunConfig, resolve_vm_machine_type
from ..engines.ray_io import resolve_job_gpu
from ..engines.vertex_engine import plan_vertex_pool
from ..registry.ids import gce_instance_id, make_run_id
from ..resources.fleet import RuntimeResourcePlan
from ..router import split_by_runtime
from ..settings import Settings

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..profiling.cost import ComputeProfile
from types import MappingProxyType

_COMPUTE_API = "https://compute.googleapis.com/compute/v1"
_COS_IMAGE = "projects/cos-cloud/global/images/family/cos-stable"
_DEFAULT_BOOT_DISK_GB = 100
_POLL_INTERVAL_SECONDS = 10.0
_WATCHDOG_CHECK_SECONDS = 300.0
_HTTP_TIMEOUT_S = 30.0

_GCE_ACCELERATOR_TYPES = MappingProxyType(
    {
        "T4": "nvidia-tesla-t4",
        "L4": "nvidia-l4",
        "A100": "nvidia-tesla-a100",
        "A100_80GB": "nvidia-a100-80gb",
    }
)

_ACTIVE_INSTANCE_STATES = frozenset({"PROVISIONING", "STAGING", "RUNNING"})
_TERMINATED_INSTANCE_STATES = frozenset({"STOPPING", "SUSPENDING", "SUSPENDED", "TERMINATED"})


def status_object_path(instance_name: str) -> str:
    """GCS object path holding the terminal status marker for a GCE VM (pure)."""
    return f"runs/gce-status/{instance_name}.json"


@dataclass(frozen=True)
class GceInstancePlan:
    """Resolved execution plan for a single-VM Compute Engine run (pure)."""

    instance_name: str
    machine_type: str
    accelerator_type: str
    accelerator_count: int
    hardware: str
    gpu_type: str | None
    image_uri: str = ""
    package_uri: str = ""
    config_uri: str = ""
    service_account: str = ""
    subnetwork_uri: str = ""
    status_bucket: str = ""
    status_object: str = ""
    max_run_duration_seconds: int = 7200
    boot_disk_gb: int = _DEFAULT_BOOT_DISK_GB
    resource_plan: RuntimeResourcePlan | None = None

    @property
    def status_uri(self) -> str:
        """Full `gs://` URI of the status marker object, or empty string when unset."""
        if self.status_bucket and self.status_object:
            return f"gs://{self.status_bucket}/{self.status_object}"
        return ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe summary for `run_jobs.job_telemetry.$.gce_instance`."""
        return {
            "instance_name": self.instance_name,
            "machine_type": self.machine_type,
            "accelerator_type": self.accelerator_type,
            "accelerator_count": self.accelerator_count,
            "hardware": self.hardware,
            "gpu_type": self.gpu_type,
            "image_uri": self.image_uri,
            "package_uri": self.package_uri,
            "config_uri": self.config_uri,
            "subnetwork_uri": self.subnetwork_uri,
            "status_uri": self.status_uri,
            "max_run_duration_seconds": self.max_run_duration_seconds,
            "boot_disk_gb": self.boot_disk_gb,
            "resource_plan": (
                self.resource_plan.to_dict() if self.resource_plan is not None else None
            ),
        }


def plan_gce_job(
    cfg: RunConfig,
    models: Sequence[str] | None = None,
    *,
    run_id: str | None = None,
    job_id: str | None = None,
    instance_name: str | None = None,
    hardware: str | None = None,
    gpu_type: str | None = None,
    machine_type: str | None = None,
    accelerator_count: int | None = None,
    image_uri: str = "",
    package_uri: str = "",
    config_uri: str = "",
    service_account: str = "",
    subnetwork_uri: str = "",
    status_bucket: str = "",
    max_run_duration_seconds: int = 7200,
    ttl_seconds: int | None = None,
    profile: ComputeProfile | None = None,
    settings: Settings | None = None,
    infra: BatchInfra | None = None,
) -> GceInstancePlan:
    """Resolve a single-VM `GceInstancePlan` from `cfg` and per-family overrides (pure)."""
    rid = run_id or make_run_id(cfg)
    python_models, _ = split_by_runtime(cfg)
    selected_models = list(models) if models is not None else python_models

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
        accel_type = _GCE_ACCELERATOR_TYPES.get(
            resolved_gpu_type, f"nvidia-{resolved_gpu_type.lower()}"
        )
        accel_count = eff_accel
    else:
        accel_type = ""
        accel_count = 0

    raw_id = instance_name or job_id
    resolved_instance = gce_instance_id(raw_id) if raw_id else gce_instance_id(f"sf-{rid}-gce")

    resolved_bucket = status_bucket
    if not resolved_bucket and infra is not None:
        resolved_bucket = infra.code_bucket
    if not resolved_bucket and package_uri.startswith("gs://"):
        resolved_bucket = package_uri.removeprefix("gs://").split("/", 1)[0]
    if not resolved_bucket and settings is not None and settings.warehouse_uri.startswith("gs://"):
        resolved_bucket = settings.warehouse_uri.removeprefix("gs://").split("/", 1)[0]

    effective_ttl = ttl_seconds if ttl_seconds is not None else max_run_duration_seconds

    n_series = cfg.data.series_limit
    basis = n_series if n_series is not None else cfg.compute.max_parallelism
    resource_plan = plan_vertex_pool(
        cfg,
        selected_models,
        basis * len(selected_models),
        runtime="gce",
        gpu=(resolved_hw == "gpu"),
        gpu_type=resolved_gpu_type,
        machine_type=resolved_machine,
        worker_count=1,
        profile=profile,
    )

    return GceInstancePlan(
        instance_name=resolved_instance,
        machine_type=resolved_machine,
        accelerator_type=accel_type,
        accelerator_count=accel_count,
        hardware=resolved_hw,
        gpu_type=resolved_gpu_type,
        image_uri=image_uri,
        package_uri=package_uri,
        config_uri=config_uri,
        service_account=service_account,
        subnetwork_uri=subnetwork_uri,
        status_bucket=resolved_bucket,
        status_object=status_object_path(resolved_instance),
        max_run_duration_seconds=max(600, int(effective_ttl)),
        resource_plan=resource_plan,
    )


COMPUTE_API = _COMPUTE_API
COS_IMAGE = _COS_IMAGE
DEFAULT_BOOT_DISK_GB = _DEFAULT_BOOT_DISK_GB
POLL_INTERVAL_SECONDS = _POLL_INTERVAL_SECONDS
WATCHDOG_CHECK_SECONDS = _WATCHDOG_CHECK_SECONDS
HTTP_TIMEOUT_S = _HTTP_TIMEOUT_S
GCE_ACCELERATOR_TYPES = _GCE_ACCELERATOR_TYPES
ACTIVE_INSTANCE_STATES = _ACTIVE_INSTANCE_STATES
TERMINATED_INSTANCE_STATES = _TERMINATED_INSTANCE_STATES
