"""Ray cluster planning, GPU memory calibration, and task chunking — thin facade."""

from __future__ import annotations

from .ray.chunking import ACCELERATOR_TYPES, chunk_cells, make_chunk_runner
from .ray.chunking import split_on as _split_on
from .ray.cluster_plan import AUTOSCALE_MAX_FLOOR as _AUTOSCALE_MAX_FLOOR
from .ray.cluster_plan import (
    EPHEMERAL_PREFIX,
    RayClusterPlan,
    cluster_name,
    plan_cluster,
    plan_pool,
    pool_families,
    run_id_prefix_from_cluster_name,
)
from .ray.cluster_plan import accelerator_type as _accelerator_type
from .ray.cluster_plan import check_gpu_machine as _check_gpu_machine
from .ray.cluster_plan import pool_ceiling as _pool_ceiling
from .ray.cluster_plan import pool_explicit_max_nodes as _pool_explicit_max_nodes
from .ray.cluster_plan import pool_min_nodes as _pool_min_nodes
from .ray.cluster_plan import resolve_pool_max as _resolve_pool_max
from .ray.cluster_plan import sizing_fraction as _sizing_fraction
from .ray.gpu_calibration import calibrate_gpu_fraction
from .ray.gpu_calibration import measure_np_peak_bytes as _measure_np_peak_bytes
from .ray.gpu_calibration import measure_np_peaks_on_device as _measure_np_peaks_on_device
from .ray.hardware_catalog import ACCELERATOR_TYPES as _ACCELERATOR_TYPES
from .ray.hardware_catalog import CALIBRATION_TIMEOUT_S as _CALIBRATION_TIMEOUT_S
from .ray.hardware_catalog import DEFAULT_DEVICE_MEMORY_BYTES as _DEFAULT_DEVICE_MEMORY_BYTES
from .ray.hardware_catalog import DEVICE_MEMORY_BYTES as _DEVICE_MEMORY_BYTES
from .ray.hardware_catalog import GPU_FAMILY as _GPU_FAMILY
from .ray.hardware_catalog import GPU_MACHINE_PREFIX as _GPU_MACHINE_PREFIX
from .ray.hardware_catalog import MAX_CHUNKS as _MAX_CHUNKS
from .ray.hardware_catalog import MIN_FRACTION as _MIN_FRACTION
from .ray.hardware_catalog import NOMINAL_AUTO_FRACTION as _NOMINAL_AUTO_FRACTION
from .ray.hardware_catalog import clamp_fraction as _clamp_fraction
from .ray.hardware_catalog import (
    device_memory_bytes,
    gpu_slots_per_device,
    pool_unit_shape,
    resolve_job_gpu,
    split_gpu_cpu_models,
)
from .ray.hardware_catalog import (
    resolve_ray_pool_machine_and_acc as _resolve_ray_pool_machine_and_acc,
)
from .spark_io import MODEL_COL as _MODEL_COL  # noqa: F401
from .spark_io import aggregate_status

__all__ = [
    "ACCELERATOR_TYPES",
    "EPHEMERAL_PREFIX",
    "_ACCELERATOR_TYPES",
    "_AUTOSCALE_MAX_FLOOR",
    "_CALIBRATION_TIMEOUT_S",
    "_DEFAULT_DEVICE_MEMORY_BYTES",
    "_DEVICE_MEMORY_BYTES",
    "_GPU_FAMILY",
    "_GPU_MACHINE_PREFIX",
    "_MAX_CHUNKS",
    "_MIN_FRACTION",
    "_NOMINAL_AUTO_FRACTION",
    "RayClusterPlan",
    "_accelerator_type",
    "_check_gpu_machine",
    "_clamp_fraction",
    "_measure_np_peak_bytes",
    "_measure_np_peaks_on_device",
    "_pool_ceiling",
    "_pool_explicit_max_nodes",
    "_pool_min_nodes",
    "_resolve_pool_max",
    "_resolve_ray_pool_machine_and_acc",
    "_sizing_fraction",
    "_split_on",
    "aggregate_status",
    "calibrate_gpu_fraction",
    "chunk_cells",
    "cluster_name",
    "device_memory_bytes",
    "gpu_slots_per_device",
    "make_chunk_runner",
    "plan_cluster",
    "plan_pool",
    "pool_families",
    "pool_unit_shape",
    "resolve_job_gpu",
    "run_id_prefix_from_cluster_name",
    "split_gpu_cpu_models",
]
