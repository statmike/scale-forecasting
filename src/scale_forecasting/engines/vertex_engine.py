"""Vertex AI / GCE / GKE engine — thin backward-compatible facade over ``engines.vertex``."""

from __future__ import annotations

from .ray_engine import read_source_series as _read_source_series
from .vertex.barrier import (
    barrier_gcs_parts as _barrier_gcs_parts,
)
from .vertex.barrier import (
    should_use_worker_barrier as _should_use_worker_barrier,
)
from .vertex.barrier import (
    wait_for_worker_pool_barrier as _wait_for_worker_pool_barrier,
)
from .vertex.barrier import (
    write_worker_barrier_marker as _write_worker_barrier_marker,
)
from .vertex.pool_sizing import (
    execute_panel,
    plan_vertex_pool,
    vertex_unit_shape,
)
from .vertex.pool_sizing import (
    executed_vm_sizing_patch as _executed_vm_sizing_patch,
)
from .vertex.pool_sizing import (
    run_chunks_on_vm as _run_chunks_on_vm,
)
from .vertex.runner import run
from .vertex.sharding import (
    MODEL_LPT_WEIGHTS as _MODEL_LPT_WEIGHTS,
)
from .vertex.sharding import (
    RAY_READ_SOURCE_SERIES as _RAY_READ_SOURCE_SERIES,
)
from .vertex.sharding import (
    WorkerTopology,
    build_worker_series_range,
    effective_worker_count,
    models_sharded_across_workers,
    order_chunks_lpt,
    partition_models_for_worker,
    resolve_worker_topology,
    shard_series_for_worker,
    worker_series_slice,
)
from .vertex.sharding import (
    is_dedicated_vm_model_set as _is_dedicated_vm_model_set,
)
from .vertex.sharding import (
    read_worker_source_series as _read_worker_source_series,
)

__all__ = [
    "_MODEL_LPT_WEIGHTS",
    "_RAY_READ_SOURCE_SERIES",
    "WorkerTopology",
    "_barrier_gcs_parts",
    "_executed_vm_sizing_patch",
    "_is_dedicated_vm_model_set",
    "_read_source_series",
    "_read_worker_source_series",
    "_run_chunks_on_vm",
    "_should_use_worker_barrier",
    "_wait_for_worker_pool_barrier",
    "_write_worker_barrier_marker",
    "build_worker_series_range",
    "effective_worker_count",
    "execute_panel",
    "models_sharded_across_workers",
    "order_chunks_lpt",
    "partition_models_for_worker",
    "plan_vertex_pool",
    "resolve_worker_topology",
    "run",
    "shard_series_for_worker",
    "vertex_unit_shape",
    "worker_series_slice",
]
