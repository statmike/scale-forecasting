"""Vertex AI VM pool sizing, in-process chunk execution, and executed telemetry."""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING, Any

import pandas as pd

from ...config import resolve_vm_machine_type
from ...errors import get_logger
from ...resources.catalog import (
    device_floor_fraction,
    machine_cores,
    machine_memory_bytes,
)
from ...resources.fleet import (
    RuntimeResourcePlan,
    UnitShape,
    max_slot_memory_bytes,
    plan_fleet,
    schedulable_cores,
)
from ...resources.slot import merge_slots, resource_slot
from ...worker import CellResult, is_panel_model
from .. import ray_io
from ..ray_engine import (
    failed_chunk_status as _failed_chunk_status,
)
from ..spark_io import STATUS_COLUMNS, run_group

if TYPE_CHECKING:
    from ...config import RunConfig
    from ...profiling.cost import ComputeProfile
    from ...settings import Settings

from .sharding import (
    WorkerTopology,
    models_sharded_across_workers,
    order_chunks_lpt,
    partition_models_for_worker,
    shard_series_for_worker,
)

_log = get_logger(__name__)


def vertex_unit_shape(
    cfg: RunConfig,
    *,
    gpu: bool = False,
    gpu_type: str | None = None,
    machine_type: str | None = None,
) -> UnitShape:
    """One VM worker of a Vertex CustomJob or GCE instance: cores, RAM, and accelerators (pure)."""
    resolved_machine = resolve_vm_machine_type(
        "gpu" if gpu else "cpu",
        gpu_type,
        cfg.compute.machine_type,
        machine_type,
        accelerator_count=cfg.compute.accelerator_count if gpu else 1,
    )
    return UnitShape(
        cores=machine_cores(resolved_machine),
        memory_bytes=machine_memory_bytes(resolved_machine),
        accelerators=cfg.compute.accelerator_count if gpu else 0,
    )


def plan_vertex_pool(
    cfg: RunConfig,
    models: Sequence[str],
    n_cells: int,
    *,
    runtime: str = "vertex",
    gpu: bool = False,
    gpu_type: str | None = None,
    machine_type: str | None = None,
    worker_count: int = 1,
    profile: ComputeProfile | None = None,
) -> RuntimeResourcePlan:
    """Size the per-VM slot density and worker fleet for a Vertex CustomJob or GCE VM (pure).

    Uses the shared `resources.slot.resource_slot` + `resources.fleet.plan_fleet` algebra:
    - Each cell's `ResourceSlot` is derived from `profile` (or static defaults when unprofiled).
    - Because `"vertex"` and `"gce"` are not in `_UNENFORCED_AXES`, `plan_fleet` enforces all three
      axes (`min(device, cores, memory)`) against `schedulable_cores(unit)` and
      `schedulable_memory_bytes(unit)`.
    - `plan.slots_per_unit` bounds `ThreadPoolExecutor(max_workers=...)` on each VM, and
      `intraop_env_vars(plan.slot.cores, include_omp=True)` pins native BLAS/OMP threads per slot.
    """
    unit = vertex_unit_shape(cfg, gpu=gpu, gpu_type=gpu_type, machine_type=machine_type)
    effective_gpu_type = (gpu_type or cfg.compute.gpu_type).upper() if gpu else None
    families = ray_io.pool_families(list(models)) or ["deep_learning" if gpu else "cpu"]
    static_frac = (
        ray_io._NOMINAL_AUTO_FRACTION
        if cfg.compute.gpu_fraction == "auto"
        else float(cfg.compute.gpu_fraction)
    )
    slots = [
        resource_slot(
            profile,
            family,
            use_gpu=gpu,
            device_bytes=ray_io.device_memory_bytes(effective_gpu_type) if gpu else None,
            static_gpu_fraction=static_frac,
            min_gpu_fraction=device_floor_fraction(schedulable_cores(unit), unit.accelerators),
            max_cores=unit.cores if unit.cores > 0 else None,
            max_memory_bytes=max_slot_memory_bytes(unit),
        )
        for family in families
    ]
    units = max(1, worker_count)
    return plan_fleet(
        merge_slots(slots, family="+".join(families)),
        runtime=runtime,
        n_cells=n_cells,
        unit=unit,
        target_cells_per_slot=cfg.compute.ray_target_cells_per_slot,
        min_units=units,
        max_units=units,
    )


def execute_panel(
    source: pd.DataFrame,
    cfg: RunConfig,
    models: list[str] | None = None,
    *,
    topology: WorkerTopology | None = None,
    params_by_model: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[CellResult], pd.DataFrame]:
    """Pure, in-memory execution of one worker's slice of ``source`` (no GCP I/O).

    Partitions models and/or shards series according to ``topology`` and delegates to the shared
    `spark_io.run_group` kernel so local, global/hybrid, and hierarchical reconciliation behave
    identically to Spark and Ray.
    """
    topo = topology or WorkerTopology(rank=0, world_size=1, source="single")
    executed = models if models is not None else list(cfg.models)
    assigned_models = partition_models_for_worker(cfg, executed, topo)
    if not assigned_models or source.empty:
        return [], pd.DataFrame(columns=list(STATUS_COLUMNS))

    if models_sharded_across_workers(cfg, executed):
        return run_group(source, cfg, assigned_models, params_by_model)

    by_model = params_by_model or {}
    panel_models = [m for m in assigned_models if is_panel_model(m, cfg, by_model.get(m))]
    local_models = [m for m in assigned_models if m not in panel_models]

    all_results: list[CellResult] = []
    status_frames: list[pd.DataFrame] = []

    if panel_models:
        res_p, stat_p = run_group(source, cfg, panel_models, params_by_model)
        all_results.extend(res_p)
        status_frames.append(stat_p)

    if local_models:
        sharded = shard_series_for_worker(source, topo, ts_id_col=cfg.data.ts_id_col)
        if not (isinstance(sharded, pd.DataFrame)):
            raise TypeError("Expected isinstance(sharded, pd.DataFrame)")
        if not sharded.empty:
            res_l, stat_l = run_group(sharded, cfg, local_models, params_by_model)
            all_results.extend(res_l)
            status_frames.append(stat_l)

    if not status_frames:
        return [], pd.DataFrame(columns=list(STATUS_COLUMNS))
    return all_results, pd.concat(status_frames, ignore_index=True)


def _run_chunks_on_vm(
    chunks: list[pd.DataFrame],
    models: list[str],
    cfg: RunConfig,
    settings: Settings,
    params_by_model: dict[str, dict[str, Any]] | None,
    *,
    parallel: bool,
    max_concurrency: int | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run ``chunks`` on the current VM using `ray_io.make_chunk_runner` and collect statuses."""
    if not chunks or not models:
        return pd.DataFrame(columns=list(STATUS_COLUMNS)), []

    ordered_chunks = order_chunks_lpt(chunks, models)
    runner = ray_io.make_chunk_runner(cfg, settings, models, params_by_model)
    n_cpus = max(1, os.cpu_count() or 1)
    slot_cap = max_concurrency if max_concurrency is not None else max(1, n_cpus - 1)
    frames: list[pd.DataFrame] = []
    failures: list[dict[str, Any]] = []

    if not parallel or len(ordered_chunks) <= 1 or slot_cap <= 1:
        for chunk in ordered_chunks:
            try:
                frames.append(runner(chunk))
            except Exception as exc:  # noqa: BLE001
                _log.warning("vertex chunk failed (cells recorded as error): %r", exc)
                failures.append(
                    {
                        "error": repr(exc),
                        "n_series": int(chunk[cfg.data.ts_id_col].nunique()),
                        "models": list(models),
                    }
                )
                frames.append(_failed_chunk_status(chunk, cfg, models, exc))
    else:
        max_workers = max(1, min(len(ordered_chunks), slot_cap))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_to_chunk = {pool.submit(runner, c): c for c in ordered_chunks}
            for fut in as_completed(future_to_chunk):
                chunk = future_to_chunk[fut]
                try:
                    frames.append(fut.result())
                except Exception as exc:  # noqa: BLE001
                    _log.warning("vertex chunk failed (cells recorded as error): %r", exc)
                    failures.append(
                        {
                            "error": repr(exc),
                            "n_series": int(chunk[cfg.data.ts_id_col].nunique()),
                            "models": list(models),
                        }
                    )
                    frames.append(_failed_chunk_status(chunk, cfg, models, exc))

    if not frames:
        return pd.DataFrame(columns=list(STATUS_COLUMNS)), failures
    return pd.concat(frames, ignore_index=True), failures


def _executed_vm_sizing_patch(
    plan: RuntimeResourcePlan,
    models: Sequence[str],
    topology: WorkerTopology,
) -> dict[str, Any]:
    """Header patch describing the VM pool sized on the worker after reading the panel (pure)."""
    from ...registry.header import executed_sizing_path

    families = ray_io.pool_families(list(models))
    if not families:
        return {}
    path = executed_sizing_path("+".join(families))
    return {
        path: {
            "vm_pool": plan.to_dict(),
            "topology": topology.to_dict(),
        }
    }


run_chunks_on_vm = _run_chunks_on_vm
executed_vm_sizing_patch = _executed_vm_sizing_patch
