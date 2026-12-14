"""Vertex AI CustomJob / GCE / GKE single- and multi-VM engine runner."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any

import pandas as pd

from ...errors import get_logger
from ...profiling.source import resolve_profile
from ...resources.catalog import (
    intraop_env_vars,
)
from ...worker import is_panel_model
from .. import ray_io
from ..ray_engine import (
    assert_source_supports_folds as _assert_source_supports_folds,
)
from ..ray_engine import (
    chunk_count as _chunk_count,
)
from ..ray_engine import (
    resolve_fleetwide_hpo as _resolve_fleetwide_hpo,
)
from ..ray_engine import (
    stamp_executed_sizing as _stamp_executed_sizing,
)
from ..spark_io import STATUS_COLUMNS, RunOutcome, aggregate_status

if TYPE_CHECKING:
    from ...config import RunConfig
    from ...settings import Settings

from .barrier import (
    should_use_worker_barrier as _should_use_worker_barrier,
)
from .barrier import (
    wait_for_worker_pool_barrier as _wait_for_worker_pool_barrier,
)
from .barrier import (
    write_worker_barrier_marker as _write_worker_barrier_marker,
)
from .pool_sizing import (
    executed_vm_sizing_patch as _executed_vm_sizing_patch,
)
from .pool_sizing import (
    plan_vertex_pool,
)
from .pool_sizing import (
    run_chunks_on_vm as _run_chunks_on_vm,
)
from .sharding import (
    models_sharded_across_workers,
    partition_models_for_worker,
    resolve_worker_topology,
    shard_series_for_worker,
)
from .sharding import (
    read_worker_source_series as _read_worker_source_series,
)

_log = get_logger(__name__)


def run(
    cfg: RunConfig,
    models: list[str] | None = None,
    *,
    manage_header: bool = True,
    settings: Settings | None = None,
    worker_rank: int | None = None,
    worker_count: int | None = None,
) -> RunOutcome:
    """Execute a Vertex AI ``CustomJob``, GCE VM, or GKE Indexed Job worker end-to-end.

    Structural twin of `ray_engine.run` and `spark_explode.run`, invoked by `vertex_entry`.
    """
    from ...registry.ids import make_run_id
    from ...registry.lifecycle import run_header
    from ...settings import Settings as _Settings

    settings = settings or _Settings.resolve()
    run_id = make_run_id(cfg)
    executed = models if models is not None else list(cfg.models)
    topology = resolve_worker_topology(worker_rank=worker_rank, worker_count=worker_count)
    raw_gpu, job_gpu_type = ray_io.resolve_job_gpu(cfg)
    job_gpu = raw_gpu and ("deep_learning" in ray_io.pool_families(list(executed)))
    runtime_name = os.environ.get("SF_VM_RUNTIME", "vertex")
    use_barrier = _should_use_worker_barrier(topology, manage_header=manage_header)
    barrier_id = (
        os.environ.get("SF_VERTEX_JOB_ID")
        or os.environ.get("CLOUD_ML_JOB_ID")
        or f"{run_id}-{'+'.join(ray_io.pool_families(list(executed)) or ['default'])}"
    )

    # Secondary workers in a multi-worker pool never manage the shared run_registry header.
    owns_header = manage_header and topology.is_primary
    _log.info(
        "%s run start: run_id=%s rank=%d/%d (%s) models=%s use_gpu=%s manage_header=%s",
        runtime_name,
        run_id,
        topology.rank,
        topology.world_size,
        topology.source,
        executed,
        job_gpu,
        owns_header,
    )

    with run_header(cfg, run_id, settings=settings, manage=owns_header) as hdr:
        started = time.perf_counter()
        try:
            assigned_models = partition_models_for_worker(cfg, executed, topology)
            if not assigned_models:
                _log.info(
                    "%s worker %d/%d has no assigned models; standing down without reading source",
                    runtime_name,
                    topology.rank,
                    topology.world_size,
                )
                outcome = aggregate_status(pd.DataFrame(columns=list(STATUS_COLUMNS)))
                if use_barrier:
                    _write_worker_barrier_marker(
                        settings,
                        run_id,
                        barrier_id,
                        topology,
                        {
                            "rank": topology.rank,
                            "world_size": topology.world_size,
                            "status": outcome.status,
                            "n_cells": 0,
                            "n_ok": 0,
                            "n_error": 0,
                        },
                    )
                    if topology.is_primary:
                        _wait_for_worker_pool_barrier(settings, run_id, barrier_id, topology)
                return outcome

            source, worker_ids, n_series_total = _read_worker_source_series(
                cfg, settings, topology, assigned_models, all_models=executed
            )
            _assert_source_supports_folds(source, cfg)

            if source.empty:
                _log.info(
                    "%s worker %d/%d has empty source slice; standing down cleanly",
                    runtime_name,
                    topology.rank,
                    topology.world_size,
                )
                outcome = aggregate_status(pd.DataFrame(columns=list(STATUS_COLUMNS)))
                if use_barrier:
                    _write_worker_barrier_marker(
                        settings,
                        run_id,
                        barrier_id,
                        topology,
                        {
                            "rank": topology.rank,
                            "world_size": topology.world_size,
                            "status": outcome.status,
                            "n_cells": 0,
                            "n_ok": 0,
                            "n_error": 0,
                        },
                    )
                    if topology.is_primary:
                        _wait_for_worker_pool_barrier(settings, run_id, barrier_id, topology)
                return outcome

            params_by_model = _resolve_fleetwide_hpo(source, cfg, assigned_models)

            # Measure per-family slot cost (gated by compute.profile) and size the VM concurrency.
            profile = resolve_profile(source, cfg, assigned_models, params_by_model=params_by_model)
            if n_series_total <= 0:
                n_series_total = int(source[cfg.data.ts_id_col].nunique())
            exec_plan = plan_vertex_pool(
                cfg,
                executed,
                n_series_total * len(executed),
                runtime=runtime_name,
                gpu=job_gpu,
                gpu_type=job_gpu_type,
                worker_count=topology.world_size,
                profile=profile,
            )
            if cfg.compute.profile.measure != "controlled":
                for env_key, env_val in intraop_env_vars(
                    exec_plan.slot.cores, include_omp=True
                ).items():
                    os.environ.setdefault(env_key, env_val)

            _log.info("%s sizing: %s", runtime_name, exec_plan.to_dict())
            if exec_plan.density_note:
                _log.warning("%s sizing: %s", runtime_name, exec_plan.density_note)
            if topology.is_primary:
                _stamp_executed_sizing(
                    run_id,
                    _executed_vm_sizing_patch(exec_plan, executed, topology),
                    settings,
                )

            target = cfg.compute.bucket_target_cells
            status_frames: list[pd.DataFrame] = []
            all_failures: list[dict[str, Any]] = []
            max_concurrency = exec_plan.slots_per_unit

            if models_sharded_across_workers(cfg, executed):
                # Each worker holds the full series panel for its assigned model(s) (hierarchy
                # reconciliation, global panel models, or dedicated per-model deep_learning VMs).
                chunks = ray_io.chunk_cells(source, cfg, assigned_models, len(assigned_models))
                stat_df, fails = _run_chunks_on_vm(
                    chunks,
                    assigned_models,
                    cfg,
                    settings,
                    params_by_model,
                    parallel=(not job_gpu and len(assigned_models) > 1),
                    max_concurrency=max_concurrency,
                )
                status_frames.append(stat_df)
                all_failures.extend(fails)
            else:
                by_model = params_by_model or {}
                panel_models = [
                    m for m in assigned_models if is_panel_model(m, cfg, by_model.get(m))
                ]
                local_models = [m for m in assigned_models if m not in panel_models]

                if panel_models:
                    panel_chunks = ray_io.chunk_cells(source, cfg, panel_models, len(panel_models))
                    stat_p, fails_p = _run_chunks_on_vm(
                        panel_chunks,
                        panel_models,
                        cfg,
                        settings,
                        params_by_model,
                        parallel=False,
                        max_concurrency=max_concurrency,
                    )
                    status_frames.append(stat_p)
                    all_failures.extend(fails_p)

                if local_models:
                    if worker_ids is not None:
                        sharded = source[
                            source[cfg.data.ts_id_col].astype(str).isin(worker_ids)
                        ].reset_index(drop=True)
                    else:
                        sharded_res = shard_series_for_worker(
                            source, topology, ts_id_col=cfg.data.ts_id_col
                        )
                        if not (isinstance(sharded_res, pd.DataFrame)):
                            raise TypeError("Expected isinstance(sharded_res, pd.DataFrame)")
                        sharded = sharded_res
                    if not sharded.empty:
                        n_series_shard = int(sharded[cfg.data.ts_id_col].nunique())
                        gpu_local, cpu_local = ray_io.split_gpu_cpu_models(
                            cfg, local_models, use_gpu=job_gpu
                        )
                        if gpu_local:
                            gpu_chunks = ray_io.chunk_cells(
                                sharded,
                                cfg,
                                gpu_local,
                                _chunk_count(n_series_shard * len(gpu_local), target),
                            )
                            stat_g, fails_g = _run_chunks_on_vm(
                                gpu_chunks,
                                gpu_local,
                                cfg,
                                settings,
                                params_by_model,
                                parallel=False,
                                max_concurrency=max_concurrency,
                            )
                            status_frames.append(stat_g)
                            all_failures.extend(fails_g)
                        if cpu_local:
                            cpu_chunks = ray_io.chunk_cells(
                                sharded,
                                cfg,
                                cpu_local,
                                _chunk_count(n_series_shard * len(cpu_local), target),
                            )
                            stat_c, fails_c = _run_chunks_on_vm(
                                cpu_chunks,
                                cpu_local,
                                cfg,
                                settings,
                                params_by_model,
                                parallel=True,
                                max_concurrency=max_concurrency,
                            )
                            status_frames.append(stat_c)
                            all_failures.extend(fails_c)

            if all_failures and topology.is_primary:
                _stamp_executed_sizing(run_id, {"chunk_failures": all_failures}, settings)

            status_pdf = (
                pd.concat(status_frames, ignore_index=True)
                if status_frames
                else pd.DataFrame(columns=list(STATUS_COLUMNS))
            )
            outcome = aggregate_status(status_pdf)
            if use_barrier:
                _write_worker_barrier_marker(
                    settings,
                    run_id,
                    barrier_id,
                    topology,
                    {
                        "rank": topology.rank,
                        "world_size": topology.world_size,
                        "status": outcome.status,
                        "n_cells": outcome.n_cells,
                        "n_ok": outcome.n_ok,
                        "n_error": outcome.n_error,
                    },
                )
                if topology.is_primary:
                    _wait_for_worker_pool_barrier(settings, run_id, barrier_id, topology)
        except Exception as exc:
            if use_barrier:
                _write_worker_barrier_marker(
                    settings,
                    run_id,
                    barrier_id,
                    topology,
                    {
                        "rank": topology.rank,
                        "world_size": topology.world_size,
                        "status": "FAILED",
                        "error": repr(exc),
                    },
                )
            raise

        runtime_seconds = time.perf_counter() - started
        hdr.finalize(status=outcome.status, n_series=outcome.n_series)

    _log.info(
        "%s run done: run_id=%s rank=%d/%d status=%s cells=%d ok=%d error=%d runtime=%.1fs",
        runtime_name,
        run_id,
        topology.rank,
        topology.world_size,
        outcome.status,
        outcome.n_cells,
        outcome.n_ok,
        outcome.n_error,
        runtime_seconds,
    )
    return outcome
