"""High-level operator quota preflight report across all planned DAG nodes (Layer 5)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..errors import get_logger
from .demands import (
    clamp_serverless_executors,
    clamp_worker_count,
    preflight_automl,
    preflight_cluster,
    preflight_gce,
    preflight_gke,
    preflight_ray,
    preflight_serverless,
    preflight_vertex,
    serverless_batch_concurrency,
)
from .metrics import SERVERLESS_SHUFFLE_DISK_GB
from .reconcile import QuotaPreflight, regions_without_attachment

if TYPE_CHECKING:
    from ..engines.ray_io import RayClusterPlan

_log = get_logger(__name__)


def report_for_run(cfg: Any, *, settings: Any = None) -> list[str]:
    """The whole quota picture for a config, as lines to print. Reads only; changes nothing.

    This is the ``--quota`` verb. Everything under it already runs inside a launch — the launch path
    reads the same meters and clamps the same plans — so the report exists for the one thing the
    launch path cannot do, which is tell you *before* you spend anything. An operator deciding
    whether to file a quota increase should not have to start a run to find out what it would buy.

    One block per metered family node in the DAG (`dag.dag_nodes`), because the ask genuinely
    differs between them: a ``deep_learning`` job on Vertex T4s and a ``statistical`` job on a
    Dataproc cluster draw on *different services'* meters for the same card, with different
    allowances. Three shapes come back:

    * **Ray** — the Vertex pools, their ceilings, and what a raise would buy in wall clock.
    * **Vertex CustomJob** — the Vertex training-CPU and GPU meters with zero head-node tax.
    * **Compute Engine single VM** — the Compute Engine device and vCPU meters with zero
      head-node tax.
    * **Google Kubernetes Engine** — the Compute Engine device and vCPU meters with zero
      control-plane vCPU tax.
    * **Spark on an ephemeral cluster** — the Compute Engine device and vCPU meters, and the worker
      count the region will actually grant.
    * **Spark on Serverless** — the Compute Engine persistent-disk GB (`disks_total_gb`), vCPU, and
      (when on GPU) L4 device meters, divided across concurrent Serverless family batches.
    * **Vertex AI AutoML** — the Vertex AI custom-model-training and Dataflow Compute Engine vCPU
      meters.
    * **BigQuery and a reused cluster** — named, not metered. A reused cluster already exists so
      nothing is being asked for; BigQuery has no capacity meter at all (`UNMETERED_SERVICES`).

    Best-effort throughout: an unresolvable environment or an unreadable meter produces a line
    saying so, never an exception. A reporting verb that can fail is one an operator stops running.
    """
    from .. import ray_cluster
    from ..dag import dag_nodes, plan_dag
    from ..profiling.source import profile_for_run
    from ..registry.ids import make_run_id
    from ..settings import Settings

    lines: list[str] = []
    try:
        settings = settings or Settings.resolve()
    except Exception as exc:  # noqa: BLE001 - no SF_* env is a thing to report, not to raise on
        _log.debug("quota report: could not resolve Settings: %r", exc)
        return [f"quota: cannot resolve settings ({exc}); set the SF_* environment and retry"]

    run_id = make_run_id(cfg)
    regions = ray_cluster.resolve_regions(cfg, settings)
    profile = profile_for_run(cfg, settings=settings)
    run_dag = plan_dag(cfg)
    # A family told to reuse a named cluster provisions nothing, so there is no ask to preflight.
    # `DagNode` does not carry the name (it is not part of a job's identity), so it comes from the
    # resolved compute the DAG was planned from.
    reused = {
        job.family
        for job in run_dag.jobs
        if job.compute is not None and job.compute.spark_cluster_name
    }
    lines.append(f"quota report for {run_id} — candidate regions: {', '.join(regions)}")

    for node in dag_nodes(run_dag):
        if node.runtime == "ray":
            lines.extend(_report_ray_node(cfg, node, run_id, regions, settings, profile))
        elif node.runtime == "vertex":
            lines.extend(_report_vertex_node(cfg, node, run_id, regions, settings, profile))
        elif node.runtime == "gce":
            lines.extend(_report_gce_node(cfg, node, run_id, settings, profile))
        elif node.runtime == "gke":
            lines.extend(_report_gke_node(cfg, node, run_id, settings, profile))
        elif node.runtime == "spark" and node.spark_mode == "cluster" and node.family not in reused:
            lines.extend(_report_cluster_node(cfg, node, settings, profile))
        elif node.runtime == "spark" and (node.spark_mode or "serverless") == "serverless":
            lines.extend(_report_serverless_node(cfg, node, settings, profile))
        elif node.runtime == "vertex_automl":
            lines.extend(_report_automl_node(cfg, node, regions, settings))
        else:
            lines.append(
                f"  {node.family}: on {_placement(node, node.family in reused)}, "
                f"no capacity meter to pre-read"
            )
    return lines


def _placement(node: Any, reused: bool = False) -> str:
    """How a node's runtime reads in the report — ``spark/serverless``, ``bigquery`` (pure)."""
    if reused:
        return f"{node.runtime}/cluster (reused)"
    return f"{node.runtime}/{node.spark_mode}" if node.spark_mode else node.runtime


def _report_vertex_node(
    cfg: Any, node: Any, run_id: str, regions: list[str], settings: Any, profile: Any = None
) -> list[str]:
    """One Vertex AI ``CustomJob`` family's block: its worker pool, judged per region."""
    from ..vertex_submit import plan_vertex_job

    fc = cfg.resolve_family_compute(node.family)
    plan = plan_vertex_job(
        cfg,
        list(node.models),
        run_id=run_id,
        hardware=fc.hardware,
        gpu_type=fc.gpu_type,
        machine_type=fc.machine_type,
        worker_count=fc.workers,
        profile=profile,
    )
    preflights = preflight_vertex(plan, regions, settings.project_id)
    lines = [
        f"  {node.family} on vertex/{plan.hardware}: "
        f"{plan.worker_count} x {plan.machine_type} (0 head-node tax)"
    ]
    for region in regions:
        pf = preflights.get(region)
        if pf is None:
            continue
        lines.extend(_render_region(region, pf))
        granted = clamp_worker_count(plan.worker_count, pf)
        if granted < plan.worker_count:
            lines.append(
                f"      the CustomJob would be submitted with {granted} worker(s), "
                f"not {plan.worker_count}"
            )
    return lines


def _report_gce_node(
    cfg: Any, node: Any, run_id: str, settings: Any, profile: Any = None
) -> list[str]:
    """One Compute Engine single-VM family's block: its VM, judged per candidate region."""
    from ..compute_fallback import resolve_candidates
    from ..gce_submit import plan_gce_job

    fc = cfg.resolve_family_compute(node.family)
    plan = plan_gce_job(
        cfg,
        list(node.models),
        run_id=run_id,
        hardware=fc.hardware,
        gpu_type=fc.gpu_type,
        machine_type=fc.machine_type,
        profile=profile,
        settings=settings,
    )
    infra = _batch_infra_or_none()
    candidates = resolve_candidates(settings=settings, infra=infra)
    regions = list(dict.fromkeys(c.region for c in candidates))
    preflights = preflight_gce(plan, regions, settings.project_id)
    lines = [f"  {node.family} on gce/{plan.hardware}: 1 x {plan.machine_type} (0 head-node tax)"]
    for region in regions:
        pf = preflights.get(region)
        if pf is None:
            continue
        lines.extend(_render_region(region, pf))
    return lines


def _report_gke_node(
    cfg: Any, node: Any, run_id: str, settings: Any, profile: Any = None
) -> list[str]:
    """One Google Kubernetes Engine family's block: its node pool, judged per candidate region."""
    from ..compute_fallback import resolve_candidates
    from ..gke_submit import plan_gke_job

    fc = cfg.resolve_family_compute(node.family)
    if fc.gke_cluster_name:
        return [
            f"  {node.family} on gke/{fc.gke_mode}/{fc.hardware}: "
            f"reusing standing cluster {fc.gke_cluster_name!r} (no cluster quota requested)"
        ]
    infra = _batch_infra_or_none()
    plan = plan_gke_job(
        cfg,
        list(node.models),
        run_id=run_id,
        gke_mode=fc.gke_mode,
        cluster_name=fc.gke_cluster_name,
        namespace=getattr(fc, "gke_namespace", None) or cfg.compute.gke_namespace,
        hardware=fc.hardware,
        gpu_type=fc.gpu_type,
        machine_type=fc.machine_type,
        worker_count=fc.workers,
        accelerator_count=fc.accelerator_count or None,
        profile=profile,
        infra=infra,
    )
    candidates = resolve_candidates(settings=settings, infra=infra)
    regions = list(dict.fromkeys(c.region for c in candidates))
    preflights = preflight_gke(plan, regions, settings.project_id)
    lines = [
        f"  {node.family} on gke/{plan.gke_mode}/{plan.hardware}: "
        f"{plan.worker_count} x {plan.machine_type} (0 control-plane vCPU tax)"
    ]
    for region in regions:
        pf = preflights.get(region)
        if pf is None:
            continue
        lines.extend(_render_region(region, pf))
    return lines


def _report_ray_node(
    cfg: Any, node: Any, run_id: str, regions: list[str], settings: Any, profile: Any
) -> list[str]:
    """One Ray family's block: its pools, and each candidate region's verdict on them."""
    from ..engines import ray_io

    plan = ray_io.plan_cluster(
        cfg,
        list(node.models),
        run_id=run_id,
        use_gpu=node.hardware == "gpu",
        gpu_type=node.gpu_type,
        profile=profile,
    )
    seconds = _seconds_per_cell(profile, node.family)
    preflights = preflight_ray(
        plan,
        regions,
        settings.project_id,
        cpu_seconds_per_cell=seconds,
        gpu_seconds_per_cell=seconds,
    )
    unreachable = regions_without_attachment(_attachment_or_none(), regions)

    lines = [f"  {node.family} on ray/{node.hardware}: {_describe_pools(plan)}"]
    if seconds is None:
        # Said out loud rather than left as a row of "~unknown": the reason a projection is missing
        # is that nothing has measured this family yet, which is a fixable state and a different
        # thing from the meter being unreadable.
        lines.append(
            f"    no measured profile for {node.family}; ceilings are reported without "
            f"wall-clock projections"
        )
    for region in regions:
        if region in unreachable:
            lines.append(f"    {region}: UNREACHABLE — {unreachable[region]}")
            continue
        preflight = preflights.get(region)
        if preflight is not None:
            lines.extend(_render_region(region, preflight))
    return lines


def _report_cluster_node(cfg: Any, node: Any, settings: Any, profile: Any) -> list[str]:
    """One ephemeral-Dataproc-cluster family's block: its worker fleet, judged per region.

    The candidate list is `compute_fallback.resolve_candidates` rather than ``ray_regions`` — the
    Dataproc walk is zonal and hops on its own catalogue, so reporting the Ray region list here
    would describe a walk that will not happen. Distinct regions only, since these meters are
    regional and every zone in a region shares one verdict.
    """
    from ..compute_fallback import resolve_candidates
    from ..dataproc_cluster import (
        DEFAULT_WORKER_COUNT as _DEFAULT_WORKER_COUNT,
    )
    from ..dataproc_cluster import (
        cluster_sizing,
        master_machine_type,
        worker_machine_type,
    )

    hardware = node.hardware or "cpu"
    family = cfg.compute.machine_family
    derived, _properties, _audit = cluster_sizing(
        cfg,
        list(node.models),
        hardware=hardware,
        gpu_type=node.gpu_type,
        profile=profile,
    )
    workers = derived if derived is not None else _DEFAULT_WORKER_COUNT
    infra = _batch_infra_or_none()
    candidates = resolve_candidates(settings=settings, infra=infra)
    regions = list(dict.fromkeys(c.region for c in candidates))

    preflights = preflight_cluster(
        regions,
        settings.project_id,
        master_machine_type=master_machine_type(family),
        worker_machine_type=worker_machine_type(hardware, node.gpu_type, family),
        worker_count=workers,
        gpu_type=node.gpu_type if hardware == "gpu" else None,
        accelerators_per_worker=1 if hardware == "gpu" else 0,
    )

    lines = [f"  {node.family} on spark/cluster/{hardware}: {workers} worker(s) + 1 master"]
    for region in regions:
        preflight = preflights.get(region)
        if preflight is None:
            continue
        lines.extend(_render_region(region, preflight))
        granted = clamp_worker_count(workers, preflight)
        if granted < workers:
            lines.append(
                f"      the cluster would be built with {granted} worker(s), not {workers}"
            )
    return lines


def _report_serverless_node(cfg: Any, node: Any, settings: Any, profile: Any) -> list[str]:
    """One Dataproc Serverless family's block: its executor ceiling, judged in the batch region."""
    from ..submit import plan_sizing

    hardware = node.hardware or "cpu"
    props, _sizing = plan_sizing(
        cfg,
        list(node.models),
        hardware=hardware,
        gpu_type=node.gpu_type,
        profile=profile,
    )
    planned_max = (
        int(cfg.compute.max_executors)
        if cfg.compute.max_executors is not None
        else int(props.get("spark.dynamicAllocation.maxExecutors", 8))
    )
    executor_cores = int(props.get("spark.executor.cores", 4))
    min_executors = int(props.get("spark.dynamicAllocation.minExecutors", 2))
    total_batches, gpu_batches = serverless_batch_concurrency(cfg)
    region = settings.region
    preflights = preflight_serverless(
        [region],
        settings.project_id,
        max_executors=planned_max,
        executor_cores=executor_cores,
        min_executors=min_executors,
        hardware=hardware,
        gpu_type=node.gpu_type if hardware == "gpu" else None,
        gpus_per_executor=1 if hardware == "gpu" else 0,
        concurrent_batches=total_batches,
        concurrent_gpu_batches=gpu_batches,
    )
    lines = [
        f"  {node.family} on spark/serverless/{hardware}: "
        f"max_executors={planned_max} "
        f"({executor_cores} vCPU + {SERVERLESS_SHUFFLE_DISK_GB} GB disk/node)"
    ]
    pf = preflights.get(region)
    if pf is not None:
        lines.extend(_render_region(region, pf))
        granted = clamp_serverless_executors(planned_max, pf, min_executors=min_executors)
        if granted < planned_max:
            lines.append(
                f"      the Serverless batch would be submitted with maxExecutors={granted}, "
                f"not {planned_max}"
            )
    return lines


def _report_automl_node(cfg: Any, node: Any, regions: list[str], settings: Any) -> list[str]:
    """One Vertex AI AutoML family's block: trainer and Dataflow workers, judged per region."""
    fc = cfg.resolve_family_compute(node.family)
    mt = str(fc.machine_type or "n1-standard-8")
    if mt == "auto":
        mt = "n1-standard-8"
    replicas = max(1, int(fc.workers or 1))
    df_workers = max(1, int(fc.max_workers or fc.workers or 2))
    preflights = preflight_automl(
        regions,
        settings.project_id,
        trainer_machine_type=mt,
        trainer_replicas=replicas,
        hardware=fc.hardware,
        gpu_type=fc.gpu_type if fc.hardware == "gpu" else None,
        accelerator_count=max(1, int(fc.accelerator_count or 1)),
        dataflow_max_workers=df_workers,
    )
    automl_mode = fc.automl_mode or cfg.compute.automl_mode
    lines = [
        f"  {node.family} on vertex_automl/{automl_mode}/{fc.hardware}: "
        f"{replicas} x {mt} trainer + {df_workers} x n1-standard-4 Dataflow worker(s)"
    ]
    for region in regions:
        pf = preflights.get(region)
        if pf is not None:
            lines.extend(_render_region(region, pf))
    return lines


def _render_region(region: str, preflight: QuotaPreflight) -> list[str]:
    """A region's verdict headline plus every non-trivial finding under it (pure)."""
    verdict = "BLOCKED" if preflight.blocked else "CLAMPED" if preflight.clamped else "OK"
    return [f"    {region}: {verdict}", *(f"      {line}" for line in preflight.render())]


def describe_pools(plan: RayClusterPlan) -> str:
    """The pools this job will actually create, as ``cpu[1,20]`` (pure).

    A pool with no planned nodes is omitted rather than printed at its default bounds. A CPU-only
    job's plan still carries ``gpu_min_nodes``/``gpu_max_nodes`` — they are fields on every plan —
    and printing them beside a job that will never ask for a GPU reads as though it will.
    """
    parts = []
    if plan.cpu_node_count > 0:
        parts.append(f"cpu[{plan.cpu_min_nodes},{plan.cpu_max_nodes}]")
    if plan.gpu_node_count > 0:
        parts.append(f"gpu[{plan.gpu_min_nodes},{plan.gpu_max_nodes}]")
    return " ".join(parts) or "no worker pools"


_describe_pools = describe_pools


def _batch_infra_or_none() -> Any:
    """Resolve `BatchInfra` best-effort so quota reporting never raises when env vars are unset."""
    from ..batch_infra import BatchInfra

    try:
        return BatchInfra.resolve()
    except Exception as exc:  # noqa: BLE001 - report_for_run is best-effort
        _log.debug("quota report: BatchInfra unavailable: %r", exc)
        return None


def _attachment_or_none() -> str | None:
    """The configured PSC-I attachment, or ``None`` when the infra cannot be resolved (pure-ish)."""
    from ..ray_infra import RayInfra

    try:
        return RayInfra.resolve().network_attachment
    except Exception as exc:  # noqa: BLE001 - an unresolvable infra rules out no region
        _log.debug("quota report: RayInfra unavailable: %r", exc)
        return None


def _seconds_per_cell(profile: Any, family: str) -> float | None:
    """The measured per-cell wall clock for one family, or ``None`` when nothing measured it.

    ``planning_wall_s`` rather than the raw median: it is the number the sizing advisor already
    consumes (median x the time margin), so the wall clock this report quotes is the same one the
    fleet was sized against. Quoting a different one would put two contradictory estimates in front
    of the same operator.
    """
    if profile is None:
        return None
    cost = profile.for_family(family)
    return cost.planning_wall_s if cost is not None else None
