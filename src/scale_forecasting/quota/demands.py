"""Per-runtime quota demand builders, preflight checks, and executor clamps (Layer 2)."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ..resources.catalog import machine_cores
from .metrics import (
    GPU_METRIC_SUFFIX as _GPU_METRIC_SUFFIX,
)
from .metrics import (
    QUOTA_BLOCKED,
    QUOTA_CLAMPED,
    SERVERLESS_SHUFFLE_DISK_GB,
    QuotaDemand,
    QuotaReading,
    compute_cpu_metric,
    compute_disk_metric,
    compute_gpu_metric,
    read_limits,
    vertex_cpu_metric,
    vertex_gpu_metric,
)
from .reconcile import (
    QuotaAdvice,
    QuotaOutcome,
    QuotaPreflight,
    advise,
    reconcile,
)

if TYPE_CHECKING:
    from ..engines.ray_io import RayClusterPlan


def gpu_type_from_accelerator(accelerator_type: str) -> str | None:
    """Vertex's accelerator enum back to the config's short name — ``NVIDIA_TESLA_T4`` → ``T4``.

    The plan carries the enum (that is what the SDK wants) while the quota table is keyed on the
    short name (that is what a person types and what the metric id echoes). Deriving one from the
    other here means the preflight needs nothing threaded down from the config.

    Pure. ``None`` for a name whose remainder is not in `_GPU_METRIC_SUFFIX` — an accelerator we
    have no meter for is one the preflight declines to judge, not one it guesses about.
    """
    normalized = accelerator_type.upper().replace("-", "_")
    name = normalized.removeprefix("NVIDIA_").removeprefix("TESLA_")
    return name if name in _GPU_METRIC_SUFFIX else None


def ray_demands(plan: RayClusterPlan, region: str) -> list[QuotaDemand]:
    """The meters a Vertex Ray cluster of this shape will draw on, in one region (pure).

    Three demands at most, and the third is the one the old documentation missed entirely:

    * the **GPU device** meter, pool-scoped, so a shortfall lowers the GPU pool's ceiling;
    * the **CPU pool** against Vertex's training-vCPU meter for its machine family, shared-scope;
    * the **whole cluster's** vCPU total — head node plus both pools at full scale — as a
      `QuotaDemand.fixed_only` ask, because those three bill to the same meter at three different
      rates and no per-node figure describes the sum.

    A pool with no planned nodes contributes nothing: a run with no deep-learning work should not be
    blocked by an accelerator allowance it was never going to spend.

    Note both vCPU demands are Vertex's, not Compute Engine's. A Ray worker is a Vertex training
    node and is billed as one; ``compute.googleapis.com/cpus`` has nothing to say about it.
    """
    demands: list[QuotaDemand] = []

    gpu_type = gpu_type_from_accelerator(plan.accelerator_type)
    if plan.gpu_node_count > 0 and plan.accelerator_count > 0 and gpu_type:
        metric = vertex_gpu_metric(gpu_type)
        if metric is not None:
            demands.append(
                QuotaDemand(
                    metric=metric,
                    region=region,
                    pool="gpu",
                    per_unit=plan.accelerator_count,
                    min_units=plan.gpu_min_nodes,
                    max_units=plan.gpu_max_nodes,
                )
            )

    if plan.cpu_node_count > 0:
        demands.append(
            QuotaDemand(
                metric=vertex_cpu_metric(plan.cpu_machine_type),
                region=region,
                pool="cpu",
                per_unit=machine_cores(plan.cpu_machine_type),
                min_units=plan.cpu_min_nodes,
                max_units=plan.cpu_max_nodes,
            )
        )

    # Group vCPU totals by each machine's own Vertex training-CPU metric so mixed-family clusters
    # (e.g., n1 head + g2 L4 GPU pool) meter every family's allowance instead of lumping into head.
    vcpus_by_metric: dict[str, tuple[Any, int]] = {}

    def _add_vcpus(machine_type: str, count: int) -> None:
        if count <= 0:
            return
        metric = vertex_cpu_metric(machine_type)
        prev = vcpus_by_metric.get(metric.metric)
        vcpus_by_metric[metric.metric] = (metric, (prev[1] if prev else 0) + count)

    _add_vcpus(plan.head_machine_type, machine_cores(plan.head_machine_type))
    if plan.cpu_node_count > 0:
        _add_vcpus(plan.cpu_machine_type, plan.cpu_max_nodes * machine_cores(plan.cpu_machine_type))
    if plan.gpu_node_count > 0:
        _add_vcpus(plan.gpu_machine_type, plan.gpu_max_nodes * machine_cores(plan.gpu_machine_type))

    for metric, total_vcpus in vcpus_by_metric.values():
        demands.append(
            QuotaDemand(
                metric=metric,
                region=region,
                pool="cluster",
                per_unit=0,
                min_units=0,
                max_units=0,
                fixed=total_vcpus,
            )
        )
    return demands


def preflight_ray(
    plan: RayClusterPlan,
    regions: list[str],
    project_id: str,
    *,
    fetch: Any = None,
    cpu_seconds_per_cell: float | None = None,
    gpu_seconds_per_cell: float | None = None,
) -> dict[str, QuotaPreflight]:
    """Read every candidate region's meters and judge this cluster shape against each.

    Returns one `QuotaPreflight` per region, in the order given. Regions are judged **all at once**
    rather than lazily per attempt because the reading is one GET per metric for every region at
    once — so knowing that two of three candidates are hopeless costs exactly as much as knowing it
    about one, and the walk can then be handed only the candidates worth spending a create on.

    ``*_seconds_per_cell`` come from the measured profile when there is one; without them the advice
    still reports the ceiling and the throttle ratio, just not a wall clock.
    """
    demands_by_region = {region: ray_demands(plan, region) for region in regions}
    metrics = {d.metric.metric: d.metric for ds in demands_by_region.values() for d in ds}
    readings = read_limits(project_id, list(metrics.values()), regions, fetch=fetch)

    result: dict[str, QuotaPreflight] = {}
    for region, demands in demands_by_region.items():
        outcomes: list[QuotaOutcome] = []
        advice: list[QuotaAdvice] = []
        for demand in demands:
            reading = readings.get(
                (demand.metric.metric, region),
                QuotaReading(demand.metric, region, None, "not read"),
            )
            outcome = reconcile(demand, reading)
            outcomes.append(outcome)
            pool_plan = plan.gpu_pool if demand.pool == "gpu" else plan.cpu_pool
            if demand.metric.scope == "pool" and pool_plan is not None:
                advice.append(
                    advise(
                        outcome,
                        n_cells=pool_plan.n_cells,
                        slots_per_unit=pool_plan.slots_per_unit,
                        saturating_units=pool_plan.saturating_units,
                        seconds_per_cell=(
                            gpu_seconds_per_cell if demand.pool == "gpu" else cpu_seconds_per_cell
                        ),
                        density_note=pool_plan.density_note,
                    )
                )
        result[region] = QuotaPreflight(
            region=region, outcomes=tuple(outcomes), advice=tuple(advice)
        )
    return result


def apply_to_ray_plan(plan: RayClusterPlan, preflight: QuotaPreflight) -> RayClusterPlan:
    """A copy of ``plan`` with each pool's bounds lowered to what the region will grant (pure).

    Only the *plan* changes. The config is untouched and so is ``run_id``: the same authored config
    still resolves to the same run in a region that grants less, which is what makes two runs of the
    same work comparable across a quota change. The adjustment is recorded in telemetry instead.

    ``autoscale`` is switched off for the whole cluster when a pool comes back with a one-node
    ceiling, because Vertex requires ``min < max`` strictly and a single node has no such range. The
    switch is cluster-wide rather than per-pool only because `RayClusterPlan.autoscale` is one flag;
    the alternative — a fixed pool beside an autoscaling one — is a shape the plan cannot express,
    and inventing it to avoid a rare degenerate case is not worth the surface.

    ``[cpu|gpu]_node_count`` is lowered alongside the ceiling. It is the fixed-size-equivalent, so
    leaving it above a ceiling that was just lowered would mean the fixed path provisions a fleet
    the region has already said no to.
    """
    changes: dict[str, Any] = {}
    autoscale = plan.autoscale

    for pool, min_field, max_field, count_field in (
        ("cpu", "cpu_min_nodes", "cpu_max_nodes", "cpu_node_count"),
        ("gpu", "gpu_min_nodes", "gpu_max_nodes", "gpu_node_count"),
    ):
        outcome = preflight.for_pool(pool)
        if outcome is None or outcome.status != QUOTA_CLAMPED:
            continue
        changes[min_field] = outcome.min_units
        changes[max_field] = outcome.max_units
        changes[count_field] = min(getattr(plan, count_field), outcome.max_units)
        if not outcome.autoscale_viable:
            autoscale = False

    if not changes:
        return plan
    if autoscale != plan.autoscale:
        changes["autoscale"] = autoscale
    return replace(plan, **changes)


# --- Dataproc clusters: assembling the ask, and applying the answer -----------------------------


def cluster_demands(
    region: str,
    *,
    master_machine_type: str,
    worker_machine_type: str,
    worker_count: int,
    gpu_type: str | None = None,
    accelerators_per_worker: int = 0,
) -> list[QuotaDemand]:
    """The meters a Dataproc cluster of this shape will draw on, in one region (pure).

    Two demands, and both are **Compute Engine's**. A Dataproc cluster is a set of GCE VMs and is
    billed as one; nothing under ``dataproc.googleapis.com`` is a capacity meter, so there is no
    third, Dataproc-specific number to go looking for.

    * the **GPU device** meter, pool-scoped, so a shortfall lowers the worker count. Note this is
      `compute_gpu_metric` and not `vertex_gpu_metric` — the same T4 reads 4 here and 12 on the Ray
      path, and reaching for the wrong one is the mistake this module exists to make impossible.
    * the **cluster's vCPUs**, master plus workers, against `compute_cpu_metric`. Shared scope, so
      a shortfall is reported rather than acted on (see `QuotaMetric.scope`): those vCPUs are the
      same pool every other VM in the project draws from, and shrinking *this* cluster because
      something else is using the region is a judgement call belonging to a person. The one case it
      does stop a run is when even a single worker will not fit, which is not a judgement call.

    ``min_units`` is **1, not the worker count**, and that difference is the whole behaviour. A
    Dataproc cluster does not autoscale, so its "floor" is not a shape requirement the way a Ray
    pool's is — it is just the smallest thing that is still a cluster. An allowance that seats two
    of the eight workers asked for should build a two-worker cluster and say so, not refuse to
    build anything.

    No wall-clock advice comes back from this path, and the omission is deliberate rather than
    unfinished: `advise` prices a ceiling in cells-per-slot, and a cluster is sized against *tasks*
    — buckets of `compute.bucket_target_cells` cells that run sequentially inside one frame (see
    `dataproc_cluster.cluster_sizing`). Quoting the Ray arithmetic over a different unit would put a
    confidently wrong number in front of an operator.
    """
    demands: list[QuotaDemand] = []
    workers = max(1, worker_count)

    if gpu_type and accelerators_per_worker > 0:
        metric = compute_gpu_metric(gpu_type)
        if metric is not None:
            demands.append(
                QuotaDemand(
                    metric=metric,
                    region=region,
                    pool="gpu",
                    per_unit=accelerators_per_worker,
                    min_units=1,
                    max_units=workers,
                )
            )

    demands.append(
        QuotaDemand(
            metric=compute_cpu_metric(),
            region=region,
            pool="worker",
            per_unit=machine_cores(worker_machine_type),
            min_units=1,
            max_units=workers,
            fixed=machine_cores(master_machine_type),
        )
    )
    return demands


def preflight_cluster(
    regions: list[str],
    project_id: str,
    *,
    master_machine_type: str,
    worker_machine_type: str,
    worker_count: int,
    gpu_type: str | None = None,
    accelerators_per_worker: int = 0,
    fetch: Any = None,
) -> dict[str, QuotaPreflight]:
    """Read each candidate region's Compute Engine meters and judge this cluster shape against them.

    The Dataproc analog of `preflight_ray`, and the same economics: one GET per metric returns every
    regional bucket, so judging three candidate regions costs exactly what judging one does. Returns
    one `QuotaPreflight` per region, in the order given.

    The Dataproc candidate list is *zonal* (`compute_fallback.Candidate`) while these meters are
    regional, so several candidates share a verdict. Callers group by region before calling.
    """
    demands_by_region = {
        region: cluster_demands(
            region,
            master_machine_type=master_machine_type,
            worker_machine_type=worker_machine_type,
            worker_count=worker_count,
            gpu_type=gpu_type,
            accelerators_per_worker=accelerators_per_worker,
        )
        for region in regions
    }
    metrics = {d.metric.metric: d.metric for ds in demands_by_region.values() for d in ds}
    readings = read_limits(project_id, list(metrics.values()), regions, fetch=fetch)

    result: dict[str, QuotaPreflight] = {}
    for region, demands in demands_by_region.items():
        outcomes = [
            reconcile(
                demand,
                readings.get(
                    (demand.metric.metric, region),
                    QuotaReading(demand.metric, region, None, "not read"),
                ),
            )
            for demand in demands
        ]
        result[region] = QuotaPreflight(region=region, outcomes=tuple(outcomes))
    return result


def clamp_worker_count(worker_count: int, preflight: QuotaPreflight) -> int:
    """The worker count this region will actually grant, never above the one asked for (pure).

    Only the device meter moves this number — the vCPU meter is shared and reports rather than
    reshapes. Floored at one, because a zero-worker cluster is not a smaller cluster, it is a
    different thing; a region that cannot seat even one worker comes back `QuotaPreflight.blocked`
    and is dropped from the walk before this is ever consulted.
    """
    outcome = preflight.for_pool("gpu")
    if outcome is None or outcome.status != QUOTA_CLAMPED:
        return worker_count
    return max(1, min(worker_count, outcome.max_units))


# --- Vertex AI CustomJob: assembling the ask, and applying the answer ---------------------------


def vertex_demands(plan: Any, region: str) -> list[QuotaDemand]:
    """The meters a Vertex AI ``CustomJob`` of this shape will draw on, in one region (pure).

    Draws on the same Vertex custom-model-training meters as Ray on Vertex (`vertex_gpu_metric` and
    `vertex_cpu_metric`), but with ``fixed=0`` because a ``CustomJob`` has **zero head-node tax**:
    every replica in ``worker_pool_specs`` is an active training worker.
    """
    demands: list[QuotaDemand] = []
    workers = max(1, int(plan.worker_count))

    gpu_type = gpu_type_from_accelerator(plan.accelerator_type)
    if plan.accelerator_count > 0 and gpu_type:
        metric = vertex_gpu_metric(gpu_type)
        if metric is not None:
            demands.append(
                QuotaDemand(
                    metric=metric,
                    region=region,
                    pool="gpu",
                    per_unit=plan.accelerator_count,
                    min_units=1,
                    max_units=workers,
                )
            )

    demands.append(
        QuotaDemand(
            metric=vertex_cpu_metric(plan.machine_type),
            region=region,
            pool="worker",
            per_unit=machine_cores(plan.machine_type),
            min_units=1,
            max_units=workers,
            fixed=0,
        )
    )
    return demands


def preflight_vertex(
    plan: Any,
    regions: list[str],
    project_id: str,
    *,
    fetch: Any = None,
) -> dict[str, QuotaPreflight]:
    """Read each candidate region's Vertex training meters and judge ``plan`` against them."""
    demands_by_region = {region: vertex_demands(plan, region) for region in regions}
    metrics = {d.metric.metric: d.metric for ds in demands_by_region.values() for d in ds}
    readings = read_limits(project_id, list(metrics.values()), regions, fetch=fetch)

    result: dict[str, QuotaPreflight] = {}
    for region, demands in demands_by_region.items():
        outcomes = [
            reconcile(
                demand,
                readings.get(
                    (demand.metric.metric, region),
                    QuotaReading(demand.metric, region, None, "not read"),
                ),
            )
            for demand in demands
        ]
        result[region] = QuotaPreflight(region=region, outcomes=tuple(outcomes))
    return result


# --- Compute Engine single VM: assembling the ask, and applying the answer ---------------------


def gce_demands(plan: Any, region: str) -> list[QuotaDemand]:
    """The meters a Compute Engine single-VM job of this shape will draw on, in one region (pure).

    Draws on Compute Engine meters (`compute_gpu_metric` and `compute_cpu_metric`) with ``fixed=0``
    and ``min_units=max_units=1``: a single VM has zero head/master node tax and requires 1 unit.
    """
    demands: list[QuotaDemand] = []

    gpu_type = plan.gpu_type or gpu_type_from_accelerator(getattr(plan, "accelerator_type", ""))
    if plan.accelerator_count > 0 and gpu_type:
        metric = compute_gpu_metric(gpu_type)
        if metric is not None:
            demands.append(
                QuotaDemand(
                    metric=metric,
                    region=region,
                    pool="gpu",
                    per_unit=plan.accelerator_count,
                    min_units=1,
                    max_units=1,
                )
            )

    demands.append(
        QuotaDemand(
            metric=compute_cpu_metric(),
            region=region,
            pool="worker",
            per_unit=machine_cores(plan.machine_type),
            min_units=1,
            max_units=1,
            fixed=0,
        )
    )
    return demands


def preflight_gce(
    plan: Any,
    regions: list[str],
    project_id: str,
    *,
    fetch: Any = None,
) -> dict[str, QuotaPreflight]:
    """Read each candidate region's Compute Engine meters and judge ``plan`` against them."""
    demands_by_region = {region: gce_demands(plan, region) for region in regions}
    metrics = {d.metric.metric: d.metric for ds in demands_by_region.values() for d in ds}
    readings = read_limits(project_id, list(metrics.values()), regions, fetch=fetch)

    result: dict[str, QuotaPreflight] = {}
    for region, demands in demands_by_region.items():
        outcomes = [
            reconcile(
                demand,
                readings.get(
                    (demand.metric.metric, region),
                    QuotaReading(demand.metric, region, None, "not read"),
                ),
            )
            for demand in demands
        ]
        result[region] = QuotaPreflight(region=region, outcomes=tuple(outcomes))
    return result


# --- Google Kubernetes Engine (GKE): node-pool Compute Engine meters ----------------------------


def gke_demands(plan: Any, region: str) -> list[QuotaDemand]:
    """The meters a GKE job's node pool will draw on, in one region (pure).

    GKE node pools provision Compute Engine VMs underneath, so they draw on the regional Compute
    Engine device (`compute_gpu_metric`) and vCPU (`compute_cpu_metric`) meters with ``fixed=0``
    (GKE's control plane is Google-managed and consumes zero project vCPU quota).
    """
    demands: list[QuotaDemand] = []
    workers = max(1, int(getattr(plan, "worker_count", 1) or 1))

    gpu_type = plan.gpu_type or gpu_type_from_accelerator(getattr(plan, "accelerator_type", ""))
    if plan.accelerator_count > 0 and gpu_type:
        metric = compute_gpu_metric(gpu_type)
        if metric is not None:
            demands.append(
                QuotaDemand(
                    metric=metric,
                    region=region,
                    pool="gpu",
                    per_unit=plan.accelerator_count,
                    min_units=1,
                    max_units=workers,
                )
            )

    demands.append(
        QuotaDemand(
            metric=compute_cpu_metric(),
            region=region,
            pool="worker",
            per_unit=machine_cores(plan.machine_type),
            min_units=1,
            max_units=workers,
            fixed=0,
        )
    )
    return demands


def preflight_gke(
    plan: Any,
    regions: list[str],
    project_id: str,
    *,
    fetch: Any = None,
) -> dict[str, QuotaPreflight]:
    """Read each candidate region's Compute Engine meters and judge a GKE ``plan`` against them."""
    demands_by_region = {region: gke_demands(plan, region) for region in regions}
    metrics = {d.metric.metric: d.metric for ds in demands_by_region.values() for d in ds}
    readings = read_limits(project_id, list(metrics.values()), regions, fetch=fetch)

    result: dict[str, QuotaPreflight] = {}
    for region, demands in demands_by_region.items():
        outcomes = [
            reconcile(
                demand,
                readings.get(
                    (demand.metric.metric, region),
                    QuotaReading(demand.metric, region, None, "not read"),
                ),
            )
            for demand in demands
        ]
        result[region] = QuotaPreflight(region=region, outcomes=tuple(outcomes))
    return result


# --- Dataproc Serverless Spark: shuffle-disk, vCPU, and L4 GPU meters ---------------------------


def serverless_batch_concurrency(cfg: Any) -> tuple[int, int]:
    """Return ``(total_serverless_batches, gpu_serverless_batches)`` planned for ``cfg`` (pure).

    Because `dag.plan_dag` dispatches every active model family in parallel, concurrent Dataproc
    Serverless batches share the project's regional ``disks_total_gb`` and ``cpus`` quotas (and
    concurrent GPU batches share ``nvidia_l4_gpus``). Dividing the regional reading across the
    active concurrent batches prevents two parallel family jobs from each claiming >50% of the
    regional shuffle-disk ceiling and colliding mid-run.
    """
    from ..dag import dag_nodes, plan_dag

    nodes = [
        n
        for n in dag_nodes(plan_dag(cfg))
        if n.runtime == "spark" and (n.spark_mode or "serverless") == "serverless"
    ]
    total = max(1, len(nodes))
    gpu = max(1, sum(1 for n in nodes if n.hardware == "gpu"))
    return total, gpu


def serverless_demands(
    region: str,
    *,
    max_executors: int,
    executor_cores: int = 4,
    driver_cores: int = 4,
    min_executors: int = 2,
    hardware: str = "cpu",
    gpu_type: str | None = None,
    gpus_per_executor: int = 1,
    disk_gb_per_node: int = SERVERLESS_SHUFFLE_DISK_GB,
) -> list[QuotaDemand]:
    """The Compute Engine meters a Dataproc Serverless Spark batch draws on, in one region (pure).

    Every Serverless node (1 driver + each executor) attaches a ``disk_gb_per_node`` (400 GB)
    shuffle disk billed to ``compute.googleapis.com/disks_total_gb`` (`compute_disk_metric`) and
    ``executor_cores`` vCPUs (`compute_cpu_metric`). When ``hardware == "gpu"``, each executor also
    attaches ``gpus_per_executor`` L4 accelerators billed to `compute_gpu_metric`.
    """
    execs = max(1, int(max_executors))
    floor = max(1, min(int(min_executors), execs))
    disk_gb = max(1, int(disk_gb_per_node))

    demands: list[QuotaDemand] = [
        QuotaDemand(
            metric=compute_disk_metric(),
            region=region,
            pool="disk",
            per_unit=disk_gb,
            min_units=floor,
            max_units=execs,
            fixed=disk_gb,  # 1 driver node shuffle disk
        )
    ]
    if hardware == "gpu" and gpus_per_executor > 0:
        metric = compute_gpu_metric(gpu_type or "L4")
        if metric is not None:
            demands.append(
                QuotaDemand(
                    metric=metric,
                    region=region,
                    pool="gpu",
                    per_unit=max(1, int(gpus_per_executor)),
                    min_units=floor,
                    max_units=execs,
                    fixed=0,
                )
            )
    demands.append(
        QuotaDemand(
            metric=compute_cpu_metric(),
            region=region,
            pool="worker",
            per_unit=max(1, int(executor_cores)),
            min_units=floor,
            max_units=execs,
            fixed=max(1, int(driver_cores)),
        )
    )
    return demands


def preflight_serverless(
    regions: list[str],
    project_id: str,
    *,
    max_executors: int,
    executor_cores: int = 4,
    driver_cores: int = 4,
    min_executors: int = 2,
    hardware: str = "cpu",
    gpu_type: str | None = None,
    gpus_per_executor: int = 1,
    disk_gb_per_node: int = SERVERLESS_SHUFFLE_DISK_GB,
    concurrent_batches: int = 1,
    concurrent_gpu_batches: int = 1,
    fetch: Any = None,
) -> dict[str, QuotaPreflight]:
    """Read each candidate region's Compute Engine meters and judge a Serverless batch against them.

    When ``concurrent_batches > 1`` (multiple model families dispatched in parallel onto Serverless
    Spark in the same `dag.plan_dag`), regional ``disks_total_gb`` and ``cpus`` limits are divided
    evenly across the concurrent batches (and GPU limits across ``concurrent_gpu_batches``) so the
    combined fleet across all parallel batches never exceeds the project's regional allowance.
    """
    n_batches = max(1, int(concurrent_batches))
    n_gpu_batches = max(1, int(concurrent_gpu_batches))
    demands_by_region = {
        region: serverless_demands(
            region,
            max_executors=max_executors,
            executor_cores=executor_cores,
            driver_cores=driver_cores,
            min_executors=min_executors,
            hardware=hardware,
            gpu_type=gpu_type,
            gpus_per_executor=gpus_per_executor,
            disk_gb_per_node=disk_gb_per_node,
        )
        for region in regions
    }
    metrics = {d.metric.metric: d.metric for ds in demands_by_region.values() for d in ds}
    readings = read_limits(project_id, list(metrics.values()), regions, fetch=fetch)

    result: dict[str, QuotaPreflight] = {}
    for region, demands in demands_by_region.items():
        outcomes: list[QuotaOutcome] = []
        for demand in demands:
            raw = readings.get(
                (demand.metric.metric, region),
                QuotaReading(demand.metric, region, None, "not read"),
            )
            divisor = n_gpu_batches if demand.pool == "gpu" else n_batches
            if raw.limit is not None and divisor > 1:
                scaled_limit = raw.limit // divisor
                scaled = QuotaReading(
                    metric=raw.metric,
                    region=raw.region,
                    limit=scaled_limit,
                    detail=(
                        f"{raw.detail} (per-batch share {scaled_limit} of {raw.limit} "
                        f"across {divisor} concurrent batches)"
                    ),
                )
            else:
                scaled = raw
            outcomes.append(reconcile(demand, scaled))
        result[region] = QuotaPreflight(region=region, outcomes=tuple(outcomes))
    return result


def clamp_serverless_executors(
    max_executors: int,
    preflight: QuotaPreflight,
    *,
    min_executors: int = 2,
) -> int:
    """The executor ceiling this region will actually grant a Serverless batch (pure).

    Checks every metered resource on ``preflight`` (shuffle-disk GB, L4 GPUs, and regional vCPUs)
    and returns the tightest bound that fits within all readable regional allowances, floored at 1
    (or ``min(min_executors, max_executors)`` when that floor fits).
    """
    platform_min = max(2, int(min_executors))
    ceiling = max(platform_min, int(max_executors))
    granted = ceiling
    for outcome in preflight.outcomes:
        if outcome.status == QUOTA_BLOCKED:
            return platform_min
        if outcome.status == QUOTA_CLAMPED:
            granted = min(granted, outcome.max_units)
        elif outcome.reading.limit is not None and not outcome.demand.fixed_only:
            fit = outcome.demand.units_within(outcome.reading.limit)
            granted = min(granted, fit)
    return max(platform_min, min(int(max_executors), granted))


# --- Vertex AI AutoML / Tabular Workflow: Vertex training + Dataflow Compute Engine meters ------


def automl_demands(
    region: str,
    *,
    trainer_machine_type: str = "n1-standard-8",
    trainer_replicas: int = 1,
    hardware: str = "cpu",
    gpu_type: str | None = None,
    accelerator_count: int = 1,
    dataflow_machine_type: str = "n1-standard-4",
    dataflow_max_workers: int = 2,
) -> list[QuotaDemand]:
    """The Vertex AI and Compute Engine meters a Vertex AutoML family job draws on (pure).

    Stage 1/2 trial trainers draw on Vertex AI custom-model-training meters (`vertex_cpu_metric` and
    `vertex_gpu_metric`), while Dataflow evaluation workers draw on Compute Engine regional vCPUs
    (`compute_cpu_metric`).
    """
    replicas = max(1, int(trainer_replicas))
    df_workers = max(1, int(dataflow_max_workers))
    demands: list[QuotaDemand] = []
    if hardware == "gpu" and gpu_type and accelerator_count > 0:
        metric = vertex_gpu_metric(gpu_type)
        if metric is not None:
            demands.append(
                QuotaDemand(
                    metric=metric,
                    region=region,
                    pool="gpu",
                    per_unit=max(1, int(accelerator_count)),
                    min_units=1,
                    max_units=replicas,
                )
            )
    demands.append(
        QuotaDemand(
            metric=vertex_cpu_metric(trainer_machine_type),
            region=region,
            pool="trainer",
            per_unit=machine_cores(trainer_machine_type),
            min_units=1,
            max_units=replicas,
            fixed=0,
        )
    )
    demands.append(
        QuotaDemand(
            metric=compute_cpu_metric(),
            region=region,
            pool="dataflow",
            per_unit=machine_cores(dataflow_machine_type),
            min_units=1,
            max_units=df_workers,
            fixed=0,
        )
    )
    return demands


def preflight_automl(
    regions: list[str],
    project_id: str,
    *,
    trainer_machine_type: str = "n1-standard-8",
    trainer_replicas: int = 1,
    hardware: str = "cpu",
    gpu_type: str | None = None,
    accelerator_count: int = 1,
    dataflow_machine_type: str = "n1-standard-4",
    dataflow_max_workers: int = 2,
    fetch: Any = None,
) -> dict[str, QuotaPreflight]:
    """Read each candidate region's Vertex AI + Compute Engine meters for a Vertex AutoML job."""
    demands_by_region = {
        region: automl_demands(
            region,
            trainer_machine_type=trainer_machine_type,
            trainer_replicas=trainer_replicas,
            hardware=hardware,
            gpu_type=gpu_type,
            accelerator_count=accelerator_count,
            dataflow_machine_type=dataflow_machine_type,
            dataflow_max_workers=dataflow_max_workers,
        )
        for region in regions
    }
    metrics = {d.metric.metric: d.metric for ds in demands_by_region.values() for d in ds}
    readings = read_limits(project_id, list(metrics.values()), regions, fetch=fetch)

    result: dict[str, QuotaPreflight] = {}
    for region, demands in demands_by_region.items():
        outcomes = [
            reconcile(
                demand,
                readings.get(
                    (demand.metric.metric, region),
                    QuotaReading(demand.metric, region, None, "not read"),
                ),
            )
            for demand in demands
        ]
        result[region] = QuotaPreflight(region=region, outcomes=tuple(outcomes))
    return result
