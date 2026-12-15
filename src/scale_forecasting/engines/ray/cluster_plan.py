"""RayClusterPlan, pool sizing, cluster naming, and autoscaling bounds."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ...resources.catalog import device_floor_fraction
from ...resources.fleet import (
    RuntimeResourcePlan,
    max_slot_memory_bytes,
    plan_fleet,
    schedulable_cores,
)
from ...resources.slot import merge_slots, resource_slot
from .hardware_catalog import device_memory_bytes

if TYPE_CHECKING:
    from ...config import RunConfig
    from ...profiling.cost import ComputeProfile
from ...errors import get_logger
from .hardware_catalog import (
    ACCELERATOR_TYPES as _ACCELERATOR_TYPES,
)
from .hardware_catalog import (
    GPU_FAMILY as _GPU_FAMILY,
)
from .hardware_catalog import (
    GPU_MACHINE_PREFIX as _GPU_MACHINE_PREFIX,
)
from .hardware_catalog import (
    NOMINAL_AUTO_FRACTION as _NOMINAL_AUTO_FRACTION,
)
from .hardware_catalog import (
    pool_unit_shape,
    split_gpu_cpu_models,
)
from .hardware_catalog import (
    resolve_ray_pool_machine_and_acc as _resolve_ray_pool_machine_and_acc,
)

_log = get_logger(__name__)


@dataclass(frozen=True)
class RayClusterPlan:
    """An autoscaling Vertex Ray cluster spec, sized to a run's fan-out (pure product of config).

    Autoscaling by default: when ``autoscale`` each worker pool is created
    with a Vertex ``AutoscalingSpec`` bounded by its resolved ``[cpu|gpu]_min_nodes`` /
    ``[cpu|gpu]_max_nodes`` and starts at its min; when ``autoscale`` is False both pools are fixed
    at ``cpu_node_count`` / ``gpu_node_count`` (a fixed-size mode, no ``autoscaling_spec``).

    ``cpu_node_count`` / ``gpu_node_count`` are the deterministic fixed-size-equivalent the fan-out
    implies — the actual node count on the fixed path, and the initial/reference size on the
    autoscaling path (where the SDK starts the pool at ``min`` instead). ``reuse=True`` means an
    existing cluster is targeted by name (skip create + skip teardown); the sizing fields then
    describe what it *should* be. ``sizing_gpu_fraction`` is the fraction used to size the GPU pool;
    the on-cluster calibration may request a different actual ``num_gpus`` per task.
    ``n_gpu_cells`` / ``n_cpu_cells`` are the per-pool task counts the sizing derived from.
    """

    cluster_name: str
    reuse: bool
    head_machine_type: str
    cpu_machine_type: str
    cpu_node_count: int
    gpu_machine_type: str
    gpu_node_count: int
    accelerator_type: str
    accelerator_count: int
    sizing_gpu_fraction: float
    n_gpu_cells: int
    n_cpu_cells: int
    # Autoscaling spec. ``autoscale`` gates whether the pools carry an ``AutoscalingSpec``; the
    # resolved per-pool ``[min, max]`` bounds it. The max is derived from this run's fan-out
    # (`_resolve_pool_max`) unless the pool was explicitly pinned. All pure products of the config
    # + the run's cell counts → snapshotted for audit.
    autoscale: bool
    cpu_min_nodes: int
    cpu_max_nodes: int
    gpu_min_nodes: int
    gpu_max_nodes: int
    # The full sizing decision behind each pool's node count, with its evidence attached — which
    # axes were measured, which fell back to a constant, what was clamped. The node counts above
    # are `derived_units` off these; keeping the whole record on the plan is what makes a
    # sizing choice auditable after the run rather than only reproducible from the config.
    # ``None`` on a plan built before the pool plans existed (nothing constructs one that way
    # today, but the default keeps the dataclass constructible field-by-field in tests).
    cpu_pool: RuntimeResourcePlan | None = None
    gpu_pool: RuntimeResourcePlan | None = None

    @property
    def total_worker_nodes(self) -> int:
        """Fixed-size-equivalent worker count across both pools — the number the fan-out implies.

        On the fixed path this is the actual provisioned worker count; under autoscaling it is the
        reference size (each pool actually starts at its min and scales toward its max).
        """
        return self.cpu_node_count + self.gpu_node_count


def _accelerator_type(gpu_type: str) -> str:
    """Map the config's short ``gpu_type`` (``T4``/``L4``) to the Vertex accelerator enum (pure)."""
    try:
        return _ACCELERATOR_TYPES[gpu_type]
    except KeyError:
        raise ValueError(
            f"unsupported gpu_type '{gpu_type}'; supported: {sorted(_ACCELERATOR_TYPES)}"
        ) from None


def _check_gpu_machine(gpu_type: str, gpu_machine_type: str) -> None:
    """Fail if the gpu machine type doesn't match the accelerator's required family (pure).

    A T4 is an N1 add-on card; an L4 is only offered on G2 machines. Pairing them wrong is rejected
    at create by Vertex, so it's caught here at plan time with an actionable message.
    """
    prefix = _GPU_MACHINE_PREFIX.get(gpu_type)
    if prefix is not None and not gpu_machine_type.startswith(prefix):
        raise ValueError(
            f"gpu_type '{gpu_type}' requires a '{prefix}' machine type, "
            f"but ray_gpu_machine_type is '{gpu_machine_type}'"
        )


#: What every *ephemeral* Ray cluster's name starts with, and the only place a ``run_id`` is written
#: down on the compute side: `ray_reaper.classify_clusters` reads it back out to find the run that
#: owns a standing cluster, and will not consider deleting a cluster whose name lacks it.
EPHEMERAL_PREFIX = "sf-ray-"


def cluster_name(cfg: RunConfig, run_id: str) -> str:
    """The cluster name: the reuse target if set, else ``sf-ray-<run_id>`` (Vertex-legal, ≤ 63).

    Vertex cluster display names must be lowercase alnum + hyphens and start with a letter; the
    ``run_id`` is already a slug + hex digest, so the ``sf-ray-`` prefix keeps it legal. Clamped to
    63 chars with no trailing hyphen.

    Public because the name is *knowable before the cluster exists*, and one caller needs exactly
    that: `job_launch` builds a single-family Ray job's probe handle before submit, when nothing has
    created a cluster yet. Being derivable from the ``run_id`` is what makes a running Ray job
    reachable at all.
    """
    if cfg.compute.ray_cluster_name:
        return cfg.compute.ray_cluster_name
    return f"{EPHEMERAL_PREFIX}{run_id}"[:63].rstrip("-")


def run_id_prefix_from_cluster_name(name: str) -> str | None:
    """Read the ``run_id`` back out of an ephemeral cluster name, or ``None`` if it isn't one.

    The inverse of `cluster_name`, and deliberately named a *prefix* rather than a run id: the clamp
    to 63 characters means a run whose ``run_name`` is long enough loses the tail of its id here, so
    what comes back is only guaranteed to be the start of the real one. Callers must match it
    against known run ids by prefix, never assume equality — `ray_reaper.classify_clusters` does
    exactly that, and treats an ambiguous prefix as a reason to leave the cluster alone.
    """
    if not name.startswith(EPHEMERAL_PREFIX):
        return None
    return name[len(EPHEMERAL_PREFIX) :] or None


def _sizing_fraction(cfg: RunConfig) -> float:
    """The GPU fraction used to *size* the pool: the fixed float, or the nominal when ``auto``.

    Sizing happens offline at submit time (no cluster to calibrate against), so an ``auto`` fraction
    sizes with `_NOMINAL_AUTO_FRACTION`; the live calibration later refines the per-task
    request but not the (already-created) node count.
    """
    fraction = cfg.compute.gpu_fraction
    return float(fraction) if isinstance(fraction, float) else _NOMINAL_AUTO_FRACTION


def pool_families(models: list[str]) -> list[str]:
    """The distinct model families landing on one pool, in first-seen order (pure).

    A pool is not a family: everything that isn't ``deep_learning`` shares the CPU pool, so its
    worker has to hold a statistical cell and an ML cell alike. Order is first-seen so the merged
    label is deterministic and the digest it feeds stays stable.
    """
    from ...models import get_model

    families: list[str] = []
    for name in models:
        family = get_model(name).family
        if family not in families:
            families.append(family)
    return families


def _pool_min_nodes(cfg: RunConfig, *, gpu: bool) -> int:
    """The autoscaling floor for one Ray pool, honoring universal ``min_workers`` (pure)."""
    families_map: Mapping[Any, Any] = cfg.compute.families
    if gpu:
        dl_ov = families_map.get(_GPU_FAMILY)
        if dl_ov is not None and dl_ov.min_workers is not None:
            return dl_ov.min_workers
        if cfg.compute.min_workers is not None:
            return cfg.compute.min_workers
        return cfg.compute.ray_gpu_min_nodes
    for fam in ("statistical", "ml"):
        ov = families_map.get(fam)
        if ov is not None and ov.min_workers is not None:
            return ov.min_workers
    if cfg.compute.min_workers is not None:
        return cfg.compute.min_workers
    return cfg.compute.ray_cpu_min_nodes


def _pool_explicit_max_nodes(cfg: RunConfig, *, gpu: bool) -> int | None:
    """Explicit autoscaling ceiling pin for one Ray pool (``max_workers``/``workers``)."""
    families_map: Mapping[Any, Any] = cfg.compute.families
    if gpu:
        dl_ov = families_map.get(_GPU_FAMILY)
        if dl_ov is not None:
            if dl_ov.max_workers is not None:
                return dl_ov.max_workers
            if dl_ov.workers is not None:
                return dl_ov.workers
        if cfg.compute.max_workers is not None:
            return cfg.compute.max_workers
        return cfg.compute.ray_gpu_max_nodes
    for fam in ("statistical", "ml"):
        ov = cfg.compute.families.get(fam)
        if ov is not None:
            if ov.max_workers is not None:
                return ov.max_workers
            if ov.workers is not None:
                return ov.workers
    if cfg.compute.max_workers is not None:
        return cfg.compute.max_workers
    return cfg.compute.ray_cpu_max_nodes


def plan_pool(
    cfg: RunConfig,
    models: list[str],
    n_cells: int,
    *,
    gpu: bool,
    gpu_type: str | None = None,
    profile: ComputeProfile | None = None,
    gpu_fraction: float | None = None,
    max_units: int | None = None,
) -> RuntimeResourcePlan:
    """Size one Ray worker pool from the measured profile, or from the old constants (pure).

    The single place the Ray runtime turns a `ComputeProfile` into hardware. Takes the pool's
    `UnitShape` from `pool_unit_shape`, sizes one slot per family that lands on the pool,
    `merge_slots` them into the one slot a shared worker needs, and hands the result to
    `plan_fleet`.

    **``profile=None`` asks for nothing the measurement would have asked for**: a slot is one
    core, no memory request, and — on the GPU pool — `_sizing_fraction`. What that slot then packs
    onto a node is `resources.fleet`'s business, and its answer is the smallest of the three
    bounds. So the CPU pool lands on `resources.fleet.schedulable_cores`, one cell per node below
    the nameplate count the inline arithmetic used, because the reserved core is the one the raylet
    reports progress on. The GPU pool usually still binds on devices at the coarse submit-time
    fraction, and binds on cores once a calibrated fraction packs more slots per device than the
    node has cores to run them on.

    ``gpu_fraction`` overrides the sizing fraction with one that is better known — on the cluster
    `ray_engine` has already run `calibrate_gpu_fraction` against a real device, and
    that live number beats the submit-time nominal. It is only a *fallback* either way: a profile
    that measured the device footprint wins over both.

    ``max_units`` overrides the hard ceiling. `plan_cluster` leaves it unset on the first pass (it
    needs the ceiling-clamped count *before* it can resolve the autoscaling ceiling from it), while
    `ray_engine` passes the cluster's already-resolved ``[cpu|gpu]_max_nodes`` so that
    `tasks_for_ceiling` counts against the ceiling the pool can really reach.
    """
    unit = pool_unit_shape(cfg, gpu=gpu, gpu_type=gpu_type)
    ceiling = max_units if max_units is not None else _pool_ceiling(cfg, gpu=gpu)
    floor_nodes = _pool_min_nodes(cfg, gpu=gpu)

    families = pool_families(models) or [_GPU_FAMILY if gpu else "cpu"]
    slots = [
        resource_slot(
            profile,
            family,
            use_gpu=gpu,
            device_bytes=device_memory_bytes(gpu_type or cfg.compute.gpu_type) if gpu else None,
            static_gpu_fraction=(
                gpu_fraction if gpu_fraction is not None else _sizing_fraction(cfg)
            ),
            min_gpu_fraction=device_floor_fraction(schedulable_cores(unit), unit.accelerators),
            max_cores=unit.cores if unit.cores > 0 else None,
            max_memory_bytes=max_slot_memory_bytes(unit),
        )
        for family in families
    ]
    return plan_fleet(
        merge_slots(slots, family="+".join(families)),
        runtime="ray",
        n_cells=n_cells,
        unit=unit,
        target_cells_per_slot=cfg.compute.ray_target_cells_per_slot,
        min_units=floor_nodes,
        max_units=ceiling,
    )


def _pool_ceiling(cfg: RunConfig, *, gpu: bool) -> int:
    """The hard node ceiling for one pool: its explicit override, else the shared max (pure)."""
    explicit = _pool_explicit_max_nodes(cfg, gpu=gpu)
    return explicit or cfg.compute.ray_max_nodes


# Floor on a *derived* autoscaling ceiling. Even a run whose fan-out implies a single node gets
# room to burst to a second, so a small run isn't accidentally pinned to a fixed pool by an
# autoscaling spec of [1, 1]. Above this, the run's own size sets the ceiling.
_AUTOSCALE_MAX_FLOOR = 2


def _resolve_pool_max(
    explicit: int | None, derived_nodes: int, ceiling: int, min_nodes: int
) -> int:
    """The autoscaling ceiling for one pool — an explicit pin, else derived from the run (pure).

    * **``explicit`` set** — the operator pinned this pool's ceiling; honour it verbatim.
      ``ComputeConfig`` has already rejected a pin below the pool's floor, so no check here.
    * **unset** — derive from the run: the fan-out's own node count (already clamped to ``ceiling``
      inside `plan_pool`), floored at `_AUTOSCALE_MAX_FLOOR` and at ``min_nodes``.
    * **unused pool** (``derived_nodes == 0``) — the floors still apply, but the value is inert: a
      zero-node pool is omitted at create, so no ``AutoscalingSpec`` is built from it.

    This is the difference between an elastic pool that can actually absorb its run and one capped
    at a constant: before, an unset ceiling meant the shared ``ray_max_nodes`` (16) regardless of
    whether the run implied 2 nodes or 200.
    """
    if explicit is not None:
        return explicit
    return min(ceiling, max(_AUTOSCALE_MAX_FLOOR, min_nodes, derived_nodes))


def plan_cluster(
    cfg: RunConfig,
    models: list[str] | None = None,
    *,
    run_id: str,
    use_gpu: bool | None = None,
    gpu_type: str | None = None,
    profile: ComputeProfile | None = None,
) -> RayClusterPlan:
    """Size an autoscaling Vertex Ray cluster to this run's fan-out (pure).

    ``use_gpu``/``gpu_type`` override the flat ``compute`` defaults for one family's job (the DAG
    orchestrator passes the family's resolved hardware). They're kept **out of** ``cfg`` on purpose:
    the ``run_id`` is a digest of ``cfg`` and must stay identical across every family under one run,
    so a per-family GPU decision flows as an argument, not a config mutation. ``None`` falls back to
    ``compute.use_gpu`` / ``compute.gpu_type``.

    Deterministic function of the config — no GCP, no GPU. Splits the executed models into GPU
    (NeuralProphet, and only when this job has a GPU at all) and CPU pools, counts the cells each
    pool must run (``series × models``, using
    ``max_parallelism`` as the basis when ``series_limit`` is unbounded), and derives each pool's
    fixed-size-equivalent ``node_count`` from those cell counts (`plan_pool`), clamped
    into the pool's resolved ``[min, max]``. Folds are *not* a factor in the node count — a cell
    runs all its backtest folds internally in one `run_cell`, so folds add per-cell time, not
    more tasks.

    Per-pool autoscaling bounds are resolved here and carried on the plan: the floor comes from
    config (``ray_[cpu|gpu]_min_nodes``), and the **ceiling is derived from this run's own fan-out**
    — the pool's derived node count, floored at `_AUTOSCALE_MAX_FLOOR` and capped by the hard
    ceiling (the per-pool override, else the shared ``ray_max_nodes``). An explicitly pinned
    ``ray_[cpu|gpu]_max_nodes`` is honoured verbatim instead. So a run implying two nodes scales to
    two, not to a constant 16, while the hard ceiling still guards a runaway fan-out.
    When ``ray_autoscale`` (default) the
    launcher gives each pool an ``AutoscalingSpec(min, max)`` and it starts at ``min`` and scales to
    ``max`` with Ray's task demand; when False both pools are fixed at the derived ``node_count``.
    Either way the whole spec is a pure product of the config — a bigger ``series_limit`` implies
    more cells → a higher derived count (and, on the fixed path, more nodes); the plan is the whole
    sizing decision, logged and stamped to the run for audit.

    ``profile`` is an optional `ComputeProfile` from the driver-side measurement pre-pass
    (`profiling.source.resolve_profile`). When given, each pool's slot is sized from what the models
    actually cost — cores, host memory, and the GPU fraction — instead of from the constants this
    function used to inline; ``None`` reproduces those constants exactly, so an unprofiled run is
    byte-identical to one planned before any of this existed. It is an argument rather than a config
    field for the same reason ``use_gpu``/``gpu_type`` are: ``run_id`` digests ``cfg``, and a
    measurement taken at submit time must not move it.
    """
    # Per-family overrides fall back to the flat compute defaults (kept out of cfg to hold run_id).
    # Resolved *before* the split, because the split depends on it: without a GPU pool the
    # deep-learning models are CPU work and have to be sized into the CPU pool (see
    # `split_gpu_cpu_models`), not dropped between the two.
    families_map: Mapping[Any, Any] = cfg.compute.families
    dl_ov = families_map.get(_GPU_FAMILY)
    effective_use_gpu = cfg.compute.use_gpu if use_gpu is None else use_gpu
    effective_gpu_type = (
        gpu_type or (dl_ov.gpu_type if dl_ov and dl_ov.gpu_type else None) or cfg.compute.gpu_type
    )
    cpu_mt, _ = _resolve_ray_pool_machine_and_acc(cfg, gpu=False)
    gpu_mt, eff_acc_count = _resolve_ray_pool_machine_and_acc(
        cfg, gpu=True, gpu_type=effective_gpu_type
    )
    if effective_use_gpu:
        _check_gpu_machine(effective_gpu_type, gpu_mt)

    gpu_models, cpu_models = split_gpu_cpu_models(cfg, models, use_gpu=effective_use_gpu)

    n_series = cfg.data.series_limit
    basis = n_series if n_series is not None else cfg.compute.max_parallelism
    n_gpu_cells = basis * len(gpu_models)
    n_cpu_cells = basis * len(cpu_models)

    sizing_fraction = _sizing_fraction(cfg)

    # Hard ceiling per pool — the explicit per-pool override, else the shared ray_max_nodes. This
    # bounds the *derived* node count below; the autoscaling ceiling is resolved from that count
    # afterwards (`_resolve_pool_max`), so an unpinned pool scales to the size of the run rather
    # than to a constant.
    cpu_ceiling = _pool_ceiling(cfg, gpu=False)
    gpu_ceiling = _pool_ceiling(cfg, gpu=True)
    cpu_min = _pool_min_nodes(cfg, gpu=False)
    gpu_min = _pool_min_nodes(cfg, gpu=True)

    # Derived fixed-size-equivalent node counts, each capped by its pool max and (when the pool is
    # used) floored at its pool min so the fixed path and the autoscale reference size agree with
    # the bounds. A pool with zero cells stays at 0 nodes (omitted at create), never bumped to min.
    # `plan_pool` owns the arithmetic for both pools now: with ``profile=None`` it reproduces the
    # constants this function used inline, and with a profile it sizes the slot from measurement.
    # ``n_gpu_cells`` is passed unconditionally: the split above is already hardware-aware, so a
    # GPU-less job has no ``gpu_models`` and no GPU cells to zero out — and the cells it *does* have
    # are counted against the CPU pool rather than dropped.
    gpu_pool = plan_pool(
        cfg,
        gpu_models,
        n_gpu_cells,
        gpu=True,
        gpu_type=effective_gpu_type,
        profile=profile,
    )
    cpu_pool = plan_pool(cfg, cpu_models, n_cpu_cells, gpu=False, profile=profile)
    gpu_nodes = gpu_pool.derived_units
    cpu_nodes = cpu_pool.derived_units

    # The autoscaling ceilings, derived from those node counts unless a pool was explicitly pinned.
    cpu_max = _resolve_pool_max(
        _pool_explicit_max_nodes(cfg, gpu=False), cpu_nodes, cpu_ceiling, cpu_min
    )
    gpu_max = _resolve_pool_max(
        _pool_explicit_max_nodes(cfg, gpu=True), gpu_nodes, gpu_ceiling, gpu_min
    )

    # Re-plan each pool against the ceiling it can *actually* reach. The first pass had to use the
    # hard ceiling because the autoscaling one is derived from its answer; this pass makes the
    # stored plan's ``slots_at_ceiling`` — and therefore `tasks_for_ceiling` — describe the
    # real pool rather than the guardrail. The derived node count is unchanged by construction
    # (the resolved max is never below it), so the cluster spec above is unaffected.
    cpu_pool = plan_pool(
        cfg, cpu_models, n_cpu_cells, gpu=False, profile=profile, max_units=cpu_max
    )
    gpu_pool = plan_pool(
        cfg,
        gpu_models,
        n_gpu_cells,
        gpu=True,
        gpu_type=effective_gpu_type,
        profile=profile,
        max_units=gpu_max,
    )

    return RayClusterPlan(
        cluster_name=cluster_name(cfg, run_id),
        reuse=cfg.compute.ray_cluster_name is not None,
        head_machine_type=cfg.compute.ray_head_machine_type,
        cpu_machine_type=cpu_mt,
        cpu_node_count=cpu_nodes,
        gpu_machine_type=gpu_mt,
        gpu_node_count=gpu_nodes,
        accelerator_type=_accelerator_type(effective_gpu_type),
        accelerator_count=eff_acc_count,
        sizing_gpu_fraction=sizing_fraction,
        n_gpu_cells=n_gpu_cells,
        n_cpu_cells=n_cpu_cells,
        autoscale=cfg.compute.ray_autoscale,
        cpu_min_nodes=cpu_min,
        cpu_max_nodes=cpu_max,
        gpu_min_nodes=gpu_min,
        gpu_max_nodes=gpu_max,
        cpu_pool=cpu_pool,
        gpu_pool=gpu_pool,
    )


accelerator_type = _accelerator_type
check_gpu_machine = _check_gpu_machine
sizing_fraction = _sizing_fraction
pool_min_nodes = _pool_min_nodes
pool_explicit_max_nodes = _pool_explicit_max_nodes
pool_ceiling = _pool_ceiling
AUTOSCALE_MAX_FLOOR = _AUTOSCALE_MAX_FLOOR
resolve_pool_max = _resolve_pool_max
