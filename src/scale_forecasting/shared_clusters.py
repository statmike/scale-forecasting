"""One shared ephemeral cluster for a whole run, instead of one per family.

A run's Python families each resolve their own runtime and hardware, and each knows how to
provision what it needs. That independence is right at the *node* level and wrong at the *run*
level: two families that both resolve to an ephemeral cluster derive the **same** run-scoped
name — ``sf-ray-<run_id>`` or ``sf-cluster-<run_id>`` — so they collide on create, and the first
one to finish tears the cluster down out from under the others. This module is the run-level
answer: provision **one** cluster before the fan-out, hand every eligible family its
``(name, region)`` as a reuse target, and tear it down once when the block exits.

Two symmetric pairs, one per runtime — a pure predicate and the bracket that acts on it:

* ``shared_ray_inputs`` / ``shared_ray_cluster`` — Vertex Ray.
* ``shared_spark_inputs`` / ``shared_spark_cluster`` — ephemeral Dataproc clusters.

The **inputs** half is pure and offline: given the run's planned Python jobs it answers "does
sharing apply, and if so what does the cluster have to be big enough for" — the union of the
eligible families' models plus the GPU sizing. Fewer than two eligible families returns ``None``,
which keeps the proven self-provisioning path rather than inventing a shared one for a run that
cannot collide.

**The two runtimes answer "how many clusters" differently, and the difference is hardware, not
taste.** A Vertex Ray cluster carries separate CPU and GPU worker *pools*, so one cluster serves a
mixed run and the Ray pair collapses to a single "does anyone need a GPU" flag. A Dataproc cluster
has exactly one worker machine type, so the same collapse would put accelerators under every
family's work; the Dataproc pair therefore groups by ``compute.hardware`` and provisions one
right-sized cluster per kind. Ray yields one ``(name, region)``; Dataproc yields a dict keyed by
hardware.

That the predicate is *pure and separable* is what lets the Airflow surface reuse it. `airflow_emit`
calls the same two functions at DAG-emit time to decide whether to emit the ``create_ray_cluster`` /
``delete_ray_cluster`` (and Dataproc) task pair at all, and `airflow_tasks` calls them again inside
those tasks to size the cluster — so a Composer run brackets its fan-out with exactly the cluster
`main.run` would have provisioned locally. The context manager and the DAG-task pair are two
spellings of one decision, and the decision itself lives here once.

The **bracket** half is a context manager that yields the provisioned cluster(s) or ``None``. The
region is yielded, not assumed, because a capacity failover may have moved a cluster off the
deployment region and each family's job has to submit to where it actually landed. Teardown is
unconditional on the way out, so a family failure never leaks a cluster.

**Where a shared cluster's capacity ledger goes, and why it is not a job row.** A per-family walk
publishes ``AWAITING_CAPACITY`` onto that family's ``run_jobs`` row (`job_launch`). A shared cluster
is provisioned *before* the fan-out, so no job row exists yet to carry it — and the wait is not one
family's anyway, it is the whole run's. So it goes on the run header instead, merged under
``job_telemetry.$.capacity.<service>`` (`shared_capacity_path`), with the header left at RUNNING:
the run genuinely is running, it is provisioning. A merge and not a whole-column write because a
run's header telemetry is written by several jobs and the last writer must not erase the rest.

Public surface: ``shared_ray_inputs``, ``shared_ray_cluster``, ``shared_spark_inputs``,
``shared_spark_cluster``, ``provision_spark_clusters``, ``teardown_spark_clusters``,
``shared_capacity_path``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from threading import Lock
from typing import TYPE_CHECKING

from .capacity import publishing_to
from .errors import ConfigError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from .capacity import CapacityLedger
    from .config import RunConfig
    from .dag import FamilyJob, RunDag
    from .settings import Settings


def shared_capacity_path(service: str, suffix: str | None = None) -> str:
    """Where one shared cluster's attempt ledger is filed on the run header (pure).

    ``capacity.<service>``, or ``capacity.<service>_<suffix>`` when a run provisions more than one
    cluster of a service and they would otherwise overwrite each other — the same "only distinguish
    when there is something to distinguish" rule the cluster *names* follow in
    `shared_spark_cluster` (a one-group run keeps the plain key). Keyed by service rather than
    dumped at ``$.capacity`` whole so a mixed run's Ray walk and Dataproc walk both survive.
    """
    return f"capacity.{service}_{suffix}" if suffix else f"capacity.{service}"


def _header_capacity_publisher(
    run_id: str, path: str, settings: Settings
) -> Callable[[CapacityLedger], None]:
    """A callback that merges a shared cluster's live attempt ledger into the run header.

    The run-scoped counterpart to `job_launch._capacity_publisher`. Same purpose — a run stuck
    hopping regions for twenty minutes should say so while it is happening — and the same
    best-effort contract, since `capacity._publish` swallows whatever this raises rather than
    sinking a walk that might still find room. It writes no ``status``: the header's RUNNING is
    already true and the per-family ``AWAITING_CAPACITY`` has no header-tier equivalent.
    """
    from .registry.header import merge_header_telemetry

    def publish(ledger: CapacityLedger) -> None:
        merge_header_telemetry(run_id, {path: ledger.to_json()}, settings=settings)

    return publish


def shared_ray_inputs(python_jobs: list[FamilyJob]) -> tuple[list[str], bool, str | None] | None:
    """The union sizing inputs for a run's ephemeral Ray families, or ``None`` if fewer than two.

    Sharing one cluster only matters when **more than one** family resolves to Ray — that's the case
    that would otherwise collide on the run-derived ``sf-ray-<run_id>`` name (and waste a second
    cluster). Returns the union of those families' models, whether **any** needs a GPU pool, and the
    GPU type to size it (the first GPU family's) — the inputs to one shared cluster. A single Ray
    family (or none) returns ``None`` and keeps the proven self-provisioning path.
    """
    ray_jobs = [
        j
        for j in python_jobs
        if j.runtime == "ray" and (j.compute is None or j.compute.ray_mode != "gke")
    ]
    if len(ray_jobs) < 2:
        return None
    models: list[str] = []
    any_gpu = False
    gpu_type: str | None = None
    for j in ray_jobs:
        if j.compute is None:
            raise ConfigError(
                f"FamilyJob {j.family!r} missing resolved compute specification"
            )  # a Python family always resolves compute
        models.extend(j.models)
        if j.compute.hardware == "gpu":
            any_gpu = True
            gpu_type = gpu_type or j.compute.gpu_type
    return models, any_gpu, gpu_type


@contextmanager
def shared_ray_cluster(
    cfg: RunConfig, run_dag: RunDag, run_id: str, settings: Settings
) -> Iterator[tuple[str, str] | None]:
    """Provision one shared ephemeral Ray cluster when a run has several ephemeral Ray families.

    Yields ``(cluster_name, cluster_region)`` to thread into each Ray family's job as a reuse target
    (so each submits its own failure-isolated Ray job to the one cluster), or ``None`` when sharing
    doesn't apply — a single Ray family, no Ray family, or a config already reusing a standing
    cluster (``compute.ray_cluster_name`` set: every family targets it, no orchestrator create). The
    cluster is torn down once in a ``finally`` so a family failure never leaks it.
    """
    inputs = None
    if cfg.compute.ray_cluster_name is None:
        inputs = shared_ray_inputs(run_dag.python_jobs)
    if inputs is None:
        yield None
        return
    from . import ray_cluster
    from .ray_reaper import sweep_on_launch

    models, any_gpu, gpu_type = inputs
    # The publisher is installed around the *create* only, not the yield: once the fan-out starts,
    # each family installs its own and publishes to its own row.
    with publishing_to(_header_capacity_publisher(run_id, shared_capacity_path("ray"), settings)):
        name, region = ray_cluster.provision_shared_cluster(
            cfg,
            models=models,
            run_id=run_id,
            use_gpu=any_gpu,
            gpu_type=gpu_type,
            settings=settings,
            on_before_create=sweep_on_launch,
        )
    try:
        yield (name, region)
    finally:
        ray_cluster.teardown_shared_cluster(name, region, settings)


def shared_spark_inputs(
    python_jobs: list[FamilyJob],
) -> dict[str, tuple[list[str], str | None]] | None:
    """The per-hardware sizing inputs for a run's ephemeral Dataproc cluster families, or ``None``
    if fewer than two.

    Sharing only matters when **more than one** family resolves to an ephemeral Spark cluster
    (``spark_mode="cluster"`` with no standing ``spark_cluster_name``) — the case that would
    otherwise have each family both create *and* tear down the shared run-derived
    ``sf-cluster-<run_id>`` name, so a family finishing first deletes the cluster out from under the
    others. Fewer than two (or none) returns ``None`` and keeps the proven per-family lifecycle.

    **The grouping is by hardware, and that is the whole point of the return shape.** A Dataproc
    cluster has exactly one worker machine type, so it is a CPU cluster or a GPU cluster and cannot
    be both. Collapsing the run's families to a single "does anyone need a GPU" flag — which this
    used to do — buys an accelerator for *every* worker, so a run pairing three statistical families
    with one deep-learning family pays for cards to fit Theta models. Grouping instead yields one
    right-sized cluster per hardware kind: ``{"cpu": (models, None), "gpu": (models, "T4")}``, keyed
    by ``compute.hardware``, each value the union of that group's models and its GPU type (the first
    in the group). Ordered CPU-then-GPU so the provisioning order is deterministic.

    The models in a group are only *that group's*: a run whose Ray or BigQuery-native families dwarf
    its Spark ones must not buy workers for work that never lands here, and by the same argument a
    CPU cluster must not be sized for the GPU families' fan-out.

    Contrast `shared_ray_inputs`, which deliberately keeps the single-flag shape: a Vertex Ray
    cluster carries separate CPU and GPU worker *pools*, so one cluster genuinely serves both and
    splitting it would buy a second head node for nothing.
    """
    cluster_jobs = [
        j
        for j in python_jobs
        if j.runtime == "spark"
        and j.compute is not None
        and j.compute.spark_mode == "cluster"
        and j.compute.spark_cluster_name is None
    ]
    if len(cluster_jobs) < 2:
        return None
    models: dict[str, list[str]] = {}
    gpu_types: dict[str, str | None] = {}
    for j in cluster_jobs:
        if j.compute is None:
            raise ConfigError(
                f"FamilyJob {j.family!r} missing resolved compute specification"
            )  # a Python family always resolves compute
        hardware = j.compute.hardware
        models.setdefault(hardware, []).extend(j.models)
        if gpu_types.get(hardware) is None:
            gpu_types[hardware] = j.compute.gpu_type
    # Fixed order, not insertion order: the provisioning sequence (and the names it derives) should
    # not depend on which family the DAG happened to list first.
    return {hw: (models[hw], gpu_types[hw]) for hw in ("cpu", "gpu") if hw in models}


@contextmanager
def shared_spark_cluster(
    cfg: RunConfig, run_dag: RunDag, run_id: str, settings: Settings
) -> Iterator[dict[str, tuple[str, str]] | None]:
    """Provision one shared ephemeral Dataproc cluster **per hardware kind** when a run has several
    ephemeral cluster families.

    Yields ``{hardware: (cluster_name, cluster_region)}`` — the reuse target each cluster family
    looks itself up in by its own ``compute.hardware``, so each submits its own failure-isolated job
    to a cluster sized for its work and skips the per-family create/delete that would otherwise race
    (a family finishing first would tear down the shared cluster out from under the others). Yields
    ``None`` when sharing doesn't apply — fewer than two cluster families.

    One cluster per hardware kind rather than one per run, because a Dataproc cluster has exactly
    one worker machine type: see `shared_spark_inputs`. In the common single-hardware run this is
    still exactly one cluster, and it keeps the unsuffixed ``sf-cluster-<run_id>`` name — the suffix
    is only added when there is genuinely more than one, so the familiar case is byte-identical to
    what it was.

    The region is per-cluster, not per-run, because a capacity failover may have moved *one* of them
    off the deployment region while the other landed at home; each family's job must submit to where
    its own cluster actually is.

    **The clusters are created at the same time, not one after the other, and that is a
    correctness fix rather than a speed one.** A Dataproc cluster's idle timer starts when the
    cluster exists, not when it first gets work: a cluster that has never run a job is idle from
    the moment it comes up. Provisioning in a loop therefore left the first cluster idling for the
    whole of the second create, and a GPU create that takes longer than the idle TTL — a driver
    build on a cache miss can take the better part of an hour — got the CPU cluster reclaimed
    underneath the run before the fan-out ever started. Creating them together bounds the first
    cluster's idle window to the *difference* between the two creates instead of the whole of the
    second one. It also shortens the run, but that is the smaller half of the reason.

    Every created cluster is torn down on any exit path — that is the whole guarantee this module
    exists to make, and splitting into several clusters multiplies what there is to leak. The
    create itself cleans up after a failed fan-out (`provision_spark_clusters`), so this bracket
    only has to cover the *body*. The Dataproc analog of `shared_ray_cluster`.
    """
    inputs = shared_spark_inputs(run_dag.python_jobs)
    if inputs is None:
        yield None
        return
    clusters = provision_spark_clusters(cfg, inputs, run_id=run_id, settings=settings)
    try:
        yield clusters
    finally:
        teardown_spark_clusters(clusters, settings)


def provision_spark_clusters(
    cfg: RunConfig,
    inputs: dict[str, tuple[list[str], str | None]],
    *,
    run_id: str,
    settings: Settings,
) -> dict[str, tuple[str, str]]:
    """Create one ephemeral Dataproc cluster per hardware kind, **all at the same time**, and
    return ``{hardware: (name, region)}``.

    The create half of `shared_spark_cluster`, factored out because the Airflow surface needs the
    same thing without the bracket: `airflow_tasks.create_spark_cluster` hands its result to a
    downstream delete task instead of a ``finally``. One function so the two surfaces cannot drift.

    **Creating them together is a correctness fix, not a speed one.** A Dataproc cluster's idle
    timer starts when the cluster exists, not when it first gets work — a cluster that has never
    run a job is idle from the moment it comes up. Creating them in a loop therefore left the first
    cluster idling for the whole of the second create, and live, a GPU create that ran long (a
    driver build on a cache miss can take the better part of an hour) got the CPU cluster reclaimed
    at its idle TTL before the fan-out had started. Side by side, the first cluster's idle window
    shrinks to the *difference* between the two creates rather than the whole of the second one.
    The run also finishes sooner, but that is the smaller half of the reason.

    **A failed fan-out leaves nothing behind.** If one create raises, this waits for its siblings
    to finish first and then tears down every cluster that did come up, including one that landed
    *after* the failure — the case a sequential version could not have, and the one that leaks
    quietly. The original failure is what propagates.
    """
    from .dataproc_cluster import provision_shared_cluster

    # Only distinguish names when there is something to distinguish. A one-group run keeps the name
    # every existing log line, doc, and live-proven run already shows.
    suffixed = len(inputs) > 1
    landed: dict[str, tuple[str, str]] = {}
    landed_lock = Lock()

    def provision(hardware: str) -> None:
        models, gpu_type = inputs[hardware]
        path = shared_capacity_path("dataproc_cluster", hardware if suffixed else None)
        # The capacity publisher is a context variable, so the thread doing the work installs its
        # own: a value set on the calling thread does not follow a worker into the pool.
        with publishing_to(_header_capacity_publisher(run_id, path, settings)):
            name, region = provision_shared_cluster(
                cfg,
                run_id=run_id,
                use_gpu=hardware == "gpu",
                gpu_type=gpu_type,
                settings=settings,
                models=models,
                name_suffix=hardware if suffixed else None,
            )
        with landed_lock:
            landed[hardware] = (name, region)

    try:
        with ThreadPoolExecutor(max_workers=len(inputs), thread_name_prefix="sf-cluster") as pool:
            futures = [pool.submit(provision, hardware) for hardware in inputs]
            # Leaving the pool's block joins every worker, so a thread still creating when its
            # sibling raised has recorded its cluster before the cleanup below reads the dict.
            for future in futures:
                future.result()
    except BaseException:
        teardown_spark_clusters(landed, settings)
        raise
    # Rebuilt in `inputs` order — CPU then GPU — so what a family looks itself up in does not
    # depend on which create happened to finish first.
    return {hardware: landed[hardware] for hardware in inputs}


def teardown_spark_clusters(clusters: dict[str, tuple[str, str]], settings: Settings) -> None:
    """Delete every cluster in ``{hardware: (name, region)}``, attempting all of them.

    Every entry is tried even if one delete raises, and an error surfaces only once the rest have
    been attempted: bailing on the first failure would leak the cluster behind it, which is exactly
    the outcome this module exists to prevent. A no-op on an empty mapping.
    """
    from .dataproc_cluster import teardown_shared_cluster

    # An ExitStack rather than a loop-with-try: it already attempts every callback and chains the
    # errors, so the "first failure must not strand the rest" rule is structural here.
    with ExitStack() as unwind:
        for name, region in clusters.values():
            unwind.callback(teardown_shared_cluster, name, region, settings)
