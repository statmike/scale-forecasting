"""Run one DAG node as a registered job — the five-step recipe every node follows.

A run's execution DAG (`dag.plan_dag`) resolves to nodes: one per Python family
(statistical / ml / deep_learning), one for the BigQuery-native family, and the ensemble. This
module runs a node. It is deliberately *not* the thing that decides which nodes exist, what order
they go in, or when the run is finished — that is `main.run` locally and the emitted Airflow DAG
under Composer. **Both drivers call these same three functions**, which is what makes
"same code local ↔ Composer" true at the node level rather than merely claimed.

Every node, whatever it dispatches to, follows the same five steps:

1. **Resolve the attempt** — `registry.jobs.next_job_attempt`, bumped by ``force``.
2. **Derive the identity** — the deterministic ``job_key`` (`registry.ids.make_job_key`) mapped to
   the runtime's platform-legal id (``_system_job_id``), so the platform's own job and the
   ``run_jobs`` row share one identity and a trace never has to reverse a lossy mapping.
3. **Build the ENTRY probe handle** — the coordinates a probe reads *while the job is running*,
   asserting only what is truly known before submit (a Dataproc cluster job's id is server-assigned,
   so its ``native_id`` stays empty rather than emitting a false NOT_FOUND).
4. **Open the lifecycle** — `registry.lifecycle.run_job` writes the row RUNNING and finalizes its
   terminal status + wall-clock, whatever happens inside.
5. **Dispatch**, in contributor mode (``manage_header=False``) — the run's driver owns the single
   shared header, so no two writers ever touch it.

The three differ only in step 5 and in whether step 3 has a post-submit correction:
``launch_family_job`` hands off to the family's `RuntimeSubmitter` on a worker thread and stamps
the real id back once the platform assigns one; ``launch_native_job`` runs the BigQuery engine
inline on the driver; ``launch_ensemble_job`` runs the blend inline on the driver. The BigQuery
pair need no stamp-back — their coordinates are fully known up front.

``submit_retry`` is the fourth entry point and runs no fifth recipe: it takes a *narrowed* DAG
(`dag.narrow_to_models`) and walks it through the same two family launchers with ``force=True``, so
a repair is attempt N+1 of the jobs that already exist rather than a second way of running them.

Public surface: ``launch_family_job``, ``launch_native_job``, ``launch_ensemble_job``,
``submit_retry``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .capacity import AWAITING_CAPACITY, CAPACITY_EXHAUSTED, CapacityExhausted, publishing_to
from .errors import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable

    from .capacity import CapacityLedger
    from .config import ResolvedFamilyCompute, RunConfig
    from .dag import FamilyJob, RunDag
    from .engines.bigquery_engine import BqOutcome
    from .probes.vocabulary import ProbeHandle
    from .settings import Settings

_log = get_logger(__name__)


def _system_job_id(job_key: str, runtime: str) -> str:
    """Map a family's canonical ``job_key`` to its runtime's platform-legal job id (pure).

    Each platform stamps the ``job_key`` as its *own* job id so the platform job and the
    ``run_jobs`` row share an identity, but platforms differ on the legal charset/length — so the
    key is mapped to a legal form per runtime (`registry.ids`): a Dataproc batch/job id for
    ``spark``, a Ray ``submission_id`` for ``ray``, a Vertex ``CustomJob.display_name`` for
    ``vertex``, and a BigQuery parent job id for ``bigquery``. The canonical key stays in
    ``run_jobs.job_id`` (this mapped id lands in ``system_job_id``), so a trace never reverses a
    lossy mapping.
    """
    from .registry.ids import (
        bigquery_job_id,
        dataproc_job_id,
        gce_instance_id,
        gke_job_id,
        ray_submission_id,
        vertex_automl_job_id,
        vertex_job_id,
    )

    if runtime == "spark":
        return dataproc_job_id(job_key)
    if runtime == "ray":
        return ray_submission_id(job_key)
    if runtime == "vertex":
        return vertex_job_id(job_key)
    if runtime == "vertex_automl":
        return vertex_automl_job_id(job_key)
    if runtime == "gce":
        return gce_instance_id(job_key)
    if runtime == "gke":
        return gke_job_id(job_key)
    return bigquery_job_id(job_key)


def _capacity_publisher(
    job_id: str, probe_handle: dict[str, Any], settings: Settings
) -> Callable[[CapacityLedger], None]:
    """A callback that writes a walk's live attempt ledger onto this family's ``run_jobs`` row.

    Installed by `launch_family_job` for the duration of one launch (`capacity.publishing_to`) and
    called by `capacity.walk` after every attempt, so a family stuck hopping regions reads as
    ``AWAITING_CAPACITY`` *while it is happening* rather than only in the post-mortem. That is the
    whole point of the state: a run whose deep-learning family has spent twenty minutes failing to
    find a T4 previously looked exactly like one that was computing.

    Two details are load-bearing. The telemetry is written as a **merge**, so the ledger accretes
    onto the row rather than replacing whatever else is on it; the entry probe handle is re-sent
    alongside it anyway, cheaply, so a row written by an older code path still comes out of a long
    wait probe-able. And the write is guarded against `lifecycle._STICKY_STATUSES`: an operator who
    cancels a family mid-walk must not have the next attempt write ``AWAITING_CAPACITY`` back over
    their ``CANCELLED``.

    `capacity._publish` swallows anything this raises — a failed telemetry write must not sink a
    walk that might still find room.
    """
    from .registry.jobs import update_job
    from .registry.lifecycle import STICKY_STATUSES as _STICKY_STATUSES

    def publish(ledger: CapacityLedger) -> None:
        update_job(
            job_id,
            settings=settings,
            status=AWAITING_CAPACITY,
            merge_telemetry={"probe_handle": probe_handle, "capacity": ledger.to_json()},
            unless_status_in=_STICKY_STATUSES,
        )

    return publish


def _platform_phases(handle: ProbeHandle, settings: Settings) -> dict[str, float | None] | None:
    """The finished job's provision / execute split, read through its runtime probe.

    One ``get_probe(handle.runtime).check(handle)`` after the submitter returns — the job is
    terminal by then, so the probe's telemetry carries the platform's own three timestamps
    (`batch_telemetry.platform_phases`: a Dataproc batch's ``RUNNING`` transition, a Vertex
    ``CustomJob``'s ``start_time``). Only the phase keys are kept; the rest of the Spark probe's
    overlay already lands on the header via `batch_telemetry._stamp_job_telemetry`. ``None`` when
    the probe degraded or the runtime reports no timings (Ray, GCE, GKE today), so nothing is
    filed rather than a block of nulls. Advisory like the probe underneath it: never raises.
    """
    from .batch_telemetry import PLATFORM_PHASE_KEYS
    from .probes.runtimes import get_probe

    try:
        telemetry = get_probe(handle.runtime).check(handle, settings=settings).telemetry or {}
    except Exception as _exc:  # noqa: BLE001 - a timing overlay must never fail a job that already ran
        _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
        return None
    phases = {k: telemetry.get(k) for k in PLATFORM_PHASE_KEYS}
    return phases if any(v is not None for v in phases.values()) else None


def _entry_handle(
    cfg: RunConfig,
    run_id: str,
    compute: ResolvedFamilyCompute,
    system_job_id: str,
    settings: Settings,
    *,
    ray_cluster_name: str | None = None,
    ray_cluster_region: str | None = None,
    shared_spark_region: str | None = None,
) -> ProbeHandle:
    """The ENTRY probe handle for one family's job — the coordinates known *before* submit.

    This is the handle a probe reads while the job is running, so it asserts only what is truly
    known at launch time. Every runtime can fill it, because every runtime names its own job:
    Serverless passes ``batch_id``, Ray passes ``submission_id``, Vertex passes ``display_name``
    (stamped back to the server-assigned ``projects/.../customJobs/...`` name once created),
    and the cluster path passes ``JobReference.job_id`` (`cluster_submit.build_job`). The one
    coordinate still *predicted* rather than known is the region of an ephemeral create, which a
    capacity hop can move — the stamp-back refresh in `launch_family_job` corrects it at the end,
    and in the meantime a probe that misses degrades to registry-only.

    A free function rather than inline code because it is called twice per launch now: once for the
    row that gets written, and once per candidate attempt by `_attempt_free_of_taken_ids`, which
    needs a handle for an id it has not committed to yet.
    """
    from .probes.vocabulary import ProbeHandle

    if compute.runtime == "vertex":
        return ProbeHandle(
            "vertex",
            native_id=system_job_id,
            region=settings.region,
        )
    if compute.runtime == "vertex_automl":
        return ProbeHandle(
            "vertex_automl",
            native_id=system_job_id,
            region=settings.region,
        )
    if compute.runtime == "gce":
        return ProbeHandle(
            "gce",
            native_id=system_job_id,
            region=settings.region,
        )
    if compute.runtime == "gke" or (compute.runtime == "ray" and compute.ray_mode == "gke"):
        from .registry.ids import gke_job_id

        return ProbeHandle(
            "gke",
            native_id=gke_job_id(system_job_id),
            region=settings.region,
        )
    if compute.runtime == "ray":
        from .engines.ray_io import cluster_name as ray_cluster_name_for
        from .ray_cluster import cluster_resource_path

        # A shared cluster hands us its name and landed region; a *single*-family Ray run has no
        # shared cluster, and `submit_ray` creates one only once we call it — so the name is derived
        # here from the same pure rule the submitter will use. It has to be: `launch` blocks until
        # the job finishes, so the stamp-back lands only at the very end, and a handle without a
        # resource_name leaves the probe and the cancel with nothing to reach for during the whole
        # window they exist to serve.
        resource_name = cluster_resource_path(
            settings,
            ray_cluster_name or ray_cluster_name_for(cfg, run_id),
            ray_cluster_region,
        )
        return ProbeHandle(
            "ray",
            native_id=system_job_id,
            region=ray_cluster_region or settings.region,
            resource_name=resource_name,
        )
    if compute.spark_mode == "cluster":
        # Naming our own cluster job is what makes this branch addressable during the provisioning
        # window — the window a killed launcher leaves a row behind in. While it wrote "" instead,
        # `SparkProbe._check_cluster` returned a permanent UNKNOWN and no repair verb would touch
        # the header.
        return ProbeHandle(
            "spark",
            native_id=system_job_id,
            region=shared_spark_region or settings.region,
            spark_mode="cluster",
        )
    return ProbeHandle(
        "spark",
        native_id=system_job_id,
        region=settings.region,
        spark_mode="serverless",
    )


# How many ids the force-path walk will step over before it gives up and lets the submit speak.
# Twenty is not a tuning knob so much as a runaway guard: each step is a live platform read, and a
# run whose last twenty attempts all exist on the platform has a problem no amount of further
# walking will fix.
_MAX_ID_WALK = 20


def _attempt_free_of_taken_ids(
    attempt: int,
    cfg: RunConfig,
    job: FamilyJob,
    run_id: str,
    settings: Settings,
    **handle_kwargs: Any,
) -> int:
    """Walk ``attempt`` forward past any job id the platform already holds (force path only).

    **The gap this closes.** The attempt counter is derived from the registry
    (`registry.jobs.next_job_attempt` → ``MAX(attempt)`` over ``run_jobs``), while job-id uniqueness
    is enforced by the *platform*. Those two agree only as long as every job that ever reached a
    platform also wrote a registry row — and the emitted-command path does not go through this
    launcher at all (`launch_plan.stage_run` hands a runnable command to a shell or to Airflow).
    So a job can exist on the platform with no row here, the next ``--force`` re-issues that same
    id, and the submit comes back ``ALREADY_EXISTS``. Observed live 2026-09-22; see
    ``docs/validation.md`` and `errors.JobIdTaken`.

    **Why only on force.** Without ``--force`` the attempt is 1 for a run_id that has never been
    launched, and a collision there means the *run* is a duplicate — which `main.run`'s existence
    check already catches, and which walking would paper over rather than report. Force is the verb
    that means "I know this ran before, give me the next one", so force is where "next" should mean
    next on the platform too.

    **Why NOT_FOUND is the only answer that stops the walk.** A probe is advisory and never raises;
    anything it cannot determine comes back ``NATIVE_UNKNOWN``. Treating UNKNOWN as "taken" would
    let one flaky read push a run's attempt number up forever, so an UNKNOWN degrades: log it and
    return the attempt as stamped, exactly the way every other probe consumer in this codebase
    handles a probe that misses. The submit is still there to refuse a genuine clash, and it now
    refuses with `errors.JobIdTaken` rather than a raw 409.
    """
    from .probes.runtimes import get_probe
    from .probes.vocabulary import NATIVE_NOT_FOUND, NATIVE_UNKNOWN
    from .registry.ids import make_job_key

    compute = job.compute
    if not (compute is not None):
        raise RuntimeError("Invariant failed: compute is not None")
    probe_runtime = (
        "gke" if compute.runtime == "ray" and compute.ray_mode == "gke" else compute.runtime
    )
    probe = get_probe(probe_runtime)
    for _ in range(_MAX_ID_WALK):
        candidate = _system_job_id(make_job_key(run_id, job.family, attempt), compute.runtime)
        handle = _entry_handle(cfg, run_id, compute, candidate, settings, **handle_kwargs)
        result = probe.check(handle, settings=settings)
        if result.native_state == NATIVE_NOT_FOUND:
            return attempt
        if result.native_state == NATIVE_UNKNOWN:
            _log.warning(
                "force: could not confirm whether %s is free (%s); using attempt %d as stamped",
                candidate,
                result.detail or "probe degraded",
                attempt,
            )
            return attempt
        _log.warning(
            "force: %s already exists on %s (state %s); trying attempt %d",
            candidate,
            compute.runtime,
            result.native_state,
            attempt + 1,
        )
        attempt += 1
    _log.warning(
        "force: gave up walking past taken job ids after %d attempts; submitting attempt %d",
        _MAX_ID_WALK,
        attempt,
    )
    return attempt


def launch_family_job(
    cfg: RunConfig,
    job: FamilyJob,
    run_id: str,
    settings: Settings,
    spark: object | None = None,
    *,
    force: bool = False,
    max_executors: int | None = None,
    ray_cluster: tuple[str, str] | None = None,
    spark_cluster: dict[str, tuple[str, str]] | None = None,
) -> str | None:
    """Run one Python family's job on its resolved runtime, wrapped in its ``run_jobs`` row.

    Called on a worker thread — one per Python family (statistical / ml / deep_learning), so the
    families run in parallel under one shared header. Resolves this family's attempt
    (`registry.jobs.next_job_attempt`, bumped by ``--force``), opens the per-job lifecycle
    (`registry.lifecycle.run_job`, which writes the row RUNNING and finalizes its terminal status +
    wall-clock), then dispatches to the `RuntimeSubmitter` for the family's **resolved** runtime
    (`get_submitter` on ``job.compute.runtime`` — Spark *xor* Ray, chosen per family, not per run)
    with ``manage_header=False`` (this orchestrator owns the single shared header). The submitter
    blocks until terminal, so the caller joins one future per family.

    ``spark`` is an optional injected `SparkSession`, passed through to the submitter: the Spark
    submitter, given one, runs **in-process against that session** (the injectable-session seam)
    instead of submitting a remote batch; other runtimes ignore it. ``max_executors`` caps the
    remote Spark batch's dynamic-allocation ceiling (ignored by the in-process and Ray paths). Kept
    a plain module function (not a lambda) so a worker thread's traceback names it, and the
    submitter's imports stay lazy (Ray/Spark extras load only for the chosen path).

    The family's deterministic ``job_key`` (`registry.ids.make_job_key`) is mapped to its runtime's
    platform-legal id (`_system_job_id`) and threaded both onto the ``run_jobs`` row and into the
    submitter — so several families under one shared ``run_id`` submit distinct, traceable platform
    jobs (a Dataproc ``batch_id`` / Ray ``submission_id``) instead of colliding on a run-derived id.
    A Dataproc *cluster* job id is server-assigned rather than accepted from us, so when the
    submitter returns the real id it is stamped back onto the row (`JobFinalizer`) for the trace.

    ``ray_cluster``, when set, is the run's shared ephemeral Ray cluster ``(name, region)``
    (`shared_clusters.shared_ray_cluster`): a Ray family reuses it instead of self-provisioning;
    every other runtime ignores it. ``spark_cluster``, when set, is the run's shared ephemeral
    Dataproc cluster(s) keyed by hardware — ``{"cpu": (name, region), ...}``
    (`shared_clusters.shared_spark_cluster`): an ephemeral cluster family looks itself up by its own
    ``compute.hardware`` and reuses that cluster (submitting to *its* region — a capacity failover
    may have moved one cluster off the deployment region while the other landed at home — with no
    per-family create/delete). Keyed rather than a single pair because a Dataproc cluster has one
    worker machine type, so a mixed run gets one cluster per hardware kind. A family naming its own
    standing cluster keeps that, and every other runtime/mode ignores the dict.

    Returns the family's terminal status — ``COMPLETED`` / ``PARTIAL`` / ``FAILED``, read from the
    cells it wrote (`job_outcome.audit_cells`), or ``None`` when that read was unavailable. The
    caller rolls these into the run header's status, which is why they come back rather than only
    landing on the row: a family that produced nothing has to be able to fail a run it is part of.
    """
    from .device_audit import audit_device_use
    from .job_outcome import audit_cells, launch_window_start
    from .registry.ids import make_job_key
    from .registry.jobs import next_job_attempt
    from .registry.lifecycle import run_job
    from .submitters import get_submitter

    compute = job.compute
    if not (compute is not None):
        raise RuntimeError("Invariant failed: compute is not None")
    attempt, _ = next_job_attempt(run_id, job.family, force=force, settings=settings)
    # A shared Ray cluster (provisioned by the orchestrator for a multi-Ray-family run) is targeted
    # only by Ray families; every other runtime ignores it.
    ray_cluster_name = ray_cluster[0] if ray_cluster and compute.runtime == "ray" else None
    ray_cluster_region = ray_cluster[1] if ray_cluster and compute.runtime == "ray" else None
    # The shared Dataproc cluster is targeted only by ephemeral Spark cluster families (spark_mode
    # cluster, no standing cluster of their own) as a reuse target; a family naming its own standing
    # cluster keeps it, and serverless/Ray families ignore it. The lookup is by this family's own
    # hardware, because a run's cluster families split across one cluster per hardware kind — and a
    # miss means self-provision, which is correct rather than fatal: the orchestrator only builds
    # clusters for the hardware its planned families asked for.
    is_shared_spark_family = (
        spark_cluster is not None
        and compute.runtime == "spark"
        and compute.spark_mode == "cluster"
        and compute.spark_cluster_name is None
    )
    shared_spark = (
        spark_cluster.get(compute.hardware) if is_shared_spark_family and spark_cluster else None
    )
    shared_spark_name = shared_spark[0] if shared_spark else None
    shared_spark_region = shared_spark[1] if shared_spark else None
    handle_kwargs: dict[str, Any] = {
        "ray_cluster_name": ray_cluster_name,
        "ray_cluster_region": ray_cluster_region,
        "shared_spark_region": shared_spark_region,
    }
    # Ask the platform before stamping, but only when ``--force`` said "next attempt". The registry
    # is not the authority on which ids are taken — see `_attempt_free_of_taken_ids` for the gap and
    # for why an inconclusive probe declines to walk rather than guessing.
    if force:
        attempt = _attempt_free_of_taken_ids(attempt, cfg, job, run_id, settings, **handle_kwargs)
    system_job_id = _system_job_id(make_job_key(run_id, job.family, attempt), compute.runtime)
    entry_handle = _entry_handle(cfg, run_id, compute, system_job_id, settings, **handle_kwargs)
    entry_blob = entry_handle.to_blob()
    job_id = make_job_key(run_id, job.family, attempt)
    # Taken before the row is even written, so the two audits below count this attempt's cells and
    # not an earlier attempt's. `forecast_metadata` is append-only and carries no attempt column.
    since = launch_window_start()
    # The publisher is installed *around* the dispatch, not passed into it: the capacity walk runs
    # several frames down inside the submitter, and this is the only frame that knows which row it
    # belongs to. See `capacity.publishing_to` for why it is ambient rather than a parameter.
    with (
        run_job(
            run_id,
            job.family,
            attempt,
            runtime=compute.runtime,
            spark_mode=compute.spark_mode,
            hardware=compute.hardware,
            gpu_type=compute.gpu_type,
            system_job_id=system_job_id,
            probe_handle=entry_blob,
            settings=settings,
        ) as fin,
        publishing_to(_capacity_publisher(job_id, entry_blob, settings)),
    ):
        try:
            handle = get_submitter(compute.runtime).launch(
                cfg,
                models=list(job.models),
                manage_header=False,
                settings=settings,
                spark=spark,
                max_executors=max_executors,
                system_job_id=system_job_id,
                hardware=compute.hardware,
                gpu_type=compute.gpu_type,
                spark_mode=compute.spark_mode,
                spark_cluster_name=compute.spark_cluster_name or shared_spark_name,
                spark_cluster_region=shared_spark_region,
                ray_cluster_name=ray_cluster_name,
                ray_cluster_region=ray_cluster_region,
            )
        except CapacityExhausted as exc:
            # The one failure worth re-running unchanged, and previously indistinguishable from a
            # broken import. `run_job`'s handler will write FAILED on the way out; what it cannot
            # know is *why*, so the reason and the finished ledger are attached here. Recorded via
            # the finalizer rather than a second write, so the row goes terminal exactly once.
            fin.finalize(
                failure_reason=CAPACITY_EXHAUSTED,
                telemetry={"probe_handle": entry_blob, "capacity": exc.ledger.to_json()},
            )
            raise
        # Stamp-back refresh: replace the entry handle with post-submit truths (the landed region,
        # the Ray resource path, and any id that turned out to differ from the one we asked for).
        # That last case is rarer than it was — now that the cluster path names its own job, all
        # three remote runtimes should echo ``system_job_id`` straight back — but the comparison
        # stays, because it costs nothing and it is what would record the surprise if a platform
        # ever renamed a job on us. The in-process session submits nothing and returns None.
        #
        # The handle refresh is a *merge*: a family that walked regions before it got a cluster has
        # its whole attempt ledger under ``$.capacity`` by now, and replacing the column here would
        # erase — at the moment of success — the record of what it took to succeed.
        if handle is not None:
            fields: dict[str, Any] = {}
            if handle.native_id != system_job_id:
                fields["system_job_id"] = handle.native_id
            fin.finalize(telemetry={"probe_handle": handle.to_blob()}, **fields)
            # How long did the platform take to stand the job up, versus how long did the work
            # run? One probe read of the finished job (`_platform_phases`), filed under
            # ``$.platform`` so `v_run_jobs` can show ``provision_seconds`` beside
            # ``execute_seconds``. A runtime whose probe carries no timings files nothing.
            phases = _platform_phases(handle, settings)
            if phases:
                fin.finalize(telemetry={"platform": phases})
        # Did the accelerator this job paid for do anything? `launch` blocks until the job
        # finishes, so by here the family's cells are written and the question is answerable —
        # from the driver, off one aggregate, for every runtime alike. A CPU family short-circuits
        # before the query. It never fails the job: a device that sat idle produced a correct run
        # and an expensive one, and that is a cost finding rather than a fault.
        #
        # Filed at a plain ``device_use`` because this row is already the family's row — the
        # ``run_jobs`` grain is (run_id, family, attempt), so nesting the family name under it
        # again would only repeat what the row's own column says.
        device_use = audit_device_use(
            run_id,
            job.family,
            list(job.models),
            hardware=compute.hardware,
            gpu_type=compute.gpu_type,
            since=since,
            settings=settings,
        )
        if device_use:
            fin.finalize(telemetry={"device_use": device_use})
        # And did it forecast anything? Until this existed the row went terminal on "the launch
        # call returned without raising", which is a fact about the submission rather than the
        # run: a job whose every cell errored closed COMPLETED on both registry tiers. Same shape
        # as the device audit above — one aggregate off the driver, identical for every runtime —
        # and `None` when unreadable, which leaves the row's default status alone.
        status, cells = audit_cells(
            run_id, job.family, list(job.models), since=since, settings=settings
        )
        if status is not None:
            fin.finalize(status=status, telemetry={"cells": cells})
        return status


def launch_native_job(
    cfg: RunConfig,
    job: FamilyJob,
    run_id: str,
    settings: Settings,
    *,
    force: bool = False,
) -> BqOutcome:
    """Run the BigQuery-native family inline (main thread), wrapped in its ``run_jobs`` row.

    Native models execute as SQL in BigQuery — no Python runtime, no worker thread — so this runs on
    the run driver's main thread, overlapping the Python family jobs. Like `launch_family_job` it
    resolves the family's attempt, maps the deterministic ``job_key`` to the BigQuery job id
    (`_system_job_id`), and opens the per-job lifecycle (`registry.lifecycle.run_job`, ``runtime``
    fixed to ``"bigquery"``, carrying that id), then runs the engine in contributor mode. Returns
    the engine's `BqOutcome` so the caller can stamp the observed ``n_series`` onto the header.

    The family token comes off ``job`` rather than being written ``"native"`` here, because a repair
    arrives as ``native_repair`` (`dag.narrow_to_models`) and has to file its own ``run_jobs`` row.
    Hardcoding the name would have filed it as a second attempt of ``native``, which is the exact
    row-replacement `registry.ids.REPAIR_JOB_FAMILIES` exists to prevent.
    """
    from .engines import bigquery_engine
    from .probes.vocabulary import ProbeHandle
    from .registry.ids import make_job_key
    from .registry.jobs import next_job_attempt
    from .registry.lifecycle import run_job

    attempt, _ = next_job_attempt(run_id, job.family, force=force, settings=settings)
    system_job_id = _system_job_id(make_job_key(run_id, job.family, attempt), "bigquery")
    # BigQuery coordinates are fully known up front (jobs share the deterministic id prefix), so the
    # entry handle is the only one — there is no stamp-back site for the native family.
    native_handle = ProbeHandle(
        "bigquery",
        native_id=f"{system_job_id}-",
        region=settings.region,
        id_kind="prefix",
    )
    with run_job(
        run_id,
        job.family,
        attempt,
        runtime="bigquery",
        system_job_id=system_job_id,
        probe_handle=native_handle.to_blob(),
        settings=settings,
    ):
        # Prefix the family's BigQuery jobs with its deterministic id so they resolve in the console
        # under system_job_id (reverse-trace); a BQ job id is server-assigned, not client-set.
        return bigquery_engine.run(
            cfg,
            list(job.models),
            manage_header=False,
            settings=settings,
            job_id_prefix=f"{system_job_id}-",
        )


def launch_ensemble_job(
    cfg: RunConfig,
    run_id: str,
    settings: Settings,
    *,
    force: bool = False,
    upstream_done: Callable[[], bool] | None = None,
) -> None:
    """Run the ensemble DAG node inline (driver), wrapped in its own ``run_jobs`` row.

    The ensemble is the run's final DAG node: it blends every family's base predictions into the
    consensus pseudo-models and scores them onto the leaderboard (`ensemble_run`). Like the family
    jobs it gets a deterministic identity — ``job_key`` (`registry.ids.make_job_key` on the
    ``"ensemble"`` family) mapped to its BigQuery job id (`_system_job_id`) — and its own
    ``run_jobs`` row (`registry.lifecycle.run_job`, ``runtime="bigquery"``: the node reads/writes
    BigQuery and blends in driver pandas, taking no Spark/Ray cluster), so a run's cross-system
    trace shows the ensemble beside the base jobs under the shared ``run_id``.

    ``cfg.compute.ensemble.mode`` selects *when* the consensus is computed: ``"barrier"`` (default)
    blends once over every base prediction; ``"microbatch"`` drains series incrementally as each
    one's full base set lands (`ensemble_run.run_ensembles_microbatch`), polling every
    ``cfg.compute.ensemble.microbatch_interval_s``. Both execute on the driver and land the same
    rows; only the batching differs.

    ``upstream_done`` (microbatch only) lets the caller run this node **concurrently** with the base
    jobs: the drain loop keeps polling for ready series until ``upstream_done()`` reports the base
    jobs finished *and* no ready series remain. ``None`` (the default) means "already done" — the
    post-join trigger, draining every ready series in a single pass. A series is *ready* only once
    **every** configured base model has landed for it, so a failed family leaves no series ready and
    the concurrent node produces nothing — preserving the "no ensembles for a failed run" contract.
    """
    from .ensemble_run import run_ensembles, run_ensembles_microbatch
    from .probes.vocabulary import ProbeHandle
    from .registry.ids import make_job_key
    from .registry.jobs import next_job_attempt
    from .registry.lifecycle import run_job

    attempt, _ = next_job_attempt(run_id, "ensemble", force=force, settings=settings)
    system_job_id = _system_job_id(make_job_key(run_id, "ensemble", attempt), "bigquery")
    # BigQuery coordinates are fully known up front (jobs share the deterministic id prefix), so the
    # entry handle is the only one — there is no stamp-back site for the ensemble node.
    ensemble_handle = ProbeHandle(
        "bigquery",
        native_id=f"{system_job_id}-",
        region=settings.region,
        id_kind="prefix",
    )
    with run_job(
        run_id,
        "ensemble",
        attempt,
        runtime="bigquery",
        system_job_id=system_job_id,
        probe_handle=ensemble_handle.to_blob(),
        settings=settings,
    ):
        # Prefix the ensemble's BigQuery jobs with its deterministic id so they resolve in the
        # console under system_job_id (reverse-trace), mirroring the native family.
        prefix = f"{system_job_id}-"
        if cfg.compute.ensemble.mode == "microbatch":
            run_ensembles_microbatch(
                cfg,
                run_id,
                settings=settings,
                poll_interval_s=cfg.compute.ensemble.microbatch_interval_s,
                upstream_done=upstream_done,
                job_id_prefix=prefix,
            )
        else:
            run_ensembles(cfg, run_id, settings=settings, job_id_prefix=prefix)


@dataclass(frozen=True)
class RetryOutcome:
    """What a repair submission did: which families it re-ran, and which of those failed again.

    ``errors`` keyed by family, empty when every submitted job went terminal green. Returned rather
    than raised because a repair is a *report* first: an operator who resubmitted three families
    needs to know that two recovered even though the third did not, and an exception thrown out of
    the first failure would have hidden both facts.
    """

    families: tuple[str, ...] = ()
    errors: dict[str, BaseException] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Did every family this repair submitted finish green?"""
        return not self.errors


def submit_retry(
    cfg: RunConfig,
    retry_dag: RunDag,
    run_id: str,
    settings: Settings,
    spark: object | None = None,
    *,
    max_executors: int | None = None,
) -> RetryOutcome:
    """Submit a narrowed DAG as attempt N+1 under an existing ``run_id`` — the repair launch.

    ``retry_dag`` is a `dag.narrow_to_models` result: the original DAG with each job's ``models``
    cut to the subset a repair should re-ask, and jobs with nothing left dropped. Every job runs
    through the *same* two launchers a first attempt uses — `launch_family_job` on a worker thread
    per Python family, `launch_native_job` inline for BigQuery — so a repaired family is submitted
    by the code path that has been proven live, not by a parallel one written for repairs.

    Native routes to `launch_native_job` explicitly rather than falling into the family loop:
    `launch_family_job` asserts ``job.compute is not None``, and a native job never has compute
    because it takes no runtime choice. Routing it wrongly is an `AssertionError` on the driver
    thread, which is exactly the failure a repair path must not introduce.

    ``force=True`` on every launcher, unconditionally, and that is the whole point of the function.
    Attempt resolution (`registry.jobs.next_job_attempt`) reuses the existing attempt unless forced,
    so an unforced repair would write its rows *over* the attempt that failed and erase the record
    of what went wrong. Forced, each repair is attempt N+1: a new ``run_jobs`` row beside the old
    one, and a trace that still shows both.

    **No header, no ensemble.** The run's ``run_registry`` row belongs to the driver that opened it,
    and a repair joining an existing run must not reopen it as RUNNING — `main.run`'s
    ``manage_header`` contract has exactly one owner per run. The ensemble is likewise not this
    function's call; `narrow_to_models` already returns ``ensemble_enabled=False``, and node
    ordering around a repair is the emitted DAG's job.

    Shared clusters are provisioned from the *narrowed* DAG, so a repair of two Ray families still
    gets one cluster between them and a repair of one gets none — the same rule as a first attempt,
    applied to the smaller job list.

    ``max_executors`` falls back to ``compute.capacity.retry.max_executors`` when the caller passes
    none, so an unattended repair (the Airflow node, ``--retry`` without a flag) can be sized from
    the config it launches from — the only input those paths have. An explicit argument wins,
    because it comes from an operator who is looking at the run. Neither shifts the ``run_id``:
    everything under ``compute.capacity`` is digest-excluded, which is why the knob lives there
    rather than beside ``compute.max_executors``. See `config.RetryResources` for what a repair can
    and cannot vary.
    """
    from concurrent.futures import ThreadPoolExecutor

    from . import shared_clusters

    if max_executors is None:
        max_executors = cfg.compute.capacity.retry.max_executors
    python_jobs = retry_dag.python_jobs
    native = retry_dag.native_job
    errors: dict[str, BaseException] = {}
    _log.info(
        "retry %s: families=%s models=%s max_executors=%s",
        run_id,
        retry_dag.families,
        {job.family: list(job.models) for job in retry_dag.jobs},
        max_executors if max_executors is not None else "from the fan-out",
    )
    with (
        shared_clusters.shared_ray_cluster(cfg, retry_dag, run_id, settings) as ray_cluster,
        shared_clusters.shared_spark_cluster(cfg, retry_dag, run_id, settings) as spark_cluster,
        ThreadPoolExecutor(max_workers=max(1, len(python_jobs))) as pool,
    ):
        futures = {
            pool.submit(
                launch_family_job,
                cfg,
                job,
                run_id,
                settings,
                spark,
                force=True,
                max_executors=max_executors,
                ray_cluster=ray_cluster,
                spark_cluster=spark_cluster,
            ): job
            for job in python_jobs
        }
        if native is not None:
            try:
                launch_native_job(cfg, native, run_id, settings, force=True)
            except Exception as exc:  # noqa: BLE001 - captured, reported, never hides the others
                _log.warning("Repair job %s failed: %r", native.family, exc)
                errors[native.family] = exc
        for future, job in futures.items():
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001 - captured, reported, never hides the others
                _log.warning("Repair job %s failed: %r", job.family, exc)
                errors[job.family] = exc
    return RetryOutcome(families=tuple(retry_dag.families), errors=errors)


def entry_handle(*args: Any, **kwargs: Any) -> Any:
    """Shared internal helper delegating to `_entry_handle`."""
    return _entry_handle(*args, **kwargs)


def system_job_id(*args: Any, **kwargs: Any) -> Any:
    """Shared internal helper delegating to `_system_job_id`."""
    return _system_job_id(*args, **kwargs)
