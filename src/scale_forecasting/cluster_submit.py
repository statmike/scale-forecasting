"""Run a PySpark forecast job on a Dataproc **cluster**.

The cluster analog of `submit`: same on-cluster code and the same contract (the staged config whose
digest is the shared ``run_id``, the ``--models`` subset, contributor-mode header), but the job is
placed on a cluster rather than handed to Serverless. A cluster is also the only Spark surface that
offers T4 — Serverless is L4-only — which is why the path exists at all.

`submit_cluster_job` owns the *job's* lifecycle and borrows the cluster's:

* **ephemeral (default):** `dataproc_cluster` creates a sized cluster → submit the job → wait to
  terminal → delete in a ``finally``, so a crashed submit never leaks a billing cluster.
* **reuse (opt-in):** ``spark_cluster_name`` targets a standing cluster (or the run's shared one)
  by name — skip create *and* skip delete, directly analogous to Ray's ``ray_cluster_name``.

Its three neighbours: `dataproc_cluster` is the cluster itself (spec, sizing, create, delete),
`cluster_deps` is how the locked environment gets onto it, and `cluster_telemetry` is how anyone
looks at the job afterwards.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .batch_infra import BatchInfra
from .cluster_deps import VENV_JOB_PROPERTIES as _VENV_JOB_PROPERTIES
from .cluster_deps import resolve_cluster_deps as _resolve_cluster_deps
from .cluster_deps import stage_cluster_init as _stage_cluster_init
from .cluster_telemetry import job_client as _job_client
from .cluster_telemetry import stamp_cluster_telemetry as _stamp_cluster_telemetry
from .commands import build_driver_args
from .compute_fallback import resolve_candidates
from .dataproc_cluster import (
    DEFAULT_WORKER_COUNT as _DEFAULT_WORKER_COUNT,
)
from .dataproc_cluster import (
    cluster_client as _cluster_client,
)
from .dataproc_cluster import (
    cluster_name,
    cluster_sizing,
)
from .dataproc_cluster import (
    create_cluster_across_candidates as _create_cluster_across_candidates,
)
from .dataproc_cluster import (
    delete_cluster as _delete_cluster,
)
from .errors import ConfigError, EngineError, JobIdTaken, get_logger
from .hardware import spark_executor_env
from .job_wait import wait_for_job
from .staging import stage_code, stage_config

if TYPE_CHECKING:
    from .config import RunConfig
    from .settings import Settings

_log = get_logger(__name__)


def build_job(
    *,
    cluster: str,
    launcher_uri: str,
    package_uri: str,
    config_uri: str,
    settings: Settings,
    models: list[str] | None = None,
    manage_header: bool = True,
    use_venv: bool = False,
    properties: dict[str, str] | None = None,
    provisioned_hardware: str | None = None,
    job_id: str | None = None,
) -> object:
    """Assemble the ``dataproc_v1.Job`` (a PySpark job placed on ``cluster``) (pure).

    Same launcher shim + package zip + driver args as the Serverless batch (`build_driver_args`), so
    on-cluster code and its contract (``--config-uri``/``--models``/``--manage-header``) are
    identical between the batch and cluster surfaces.

    ``use_venv`` points the job's ``spark.pyspark.python`` / ``spark.pyspark.driver.python`` at the
    absolute ``_VENV_PYTHON`` the cluster's venv init action lands on every node (see
    `dataproc_cluster.build_cluster`), so on-cluster code runs the exact same locked env as the
    container path. The
    interpreter is delivered by the *cluster* (init action), not attached to the *job* — job
    ``archive_uris`` reach only executors, never the client-mode driver. Without ``use_venv`` the
    job runs the cluster's bare Python (no model libraries), so it's required for a forecast job.

    ``properties`` is the sizing overlay (`cluster_sizing`), applied over the interpreter pins so
    a shape decision can never displace the interpreter the venv init action landed. Left
    ``None`` — every pure-builder test, and any run with profiling off — the job carries exactly
    the properties it carried before, and the cluster's own ``spark-defaults`` stand.

    ``provisioned_hardware="gpu"`` states that this cluster's workers carry accelerators, as the
    ``--provisioned-hardware`` driver arg plus the matching ``spark.executorEnv`` property (see
    `hardware`). It matters most here, because a Dataproc cluster is the one surface that can be
    *mixed*: a card is visible to an executor that a CPU family must not use, and only an explicit
    device selection can keep that family off it.

    ``job_id`` names the job rather than letting Dataproc name it. ``JobReference.job_id`` is
    optional on the wire — omit it and the server assigns one — and for a long time this path
    omitted it, which is why it was the only surface whose id could not be known before submit.
    That cost a repair path: kill a launcher mid-provision and the registry row carried an empty
    id, so `probes.runtimes.SparkProbe` had nothing to address and returned a permanent ``UNKNOWN``
    instead of the ``NOT_FOUND`` that would have let the row settle. Naming the job ourselves puts
    this surface on the same footing as the other three — Serverless passes ``batch_id``, Ray
    passes ``submission_id``, and both stamp the id into the probe handle *before* submitting. The
    id to pass is the family's `registry.ids.dataproc_job_id`, which has always been legal here:
    Dataproc job ids accept a strictly wider charset than batch ids, so a batch-legal id is a
    job-legal id. Left ``None`` the server assigns one, as before.
    """
    from google.cloud import dataproc_v1 as dataproc

    args = build_driver_args(
        config_uri,
        settings,
        models=models,
        manage_header=manage_header,
        provisioned_hardware=provisioned_hardware,
    )
    job_properties: dict[str, str] = dict(properties or {})
    if use_venv:
        job_properties.update(_VENV_JOB_PROPERTIES)
    job_properties.update(spark_executor_env(provisioned_hardware))
    reference = dataproc.JobReference(job_id=job_id) if job_id else None
    return dataproc.Job(
        reference=reference,
        placement=dataproc.JobPlacement(cluster_name=cluster),
        pyspark_job=dataproc.PySparkJob(
            main_python_file_uri=launcher_uri,
            python_file_uris=[package_uri],
            args=args,
            properties=job_properties,
        ),
    )


class WaitExpired(EngineError):
    """The submitter stopped waiting on a cluster job that had not finished.

    Distinct from every other failure on this path because it says nothing about the job. A FAILED
    job is finished and its cluster is finished with it; a wait that expires leaves a job that was
    running a moment ago and probably still is. The caller needs to tell those apart, because the
    ordinary response to an exception here — tear the cluster down — is the one response that turns
    "we stopped watching" into "the run is gone".
    """

    def __init__(self, job_id: str, waited_s: float) -> None:
        self.job_id = job_id
        self.waited_s = waited_s
        super().__init__(
            f"stopped waiting on cluster job {job_id or '(id unknown)'} after "
            f"{waited_s / 3600:.1f}h; it may still be running"
        )


def _submit_job_and_wait(
    client: Any,
    project_id: str,
    region: str,
    job: object,
    *,
    wait: bool,
    run_id: str,
    wait_timeout: float,
    grace_s: int,
    since: Any,
) -> tuple[str, str, str]:  # pragma: no cover - live Dataproc I/O, exercised by the @gcp smoke
    """Submit the PySpark job; return ``(job_id, state_name, detail)``.

    With ``wait`` block to terminal and return the terminal state; without it return the immediate
    post-submit state. ``detail`` carries the driver status message on a non-DONE terminal state.

    The wait is `job_wait.wait_for_job`, the same loop the Serverless submitter uses, so a cluster
    job that never writes a cell is now cancelled on the same rule rather than left to bill until
    the cluster's max age. A wait that runs out of patience instead of evidence raises `WaitExpired`
    carrying the job id, which is the one thing the caller needs to follow the run after it has
    stopped watching. The id comes off ``op.metadata`` either way — when `build_job` named the job
    the server echoes our id back, and when it did not the server's own id arrives here.
    """
    from concurrent.futures import TimeoutError as FuturesTimeoutError

    from google.api_core.exceptions import AlreadyExists

    try:
        op = client.submit_job_as_operation(
            request={"project_id": project_id, "region": region, "job": job}
        )
    except AlreadyExists as exc:
        # `build_job` names the job, so the cluster path can collide on an id exactly as the
        # Serverless path can. Same translation, same reason — see `errors.JobIdTaken`.
        named = getattr(getattr(job, "reference", None), "job_id", "") or "(server-named)"
        raise JobIdTaken(
            f"cluster job {named} already exists in {project_id}/{region}: the platform holds this "
            f"job id but the registry has no attempt for it. Re-run with a different run_id, or "
            f"bump the attempt by letting --force walk past it."
        ) from exc
    submitted = op.metadata.job_id
    if not wait:
        return (submitted or "", "SUBMITTED", "")
    try:
        result = wait_for_job(
            op,
            run_id=run_id,
            label=f"cluster job {submitted}",
            wait_timeout=wait_timeout,
            grace_s=grace_s,
            since=since,
        )
    except FuturesTimeoutError as exc:
        raise WaitExpired(submitted or "", wait_timeout) from exc
    job_id = result.reference.job_id
    state = result.status.state
    state_name = getattr(state, "name", str(state))
    detail = getattr(result.status, "details", "") or ""
    return (job_id, state_name, detail)


def submit_cluster_job(
    cfg: RunConfig,
    *,
    settings: Settings | None = None,
    infra: BatchInfra | None = None,
    models: list[str] | None = None,
    manage_header: bool = True,
    hardware: str = "cpu",
    gpu_type: str | None = None,
    accelerator_count: int | None = None,
    spark_cluster_name: str | None = None,
    spark_cluster_region: str | None = None,
    job_id: str | None = None,
    worker_count: int | None = None,
    max_workers: int | None = None,
    wait: bool = True,
) -> tuple[str, str]:
    """Stage code + config, run a PySpark job on a Dataproc cluster; return ``(job id, region)``.

    The cluster analog of `submit.submit_batch`. Stages the **full** ``cfg`` (so its ``run_id``
    matches `main.run`'s) and the shared launcher + package, then runs the lifecycle:

    * **ephemeral (default):** create a sized cluster → submit → (with ``wait``) poll to terminal →
      ``delete_cluster`` in a ``finally`` so teardown happens even if the job raises.
    * **reuse:** ``spark_cluster_name`` targets a standing cluster — skip create *and* delete.

    ``models``/``manage_header`` carry the on-cluster contract; ``hardware``/``gpu_type`` size the
    workers' accelerator (a cluster is the T4 Spark path). ``job_id`` is the deterministic
    per-family id (the orchestrator's `registry.ids.dataproc_job_id`) and it *names the job*: it
    goes on the submitted ``JobReference``, so the id is known before the call rather than read off
    the response, and the returned id is the same string. Left ``None`` — the pure-builder tests and
    any direct caller — the server assigns one and the response still carries it. The returned
    ``region`` is where the job actually ran (the reuse target's
    region, or the region an ephemeral create landed in after any capacity failover) so the caller
    can record a probe-able coordinate. With ``wait`` a non-DONE terminal state raises so a failed
    job never exits 0.

    The ephemeral create walks zone/region capacity candidates (`compute_fallback`): the deployment
    region's auto-zone first (unchanged), then its other zones, then opt-in cross-region — hopping
    on a transient stockout so a scarce-GPU run isn't lost to one stocked-out zone. The job then
    submits to (and the cluster is torn down in) the region the create landed in. On the reuse path
    ``spark_cluster_region`` names the region the reuse target lives in (a shared cluster may have
    hopped; defaults to the deployment region for a standing cluster); no failover, no teardown.

    ``worker_count`` left ``None`` (every caller today) derives the cluster's size from the run's
    fan-out (`cluster_sizing`), bounded by ``max_workers``; an explicit number overrides the
    derivation outright. The job carries the matching executor/task overlay either way — on the
    reuse path the count is moot (the cluster exists) but the overlay still applies, which is what
    keeps a family's own shape correct on a cluster sized for the union of several.
    """
    from .job_outcome import launch_window_start
    from .profiling.source import profile_for_run
    from .registry.ids import make_run_id
    from .settings import Settings

    settings = settings or Settings.resolve()
    infra = infra or BatchInfra.resolve()
    run_id = make_run_id(cfg)
    name = cluster_name(run_id, spark_cluster_name)
    reuse = spark_cluster_name is not None
    if not wait and not reuse and infra.cluster_idle_ttl_seconds <= 0:
        raise ConfigError(
            "wait=False on an ephemeral Dataproc cluster requires a positive server-side "
            "idle TTL (SF_CLUSTER_IDLE_TTL > 0); set spark_cluster_name to reuse a standing "
            "cluster or configure cluster_idle_ttl_seconds > 0."
        )
    venv_archive_uri = _resolve_cluster_deps(cfg, infra)
    derived_workers, job_properties, sizing = cluster_sizing(
        cfg,
        models,
        hardware=hardware,
        gpu_type=gpu_type,
        max_workers=max_workers,
        profile=profile_for_run(cfg, settings=settings),
    )
    workers = worker_count if worker_count is not None else derived_workers
    workers = workers if workers is not None else _DEFAULT_WORKER_COUNT

    package_uri, launcher_uri = stage_code(infra.code_bucket)
    config_uri = stage_config(cfg, run_id, infra.code_bucket)
    # The venv init-action script is only needed when we create the cluster; a reuse target already
    # carries the init action (it was created with one), so skip the upload on the reuse path.
    venv_init_uri = None if reuse else _stage_cluster_init(infra)
    project_id = settings.project_id

    _log.info(
        "cluster submit: run_id=%s cluster=%s reuse=%s hardware=%s workers=%d",
        run_id,
        name,
        reuse,
        hardware,
        workers,
    )

    import time

    t_submit_start = time.perf_counter()
    if reuse:
        # A named cluster (standing, or the run's shared ephemeral): submit to its region — a shared
        # cluster may have hopped on a capacity failover, so trust the region the caller threads.
        region = spark_cluster_region or settings.region
    else:
        # Ephemeral: create with zone/region capacity failover; the create lands in some candidate's
        # region and the rest of the lifecycle (submit, teardown) follows it there.
        candidates = resolve_candidates(settings=settings, infra=infra)
        eff_accel = (
            max(1, int(accelerator_count))
            if accelerator_count is not None
            else max(1, int(getattr(cfg.compute, "accelerator_count", 1) or 1))
        )
        landed = _create_cluster_across_candidates(
            candidates,
            project_id=project_id,
            name=name,
            build_kwargs={
                "infra": infra,
                "settings": settings,
                "project_id": project_id,
                "hardware": hardware,
                "gpu_type": gpu_type,
                "accelerator_count": eff_accel,
                "worker_count": workers,
                "venv_archive_uri": venv_archive_uri,
                "venv_init_uri": venv_init_uri,
                "gpu_image_uri": infra.gpu_image_uri,
                "machine_family": cfg.compute.machine_family,
            },
            policy=cfg.compute.capacity.policy_for("dataproc_cluster"),
            preflight=cfg.compute.capacity.preflight,
        )
        region = landed.region

    cluster_client = _cluster_client(region)
    job_client = _job_client(region)
    t_job_start = time.perf_counter()
    provision_s = round(max(0.0, t_job_start - t_submit_start), 1)

    # Before submit, so nothing this job writes can predate the liveness window the watchdog reads.
    since = launch_window_start()
    leave_cluster_up = False
    try:
        job = build_job(
            cluster=name,
            launcher_uri=launcher_uri,
            package_uri=package_uri,
            config_uri=config_uri,
            settings=settings,
            models=models,
            manage_header=manage_header,
            use_venv=True,
            properties=job_properties,
            provisioned_hardware=hardware,
            job_id=job_id,
        )
        submitted_id, state_name, detail = _submit_job_and_wait(
            job_client,
            project_id,
            region,
            job,
            wait=wait,
            run_id=run_id,
            wait_timeout=float(infra.cluster_job_wait_seconds),
            grace_s=infra.stall_grace_seconds,
            since=since,
        )
        # Return the id the response carries — which, when we named the job, is the id we passed.
        # The fallback is kept for the case where we did name it and the response still came back
        # without one: the id is ours and we already know it, so there is no reason to return "".
        final_id = submitted_id or job_id or ""
        if wait and job_id is not None:
            from .registry.jobs import update_job

            exec_s = round(max(0.0, time.perf_counter() - t_job_start), 1)
            try:
                update_job(
                    job_id,
                    settings=settings,
                    merge_telemetry={
                        "platform": {
                            "provision_s": provision_s,
                            "execute_s": exec_s,
                            "total_wall_s": round(max(0.0, provision_s + exec_s), 1),
                        }
                    },
                )
            except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
                _log.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)
        if wait and state_name != "DONE":
            raise EngineError(
                f"cluster job {final_id} terminal state {state_name}: {detail or '(no detail)'}"
            )
        if not wait and not reuse:
            leave_cluster_up = True
            _log.info(
                "cluster submit (wait=False): leaving ephemeral cluster %s (%s) up for job %s; "
                "server-side idle TTL=%ds will reclaim it once the job finishes",
                name,
                region,
                final_id,
                infra.cluster_idle_ttl_seconds,
            )
        return final_id, region
    except WaitExpired as expired:
        # The one exception that must not reach the teardown below. Every other way out of this
        # block leaves a job that is over; this one leaves a job that is very likely still fitting,
        # and deleting its cluster would be the launcher destroying its own healthy run — which is
        # precisely what happened on 2026-09-13, 1,941 cells in. Leaving the cluster up is safe
        # because it is not this process that bounds the spend: the idle ttl reclaims it once the
        # job ends, and max age is the wall behind that.
        leave_cluster_up = not reuse
        raise EngineError(
            f"{expired}. The cluster was LEFT RUNNING at {name} ({region}) so that giving up on "
            f"the wait does not kill the run. Follow it with `--probe`; it is reclaimed by the "
            f"cluster's own idle/max-age bounds once it finishes or goes quiet. Raise "
            f"SF_CLUSTER_JOB_WAIT_S to wait longer."
        ) from expired
    finally:
        # Stamp the sizing decision even on the failure path: a cluster job that OOM'd is exactly
        # the one whose executor split someone needs to read, and the header is the only place it
        # would survive the teardown below. Best-effort, like every other telemetry write.
        _stamp_cluster_telemetry(run_id, sizing, settings)
        if not reuse and not leave_cluster_up:
            _delete_cluster(cluster_client, project_id, region, name)
