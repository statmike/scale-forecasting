"""Orchestrate one run end-to-end — Spark + BigQuery-native in parallel, one run_id.

A single config can mix Python-runtime models (run
by the Spark engine as per-cell fan-out) and BigQuery-native models (run as SQL inside BigQuery);
`run` executes **both runtimes in parallel under one shared ``run_id`` and one
``run_registry`` header row**, so a native model and a Spark model land in the same run and are
directly comparable on ``v_model_leaderboard`` (the "wall-clock ≈ max(python, bq), not
sum" thesis).

Two invariants make the single-run parallelism work (see `ids`):

1. **One run_id from the full config.** ``make_run_id`` is a pure digest over the *whole* config
   incl. ``cfg.models``; both engines receive the full ``cfg`` so they derive the same id. Each is
   handed only its own executed subset (``python_models`` / ``bq_models``) via the ``models``
   argument, so the BigQuery-native models never become Spark cells (which would raise
   ``NotImplementedError`` in ``worker.run_cell``) and vice-versa.
2. **One header owner.** `run` alone writes the header (RUNNING) up front and finalizes it;
   both engines run in **contributor mode** (``manage_header=False``), skipping the header lifecycle
   and only writing their cell rows. No two writers ever touch the header, so there is no UPDATE
   race — the only in-window header write is ``submit_batch``'s best-effort telemetry stamp, which
   completes inside the joined future before `run`'s finalize.

**Parallelism.** The remote Spark batch is launched on a worker thread (``submit_batch(wait=True)``)
while the in-process BigQuery engine runs on the main thread; the BQ work (minutes, in-process)
overlaps the Spark provisioning floor. `run` joins both, rolls the two outcomes into one
combined status (COMPLETED iff both green, else FAILED — finalized *before* re-raising so the run
stays queryable and the CLI exits non-zero), and returns the shared ``run_id``.

**How a job's status is known.** A remote contributor batch cannot *return* its run-level outcome to
the orchestrator — the submitter hands back a probe handle, not a result — so for a long time a
SUCCEEDED batch was reported COMPLETED whatever its cells did, and a family whose every cell errored
closed green. It is no longer inferred from the submission: after a family job finishes,
`job_outcome.audit_cells` reads that attempt's cell tallies straight out of ``forecast_metadata``
and the row takes its status from those. One aggregate, identical for Serverless, a Dataproc
cluster and Ray, because all three write the same rows.

Both Python runtimes are supported and dispatched by ``cfg.python_runtime``: ``"spark"`` launches a
Dataproc Serverless batch (`submit_batch`), ``"ray"`` an autoscaling
Vertex Ray cluster (`submit_ray`) — either way on the worker
thread, in contributor mode, in parallel with the in-process BigQuery engine under one run_id.

Public surface: ``run(cfg, *, dry_run=False) -> run_id``, the offline ``plan_run(cfg) ->
LaunchPlan`` (id + fanout + launch-command templates), ``stage_run(cfg) -> LaunchPlan`` (upload
artifacts + runnable commands + reproducibility manifest, no submit), and
``python -m scale_forecasting.main (--config … | --config-uri gs://…) [--dry-run | --stage-only]``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import job_launch, launch_plan, shared_clusters
from .errors import get_logger
from .registry.ids import make_run_id

if TYPE_CHECKING:
    from .config import RunConfig
    from .engines.bigquery_engine import BqOutcome
    from .probes.cancel import CancelReport
    from .probes.reconcile import ProbeReport
    from .probes.settle import SettleReport
    from .retry_run import RetryReport
    from .settings import Settings

_log = get_logger(__name__)


def run(
    cfg: RunConfig,
    *,
    dry_run: bool = False,
    spark: object | None = None,
    settings: Settings | None = None,
    force: bool = False,
    n_series: int | None = None,
    max_executors: int | None = None,
    ignore_unavailable_models: bool = False,
) -> str:
    """Execute one run as a DAG: every model family in parallel under one run_id; return that id.

    Plans the run's DAG (`dag.plan_dag`) — one job per model family present in the config
    (statistical / ml / deep_learning each on its resolved runtime, native in BigQuery) plus the
    downstream ensemble node — then:

    * ``dry_run=True`` → delegate to `launch_plan.plan_run` (the offline "what would this
      schedule" path): resolve the run_id + `estimate_fanout` + emit the launch-command templates,
      touching no GCP, and return the run_id.
    * otherwise → resolve `Settings`, ``ensure_tables`` + ``write_header`` (RUNNING, the one shared
      header), launch each Python family's job on its own worker thread
      (`job_launch.launch_family_job`) and run the BigQuery-native family inline
      (`job_launch.launch_native_job`) so they all overlap — each in contributor mode with its own
      ``run_jobs`` row. Once every family job joins and *all* of them succeeded, and
      ``cfg.ensemble.enabled``, run the ensemble DAG node (`job_launch.launch_ensemble_job`, which
      reads the just-written base predictions/OOF and scores each consensus onto the leaderboard
      under its own ``run_jobs`` row), then finalize the header with the combined status +
      wall-clock
      ``runtime_seconds`` + ``bq_models`` (+ the native engine's observed ``n_series`` when it ran).
      On any family *or* ensemble failure the header is finalized FAILED/PARTIAL before the first
      error re-raises, so the run stays queryable and the CLI exits non-zero.

    ``spark`` is an optional injected `SparkSession` (incl. a Spark Connect
    ``DataprocSparkSession``). When supplied, a Spark-runtime family runs **in-process against that
    session** instead of a remote Dataproc batch — the notebook / Connect demo path — using the
    identical engine code (the injectable-session seam). The default (``None``) keeps the
    remote-batch behavior every CLI/Composer caller relies on.

    ``settings`` optionally injects a resolved `Settings` (the GCP infra identity); the default
    (``None``) resolves it from the ``SF_*`` environment. The SDK ``Forecaster`` uses this to thread
    an explicit identity instead of relying on process env. ``force`` bumps each family's
    ``run_jobs`` attempt (a fresh, distinctly-keyed job under the same run_id) and shapes the
    ``dry_run`` plan's re-run guidance.

    ``n_series`` overrides ``data.series_limit`` (the 10→100→1k→100k scale knob) before anything
    else, so it changes the ``run_id`` and every family sees the same limit. ``max_executors`` caps
    a remote Spark batch's dynamic-allocation ceiling (ignored by the in-process/Ray paths).

    Idempotent: the config-pinned run_id + append-only/dedupe-on-read cell writes mean re-running
    the same config lands byte-identical rows. ``compute.profile.source: "auto"`` is locked to what
    it resolves to (`launch_plan.lock_profile_source`), exactly as the plan/stage verbs do it, but
    that resolved pointer is excluded from the id (`registry.ids`) — otherwise a re-run sized from
    newer evidence would land under a new id and the dedupe above would never fire. A source an
    operator pinned by hand is checked for drift first (`profiling.source.check_pinned_source`) and
    fails the run.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from .backtest import hpo_scoring_claim
    from .dag import plan_dag, preflight
    from .errors import EngineError, require_extra
    from .job_outcome import combined_run_status
    from .profiling.source import check_pinned_source
    from .registry.header import header_status, merge_header_telemetry
    from .registry.lifecycle import run_header
    from .settings import Settings

    # The series-limit override is applied first so it flows into the run_id and every family — a
    # different scale is a distinct, independently-queryable run.
    cfg = cfg.with_series_limit(n_series)
    if ignore_unavailable_models:
        cfg = cfg.with_available_models()

    # Ahead of the dry-run branch on purpose: a config a model cannot honour, or a plan that would
    # buy a device nothing routes to, is exactly what a dry run exists to catch. The checks need the
    # registry loaded, which `plan_dag` deliberately does not do on the caller's behalf.
    preflight(cfg)

    if dry_run:
        # Single-source the offline plan: plan_run resolves the id + fanout + runtime split, reports
        # the exists-vs-new verdict, and emits the launch-command templates. It returns the run_id,
        # so this contract is unchanged.
        return launch_plan.plan_run(cfg, settings=settings, force=force).run_id

    # Everything below reaches BigQuery and a runtime. A bare ``pip install scale-forecasting`` is
    # the pure layer (the playground runs; this does not), so name the extra before the environment
    # check — a core-only install has no use for ``SF_PROJECT_ID`` yet.
    require_extra("gcp", purpose="Launching a run")
    settings = settings or Settings.resolve()

    # A pinned ``compute.profile.source`` is a human assertion that one specific run's measurements
    # apply here; if the data has moved under it, say so once, now, rather than six times from
    # inside each family's launch. Before the lock below, which would otherwise turn the system's
    # own ``auto`` choice into something that looks pinned. ``force`` overrides, as it does the
    # idempotency guard.
    check_pinned_source(cfg, settings=settings, force=force)
    # `backtest.short_series: "error"` is the one policy that refuses a run rather than deciding
    # what a short series gets, and this is where it is worth refusing: the message lands in the
    # operator's terminal, nothing has been provisioned, and no registry rows exist yet. A no-op
    # under every other policy, and under this one on a panel that fits. Each Python engine keeps
    # its own backstop for the launch paths that never come through here.
    launch_plan.preflight_short_series(cfg, settings=settings)
    # Lock `source: "auto"` before the digest — the same step `launch_plan.plan_run` / ``stage_run``
    # take, and it has to happen here too or the three verbs would disagree about this run's
    # identity: ``--dry-run`` would report an id the real run then never uses.
    cfg = launch_plan.lock_profile_source(cfg, settings=settings)

    run_dag = plan_dag(cfg)
    run_id = run_dag.run_id

    # Idempotency guard: the run_id is config-pinned, so re-running the same config is a no-op once
    # it has COMPLETED — return without relaunching. Relaunching would resubmit each family's
    # deterministic platform job id (a Dataproc batch_id / Ray submission_id) and collide
    # (AlreadyExists), and the reused-attempt terminal write would clobber the completed run's job
    # rows. ``force`` re-executes as a fresh attempt (distinct job ids); a run that never completed
    # (never ran, or a prior FAILED/PARTIAL) falls through and runs.
    if not force and header_status(run_id, settings=settings) == "COMPLETED":
        _log.info("run %s already COMPLETED; skipping relaunch (pass force=True to re-run)", run_id)
        if cfg.output.ensure_bq_agent:
            try:
                from .bq_agent.client import ensure_registry_agent, get_registry_agent

                if get_registry_agent(settings=settings) is None:
                    agent_reg = ensure_registry_agent(settings=settings)
                    _log.info("registered BigQuery Conversational Agent: %s", agent_reg.agent_name)
            except Exception as exc:  # noqa: BLE001 - agent check must not fail cached run
                _log.warning("ensure_bq_agent did not complete for run %s: %s", run_id, exc)
        _log_console_summary(run_id, settings)
        return run_id

    _log.info(
        "run %s start: families=%s ensemble=%s",
        run_id,
        run_dag.families,
        run_dag.ensemble_enabled,
    )

    bq_outcome: BqOutcome | None = None
    # One error slot per family job (keyed by family name), plus the ensemble node's.
    job_errors: dict[str, BaseException] = {}
    ensemble_error: BaseException | None = None
    # And one terminal status per job, keyed the same way — what its ``run_jobs`` row now says. The
    # two are not the same fact and neither implies the other: a job can fail without raising (its
    # cells all errored on a remote driver that reported the *submission* as fine), and the run
    # header has to hear about it. See `job_outcome`.
    job_statuses: dict[str, str | None] = {}
    orig_native = run_dag.native_job
    native = orig_native
    python_jobs = run_dag.python_jobs

    # Microbatch ensemble overlaps the base jobs: it drains series as each one's full base set lands
    # (rather than waiting for the join like the barrier), so it runs as a concurrent pool task with
    # an ``upstream_done`` predicate the join flips. ``base_done`` is set once every family (Python
    # + native) has joined, telling the drain loop no further base predictions will land. A family
    # that fails leaves its models absent, so no series ever reaches the full-base-set readiness bar
    # and the concurrent node drains nothing — same "no ensembles when a base family failed" outcome
    # as the barrier's post-join skip, just reached by readiness rather than an up-front gate.
    ensemble_concurrent = run_dag.ensemble_enabled and cfg.compute.ensemble.mode == "microbatch"
    base_done = threading.Event()

    # One header owner: run_header writes RUNNING on entry and finalizes once, after every family
    # job joins, with the combined status computed below. Every job runs with manage_header=False so
    # nothing else touches this row. Per-family errors are captured (not raised through the block)
    # so the finalize records the right status; the first is re-raised after, for a non-zero exit.
    with run_header(cfg, run_id, settings=settings, manage=True) as hdr:
        if not force and (
            cfg.compute.reuse_prior_runs or cfg.compute.reuse_from_run_id is not None
        ):
            from dataclasses import replace

            from .registry.ops import (
                borrow_model_results,
                find_reusable_models,
                record_borrowed_family_job,
            )

            borrowed = find_reusable_models(
                cfg, run_id, cfg.data.snapshot_millis, settings=settings
            )
            if borrowed:
                borrow_model_results(cfg, run_id, borrowed, settings=settings)
                try:
                    merge_header_telemetry(
                        run_id,
                        {
                            "borrowed_models": {
                                k: {
                                    "source_run_id": v.source_run_id,
                                    "source_model_type": v.source_model_type,
                                    "model_spec_hash": v.model_spec_hash,
                                    "snapshot_millis": v.snapshot_millis,
                                }
                                for k, v in borrowed.items()
                            }
                        },
                        settings=settings,
                    )
                except Exception as exc:  # noqa: BLE001 - telemetry is best-effort
                    _log.warning("borrowed_models telemetry not recorded for %s: %s", run_id, exc)
                if native is not None:
                    rem_native = tuple(m for m in native.models if m not in borrowed)
                    if not rem_native:
                        record_borrowed_family_job(
                            cfg,
                            run_id,
                            "native",
                            "bigquery",
                            None,
                            None,
                            None,
                            [borrowed[m] for m in native.models],
                            force=force,
                            settings=settings,
                        )
                        job_statuses["native"] = "COMPLETED"
                        native = None
                    elif len(rem_native) < len(native.models):
                        native = replace(native, models=rem_native)
                remaining_py = []
                for job in python_jobs:
                    rem_py = tuple(m for m in job.models if m not in borrowed)
                    if not rem_py:
                        record_borrowed_family_job(
                            cfg,
                            run_id,
                            job.family,
                            job.runtime,
                            None if job.compute is None else job.compute.spark_mode,
                            None if job.compute is None else job.compute.hardware,
                            None if job.compute is None else job.compute.gpu_type,
                            [borrowed[m] for m in job.models],
                            force=force,
                            settings=settings,
                        )
                        job_statuses[job.family] = "COMPLETED"
                    elif len(rem_py) < len(job.models):
                        remaining_py.append(replace(job, models=rem_py))
                    else:
                        remaining_py.append(job)
                python_jobs = remaining_py
                new_jobs = [*remaining_py, *([native] if native is not None else [])]
                run_dag = replace(run_dag, jobs=tuple(new_jobs))

        # Launch each Python family on its own worker thread, and run the BigQuery-native family
        # inline on the main thread, so all families overlap. Each family carries the same
        # contributor-mode contract (its model subset + shared header owned here) and its own
        # run_jobs row, so N heterogeneous families run under one run_id.
        # When the run has several ephemeral Ray (or Dataproc-cluster) families, provision one
        # shared cluster per runtime for the duration of the launch block (each family submits its
        # own job to it, torn down once on exit); otherwise these yield None and each family
        # self-provisions as before.
        # +1 pool worker for the concurrent microbatch ensemble so it never contends with a family
        # for a thread; barrier mode keeps the exact family-only pool it always had.
        max_workers = max(1, len(python_jobs)) + (1 if ensemble_concurrent else 0)
        with (
            shared_clusters.shared_ray_cluster(cfg, run_dag, run_id, settings) as ray_cluster,
            shared_clusters.shared_spark_cluster(cfg, run_dag, run_id, settings) as spark_cluster,
            ThreadPoolExecutor(max_workers=max_workers) as pool,
        ):
            futures = {
                pool.submit(
                    job_launch.launch_family_job,
                    cfg,
                    job,
                    run_id,
                    settings,
                    spark,
                    force=force,
                    max_executors=max_executors,
                    ray_cluster=ray_cluster,
                    spark_cluster=spark_cluster,
                ): job
                for job in python_jobs
            }
            # Microbatch: fire the ensemble now, concurrently with the base jobs, draining ready
            # series until the join flips base_done. Barrier: it stays a post-join step (below).
            ensemble_future = (
                pool.submit(
                    job_launch.launch_ensemble_job,
                    cfg,
                    run_id,
                    settings,
                    force=force,
                    upstream_done=base_done.is_set,
                )
                if ensemble_concurrent
                else None
            )
            if native is not None:
                try:
                    bq_outcome = job_launch.launch_native_job(
                        cfg, native, run_id, settings, force=force
                    )
                    job_statuses["native"] = "COMPLETED"
                except Exception as exc:  # noqa: BLE001 - captured, finalized below, re-raised
                    job_errors["native"] = exc
                    job_statuses["native"] = "FAILED"
            for future, job in futures.items():
                try:
                    # `launch_family_job` returns the status it wrote on the row, or ``None`` when
                    # the cell audit could not be read — in which case the row kept the finalizer's
                    # COMPLETED, so that is what the header must roll up. Reading it back out of
                    # BigQuery instead would be a second chance to be wrong about a row we wrote.
                    job_statuses[job.family] = future.result() or "COMPLETED"
                except Exception as exc:  # noqa: BLE001 - captured, finalized below, re-raised
                    job_errors[job.family] = exc
                    job_statuses[job.family] = "FAILED"
            # Every base family has joined: no more base predictions will land, so the concurrent
            # drain loop can stop after its final ready-series pass. Set before the ensemble join.
            base_done.set()
            if ensemble_future is not None:
                try:
                    ensemble_future.result()
                    job_statuses["ensemble"] = "COMPLETED"
                except Exception as exc:  # noqa: BLE001 - captured, finalized below, re-raised
                    ensemble_error = exc
                    job_statuses["ensemble"] = "FAILED"

        # Barrier ensemble: it reads every family's base predictions / backtest_oof, so it runs
        # strictly after the join and only when every family succeeded. (Microbatch already ran
        # concurrently above.) A failure here is captured like a family error — the ensembles are
        # part of the run's success contract.
        #
        # "Succeeded" is the row's status, not merely "did not raise". A family whose every cell
        # errored raises nothing and leaves no base predictions to blend, so an ensemble launched
        # over it can only fail or produce a consensus of nothing — and until the cell audit existed
        # there was no way to tell that family apart from a healthy one.
        families_green = all(status == "COMPLETED" for status in job_statuses.values())
        if not ensemble_concurrent and families_green and run_dag.ensemble_enabled:
            try:
                job_launch.launch_ensemble_job(cfg, run_id, settings, force=force)
                job_statuses["ensemble"] = "COMPLETED"
            except Exception as exc:  # noqa: BLE001 - captured, finalized below, re-raised
                ensemble_error = exc
                job_statuses["ensemble"] = "FAILED"

        # Combined status across the family jobs that ran: all green → COMPLETED, all failed →
        # FAILED, some but not all → PARTIAL (surviving families' forecasts stay usable). An
        # ensemble failure on top of all-green families fails the run: full output undelivered.
        # The same roll-up the Airflow `finalize_run` task applies, over the same statuses.
        status = combined_run_status(job_statuses, ensemble_enabled=run_dag.ensemble_enabled)
        fields: dict[str, object] = {"bq_models": list(orig_native.models) if orig_native else []}
        if bq_outcome is not None:
            fields["n_series"] = bq_outcome.n_series
        # The run-level honesty claim, alongside the per-cell `hpo_scoring` / `ensemble_scoring`
        # columns: one place a reader can look to see whether anything this run *learned* was
        # scored on a fold it had already optimised against. Best-effort — a telemetry merge that
        # fails must not turn a green run red, and the per-cell columns still carry the answer.
        try:
            merge_header_telemetry(
                run_id, {"scoring.hpo": hpo_scoring_claim(cfg)}, settings=settings
            )
        except Exception as exc:  # noqa: BLE001 - telemetry is never worth failing a run over
            _log.warning("scoring telemetry not recorded for run %s: %s", run_id, exc)
        hdr.finalize(status=status, **fields)

    first_error = next(iter(job_errors.values()), None) or ensemble_error
    if first_error is not None:
        # Re-raise the first failure so the CLI exits non-zero; the header already records the
        # combined status (FAILED or PARTIAL).
        raise first_error
    if status != "COMPLETED":
        # A run can now finish badly without anything having raised: every job's launch call
        # returned, and the cell audit is what found that a family produced nothing. There is no
        # exception to re-raise, so one is made here — otherwise the header would say FAILED while
        # the CLI exited zero, and every unattended caller (Composer, a shell script, the SDK)
        # would read the run as fine. The registry rows carry the detail; this only sets the exit.
        # Say "did not complete", not "produced nothing". A family here may be FAILED (no usable
        # cell) or PARTIAL (most cells fine, some errored), and `job_statuses` cannot tell them
        # apart — it holds one status per family, not the tallies behind it. Claiming the stronger
        # of the two sends an operator away from a run that mostly worked. The tally is one query
        # from here, so the message points at it rather than guessing.
        failed = sorted(f for f, s in job_statuses.items() if s != "COMPLETED")
        raise EngineError(
            f"run {run_id} finished {status}: {', '.join(failed)} did not complete "
            f"(per-family cell tallies in run_jobs.job_telemetry.$.cells)"
        )
    if cfg.output.ensure_bq_agent:
        try:
            from .bq_agent.client import ensure_registry_agent

            agent_reg = ensure_registry_agent(settings=settings)
            _log.info("registered BigQuery Conversational Agent: %s", agent_reg.agent_name)
        except Exception as exc:  # noqa: BLE001 - post-run agent registration must not fail completed forecast
            _log.warning("ensure_bq_agent did not complete for run %s: %s", run_id, exc)
    _log.info("run %s done: status=%s", run_id, status)
    _log_console_summary(run_id, settings)
    return run_id


def _log_console_summary(run_id: str, settings: Settings) -> None:
    """Log best-effort clickable Google Cloud Console links for ``run_id`` and the Registry."""
    try:
        from .bq_agent.console_urls import build_registry_console_urls
        from .bq_agent.rest import resolve_project_number
        from .registry.jobs import read_run_jobs

        job_rows: list[dict[str, object]] = []
        try:
            job_rows = read_run_jobs(run_id, settings=settings)
        except Exception:  # noqa: BLE001 - unit-test mocks may not populate run_jobs
            job_rows = []

        links = build_registry_console_urls(
            project_id=settings.project_id,
            project_number=resolve_project_number(
                settings.project_id, warehouse_uri=settings.warehouse_uri
            ),
            dataset_id=settings.registry_dataset_id,
            region=settings.region,
            run_id=run_id,
            warehouse_uri=settings.warehouse_uri,
            job_rows=job_rows,
            include_service_hubs=False,
        )
        _log.info("console registry dataset: %s", links.dataset_url)
        _log.info(
            "console BigQuery Studio Agents Hub (%s): %s",
            links.agent_id,
            links.bq_agents_url,
        )
        _log.info("console Knowledge Catalog glossary: %s", links.glossary_url)
        for job_link in links.by_category("compute"):
            _log.info("console %s: %s", job_link.label, job_link.url)
    except Exception as exc:  # noqa: BLE001 - console link logging must never affect run completion
        _log.debug("Skipping console link summary for run %s: %s", run_id, exc)


def _emit_airflow(
    cfg: RunConfig, config_uri: str, *, out_path: str | None = None, with_retry: bool = False
) -> str:
    """Render this run's Airflow DAG to a local file and return the path (offline — touches no GCP).

    The "emit" verb: resolves the run's DAG and renders it to a standalone ``dag_<run_id>.py``
    (`airflow_emit.emit_airflow_dag`) whose tasks load the config from ``config_uri`` — the same
    ``--config``/``--config-uri`` value passed in, embedded verbatim. Pass a ``gs://``
    ``--config-uri`` (a staged config, digest == run_id) to emit a DAG a Composer environment can
    run directly; a local ``--config`` path emits a DAG suitable for local parse/compile checks and
    inspection. ``out_path`` overrides the default ``./dag_<run_id>.py`` destination. Writing is the
    only side effect.

    ``with_retry`` adds the repair node (``--with-retry``), off by default so the same emit command
    keeps producing the same DAG it always has. It stays an argument here rather than a config field
    because every config field feeds the ``run_id`` digest: "repair automatically" and "repair by
    hand" must be the same run, not two.
    """
    from pathlib import Path

    from .airflow_emit import emit_airflow_dag

    run_id = make_run_id(cfg)
    source = emit_airflow_dag(cfg, config_uri, with_retry=with_retry)
    out = Path(out_path) if out_path else Path(f"dag_{run_id}.py")
    out.write_text(source, encoding="utf-8")
    return str(out)


def _print_probe_report(report: ProbeReport) -> None:
    """Print a `ProbeReport` as one compact per-family table — one job or a whole run, same shape.

    A header line (``run <id>  status=…  escalated=…  disagreement=…``) then one row per family:
    ``family · runtime · registry · native · verdict · n_done/n_expected · detail``. Written to
    stdout (not the logger) because the report *is* the ``--probe`` verb's output — it must show
    regardless of the log level — and it stays plain text (no plots, no colour) so it reads
    identically in a terminal, a notebook, or a Composer task log.
    """
    row_fmt = "  %-14s %-8s %-10s %-10s %-17s %-9s %s"
    print(
        f"run {report.run_id}  status={report.status}  "
        f"escalated={report.escalated}  disagreement={report.disagreement}"
    )
    print(row_fmt % ("family", "runtime", "registry", "native", "verdict", "done/exp", "detail"))
    for fv in report.families:
        expected = fv.n_expected if fv.n_expected is not None else "?"
        print(
            row_fmt
            % (
                fv.family,
                fv.runtime or "-",
                fv.registry_status or "-",
                fv.native_state or "-",
                fv.verdict,
                f"{fv.n_done}/{expected}",
                fv.detail or "",
            )
        )


def _print_cancel_report(report: CancelReport) -> None:
    """Print a `CancelReport` — the blast-radius preview, then (if executed) the per-family outcome.

    A no-``--force`` call is a **preview only**: it lists what *would* stop and what data is kept,
    then a "Confirm with --force" line. With ``--force`` it also prints each family's outcome and
    the run's rolled-up header status. Written to stdout (not the logger): the report *is* the
    ``--cancel`` verb's output and must show regardless of log level.

    **After executing, the headline counts what actually stopped, not what the plan intended to
    stop.** A per-engine cancel can fail — an unreachable job handle, a job that reached a terminal
    state between the plan and the call — and the per-family lines below already say "NOT
    cancelled". A headline still reporting ``n_cancellable`` contradicted the table printed three
    lines under it, which is the reading that gets believed because it comes first.
    """
    plan = report.plan
    if report.executed:
        n_stopped = sum(1 for oc in report.outcomes if oc.cancelled)
        head = (
            f"Cancelled run {report.run_id}: {n_stopped} of {plan.n_cancellable} "
            f"in-flight job(s) stopped"
        )
    else:
        head = f"Cancel run {report.run_id}: {plan.n_cancellable} in-flight job(s) will be stopped"
    print(f"{head}; partial results are RETAINED")
    row_fmt = "  %-14s %-16s %-10s %s"
    print(row_fmt % ("family", "runtime", "status", "effect"))
    for item in plan.items:
        print(row_fmt % (item.family, item.runtime or "-", item.registry_status or "-", item.note))
    if plan.ensemble_suppressed:
        print("  note: the ensemble node is suppressed because a base family is cancelled")
    if not report.executed:
        print("Confirm with --force (CLI) / confirm=True (SDK) to stop these jobs.")
        return
    print(f"actor={report.actor}  reason={report.reason or '-'}  header={report.header_status}")
    for oc in report.outcomes:
        state = "cancelled" if oc.cancelled else "NOT cancelled"
        print(f"  {oc.family:<14} {state:<14} {oc.detail}")


def _print_settle_report(report: SettleReport) -> None:
    """Print a `SettleReport` — the plan (always), then (if executed) what each row ended up as.

    The plan block is `probes.settle.format_settle_plan` verbatim rather than a second rendering of
    the same fields: a preview an operator reads before confirming, and the record of what was
    confirmed, must not be able to disagree about what the plan said.

    **After executing, the headline counts rows whose status was actually re-read as the settled
    one.** A settle UPDATE carries a terminal-status guard, so a job that finished on its own
    between the probe and the write keeps its own status and the statement silently touches
    nothing. `SettleOutcome.final_status` is the re-read truth; the headline agrees with it.
    """
    from .probes.settle import format_settle_plan

    print(format_settle_plan(report.plan))
    if not report.executed:
        print("Confirm with --force (CLI) / yes=True (SDK) to write these rows.")
        return
    n_settled = sum(1 for oc in report.outcomes if oc.settled)
    print(
        f"Settled {n_settled} of {report.plan.n_settleable} job row(s); "
        f"actor={report.actor}  reason={report.reason or '-'}"
    )
    for oc in report.outcomes:
        state = "settled" if oc.settled else "NOT settled"
        print(f"  {oc.family:<16} {state:<12} final={oc.final_status or '-':<10} {oc.detail}")
    if report.header_hint:
        print(f"  {report.header_hint}")


def _print_retry_report(report: RetryReport) -> None:
    """Print a `RetryReport` — the decision table (always), then what was launched (if executed).

    The plan block is `retry_run.format_retry_plan` verbatim, for the same reason settle prints
    `format_settle_plan` verbatim: the preview an operator read before confirming and the record of
    what they confirmed must not be two renderings that can disagree.

    A confirmed call that had nothing submittable is reported as ``executed=False`` and prints the
    plan and no launch line — that is not a failure, it is the correct answer for a run whose every
    remaining gap is a `SKIP_*`, and dressing it up as a launch would be the misleading version.
    """
    from .retry_run import format_retry_plan

    print(format_retry_plan(report.plan))
    if not report.executed:
        if report.plan.submittable:
            print("Confirm with --force (CLI) / confirm=True (SDK) to submit this repair.")
        return
    outcome = report.outcome
    launched = ", ".join(outcome.families) if outcome and outcome.families else "-"
    print(
        f"Submitted repair of run {report.run_id}: families={launched}  "
        f"actor={report.actor}  reason={report.reason or '-'}"
    )
    for family, exc in sorted((outcome.errors if outcome else {}).items()):
        print(f"  {family:<16} FAILED to launch: {exc}")


def _main(argv: list[str] | None = None) -> None:
    """CLI: ``main (--config …|--config-uri …|--run-id …) [--dry-run|--stage-only|--probe|…]``."""
    import argparse

    from .config import load_config_uri
    from .errors import configure_cli_logging, require_extra

    configure_cli_logging()

    p = argparse.ArgumentParser(prog="main", description="Run a forecast (Spark + BigQuery).")
    # Where the config comes from. A local path (--config, the interactive UX), a gs:// URI
    # (--config-uri, what the emitted portable "main" command references — the staged config, digest
    # == run_id), or the registry itself (--run-id, for an operator who inherited a broken run and
    # has its id but not its file). Exactly one is required. They are three ways to *obtain* the
    # config, not three ways to run: every verb below plans from a config either way.
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", help="path to the run config JSON")
    src.add_argument("--config-uri", help="gs:// (or local) URI of a staged run config JSON")
    src.add_argument(
        "--run-id",
        help="read the config back out of an existing run's registry header (with --retry)",
    )
    src.add_argument(
        "--auto",
        action="store_true",
        help=(
            "synthesize a glass-box RunConfig via the Auto-Forecaster "
            "(tier=first_light|wide_field|deep_sky|deep_field)"
        ),
    )
    p.add_argument(
        "--table",
        default="source_series_wide_native",
        help="with --auto: BigQuery source table or local CSV/Parquet path",
    )
    p.add_argument(
        "--benchmark",
        default=None,
        help="with --auto: synthetic DGP benchmark name (e.g. dgp_01_smooth_seasonal)",
    )
    p.add_argument(
        "--horizon",
        type=int,
        default=14,
        help="with --auto: forecast horizon H in native frequency steps (default: 14)",
    )
    p.add_argument(
        "--tier",
        default="wide_field",
        choices=[
            "first_light",
            "wide_field",
            "deep_sky",
            "deep_field",
            "glimpse",
            "starlight",
            "survey",
        ],
        help="with --auto: observational exposure tier (default: wide_field)",
    )
    p.add_argument(
        "--where",
        default="auto",
        choices=["auto", "local", "bigquery", "cloud_cpu", "cloud_all"],
        help="with --auto: execution sandbox envelope (default: auto)",
    )
    p.add_argument(
        "--goal",
        default="accuracy",
        choices=["accuracy", "probabilistic", "service_level", "fast"],
        help="with --auto: optimization objective (default: accuracy)",
    )
    p.add_argument(
        "--autofocus",
        action="store_true",
        help=(
            "with --auto: enable bounded iterative autofocus refinement "
            "(default max_autofocus_passes=1)"
        ),
    )
    p.add_argument(
        "--autofocus-mode",
        default="dag",
        choices=["dag", "linear"],
        help="with --auto --autofocus: multi-branch 'dag' or single-path 'linear' (default: dag)",
    )
    p.add_argument(
        "--max-passes",
        type=int,
        default=None,
        help="with --auto --autofocus: maximum total passes including Pass 1 (e.g. 3)",
    )
    p.add_argument(
        "--max-autofocus-passes",
        type=int,
        default=1,
        help="with --auto --autofocus: maximum refinement passes after Pass 1 (default: 1)",
    )
    p.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="with --auto: optional hard wall-clock budget in minutes",
    )
    p.add_argument(
        "--max-wall-clock-minutes",
        type=float,
        default=None,
        help="with --auto: optional hard wall-clock budget in minutes",
    )
    p.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help="with --auto: optional cloud spend ceiling in USD",
    )
    p.add_argument(
        "--decision-metric",
        default=None,
        help="with --auto: pin a specific decision metric (e.g. wape, mase, rmse)",
    )
    p.add_argument(
        "--n-folds",
        type=int,
        default=None,
        help="with --auto: pin expanding-window backtest fold count",
    )
    p.add_argument(
        "--baselines",
        default="auto",
        help="with --auto: baseline anchor policy ('auto', 'none', or comma-separated models)",
    )
    p.add_argument(
        "--holidays",
        default=None,
        help="with --auto: comma-separated ISO country codes for holiday features (e.g. US,GB)",
    )
    p.add_argument(
        "--allowed-families",
        default=None,
        help="with --auto: comma-separated model families to allow (e.g. statistical,ml)",
    )
    p.add_argument(
        "--models",
        default=None,
        help="with --auto: comma-separated exact model shortlist to pin",
    )
    p.add_argument(
        "--include-models",
        default=None,
        help="with --auto: comma-separated models to union into the tier shortlist",
    )
    p.add_argument(
        "--exclude-models",
        default=None,
        help="with --auto: comma-separated models to remove from the tier shortlist",
    )
    p.add_argument(
        "--init-config",
        help=(
            "with --auto: write synthesized RunConfig JSON to this path, print rationale, and exit"
        ),
    )
    verbs = p.add_mutually_exclusive_group()
    verbs.add_argument(
        "--dry-run", action="store_true", help="resolve + estimate fanout offline; touch no GCP"
    )
    verbs.add_argument(
        "--stage-only",
        action="store_true",
        help="stage artifacts to GCS + emit the runnable command + manifest; do not submit",
    )
    verbs.add_argument(
        "--emit-airflow",
        action="store_true",
        help="render this run's Airflow DAG to a local dag_<run_id>.py; touch no GCP",
    )
    verbs.add_argument(
        "--quota",
        action="store_true",
        help="read this run's capacity meters in every candidate region and report what they "
        "allow, what they would clamp, and what a quota increase would buy in wall clock; "
        "reads only, launches nothing",
    )
    verbs.add_argument(
        "--probe",
        action="store_true",
        help="registry-first reconciled status of this config's run; escalate incomplete/stale "
        "jobs to their runtime; touch no runtime if the run is already terminal",
    )
    verbs.add_argument(
        "--cancel",
        action="store_true",
        help="stop this config's in-flight jobs and finalize the registry to CANCELLED; without "
        "--force this only PREVIEWS the blast radius and stops nothing",
    )
    verbs.add_argument(
        "--settle",
        action="store_true",
        help="repair this run's stale job rows from the probe's own verdicts (a probe that "
        "writes); without --force this only PREVIEWS what would be written",
    )
    verbs.add_argument(
        "--retry",
        action="store_true",
        help="classify what this run failed to produce and re-submit only the models that could "
        "still succeed; without --force this only PREVIEWS the decision table and launches "
        "nothing",
    )
    p.add_argument(
        "--job",
        help="with --probe/--cancel/--settle: narrow to one family "
        "(statistical/ml/deep_learning/native/ensemble)",
    )
    p.add_argument(
        "--reason",
        help="with --cancel/--settle/--retry --force: free-text reason recorded in the audit trail",
    )
    p.add_argument(
        "--feasibility",
        action="store_true",
        help="with --dry-run: read the source panel's per-series observation counts and report the "
        "fits behind the cells, the achieved-fold cohorts, and the min_train the panel supports; "
        "reads only, launches nothing",
    )
    p.add_argument(
        "--emit-out",
        help="where to write the emitted DAG (default: ./dag_<run_id>.py); implies --emit-airflow",
    )
    p.add_argument(
        "--with-retry",
        action="store_true",
        help="include the repair node in the emitted DAG: after the families finish it re-submits "
        "the cells they failed to produce, so the ensemble blends those too. Barrier ensembles "
        "only (a microbatch ensemble has already drained by then); with --emit-airflow",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="acknowledge re-running an already-run config (shapes the exists-vs-new guidance)",
    )
    p.add_argument(
        "--ignore-unavailable-models",
        action="store_true",
        help="filter the config's models list to those whose optional Python packages are "
        "installed in the current environment",
    )
    ns = p.parse_args(argv)

    # The two verbs whose help says "touch no GCP" are the only ones a core-only install can serve
    # (`--feasibility` turns the plan into a BigQuery read). Everything else reaches the registry or
    # a runtime, so name the extra here, before a `gs://` config or a registry lookup trips over a
    # bare ``ModuleNotFoundError`` further in.
    offline_verb = (
        (ns.dry_run and not ns.feasibility)
        or ns.emit_airflow
        or bool(ns.emit_out)
        or (ns.auto and (bool(ns.init_config) or bool(ns.benchmark) or ns.where == "local"))
    )
    if not offline_verb:
        require_extra("gcp", purpose="Every `main` verb except --dry-run and --emit-airflow")

    if ns.auto:
        from pathlib import Path

        from .auto import build_config as build_auto_config
        from .sdk import Forecaster

        def _csv_list(val: str | None) -> list[str] | None:
            if not val:
                return None
            return [item.strip() for item in val.split(",") if item.strip()]

        data_source: object = ns.table
        future_df_auto: object = None
        horizon_val: int | None = ns.horizon
        if ns.benchmark:
            from .benchmarks import load_benchmark

            ds_bench = load_benchmark(ns.benchmark)
            data_source = ds_bench.df
            future_df_auto = ds_bench.future_df if not ds_bench.future_df.empty else None
            if "--horizon" not in (argv or []):
                horizon_val = ds_bench.spec.horizon
        else:
            table_path = Path(str(ns.table))
            if table_path.is_file():
                import pandas as pd

                data_source = (
                    pd.read_parquet(table_path)
                    if table_path.suffix.lower() == ".parquet"
                    else pd.read_csv(table_path)
                )

        baselines_arg: str | list[str] | None = ns.baselines
        if isinstance(baselines_arg, str) and "," in baselines_arg:
            baselines_arg = _csv_list(baselines_arg)

        bp = build_auto_config(
            data_source,  # type: ignore[arg-type]
            future_df=future_df_auto,  # type: ignore[arg-type]
            horizon=horizon_val,
            tier=ns.tier,
            where=ns.where,
            goal=ns.goal,
            allowed_families=_csv_list(ns.allowed_families),
            models=_csv_list(ns.models),
            include_models=_csv_list(ns.include_models),
            exclude_models=_csv_list(ns.exclude_models),
            baselines=baselines_arg,
            holidays=_csv_list(ns.holidays),
            decision_metric=ns.decision_metric,
            n_folds=ns.n_folds,
            max_minutes=ns.max_minutes,
            max_wall_clock_minutes=ns.max_wall_clock_minutes,
            max_usd=ns.max_usd,
            only_available_models=ns.ignore_unavailable_models or ns.where == "local",
        )
        print(bp.explain())
        written_auto_cfg: str | None = None
        if ns.init_config:
            written_auto_cfg = str(bp.to_file(ns.init_config))
            _log.info("wrote synthesized RunConfig JSON: %s", written_auto_cfg)
            if not (ns.emit_airflow or ns.emit_out):
                return
        if ns.emit_airflow or ns.emit_out:
            max_p = (
                int(ns.max_passes)
                if ns.max_passes is not None
                else max(2, int(ns.max_autofocus_passes) + 1)
            )
            default_dag_path = (
                f"dag_autofocus_{bp.run_id}.py" if ns.autofocus else f"dag_{bp.run_id}.py"
            )
            out_dag_path = ns.emit_out or default_dag_path
            bp.emit_airflow_dag(
                written_auto_cfg,
                out_path=out_dag_path,
                autofocus=bool(ns.autofocus),
                autofocus_mode=ns.autofocus_mode,
                max_passes=max_p,
                with_retry=ns.with_retry,
            )
            _log.info("wrote Airflow DAG: %s", out_dag_path)
            return
        if ns.autofocus and not ns.dry_run and not ns.feasibility:
            f_auto = Forecaster.auto(
                data_source,
                future_df=future_df_auto,  # type: ignore[arg-type]
                horizon=horizon_val,
                tier=ns.tier,
                where=ns.where,
                goal=ns.goal,
                allowed_families=_csv_list(ns.allowed_families),
                models=_csv_list(ns.models),
                include_models=_csv_list(ns.include_models),
                exclude_models=_csv_list(ns.exclude_models),
                baselines=baselines_arg,
                holidays=_csv_list(ns.holidays),
                decision_metric=ns.decision_metric,
                n_folds=ns.n_folds,
                autofocus=True,
                autofocus_mode=ns.autofocus_mode,
                max_passes=ns.max_passes,
                max_autofocus_passes=ns.max_autofocus_passes,
                max_minutes=ns.max_minutes,
                max_wall_clock_minutes=ns.max_wall_clock_minutes,
                max_usd=ns.max_usd,
                execute=True,
            )
            print(f_auto.autofocus_ledger_df().to_string(index=False))
            bv_df = f_auto.baseline_value_df()
            if not bv_df.empty:
                print("\nBaseline Value Ladder:")
                print(bv_df.to_string(index=False))
            pa_df = f_auto.practitioner_assessment_df()
            if not pa_df.empty:
                print("\nPractitioner Trust & Evidence Assessment:")
                print(pa_df.to_string(index=False))
            return
        cfg = bp.config
    elif ns.run_id:
        # Restricted to --retry on purpose. The other verbs already reach a run through its config's
        # digest, so an id would be a convenience there; here it is the *only* way in for an
        # operator who was handed an id and nothing else, which is the case the flag exists for.
        if not ns.retry:
            p.error("--run-id is only supported with --retry; other verbs take --config")
        from .retry_run import config_for_run

        cfg = config_for_run(ns.run_id)
    else:
        cfg = load_config_uri(ns.config or ns.config_uri)
    if ns.ignore_unavailable_models:
        cfg = cfg.with_available_models()
    if ns.emit_airflow or ns.emit_out:
        out = _emit_airflow(
            cfg, ns.config or ns.config_uri, out_path=ns.emit_out, with_retry=ns.with_retry
        )
        _log.info("wrote Airflow DAG: %s", out)
        return
    if ns.stage_only:
        result = launch_plan.stage_run(cfg, force=ns.force)
        _log.info("staged: %s", result.run_id)
        return
    if ns.quota:
        from .dag import gpu_usefulness_report, plan_dag
        from .quota import report_for_run

        for line in report_for_run(cfg):
            _log.info("%s", line)
        # A device that will be billed and barely used is a cost finding, so it belongs next to the
        # quota numbers rather than only in the submit log.
        for line in gpu_usefulness_report(cfg, plan_dag(cfg).jobs):
            _log.warning("%s", line)
        return
    if ns.probe:
        from .probes.reconcile import probe_run

        report = probe_run(make_run_id(cfg), job=ns.job)
        _print_probe_report(report)
        return
    if ns.cancel:
        from .probes.cancel import cancel_run

        # --force is the cancel confirmation gate: without it, cancel_run only previews the blast
        # radius and stops nothing (the "never implicit" rule, §7.1).
        cancel_report = cancel_run(
            make_run_id(cfg), job=ns.job, confirm=ns.force, reason=ns.reason or ""
        )
        _print_cancel_report(cancel_report)
        return
    if ns.settle:
        from .probes.settle import settle_run

        # --force is settle's confirmation gate too. The CLI spells every confirmation `--force`;
        # the SDK deliberately does not (`yes=`, not `confirm=`) because settle repairs a status
        # field in our own registry rather than stopping running work in the cloud.
        settle_report = settle_run(
            make_run_id(cfg), job=ns.job, yes=ns.force, reason=ns.reason or ""
        )
        _print_settle_report(settle_report)
        return
    if ns.retry:
        from .retry_run import retry_run

        # `--force` is the retry confirmation gate as well, which makes the flag quadruple-purposed
        # (cancel, settle, retry, and `run`'s COMPLETED short-circuit). Deliberate: the CLI spells
        # every confirmation the same way so an operator never has to remember which verb wants
        # which word. It is emphatically *not* `run`'s force — that one re-runs a finished run
        # wholesale, which is the opposite of a targeted repair — so this path never reaches `run`.
        retry_report = retry_run(cfg, confirm=ns.force, reason=ns.reason or "")
        _print_retry_report(retry_report)
        return
    # `--feasibility` implies the plan verb, the way `--emit-out` implies `--emit-airflow`. It is a
    # planning question, and a flag whose name promises a report must never be the thing that
    # launched a run because it was passed without `--dry-run`.
    dry_run = ns.dry_run or ns.feasibility
    run_id = run(cfg, dry_run=dry_run, force=ns.force)
    _log.info("%s: %s", "planned" if dry_run else "submitted", run_id)
    # After the plan, not instead of it: the plan is the offline answer and stands on its own, and
    # the feasibility read is the optional extra that costs a query. Kept out of `run` so
    # `plan_run` stays GCP-free for every other caller.
    if ns.feasibility:
        for line in launch_plan.feasibility_report(cfg):
            _log.info("%s", line)


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    _main()
