"""The task callables an emitted Airflow DAG invokes — one thin wrapper per DAG node.

`airflow_emit` renders a ``dag_<run_id>.py`` whose every task is a ``PythonOperator`` pointing at a
callable here; this module is the seam between Airflow's scheduler and the *same* run building
blocks `main.run` uses locally. Each task re-derives everything it needs from the staged config URI
(`config.load_config_uri`) and the ``SF_*`` environment, so the DAG file carries no state beyond
that URI — a run is reproducible from its config alone, on Composer exactly as locally (no forked
logic).

The node set mirrors `dag.plan_dag`:

* ``begin_run`` — ensure the registry tables exist and write the run header (RUNNING).
* ``run_family`` / ``run_native`` — run one model family on its resolved runtime, each
  **self-owning its own ``run_jobs`` row** (via `job_launch.launch_family_job` /
  `job_launch.launch_native_job`, which wrap the launch in `registry.lifecycle.run_job`) — so the
  per-job trace and wall-clock are byte-identical to a live `main.run`, and a concurrent
  (microbatch) ensemble can watch the rows flip in real time.
* ``retry_families`` — the optional repair node (barrier DAGs only), which classifies what the
  families failed to produce and re-submits the part of it that can still succeed.
* ``run_ensemble`` — the ensemble node, ``barrier`` (post-join) or ``microbatch`` (concurrent, its
  cross-process stop-signal polling ``run_jobs`` for base-family completion).
* ``create_ray_cluster`` / ``delete_ray_cluster`` (and the Dataproc-cluster pair) — the shared
  ephemeral-cluster bracket for a run with several ephemeral Ray (or Spark-cluster) families, the
  DAG-task form of `shared_clusters.shared_ray_cluster` / ``shared_spark_cluster`` split into
  create/delete. One task pair either way, but the Dataproc one manages a cluster **per hardware
  kind** (one worker machine type per cluster), so its XCom is a dict where Ray's is a pair.
* ``finalize_run`` — read every family's ``run_jobs`` outcome and finalize the header with the
  combined run status (the DAG's terminal join, ``trigger_rule="all_done"``).

Imports stay lazy inside each function so importing this module (which the DAG file does at parse
time, on every scheduler heartbeat) never pulls the GCP/engine extras. The one module-level import
is the logger factory: `errors` is stdlib-only, and a logger created at import time is the one a log
handler configured against this package can actually find.
"""

from __future__ import annotations

from typing import Any

from .errors import get_logger

_log = get_logger(__name__)

# A family/ensemble ``run_jobs`` row is "done" once it reaches one of these; a row still RUNNING (or
# absent) when finalize reads it means the task died before finalizing, which the run counts as
# FAILED. The same set is the microbatch ensemble's cross-process "base family finished" signal.
# CANCELLED counts as done (a stopped job won't produce more) so a drained ensemble stops waiting.
_TERMINAL_STATUSES = frozenset({"COMPLETED", "FAILED", "PARTIAL", "CANCELLED"})


def _xcom_cluster(ti: Any, task_id: str) -> tuple[str, str] | None:
    """Pull a shared cluster's ``[name, region]`` from an upstream create task's XCom, or ``None``.

    The create-cluster task returns ``[name, region]`` (a capacity failover may have moved the
    cluster off the deployment region, so the region is discovered at create time, not emit time).
    Returns ``None`` when there is no task instance (a direct unit call) or the create task did not
    run (no shared cluster for this run) — in which case the family self-provisions as usual.
    """
    if ti is None:
        return None
    value = ti.xcom_pull(task_ids=task_id)
    if not value:
        return None
    return (value[0], value[1])


def _xcom_spark_clusters(ti: Any) -> dict[str, tuple[str, str]] | None:
    """Pull the shared Dataproc clusters ``{hardware: (name, region)}`` from XCom, or ``None``.

    The Dataproc counterpart of `_xcom_cluster`, keyed rather than a single pair because a run's
    cluster families split across one cluster per hardware kind (`shared_clusters
    .shared_spark_inputs`). XCom round-trips through JSON, so the create task's ``[name, region]``
    lists come back as lists; they are normalized to tuples here so callers see the same shape the
    local path yields.
    """
    if ti is None:
        return None
    value = ti.xcom_pull(task_ids="create_spark_cluster")
    if not value:
        return None
    return {hardware: (pair[0], pair[1]) for hardware, pair in value.items()}


def begin_run(config_uri: str) -> str:
    """Open the run: ensure the registry tables exist, then write the header RUNNING; return run_id.

    The owner-mode entry half of `registry.lifecycle.run_header`, split out so the DAG can write
    the header up front and finalize it in a separate task process (`finalize_run`). Idempotent:
    re-running the
    same config re-derives the same ``run_id`` and appends a fresh header row (latest wins),
    matching the local re-run behavior.

    The DAG's first task, so it is also where the run is refused if a model cannot honour its
    authored `model_params`, or if the hardware plan is incoherent (`dag.preflight`) — before any
    family task provisions anything.
    """
    from .config import load_config_uri
    from .dag import preflight
    from .registry.header import write_header
    from .registry.ids import make_run_id
    from .registry.tables import ensure_tables
    from .settings import Settings

    cfg = load_config_uri(config_uri)
    preflight(cfg)
    run_id = make_run_id(cfg)
    settings = Settings.resolve()
    ensure_tables(cfg, settings=settings)
    write_header(cfg, run_id, settings=settings)
    return run_id


def run_family(config_uri: str, family: str, ti: Any = None) -> None:
    """Run one Python family's job on its resolved runtime (the call `main.run` makes per family).

    Re-plans the run's DAG from the staged config (`dag.plan_dag`), selects this ``family``'s
    `dag.FamilyJob`, and dispatches through `job_launch.launch_family_job` — which opens the
    family's ``run_jobs`` row (RUNNING → terminal + wall-clock), maps its deterministic ``job_key``
    to the platform job id, and submits to the family's runtime submitter in contributor mode (the
    shared header is owned by `begin_run`/`finalize_run`). When the run shares an ephemeral cluster,
    the ``(name, region)`` is pulled from the create-cluster task's XCom and threaded in; a family
    that does not share one self-provisions.
    """
    from . import job_launch
    from .config import load_config_uri
    from .dag import plan_dag
    from .errors import ConfigError
    from .registry.ids import make_run_id
    from .settings import Settings

    cfg = load_config_uri(config_uri)
    run_id = make_run_id(cfg)
    settings = Settings.resolve()
    run_dag = plan_dag(cfg)
    job = next((j for j in run_dag.python_jobs if j.family == family), None)
    if job is None:
        raise ConfigError(f"run_family: no Python family {family!r} in run {run_id}")
    job_launch.launch_family_job(
        cfg,
        job,
        run_id,
        settings,
        ray_cluster=_xcom_cluster(ti, "create_ray_cluster"),
        spark_cluster=_xcom_spark_clusters(ti),
    )


def run_native(config_uri: str) -> None:
    """Run the BigQuery-native family's job inline (the same call `main.run` makes for native).

    Selects the run's native `dag.FamilyJob` and dispatches through `job_launch.launch_native_job`,
    which opens the native ``run_jobs`` row and runs the BigQuery engine in contributor mode under
    the shared header. Raises `errors.ConfigError` if the config has no native models (the DAG would
    not have emitted this task).
    """
    from . import job_launch
    from .config import load_config_uri
    from .dag import plan_dag
    from .errors import ConfigError
    from .registry.ids import make_run_id
    from .settings import Settings

    cfg = load_config_uri(config_uri)
    run_id = make_run_id(cfg)
    settings = Settings.resolve()
    job = plan_dag(cfg).native_job
    if job is None:
        raise ConfigError(f"run_native: run {run_id} has no BigQuery-native family")
    job_launch.launch_native_job(cfg, job, run_id, settings)


def retry_families(config_uri: str) -> str:
    """Repair what the base families failed to produce — the barrier DAG's optional retry node.

    The unattended form of the ``--retry --force`` verb, and *the same call*: it hands the config to
    `retry_run.retry_run` with ``confirm=True``, so the plan a DAG acts on is built by the one
    classifier an operator's preview would have shown them. There is no DAG-side reimplementation of
    the decision — a repair that ran on Composer and a repair an operator confirmed at a terminal
    read the same registry, classify with the same `retry_policy`, and submit the same models.

    The decision table (`retry_run.format_retry_plan`) goes to the task log verbatim, and a one-line
    summary is returned so Airflow's XCom carries what happened; a run with nothing repairable
    submits nothing and says so.

    **It never raises, and that is deliberate.** The node sits between the family join and the
    ensemble, so an exception here would skip an ensemble that would otherwise have run — a repair
    that fails would then cost the run more than not attempting one. A repair is best-effort by
    construction (`job_launch.RetryOutcome` already *returns* per-family failures rather than
    raising them), and nothing is hidden by swallowing the rest: the repair's own ``run_jobs`` rows
    carry its status and its ``job_telemetry.$.retry`` audit blob carries the table it acted on, so
    the record of the attempt outlives the task that made it.
    """
    from .config import load_config_uri
    from .retry_run import format_retry_plan, retry_run
    from .settings import Settings

    try:
        cfg = load_config_uri(config_uri)
        report = retry_run(
            cfg,
            confirm=True,
            reason="airflow retry node",
            settings=Settings.resolve(),
        )
    except Exception as exc:  # noqa: BLE001 - see the docstring: the ensemble must still run
        _log.exception("retry node: repair could not be attempted")
        return f"retry node: repair could not be attempted ({exc})"

    _log.info("retry node for run %s:\n%s", report.run_id, format_retry_plan(report.plan))
    if not report.executed or report.outcome is None:
        return f"retry node: nothing to repair in run {report.run_id}"
    repaired = ", ".join(report.outcome.families)
    if report.outcome.errors:
        failed = ", ".join(sorted(report.outcome.errors))
        _log.error("retry node: repair of run %s failed for %s", report.run_id, failed)
        return f"retry node: repaired {repaired}; still failing: {failed}"
    return f"retry node: repaired {repaired}"


def run_ensemble(config_uri: str) -> None:
    """Run the ensemble node — ``barrier`` (post-join) or ``microbatch`` (concurrent) per config.

    Dispatches through `job_launch.launch_ensemble_job`, which opens the ensemble's own ``run_jobs``
    row and blends the base predictions into the consensus pseudo-models. In ``microbatch`` mode the
    DAG runs this task **in parallel** with the base families (gated only on `begin_run`); its
    ``upstream_done`` predicate is the cross-process equivalent of the in-process ``base_done``
    event — it polls ``run_jobs`` (`registry.jobs.read_run_jobs`) and reports the base jobs finished
    once every base family has reached a terminal status, so the drain loop stops after its final
    ready-series pass. ``barrier`` mode ignores the predicate (the task already runs after the
    join).
    """
    from . import job_launch
    from .config import load_config_uri
    from .dag import plan_dag
    from .registry.ids import make_run_id
    from .registry.jobs import read_run_jobs
    from .settings import Settings

    cfg = load_config_uri(config_uri)
    run_id = make_run_id(cfg)
    settings = Settings.resolve()

    if cfg.compute.ensemble.mode == "microbatch":
        import time

        from .registry.header import header_status

        base_families = plan_dag(cfg).families  # every base family; excludes the ensemble node
        t_poll_start = time.monotonic()
        max_wait_s = float(getattr(cfg.compute, "batch_job_wait_seconds", None) or 86400.0)

        def upstream_done() -> bool:
            if time.monotonic() - t_poll_start >= max_wait_s:
                _log.warning(
                    "run_ensemble microbatch upstream_done timed out after %.0fs for run %s; "
                    "stopping drain loop.",
                    max_wait_s,
                    run_id,
                )
                return True
            try:
                hdr_raw = header_status(run_id, settings=settings)
            except Exception as _hdr_exc:  # noqa: BLE001 - best-effort header status guard
                _log.debug("run_ensemble header status check skipped: %s", _hdr_exc)
                hdr_raw = None
            if hdr_raw is not None:
                hdr_status = str(hdr_raw).upper()
                if hdr_status in _TERMINAL_STATUSES:
                    _log.info(
                        "run_ensemble microbatch upstream_done observed terminal header status "
                        "%s for run %s.",
                        hdr_status,
                        run_id,
                    )
                    return True
            rows = read_run_jobs(run_id, settings=settings)
            statuses = {r["family"]: r.get("status") for r in rows}
            return all(statuses.get(family) in _TERMINAL_STATUSES for family in base_families)

        job_launch.launch_ensemble_job(cfg, run_id, settings, upstream_done=upstream_done)
    else:
        job_launch.launch_ensemble_job(cfg, run_id, settings)


def finalize_run(config_uri: str) -> None:
    """Close the run: read every family's ``run_jobs`` outcome and finalize the header status.

    The DAG's terminal join (``trigger_rule="all_done"``, so it runs even when a family failed). The
    owner-mode exit half of `registry.lifecycle.run_header`, split out to a separate task: reads the
    per-job rows (`registry.jobs.read_run_jobs`), rolls them into the combined status
    (`job_outcome.combined_run_status` — the same roll-up `main.run` applies to the statuses it
    holds in hand), and stamps ``status`` + a whole-run ``runtime_seconds`` (the slowest
    parallel job's wall-clock) + the ``bq_models`` list onto the header
    (`registry.header.update_header`). Each family's own row was
    already finalized by its task, so this only reconciles the header the base jobs run *under*.
    """
    from .config import load_config_uri
    from .dag import plan_dag
    from .job_outcome import combined_run_status
    from .registry.header import update_header
    from .registry.ids import make_run_id
    from .registry.jobs import read_run_jobs
    from .settings import Settings

    cfg = load_config_uri(config_uri)
    run_id = make_run_id(cfg)
    settings = Settings.resolve()
    run_dag = plan_dag(cfg)

    rows = read_run_jobs(run_id, settings=settings)
    # Seed every planned family with None so failed/unstarted upstream cluster tasks never look
    # like an empty dict -> COMPLETED (P0-4).
    statuses: dict[str, str | None] = dict.fromkeys(run_dag.families)
    if run_dag.ensemble_enabled:
        statuses["ensemble"] = None
    for row in rows:
        statuses[str(row["family"])] = row.get("status")
    status = combined_run_status(statuses, ensemble_enabled=run_dag.ensemble_enabled)
    runtime_seconds = max((r.get("runtime_seconds") or 0.0 for r in rows), default=0.0)
    native = run_dag.native_job
    update_header(
        run_id,
        settings=settings,
        status=status,
        runtime_seconds=runtime_seconds,
        bq_models=list(native.models) if native else [],
    )
    out_cfg = getattr(cfg, "output", None)
    if status == "COMPLETED" and bool(getattr(out_cfg, "ensure_bq_agent", False)):
        try:
            from .bq_agent.client import ensure_registry_agent

            agent_reg = ensure_registry_agent(settings=settings)
            _log.info("registered BigQuery Conversational Agent: %s", agent_reg.agent_name)
        except Exception as exc:  # noqa: BLE001 - post-run agent registration must not fail completed DAG
            _log.warning("ensure_bq_agent did not complete for run %s: %s", run_id, exc)


def create_ray_cluster(config_uri: str) -> list[str]:
    """Provision the run's one shared ephemeral Ray cluster; return ``[name, region]`` for XCom.

    The create half of `shared_clusters.shared_ray_cluster`, split to a task. Sizes one cluster for
    the union of the run's ephemeral Ray families (`shared_clusters.shared_ray_inputs`) so each
    family submits its own
    failure-isolated job to it instead of colliding on the run-derived name. The region is returned
    alongside the name because a capacity failover may move the cluster off the deployment region;
    the family tasks and `delete_ray_cluster` read both from this task's XCom.
    """
    from . import ray_cluster, shared_clusters
    from .config import load_config_uri
    from .dag import plan_dag
    from .errors import ConfigError
    from .registry.ids import make_run_id
    from .settings import Settings

    cfg = load_config_uri(config_uri)
    run_id = make_run_id(cfg)
    settings = Settings.resolve()
    inputs = shared_clusters.shared_ray_inputs(plan_dag(cfg).python_jobs)
    if inputs is None:
        raise ConfigError(f"create_ray_cluster: run {run_id} has no shared Ray families")
    models, any_gpu, gpu_type = inputs
    name, region = ray_cluster.provision_shared_cluster(
        cfg, models=models, run_id=run_id, use_gpu=any_gpu, gpu_type=gpu_type, settings=settings
    )
    return [name, region]


def delete_ray_cluster(config_uri: str, ti: Any = None) -> None:
    """Tear down the run's shared ephemeral Ray cluster (``trigger_rule="all_done"`` in the DAG).

    The teardown half of `shared_clusters.shared_ray_cluster`, split to a task that always runs —
    so a family
    failure never leaks the cluster. Reads the ``[name, region]`` the create task returned via XCom;
    a no-op when there was none (nothing to tear down).
    """
    from . import ray_cluster
    from .settings import Settings

    cluster = _xcom_cluster(ti, "create_ray_cluster")
    if cluster is None:
        return
    ray_cluster.teardown_shared_cluster(cluster[0], cluster[1], Settings.resolve())


def create_spark_cluster(config_uri: str) -> dict[str, list[str]]:
    """Provision the run's shared ephemeral Dataproc cluster **per hardware kind**; return
    ``{hardware: [name, region]}`` for XCom.

    The Dataproc analog of `create_ray_cluster` — the create half of
    `shared_clusters.shared_spark_cluster`. Sizes a cluster for each hardware kind among the run's
    ephemeral ``spark_mode="cluster"`` families (`shared_clusters.shared_spark_inputs`) so each
    submits its own job to the right-sized one rather than racing to create and tear down a shared
    name. One cluster per kind because a Dataproc cluster has exactly one worker machine type — a
    mixed CPU/GPU run cannot be served by one, and serving it with one GPU cluster would put
    accelerators under the CPU families' work. Each value carries its own region, because a capacity
    failover may have moved one cluster and not the other.

    The creates run side by side and a failed fan-out cleans up after itself, because both come
    from the same function the local path uses (`shared_clusters.provision_spark_clusters`) — the
    idle-TTL reason for creating them together is written up there, and one implementation is the
    only way this surface and the local one stay honest about G1. What this task adds is the XCom
    shape: a tuple is not JSON, so each value is serialized as a ``[name, region]`` list for
    `delete_spark_cluster` to read back.

    Cleaning up a partial create *here* matters more than it does locally: a raising task pushes no
    XCom, so the downstream teardown would find nothing and the already-created cluster would bill
    on unnoticed. This task is the only place that can see it.
    """
    from . import shared_clusters
    from .config import load_config_uri
    from .dag import plan_dag
    from .errors import ConfigError
    from .registry.ids import make_run_id
    from .settings import Settings

    cfg = load_config_uri(config_uri)
    run_id = make_run_id(cfg)
    settings = Settings.resolve()
    inputs = shared_clusters.shared_spark_inputs(plan_dag(cfg).python_jobs)
    if inputs is None:
        raise ConfigError(
            f"create_spark_cluster: run {run_id} has no shared Dataproc-cluster families"
        )
    clusters = shared_clusters.provision_spark_clusters(
        cfg, inputs, run_id=run_id, settings=settings
    )
    return {hardware: [name, region] for hardware, (name, region) in clusters.items()}


def delete_spark_cluster(config_uri: str, ti: Any = None) -> None:
    """Tear down every shared ephemeral Dataproc cluster the run created
    (``trigger_rule="all_done"`` in DAG).

    The Dataproc analog of `delete_ray_cluster` — the teardown half of
    `shared_clusters.shared_spark_cluster`, always run so a family failure never leaks a cluster.
    Reads the ``{hardware: [name, region]}`` the create task returned via XCom; a no-op when there
    was none.

    Every entry is attempted even if one teardown raises, and the first error is re-raised only
    after the rest have been tried: bailing on the first failure would leak the cluster behind it,
    which is exactly the outcome this task exists to prevent.
    """
    from .dataproc_cluster import teardown_shared_cluster
    from .settings import Settings

    clusters = _xcom_spark_clusters(ti)
    if not clusters:
        return
    settings = Settings.resolve()
    first_error: Exception | None = None
    for name, region in clusters.values():
        try:
            teardown_shared_cluster(name, region, settings)
        except Exception as exc:  # noqa: BLE001 - keep tearing down; re-raised below
            _log.warning("shared Spark cluster teardown failed for %s (%s): %s", name, region, exc)
            first_error = first_error or exc
    if first_error is not None:
        raise first_error


def _apply_autofocus_proposal(
    prior_dict: dict[str, Any],
    proposal: dict[str, Any],
    *,
    run_suffix: str,
    prior_run_id: str,
) -> Any:
    """Turn a policy proposal dictionary into a validated `RunConfig` with cell borrowing."""
    from collections.abc import Mapping

    from .config import RunConfig

    next_raw = dict(prior_dict)
    next_raw["run_name"] = f"{prior_dict.get('run_name', 'auto')}-{run_suffix}"
    next_raw["models"] = list(proposal.get("models", prior_dict.get("models", [])))
    next_raw["model_params"] = dict(
        proposal.get("model_params", prior_dict.get("model_params", {}))
    )
    next_raw["features"] = dict(proposal.get("features", prior_dict.get("features", {})))
    if "output" in proposal:
        next_raw["output"] = dict(proposal["output"])
    if "ensemble" in proposal:
        next_raw["ensemble"] = dict(proposal["ensemble"])
    if "backtest" in proposal and isinstance(proposal["backtest"], Mapping):
        next_raw["backtest"] = dict(proposal["backtest"])
    if "hierarchy" in proposal and isinstance(proposal["hierarchy"], Mapping):
        next_raw["hierarchy"] = dict(proposal["hierarchy"])
    if "hpo" in proposal and isinstance(proposal["hpo"], Mapping):
        next_raw["hpo"] = dict(proposal["hpo"])
    comp = dict(next_raw.get("compute", {}))
    comp["reuse_prior_runs"] = True
    comp["reuse_from_run_id"] = prior_run_id
    next_raw["compute"] = comp
    return RunConfig.model_validate(next_raw)


def _json_score(val: Any) -> float | None:
    """Convert a score to an RFC 8259 JSON-safe float (``None`` for ``NaN``/``±inf``)."""
    import math

    if val is None:
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _parse_score(val: Any) -> float:
    """Parse an XCom score (``None`` or numeric) into a float (``NaN`` if absent/non-finite)."""
    import math

    if val is None:
        return float("nan")
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return fval if math.isfinite(fval) else float("nan")


def autofocus_pass_1(
    config_uri: str,
    *,
    tier: str = "wide_field",
    where: str = "auto",
    goal: str = "accuracy",
    autofocus_mode: str = "dag",
    max_passes: int = 3,
) -> dict[str, Any]:
    """Run Pass 1 of an `autofocus` tournament in Airflow and return branch proposals for XCom."""
    from .config import load_config_uri
    from .models import list_models
    from .policy.autofocus_dag import propose_autofocus_dag_branches
    from .policy.autofocus_rules import propose_autofocus_pass
    from .policy.panel_profiler import inspect_panel_for_auto
    from .sdk import Forecaster

    cfg = load_config_uri(config_uri)
    eff_where = where
    if eff_where == "auto":
        eff_where = "bigquery" if cfg.python_runtime == "bigquery" else "cloud_all"
    f_p1 = Forecaster.auto(
        cfg.data.source_table,
        base_config=cfg,
        tier=tier,
        where=eff_where,
        goal=goal,
        autofocus=False,
        execute=True,
    )
    session = f_p1.auto_session
    if session is None or not session.passes:
        return {
            "pass_1_run_id": f_p1.run_id,
            "pass_1_score": None,
            "pass_1_model": "naive_seasonal",
            "should_continue": False,
            "proposed_branches": {},
        }
    p1 = session.passes[0]
    prof = session.blueprint.profile or inspect_panel_for_auto(
        cfg.data.source_table, horizon=cfg.data.horizon
    )
    avail = list(list_models())
    p1_cfg_dict = p1.config.model_dump(mode="json")
    diag = dict(session.last_diagnostics_summary)
    proposed_branches: dict[str, dict[str, Any]] = {}
    if autofocus_mode == "linear":
        lin_prop = propose_autofocus_pass(
            prof,
            p1_cfg_dict,
            2,
            diag,
            tier=tier,
            where=eff_where,
            goal=goal,
            available_models=avail,
        )
        if lin_prop.get("mutations"):
            b_cfg = _apply_autofocus_proposal(
                p1_cfg_dict,
                lin_prop,
                run_suffix="p2",
                prior_run_id=p1.run_id,
            )
            proposed_branches["2"] = {
                "branch_id": "2",
                "branch_hypothesis": "linear_refinement",
                "config_dict": b_cfg.model_dump(mode="json"),
                "proposal": lin_prop,
            }
    else:
        dag_branches = propose_autofocus_dag_branches(
            prof,
            p1_cfg_dict,
            2,
            diag,
            tier=tier,
            where=eff_where,
            goal=goal,
            available_models=avail,
        )
        for idx, b_prop in enumerate(dag_branches, start=2):
            b_id = str(b_prop.get("pass_id", f"2{chr(63 + idx)}"))
            b_cfg = _apply_autofocus_proposal(
                p1_cfg_dict,
                b_prop,
                run_suffix=b_id.lower(),
                prior_run_id=p1.run_id,
            )
            proposed_branches[b_id] = {
                "branch_id": b_id,
                "branch_hypothesis": str(b_prop.get("branch_hypothesis", "branch")),
                "config_dict": b_cfg.model_dump(mode="json"),
                "proposal": b_prop,
            }
    return {
        "pass_1_run_id": p1.run_id,
        "pass_1_score": _json_score(p1.champion_score),
        "pass_1_model": p1.champion_model,
        "decision_metric": session.decision_metric,
        "tier": tier,
        "where": eff_where,
        "goal": goal,
        "autofocus_mode": autofocus_mode,
        "max_passes": max_passes,
        "should_continue": bool(p1.should_continue and proposed_branches),
        "pass_1_config_dict": p1_cfg_dict,
        "diagnostics_summary": diag,
        "proposed_branches": proposed_branches,
    }


def autofocus_branch(
    config_uri: str,
    branch_id: str,
    ti: Any = None,
    *,
    pass_1_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one Level-2 `autofocus` hypothesis branch (`2A`, `2B`, `2C`, or `2`) in Airflow."""
    import math

    from . import main as _main_mod
    from .config import RunConfig
    from .registry.ids import make_run_id
    from .review import review_run
    from .settings import Settings

    _ = config_uri
    state = pass_1_state
    if state is None and ti is not None:
        state = ti.xcom_pull(task_ids="autofocus_pass_1")
    if not state or not state.get("should_continue"):
        return {
            "branch_id": branch_id,
            "executed": False,
            "skipped_reason": "pass_1_early_stopped_or_absent",
        }
    branches = state.get("proposed_branches") or {}
    b_entry = branches.get(branch_id)
    if not b_entry:
        return {
            "branch_id": branch_id,
            "executed": False,
            "skipped_reason": "no_mutations_for_branch",
        }
    b_cfg = RunConfig.model_validate(b_entry["config_dict"])
    b_run_id = make_run_id(b_cfg)
    settings = Settings.resolve()
    _main_mod.run(b_cfg, settings=settings)
    rev = review_run(b_run_id, settings=settings)
    b_score = float("nan")
    b_model = rev.best_overall.model_type if rev.best_overall is not None else "naive_seasonal"
    if rev.best_overall is not None and rev.best_overall.score is not None:
        b_score = _parse_score(rev.best_overall.score)
    elif rev.models and rev.models[0].score is not None:
        b_score = _parse_score(rev.models[0].score)
        b_model = rev.models[0].model_type
    p1_score = _parse_score(state.get("pass_1_score"))
    beat_p1 = bool(
        math.isfinite(b_score) and (not math.isfinite(p1_score) or b_score < p1_score - 1e-6)
    )
    return {
        "branch_id": branch_id,
        "branch_hypothesis": b_entry.get("branch_hypothesis", ""),
        "executed": True,
        "run_id": b_run_id,
        "champion_model": b_model,
        "champion_score": _json_score(b_score),
        "beat_pass_1": beat_p1,
        "config_dict": b_entry["config_dict"],
        "proposal": b_entry.get("proposal", {}),
    }


def autofocus_synthesis(
    config_uri: str,
    ti: Any = None,
    *,
    pass_1_state: dict[str, Any] | None = None,
    branch_states: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Synthesize winning Level-2 branches (if >=2 improved) and apply the Champion Ratchet."""
    import math

    from . import main as _main_mod
    from .config import RunConfig
    from .policy.autofocus_dag import propose_autofocus_synthesis_pass
    from .policy.panel_profiler import inspect_panel_for_auto
    from .registry.ids import make_run_id
    from .review import review_run
    from .settings import Settings

    _ = config_uri
    state = pass_1_state
    if state is None and ti is not None:
        state = ti.xcom_pull(task_ids="autofocus_pass_1")
    if not state:
        return {"status": "NO_PASS_1_STATE"}

    b_list = branch_states
    if b_list is None and ti is not None:
        mode = str(state.get("autofocus_mode", "dag"))
        t_ids = (
            ["autofocus_pass_2"]
            if mode == "linear"
            else ["autofocus_branch_2a", "autofocus_branch_2b", "autofocus_branch_2c"]
        )
        b_list = [x for t_id in t_ids if (x := ti.xcom_pull(task_ids=t_id)) is not None]
    b_list = b_list or []

    champ_run_id = str(state["pass_1_run_id"])
    champ_pass_id = "1"
    champ_model = str(state.get("pass_1_model", "naive_seasonal"))
    champ_score = _parse_score(state.get("pass_1_score"))
    p1_score = champ_score

    branch_outcomes: list[dict[str, Any]] = []
    for b_res in b_list:
        if not b_res.get("executed"):
            continue
        b_sc = _parse_score(b_res.get("champion_score"))
        if math.isfinite(b_sc) and (not math.isfinite(champ_score) or b_sc < champ_score - 1e-6):
            champ_score = b_sc
            champ_run_id = str(b_res["run_id"])
            champ_pass_id = str(b_res["branch_id"])
            champ_model = str(b_res.get("champion_model", champ_model))
        if b_res.get("beat_pass_1"):
            prop = dict(b_res.get("proposal", {}))
            mut_acts = tuple(str(m.get("action", "refine")) for m in prop.get("mutations", []))
            branch_outcomes.append(
                {
                    "pass_id": str(b_res["branch_id"]),
                    "best_score": b_sc,
                    "pass1_score": p1_score,
                    "config_dict": dict(b_res.get("config_dict", {})),
                    "mutations_applied": mut_acts,
                }
            )

    max_passes = int(state.get("max_passes", 3))
    if len(branch_outcomes) >= 2 and max_passes >= 3:
        p1_cfg = RunConfig.model_validate(state["pass_1_config_dict"])
        prof = inspect_panel_for_auto(p1_cfg.data.source_table, horizon=p1_cfg.data.horizon)
        synth_prop = propose_autofocus_synthesis_pass(
            prof,
            state["pass_1_config_dict"],
            branch_outcomes,
            tier=str(state.get("tier", "wide_field")),
            where=str(state.get("where", "cloud_all")),
            goal=str(state.get("goal", "accuracy")),
        )
        if synth_prop.get("mutations"):
            s_cfg = _apply_autofocus_proposal(
                state["pass_1_config_dict"],
                synth_prop,
                run_suffix="p3-synth",
                prior_run_id=champ_run_id,
            )
            s_run_id = make_run_id(s_cfg)
            settings = Settings.resolve()
            _main_mod.run(s_cfg, settings=settings)
            rev = review_run(s_run_id, settings=settings)
            s_score = (
                _parse_score(rev.best_overall.score)
                if (rev.best_overall is not None and rev.best_overall.score is not None)
                else float("nan")
            )
            if math.isfinite(s_score) and (
                not math.isfinite(champ_score) or s_score <= champ_score + 1e-6
            ):
                champ_score = s_score
                champ_run_id = s_run_id
                champ_pass_id = "3"
                if rev.best_overall is not None:
                    champ_model = rev.best_overall.model_type

    delta_pct = (
        round(100.0 * (p1_score - champ_score) / max(1e-9, p1_score), 2)
        if math.isfinite(p1_score) and math.isfinite(champ_score) and p1_score > 1e-9
        else 0.0
    )
    return {
        "champion_run_id": champ_run_id,
        "champion_pass_id": champ_pass_id,
        "champion_model": champ_model,
        "champion_score": _json_score(champ_score),
        "delta_vs_pass1_pct": delta_pct,
        "n_winning_branches": len(branch_outcomes),
    }
