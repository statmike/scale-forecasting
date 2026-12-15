"""BigQuery dry-run source byte estimation, series lengths, and short-series feasibility."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from ..errors import ConfigError, MissingExtraError, get_logger, require_extra
from ..registry.tables import bigquery_client
from ..router import split_by_runtime
from .command_assembly import (
    assemble_commands as _assemble_commands,
)
from .command_assembly import (
    emit_plan as _emit_plan,
)
from .command_assembly import (
    lock_profile_source,
)
from .plan_types import (
    Idempotency,
    LaunchPlan,
)
from .plan_types import (
    check_idempotency as _check_idempotency,
)
from .plan_types import (
    plan as _plan,
)
from .plan_types import (
    resolve_infra as _resolve_infra,
)
from .plan_types import (
    template_uris as _template_uris,
)


def resolve_settings() -> Settings:
    """Resolve deployment Settings from SF_* environment variables."""
    from ..settings import Settings as _Settings

    return _Settings.resolve()


if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..commands import LaunchCommands
    from ..config import RunConfig
    from ..dag import DagNode
    from ..settings import Settings


_log = get_logger(__name__)


def _nodes_with_submit_attempts(
    nodes: Sequence[DagNode], run_id: str, *, force: bool, settings: Settings | None
) -> tuple[DagNode, ...]:
    """Re-stamp every node's ``job_key`` with the attempt a submit *right now* would use.

    `dag.plan_dag` is pure and therefore stamps attempt 1 on everything — "a planned identity has no
    history behind it". That is the right property for the DAG builder and the wrong string to hand
    a human. The emitted ``gcloud dataproc batches submit`` command carries the job key as the
    platform's own ``--batch`` id, so on any run that has already executed, pasting the emitted
    command is rejected with ``ALREADY_EXISTS`` — found 2026-09-22 by pasting one, which is the only
    way it could have been found: every offline test compares the emitted string to what the
    *submitter* would build from the same nodes, so both sides carried the same stale ``a1``.

    The history lookup lives here rather than in `dag` because `plan_run` and `stage_run` already
    consult the registry (`_check_idempotency`) while `plan_dag` must stay callable with no
    environment at all. Purity is preserved where it was load-bearing and paid for where it was not.

    ``depends_on`` is rewritten through the same map. Re-stamping the keys without it would leave
    the ensemble node depending on a family job id that no longer exists anywhere.

    The attempt is whatever the policy hands out, including the unforced-re-run case where that is
    the *existing* job's number rather than a fresh one — printing an id no submit would create
    would be a different lie in place of the old one.

    Best-effort, like everything else `plan_run` layers on top of the pure plan: if the registry
    cannot be reached the original attempt-1 nodes come back with a warning, because a stale
    suggestion is worth more than no plan at all — but it says so rather than looking authoritative.
    """
    from dataclasses import replace

    from ..registry.ids import make_job_key
    from ..registry.jobs import next_job_attempt

    try:
        attempts: dict[str, int] = {}
        for node in nodes:
            if node.family not in attempts:
                attempts[node.family] = next_job_attempt(
                    run_id, node.family, force=force, settings=settings
                )[0]
    except Exception as exc:  # noqa: BLE001 - a stale attempt is a worse plan, not a failed one
        _log.warning(
            "could not resolve submit attempts from the registry (%r); the emitted commands say "
            "attempt 1, which will be rejected as ALREADY_EXISTS if this run has already executed",
            exc,
        )
        return tuple(nodes)

    rekeyed = {n.job_key: make_job_key(run_id, n.family, attempts[n.family]) for n in nodes}
    return tuple(
        replace(
            node,
            job_key=rekeyed[node.job_key],
            depends_on=tuple(rekeyed.get(dep, dep) for dep in node.depends_on),
        )
        for node in nodes
    )


def _file_emitted_rows(
    cfg: RunConfig,
    nodes: Sequence[DagNode],
    run_id: str,
    settings: Settings,
    *,
    idempotency: Idempotency,
) -> None:
    """File one ``EMITTED`` ``run_jobs`` row per staged node — the attempt numbers we just spent.

    **What this closes.** Staging hands out job ids: every command it prints names its own job
    (``--batch``, a Ray ``submission_id``, a BigQuery job prefix), and the attempt in those ids came
    from `_nodes_with_submit_attempts` reading ``MAX(attempt)`` off this very table. Whoever pastes
    the command creates a job on the platform — and, not being this launcher, writes no row. The
    registry then still reads ``MAX(attempt) = N-1``, so the next ``--force`` hands out ``N`` again
    and the submit is refused with ``ALREADY_EXISTS``. Observed live 2026-09-22; see
    `errors.JobIdTaken` and ``docs/validation.md``.

    Writing the row here makes the handed-out attempt visible to the counter, which is all it takes:
    `registry.jobs.latest_job_attempt` is ``MAX(attempt)`` with no status filter, so an EMITTED row
    occupies its number whether or not anyone ever runs the command.

    **The phantom-row question, and why it is answered rather than traded off.** A command that is
    emitted and never pasted leaves a row for a job that does not exist. Three things keep that from
    being a new kind of mess. The row carries a probe handle, so `probes.reconcile` escalates it
    like any other non-terminal row and `probes.settle` reaps it to FAILED / ``NEVER_LAUNCHED`` once
    the platform confirms the id was never created. Its status is not in
    `registry.ops.LIVE_STATUSES`, so it never blocks a destructive verb. And if the operator *does*
    eventually paste the command, the launch writes a fresh ``RUNNING`` row at the same attempt with
    a later ``created_at`` — and ``v_run_jobs`` orders by ``attempt DESC, created_at DESC``, so the
    real launch supersedes this row with no cleanup at all.

    Best-effort for the same reason as `_nodes_with_submit_attempts`: an unreachable registry must
    not fail a staging whose actual product — the uploaded artifacts and the printed commands — is
    already correct. It says so rather than failing quietly.

    One knock-on worth naming: staging and then launching *in this process* with ``--force`` now
    lands on attempt N+1 rather than N, because the row written here is exactly the evidence that N
    is spent. That is the intended reading — a forced launch asks for an id nobody has taken, and
    the staged command may well have been pasted in the meantime — and it costs one attempt number,
    not one job. ``main.run`` is unaffected: it stages its own artifacts through `staging` and never
    comes through here.

    **Why this also writes the run header.** `probes.reconcile` reads a run's config off its
    ``run_registry`` header and reads no job rows at all when that comes back empty — the config is
    how it knows the *expected* work a verdict is measured against. A config staged before it has
    ever run has no header, so without one here the rows above would be filed into a run every
    repair verb is blind to: exactly the case they exist for. Proven live 2026-09-22, where a
    ``--settle`` over a freshly staged virgin run found ``0 of 0`` job rows with the EMITTED row
    plainly sitting in the table. The header goes in only when the idempotency check positively
    said there is none — re-staging a config that already ran must not reset its header, and an
    unreachable registry that leaves the answer unknown is treated as "already ran" here.

    The header opens as `registry.rows.STAGED`, not RUNNING: nothing is running, and calling it
    RUNNING would have every status reader — `review`, ``--probe``, the exists-vs-new verdict —
    repeat that overstatement. STAGED is non-terminal, so `probes.settle` and ``close-runs`` still
    treat the run as open work to be resolved, and it *is* in `registry.ops.LIVE_STATUSES`, so no
    destructive verb silently drops a run whose command somebody may still be holding. When the
    command is finally pasted, the launch appends its own RUNNING header and the latest row wins.
    """
    from datetime import UTC, datetime

    from ..job_launch import entry_handle as _entry_handle
    from ..job_launch import system_job_id as _system_job_id
    from ..probes.vocabulary import ProbeHandle
    from ..registry.header import write_header
    from ..registry.ids import parse_job_key
    from ..registry.jobs import write_job
    from ..registry.rows import EMITTED, STAGED, assemble_job_row
    from ..registry.tables import ensure_tables

    try:
        ensure_tables(cfg, settings=settings)
        if idempotency.checked and not idempotency.exists:
            write_header(cfg, run_id, settings=settings, status=STAGED)
        created_at = datetime.now(UTC)
        for node in nodes:
            _, family, attempt = parse_job_key(node.job_key)
            system_job_id = _system_job_id(node.job_key, node.runtime)
            if node.runtime == "bigquery":
                # The native and ensemble nodes run as several statements under a shared id prefix,
                # recorded exactly as `job_launch.launch_native_job` records them.
                handle = ProbeHandle(
                    "bigquery",
                    native_id=f"{system_job_id}-",
                    region=settings.region,
                    id_kind="prefix",
                )
            else:
                # The same builder the launcher uses, so a staged row and a launched row are
                # probe-able through one code path. No shared cluster exists at staging time, which
                # is the default the builder already handles.
                handle = _entry_handle(
                    cfg, run_id, cfg.resolve_family_compute(family), system_job_id, settings
                )
            write_job(
                assemble_job_row(
                    run_id,
                    family,
                    attempt,
                    created_at,
                    runtime=node.runtime,
                    spark_mode=node.spark_mode,
                    hardware=node.hardware,
                    gpu_type=node.gpu_type,
                    system_job_id=system_job_id,
                    status=EMITTED,
                    probe_handle=handle.to_blob(),
                ),
                settings=settings,
            )
    except Exception as exc:  # noqa: BLE001 - an unrecorded emit is a worse stage, not a failed one
        _log.warning(
            "could not record the emitted attempts in the registry (%r); the commands above are "
            "still correct, but a later --force may re-issue a job id these ones already took",
            exc,
        )


def plan_run(
    cfg: RunConfig,
    *,
    settings: Settings | None = None,
    infra: object | None = None,
    force: bool = False,
) -> LaunchPlan:
    """Resolve a run offline to its id, fanout, runtime split, and launch-command *templates*.

    The "plan" verb: pure and GCP-free. Computes `_plan` and `estimate_fanout`, then — best-effort —
    resolves the infra identity, consults the registry for the exists-vs-new verdict
    (`_check_idempotency`), and
    builds the two-tier launch commands with the URIs the artifacts *will* land at (nothing is
    uploaded). When the infra can't be resolved offline (no ``SF_*`` env), the commands are omitted
    (``commands=None``) and the verdict is *unknown*, but the id/fanout/split are still returned, so
    a plain ``--dry-run`` works with no environment. ``force`` shapes only the emitted re-run
    guidance. Emits the plan to the log and returns it.
    """
    from ..config import estimate_fanout
    from ..dag import dag_nodes, plan_dag
    from ..profiling.source import check_pinned_source

    # Before the lock, so this only ever judges what a *person* pinned (see `check_pinned_source`),
    # and outside the try, because a rotted pin is the one thing here that is *not* best-effort.
    # It degrades on its own when the registry is unreachable — no drift is visible, so none is
    # reported.
    check_pinned_source(cfg, settings=settings, force=force)

    # The infra identity is resolved first and separately, because `lock_profile_source` needs it
    # and its result is part of the digest — so it has to land before `_plan` computes the run_id.
    # Best-effort, exactly like everything else in this try: no environment means an unpinned
    # preview, not a failure.
    try:
        settings = settings or resolve_settings()
        cfg = lock_profile_source(cfg, settings=settings)
    except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
        _log.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)

    plan = _plan(cfg)
    fanout = estimate_fanout(cfg)
    nodes = dag_nodes(plan_dag(cfg))
    config_uri: str | None = None
    commands: dict[str, LaunchCommands] | None = None
    idempotency = Idempotency(checked=False, exists=False, prior_status=None)
    try:
        settings = settings or resolve_settings()
        # The verdict is a registry read. A core-only install (no ``gcp`` extra) gets the same
        # answer a missing environment does — the plan without the verdict — not a stack trace.
        require_extra("gcp", purpose="The plan's exists-vs-new registry lookup")
        idempotency = _check_idempotency(plan.run_id, settings)
        # Only now that a registry is reachable — see `_nodes_with_submit_attempts`. Rebinding
        # `nodes` rather than using a second name is deliberate: the LaunchPlan below carries these
        # too, so what a reader sees in the plan is what a paste of the command would submit.
        nodes = _nodes_with_submit_attempts(nodes, plan.run_id, force=force, settings=settings)
        resolved_infra = _resolve_infra(cfg, infra)
        code_bucket = resolved_infra.code_bucket  # type: ignore[attr-defined]
        config_uri, package_uri, launcher_uri = _template_uris(cfg, plan, code_bucket)
        commands = _assemble_commands(
            cfg,
            plan,
            settings,
            resolved_infra,
            nodes,
            config_uri=config_uri,
            package_uri=package_uri,
            launcher_uri=launcher_uri,
        )
    except ConfigError:
        # No SF_* env (or no injected settings/infra): return the plan without commands.
        config_uri = None
        commands = None
    except MissingExtraError as exc:
        _log.info("plan: registry verdict and launch commands skipped — %s", exc)
        config_uri = None
        commands = None
    from ..features import variant_diagnostics_for
    from ..profiling.duration import predict_run_duration

    variant_plan = tuple({"model_type": m, **variant_diagnostics_for(m, cfg)} for m in cfg.models)
    duration_estimate = predict_run_duration(cfg)
    result = LaunchPlan(
        run_id=plan.run_id,
        python_runtime=cfg.python_runtime,
        python_models=plan.python_models,
        bq_models=plan.bq_models,
        fanout=fanout,
        staged=False,
        config_uri=config_uri,
        commands=commands,
        idempotency=idempotency,
        force=force,
        nodes=nodes,
        variant_plan=variant_plan,
        duration_estimate=duration_estimate,
    )
    _emit_plan(result)
    return result


def dry_run_source_bytes(
    cfg: RunConfig, *, settings: Settings | None = None
) -> int | None:  # pragma: no cover - GCP I/O, covered by live smokes
    """Return BigQuery dry-run byte scan for ``source_table`` columns (zero-cost metadata check)."""
    from google.cloud import bigquery

    from ..engines.bigquery_names import source_ref
    from ..settings import Settings as _Settings

    eff_settings = settings or _Settings.resolve()
    table = source_ref(cfg, eff_settings.dataset_ref)
    cols = [
        cfg.data.ts_id_col,
        cfg.data.date_col,
        cfg.data.target_col,
        *cfg.features.all_covariates,
    ]
    seen_cols: list[str] = []
    for col in cols:
        if col and col not in seen_cols:
            seen_cols.append(col)
    col_sql = ", ".join(f"`{c}`" for c in seen_cols)
    sql = f"SELECT {col_sql} FROM `{table}`"
    job_cfg = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
    job = bigquery_client(eff_settings.project_id).query(sql, job_config=job_cfg)
    total_bytes = getattr(job, "total_bytes_processed", None)
    return int(total_bytes) if total_bytes is not None else None


def read_series_lengths(
    cfg: RunConfig, *, settings: Settings | None = None
) -> list[int]:  # pragma: no cover - GCP I/O, covered by the @gcp smokes
    """Observation count of every series the run will forecast — one BigQuery aggregation.

    ``SELECT ts_id, COUNT(*) … GROUP BY ts_id``, honouring ``data.series_limit`` the same way the
    engines do. One scan of two columns with a single shuffle: cheap enough to run before a launch,
    which is the whole point of `feasibility_report`.

    The counts are raw rows, and raw rows are the exact input a fit sees — `features.build_features`
    creates lag columns but does no ``dropna``, so nothing shrinks the panel between here and the
    model. No lag-warmup correction is needed and applying one would understate every series.
    """

    from ..engines.bigquery_names import source_ref
    from ..settings import Settings as _Settings

    settings = settings or _Settings.resolve()
    table = source_ref(cfg, settings.dataset_ref)
    limit = "" if cfg.data.series_limit is None else f"\nLIMIT {int(cfg.data.series_limit)}"
    sql = (
        f"SELECT `{cfg.data.ts_id_col}` AS ts_id, COUNT(*) AS n_obs\n"
        f"FROM `{table}`\n"
        f"GROUP BY ts_id\n"
        f"ORDER BY ts_id{limit}"
    )
    rows = bigquery_client(settings.project_id).query(sql).result()
    return [int(r["n_obs"]) for r in rows]


def _append_feasibility_cost_lines(
    lines: list[str],
    cfg: RunConfig,
    obs_counts: Sequence[int],
    *,
    bq_dry_run_bytes: int | None = None,
) -> list[str]:
    """Append parametric wall-clock and USD estimate lines calibrated to measured ``obs_counts``."""
    import statistics

    from ..profiling.duration import predict_run_duration

    median_obs = float(statistics.median(obs_counts)) if obs_counts else 365.0
    est = predict_run_duration(
        cfg,
        n_series=max(1, len(obs_counts)),
        median_n_obs=median_obs,
        bq_dry_run_bytes=bq_dry_run_bytes,
    )
    lines.append(
        f"  estimate (approx, not a quote): p50={est.total_p50_minutes:.1f}m "
        f"p90={est.total_p90_minutes:.1f}m | ~est_cost=${est.estimated_usd:.2f} USD "
        f"(bottleneck={est.bottleneck_family}, median_obs={median_obs:.0f})"
    )
    if len(est.families) > 1:
        fam_parts = ", ".join(
            f"{f.family}=${f.estimated_usd:.2f} ({f.pricing_basis or f.runtime})"
            for f in est.families
        )
        lines.append(f"    families: {fam_parts}")
    return lines


def feasibility_lines(
    cfg: RunConfig,
    obs_counts: Sequence[int],
    *,
    bq_dry_run_bytes: int | None = None,
) -> list[str]:
    """The feasibility report for a measured panel, as lines to print (pure).

    What ``plan --feasibility`` prints once it has the counts. Four things, in the order an
    operator needs them: how much work this is (cells, fits, and the honest backtest multiplier),
    who actually gets scored (the achieved-fold cohorts, which on a ragged panel are not one
    number), what to change if the answer is unwelcome (`backtest.suggest_min_train`), and an
    order-of-magnitude wall-clock & cloud cost estimate calibrated to the measured panel.

    Advisory only — it reads nothing but the counts and writes nothing at all. ``min_train`` is a
    config field, so acting on the suggestion moves the run_id, which is the caller's decision to
    make deliberately rather than something a planning verb should do for them.
    """
    from ..backtest import suggest_min_train
    from ..config import estimate_workload

    w = estimate_workload(cfg, obs_counts=obs_counts)
    lines = [
        f"feasibility: {w.n_series} series x {w.n_models} models = {w.n_cells} cells",
        f"  fits: {w.n_fits} ({w.train_rows_total:,} training rows) = "
        f"{w.full_fit_equivalents:.3f} whole-history fits per cell",
    ]
    if not cfg.backtest.enabled:
        lines.append("  backtest: off — one full-history fit per cell, no folds to achieve")
        return _append_feasibility_cost_lines(
            lines, cfg, obs_counts, bq_dry_run_bytes=bq_dry_run_bytes
        )
    for k, n in sorted(w.fold_histogram.items(), reverse=True):
        share = n / (w.n_series or 1)
        verdict = "all folds" if k == cfg.backtest.n_folds else "UNSCORED" if k == 0 else "reduced"
        lines.append(f"  {k} of {cfg.backtest.n_folds} folds: {n} series ({share:.1%}) — {verdict}")
    if w.n_unscored:
        lines.append(
            f"  {w.n_unscored} series get no folds at all: they are still fit and forecast, but "
            "they contribute nothing to any leaderboard (see v_backtest_coverage)"
        )
    suggested = suggest_min_train(obs_counts, cfg)
    current = cfg.backtest.min_train
    if suggested is None:
        lines.append(
            f"  no min_train reaches 90% of series at all {cfg.backtest.n_folds} folds — the panel "
            f"is short for this geometry; reduce n_folds ({cfg.backtest.n_folds}), step "
            f"({cfg.backtest.step}) or horizon ({cfg.backtest.horizon}) instead"
        )
    elif suggested < current:
        lines.append(
            f"  min_train={current} is above what this panel supports; min_train<={suggested} "
            "brings 90% of series to full folds (changing it moves the run_id)"
        )
    else:
        lines.append(
            f"  min_train={current} is within budget: up to {suggested} still keeps 90% of series "
            "at full folds"
        )
    return _append_feasibility_cost_lines(lines, cfg, obs_counts, bq_dry_run_bytes=bq_dry_run_bytes)


def feasibility_report(cfg: RunConfig, *, settings: Settings | None = None) -> list[str]:
    """Read the panel's series lengths and report what the run's fold geometry does to it.

    The ``--feasibility`` half of the plan verb: the one part of planning that cannot be honest
    offline, because how many folds a series achieves is a fact about the data, not the config.
    Best-effort like every other reporting verb — an unreachable environment produces a line saying
    so rather than an exception, so ``--dry-run --feasibility`` still returns a plan with no
    ``SF_*`` env.
    """
    facade = sys.modules.get("scale_forecasting.launch_plan")
    read_lengths_fn = getattr(facade, "read_series_lengths", read_series_lengths)
    dry_run_bytes_fn = getattr(facade, "dry_run_source_bytes", dry_run_source_bytes)
    try:
        obs_counts = read_lengths_fn(cfg, settings=settings)
    except Exception as exc:  # noqa: BLE001 - a report that can fail is one nobody runs
        _log.debug("feasibility_report: read_series_lengths failed: %r", exc)
        return [f"feasibility: could not read the source panel ({exc}); reporting counts only"]
    if not obs_counts:
        return ["feasibility: the source panel returned no series"]
    bq_bytes: int | None = None
    if split_by_runtime(cfg)[1]:
        try:
            bq_bytes = dry_run_bytes_fn(cfg, settings=settings)
        except Exception as exc:  # noqa: BLE001 - best-effort BQ byte estimate
            _log.debug("feasibility_report: dry_run_source_bytes failed: %r", exc)
    return feasibility_lines(cfg, obs_counts, bq_dry_run_bytes=bq_bytes)


def preflight_short_series(cfg: RunConfig, *, settings: Settings | None = None) -> None:
    """Enforce ``backtest.short_series="error"`` at submit time, where the operator is watching.

    `main.run` calls this once, before it launches anything. It is the *useful* place to refuse a
    run under that policy: the message reaches the terminal the operator typed into, no cluster has
    been provisioned, and no registry rows exist to clean up. Each Python engine's driver holds a
    second check (`spark_io.assert_source_supports_folds` and the Ray twin) for the paths that do
    not come through here — a staged config launched from an emitted command, a Composer task, or
    an engine driven directly.

    Costs one aggregation, and only when the policy is armed; every other value of
    ``short_series`` returns before touching BigQuery, because those policies have already decided
    what a short series gets.

    **A failed read warns rather than refuses.** ``short_series="error"`` means "stop if the panel
    is too short", not "stop if I could not tell" — turning a transient BigQuery hiccup into a
    refused run would be a worse failure than the one this guards against. The driver backstop
    still runs, on a panel the engine has by then definitely read, so nothing is skipped by
    letting this one go.
    """
    bt = cfg.backtest
    if not (bt.enabled and bt.short_series == "error"):
        return
    from ..backtest import assert_panel_supports_folds

    facade = sys.modules.get("scale_forecasting.launch_plan")
    read_lengths_fn = getattr(facade, "read_series_lengths", read_series_lengths)
    try:
        obs_counts = read_lengths_fn(cfg, settings=settings)
    except Exception as exc:  # noqa: BLE001 - see the docstring: unreadable is not too short
        _log.warning(
            "short_series='error': could not read the source panel (%s); deferring the check to "
            "the engine driver",
            exc,
        )
        return
    if obs_counts:
        assert_panel_supports_folds(obs_counts, cfg)


nodes_with_submit_attempts = _nodes_with_submit_attempts
file_emitted_rows = _file_emitted_rows
append_feasibility_cost_lines = _append_feasibility_cost_lines
