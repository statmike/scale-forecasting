"""Forecaster dry-run, run, wait, cancel, settle, retry, trace, explain, and live-run methods."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config import Fanout, estimate_workload
from ..errors import get_logger
from ..registry.ids import make_run_id
from ..registry.views import VIEW_NAMES
from ..router import split_by_runtime
from .contracts import (
    TERMINAL_STATUSES as _TERMINAL_STATUSES,
)
from .contracts import (
    DryRunResult,
    JobTrace,
    ModelResult,
    RunResult,
)
from .frames import build_explain_frame, build_trace_frame, build_variant_matrix_frame

if TYPE_CHECKING:
    import pandas as pd

    from ..config import RunConfig
    from ..dag import DagNode
    from ..settings import Settings

_log = get_logger(__name__)


class ForecasterLifecycleMixin:
    """Execution lifecycle, monitoring, probe, cancel, settle, and retry methods for Forecaster."""

    if TYPE_CHECKING:
        _config: RunConfig
        _settings: Settings | None
        _auto_session: Any
        _data: pd.DataFrame | None
        _oof_df: pd.DataFrame | None
        _predictions_df: pd.DataFrame | None

        @property
        def config(self) -> RunConfig: ...
        @property
        def run_id(self) -> str: ...
        @property
        def blueprint(self) -> Any: ...
        def predict_duration(self, *args: Any, **kwargs: Any) -> Any: ...
        def _resolved_dataset_ref(self) -> str: ...
        def _effective_config_for_run(self, run_id: str) -> RunConfig: ...

    def dry_run(self) -> DryRunResult:
        """Validate the config and report the planned fan-out + runtime split — touches no GCP.

        Delegates the run_id to `main.run` (``dry_run=True``) so it is the single source of
        truth, then adds the estimated fanout, python/BigQuery model split, and parametric
        duration/cost estimate.
        """
        from .. import main

        run_id = main.run(self._config, dry_run=True)
        python_models, bq_models = split_by_runtime(self._config)
        workload = estimate_workload(self._config)
        return DryRunResult(
            run_id=run_id,
            fanout=Fanout(workload.n_series, workload.n_models, workload.n_folds, workload.n_cells),
            python_models=python_models,
            bq_models=bq_models,
            workload=workload,
            duration_estimate=self.predict_duration(),
        )

    def emit_airflow_dag(
        self,
        config_uri: str | Path | None = None,
        *,
        out_path: str | Path | None = None,
        autofocus: bool | None = None,
        autofocus_mode: str = "dag",
        max_passes: int = 3,
        with_retry: bool = False,
        dag_id: str | None = None,
    ) -> str:
        """Render an Apache Airflow / Cloud Composer 3 DAG for this forecaster (offline).

        When ``autofocus`` is ``True`` (or ``None`` on a forecaster created via
        :meth:`auto` with ``autofocus=True``), emits a multi-pass `autofocus` DAG via
        :func:`~scale_forecasting.airflow_emit.emit_autofocus_airflow_dag`. Otherwise emits
        the standard per-family DAG via :func:`~scale_forecasting.airflow_emit.emit_airflow_dag`.
        """
        from ..airflow_emit import emit_airflow_dag, emit_autofocus_airflow_dag

        use_af = (
            autofocus
            if autofocus is not None
            else bool(self._auto_session is not None and self._auto_session.max_passes > 1)
        )
        uri_str = (
            str(config_uri)
            if config_uri is not None
            else f"gs://<warehouse>/staging/{self.run_id}/config.json"
        )
        if use_af:
            tier_name = self.blueprint.tier if self.blueprint is not None else "wide_field"
            dag_src = emit_autofocus_airflow_dag(
                self._config,
                uri_str,
                tier=tier_name,
                autofocus_mode=autofocus_mode,
                max_passes=max_passes,
                dag_id=dag_id,
            )
        else:
            dag_src = emit_airflow_dag(
                self._config,
                uri_str,
                dag_id=dag_id,
                with_retry=with_retry,
            )
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(dag_src, encoding="utf-8")
        return dag_src

    def feasibility(self) -> list[str]:
        """Read the source panel's series lengths and report what this run's fold geometry does.

        The SDK face of ``--dry-run --feasibility``. Reads one aggregation off the panel and returns
        the report as lines; launches nothing and writes nothing. See
        `launch_plan.feasibility_report` for why this one planning question cannot be answered
        offline.
        """
        from ..launch_plan import feasibility_report

        return feasibility_report(self._config, settings=self._settings)

    def run(
        self,
        *,
        spark: object | None = None,
        n_series: int | None = None,
        max_executors: int | None = None,
    ) -> RunResult:
        """Execute the run (Spark/Ray ∥ BigQuery under one run_id) and return where to query it.

        Delegates to `main.run`, threading this forecaster's ``settings`` (so an injected
        identity is honored). ``spark`` optionally injects a `SparkSession` /
        ``DataprocSparkSession`` for the in-process Spark path (notebook / Connect demo).
        ``n_series`` overrides ``data.series_limit`` (the scale knob — it changes the ``run_id``, so
        each scale is its own run); ``max_executors`` caps the remote Spark batch's executor
        ceiling. Returns a `RunResult` pointing at the registry views under the resolved dataset.

        Note the returned ``run_id`` reflects any ``n_series`` override, so it may differ from this
        forecaster's base `run_id`; use it (or `status`/`results` with it) to track this run.
        """
        from .. import main

        run_id = main.run(
            self._config,
            spark=spark,
            settings=self._settings,
            n_series=n_series,
            max_executors=max_executors,
        )
        return RunResult(
            run_id=run_id,
            dataset_ref=self._resolved_dataset_ref(),
            views=VIEW_NAMES,
            _settings=self._settings,
        )

    def review(self) -> RunResult:
        """Return a pointer to this config's results **without** running anything (offline).

        The run_id is the deterministic config hash, so this resolves the same location a completed
        run landed under. ``dataset_ref`` is ``None`` when the GCP identity can't be resolved (no
        ``SF_*`` env and no injected ``settings``) — the run_id + view names are still returned so a
        caller can construct the query once infra is known.
        """
        return RunResult(
            run_id=self.run_id,
            dataset_ref=self._resolved_dataset_ref(),
            views=VIEW_NAMES,
            _settings=self._settings,
        )

    def monitor(self, run_id: str | None = None, *, probe: bool = False) -> Any:
        """Live progress of a run: per-family job state + series done vs. expected (`RunProgress`).

        Delegates to `review.monitor_run` for ``run_id`` (default: this config's id) — header
        status, each family's runner and status, how many cells have landed vs. the expected total,
        and how long each family has been quiet. Poll it while a run is in flight; pair with
        `review.plot_progress` for the bar.

        ``probe=True`` also escalates the non-terminal jobs to their runtime and attaches the
        reconciled `probes.reconcile.ProbeReport` — use it when a bar has stopped moving and you
        need to know whether the job is still alive. It is off by default because a poll loop must
        stay registry-only; `probe` (the drill-down) is the deliberate version of the same read.
        """
        from ..review import monitor_run

        return monitor_run(run_id or self.run_id, probe=probe, settings=self._settings)

    def review_run(self, run_id: str | None = None) -> Any:
        """Data-science review of a finished run: bests, metric panel, ensemble lift (`RunReview`).

        Delegates to `review.review_run` for ``run_id`` (default: this config's id) — best model per
        family and overall, the full metric panel aggregated across series, and each ensemble's lift
        over the best base model. The reading counterpart to the offline `review` pointer; pair with
        `review.plot_leaderboard` / `review.plot_metric_distribution`.
        """
        from ..review import review_run as _review_run

        return _review_run(run_id or self.run_id, settings=self._settings)

    def status(self, run_id: str | None = None) -> str | None:
        """The current registry status of a run (``RUNNING``/``COMPLETED``/``FAILED``/``PARTIAL``).

        Reads the run's header (`registry.header.header_status`); returns ``None`` when this config
        has never run, and ``STAGED`` when it has only been staged — the artifacts and the commands
        exist, but nothing has launched them, so `wait` on such a run polls to its timeout.
        ``run_id`` defaults to this config's deterministic id, so
        ``forecaster.status()`` answers "did my config's run finish?" — the reattach path for a
        ``wait=False`` submit.
        """
        from ..registry.header import header_status

        return header_status(run_id or self.run_id, settings=self._settings)

    def wait(
        self, run_id: str | None = None, *, timeout: float = 3600.0, poll_seconds: float = 15.0
    ) -> str:
        """Block until a run reaches a terminal status and return it; raise on timeout/not-found.

        Polls `status` every ``poll_seconds`` until the status is terminal
        (``COMPLETED``/``FAILED``/``PARTIAL``). Raises `TimeoutError` if ``timeout`` elapses first,
        or `ConfigError` if the run has no header yet (never submitted). Each poll re-reads the
        header through a fresh client, so a long wait re-authenticates rather than reusing a stale
        token.
        """
        from ..errors import ConfigError

        rid = run_id or self.run_id
        deadline = time.monotonic() + timeout
        while True:
            status = self.status(rid)
            if status is None:
                raise ConfigError(f"no run found for run_id {rid}: nothing to wait on")
            if status in _TERMINAL_STATUSES:
                return status
            if time.monotonic() >= deadline:
                raise TimeoutError(f"run {rid} still {status} after {timeout:.0f}s")
            time.sleep(poll_seconds)

    def results(self, run_id: str | None = None) -> list[ModelResult]:
        """The per-model leaderboard for a run — one `ModelResult` each, best (lowest WAPE) first.

        Reads ``v_model_leaderboard`` (`registry.reads.read_leaderboard`) for ``run_id`` (default:
        this config's id). Returns ``[]`` when the run has produced no scored rows yet. This is the
        first-class "which model won?" read that `RunResult` only pointed at before.
        """
        from ..registry.reads import read_leaderboard

        rows = read_leaderboard(run_id or self.run_id, settings=self._settings)
        return [
            ModelResult(
                model_type=r["model_type"],
                ensemble_id=r.get("ensemble_id"),
                compute_engine=r.get("compute_engine"),
                n_cells=r["n_cells"],
                no_artifact_rate=r.get("no_artifact_rate"),
                median_fit_seconds=r.get("median_fit_seconds"),
                mean_wape=r.get("mean_wape"),
                mean_mae=r.get("mean_mae"),
            )
            for r in rows
        ]

    def dag(self) -> tuple[DagNode, ...]:
        """The planned execution DAG for this config — pure, offline, no GCP.

        Resolves the config into its nodes (`dag.dag_nodes`): one per model family plus the ensemble
        (when enabled), each with the deterministic ``job_key`` it will run under, its resolved
        runtime/hardware, and its upstream dependencies. Because ``job_key``\\ s are derived from
        the config alone, this gives every job's identity *before* the run — the offline counterpart
        to `jobs`, so a caller can line up planned nodes against executed rows by ``job_key``.

        Planning never refuses — this stays total, so inspecting a config is always safe — but it
        does log `dag.gpu_usefulness_report`, because someone reading the planned hardware is
        exactly the person who should be told a device will be billed and barely used.
        """
        from ..dag import dag_nodes, gpu_usefulness_report, plan_dag

        run_dag = plan_dag(self._config)
        for line in gpu_usefulness_report(self._config, run_dag.jobs):
            _log.warning("%s", line)
        return dag_nodes(run_dag)

    def emit_airflow(
        self,
        config_uri: str | None = None,
        *,
        dag_id: str | None = None,
        with_retry: bool = False,
    ) -> str:
        """Render this config's Airflow DAG as a ``dag_<run_id>.py`` source string — pure, offline.

        The Composer counterpart to `dag`: instead of the node list, it returns a standalone Airflow
        DAG file (`airflow_emit.emit_airflow_dag`) whose tasks reproduce this exact run — one job
        per family on its resolved runtime, the ensemble node, and (when the run has several
        ephemeral Ray/Dataproc-cluster families) the shared-cluster bracket — all under the same
        deterministic ``run_id``. ``config_uri`` is embedded verbatim as the DAG's ``CONFIG_URI``
        (what each task loads the config from); pass the ``gs://`` URI of a staged config for a
        Composer-runnable DAG, or omit it to reference this config's own `run_id` file under the
        convention (``runs/<run_id>.json``). ``dag_id`` overrides the default
        ``scale_forecasting_<run_id>``. Touches no GCP — write the returned string to the Airflow
        DAGs folder (or stage it with `staging.stage_dag`).

        ``with_retry`` adds the repair node between the family join and the ensemble — the
        unattended form of `retry`, so a scheduled run recovers what it can before anything reads
        it. Off by default, and an argument rather than a config field: config fields feed the
        ``run_id`` digest, and repairing on a schedule must not be a different run from repairing by
        hand. A microbatch ensemble gets no node even when asked (it has already drained by then);
        `airflow_emit.emit_airflow_dag` logs when it declines.
        """
        from ..airflow_emit import emit_airflow_dag

        uri = config_uri if config_uri is not None else f"runs/{self.run_id}.json"
        return emit_airflow_dag(self._config, uri, dag_id=dag_id, with_retry=with_retry)

    def jobs(self, run_id: str | None = None) -> list[JobTrace]:
        """The per-job cross-system trace for a run — one `JobTrace` per family, plus the ensemble.

        Reads ``v_run_jobs`` (`registry.jobs.read_run_jobs`) for ``run_id`` (default: this config's
        id): the authoritative map from each family's canonical ``job_key`` to the platform job that
        actually ran it (its ``system_job_id`` on Spark/Ray/BigQuery) and how it fared. Returns
        ``[]`` when the run has no jobs yet. This is the "where did each family run, and can I go
        look at that platform's job?" read — the executed counterpart to the offline `dag`.
        """
        from ..registry.jobs import read_run_jobs

        rows = read_run_jobs(run_id or self.run_id, settings=self._settings)
        return [
            JobTrace(
                family=r["family"],
                job_key=r["job_id"],
                system_job_id=r.get("system_job_id"),
                runtime=r["runtime"],
                status=r.get("status"),
                attempt=r.get("attempt"),
                hardware=r.get("hardware"),
                gpu_type=r.get("gpu_type"),
                spark_mode=r.get("spark_mode"),
                runtime_seconds=r.get("runtime_seconds"),
                probe_handle=r.get("probe_handle"),
            )
            for r in rows
        ]

    def probe(self, run_id: str | None = None, job: str | None = None) -> Any:
        """Reconcile a run against its runtime: per-family verdict + a disagreement flag.

        Delegates to `probes.reconcile.probe_run` for ``run_id`` (default: this config's id): the
        registry-first drill-down that fuses the header + landed artifacts with, **only for the
        incomplete or stale jobs**, their live native state (Spark / Ray / BigQuery) — flagging each
        row where the runtime contradicts the registry. ``job`` narrows the escalation to one family
        (``statistical``/``ml``/``deep_learning``/``native``/``ensemble``). A run that is already
        terminal short-circuits and touches no runtime; for the fleet-wide view use `monitor`.
        """
        from ..probes.reconcile import probe_run

        return probe_run(run_id or self.run_id, job=job, settings=self._settings)

    def cancel(
        self,
        run_id: str | None = None,
        job: str | None = None,
        *,
        confirm: bool = False,
        reason: str = "",
    ) -> Any:
        """Cancel a run (or one family) — a **preview by default**; stop for real only on confirm.

        Delegates to `probes.cancel.cancel_run` for ``run_id`` (default: this config's id): it
        probes the run to reconcile live state, then returns a `CancelReport`. Without ``confirm``
        the report is a blast-radius **preview** — it touches no runtime and no registry, so you see
        exactly which jobs would stop and what partial data is retained. With ``confirm=True`` it
        stops each non-terminal family's runtime job, finalizes its registry row to ``CANCELLED``
        (retaining — never deleting — landed partial results), records ``reason`` + the ADC actor
        for audit, and rolls the run header up. ``job`` narrows to one family
        (``statistical``/``ml``/``deep_learning``/``native``/``ensemble``); an already-terminal job
        is a no-op.
        """
        from ..probes.cancel import cancel_run

        return cancel_run(
            run_id or self.run_id,
            job=job,
            confirm=confirm,
            reason=reason,
            settings=self._settings,
        )

    def settle(
        self,
        run_id: str | None = None,
        job: str | None = None,
        *,
        yes: bool = False,
        reason: str = "",
    ) -> Any:
        """Repair stale job rows from the probe's own verdicts — a **preview by default**.

        Delegates to `probes.settle.settle_run` for ``run_id`` (default: this config's id). `probe`
        already decides that a family whose row still says RUNNING finished forty minutes ago and
        then discards that answer; this is the verb that writes it down. Without ``yes`` it probes,
        returns the `SettlePlan` inside a ``SettleReport``, and changes nothing. With ``yes=True``
        it sets each settleable family's status (``COMPLETED``, or ``FAILED`` with a
        ``RUNTIME_FAILED`` / ``RUNTIME_LOST`` / ``CAPACITY_ABANDONED`` token), records ``reason`` +
        the ADC actor and the full evidence under ``job_telemetry.$.settle``, and re-reads every row
        so the outcome is the status it actually ended up with. ``job`` narrows to one family.

        Only five (verdict, runtime-state) readings settle; ``UNKNOWN`` and ``RUNNING_CONFIRMED``
        are always refused, and the plan says *why* each untouched family was left alone. Settle
        never deletes and never stamps ``ended_at``/``runtime_seconds`` — a row settled days later
        would report days of runtime. It leaves the run header to `registry.ops.close_runs`, which
        settling the job rows is precisely what unblocks; the report carries the hint.

        ``yes=`` rather than ``confirm=`` on purpose: `cancel`'s ``confirm=`` gates stopping running
        work in the cloud, ``yes=`` gates repairing a status field in our own registry — the same
        gate `registry.ops.close_runs` and `registry.ops.sweep_orphans` use.
        """
        from ..probes.settle import settle_run

        return settle_run(
            run_id or self.run_id,
            job=job,
            yes=yes,
            reason=reason,
            settings=self._settings,
        )

    def retry(self, *, confirm: bool = False, reason: str = "") -> Any:
        """Repair what this run failed to produce — a **preview by default**.

        Delegates to `retry_run.retry_run`. It reads the run's per-cell outcomes, derives the cells
        that were never attempted at all (expected series at the run's pinned snapshot, minus what
        landed), classifies every one of them with `retry_policy`, and returns the decision table
        inside a `retry_run.RetryReport`. Without ``confirm`` that is all it does — no launch, no
        write. With ``confirm=True`` it re-submits **only the models that could still succeed** as a
        fresh attempt under the same ``run_id``, and records the table it acted on under
        ``job_telemetry.$.retry``.

        Two things it will refuse, both on purpose. A cell that already has predictions is never
        retried — a retry appends, so it can add a second forecast beside the first but never
        replace it, and quietly swapping a reviewed forecast for a fresh fit is a different run, not
        a repair. And because v1 submits per *model* over the whole series universe, a model with
        *any* landed predictions is refused wholesale; the report names those under ``blocked``
        rather than dropping them silently. Changing an answer that already landed means changing
        the config, which changes the ``run_id`` — the honest way to say the answer changed.

        There is no ``run_id`` parameter, unlike `probe` / `cancel` / `settle`. Those inspect a run;
        this one *plans* one, and the plan comes from the config — the DAG to narrow, the family
        each model belongs to, the source table and the series subset. A different run has a
        different config by definition, so build a `Forecaster` on that config instead. If all you
        have is the id, `from_run_id` reads the config back out of the run's header and gives you
        exactly that — which is why the id is a *constructor* argument here and not a method one.
        """
        from ..retry_run import retry_run

        return retry_run(self._config, confirm=confirm, reason=reason, settings=self._settings)

    def trace(self, run_id: str | None = None, *, cell_limit: int = 5000) -> pd.DataFrame:
        """The run's execution timeline as a long-form frame — per-job spans + per-cell spans.

        Reads the per-job trace (``v_run_jobs`` via `jobs`' reader) and the per-cell wall-clock
        brackets (``forecast_metadata`` via `registry.reads.read_cell_timing`, capped at
        ``cell_limit``) for ``run_id`` (default: this config's id), then stacks them into one frame
        (columns ``kind``/``lane``/``label``/``start``/``end``/``duration_s``/``status``/
        ``runtime``/``model_type``/``ts_id``) via `build_trace_frame`. Feed it to `plot_trace` for a
        Gantt/waterfall, or slice it directly (``frame[frame.kind == "cell"]``). Returns an empty
        frame (with the columns) when the run has no timed rows — e.g. an older run written before
        the trace columns existed. This is the "how did this run unfold over wall-clock time, and
        which worker ran what?" read that sits under the per-job `jobs` summary.
        """
        from ..registry.jobs import read_run_jobs
        from ..registry.reads import read_cell_timing

        rid = run_id or self.run_id
        job_rows = read_run_jobs(rid, settings=self._settings)
        cell_rows = read_cell_timing(rid, limit=cell_limit, settings=self._settings)
        return build_trace_frame(job_rows, cell_rows)

    def explain(self, *, validate_data: bool = False) -> pd.DataFrame:
        """Return a per-family execution plan ``DataFrame`` for this config — pure, offline.

        Each row represents one node in the planned execution DAG (`dag`), detailing the resolved
        ``runtime``, ``machine_type``, ``workers``, ``hardware``, ``gpu_type``, selected ``models``,
        per-model ``training_modes`` (``local`` / ``global`` / ``hybrid``), expected cell count,
        active covariate tiers, and upstream ``depends_on`` keys. ``validate_data`` is accepted for
        parity with dry-run workflows (when ``False``, stays 100% offline).
        """
        if validate_data:
            from ..validation import validate_panel

            if self._data is not None:
                validate_panel(self._data, self._config)
            else:
                from ..engines.ray_engine import read_source_series

                panel_df = read_source_series(self._config, self._settings)
                validate_panel(panel_df, self._config)
        return build_explain_frame(self._config)

    def variant_matrix(self) -> pd.DataFrame:
        """Return the resolved model-variant taxonomy and spec-hash matrix ``DataFrame`` (offline).

        One row per model entry in ``config.models`` (including auto-expanded univariate baselines
        and ablation-ladder variants), detailing ``model_type``, ``base_model``, ``variant_tag``,
        ``family``, ``scope_capability``, ``training_mode``, ``cov_profile``, ``is_univariate``,
        ``covariates_used``, and ``model_spec_hash``.
        """
        return build_variant_matrix_frame(self._config)

    def run_live(
        self,
        *,
        spark: object | None = None,
        n_series: int | None = None,
        max_executors: int | None = None,
        poll_seconds: float = 10.0,
        poll_s: float | None = None,
        probe: bool = False,
        plot: bool = True,
    ) -> RunResult:
        """Execute `run` while polling `monitor` for live progress updates, then return `RunResult`.

        Launches `run` in a background thread and polls `monitor` every ``poll_seconds`` (or
        ``poll_s``) seconds until the run finishes (or when ``poll_seconds <= 0``, executes
        synchronously). When ``plot=True`` and the terminal progress snapshot contains family rows,
        renders `review.plot_progress` once at completion. Safe in both interactive notebooks and
        headless automation (`notebook_acceptance`).
        """
        import threading

        effective_poll = poll_s if poll_s is not None else poll_seconds
        t0 = time.monotonic()
        if effective_poll <= 0:
            res = self.run(spark=spark, n_series=n_series, max_executors=max_executors)
            elapsed = time.monotonic() - t0
            return RunResult(
                run_id=res.run_id,
                dataset_ref=res.dataset_ref,
                views=res.views,
                status=res.status or "COMPLETED",
                runtime_seconds=res.runtime_seconds or elapsed,
                _settings=self._settings,
            )

        effective_cfg = (
            self._config
            if n_series is None
            else self._config.model_copy(
                update={"data": self._config.data.model_copy(update={"series_limit": n_series})}
            )
        )
        target_rid = make_run_id(effective_cfg)
        outcome: dict[str, Any] = {}

        def _worker() -> None:
            try:
                outcome["result"] = self.run(
                    spark=spark, n_series=n_series, max_executors=max_executors
                )
            except BaseException as exc:  # noqa: BLE001 - re-raised on main thread
                _log.debug(
                    "Background run_live worker captured exception for %s: %r", target_rid, exc
                )
                outcome["error"] = exc

        thread = threading.Thread(target=_worker, name=f"sf-run-{target_rid}", daemon=True)
        thread.start()
        last_snap: Any = None
        while thread.is_alive():
            thread.join(timeout=effective_poll)
            try:
                snap = self.monitor(target_rid, probe=probe)
                last_snap = snap
                if snap.status is not None:
                    frac = f"{snap.fraction:.0%}" if snap.fraction is not None else "?"
                    _log.info(
                        "live progress [%s]: status=%s cells=%s/%s (%s)",
                        target_rid,
                        snap.status,
                        snap.n_done,
                        snap.n_expected if snap.n_expected is not None else "?",
                        frac,
                    )
            except Exception as exc:  # noqa: BLE001 - transient read errors never abort the run
                _log.debug("Transient monitor poll error ignored for %s: %s", target_rid, exc)
        thread.join()
        elapsed = time.monotonic() - t0
        if "error" in outcome:
            raise outcome["error"]
        res = outcome["result"]
        final_snap = last_snap
        try:
            final_snap = self.monitor(res.run_id)
        except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
            _log.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)
        if plot and final_snap is not None and getattr(final_snap, "families", None):
            from ..review import plot_progress

            plot_progress(final_snap)
        final_status = (
            (getattr(final_snap, "status", None) if final_snap is not None else None)
            or res.status
            or "COMPLETED"
        )
        return RunResult(
            run_id=res.run_id,
            dataset_ref=res.dataset_ref,
            views=res.views,
            status=final_status,
            runtime_seconds=res.runtime_seconds or elapsed,
            _settings=self._settings,
        )
