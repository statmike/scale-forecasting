"""BigQuery Registry query, inspection, and operations client."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, ClassVar

from ..config import RunConfig
from ..errors import get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from ..settings import Settings

_log = get_logger(__name__)


class Registry:
    _forecaster_cls: ClassVar[type[Any] | None] = None
    """The easy path for **managing** a registry — the operator counterpart to `Forecaster`.

    `Forecaster` produces runs; this reads and prunes them. It is keyed on the registry the ``SF_*``
    environment resolves to (`Settings.registry_dataset_ref`), not on a config, so it needs no
    config at all — which is exactly right for "what is in this registry, and clean up run X".

    Like `Forecaster`, it adds no logic: every method delegates to `registry.ops`, the same code
    ``python -m scale_forecasting.registry.ops`` runs, so the notebook, the SDK, and the CLI can
    never diverge. The destructive verbs preview by default and execute only on ``yes=True``.

        >>> from scale_forecasting import Registry
        >>> reg = Registry()
        >>> print(reg.doctor())                 # read-only: counts, stuck runs, orphans
        >>> reg.drop_run("abc123")              # preview — deletes nothing
        >>> reg.drop_run("abc123", yes=True)    # artifacts, then models, then rows

    There is deliberately no wipe-everything method: a full teardown is ``bq rm -r -f <dataset>``.
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        project_id: str | None = None,
        dataset_id: str | None = None,
        region: str | None = None,
    ) -> None:
        self._dataset_id_override = dataset_id
        self._region_override = region
        if settings is not None:
            if project_id is not None or dataset_id is not None or region is not None:
                import os
                from dataclasses import replace

                eff_proj = project_id or settings.project_id
                eff_reg = region or settings.region
                eff_ds = dataset_id or settings.dataset_id
                updates: dict[str, Any] = {
                    "project_id": eff_proj,
                    "dataset_id": eff_ds,
                    "region": eff_reg,
                }
                if dataset_id is not None:
                    updates["registry_dataset_id_override"] = ""
                if project_id is not None and project_id != settings.project_id:
                    same_env = project_id == os.environ.get("SF_PROJECT_ID")
                    updates["connection"] = (
                        os.environ.get("SF_CONNECTION") if same_env else None
                    ) or f"{eff_proj}.{eff_reg}.sf-iceberg"
                    updates["warehouse_uri"] = (
                        os.environ.get("SF_WAREHOUSE_URI") if same_env else None
                    ) or f"gs://{eff_proj}-warehouse/warehouse"
                settings = replace(settings, **updates)
        elif project_id is not None or dataset_id is not None or region is not None:
            import os
            from dataclasses import replace

            from ..errors import ConfigError
            from ..settings import Settings as _Settings

            if project_id is None:
                try:
                    base = _Settings.resolve()
                    updates = {}
                    if dataset_id is not None:
                        updates["dataset_id"] = dataset_id
                        updates["registry_dataset_id_override"] = ""
                    if region is not None:
                        updates["region"] = region
                    settings = replace(base, **updates)
                except ConfigError:
                    env_proj = os.environ.get("SF_PROJECT_ID") or os.environ.get(
                        "GOOGLE_CLOUD_PROJECT"
                    )
                    if env_proj:
                        eff_ds = (
                            dataset_id or os.environ.get("SF_DATASET_ID") or "scale_forecasting"
                        )
                        eff_reg = region or os.environ.get("SF_REGION") or "us-central1"
                        same_env = env_proj == os.environ.get("SF_PROJECT_ID")
                        settings = _Settings(
                            project_id=env_proj,
                            dataset_id=eff_ds,
                            region=eff_reg,
                            connection=(
                                (os.environ.get("SF_CONNECTION") if same_env else None)
                                or f"{env_proj}.{eff_reg}.sf-iceberg"
                            ),
                            warehouse_uri=(
                                (os.environ.get("SF_WAREHOUSE_URI") if same_env else None)
                                or f"gs://{env_proj}-warehouse/warehouse"
                            ),
                            registry_dataset_id_override=(
                                ""
                                if dataset_id is not None
                                else (os.environ.get("SF_REGISTRY_DATASET_ID") or "")
                                if same_env
                                else ""
                            ),
                        )
            else:
                eff_ds = dataset_id or os.environ.get("SF_DATASET_ID") or "scale_forecasting"
                eff_reg = region or os.environ.get("SF_REGION") or "us-central1"
                same_env = project_id == os.environ.get("SF_PROJECT_ID")
                settings = _Settings(
                    project_id=project_id,
                    dataset_id=eff_ds,
                    region=eff_reg,
                    connection=(
                        (os.environ.get("SF_CONNECTION") if same_env else None)
                        or f"{project_id}.{eff_reg}.sf-iceberg"
                    ),
                    warehouse_uri=(
                        (os.environ.get("SF_WAREHOUSE_URI") if same_env else None)
                        or f"gs://{project_id}-warehouse/warehouse"
                    ),
                    registry_dataset_id_override=(
                        ""
                        if dataset_id is not None
                        else (os.environ.get("SF_REGISTRY_DATASET_ID") or "")
                        if same_env
                        else ""
                    ),
                )
        self._settings = settings

    def __repr__(self) -> str:
        return f"Registry({self.dataset_ref or 'unresolved'})"

    @property
    def dataset_ref(self) -> str | None:
        """``project.dataset`` for this registry, or ``None`` when ``SF_*`` can't be resolved."""
        settings = self._settings
        if settings is None:
            from dataclasses import replace

            from ..errors import ConfigError
            from ..settings import Settings

            try:
                settings = Settings.resolve()
            except ConfigError:
                return None
            if self._dataset_id_override is not None or self._region_override is not None:
                updates: dict[str, Any] = {}
                if self._dataset_id_override is not None:
                    updates["dataset_id"] = self._dataset_id_override
                    updates["registry_dataset_id_override"] = ""
                if self._region_override is not None:
                    updates["region"] = self._region_override
                settings = replace(settings, **updates)
        return settings.registry_dataset_ref

    def init(self, *, create_dataset: bool = False) -> str:
        """Create this registry's tables + views (idempotent). See `registry.ops.init`."""
        from ..registry import ops

        return ops.init(settings=self._settings, create_dataset=create_dataset)

    def doctor(self) -> Any:
        """A read-only `registry.ops.DoctorReport` — row counts, stuck runs, orphaned artifacts."""
        from ..registry import ops

        return ops.doctor(settings=self._settings)

    def calibrate_duration_model(self, *, limit_runs: int = 500) -> Any:
        """Calibrate parametric wall-clock & provisioning priors from this BigQuery registry."""
        from ..profiling.duration import calibrate_duration_from_registry

        return calibrate_duration_from_registry(settings=self._settings, limit_runs=limit_runs)

    def runs_df(self, *, limit: int = 25, status: str | None = None) -> pd.DataFrame:
        """Return a ``DataFrame`` of the most recent runs in this registry from ``v_run_summary``,
        newest first, optionally filtered by ``status``.

        Beside the header columns comes the run's time ledger, rolled up from its job rows:
        ``n_jobs``, ``longest_job_seconds`` (the critical-path family), ``jobs_seconds`` (every
        job's wall added up — more than the run's own wall when families overlapped),
        ``jobs_span_seconds`` (first job start to last job end), and ``overhead_seconds`` /
        ``overhead_fraction`` (the span the slowest job did not account for — ensemble, native
        job, scheduler gaps; never negative). ``dcu_milli_seconds`` is the last Dataproc
        Serverless batch's usage, NULL on other runtimes. See `registry.views`.
        """
        import pandas as pd

        from ..registry.reads import RECENT_RUNS_COLUMNS, read_recent_runs

        cols = list(RECENT_RUNS_COLUMNS)
        rows = read_recent_runs(limit=limit, status=status, settings=self._settings)
        if not rows:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame.from_records(rows, columns=cols)

    def probe(self, run_id: str, job: str | None = None) -> Any:
        """Reconcile ``run_id`` against its live cloud runtime (`probes.reconcile.probe_run`)."""
        from ..probes.reconcile import probe_run

        return probe_run(run_id, job=job, settings=self._settings)

    def close_runs(self, *run_ids: str, yes: bool = False) -> Any:
        """Finalize abandoned ``RUNNING`` headers to what their job rows already imply.

        No arguments means every stuck header in this registry. Preview unless ``yes``. Deletes
        nothing and skips any run with a job row that is not yet terminal — probe those first.
        `Forecaster.monitor` (``probe=True``) is the usual way in, but it needs a config;
        `probes.reconcile.probe_run` takes a bare ``run_id``, which is what you have here. See
        `registry.ops.close_runs`.
        """
        from ..registry import ops

        return ops.close_runs(list(run_ids) or None, settings=self._settings, yes=yes)

    def drop_run(self, *run_ids: str, yes: bool = False, force: bool = False) -> Any:
        """Delete named run(s) — artifacts, then BQML models, then rows. Preview unless ``yes``.

        See `registry.ops.drop_run` for the ordering rule and the in-flight refusal ``force``
        overrides.
        """
        from ..registry import ops

        return ops.drop_run(list(run_ids), settings=self._settings, yes=yes, force=force)

    def sweep_orphans(self, *, yes: bool = False) -> Any:
        """Delete artifacts under this registry with no ``run_registry`` row.

        Preview unless ``yes``. See `registry.ops.sweep_orphans`.
        """
        from ..registry import ops

        return ops.sweep_orphans(settings=self._settings, yes=yes)

    def reap_clusters(
        self,
        *,
        regions: list[str] | None = None,
        min_age_seconds: float | None = None,
        yes: bool = False,
    ) -> Any:
        """Delete Ray clusters belonging to this registry whose run has already finished.

        The compute counterpart of `sweep_orphans`, and the only protection against a launcher that
        was killed before its teardown could run — a Vertex Ray cluster has no idle TTL to fall back
        on the way a Dataproc one does. Preview unless ``yes``. See `ray_reaper.reap_clusters` for
        the rules that decide a cluster is abandoned, and why an ambiguous one is left running.
        """
        from ..ray_reaper import DEFAULT_MIN_AGE_SECONDS, reap_clusters

        return reap_clusters(
            settings=self._settings,
            regions=regions,
            min_age_seconds=(
                DEFAULT_MIN_AGE_SECONDS if min_age_seconds is None else min_age_seconds
            ),
            yes=yes,
        )

    def snapshot(
        self, suffix: str, *, into: str | None = None, expiration_days: int | None = None
    ) -> dict[str, str]:
        """Table-snapshot every registry table; returns ``{table: snapshot ref}``."""
        from ..registry import ops

        return ops.snapshot(
            suffix, settings=self._settings, into=into, expiration_days=expiration_days
        )

    def export(self, destination_root: str, *, fmt: str = "PARQUET") -> dict[str, str]:
        """Export every registry table to GCS; returns ``{table: destination prefix}``."""
        from ..registry import ops

        return ops.export(destination_root, settings=self._settings, fmt=fmt)

    def ensemble_runs(
        self,
        source_run_ids: Sequence[str],
        strategies: list[str] | None = None,
        *,
        target_run_id: str | None = None,
    ) -> str:
        """Blend base models across multiple completed runs into a consolidated cross-run ensemble;
        return ``target_run_id``.

        Delegates to `ensemble_run.ensemble_cross_runs`: validates that the source runs share the
        same source table, horizon, and backtest geometry, copies deduplicated base rows into
        ``target_run_id`` (default: ``make_run_id(merged_cfg)``), and runs the requested calculated
        and/or learned ensemble strategies so all base models and cross-run ensembles appear
        together on ``v_model_leaderboard`` and `review_run`.
        """
        from ..ensemble_run import ensemble_cross_runs

        return ensemble_cross_runs(
            source_run_ids,
            strategies=strategies,
            target_run_id=target_run_id,
            settings=self._settings,
        )

    def score_realized(
        self,
        run_id: str,
        actuals_df: pd.DataFrame,
        *,
        metric: str = "wape",
        drift_threshold: float = 1.5,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Join ``run_id`` predictions against ``actuals_df`` and compute realized accuracy."""
        import pandas as pd

        from ..diagnostics import compute_realized_accuracy
        from ..registry.reads import read_oof, read_predictions

        pred_rows = read_predictions(run_id, limit=limit, settings=self._settings)
        oof_rows = read_oof(run_id, limit=limit, settings=self._settings)
        pred_df = pd.DataFrame.from_records(pred_rows) if pred_rows else pd.DataFrame()
        oof_df = pd.DataFrame.from_records(oof_rows) if oof_rows else None
        return compute_realized_accuracy(
            pred_df,
            actuals_df,
            oof_df=oof_df,
            metric=metric,
            drift_threshold=drift_threshold,
        )

    def revision_stability_df(
        self,
        run_ids: Sequence[str],
        *,
        jump_threshold_pct: float = 0.30,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Measure cross-run forecast revision stability ("whipsaw") across ``run_ids``."""
        import pandas as pd

        from ..diagnostics import compute_revision_stability
        from ..registry.reads import read_predictions

        by_run: dict[str, pd.DataFrame] = {}
        for rid in run_ids:
            rows = read_predictions(rid, limit=limit, settings=self._settings)
            by_run[str(rid)] = pd.DataFrame.from_records(rows) if rows else pd.DataFrame()
        return compute_revision_stability(by_run, jump_threshold_pct=jump_threshold_pct)

    def _forecaster_for_run(self, run_id: str) -> Any:
        """Recover a `Forecaster` for ``run_id`` from ``run_registry.raw_config`` (falling back to
        a minimal config shell when inspecting OOF rows on a run with no stored config).
        """
        f_cls = self._forecaster_cls
        if f_cls is None:
            raise RuntimeError(
                "Forecaster class not bound on Registry; import scale_forecasting.sdk"
            )
        shell = f_cls(
            RunConfig.model_validate(
                {
                    "run_name": "registry-inspect",
                    "data": {"source_table": "synthetic_daily_series"},
                    "models": ["naive_seasonal"],
                }
            ),
            settings=self._settings,
        )
        return f_cls(shell._effective_config_for_run(run_id), settings=self._settings)

    def detect_anomalies_df(
        self,
        run_id: str,
        *,
        model_name: str | None = None,
        anomaly_prob_threshold: float = 0.95,
        cutoff_back_steps: int | None = None,
        anomalies_only: bool = False,
        actuals_df: pd.DataFrame | None = None,
        engine: str = "auto",
        limit: int = 50000,
    ) -> pd.DataFrame:
        """Detect time-series anomalies on any completed ``run_id`` in this registry without
        needing its original config file. Delegates to :meth:`Forecaster.detect_anomalies_df`.
        """
        return self._forecaster_for_run(run_id).detect_anomalies_df(
            run_id,
            model_name=model_name,
            anomaly_prob_threshold=anomaly_prob_threshold,
            cutoff_back_steps=cutoff_back_steps,
            anomalies_only=anomalies_only,
            actuals_df=actuals_df,
            engine=engine,
            limit=limit,
        )

    def detect_change_points_df(
        self,
        run_id: str,
        *,
        model_name: str | None = None,
        exclude_gap_edges: bool = True,
        min_gap_steps: int = 1,
        sigma_threshold: float = 3.0,
        engine: str = "auto",
        limit: int = 50000,
    ) -> pd.DataFrame:
        """Detect structural regime change points on any completed ``run_id`` in this registry
        (either on the run's raw source series or on a specific ``model_name``'s residuals).
        Delegates to :meth:`Forecaster.detect_change_points_df`.
        """
        return self._forecaster_for_run(run_id).detect_change_points_df(
            run_id,
            model_name=model_name,
            exclude_gap_edges=exclude_gap_edges,
            min_gap_steps=min_gap_steps,
            sigma_threshold=sigma_threshold,
            engine=engine,
            limit=limit,
        )

    def sop_summary_df(
        self,
        run_id: str | None = None,
        *,
        limit: int = 25,
    ) -> pd.DataFrame:
        """Read ``v_executive_sop_summary`` for this registry (champion WAPE/MASE/coverage, FVA
        lift, total forecast units, and Trigg bias alert counts per run).
        """
        import pandas as pd

        from ..registry.reads import read_executive_sop_summary

        rows = read_executive_sop_summary(run_id=run_id, limit=limit, settings=self._settings)
        return pd.DataFrame.from_records(rows) if rows else pd.DataFrame()

    def probe_bq_agent(
        self,
        *,
        agent_id: str | None = None,
        location: str = "global",
    ) -> Any:
        """Check whether BigQuery Conversational Analytics & **Knowledge Catalog** APIs are
        enabled and authorized for this registry without raising
        (`bq_agent.probe.probe_bq_agent_access`).
        """
        from ..bq_agent.probe import probe_bq_agent_access

        return probe_bq_agent_access(
            agent_id=agent_id,
            location=location,
            settings=self._settings,
        )

    def ensure_bq_agent(self, **kwargs: Any) -> Any:
        """Idempotently provision or update the stateful BigQuery Conversational Analytics
        `DataAgent` and **Knowledge Catalog** glossary/scans for this registry
        (`bq_agent.client.ensure_registry_agent`).
        """
        from ..bq_agent.client import ensure_registry_agent

        return ensure_registry_agent(settings=self._settings, **kwargs)

    def get_bq_agent(self, *, agent_id: str | None = None, location: str = "global") -> Any:
        """Return the registered BigQuery `DataAgent` metadata dict, or ``None`` if not yet
        registered (`bq_agent.client.get_registry_agent`).
        """
        from ..bq_agent.client import get_registry_agent

        return get_registry_agent(
            agent_id=agent_id,
            location=location,
            settings=self._settings,
        )

    def delete_bq_agent(self, *, agent_id: str | None = None, location: str = "global") -> bool:
        """Delete the registered BigQuery `DataAgent` if it exists; returns ``True`` when deleted
        (`bq_agent.client.delete_registry_agent`).
        """
        from ..bq_agent.client import delete_registry_agent

        return delete_registry_agent(
            agent_id=agent_id,
            location=location,
            settings=self._settings,
        )

    def ask(
        self,
        question: str,
        *,
        run_id: str | None = "latest",
        conversation_id: str | None = None,
        stateful: bool = True,
        agent_id: str | None = None,
        auto_ensure_agent: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Ask a natural-language question against this registry's stateful BigQuery
        Conversational Analytics `DataAgent` (`bq_agent.client.ask_registry`).

        Defaults ``run_id='latest'`` to the newest ``COMPLETED`` run in ``v_run_summary`` unless
        the question explicitly asks a cross-run comparison (or ``run_id='all'`` is passed); also
        accepts short ``run_name`` prefixes (e.g. ``run_id='ensemble-demo'``). Pass back
        ``resp.conversation_id`` to ask stateful multi-turn follow-up questions.
        """
        from ..bq_agent.client import ask_registry

        return ask_registry(
            question,
            run_id=run_id,
            conversation_id=conversation_id,
            stateful=stateful,
            auto_ensure_agent=auto_ensure_agent,
            agent_id=agent_id,
            settings=self._settings,
            **kwargs,
        )

    def chat(
        self,
        *,
        run_id: str | None = "latest",
        conversation_id: str | None = None,
        stateful: bool = True,
        agent_id: str | None = None,
        auto_ensure_agent: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Open a stateful multi-turn :class:`~scale_forecasting.bq_agent.BQChatSession` over this
        registry.
        """
        from ..bq_agent.client import BQChatSession

        return BQChatSession(
            run_id=run_id,
            conversation_id=conversation_id,
            stateful=stateful,
            auto_ensure_agent=auto_ensure_agent,
            agent_id=agent_id,
            settings=self._settings,
            **kwargs,
        )

    def console_urls(
        self,
        run_id: str | None = None,
        *,
        region: str | None = None,
        agent_id: str | None = None,
    ) -> Any:
        """Return clickable Google Cloud Console & BigQuery Studio Agent deep links for this
        registry (and ``run_id`` job traces when supplied).
        """
        from ..bq_agent.console_urls import build_registry_console_urls

        ds_ref = self.dataset_ref
        proj = ds_ref.split(".", 1)[0] if ds_ref and "." in ds_ref else None
        ds = ds_ref.split(".", 1)[1] if ds_ref and "." in ds_ref else "scale_forecasting"
        eff_region = region or (
            self._settings.region if self._settings is not None else "us-central1"
        )
        warehouse = self._settings.warehouse_uri if self._settings is not None else None
        if warehouse is None and proj:
            from ..errors import ConfigError
            from ..settings import Settings

            with contextlib.suppress(ConfigError):
                warehouse = Settings.resolve().warehouse_uri

        job_rows: list[dict[str, Any]] = []
        if run_id and proj:
            from ..registry.jobs import read_run_jobs

            try:
                job_rows = read_run_jobs(run_id, settings=self._settings)
            except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
                _log.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)

        from ..bq_agent.rest import resolve_project_number

        return build_registry_console_urls(
            project_id=proj,
            project_number=resolve_project_number(proj, warehouse_uri=warehouse),
            dataset_id=ds,
            region=eff_region,
            run_id=run_id,
            agent_id=agent_id,
            warehouse_uri=warehouse,
            job_rows=job_rows,
        )
