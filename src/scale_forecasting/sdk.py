"""The easy path: a thin, well-typed ``Forecaster`` facade over `main.run`.

This is the "simple SDK on top" — one class you point at a config and call. It adds **no**
forecasting logic; every method delegates to the same code the CLI and Composer run
(`scale_forecasting.main.run`, the run registry, the config layer), so a run driven from the
SDK is byte-for-byte the run driven from ``python -m scale_forecasting.main``. Users who need
to drive Spark or Ray themselves skip this class entirely and call the direct surface
(`run_group`, ``make_group_runner``,
``make_chunk_runner``, ``run_cell``) — both paths reuse the identical model machinery. See
``docs/using_the_sdk.md``.

Import cost: this module is cheap to import. The heavy model modules load only when a method that
runs models is called (``main`` is imported lazily inside ``run``/``dry_run``), which preserves the
near-instant ``import scale_forecasting`` contract enforced by ``test_sdk.py``.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .config import Fanout, RunConfig, Workload, estimate_workload, load_config
from .errors import get_logger
from .registry.ids import make_run_id
from .registry.views import VIEW_NAMES
from .router import split_by_runtime
from .workbench import WorkbenchMixin

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pandas as pd

    from .dag import DagNode
    from .settings import Settings

_log = get_logger(__name__)

__all__ = [
    "DryRunResult",
    "Forecaster",
    "JobTrace",
    "ModelResult",
    "Registry",
    "RunResult",
    "build_best_params_frame",
    "build_explain_frame",
    "build_trace_frame",
    "plot_trace",
]

# Columns of the long-form trace frame `build_trace_frame` returns — one row per timed span (a job
# or a cell), stacked so a single frame drives both the per-job overview and the per-cell detail.
_TRACE_COLUMNS: tuple[str, ...] = (
    "kind",  # "job" | "cell"
    "lane",  # the y-axis track: family (job) or worker_id (cell)
    "label",  # human label for the span
    "start",  # absolute wall-clock start
    "end",  # absolute wall-clock end
    "duration_s",  # span length in seconds (None when it can't be derived)
    "status",  # job status ("COMPLETED"/…); None for cells
    "runtime",  # job runtime ("spark"/…) or cell compute_engine
    "model_type",  # cell only; None for jobs
    "ts_id",  # cell only; None for jobs
)

# Registry statuses that mean a run has stopped changing — what `Forecaster.wait` blocks for.
# CANCELLED is terminal too (a stopped run is settled), so `wait`/`monitor` don't hang on one.
_TERMINAL_STATUSES = frozenset({"COMPLETED", "FAILED", "PARTIAL", "CANCELLED"})


@dataclass(frozen=True)
class DryRunResult:
    """What a run *would* do, computed offline — no GCP calls, no compute launched.

    ``run_id`` is the deterministic config hash (identical to what an actual run lands under);
    ``workload`` is the estimated work (cells always; fits and fold cohorts only once a caller has
    supplied per-series lengths, which this offline path has not); ``python_models``/``bq_models``
    are the runtime split; ``duration_estimate`` carries the parametric wall-clock (`p50`/`p90`)
    and approximate cloud cost estimate (not a quote). ``fanout`` is the same estimate narrowed to
    its four count fields, kept because it is the older name and is in the public ``__init__``.
    """

    run_id: str
    fanout: Fanout
    python_models: list[str]
    bq_models: list[str]
    workload: Workload | None = None
    duration_estimate: Any = None

    @property
    def estimated_usd(self) -> float | None:
        """Approximate cloud compute cost in USD (planning estimate, not a quote)."""
        if self.duration_estimate is None:
            return None
        return float(self.duration_estimate.estimated_usd)


@dataclass(frozen=True)
class RunResult:
    """A pointer to where a run's results live — the run_id plus how to query them.

    ``dataset_ref`` is ``project.dataset`` (``None`` when the GCP identity can't be resolved, e.g.
    an offline `Forecaster.review`); ``views`` are the registry view names to query under it
    (e.g. ``v_run_summary``, ``v_model_leaderboard``). Filter any of them by ``run_id``.
    ``status`` and ``runtime_seconds`` carry the terminal outcome when returned by `Forecaster.run`
    or `Forecaster.run_live`.
    """

    run_id: str
    dataset_ref: str | None
    views: tuple[str, ...]
    status: str | None = None
    runtime_seconds: float | None = None
    _settings: Settings | None = field(default=None, repr=False, compare=False)

    def _dataset_coords(self) -> tuple[str | None, str | None]:
        """Split ``dataset_ref`` (``'project.dataset'``) into ``(project_id, dataset_id)``."""
        if self.dataset_ref and "." in self.dataset_ref:
            proj, ds = self.dataset_ref.split(".", 1)
            return (proj.strip() or None, ds.strip() or None)
        return (None, None)

    def sop_summary_df(self, *, limit: int = 25) -> pd.DataFrame:
        """Read ``v_executive_sop_summary`` scoped to ``self.run_id``."""
        proj, ds = self._dataset_coords()
        reg = Registry(settings=self._settings, project_id=proj, dataset_id=ds)
        return reg.sop_summary_df(run_id=self.run_id, limit=limit)

    def ask(
        self,
        question: str,
        *,
        conversation_id: str | None = None,
        stateful: bool = True,
        agent_id: str | None = None,
        auto_ensure_agent: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Ask a natural-language question against this run via the stateful BigQuery
        Conversational Analytics `DataAgent` (`bq_agent.client.ask_registry`).

        Automatically pins ``run_id=self.run_id`` (unless explicitly overridden via ``run_id=...``)
        and auto-provisions/refreshes ``sf-registry-{dataset}`` when ``auto_ensure_agent=True``.
        """
        from .bq_agent.client import ask_registry

        proj, ds = self._dataset_coords()
        eff_run_id = kwargs.pop("run_id", self.run_id)
        return ask_registry(
            question,
            run_id=eff_run_id,
            conversation_id=conversation_id,
            stateful=stateful,
            auto_ensure_agent=auto_ensure_agent,
            agent_id=agent_id,
            project_id=kwargs.pop("project_id", proj),
            dataset_id=kwargs.pop("dataset_id", ds),
            settings=self._settings,
            **kwargs,
        )

    def chat(
        self,
        *,
        conversation_id: str | None = None,
        stateful: bool = True,
        agent_id: str | None = None,
        auto_ensure_agent: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Open a stateful multi-turn :class:`~scale_forecasting.bq_agent.BQChatSession` pinned to
        ``self.run_id``.
        """
        from .bq_agent.client import BQChatSession

        proj, ds = self._dataset_coords()
        return BQChatSession(
            run_id=kwargs.pop("run_id", self.run_id),
            conversation_id=conversation_id,
            stateful=stateful,
            auto_ensure_agent=auto_ensure_agent,
            agent_id=agent_id,
            project_id=kwargs.pop("project_id", proj),
            dataset_id=kwargs.pop("dataset_id", ds),
            settings=self._settings,
            **kwargs,
        )

    def console_urls(self, *, region: str | None = None) -> Any:
        """Return clickable Google Cloud Console & BigQuery Studio Agent deep links for this run."""
        proj, ds = self._dataset_coords()
        reg = Registry(
            settings=self._settings,
            project_id=proj,
            dataset_id=ds,
            region=region,
        )
        return reg.console_urls(run_id=self.run_id, region=region)


@dataclass(frozen=True)
class ModelResult:
    """One model's outcome on a run, read from ``v_model_leaderboard``.

    ``ensemble_id`` is ``None`` for a base model and the ensemble-config digest for an ensemble
    pseudo-model. ``mean_wape`` / ``mean_mae`` are the mean decision metrics where a backtest scored
    them (``None`` otherwise); ``no_artifact_rate`` near ``1.0`` flags a model that failed most
    cells. Rows come back best-first (lowest ``mean_wape``).
    """

    model_type: str
    ensemble_id: str | None
    compute_engine: str | None
    n_cells: int
    no_artifact_rate: float | None
    median_fit_seconds: float | None
    mean_wape: float | None
    mean_mae: float | None


@dataclass(frozen=True)
class JobTrace:
    """One family's job on a run, read from ``v_run_jobs`` — the cross-system trace row.

    ``job_key`` is the job's canonical id (``run_jobs.job_id``); ``system_job_id`` is the platform's
    own id for the same job (a Dataproc batch/job id, a Ray ``submission_id``, or a BigQuery parent
    job id), so a status query can go straight to that platform. ``runtime`` says which platform to
    query (``spark`` / ``ray`` / ``bigquery``); ``hardware`` / ``gpu_type`` / ``spark_mode`` record
    the resolved placement. ``status`` is the job's registry/terminal status and ``runtime_seconds``
    its wall-clock; ``attempt`` distinguishes a forced re-run's job from the original under one
    ``run_id``.
    """

    family: str
    job_key: str
    system_job_id: str | None
    runtime: str
    status: str | None
    attempt: int | None
    hardware: str | None
    gpu_type: str | None
    spark_mode: str | None
    runtime_seconds: float | None
    probe_handle: str | dict[str, Any] | None = field(default=None, repr=False, compare=False)

    def console_url(
        self,
        *,
        project_id: str | None = None,
        region: str | None = None,
    ) -> str:
        """Return the Google Cloud Console URL for this family's runtime job."""
        from .bq_agent.console_urls import build_job_console_url

        return build_job_console_url(
            self.runtime,
            system_job_id=self.system_job_id,
            project_id=project_id,
            region=region,
            spark_mode=self.spark_mode,
            probe_handle=self.probe_handle,
        )


class _class_or_instance_method:
    """Descriptor allowing a method to be called on ``Forecaster`` or on an instance."""

    def __init__(self, func: Any) -> None:
        self._func = func
        self.__doc__ = func.__doc__
        self.__name__ = func.__name__

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        target = owner if instance is None else instance

        def _bound(*args: Any, **kwargs: Any) -> Any:
            return self._func(target, *args, **kwargs)

        _bound.__doc__ = self._func.__doc__
        _bound.__name__ = self._func.__name__
        _bound.__qualname__ = getattr(self._func, "__qualname__", self._func.__name__)
        return _bound


class Forecaster(WorkbenchMixin):
    """The easy path: point it at a config, then `dry_run`, `run`, `status`, `wait`, or `results`.

    A run driven here is identical to the CLI/Composer run — this class only wraps
    `scale_forecasting.main.run`. Construct from an in-memory `RunConfig`, or use
    `from_file` / `from_dict`, or `from_run_id` to recover the config a run already landed under.
    An optional ``settings`` injects the GCP infra identity;
    ``None`` resolves it from the ``SF_*`` environment at run time (the default deployments use).

    The lifecycle closes the loop from one object: `dry_run` (offline plan), `dag` (the planned
    per-job DAG), `run` (execute), `status`/`wait` (track a submission), `results` (read the
    per-model leaderboard), `jobs` (the per-job cross-system trace), and `trace` (the per-job +
    per-cell execution timeline) — all keyed by the config's deterministic ``run_id``, so
    `status`/`results`/`jobs`/`trace` work as a reattach path even in a fresh process.
    """

    def __init__(
        self,
        config: RunConfig | Mapping[str, Any],
        *,
        settings: Settings | None = None,
        data: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        predictions_df: pd.DataFrame | None = None,
    ) -> None:
        self._config = RunConfig.model_validate(config) if isinstance(config, Mapping) else config
        self._settings = settings
        self._auto_session: Any = None
        self._data: pd.DataFrame | None = data
        self._oof_df: pd.DataFrame | None = oof_df
        self._predictions_df: pd.DataFrame | None = predictions_df

    @property
    def auto_session(self) -> Any:
        """Return the attached :class:`~scale_forecasting.auto.AutoForecastSession` instance."""
        return self._auto_session

    @classmethod
    def profile_data(
        cls,
        data: Any,
        *,
        horizon: int | None = None,
        ts_id_col: str | None = None,
        date_col: str | None = None,
        target_col: str | None = None,
        freq: str | None = None,
        settings: Settings | None = None,
    ) -> pd.DataFrame:
        """Run a fast Step 0 Data Profile & Readiness scan on ``data`` (DataFrame or BigQuery table)
        and return the 7-row readiness ``DataFrame`` without launching any models.
        """
        from .auto import inspect_panel_for_auto

        prof = inspect_panel_for_auto(
            data,
            horizon=horizon,
            ts_id_col=ts_id_col,
            date_col=date_col,
            target_col=target_col,
            freq=freq,
            settings=settings,
        )
        return prof.to_df()

    @classmethod
    def build_config(
        cls,
        data: Any,
        *,
        tier: str = "wide_field",
        where: str = "auto",
        goal: str = "accuracy",
        allowed_families: Sequence[str] | None = None,
        base_config: RunConfig | Mapping[str, Any] | str | Path | None = None,
        overrides: Mapping[str, Any] | None = None,
        models: Sequence[str] | None = None,
        include_models: Sequence[str] | None = None,
        exclude_models: Sequence[str] | None = None,
        baselines: str | Sequence[str] | None = "auto",
        holidays: Sequence[str] | str | None = None,
        decision_metric: str | None = None,
        n_folds: int | None = None,
        hpo: bool | Mapping[str, Any] | None = None,
        ensemble: bool | Sequence[str] | Mapping[str, Any] | None = None,
        explainability: bool = True,
        calibration: Any = None,
        max_minutes: float | None = None,
        max_wall_clock_minutes: float | None = None,
        max_usd: float | None = None,
        only_available_models: bool = True,
        future_df: pd.DataFrame | None = None,
        ts_id_col: str | None = None,
        date_col: str | None = None,
        target_col: str | None = None,
        freq: str | None = None,
        horizon: int | None = None,
        run_name: str | None = None,
        settings: Settings | None = None,
    ) -> Any:
        """Compile a Glass-Box :class:`~scale_forecasting.auto.ConfigBlueprint` from ``data``."""
        from .auto import build_config

        return build_config(
            data,
            tier=tier,
            where=where,
            goal=goal,
            allowed_families=allowed_families,
            base_config=base_config,
            overrides=overrides,
            models=models,
            include_models=include_models,
            exclude_models=exclude_models,
            baselines=baselines,
            holidays=holidays,
            decision_metric=decision_metric,
            n_folds=n_folds,
            hpo=hpo,
            ensemble=ensemble,
            explainability=explainability,
            calibration=calibration,
            max_minutes=max_minutes,
            max_wall_clock_minutes=max_wall_clock_minutes,
            max_usd=max_usd,
            only_available_models=only_available_models,
            future_df=future_df,
            ts_id_col=ts_id_col,
            date_col=date_col,
            target_col=target_col,
            freq=freq,
            horizon=horizon,
            run_name=run_name,
            settings=settings,
        )

    @classmethod
    def auto(
        cls,
        data: Any,
        *,
        tier: str = "wide_field",
        where: str = "auto",
        goal: str = "accuracy",
        allowed_families: Sequence[str] | None = None,
        base_config: RunConfig | Mapping[str, Any] | str | Path | None = None,
        overrides: Mapping[str, Any] | None = None,
        models: Sequence[str] | None = None,
        include_models: Sequence[str] | None = None,
        exclude_models: Sequence[str] | None = None,
        baselines: str | Sequence[str] | None = "auto",
        holidays: Sequence[str] | str | None = None,
        decision_metric: str | None = None,
        n_folds: int | None = None,
        hpo: bool | Mapping[str, Any] | None = None,
        ensemble: bool | Sequence[str] | Mapping[str, Any] | None = None,
        explainability: bool = True,
        calibration: Any = None,
        autofocus: bool = True,
        autofocus_mode: str = "dag",
        max_passes: int | None = None,
        max_autofocus_passes: int | None = None,
        max_minutes: float | None = None,
        max_wall_clock_minutes: float | None = None,
        max_usd: float | None = None,
        min_confidence: float = 0.35,
        step_by_step: bool = False,
        execute: bool = True,
        future_df: pd.DataFrame | None = None,
        ts_id_col: str | None = None,
        date_col: str | None = None,
        target_col: str | None = None,
        freq: str | None = None,
        horizon: int | None = None,
        run_name: str | None = None,
        settings: Settings | None = None,
    ) -> Forecaster:
        """Run the Glass-Box Auto-Forecaster with optional closed-loop ``autofocus`` refinement."""
        from .auto import auto_forecast

        return auto_forecast(
            data,
            tier=tier,
            where=where,
            goal=goal,
            allowed_families=allowed_families,
            base_config=base_config,
            overrides=overrides,
            models=models,
            include_models=include_models,
            exclude_models=exclude_models,
            baselines=baselines,
            holidays=holidays,
            decision_metric=decision_metric,
            n_folds=n_folds,
            hpo=hpo,
            ensemble=ensemble,
            explainability=explainability,
            calibration=calibration,
            autofocus=autofocus,
            autofocus_mode=autofocus_mode,
            max_passes=max_passes,
            max_autofocus_passes=max_autofocus_passes,
            max_minutes=max_minutes,
            max_wall_clock_minutes=max_wall_clock_minutes,
            max_usd=max_usd,
            min_confidence=min_confidence,
            step_by_step=step_by_step,
            execute=execute,
            future_df=future_df,
            ts_id_col=ts_id_col,
            date_col=date_col,
            target_col=target_col,
            freq=freq,
            horizon=horizon,
            run_name=run_name,
            settings=settings,
        )

    @_class_or_instance_method
    def evolve(
        cls_or_self: Any,
        data: Any = None,
        *,
        from_runs: Sequence[Any] | None = None,
        from_run_ids: Sequence[str] | None = None,
        dataset_id: str = "scale_forecasting",
        target: str = "features",
        backend: str = "alphaevolve",
        tier: str = "deep_sky",
        where: str = "local",
        horizon: int | None = None,
        max_evaluations: int = 10,
        significance_alpha: float = 0.10,
        project_id: str | None = None,
        location: str = "global",
        region: str = "us-central1",
        model_name: str = "gemini-3.8-flash",
        export_path: str | Path | None = None,
        random_seed: int = 42,
        config: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Run opt-in evolutionary code discovery (`scale_forecasting.evolve`).

        Works both as a classmethod (``Forecaster.evolve(data=..., from_run_ids=[...],
        from_runs=[...], model_name="gemini-3.8-flash")``) and as an instance method on an
        existing ``Forecaster`` instance (``f.evolve(target="ensemble", ...)``, which
        automatically passes ``from_runs=[self]`` without re-fitting base models). Pass
        ``model_name`` (default ``"gemini-3.8-flash"``) to select any Gemini / Vertex AI model.
        """
        from .evolve import EvolveConfig, run_evolution

        is_instance = not isinstance(cls_or_self, type)
        if is_instance:
            if isinstance(data, str) and data in (
                "features",
                "ensemble",
                "model",
                "policy",
                "similarity_kernel",
            ):
                target = data
                data = cls_or_self
            elif data is None:
                data = cls_or_self
            if from_runs is None and from_run_ids is None:
                from_runs = [cls_or_self]
                if target == "features" and getattr(cls_or_self, "_auto_session", None) is None:
                    target = "ensemble"
            inst_settings = getattr(cls_or_self, "_settings", None)
            if project_id is None and inst_settings is not None:
                project_id = inst_settings.project_id
            if (
                dataset_id == "scale_forecasting"
                and inst_settings is not None
                and inst_settings.dataset_id
            ):
                dataset_id = inst_settings.dataset_id

        if config is not None:
            return run_evolution(
                data,
                config,
                from_runs=from_runs,
                from_run_ids=from_run_ids,
                dataset_id=dataset_id,
                **kwargs,
            )
        evolve_cfg = EvolveConfig(
            target=target,
            backend=backend,
            tier=tier,
            where=where,
            horizon=horizon,
            max_evaluations=max_evaluations,
            significance_alpha=significance_alpha,
            project_id=project_id,
            location=location,
            region=region,
            model_name=model_name,
            export_path=str(export_path) if export_path is not None else None,
            random_seed=random_seed,
        )
        return run_evolution(
            data,
            evolve_cfg,
            from_runs=from_runs,
            from_run_ids=from_run_ids,
            dataset_id=dataset_id,
            **kwargs,
        )

    @classmethod
    def from_file(cls, path: str | Path, *, settings: Settings | None = None) -> Forecaster:
        """Build from a JSON config file (delegates to
        `load_config`, which raises
        `ConfigError` on a bad file)."""
        return cls(load_config(path), settings=settings)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, settings: Settings | None = None) -> Forecaster:
        """Build from an already-parsed config dict (validates via `RunConfig`, raising
        `ConfigError` on a schema violation)."""
        try:
            cfg = RunConfig.model_validate(data)
        except Exception as exc:  # pydantic ValidationError → the package's ConfigError
            from .errors import ConfigError

            raise ConfigError(f"invalid config: {exc}") from exc
        return cls(cfg, settings=settings)

    @classmethod
    def from_run_id(
        cls,
        run_id: str,
        *,
        project_id: str | None = None,
        dataset_id: str | None = None,
        region: str | None = None,
        settings: Settings | None = None,
    ) -> Forecaster:
        """Build from a run that already happened, by reading its config back out of the registry.

        The third way in, for the operator who inherits a broken run: they have its id, from a
        pager or a dashboard or a ledger row, and not its config file. The run's header carries the
        config it landed under, so this recovers a `Forecaster` identical to the one that launched
        it — and every method here then works as usual, `retry` included.

        Delegates to `retry_run.config_for_run`, which **refuses loudly rather than returning
        something plausible**: no stored config, a config that no longer validates, or a config
        whose own digest is not ``run_id`` each raise `errors.ConfigError` naming the id. That
        matters most for `retry`, where every one of those failures has a wrong answer available
        that looks like a small repair.

        This is why `retry` still takes no ``run_id`` of its own. A repair is planned from a config;
        what an id buys you is the config, not a second way to plan.
        """
        from .retry_run import config_for_run

        if settings is None and (
            project_id is not None or dataset_id is not None or region is not None
        ):
            import os

            from .settings import Settings

            eff_proj = (
                project_id
                or os.environ.get("SF_PROJECT_ID")
                or os.environ.get("GOOGLE_CLOUD_PROJECT")
                or ""
            )
            eff_region = region or os.environ.get("SF_REGION") or "us-central1"
            eff_ds = dataset_id or os.environ.get("SF_DATASET_ID") or "scale_forecasting"
            if eff_proj:
                settings = Settings(
                    project_id=eff_proj,
                    connection=(
                        os.environ.get("SF_CONNECTION")
                        or f"{eff_proj}.{eff_region}.iceberg-connection"
                    ),
                    warehouse_uri=(
                        os.environ.get("SF_WAREHOUSE_URI")
                        or f"gs://{eff_proj}-forecasting/warehouse"
                    ),
                    dataset_id=eff_ds,
                    region=eff_region,
                )

        return cls(config_for_run(run_id, settings=settings), settings=settings)

    @property
    def config(self) -> RunConfig:
        """The validated run configuration this forecaster will execute."""
        return self._config

    @property
    def run_id(self) -> str:
        """The deterministic run_id for this config (pure hash; no GCP call)."""
        return make_run_id(self._config)

    @property
    def blueprint(self) -> Any:
        """The :class:`~scale_forecasting.auto.ConfigBlueprint` when created via :meth:`auto`."""
        return None if self._auto_session is None else self._auto_session.blueprint

    @property
    def best_model(self) -> str:
        """The winning model or ensemble strategy when created via :meth:`auto`."""
        return "" if self._auto_session is None else self._auto_session.best_model

    @property
    def best_metric(self) -> float:
        """The best backtest score on ``decision_metric`` when created via :meth:`auto`."""
        return float("nan") if self._auto_session is None else self._auto_session.best_metric

    @property
    def decision_metric(self) -> str:
        """The primary evaluation metric used to select the champion in :meth:`auto`."""
        if self._auto_session is not None:
            return self._auto_session.decision_metric
        return str(self._config.backtest.decision_metric)

    def predict_duration(
        self,
        *,
        n_series: int | None = None,
        median_n_obs: float | None = None,
        where: str | None = None,
        borrowed_models: Sequence[str] | None = None,
        calibration: Any = None,
        bq_dry_run_bytes: int | None = None,
    ) -> Any:
        """Predict end-to-end wall-clock duration (`p50`/`p90`) and cloud cost for this config."""
        from .profiling.duration import predict_run_duration

        return predict_run_duration(
            self._config,
            n_series=n_series,
            median_n_obs=median_n_obs,
            where=where,
            borrowed_models=borrowed_models,
            calibration=calibration,
            bq_dry_run_bytes=bq_dry_run_bytes,
        )

    def autofocus_ledger_df(self) -> pd.DataFrame:
        """Return the pass-by-pass `autofocus` audit ledger ``DataFrame`` from :meth:`auto`."""
        import pandas as pd

        if self._auto_session is None:
            return pd.DataFrame()
        return self._auto_session.ledger_df()

    def autofocus_history_df(self) -> pd.DataFrame:
        """Alias for :meth:`autofocus_ledger_df` returning the pass-by-pass `autofocus` ledger."""
        return self.autofocus_ledger_df()

    def autofocus_diff_df(self) -> pd.DataFrame:
        """Return a parameter-by-parameter and score diff DataFrame across `autofocus` passes."""
        import pandas as pd

        if self._auto_session is None:
            return pd.DataFrame()
        return self._auto_session.diff_df()

    def explain_auto_decisions_df(self) -> pd.DataFrame:
        """Return a unified Glass-Box audit ``DataFrame`` combining Pass 1 blueprint rationales
        (including ``[PINNED]`` user constraints) with every executed `autofocus` mutation and its
        realized accuracy lift.
        """
        import pandas as pd

        if self._auto_session is None:
            return pd.DataFrame()
        return self._auto_session.explain_decisions_df()

    def baseline_value_df(self) -> pd.DataFrame:
        """Return the multi-anchor Baseline Value Ladder ``DataFrame`` from :meth:`auto`.

        Compares the session champion against every configured baseline anchor (such as
        ``naive_seasonal``, best plain univariate ``theta``/``holtwinters``, and zero-shot
        foundation baseline ``chronos_bolt``), reporting ``value_added_pct``, Diebold–Mariano
        ``dm_p_value``, and ``covariate_lift_pct``. When a plain univariate or univariate
        foundation model wins as the session champion, also appends ``beaten_complex_challenger``
        rows showing which complex/multivariate/global models and decoy covariates it beat.
        """
        import pandas as pd

        if self._auto_session is None:
            return pd.DataFrame()
        return self._auto_session.baseline_value_df()

    def hierarchy_value_df(self) -> pd.DataFrame:
        """Return per-level (Root / Intermediate / Leaf) accuracy and reconciliation lift from
        :meth:`auto`.
        """
        import pandas as pd

        if self._auto_session is None:
            return pd.DataFrame()
        return self._auto_session.hierarchy_value_df()

    def profile_df(self) -> pd.DataFrame:
        """Return the 7-row Step 0 Data Profile & Readiness ``DataFrame`` for this forecaster."""
        import pandas as pd

        if self._auto_session is not None:
            return self._auto_session.profile_df()
        return pd.DataFrame()

    def compare_models(
        self,
        model_a: str | None = None,
        model_b: str | None = None,
    ) -> pd.DataFrame:
        """Head-to-head model comparison answering *'Is Model A better than Model B?'*.

        Reports score delta, FVA lift %, series-by-series win rate %, and Diebold–Mariano
        $p$-value (`dm_pvalue`). When ``model_a`` is ``None``, defaults to the session/run
        champion; when ``model_b`` is ``None``, compares ``model_a`` against every other model
        evaluated in the run.
        """
        import pandas as pd

        if self._auto_session is not None:
            return self._auto_session.compare_models(model_a, model_b)
        return pd.DataFrame()

    def practitioner_assessment_df(self) -> pd.DataFrame:
        """Return a 7-row Practitioner Trust & Evidence ``DataFrame`` answering the 7 core
        forecasting questions (model vs. baseline, ensemble lift, covariate value vs. overfitting,
        global vs. local pooling, hierarchy reconciliation coherence, horizon stability, and
        production forecast trust).
        """
        import pandas as pd

        if self._auto_session is not None:
            return self._auto_session.practitioner_assessment_df()
        return pd.DataFrame()

    def assess(self) -> str:
        """Return a formatted text report combining the Step 0 Data Profile and the 7-Question
        Practitioner Trust & Evidence Assessment.
        """
        if self._auto_session is not None:
            return self._auto_session.assess()
        return ""

    def preview_next_loop(self) -> Any:
        """Preview the next `autofocus` pass ($k+1$) without executing it."""
        if self._auto_session is None:
            from .errors import ConfigError

            raise ConfigError(
                "preview_next_loop() requires a Forecaster created via Forecaster.auto()."
            )
        from .auto import build_next_loop_preview

        return build_next_loop_preview(self._auto_session)

    def continue_autofocus(
        self,
        *,
        passes: int = 1,
        steps: int | None = None,
        force: bool = False,
    ) -> Forecaster:
        """Execute ``passes`` (or ``steps``) additional `autofocus` passes on this session."""
        if self._auto_session is None:
            from .errors import ConfigError

            raise ConfigError(
                "continue_autofocus() requires a Forecaster created via Forecaster.auto()."
            )
        from .auto import build_next_loop_preview, execute_one_session_pass

        eff_passes = max(1, int(steps if steps is not None else passes))
        session = self._auto_session
        session.max_passes = max(session.max_passes, len(session.passes) + eff_passes)
        last_f: Forecaster = self
        for _ in range(eff_passes):
            preview = build_next_loop_preview(session)
            if not force and not preview.should_continue:
                break
            mut_records = preview.mutations_df.to_dict(orient="records")
            mut_names = (
                tuple(str(r["action"]) for r in mut_records)
                if mut_records
                else ("manual_continue",)
            )
            last_f = execute_one_session_pass(
                session,
                preview.proposed_config,
                pass_index=preview.next_pass_index,
                mutations_applied=mut_names,
                mutations_detail=[{str(k): str(v) for k, v in r.items()} for r in mut_records],
                settings=self._settings,
            )
            self._config = last_f.config
        return self

    def step(
        self,
        *,
        passes: int = 1,
        steps: int | None = None,
        force: bool = False,
    ) -> Forecaster:
        """Execute ``steps`` (default 1) interactive `autofocus` pass(es) on this session (alias for
        ``continue_autofocus(passes=passes, steps=steps, force=force)``).
        """
        return self.continue_autofocus(passes=passes, steps=steps, force=force)

    def dry_run(self) -> DryRunResult:
        """Validate the config and report the planned fan-out + runtime split — touches no GCP.

        Delegates the run_id to `main.run` (``dry_run=True``) so it is the single source of
        truth, then adds the estimated fanout, python/BigQuery model split, and parametric
        duration/cost estimate.
        """
        from . import main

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
        from .airflow_emit import emit_airflow_dag, emit_autofocus_airflow_dag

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
        from .launch_plan import feasibility_report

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
        from . import main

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
        from .review import monitor_run

        return monitor_run(run_id or self.run_id, probe=probe, settings=self._settings)

    def review_run(self, run_id: str | None = None) -> Any:
        """Data-science review of a finished run: bests, metric panel, ensemble lift (`RunReview`).

        Delegates to `review.review_run` for ``run_id`` (default: this config's id) — best model per
        family and overall, the full metric panel aggregated across series, and each ensemble's lift
        over the best base model. The reading counterpart to the offline `review` pointer; pair with
        `review.plot_leaderboard` / `review.plot_metric_distribution`.
        """
        from .review import review_run as _review_run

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
        from .registry.header import header_status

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
        from .errors import ConfigError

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
        from .registry.reads import read_leaderboard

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
        from .dag import dag_nodes, gpu_usefulness_report, plan_dag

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
        from .airflow_emit import emit_airflow_dag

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
        from .registry.jobs import read_run_jobs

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
        from .probes.reconcile import probe_run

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
        from .probes.cancel import cancel_run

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
        from .probes.settle import settle_run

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
        from .retry_run import retry_run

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
        from .registry.jobs import read_run_jobs
        from .registry.reads import read_cell_timing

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
        _ = validate_data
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
        with contextlib.suppress(Exception):  # the closing snapshot is a nicety, never a failure
            final_snap = self.monitor(res.run_id)
        if plot and final_snap is not None and getattr(final_snap, "families", None):
            from .review import plot_progress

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

    def leaderboard_df(
        self, run_id: str | None = None, *, all_metrics: bool = False
    ) -> pd.DataFrame:
        """Return a ranked leaderboard ``DataFrame`` for ``run_id`` (default: this config's id).

        Delegates to `review_run` and `review.build_leaderboard_frame`. Pass ``all_metrics=True``
        to include ``mean_<metric>`` and ``p50_<metric>`` for all 21 evaluation metrics.
        """
        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            return self._auto_session.leaderboard_df.copy()

        if (
            self._auto_session is None
            and (self._oof_df is not None or self._data is not None)
            and (run_id is None or run_id == self.run_id)
        ):
            import numpy as np
            import pandas as pd

            _, loc_oof, _ = self._resolve_track_k_frames()
            if loc_oof is not None and not loc_oof.empty and "model_type" in loc_oof.columns:
                rows: list[dict[str, Any]] = []
                for mtype, grp in loc_oof.groupby("model_type", sort=False):
                    yt = pd.to_numeric(grp["y_true"], errors="coerce").to_numpy(dtype=np.float64)
                    yh = pd.to_numeric(grp["yhat"], errors="coerce").to_numpy(dtype=np.float64)
                    mask = np.isfinite(yt) & np.isfinite(yh)
                    denom = float(np.sum(np.abs(yt[mask]))) if np.any(mask) else 0.0
                    wape = (
                        float(np.sum(np.abs(yt[mask] - yh[mask])) / denom) if denom > 1e-12 else 0.0
                    )
                    mae = float(np.mean(np.abs(yt[mask] - yh[mask]))) if np.any(mask) else 0.0
                    n_cells = int(grp["ts_id"].nunique()) if "ts_id" in grp.columns else 1
                    rows.append(
                        {
                            "rank": 0,
                            "model_type": str(mtype),
                            "family": "statistical",
                            "n_cells": n_cells,
                            "mean_wape": wape,
                            "mean_mae": mae,
                            "wape": wape,
                            "mae": mae,
                        }
                    )
                lb = (
                    pd.DataFrame(rows)
                    .sort_values("mean_wape", kind="mergesort")
                    .reset_index(drop=True)
                )
                if not lb.empty:
                    lb["rank"] = np.arange(1, len(lb) + 1, dtype=int)
                return lb

        from .review import build_leaderboard_frame

        return build_leaderboard_frame(self.review_run(run_id), all_metrics=all_metrics)

    def leaderboard(self, run_id: str | None = None, *, all_metrics: bool = False) -> pd.DataFrame:
        """Alias for :meth:`leaderboard_df` matching :meth:`RunResult.leaderboard`."""
        return self.leaderboard_df(run_id, all_metrics=all_metrics)

    def oof_df(
        self,
        run_id: str | None = None,
        *,
        ts_ids: Sequence[str] | None = None,
        models: Sequence[str] | None = None,
        limit: int = 50000,
    ) -> pd.DataFrame:
        """Return a ``DataFrame`` of out-of-fold (OOF) backtest predictions for ``run_id``."""
        import pandas as pd

        from .registry.reads import read_oof

        if (
            self._oof_df is None
            and self._auto_session is None
            and self._data is not None
            and (run_id is None or run_id == self.run_id)
        ):
            self._resolve_track_k_frames(limit=limit)

        if self._oof_df is not None and (run_id is None or run_id == self.run_id):
            df = self._oof_df.copy()
            if ts_ids is not None:
                df = df[df["ts_id"].isin(list(ts_ids))]
            if models is not None:
                df = df[df["model_type"].isin(list(models))]
            return df.reset_index(drop=True)

        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            df = self._auto_session.oof_df.copy()
            if ts_ids is not None:
                df = df[df["ts_id"].isin(list(ts_ids))]
            if models is not None:
                df = df[df["model_type"].isin(list(models))]
            return df.reset_index(drop=True)

        rid = run_id or self.run_id
        rows = read_oof(
            rid,
            ts_ids=list(ts_ids) if ts_ids is not None else None,
            models=list(models) if models is not None else None,
            limit=limit,
            settings=self._settings,
        )
        return pd.DataFrame.from_records(rows) if rows else pd.DataFrame()

    def predictions_df(
        self,
        run_id: str | None = None,
        *,
        ts_id: str | None = None,
        ts_ids: Sequence[str] | None = None,
        models: Sequence[str] | None = None,
        include_history: bool = True,
        include_oof: bool = True,
        history_tail: int = 120,
        series_limit: int | None = None,
        limit: int = 10000,
    ) -> pd.DataFrame:
        """Return a tidy ``DataFrame`` of forecasts (plus optional OOF and historical actuals) for
        ``run_id``.

        Columns: ``ts_id``, ``segment`` (``"history"`` / ``"oof"`` / ``"forecast"``),
        ``model_type``, ``ds``, ``y_true``, ``yhat``, ``yhat_lower``, ``yhat_upper``, ``fold_id``.
        """
        from .registry.reads import read_oof, read_predictions, read_series_history
        from .review import build_predictions_frame

        if (
            self._predictions_df is None
            and self._auto_session is None
            and self._data is not None
            and (run_id is None or run_id == self.run_id)
        ):
            self._resolve_track_k_frames(limit=limit)

        if self._predictions_df is not None and (run_id is None or run_id == self.run_id):
            df = self._predictions_df.copy()
            if ts_id is not None:
                df = df[df["ts_id"] == ts_id]
            elif ts_ids is not None:
                df = df[df["ts_id"].isin(list(ts_ids))]
            if models is not None and "model_type" in df.columns:
                df = df[df["model_type"].isin(list(models))]
            return df.reset_index(drop=True)

        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            df = self._auto_session.predictions_df.copy()
            if ts_id is not None:
                df = df[df["ts_id"] == ts_id]
            elif ts_ids is not None:
                df = df[df["ts_id"].isin(list(ts_ids))]
            if models is not None:
                df = df[(df["segment"] == "history") | (df["model_type"].isin(list(models)))]
            return df.reset_index(drop=True)

        rid = run_id or self.run_id
        ts_list = [ts_id] if ts_id is not None else (list(ts_ids) if ts_ids is not None else None)
        model_list = list(models) if models is not None else None
        pred_rows = read_predictions(
            rid, ts_ids=ts_list, models=model_list, limit=limit, settings=self._settings
        )
        resolved_ts = ts_list or (
            list(dict.fromkeys(str(r["ts_id"]) for r in pred_rows)) if pred_rows else None
        )
        if series_limit is not None and resolved_ts is not None:
            resolved_ts = resolved_ts[: max(1, series_limit)]
            pred_rows = [r for r in pred_rows if str(r["ts_id"]) in set(resolved_ts)]
        oof_rows = (
            read_oof(
                rid, ts_ids=resolved_ts, models=model_list, limit=limit, settings=self._settings
            )
            if include_oof
            else None
        )
        hist_rows = (
            read_series_history(
                rid, ts_ids=resolved_ts, history_tail=history_tail, settings=self._settings
            )
            if include_history
            else None
        )
        return build_predictions_frame(pred_rows, oof_rows=oof_rows, history_rows=hist_rows)

    def plot_forecasts(
        self,
        run_id: str | None = None,
        *,
        ts_id: str | None = None,
        ts_ids: Sequence[str] | None = None,
        models: Sequence[str] | None = None,
        max_series: int = 3,
        history_tail: int = 120,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot historical actuals, backtest OOF trajectories, and future forecasts with 80%
        prediction intervals for up to ``max_series`` series on ``run_id``.
        """
        from .registry.reads import read_predictions
        from .review import plot_forecasts_frame

        rid = run_id or self.run_id
        effective_ts_ids = [ts_id] if ts_id is not None else ts_ids
        chosen_ts = list(effective_ts_ids)[: max(1, max_series)] if effective_ts_ids else None
        if chosen_ts is None:
            sample_preds = read_predictions(
                rid,
                models=list(models) if models else None,
                limit=max(500, max_series * 100),
                settings=self._settings,
            )
            chosen_ts = list(dict.fromkeys(str(r["ts_id"]) for r in sample_preds))[
                : max(1, max_series)
            ]
        frame = self.predictions_df(
            rid,
            ts_ids=chosen_ts,
            models=models,
            include_history=True,
            include_oof=True,
            history_tail=history_tail,
        )
        return plot_forecasts_frame(
            frame,
            ts_ids=chosen_ts,
            models=models,
            max_series=max_series,
            history_tail=history_tail,
            ax=ax,
            title=title or rid,
        )

    def plot_series(
        self,
        ts_id: str | None = None,
        *,
        run_id: str | None = None,
        models: Sequence[str] | None = None,
        history_tail: int = 120,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Convenience wrapper around :meth:`plot_forecasts` for a single ``ts_id``."""
        return self.plot_forecasts(
            run_id,
            ts_id=ts_id,
            models=models,
            max_series=1,
            history_tail=history_tail,
            ax=ax,
            title=title,
        )

    def hierarchy_df(self, run_id: str | None = None, *, limit: int = 20000) -> pd.DataFrame:
        """Summarize hierarchical predictions by level (``total``, ``aggregate``, ``bottom``) and
        verify additive coherence ($\\max_t |\\hat{y}_{\\text{total},t} - \\sum_b \\hat{y}_{b,t}|$)
        for ``run_id``.
        """
        from .registry.reads import read_predictions
        from .review import build_hierarchy_frame

        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            return build_hierarchy_frame(self._auto_session.raw_predictions_df.to_dict("records"))

        rid = run_id or self.run_id
        rows = read_predictions(rid, limit=limit, settings=self._settings)
        return build_hierarchy_frame(rows)

    def plot_hierarchy(
        self,
        run_id: str | None = None,
        *,
        model_type: str | None = None,
        limit: int = 20000,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot the top-level (``__total__``) forecast against the sum of bottom-level leaf
        forecasts for ``run_id`` to visually verify hierarchical coherence.
        """
        from .registry.reads import read_predictions
        from .review import plot_hierarchy_frame

        rid = run_id or self.run_id
        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            return plot_hierarchy_frame(
                self._auto_session.raw_predictions_df.to_dict("records"),
                model_type=model_type,
                ax=ax,
                title=title or rid,
            )
        rows = read_predictions(rid, limit=limit, settings=self._settings)
        return plot_hierarchy_frame(rows, model_type=model_type, ax=ax, title=title or rid)

    def best_params_df(self, run_id: str | None = None, *, limit: int = 5000) -> pd.DataFrame:
        """Return a ``DataFrame`` unpacking ``forecast_metadata.best_params`` for ``run_id``.

        Includes both Optuna HPO winning hyperparameters (for base models) and learned ensemble
        stacking weights (``nnls`` / ``ridge`` / ``xgb`` for ``ensemble_*`` rows).
        """
        from .registry.reads import read_best_params

        rid = run_id or self.run_id
        return build_best_params_frame(read_best_params(rid, limit=limit, settings=self._settings))

    def jobs_df(self, run_id: str | None = None) -> pd.DataFrame:
        """Return a tidy ``DataFrame`` of per-family job execution traces from ``v_run_jobs`` for
        ``run_id`` (default: this config's id), including direct Google Cloud Console URLs.
        """
        from dataclasses import asdict

        import pandas as pd

        cols = [
            "family",
            "job_key",
            "system_job_id",
            "runtime",
            "status",
            "attempt",
            "hardware",
            "gpu_type",
            "spark_mode",
            "runtime_seconds",
            "console_url",
        ]
        traces = self.jobs(run_id)
        if not traces:
            return pd.DataFrame(columns=cols)
        ds_ref = self._resolved_dataset_ref()
        eff_proj = ds_ref.split(".", 1)[0] if ds_ref and "." in ds_ref else None
        eff_reg = self._settings.region if self._settings is not None else None
        records: list[dict[str, Any]] = []
        for trace in traces:
            rec = asdict(trace)
            rec["console_url"] = trace.console_url(project_id=eff_proj, region=eff_reg)
            records.append(rec)
        return pd.DataFrame.from_records(records, columns=cols)

    def console_urls(self, run_id: str | None = None, *, region: str | None = None) -> Any:
        """Return clickable Google Cloud Console & BigQuery Studio Agent deep links for this run."""
        return self.registry().console_urls(run_id=run_id or self.run_id, region=region)

    def cohorts_df(self, run_id: str | None = None) -> pd.DataFrame:
        """Return a ``DataFrame`` of backtest cohort coverage, achieved fold histograms, refit
        modes, ``staleness_gap``, and holdout-fold ``pooled_wape`` for ``run_id``.
        """
        from .review import build_cohorts_frame

        return build_cohorts_frame(self.review_run(run_id))

    def calibration(self, run_id: str | None = None) -> Any:
        """Return the `review.CalibrationReport` for ``run_id`` (point-forecast arm selection and
        per-step prediction-interval coverage).
        """
        from .review import calibration_report

        return calibration_report(run_id or self.run_id, settings=self._settings)

    def calibration_df(
        self,
        run_id: str | None = None,
        *,
        by: str | None = None,
    ) -> Any:
        """Return ``(arms_df, coverage_df)`` ``DataFrame``s from `calibration` for ``run_id`` (or a
        single ``DataFrame`` when ``by='horizon'`` or ``by='arms'``).
        """
        from .review import build_calibration_frames

        arms_df, cov_df = build_calibration_frames(self.calibration(run_id))
        if by == "horizon":
            return cov_df
        if by == "arms":
            return arms_df
        return arms_df, cov_df

    def plot_calibration(
        self,
        run_id: str | None = None,
        *,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot empirical interval coverage and mean interval width by horizon step ($h = 1 \\dots
        H$) against the nominal coverage target for ``run_id``.
        """
        from .review import plot_calibration

        return plot_calibration(self.calibration(run_id), ax=ax, title=title)

    def ensemble_weights_df(self, run_id: str | None = None, *, limit: int = 5000) -> pd.DataFrame:
        """Return a long-form ``DataFrame`` of learned ensemble stacking weights (`nnls`, `ridge`,
        `xgb`) unpacked from ``forecast_metadata.best_params`` for ``run_id``.
        """
        from .registry.reads import read_best_params
        from .review import build_ensemble_weights_frame

        rid = run_id or self.run_id
        return build_ensemble_weights_frame(
            read_best_params(rid, limit=limit, settings=self._settings)
        )

    def plot_ensemble_weights(
        self,
        run_id: str | None = None,
        *,
        limit: int = 5000,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot normalized base-model weights across learned ensemble strategies (`nnls`, `ridge`,
        `xgb`) as a horizontal stacked bar chart for ``run_id``.
        """
        from .review import plot_ensemble_weights

        rid = run_id or self.run_id
        return plot_ensemble_weights(
            self.ensemble_weights_df(rid, limit=limit),
            ax=ax,
            title=title or f"{rid} — Learned Ensemble Weights",
        )

    def explain_forecast(
        self,
        run_id: str | None = None,
        *,
        ts_id: str | None = None,
        model_type: str | None = None,
        seasonal_period: int = 7,
        history_tail: int = 120,
    ) -> pd.DataFrame:
        """Decompose a series' historical trajectory, OOF backtest, and future forecast into
        structural trend, level shift, seasonal cycle, exogenous covariate attribution, and OOF
        residuals / interval width for ``run_id``.
        """
        import pandas as pd

        from .registry.reads import read_series_covariates
        from .review import explain_forecast_frame

        rid = run_id or self.run_id
        pred_df = self.predictions_df(
            rid,
            ts_id=ts_id,
            models=[model_type] if model_type is not None else None,
            include_history=True,
            include_oof=True,
            history_tail=history_tail,
            series_limit=1 if ts_id is None else None,
        )
        if pred_df.empty:
            return explain_forecast_frame(pred_df)
        chosen_ts = ts_id or str(pred_df["ts_id"].iloc[0])
        cov_rows = read_series_covariates(
            rid, ts_id=chosen_ts, history_tail=history_tail, settings=self._settings
        )
        cov_df = pd.DataFrame.from_records(cov_rows) if cov_rows else None
        return explain_forecast_frame(
            pred_df,
            ts_id=chosen_ts,
            model_type=model_type,
            seasonal_period=seasonal_period,
            covariate_df=cov_df,
        )

    def plot_forecast_explanation(
        self,
        run_id: str | None = None,
        *,
        ts_id: str | None = None,
        model_type: str | None = None,
        seasonal_period: int = 7,
        history_tail: int = 120,
        title: str | None = None,
    ) -> Any:
        """Render a 4-panel forecast explainability & decomposition chart for one series and model
        on ``run_id``.
        """
        from .review import plot_forecast_explanation

        df = self.explain_forecast(
            run_id,
            ts_id=ts_id,
            model_type=model_type,
            seasonal_period=seasonal_period,
            history_tail=history_tail,
        )
        return plot_forecast_explanation(df, history_tail=history_tail, title=title)

    def attributions_df(
        self,
        run_id: str | None = None,
        *,
        ts_id: str | list[str] | None = None,
        models: str | list[str] | None = None,
        model_type: str | None = None,
        level: str = "global",
        limit: int = 5000,
    ) -> pd.DataFrame:
        """Return a tidy ``DataFrame`` of Tier 1 (``level="global"``) or Tier 2 (``level="local"``)
        feature attributions for ``run_id``.

        - ``level="global"`` reads ``forecast_metadata.fit_diagnostics["feature_attributions"]``
          and returns ``["ts_id", "model_type", "compute_engine", "feature", "importance"]``.
        - ``level="local"`` reads per-horizon-step ``forecast_predictions.explanations`` and
          returns ``["ts_id", "model_type", "compute_engine", "forecast_date", "yhat",
          "baseline_score", "feature", "attribution"]``.
        """
        from .registry.reads import read_feature_attributions
        from .review import build_attributions_frame

        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            return self._auto_session.attributions_df.copy()

        rid = run_id or self.run_id
        ts_list = [ts_id] if isinstance(ts_id, str) else (list(ts_id) if ts_id else None)
        eff_models = models if models is not None else model_type
        model_list = (
            [eff_models]
            if isinstance(eff_models, str)
            else (list(eff_models) if eff_models else None)
        )
        rows = read_feature_attributions(
            rid,
            ts_ids=ts_list,
            models=model_list,
            level=level,
            limit=limit,
            settings=self._settings,
        )
        return build_attributions_frame(rows, level=level)

    def plot_attributions(
        self,
        run_id: str | None = None,
        *,
        ts_id: str | None = None,
        model_type: str | None = None,
        level: str = "global",
        top_k: int = 12,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot Tier 1 global driver importance or Tier 2 per-horizon-step local feature
        attributions for ``run_id``.
        """
        from .review import plot_attributions

        df = self.attributions_df(
            run_id,
            ts_id=ts_id,
            models=[model_type] if model_type else None,
            level=level,
        )
        return plot_attributions(
            df,
            ts_id=ts_id,
            model_type=model_type,
            top_k=top_k,
            ax=ax,
            title=title,
        )

    def reensemble(
        self,
        strategies: list[str] | None = None,
        *,
        run_id: str | None = None,
    ) -> str:
        """Execute post-hoc re-ensembling on an already-completed run without re-fitting base
        models; return the resulting ``ensemble_id``.

        Delegates to `ensemble_run.run_ensembles` with ``strategies`` overriding the config's
        ``ensemble.strategies`` block. New strategies land under a distinct ``ensemble_id`` and
        appear alongside existing ensembles on ``v_model_leaderboard``.
        """
        from .ensemble_run import override_ensemble as _override_ensemble
        from .ensemble_run import run_ensembles
        from .registry.ids import make_ensemble_id
        from .registry.tables import resolve_settings

        cfg = _override_ensemble(self._config, strategies)
        if not cfg.ensemble.enabled:
            cfg = _override_ensemble(
                self._config, list(cfg.ensemble.strategies) or ["mean", "median", "inverse_error"]
            )
        rid = run_id or self.run_id
        resolved = resolve_settings(self._settings)
        run_ensembles(cfg, rid, settings=resolved)
        return make_ensemble_id(cfg.ensemble)

    def ensemble_runs(
        self,
        source_run_ids: Sequence[str],
        strategies: list[str] | None = None,
        *,
        target_run_id: str | None = None,
    ) -> str:
        """Blend base models across multiple completed runs into a consolidated cross-run ensemble;
        return ``target_run_id``.

        Convenience forwarder to `Registry.ensemble_runs` (`ensemble_run.ensemble_cross_runs`). If
        ``source_run_ids`` contains a single run id distinct from ``self.run_id``, ``self.run_id``
        is automatically prepended so ``forecaster_b.ensemble_runs([run_a_id])`` combines ``run_b``
        with ``run_a``.
        """
        ids = list(source_run_ids)
        if len(ids) == 1 and ids[0] != self.run_id:
            ids = [self.run_id, ids[0]]
        return self.registry().ensemble_runs(
            ids, strategies=strategies, target_run_id=target_run_id
        )

    def _resolved_dataset_ref(self) -> str | None:
        """``project.dataset`` from the injected/resolved `Settings`, or ``None`` if
        unresolvable (missing ``SF_*`` env) — keeps `review` graceful offline.

        The **registry** dataset: what a `RunResult` points at is the results + views, not the
        source panel."""
        settings = self._settings
        if settings is None:
            from .errors import ConfigError
            from .settings import Settings

            try:
                settings = Settings.resolve()
            except ConfigError:
                return None
        return settings.registry_dataset_ref

    def registry(self) -> Registry:
        """A `Registry` handle for the registry this config's runs land in.

        The lifecycle verbs (`Registry.doctor`, `Registry.drop_run`, …) are keyed on the *registry*,
        not on a config, so they live on their own object — but reaching them from the `Forecaster`
        you already have is the common case (`f.registry().drop_run(f.run_id)`).
        """
        return Registry(settings=self._settings)


class Registry:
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

            from .errors import ConfigError
            from .settings import Settings as _Settings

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

            from .errors import ConfigError
            from .settings import Settings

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
        from .registry import ops

        return ops.init(settings=self._settings, create_dataset=create_dataset)

    def doctor(self) -> Any:
        """A read-only `registry.ops.DoctorReport` — row counts, stuck runs, orphaned artifacts."""
        from .registry import ops

        return ops.doctor(settings=self._settings)

    def calibrate_duration_model(self, *, limit_runs: int = 500) -> Any:
        """Calibrate parametric wall-clock & provisioning priors from this BigQuery registry."""
        from .profiling.duration import calibrate_duration_from_registry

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

        from .registry.reads import RECENT_RUNS_COLUMNS, read_recent_runs

        cols = list(RECENT_RUNS_COLUMNS)
        rows = read_recent_runs(limit=limit, status=status, settings=self._settings)
        if not rows:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame.from_records(rows, columns=cols)

    def probe(self, run_id: str, job: str | None = None) -> Any:
        """Reconcile ``run_id`` against its live cloud runtime (`probes.reconcile.probe_run`)."""
        from .probes.reconcile import probe_run

        return probe_run(run_id, job=job, settings=self._settings)

    def close_runs(self, *run_ids: str, yes: bool = False) -> Any:
        """Finalize abandoned ``RUNNING`` headers to what their job rows already imply.

        No arguments means every stuck header in this registry. Preview unless ``yes``. Deletes
        nothing and skips any run with a job row that is not yet terminal — probe those first.
        `Forecaster.monitor` (``probe=True``) is the usual way in, but it needs a config;
        `probes.reconcile.probe_run` takes a bare ``run_id``, which is what you have here. See
        `registry.ops.close_runs`.
        """
        from .registry import ops

        return ops.close_runs(list(run_ids) or None, settings=self._settings, yes=yes)

    def drop_run(self, *run_ids: str, yes: bool = False, force: bool = False) -> Any:
        """Delete named run(s) — artifacts, then BQML models, then rows. Preview unless ``yes``.

        See `registry.ops.drop_run` for the ordering rule and the in-flight refusal ``force``
        overrides.
        """
        from .registry import ops

        return ops.drop_run(list(run_ids), settings=self._settings, yes=yes, force=force)

    def sweep_orphans(self, *, yes: bool = False) -> Any:
        """Delete artifacts under this registry with no ``run_registry`` row.

        Preview unless ``yes``. See `registry.ops.sweep_orphans`.
        """
        from .registry import ops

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
        from .ray_reaper import DEFAULT_MIN_AGE_SECONDS, reap_clusters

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
        from .registry import ops

        return ops.snapshot(
            suffix, settings=self._settings, into=into, expiration_days=expiration_days
        )

    def export(self, destination_root: str, *, fmt: str = "PARQUET") -> dict[str, str]:
        """Export every registry table to GCS; returns ``{table: destination prefix}``."""
        from .registry import ops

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
        from .ensemble_run import ensemble_cross_runs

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

        from .diagnostics import compute_realized_accuracy
        from .registry.reads import read_oof, read_predictions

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

        from .diagnostics import compute_revision_stability
        from .registry.reads import read_predictions

        by_run: dict[str, pd.DataFrame] = {}
        for rid in run_ids:
            rows = read_predictions(rid, limit=limit, settings=self._settings)
            by_run[str(rid)] = pd.DataFrame.from_records(rows) if rows else pd.DataFrame()
        return compute_revision_stability(by_run, jump_threshold_pct=jump_threshold_pct)

    def _forecaster_for_run(self, run_id: str) -> Forecaster:
        """Recover a `Forecaster` for ``run_id`` from ``run_registry.raw_config`` (falling back to
        a minimal config shell when inspecting OOF rows on a run with no stored config).
        """
        shell = Forecaster(
            RunConfig.model_validate(
                {
                    "run_name": "registry-inspect",
                    "data": {"source_table": "synthetic_daily_series"},
                    "models": ["naive_seasonal"],
                }
            ),
            settings=self._settings,
        )
        return Forecaster(shell._effective_config_for_run(run_id), settings=self._settings)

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

        from .registry.reads import read_executive_sop_summary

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
        from .bq_agent.probe import probe_bq_agent_access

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
        from .bq_agent.client import ensure_registry_agent

        return ensure_registry_agent(settings=self._settings, **kwargs)

    def get_bq_agent(self, *, agent_id: str | None = None, location: str = "global") -> Any:
        """Return the registered BigQuery `DataAgent` metadata dict, or ``None`` if not yet
        registered (`bq_agent.client.get_registry_agent`).
        """
        from .bq_agent.client import get_registry_agent

        return get_registry_agent(
            agent_id=agent_id,
            location=location,
            settings=self._settings,
        )

    def delete_bq_agent(self, *, agent_id: str | None = None, location: str = "global") -> bool:
        """Delete the registered BigQuery `DataAgent` if it exists; returns ``True`` when deleted
        (`bq_agent.client.delete_registry_agent`).
        """
        from .bq_agent.client import delete_registry_agent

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
        from .bq_agent.client import ask_registry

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
        from .bq_agent.client import BQChatSession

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
        from .bq_agent.console_urls import build_registry_console_urls

        ds_ref = self.dataset_ref
        proj = ds_ref.split(".", 1)[0] if ds_ref and "." in ds_ref else None
        ds = ds_ref.split(".", 1)[1] if ds_ref and "." in ds_ref else "scale_forecasting"
        eff_region = region or (
            self._settings.region if self._settings is not None else "us-central1"
        )
        warehouse = self._settings.warehouse_uri if self._settings is not None else None
        if warehouse is None and proj:
            from .errors import ConfigError
            from .settings import Settings

            with contextlib.suppress(ConfigError):
                warehouse = Settings.resolve().warehouse_uri

        job_rows: list[dict[str, Any]] = []
        if run_id and proj:
            from .registry.jobs import read_run_jobs

            with contextlib.suppress(Exception):
                job_rows = read_run_jobs(run_id, settings=self._settings)

        from .bq_agent.rest import resolve_project_number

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


def build_explain_frame(cfg: RunConfig) -> pd.DataFrame:
    """Build a per-family execution plan ``DataFrame`` for ``cfg`` — pure, offline, no GCP.

    One row per node in `dag.plan_dag` (each active model family plus the downstream ``ensemble``
    node when enabled), summarizing ``run_id``, ``family``, ``job_key``, ``runtime``,
    ``machine_type``, ``workers``, ``hardware``, ``gpu_type``, ``models``, ``training_modes``,
    ``n_series``, ``n_folds``, ``expected_cells``, ``covariates``, and ``depends_on``.
    """
    import pandas as pd

    from .dag import dag_nodes, plan_dag
    from .models import get_model

    run_dag = plan_dag(cfg)
    nodes = dag_nodes(run_dag)
    jobs_by_fam = {j.family: j for j in run_dag.jobs}
    workload = estimate_workload(cfg)

    cov_parts: list[str] = []
    if cfg.features.known_future_covariates:
        cov_parts.append(f"future({len(cfg.features.known_future_covariates)})")
    if cfg.features.past_covariates:
        cov_parts.append(f"past({len(cfg.features.past_covariates)})")
    if cfg.features.static_covariates:
        cov_parts.append(f"static({len(cfg.features.static_covariates)})")
    cov_summary = ", ".join(cov_parts) if cov_parts else "none"

    records: list[dict[str, Any]] = []
    for node in nodes:
        fjob = jobs_by_fam.get(node.family)
        comp = fjob.compute if fjob is not None else None
        # The three branches bind these to different shapes — SQL nodes have no machine; a family
        # node's shape may be unresolved (``None``) until the submitter sizes it.
        modes_str: str
        machine_type: str | None
        workers: int | None
        if node.family == "ensemble":
            models_str = ", ".join(f"ensemble_{s}" for s in cfg.ensemble.strategies)
            modes_str = cfg.compute.ensemble.mode
            n_cells = (
                workload.n_series * len(cfg.ensemble.strategies)
                if workload.n_series is not None
                else None
            )
            machine_type = "sql"
            workers = 1
        elif node.family == "native":
            models_str = ", ".join(node.models)
            modes_str = ", ".join(f"{m}:local" for m in node.models)
            n_cells = (
                workload.n_series * len(node.models) if workload.n_series is not None else None
            )
            machine_type = "sql"
            workers = 1
        else:
            models_str = ", ".join(node.models)
            modes_list: list[str] = []
            for m in node.models:
                m_cls = get_model(m)
                default_mode = "global" if m_cls.family == "automl" else "local"
                m_mode = str(cfg.model_params.get(m, {}).get("training_mode", default_mode))
                modes_list.append(f"{m}:{m_mode}")
            modes_str = ", ".join(modes_list)
            n_cells = (
                workload.n_series * len(node.models) if workload.n_series is not None else None
            )
            machine_type = comp.machine_type if comp is not None else "auto"
            workers = comp.workers if comp is not None else 1
            if (
                comp is not None
                and comp.workers is not None
                and (comp.runtime == "vertex" or (comp.runtime == "gke" and comp.gke_mode == "job"))
            ):
                from .engines.vertex_engine import effective_worker_count

                workers = effective_worker_count(
                    cfg,
                    node.models,
                    comp.workers,
                    n_series=workload.n_series,
                )

        records.append(
            {
                "run_id": run_dag.run_id,
                "family": node.family,
                "job_key": node.job_key,
                "runtime": node.runtime,
                "machine_type": machine_type,
                "workers": workers,
                "hardware": node.hardware or "sql",
                "gpu_type": node.gpu_type,
                "models": models_str,
                "training_modes": modes_str,
                "n_series": workload.n_series,
                "n_folds": workload.n_folds,
                "expected_cells": n_cells,
                "covariates": cov_summary,
                "depends_on": ", ".join(node.depends_on) if node.depends_on else "",
            }
        )
    return pd.DataFrame.from_records(records)


def build_variant_matrix_frame(cfg: RunConfig) -> pd.DataFrame:
    """Build a per-variant taxonomy and spec-hash ``DataFrame`` for ``cfg`` — pure, offline."""
    import pandas as pd

    from .features import resolve_model_variant
    from .registry.ids import make_model_spec_hash

    cols = [
        "model_type",
        "base_model",
        "variant_tag",
        "family",
        "scope_capability",
        "training_mode",
        "cov_profile",
        "is_univariate",
        "covariates_used",
        "model_spec_hash",
    ]
    records: list[dict[str, Any]] = []
    for m in cfg.models:
        spec = resolve_model_variant(cfg, m)
        records.append(
            {
                "model_type": m,
                "base_model": spec.base_model,
                "variant_tag": spec.variant_tag,
                "family": str(spec.model_cls.family),
                "scope_capability": spec.scope_capability,
                "training_mode": spec.training_mode,
                "cov_profile": spec.cov_profile,
                "is_univariate": spec.is_univariate,
                "covariates_used": ", ".join(spec.covariates_used),
                "model_spec_hash": make_model_spec_hash(m, cfg),
            }
        )
    return pd.DataFrame.from_records(records, columns=cols)


def build_best_params_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Unpack ``read_best_params`` rows (with JSON ``best_params``) into a tidy ``DataFrame``
    (pure, offline).
    """
    import json

    import pandas as pd

    cols = [
        "ts_id",
        "model_type",
        "compute_engine",
        "is_ensemble",
        "best_params_json",
        "best_params",
        "fit_seconds",
        "wape",
        "mae",
        "rmse",
        "mase",
    ]
    if not rows:
        return pd.DataFrame(columns=cols)
    records: list[dict[str, Any]] = []
    for r in rows:
        raw_bp = r.get("best_params")
        parsed: Any = None
        if isinstance(raw_bp, str) and raw_bp:
            try:
                parsed = json.loads(raw_bp)
            except ValueError:
                parsed = raw_bp
        elif isinstance(raw_bp, dict):
            parsed = raw_bp
        records.append(
            {
                "ts_id": str(r.get("ts_id") or ""),
                "model_type": str(r.get("model_type") or ""),
                "compute_engine": r.get("compute_engine"),
                "is_ensemble": r.get("ensemble_id") is not None,
                "best_params_json": (
                    json.dumps(parsed, sort_keys=True) if isinstance(parsed, dict) else str(raw_bp)
                ),
                "best_params": parsed,
                "fit_seconds": r.get("fit_seconds"),
                "wape": r.get("wape"),
                "mae": r.get("mae"),
                "rmse": r.get("rmse"),
                "mase": r.get("mase"),
            }
        )
    return pd.DataFrame.from_records(records, columns=cols)


def _duration_s(start: Any, end: Any, fallback: Any) -> float | None:
    """Seconds between two timestamps, or ``fallback`` when the pair can't yield a span."""
    if start is not None and end is not None:
        return (end - start).total_seconds()
    return float(fallback) if fallback is not None else None


def build_trace_frame(
    job_rows: list[dict[str, Any]], cell_rows: list[dict[str, Any]]
) -> pd.DataFrame:
    """Stack per-job and per-cell timing rows into one long-form trace frame — pure, no I/O.

    ``job_rows`` are ``v_run_jobs`` rows (see `registry.jobs.read_run_jobs`) and ``cell_rows`` are
    per-cell timing rows (see `registry.reads.read_cell_timing`); this is the pure assembly step
    `Forecaster.trace` calls after reading them, split out so it unit-tests without GCP. Each input
    row becomes one span record with the shared `_TRACE_COLUMNS` schema: a job lands on its
    ``family`` lane, a cell on its ``worker_id`` lane, so a plot can show the DAG over the workers
    that ran it. Rows without a start stamp are dropped (nothing to place on a timeline); a row with
    a start but no end (a job that never recorded completion) keeps a zero-width span at its start.
    Returns an empty frame carrying the columns when both inputs are empty.
    """
    import pandas as pd

    records: list[dict[str, Any]] = []
    for r in job_rows:
        start = r.get("started_at")
        if start is None:
            continue
        end = r.get("ended_at")
        records.append(
            {
                "kind": "job",
                "lane": r.get("family") or "",
                "label": r.get("family") or r.get("job_id") or "",
                "start": start,
                "end": end if end is not None else start,
                "duration_s": _duration_s(start, end, r.get("runtime_seconds")),
                "status": r.get("status"),
                "runtime": r.get("runtime"),
                "model_type": None,
                "ts_id": None,
            }
        )
    for r in cell_rows:
        start = r.get("cell_started_at")
        if start is None:
            continue
        end = r.get("cell_ended_at")
        model_type = r.get("model_type")
        ts_id = r.get("ts_id")
        records.append(
            {
                "kind": "cell",
                "lane": r.get("worker_id") or "",
                "label": f"{model_type}:{ts_id}",
                "start": start,
                "end": end if end is not None else start,
                "duration_s": _duration_s(start, end, None),
                "status": None,
                "runtime": r.get("compute_engine"),
                "model_type": model_type,
                "ts_id": ts_id,
            }
        )
    return pd.DataFrame.from_records(records, columns=list(_TRACE_COLUMNS))


def plot_trace(frame: pd.DataFrame, *, ax: Any = None, title: str = "run trace") -> Any:
    """Render a `build_trace_frame` frame as a Gantt/waterfall and return the matplotlib ``Axes``.

    A convenience over the frame (the frame is the real deliverable): one horizontal bar per span,
    lanes stacked on the y-axis (jobs and cells kept apart so a ``family`` job and a ``worker_id``
    cell never share a track), colored by ``kind`` (job vs cell). Pass an existing ``ax`` to compose
    into a larger figure, or let it create one. matplotlib imports lazily here so it never touches
    the near-instant ``import scale_forecasting`` path. An empty frame renders an empty titled axes
    rather than raising.
    """
    from .errors import require_extra

    require_extra("notebook", purpose="Plotting")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(11, 6))
    ax.set_title(title if not frame.empty else f"{title} (no timed rows)")
    if frame.empty:
        return ax

    lane_keys = list(dict.fromkeys(zip(frame["kind"], frame["lane"], strict=True)))
    colors = {"job": "#4C72B0", "cell": "#DD8452"}
    for y, (kind, lane) in enumerate(lane_keys):
        grp = frame[(frame["kind"] == kind) & (frame["lane"] == lane)]
        spans = [
            (mdates.date2num(row.start), mdates.date2num(row.end) - mdates.date2num(row.start))
            for row in grp.itertuples(index=False)
        ]
        ax.broken_barh(spans, (y - 0.4, 0.8), facecolors=colors.get(kind, "#999999"))
    ax.set_yticks(range(len(lane_keys)))
    ax.set_yticklabels([f"{kind}:{lane}" for kind, lane in lane_keys])
    ax.xaxis_date()
    ax.set_xlabel("wall-clock time")
    return ax
