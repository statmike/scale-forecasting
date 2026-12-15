"""SDK result dataclasses (DryRunResult, RunResult, ModelResult, JobTrace) and descriptors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..config import Fanout, Workload

if TYPE_CHECKING:
    import pandas as pd

    from ..settings import Settings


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
        from .registry_client import Registry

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
        from ..bq_agent.client import ask_registry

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
        from ..bq_agent.client import BQChatSession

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
        from .registry_client import Registry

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
        from ..bq_agent.console_urls import build_job_console_url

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


TRACE_COLUMNS = _TRACE_COLUMNS
TERMINAL_STATUSES = _TERMINAL_STATUSES
class_or_instance_method = _class_or_instance_method
