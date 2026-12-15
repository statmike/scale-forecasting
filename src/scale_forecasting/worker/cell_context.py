"""Per-cell runtime context, device validation, and strict JSON telemetry collectors."""

from __future__ import annotations

import json
import math
import os
import socket
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

from ..backtest import resolve_geometry
from ..errors import ConfigError, get_logger
from ..features import holiday_frame
from ..hardware import provisioned_hardware, visible_device
from ..metrics import METRIC_NAMES
from ..models.base_model import BaseModel, ModelContext
from ..profiling.process_probes import INTRAOP_ENV_VARS as _INTRAOP_ENV_VARS

if TYPE_CHECKING:
    from ..config_schema import RunConfig

_log = get_logger(__name__)


def _sanitize_json_obj(value: Any) -> Any:
    """Recursively replace non-finite floats with None so Storage Write API JSON never fails."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_obj(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_obj(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return _sanitize_json_obj(value.item())
        except (TypeError, ValueError):
            return str(value)
    return value


def _worker_id() -> str:
    """A runtime-agnostic worker identity (``hostname:pid``).

    The same call on the driver, a Spark executor, or a Ray worker, so the trace attributes each
    cell to the physical worker that ran it without any engine-specific API — keeping ``run_cell``
    identical everywhere.
    """
    return f"{socket.gethostname()}:{os.getpid()}"


def _intraop_threads() -> int | None:
    """The native-thread cap this process is running under, or None when nothing caps it.

    Read from the environment rather than inferred, because that is where the fleet actually
    sets it: `resources` exports all five of `catalog._INTRAOP_ENV_VARS` to ``spark.task.cpus``
    on every Spark job, and Ray exports ``OMP_NUM_THREADS`` to a task's ``num_cpus``. A cell that
    records the cap it ran under is a cell whose `effective_cores` can be read honestly later.

    **The widest cap wins, and reading only OMP was reporting the pin back to itself.** These
    five variables cap different thread pools, and the fit uses whichever library is underneath:
    ``OMP_NUM_THREADS=1`` beside an unset ``OPENBLAS_NUM_THREADS`` is not a one-thread process,
    it is a process where the OpenBLAS matrix ops still take the whole node. Recording 1 there
    made ``cpu_seconds / fit_seconds`` look like clean single-threaded occupancy when the run
    was oversubscribed — the measurement agreeing with the assumption instead of testing it. So
    the honest answer is the *largest* cap in force; an unset variable is no cap at all and
    yields ``None`` for the whole process, because one uncapped pool is enough to uncap the fit.
    """
    caps: list[int] = []
    for name in _INTRAOP_ENV_VARS:
        raw = os.environ.get(name)
        if not raw:
            return None  # this pool is uncapped, so the process is
        try:
            caps.append(int(raw))
        except ValueError:
            return None
    return max(caps) if caps else None


def _process_rss_bytes() -> int | None:
    """This worker process's absolute RSS high-water in bytes, or None where unmeasurable.

    Delegates to the probe `profiling` already owns, imported lazily because `profiling` imports
    *this* module (``measure_fit`` drives ``run_cell``) — a module-level import would be a cycle.
    The lazy call is a ``sys.modules`` hit after the first cell.
    """
    from ..profiling.process_probes import rss_bytes as _rss_bytes

    return _rss_bytes()


_gpu_probe_useful: bool | None = None  # None = not yet asked; False = no accelerator here


def _peak_gpu_bytes() -> int | None:
    """Peak CUDA bytes this process has allocated, or None when NOT MEASURED.

    ``None`` on every no-accelerator path, never ``0`` — a consumer that read a missing device
    as zero would compute a minimum GPU fraction and pack ten tasks onto a device that fits two.

    The "is there a GPU" half of the answer is cached per process because the probe's cheap case
    is not cheap at cell scale: a *failed* ``import torch`` is not memoized in ``sys.modules``, so
    on a CPU-only Spark worker every one of a hundred thousand cells would re-walk ``sys.path``.
    Neither torch's presence nor a device's appears mid-process, so one ask settles it; only the
    high-water *value* is re-read, and only where a device actually exists.
    """
    global _gpu_probe_useful
    if _gpu_probe_useful is False:
        return None
    from ..profiling.process_probes import peak_gpu_bytes as probe

    peak = probe()
    _gpu_probe_useful = peak is not None
    return peak


def _compute_engine(model_cls: type[BaseModel], cfg: RunConfig) -> str:
    """The engine that will execute this cell: the resolved family runtime, or BigQuery for native
    models (which run as SQL regardless of the run's Python runtime)."""
    if model_cls.runtime == "bigquery":
        return "bigquery"
    family = getattr(model_cls, "family", None)
    if family in ("statistical", "ml", "deep_learning"):
        return cfg.resolve_family_compute(family).runtime
    return cfg.python_runtime


def _model_context(
    cfg: RunConfig,
    transform_lambda: float | None = None,
    *,
    family: str | None = None,
    static_covariates: dict[str, Any] | None = None,
) -> ModelContext:
    """Build the per-cell `ModelContext` from the run config.

    ``transform_lambda`` is the cell's fitted Box-Cox λ (None for stateless transforms), fit
    once in `run_cell` and shared by the backtest folds and the final fit.

    ``family`` is the cell's model family, and it is what turns the job-level "this job has
    devices" into a per-cell device. See `_resolve_device`.
    """
    holidays = holiday_frame(cfg) if cfg.features.holidays else None
    return ModelContext(
        freq=cfg.data.freq,
        # The LARGEST horizon this cell will be asked for, not the forward one. The same context
        # object is handed to the final fit, which predicts `data.horizon`, and to the backtest
        # folds, which predict `gap + backtest.horizon` — a fold forecasts across the embargo
        # before it reaches the window being scored. Carrying only the forward horizon made the
        # field a trap: a model sizing anything off it — a head count, a buffer — would be right on
        # the final fit and short on every fold, in a run where both numbers are legal and
        # different.
        horizon=cfg.max_horizon,
        seed=0,
        holidays=holidays,
        transform=cfg.features.transform,
        transform_lambda=transform_lambda,
        device=_resolve_device(cfg, family),
        past_covariates=tuple(cfg.features.past_covariates),
        static_covariates=static_covariates,
        monotonic_constraints=dict(cfg.features.monotonic_constraints),
    )


def _resolve_device(cfg: RunConfig, family: str | None) -> Literal["auto", "cpu", "gpu"]:
    """Which device this cell's model should fit on: ``"auto"``, ``"cpu"`` or ``"gpu"``.

    Two facts have to agree before a cell is told to use a device. The **job** must have been
    provisioned onto GPU hardware, which only the submitter knows and which arrives through the
    environment (`hardware.provisioned_hardware`); and the **family** must resolve to ``gpu`` in
    this config, which is the same `RunConfig.resolve_family_compute` the submitter provisioned
    from and the DAG planned from.

    Neither alone is enough, and the failure each one prevents is different. Without the job half,
    a GPU config run on a laptop would ask Lightning for a device that is not there and crash a
    local run that works today. Without the family half, a mixed-hardware Dataproc cluster would
    tell a statistical cell to use the card its executor happens to expose — the case
    ``hardware: "cpu"`` was supposed to cover and, under ``accelerator="auto"``, never did.

    Anything else is ``"auto"``: the library chooses, which can never fail and is exactly what
    every run made before this field existed did.
    """
    if family is None or provisioned_hardware() != "gpu":
        return "auto"
    return "gpu" if cfg.resolve_family_compute(family).hardware == "gpu" else "cpu"


def _require_device(
    device: str,
    family: str,
    engine: str,
    *,
    peak_gpu_fn: Any = None,
    visible_device_fn: Any = None,
) -> None:
    """Fail a cell fast when it was told to use a device that is not actually here.

    Post-Layer-3 this should be unreachable — the submitter provisions and the engine routes off
    one resolver — so it is a regression detector, and it has to be *fast*: the alternative is
    discovering a missing device after the fleet-hour is spent, with forecast rows orphaned under a
    job that failed at the end. The probe is `_peak_gpu_bytes`, which memoizes "no accelerator" per
    process, so the check costs one failed import per worker and nothing thereafter.

    Only ``device == "gpu"`` is checked. ``"cpu"`` and ``"auto"`` cannot be short of hardware.

    The message reports what the worker actually saw, because the two ways to get here need
    different fixes and look identical from the outside: torch present and reporting no device
    means the accelerator did not attach (or was hidden), while no importable torch at all means
    this worker never had a tensor library to ask.
    """
    probe_fn = peak_gpu_fn if peak_gpu_fn is not None else _peak_gpu_bytes
    if device != "gpu" or probe_fn() is not None:
        return
    vis_fn = visible_device_fn if visible_device_fn is not None else visible_device
    available, _name = vis_fn()
    saw = (
        "torch is installed here and reports no CUDA device, so the accelerator did not attach to "
        "this worker"
        if available == "cpu"
        else "torch could not be imported on this worker, so it has no tensor library to run on a "
        "device at all"
    )
    raise ConfigError(
        f"family '{family}' is set to hardware='gpu' and this {engine} job was provisioned onto "
        f"GPU hardware, but {saw}. Set compute.families.{family}.hardware to 'cpu' to run "
        f"without one."
    )


def _collect_diagnostics(model: BaseModel, ts_id: str, model_name: str) -> dict[str, Any]:
    """Ask a fitted model what its library reported about the fit, and contain the answer.

    Two containments, and this helper exists so both are enforced at the runtime boundary rather
    than trusted to sixteen model authors and to whatever models ship out of tree:

    * **Never fatal.** Anything raised is caught and the cell simply reports no diagnostics, on the
      same reasoning as `BaseModel.serialize` two blocks down in `run_cell`: a forecast that was
      produced must not be thrown away because a library could not describe how it was produced.
    * **No key may be named after a metric.** ``best_params``, the metric panel and this bag are
      all read off one ``forecast_metadata`` row, and a diagnostic called ``mase`` makes "which
      mase is this" a real question the first time anything flattens the JSON beside the columns.
      A colliding key is dropped and named in a warning, which keeps the rest of the bag.
    * **Every value must survive ``json.dumps``.** The bag lands in a BigQuery ``JSON`` column, and
      the Storage Write API rejects the *whole append* on one bad row — in a Spark or Ray worker
      that kills the task and cascades to the run. A model returning a numpy scalar or a fitted
      object would do exactly that, thousands of cells downstream of here, so each value is tested
      individually and an unserializable one is dropped rather than left to detonate at the writer.

    The offline counterpart to 8e's static guard (``test_metrics_contract``, which checks that no
    *hyperparameter* is named after a metric) could not take the same shape here: `diagnostics` is
    an instance method needing a fitted model, so there is nothing to inspect at class-collection
    time, and a static guard over the zero models that currently ship diagnostics would be vacuous.
    Enforcing at the boundary is the stronger version anyway — it covers models this repo has never
    seen.
    """
    try:
        raw = model.diagnostics()
    except Exception as e:  # noqa: BLE001 - describing a fit is best-effort, never fatal
        _log.warning("diagnostics failed for %s/%s: %r", ts_id, model_name, e)
        return {}
    if not isinstance(raw, dict):
        _log.warning(
            "diagnostics for %s/%s returned %s, not a dict — dropped",
            ts_id,
            model_name,
            type(raw).__name__,
        )
        return {}
    kept: dict[str, Any] = {}
    dropped: list[str] = []
    for key, value in raw.items():
        if key in METRIC_NAMES:
            dropped.append(f"{key} (named after a metric)")
            continue
        try:
            json.dumps({key: value})
        except (TypeError, ValueError):
            dropped.append(f"{key} (not JSON-serializable)")
            continue
        kept[key] = value
    if dropped:
        _log.warning(
            "diagnostics for %s/%s dropped key(s): %s", ts_id, model_name, ", ".join(dropped)
        )
    return kept


def _collect_explanations(
    model: BaseModel,
    horizon: int,
    future_exog: pd.DataFrame | None,
    ts_id: str,
    model_name: str,
) -> list[dict[str, Any] | None] | None:
    """Call `model.explain(horizon, future_exog)` and return JSON-safe per-step dicts, or None."""
    try:
        raw = model.explain(horizon, future_exog)
    except Exception as e:  # noqa: BLE001 - explainability is best-effort, never fatal
        _log.warning("explain failed for %s/%s: %r", ts_id, model_name, e)
        return None
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) != horizon:
        _log.warning(
            "explain for %s/%s returned invalid shape (expected list of len %d) — dropped",
            ts_id,
            model_name,
            horizon,
        )
        return None
    cleaned: list[dict[str, Any] | None] = []
    for step_item in raw:
        if step_item is None or not isinstance(step_item, dict):
            cleaned.append(None)
            continue
        try:
            json.dumps(step_item)
            cleaned.append(step_item)
        except (TypeError, ValueError):
            cleaned.append(None)
    return cleaned if any(x is not None for x in cleaned) else None


def _backtest_outcome(
    achieved: int, cfg: RunConfig, series: pd.DataFrame
) -> tuple[str, str | None]:
    """Classify a completed backtest ``full``/``reduced``/``unscored``, with a reason if not full.

    Separated from the metrics so a reader can tell the three apart at a glance in SQL. They look
    identical through the metric columns — a reduced backtest and a full one both produce numbers,
    and an unscored one produces the same NULLs as a run with backtesting switched off — yet they
    support very different conclusions about a leaderboard. The note names the arithmetic rather
    than restating the status, because the actionable part is *how much* history the series would
    have needed.

    **``reduced`` means "not the geometry the config asked for", which is wider than "fewer
    folds".** Under ``short_series="overlap"`` or ``"shrink_train"`` a series can reach the full
    fold count by spending something else — overlapping validation windows, or a shorter training
    requirement — and that row is ``reduced`` with ``n_folds_achieved`` equal to ``n_folds``. The
    pair reads correctly and cannot occur any other way, so ``v_backtest_coverage`` shows it as its
    own cohort; `backtest.resolve_geometry` supplies the note saying which trade was made.
    """
    bt = cfg.backtest
    geom = resolve_geometry(len(series), cfg)
    if achieved >= bt.n_folds and geom.note is None:
        return "full", None
    if geom.note is not None:
        return ("reduced" if achieved > 0 else "unscored"), geom.note
    need = bt.min_train + bt.gap + bt.horizon + (bt.n_folds - 1) * bt.step
    shortfall = (
        f"{len(series)} observations support {achieved} of {bt.n_folds} folds; "
        f"{need} needed for all of them "
        f"(min_train={bt.min_train} + gap={bt.gap} + horizon={bt.horizon} + "
        f"(n_folds-1)*step={bt.step})"
    )
    return ("reduced" if achieved > 0 else "unscored"), shortfall


worker_id = _worker_id
intraop_threads = _intraop_threads
process_rss_bytes = _process_rss_bytes
peak_gpu_bytes = _peak_gpu_bytes
compute_engine = _compute_engine
model_context = _model_context
resolve_device = _resolve_device
require_device = _require_device
collect_diagnostics = _collect_diagnostics
collect_explanations = _collect_explanations
backtest_outcome = _backtest_outcome
