"""Cell execution result types, error classification, and metric rollups (Layer 3 leaf)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..backtest import achievable_folds
from ..errors import ConfigError
from ..features import clean_training_target
from ..metrics import METRIC_NAMES
from ..models.base_model import PREDICTION_COLUMNS

if TYPE_CHECKING:
    from ..config_schema import RunConfig


@dataclass
class CellResult:
    """The result of one ``(ts_id, model)`` cell.

    A failing cell sets ``status="error"`` with ``error`` populated and empty
    ``predictions`` — it never raises out of ``run_cell``, so one bad
    cell can't sink a 100k-series batch.
    """

    run_id: str
    ts_id: str
    model_type: str
    compute_engine: str  # "spark" | "ray" | "vertex" | "gce" | "bigquery"
    model_hash: str
    status: str  # "ok" | "error"
    error: str | None
    predictions: pd.DataFrame  # canonical prediction frame
    oof: pd.DataFrame | None  # canonical OOF frame, or None if backtest off
    metrics: dict[str, float]  # full-fit metrics
    best_params: dict[str, Any] = field(default_factory=dict)
    fit_seconds: float = 0.0
    # Per-cell wall-clock bracket + worker identity for the run trace (SDK trace()). fit_seconds is
    # the precise (monotonic) fit duration; these are absolute wall-clock stamps that position the
    # cell on a Gantt/waterfall lane, and worker_id (hostname:pid) attributes it to a worker.
    worker_id: str | None = None
    cell_started_at: datetime | None = None
    cell_ended_at: datetime | None = None
    # Serialized fitted model (from BaseModel.serialize), or None when persistence is off / the
    # model opts out. Carried as bytes rather than a temp-file path so it crosses the executor
    # boundary as plain data with no local-fs lifecycle; the registry writer uploads it to GCS and
    # stamps the ObjectRef onto forecast_metadata.model_artifact for model-artifact lineage.
    artifact_bytes: bytes | None = None
    # Pre-existing GCS or Vertex resource URI for the fitted model / tuning artifact (used by
    # managed cloud trainers such as Vertex AI AutoML Tabular Workflows that write their own
    # artifacts directly to GCS).
    model_artifact_uri: str | None = None
    # --- harvested compute measurement (compute.profile.measure) -------------------------------
    # What this cell cost, recorded so a completed run can size a later one. All None/0 when
    # measurement is off, which is also how a row written before these columns existed reads.
    # `fit_seconds` above is the wall-clock half of the same measurement, so it is not repeated.
    cpu_seconds: float | None = None  # time.process_time delta — sums across threads
    # The worker process's ABSOLUTE RSS high-water, not this cell's increment. Deliberate: a slot
    # must hold the interpreter, the libraries and the fit together, and the increment swings 17x
    # on the order cells happened to run in (see `profiling.measure.MeasuredFit`). Monotone within
    # a worker, so MAX across a family's cells is exactly the slot size that family needs.
    process_rss_bytes: int | None = None
    peak_gpu_bytes: int | None = None  # torch.cuda high-water; None == NOT MEASURED, never zero
    # The native-thread cap in force while this cell ran (OMP_NUM_THREADS). Without it
    # cpu_seconds/fit_seconds is uninterpretable: under a cap the ratio reports the cap back.
    intraop_threads: int | None = None
    n_obs: int | None = None  # rows fed to the fit — the data signature a later run matches on
    # --- device evidence (the GPU contract's Layer 4) ------------------------------------------
    # Recorded on every cell, never inferred from `peak_gpu_bytes` — that column's None is
    # overloaded across four causes (no torch, no CUDA build, no device, profiling off), so it
    # cannot distinguish "the accelerator never attached" from "nobody looked". These four can.
    device_requested: str | None = None  # what the cell was told: "auto" | "cpu" | "gpu"
    device_available: str | None = None  # what the worker can see: "cuda" | "cpu" | "unknown"
    device_used: str | None = None  # where the weights landed; None = the model cannot say
    device_name: str | None = None  # e.g. "Tesla T4", when a device is visible
    # --- backtest outcome, separate from the cell's own outcome --------------------------------
    # A cell can forecast perfectly well and still be unscorable, so scoring gets its own status.
    # All three are None when backtesting was never asked for — the one case where a NULL metric
    # panel is not a shortfall. "full" | "reduced" | "unscored" | "failed": `reduced` scored fewer
    # folds than requested, `unscored` could not score any, `failed` raised.
    backtest_status: str | None = None
    n_folds_achieved: int | None = None  # folds actually scored; 0 on unscored/failed
    backtest_note: str | None = None  # why it was not full — the arithmetic, or the exception
    # How the model was carried between fold origins, from `backtest.BacktestOutcome`:
    # "per_fold" | "recondition" | "extrapolate" | "unsupported". Recorded per cell rather than read
    # off the config's `scheme` because a model without the seam falls back to refitting, and a
    # leaderboard that mixed the two silently would be comparing two different questions.
    backtest_refit: str | None = None
    # What the blind control arm cost, in the run's decision metric: blind loss minus primary loss,
    # positive when never refreshing the model hurts. Only the frozen schemes run a control arm.
    staleness_gap: float | None = None
    # The geometry this cell was actually scored on, which under `short_series` of `overlap` or
    # `shrink_train` is not the geometry the config asked for. `backtest_note` says so in prose;
    # these say it in numbers, so "which series got a shrunken step" is a GROUP BY rather than a
    # string search. The dates are the span the folds covered — the only cross-series comparable,
    # since `fold_id` is an ordinal within one series' plan. All four None when no fold ran.
    achieved_step: int | None = None
    achieved_min_train: int | None = None
    first_val_date: date | None = None
    last_val_date: date | None = None
    # `error` says what went wrong in the words of whatever raised; this says what *kind* of thing
    # it was, from a fixed vocabulary (`ERROR_CLASSES`). One is for reading, the other for grouping
    # and for deciding whether a retry could possibly help. None on an ok cell.
    error_class: str | None = None
    # Where this cell's prediction bounds came from: "native" if the model computes its own
    # intervals, "residual" if `BaseModel.residual_intervals` built them from the empirical spread
    # of in-sample residuals. Both are legitimate; they are not the same claim, and the interval
    # metrics (coverage, pinball, interval_score) mean different things under each. None on an
    # error cell, where there are no bounds to describe.
    interval_source: str | None = None
    # Which functional `yhat` carries: "raw" (the model's own output), "median" or "mean" (plus the
    # corresponding residual statistic). Distinct from `interval_source`, which describes the
    # *band* — a run can ship the raw point forecast inside an out-of-fold calibrated interval.
    # This exists because for a long time the answer was "median", nobody had chosen it, and
    # nothing recorded it.
    point_forecast_source: str | None = None
    # *How* that arm was picked, which `point_forecast_source` alone cannot say: a cell shipping
    # "median" may have been told to, or may have weighed both arms on its own folds and kept the
    # default. Same two-column shape as `interval_source`/`interval_calibration` next door — one
    # column for what the number is, one for where it came from. See `calibration.ARM_DECISIONS`.
    point_forecast_decision: str | None = None
    # Where the band came from: "oof-per-step" (held-out residuals, resolved by horizon distance),
    # "oof-flat" (held-out, pooled — too few residuals per step to say more), or "in-sample" (the
    # model's own band; no backtest ran). The three are ranked, and the distinction is the whole
    # difference between a coverage number that means something and one that flatters itself.
    interval_calibration: str | None = None
    # Relative improvement of the corrected arm over the raw one on this cell's folds, in units of
    # the decision metric's loss: positive means the correction helped. NaN/None when there was no
    # backtest to measure it on. This is the per-series evidence that a single global setting
    # cannot express, and it is what 2.5b's automatic per-series selection will read.
    point_forecast_margin: float | None = None
    # Whether the hyperparameter search that produced `best_params` was scored with the newest
    # fold held out of it. "holdout" = yes, "in_sample" = there was no inner fold to search on so
    # it used every fold (and the cell's own metrics therefore include a window the search
    # optimised against). None = no search ran for this cell, which is the common case. The
    # ensemble's counterpart lives on the run's ensemble rows as `ensemble_scoring`.
    hpo_scoring: str | None = None
    # Whatever the fitting library reported about the final full-history fit — AIC, an
    # `auto_arima`'s chosen (p,d,q), an early-stop epoch count. Per-model and not comparable across
    # models, which is exactly why it is a JSON bag and not a metric column. See
    # `models.base_model.BaseModel.diagnostics` for the distinction and `_collect_diagnostics` for
    # how a misbehaving one is contained.
    diagnostics: dict[str, Any] = field(default_factory=dict)
    # Syntetos-Boylan-Croston (SBC) demand regime profile (`demand_class`, `adi`, `cv2`,
    # `zero_share`, `n_obs`), computed on every `ok` cell.
    demand_profile: dict[str, Any] | None = None
    # Per-horizon-step local feature attributions (`{"baseline_score": float, ...}`),
    # or None when the model does not emit per-step explanations. Written to
    # `forecast_predictions.explanations` (`JSON`). Kept as a field on `CellResult` alongside
    # `predictions` so `predictions.columns` stays identical to `CALIBRATED_COLUMNS`.
    explanations: list[dict[str, Any] | None] | None = None
    # --- what this cell actually paid for, in fits ---------------------------------------------
    # `n_fits` counts every ``.fit()`` behind the *published* forecast: the backtest arms plus the
    # final full-history fit. It is the measured counterpart of `config.Workload.n_fits`, the
    # plan-time estimate, and the two disagree by exactly what the refit scheme saved — a frozen
    # scheme fits twice where the estimate assumed one fit per fold. `train_rows_total` sums the
    # training observations across those fits, because a fold trains on less history than the final
    # fit does. `n_hpo_fits` counts what a per-series hyperparameter search burned; those fits
    # produce no shipped forecast, so they are counted separately, and total-paid-for is the sum of
    # the two. An error cell reports them too — 0 if it died before fitting anything, and the real
    # count if it died after, which is the difference between a cheap failure and an expensive one.
    # None only on a `CellResult` built outside `run_cell`.
    n_fits: int | None = None
    train_rows_total: int | None = None
    n_hpo_fits: int | None = None

    @property
    def fit_diagnostics(self) -> dict[str, Any]:
        """Alias for ``self.diagnostics`` matching ``forecast_metadata.fit_diagnostics``."""
        return self.diagnostics


def hpo_scoring_basis(n_obs: int, cfg: RunConfig, params: dict[str, Any] | None) -> str | None:
    """Whether the search behind this cell's params reserved the newest fold (pure).

    ``None`` when no search ran, which is most cells. Otherwise ``"holdout"`` when an inner fold
    existed for the search to score on, or ``"in_sample"`` when it did not and the search fell
    back to every fold — a distinction that decides whether the cell's own metrics are honest,
    since the search and the leaderboard would otherwise be reading the same window.

    The two granularities are asked different questions. Per-series tuning searched *this* series,
    so the split exists only if this series is long enough for two folds. Fleetwide tuning searched
    a sample the cell never saw, so the only thing the cell can honestly report is the run's fold
    geometry; a short series inside that sample fell back on its own, and it is the run header's
    ``scoring`` block, not this column, that would show it.
    """
    if not cfg.hpo.enabled:
        return None
    if params is not None:
        return "holdout" if cfg.backtest.n_folds >= 2 else "in_sample"
    if cfg.hpo.granularity != "per_series":
        return None
    return "holdout" if achievable_folds(n_obs, cfg) >= 2 else "in_sample"


def rollup_metrics(fold_metrics: list[dict[str, float]]) -> dict[str, float]:
    """Average the per-fold metric panels into one panel.

    NaNs are ignored per metric (a metric undefined on one fold shouldn't sink the mean);
    a metric NaN on every fold stays NaN. Always returns the full panel.
    """
    out: dict[str, float] = {}
    for name in METRIC_NAMES:
        vals = np.array([fm.get(name, np.nan) for fm in fold_metrics], dtype=float)
        finite = vals[np.isfinite(vals)]
        out[name] = float(finite.mean()) if finite.size else float("nan")
    return out


def _empty_predictions() -> pd.DataFrame:
    """An empty canonical prediction frame (for error cells)."""
    return pd.DataFrame({c: pd.Series(dtype="object") for c in PREDICTION_COLUMNS})


# --- why a cell failed ------------------------------------------------------------------------
#
# One flat ordered table, and it lives here because `worker.py` is the one file both Python
# runtimes share — a Spark executor and a Ray worker classify a failure identically or the column
# is worthless for grouping.
#
# Each row is ``(token, exception type names, message substrings)``. A row matches if the
# exception's MRO contains one of the type names **or** its text contains one of the substrings.
# Types are matched by *name*, not by class, so classifying a `CapacityExhausted` or a Google API
# error costs no import — this table is read on every failed cell on every executor, and pulling
# `capacity.py` or `google.api_core` into that path to identify an error we have already lost to
# would be a poor trade.
#
# **First match wins, so the order is the policy**, and two orderings below are load-bearing:
#
# * `SHORT_HISTORY` precedes `BAD_DATA` because both are `DataError`. Short history is a fact about
#   the series that a user can act on; "bad data" is a shrug.
# * `CONFIG_REPAIRABLE` precedes `MODEL_ERROR` because `models.get_model` raises `ModelError` for a
#   name that is not registered — which is a typo in the config, not a modelling failure. Filing it
#   under `MODEL_ERROR` would send a reader to debug a model that was never constructed.
#
# The point of the vocabulary is triage: `OOM`, `TRANSIENT_INFRA` and `CAPACITY` describe the
# machine and may well succeed on a retry; `BAD_DATA`, `SHORT_HISTORY` and `CONFIG_REPAIRABLE`
# describe the input and never will; `MODEL_ERROR` is the model's own answer. Retry logic is not
# written yet (Phase 7) — this is the evidence it will need, recorded now while it is free.
ERROR_CLASSES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "OOM",
        ("MemoryError", "OutOfMemoryError"),
        ("out of memory", "cannot allocate memory", "oom-kill", "oomkilled"),
    ),
    (
        "CAPACITY",
        ("CapacityExhausted", "ResourceExhausted"),
        (
            "resource_exhausted",
            "quota exceeded",
            "insufficient capacity",
            "does not have enough resources",
            "stockout",
        ),
    ),
    (
        "TRANSIENT_INFRA",
        (
            "ServiceUnavailable",
            "InternalServerError",
            "DeadlineExceeded",
            "RetryError",
            "ConnectionError",
            "ConnectionResetError",
            "BrokenPipeError",
            "TimeoutError",
        ),
        (
            "503 ",
            "502 ",
            "504 ",
            "500 internal",
            "service unavailable",
            "deadline exceeded",
            "connection reset",
            "broken pipe",
            "temporarily unavailable",
            "try again later",
        ),
    ),
    (
        "SHORT_HISTORY",
        (),
        ("not enough data", "too short", "insufficient history", "needs >= "),
    ),
    ("CONFIG_REPAIRABLE", ("ConfigError",), ("unknown model '",)),
    (
        "BAD_DATA",
        ("DataError",),
        ("duplicate timestamp", "gap at ", "not on the freq", "contains nan", "contains inf"),
    ),
    (
        "MODEL_ERROR",
        ("ModelError", "LinAlgError", "ConvergenceError"),
        ("did not converge", "convergence", "singular matrix", "optimization failed"),
    ),
)


def classify_error(exc: BaseException) -> str:
    """Which `ERROR_CLASSES` token describes ``exc`` — ``"UNKNOWN"`` if none does (pure).

    ``UNKNOWN`` is a real answer, not a failure of the table. A token invented per stack trace
    would make the column unqueryable, so the vocabulary stays fixed and the honest response to an
    unrecognised failure is to say so and leave the full text in ``error_detail``. A rising
    ``UNKNOWN`` share is the signal that this table needs a row, and it is visible in one GROUP BY.
    """
    names = {t.__name__ for t in type(exc).__mro__}
    text = f"{type(exc).__name__}: {exc}".lower()
    for token, types, needles in ERROR_CLASSES:
        if names.intersection(types) or any(needle in text for needle in needles):
            return token
    return "UNKNOWN"


def _ts_id(series: pd.DataFrame, cfg: RunConfig) -> str:
    """The series id for this cell: the ``ts_id_col`` value, or ``"unknown"`` if absent."""
    col = cfg.data.ts_id_col
    if col in series.columns and len(series):
        return str(series[col].iloc[0])
    return "unknown"


def _target(series: pd.DataFrame, cfg: RunConfig) -> pd.Series:
    """The raw target column as a float Series, for fitting the transform λ (before features).

    Raises ``ConfigError`` if the target column is absent — the same failure ``build_features``
    would raise a moment later, surfaced here so the λ fit names it.
    """
    col = cfg.data.target_col
    if col not in series:
        raise ConfigError(
            f"series missing required target column '{col}'; has {list(series.columns)}"
        )
    raw = series[col].astype(float)
    if cfg.features.censored_col or cfg.features.outlier_policy != "none":
        raw, _ = clean_training_target(raw, series, cfg)
    return raw


empty_predictions = _empty_predictions
ts_id_from_series = _ts_id
target_from_series = _target
