"""Pure frozen review, progress, and calibration record dataclasses (Layer 3 leaf)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pandas as pd

from ..registry.ids import base_family

if TYPE_CHECKING:
    from ..probes.vocabulary import ProbeReport

# Display order for families in a progress/review readout: the base families in DAG order, then the
# downstream ensemble node last. (Mirrors dag._FAMILY_ORDER + the ensemble node it appends.) Repair
# jobs are listed after all of these, in the same order as the families they repair.
_FAMILY_ORDER: tuple[str, ...] = (
    "statistical",
    "ml",
    "deep_learning",
    "automl",
    "native",
    "ensemble",
)


def _family_rank(family: str) -> int:
    """Where a family token sorts in a readout — a repair beside the family it repairs."""
    base = base_family(family)
    return _FAMILY_ORDER.index(base) if base in _FAMILY_ORDER else len(_FAMILY_ORDER)


@dataclass(frozen=True)
class FamilyProgress:
    """One family's live progress on a run: its job state and how many series it has scored.

    ``runtime`` / ``hardware`` name the runner this family resolved to (a Spark family's mean fit
    time is only comparable to another family on the *same* runner). ``n_expected`` is
    ``n_series × models-in-family`` (``None`` when the run's series count isn't known);
    ``n_done`` counts landed full-fit cells; ``fraction`` is their ratio. ``avg_fit_seconds`` is the
    mean per-cell fit time across this family's landed cells; ``runtime_seconds`` is the job's
    wall-clock once it finishes.

    ``last_signal_at`` is the most recent timestamp the job row carries (``ended_at`` →
    ``started_at`` → ``created_at``, first present wins) and ``quiet_seconds`` is its age at read
    time — both ``None`` for a family with no job row yet, or an unparseable timestamp. They are
    reported, never judged: how long a family may legitimately stay quiet depends on the family,
    and the escalation threshold that *does* judge it lives with the probe
    (`probes.reconcile._DEFAULT_STALE_S`), not here.

    ``device_verdict`` is `device_audit`'s answer to whether the accelerator this family paid for
    did any work — ``None`` for every CPU family, and for a GPU family until its job finishes,
    because the audit runs on the driver once the cells are written. It is the only field here that
    is about *cost* rather than progress, and it is on the progress object because this is where a
    reader is already looking at the per-family runtime and hardware.
    """

    family: str
    runtime: str | None
    hardware: str | None
    status: str | None
    models: tuple[str, ...]
    n_expected: int | None
    n_done: int
    fraction: float | None
    avg_fit_seconds: float | None
    runtime_seconds: float | None
    last_signal_at: datetime | None = None
    quiet_seconds: float | None = None
    device_verdict: str | None = None


@dataclass(frozen=True)
class RunProgress:
    """A run's live progress snapshot: header status plus one `FamilyProgress` per family.

    ``status`` is ``None`` when no run exists for the id yet. ``n_done`` / ``n_expected`` /
    ``fraction`` are the run-wide roll-up across families (``n_expected`` and ``fraction`` are
    ``None`` when the series count — hence the denominator — isn't known).

    ``probe`` carries the reconciled `probes.reconcile.ProbeReport` when `monitor_run` was
    called with ``probe=True``, and is ``None`` for the default registry-only read — so a caller
    can always tell "the runtime agreed the job is alive" apart from "we never asked".
    """

    run_id: str
    status: str | None
    n_series: int | None
    families: tuple[FamilyProgress, ...]
    n_done: int
    n_expected: int | None
    fraction: float | None
    probe: ProbeReport | None = None


@dataclass(frozen=True)
class BacktestCohort:
    """How much of the panel one model was actually scored on, split by outcome.

    The context a leaderboard score is meaningless without. A ragged panel does not give every
    series the same backtest: `backtest.make_folds` drops the folds a short series cannot afford,
    so ``full`` (every requested fold), ``reduced`` (some), ``unscored`` (none — too short to
    backtest at all) and ``failed`` are all ordinary outcomes within a single run, and a model
    whose mean error came mostly off ``reduced`` series won an easier contest than its neighbour.
    ``n_not_requested`` counts series whose ``backtest_status`` is NULL, which means the run never
    asked for a backtest rather than that one was attempted and produced nothing.

    ``fold_histogram`` maps achieved fold count → series count, so the shape of the raggedness is
    visible and not just its worst case. Keyed by the achieved count as an ``int``; series with a
    NULL ``n_folds_achieved`` are left out of it (they are still counted in ``n_series``).

    ``refit_modes`` is the other axis of the same question — not how *much* of the panel was
    scored, but on what. It maps ``backtest_refit`` → series count: ``per_fold`` (a fresh fit at
    every origin), ``recondition`` (one fit carried forward on the new observations),
    ``extrapolate`` (one fit, never told what happened next), and ``unsupported`` (a frozen scheme
    was asked for and this model had no seam for it, so those series refit anyway). A model showing
    ``unsupported`` on a frozen run is not answering the same question as its neighbours. Ensemble
    cohorts inherit their members' mode, or ``mixed`` where the members disagreed — see
    `ensemble_run.ensemble_refit_mode`.

    ``staleness_gap`` is what never refreshing the model cost this panel, in the run's decision
    metric, averaged over the series that ran a control arm and weighted by cohort size. Positive
    means refitting earns its keep. ``None`` on the two refit schemes, which run no control arm.
    """

    n_series: int = 0
    n_full: int = 0
    n_reduced: int = 0
    n_unscored: int = 0
    n_failed: int = 0
    n_not_requested: int = 0
    fold_histogram: dict[int, int] = field(default_factory=dict)
    refit_modes: dict[str, int] = field(default_factory=dict)
    staleness_gap: float | None = None


@dataclass(frozen=True)
class ModelReview:
    """One model's (or ensemble pseudo-model's) outcome on a finished run, across all its series.

    ``score`` is the mean of the run's ``decision_metric`` over every series (lower = better;
    ``None`` when no backtest scored it). ``metric_means`` / ``metric_p10`` / ``metric_p50`` /
    ``metric_p90`` carry the full metric panel — the cross-series mean and the 10th/50th/90th
    percentile of each metric in `METRIC_COLUMNS` — so distribution shape reads off the aggregates
    without pulling per-series rows. ``ensemble_id`` is ``None`` for a base model; ``is_ensemble``
    is its convenience flag. ``n_predictions`` is the forecast-row count (0 flags a model that
    scored metadata but produced no forecasts — a fully-failed fit).
    """

    model_type: str
    family: str
    ensemble_id: str | None
    is_ensemble: bool
    compute_engine: str | None
    n_series: int | None
    score: float | None
    metric_means: dict[str, float | None] = field(default_factory=dict)
    metric_p10: dict[str, float | None] = field(default_factory=dict)
    metric_p50: dict[str, float | None] = field(default_factory=dict)
    metric_p90: dict[str, float | None] = field(default_factory=dict)
    mean_fit_seconds: float | None = None
    median_fit_seconds: float | None = None
    no_artifact_rate: float | None = None
    n_predictions: int = 0
    # The cohort behind the score, and the score recomputed so that cohort is held fixed. `score`
    # above is a mean of per-series errors over whatever panel each model happened to get;
    # `pooled_wape` is one WAPE of the whole panel on the holdout fold alone, and
    # `n_comparable_series` is how many series went into it. Two models with different
    # `n_comparable_series` are not yet comparable, whatever their scores say. All three are None on
    # a run with no backtest, and on any run reviewed before these views existed.
    cohort: BacktestCohort | None = None
    pooled_wape: float | None = None
    n_comparable_series: int | None = None
    base_model: str | None = None
    scope_capability: str | None = None
    training_mode: str | None = None
    cov_profile: str | None = None
    is_univariate: bool | None = None
    covariates_used: str | None = None
    model_spec_hash: str | None = None
    borrowed_from_run_id: str | None = None
    n_borrowed: int = 0


@dataclass(frozen=True)
class EnsembleLift:
    """How much an ensemble improved on the best base model, in the run's decision metric.

    ``lift`` is ``best_base_score − score`` (positive = the ensemble is better, since lower error is
    better); ``lift_pct`` is that as a fraction of the base score. Compares against the single best
    base model overall (`best_overall`), the bar an ensemble has to clear to be worth keeping.
    """

    model_type: str
    score: float
    best_base_model: str
    best_base_score: float
    lift: float
    lift_pct: float | None


@dataclass(frozen=True)
class RunReview:
    """A finished run's data-science review: the leaderboard plus derived bests and ensemble lift.

    ``models`` is every model best-first (lowest ``score``). ``best_per_family`` maps each base
    family to its champion; ``best_overall`` is the single best base model; ``ensembles`` are the
    ensemble pseudo-models; ``ensemble_lift`` scores each against ``best_overall``.
    """

    run_id: str
    status: str | None
    decision_metric: str
    n_series: int | None
    models: tuple[ModelReview, ...]
    best_per_family: dict[str, ModelReview]
    best_overall: ModelReview | None
    ensembles: tuple[ModelReview, ...]
    ensemble_lift: tuple[EnsembleLift, ...]


@dataclass(frozen=True)
class ArmComparison:
    """One model's point-forecast arm choice on a finished run, and what the choice was worth.

    ``margin`` is always "how much the corrected arm beat the raw one by", as a fraction of the raw
    arm's loss in the run's ``decision_metric``, whichever arm the run actually shipped. Negative
    means the correction lost. ``win_rate`` is the share of compared series where it won — the
    number that matters more than the average, because a correction that helps 51% of series by a
    lot and hurts 49% by a lot is a different proposition from one that helps everything a little.

    ``n_raw_arm`` and ``n_auto_decided`` are counts rather than a single label because under
    ``output.point_forecast="auto"`` the series of one model do not have to agree, and that
    disagreement is the feature — reporting one of them as if it spoke for all would hide it.
    """

    model_type: str
    compute_engine: str | None
    interval_calibration: str | None
    n_series: int
    n_raw_arm: int
    n_auto_decided: int
    n_compared: int
    n_corrected_wins: int
    mean_margin: float | None
    median_margin: float | None

    @property
    def win_rate(self) -> float | None:
        """Share of compared series the corrected arm won, or None when nothing was compared."""
        return None if not self.n_compared else self.n_corrected_wins / self.n_compared

    @property
    def raw_arm_rate(self) -> float | None:
        """Share of this model's series shipping the raw arm, or None when there are none.

        1.0 or 0.0 under a fleetwide setting; anything between means selection actually split the
        model's series, which is the thing `auto` exists to do and the thing worth looking at.
        """
        return None if not self.n_series else self.n_raw_arm / self.n_series


@dataclass(frozen=True)
class CoveragePoint:
    """Achieved interval coverage at one horizon step for one model."""

    model_type: str
    horizon_step: int
    n: int
    coverage: float | None
    mean_width: float | None


@dataclass(frozen=True)
class CalibrationReport:
    """What the run's own data says about its point forecast and its prediction interval.

    Two questions a forecaster asks of any system that corrects a model's output, answered from the
    run's held-out folds rather than from a claim in a doc:

    * **Was the correction worth applying?** ``arms``, per model — win rate and margin.
    * **Does the band mean what it says?** ``coverage`` per horizon step against ``nominal``,
      which is the width of the run's quantile set (0.8 for the shipped default of 0.1/0.5/0.9).

    ``worst_step`` is the single largest deviation from nominal across every model and step: a run
    whose average coverage looks fine while one end of the horizon is badly wrong should not read
    as healthy, and an average will always say it does.
    """

    run_id: str
    decision_metric: str
    nominal_coverage: float
    arms: tuple[ArmComparison, ...]
    coverage: tuple[CoveragePoint, ...]

    @property
    def mean_coverage(self) -> float | None:
        """Row-count-weighted achieved coverage across every model and step."""
        pairs = [(p.coverage, p.n) for p in self.coverage if p.coverage is not None and p.n]
        total = sum(n for _, n in pairs)
        return None if not total else sum(c * n for c, n in pairs) / total

    @property
    def worst_step(self) -> CoveragePoint | None:
        """The model/step furthest from nominal — the thing an average is designed to hide."""
        scored = [
            (abs(p.coverage - self.nominal_coverage), p)
            for p in self.coverage
            if p.coverage is not None
        ]
        return max(scored, key=lambda item: item[0])[1] if scored else None


def _num(value: Any) -> float | None:
    """Coerce a BigQuery numeric to a finite ``float``, mapping ``None``/``NaN``/non-numeric to
    ``None`` — so downstream sorts and ratios never trip on a ``NaN`` an undefined metric leaves."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _sort_key(value: float | None) -> float:
    """Order an optional metric with the unknowns last. (``value or math.inf`` would also send a
    genuine ``0.0`` to the end, which is why this is a function and not an expression.)"""
    return math.inf if value is None else value


def _first_date(row: Mapping[str, Any], *keys: str) -> pd.Timestamp | None:
    """The first of ``keys`` present and non-null in ``row`` as a ``Timestamp``, else ``None``.
    Registry rows carry the date as ``forecast_date`` or ``ds`` depending on the table."""
    import pandas as pd

    for key in keys:
        value = row.get(key)
        if value is not None:
            return pd.Timestamp(value)
    return None


FAMILY_ORDER = _FAMILY_ORDER
family_rank = _family_rank
num = _num
sort_key = _sort_key
first_date = _first_date
