"""Run review assembly, leaderboard ranking, cohort attachment, and ensemble lift."""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ..config_schema import RunConfig
from ..metrics import is_higher_better
from ..registry.rows import METRIC_COLUMNS
from .progress import STATUS_FIELDS as _STATUS_FIELDS
from .progress import family_of
from .records import (
    BacktestCohort,
    EnsembleLift,
    ModelReview,
    RunReview,
)
from .records import (
    num as _num,
)

if TYPE_CHECKING:
    from ..settings import Settings

_log = logging.getLogger(__name__)


def _metric_sort_key(score: float | None, *, higher_is_better: bool) -> float:
    """Order an optional metric score best-first with unknown/non-finite scores last."""
    if score is None or not math.isfinite(score):
        return math.inf
    return -score if higher_is_better else score


def best_overall(
    models: list[ModelReview] | tuple[ModelReview, ...],
    metric: str = "wape",
) -> ModelReview | None:
    """The single best base model under ``metric``; ``None`` if no base model was scored."""
    higher = is_higher_better(metric)
    scored = [m for m in models if not m.is_ensemble and m.score is not None]
    if not scored:
        return None
    return min(scored, key=lambda m: _metric_sort_key(m.score, higher_is_better=higher))


def best_per_family(
    models: list[ModelReview] | tuple[ModelReview, ...],
    metric: str = "wape",
) -> dict[str, ModelReview]:
    """Map each base family to its champion under ``metric``."""
    higher = is_higher_better(metric)
    best: dict[str, ModelReview] = {}
    for m in models:
        if m.is_ensemble or m.score is None:
            continue
        cur = best.get(m.family)
        is_better = (
            cur is None
            or cur.score is None
            or ((m.score > cur.score) if higher else (m.score < cur.score))
        )
        if is_better:
            best[m.family] = m
    return best


def ensemble_lift(
    models: list[ModelReview] | tuple[ModelReview, ...],
    metric: str = "wape",
) -> list[EnsembleLift]:
    """Score each ensemble's improvement over the best base model, best lift first.

    Empty when there is no scored base model to compare against, or no scored ensemble.
    """
    higher = is_higher_better(metric)
    champ = best_overall(models, metric=metric)
    if champ is None or champ.score is None:
        return []
    champ_score = champ.score
    lifts: list[EnsembleLift] = []
    for m in models:
        if not m.is_ensemble or m.score is None:
            continue
        lift = (m.score - champ_score) if higher else (champ_score - m.score)
        denom = abs(champ_score)
        lifts.append(
            EnsembleLift(
                model_type=m.model_type,
                score=m.score,
                best_base_model=champ.model_type,
                best_base_score=champ_score,
                lift=lift,
                lift_pct=(lift / denom) if denom else None,
            )
        )
    return sorted(lifts, key=lambda x: x.lift, reverse=True)


def _cohorts_by_model(
    coverage_rows: list[dict[str, Any]],
) -> dict[tuple[str, str | None], BacktestCohort]:
    """Fold `registry.reads.read_backtest_coverage` rows up into one `BacktestCohort` per model.

    The view emits one row per
    ``(model, ensemble_id, backtest_status, n_folds_achieved, backtest_refit)``; a model with a
    ragged panel therefore arrives as several rows that have to be summed back together. A
    ``backtest_status`` this function does not recognise still lands in ``n_series`` — the total is
    the panel, so an unfamiliar status must not quietly vanish from it.

    ``staleness_gap`` is the one field that is averaged rather than summed, and it is weighted by
    each row's series count: the view already averaged within a cohort, so an unweighted mean of
    the cohorts would let a two-series row count as much as a two-thousand-series one.
    """
    totals: dict[tuple[str, str | None], dict[str, Any]] = {}
    weighted: dict[tuple[str, str | None], tuple[float, int]] = {}
    for row in coverage_rows:
        key = (row["model_type"], row.get("ensemble_id"))
        acc = totals.setdefault(key, {"n_series": 0, "fold_histogram": {}, "refit_modes": {}})
        n = int(row.get("n_series") or 0)
        acc["n_series"] += n
        field_name = _STATUS_FIELDS.get(row.get("backtest_status") or "", "n_not_requested")
        acc[field_name] = acc.get(field_name, 0) + n
        folds = row.get("n_folds_achieved")
        if folds is not None:
            hist = acc["fold_histogram"]
            hist[int(folds)] = hist.get(int(folds), 0) + n
        refit = row.get("backtest_refit")
        if refit is not None:
            modes = acc["refit_modes"]
            modes[str(refit)] = modes.get(str(refit), 0) + n
        gap = _num(row.get("mean_staleness_gap"))
        if gap is not None and n:
            total, count = weighted.get(key, (0.0, 0))
            weighted[key] = (total + gap * n, count + n)
    return {
        key: BacktestCohort(
            **{
                **acc,
                "fold_histogram": dict(sorted(acc["fold_histogram"].items())),
                "refit_modes": dict(sorted(acc["refit_modes"].items())),
                "staleness_gap": (weighted[key][0] / weighted[key][1] if key in weighted else None),
            }
        )
        for key, acc in totals.items()
    }


def _attach_cohorts(
    models: list[ModelReview],
    coverage_rows: list[dict[str, Any]],
    comparable_rows: list[dict[str, Any]],
) -> list[ModelReview]:
    """Hang the cohort counts and the holdout-pooled score on each `ModelReview` (pure).

    Both inputs are keyed on ``(model_type, ensemble_id)`` — the same key the leaderboard and the
    aggregates join on — and both are optional: a model missing from either keeps ``None`` there
    rather than a zero, because "no backtest coverage row" and "a cohort of zero series" are
    different facts and only the first one is true of a run that never backtested.
    """
    cohorts = _cohorts_by_model(coverage_rows)
    comparable = {(r["model_type"], r.get("ensemble_id")): r for r in comparable_rows}
    out: list[ModelReview] = []
    for m in models:
        key = (m.model_type, m.ensemble_id)
        row = comparable.get(key, {})
        out.append(
            replace(
                m,
                cohort=cohorts.get(key),
                pooled_wape=_num(row.get("pooled_wape")),
                n_comparable_series=row.get("n_series"),
            )
        )
    return out


def _model_review_from_aggregate(
    agg: dict[str, Any],
    decision_metric: str,
    lb_row: dict[str, Any],
    prediction_counts: dict[str, int],
) -> ModelReview:
    """Turn one `registry.reads.read_metric_aggregates` row (+ its leaderboard match) into a
    `ModelReview` — the full metric panel plus the leaderboard-only fields (artifact rate,
    median fit time)."""
    ensemble_id = agg.get("ensemble_id")
    model_type = agg["model_type"]
    means = {m: _num(agg.get(f"mean_{m}")) for m in METRIC_COLUMNS}
    p10 = {m: _num(agg.get(f"p10_{m}")) for m in METRIC_COLUMNS}
    p50 = {m: _num(agg.get(f"p50_{m}")) for m in METRIC_COLUMNS}
    p90 = {m: _num(agg.get(f"p90_{m}")) for m in METRIC_COLUMNS}
    is_uni = lb_row.get("is_univariate")
    return ModelReview(
        model_type=model_type,
        family=family_of(model_type, ensemble_id),
        ensemble_id=ensemble_id,
        is_ensemble=ensemble_id is not None,
        compute_engine=agg.get("compute_engine"),
        n_series=agg.get("n_series"),
        score=means.get(decision_metric),
        metric_means=means,
        metric_p10=p10,
        metric_p50=p50,
        metric_p90=p90,
        mean_fit_seconds=_num(agg.get("mean_fit_seconds")),
        median_fit_seconds=_num(lb_row.get("median_fit_seconds")),
        no_artifact_rate=_num(lb_row.get("no_artifact_rate")),
        n_predictions=int(prediction_counts.get(model_type, 0)),
        base_model=lb_row.get("base_model"),
        scope_capability=lb_row.get("scope_capability"),
        training_mode=lb_row.get("training_mode"),
        cov_profile=lb_row.get("cov_profile"),
        is_univariate=bool(is_uni) if is_uni is not None else None,
        covariates_used=lb_row.get("covariates_used"),
        model_spec_hash=lb_row.get("model_spec_hash"),
        borrowed_from_run_id=lb_row.get("borrowed_from_run_id"),
        n_borrowed=int(lb_row.get("n_borrowed") or 0),
    )


def _model_review_from_leaderboard(
    row: dict[str, Any], prediction_counts: dict[str, int]
) -> ModelReview:
    """Fallback `ModelReview` from a leaderboard row alone (no backtest aggregates): WAPE as the
    score, empty metric panel."""
    ensemble_id = row.get("ensemble_id")
    model_type = row["model_type"]
    is_uni = row.get("is_univariate")
    return ModelReview(
        model_type=model_type,
        family=family_of(model_type, ensemble_id),
        ensemble_id=ensemble_id,
        is_ensemble=ensemble_id is not None,
        compute_engine=row.get("compute_engine"),
        n_series=row.get("n_cells"),
        score=_num(row.get("mean_wape")),
        mean_fit_seconds=_num(row.get("median_fit_seconds")),
        median_fit_seconds=_num(row.get("median_fit_seconds")),
        no_artifact_rate=_num(row.get("no_artifact_rate")),
        n_predictions=int(prediction_counts.get(model_type, 0)),
        base_model=row.get("base_model"),
        scope_capability=row.get("scope_capability"),
        training_mode=row.get("training_mode"),
        cov_profile=row.get("cov_profile"),
        is_univariate=bool(is_uni) if is_uni is not None else None,
        covariates_used=row.get("covariates_used"),
        model_spec_hash=row.get("model_spec_hash"),
        borrowed_from_run_id=row.get("borrowed_from_run_id"),
        n_borrowed=int(row.get("n_borrowed") or 0),
    )


def _assemble_review(
    run_id: str,
    summary: dict[str, Any] | None,
    decision_metric: str,
    n_series: int | None,
    leaderboard_rows: list[dict[str, Any]],
    aggregate_rows: list[dict[str, Any]],
    prediction_counts: dict[str, int],
    coverage_rows: list[dict[str, Any]] | None = None,
    comparable_rows: list[dict[str, Any]] | None = None,
) -> RunReview:
    """Compose a `RunReview` from the leaderboard, metric aggregates, and prediction counts (pure).

    Aggregates are the primary source (full metric panel); the leaderboard supplies artifact rate +
    median fit time and is the fallback when a run had no backtest (no aggregates), scoring on WAPE.
    ``coverage_rows`` and ``comparable_rows`` are the cohort context beside the ranking
    (`registry.reads.read_backtest_coverage`, `registry.reads.read_comparable_leaderboard`);
    both default to empty so an older caller composes exactly as it did.
    """
    lb = {(r["model_type"], r.get("ensemble_id")): r for r in leaderboard_rows}
    if aggregate_rows:
        models = [
            _model_review_from_aggregate(
                agg,
                decision_metric,
                lb.get((agg["model_type"], agg.get("ensemble_id")), {}),
                prediction_counts,
            )
            for agg in aggregate_rows
        ]
    else:
        models = [_model_review_from_leaderboard(r, prediction_counts) for r in leaderboard_rows]
    models = _attach_cohorts(models, coverage_rows or [], comparable_rows or [])
    # best-first: scored models by metric direction, unscored last (stable within group).
    higher = is_higher_better(decision_metric)
    models.sort(
        key=lambda m: (
            m.score is None,
            _metric_sort_key(m.score, higher_is_better=higher),
        )
    )
    return RunReview(
        run_id=run_id,
        status=(summary or {}).get("status"),
        decision_metric=decision_metric,
        n_series=n_series,
        models=tuple(models),
        best_per_family=best_per_family(models, metric=decision_metric),
        best_overall=best_overall(models, metric=decision_metric),
        ensembles=tuple(m for m in models if m.is_ensemble),
        ensemble_lift=tuple(ensemble_lift(models, metric=decision_metric)),
    )


def review_run(
    run_id: str, *, settings: Settings | None = None
) -> RunReview:  # pragma: no cover - GCP I/O
    """Read a finished run's data-science review: bests per family/overall + ensemble lift + panel.

    Reads the header (`registry.reads.read_run_summary`), the config (for the decision metric and
    series count), the leaderboard (`registry.reads.read_leaderboard`), the cross-series aggregates
    (`registry.reads.read_metric_aggregates`), per-model prediction counts
    (`registry.reads.read_prediction_counts`), and the two cohort reads that say whether the
    ranking is comparable at all — `registry.reads.read_backtest_coverage` and
    `registry.reads.read_comparable_leaderboard` — then composes via `_assemble_review`.
    """
    from ..registry.reads import (
        read_backtest_coverage,
        read_comparable_leaderboard,
        read_leaderboard,
        read_metric_aggregates,
        read_prediction_counts,
        read_run_config,
        read_run_summary,
    )

    summary = read_run_summary(run_id, settings=settings)
    raw = read_run_config(run_id, settings=settings)
    cfg = RunConfig.model_validate(raw) if raw else None
    decision_metric = cfg.backtest.decision_metric if cfg else "wape"
    n_series = (summary or {}).get("n_series") or (cfg.data.series_limit if cfg else None)
    leaderboard_rows = read_leaderboard(run_id, settings=settings)
    aggregate_rows = read_metric_aggregates(run_id, settings=settings)
    prediction_counts = read_prediction_counts(run_id, settings=settings)
    coverage_rows = read_backtest_coverage(run_id, settings=settings)
    comparable_rows = read_comparable_leaderboard(run_id, settings=settings)
    return _assemble_review(
        run_id,
        summary,
        decision_metric,
        n_series,
        leaderboard_rows,
        aggregate_rows,
        prediction_counts,
        coverage_rows,
        comparable_rows,
    )


assemble_review = _assemble_review
cohorts_by_model = _cohorts_by_model
