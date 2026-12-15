"""Interval coverage and point-forecast arm calibration reports."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

from ..config_schema import RunConfig
from .records import (
    ArmComparison,
    CalibrationReport,
    CoveragePoint,
)
from .records import (
    num as _num,
)

if TYPE_CHECKING:
    from ..settings import Settings

_log = logging.getLogger(__name__)


def _assemble_calibration(
    run_id: str,
    decision_metric: str,
    nominal_coverage: float,
    arm_rows: list[dict[str, Any]],
    coverage_rows: list[dict[str, Any]],
) -> CalibrationReport:
    """Compose a `CalibrationReport` from the two reader payloads (pure)."""
    arms = tuple(
        ArmComparison(
            model_type=r["model_type"],
            compute_engine=r.get("compute_engine"),
            interval_calibration=r.get("interval_calibration"),
            n_series=int(r.get("n_series") or 0),
            n_raw_arm=int(r.get("n_raw_arm") or 0),
            n_auto_decided=int(r.get("n_auto_decided") or 0),
            n_compared=int(r.get("n_compared") or 0),
            n_corrected_wins=int(r.get("n_corrected_wins") or 0),
            mean_margin=_num(r.get("mean_margin")),
            median_margin=_num(r.get("median_margin")),
        )
        for r in arm_rows
    )
    coverage = tuple(
        CoveragePoint(
            model_type=r["model_type"],
            horizon_step=int(r["horizon_step"]),
            n=int(r.get("n") or 0),
            coverage=_num(r.get("coverage")),
            mean_width=_num(r.get("mean_width")),
        )
        for r in coverage_rows
    )
    return CalibrationReport(
        run_id=run_id,
        decision_metric=decision_metric,
        nominal_coverage=nominal_coverage,
        arms=arms,
        coverage=coverage,
    )


def calibration_report(run_id: str, *, settings: Settings | None = None) -> CalibrationReport:
    """Read a finished run's point-forecast and interval diagnostic.

    Reads the config (for the decision metric and the quantile set that defines nominal coverage),
    the per-model arm rollup (`registry.reads.read_arm_comparison`) and the per-step coverage panel
    (`registry.reads.read_coverage_by_step`), then composes via `_assemble_calibration`.
    """
    from ..registry.reads import read_arm_comparison, read_coverage_by_step, read_run_config

    raw = read_run_config(run_id, settings=settings)
    cfg = RunConfig.model_validate(raw) if raw else None
    decision_metric = cfg.backtest.decision_metric if cfg else "wape"
    # Nominal is the span of the shipped quantile set, not a constant: a run that widened its
    # quantiles is not under-covering just because it left the default behind.
    from ..models.base_model import DEFAULT_QUANTILES

    nominal = max(DEFAULT_QUANTILES) - min(DEFAULT_QUANTILES)
    return _assemble_calibration(
        run_id,
        decision_metric,
        nominal,
        read_arm_comparison(run_id, settings=settings),
        read_coverage_by_step(run_id, settings=settings),
    )


def build_calibration_frames(
    report: CalibrationReport,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert a `CalibrationReport` into ``(arms_df, coverage_df)`` pandas ``DataFrame``s (pure).

    * ``arms_df`` summarizes point-forecast bias-correction arm selection (`raw` vs `corrected`
      win rates and relative margins per model).
    * ``coverage_df`` reports empirical prediction-interval coverage and mean interval width at
      each horizon step ($h = 1 \\dots H$) against `report.nominal_coverage`.
    """
    import pandas as pd

    arm_cols = [
        "model_type",
        "compute_engine",
        "interval_calibration",
        "n_series",
        "n_raw_arm",
        "raw_arm_rate",
        "n_auto_decided",
        "n_compared",
        "n_corrected_wins",
        "win_rate",
        "mean_margin",
        "median_margin",
    ]
    cov_cols = [
        "model_type",
        "horizon_step",
        "n",
        "coverage",
        "nominal_coverage",
        "coverage_error",
        "mean_width",
    ]
    arm_records = [
        {
            "model_type": a.model_type,
            "compute_engine": a.compute_engine,
            "interval_calibration": a.interval_calibration,
            "n_series": a.n_series,
            "n_raw_arm": a.n_raw_arm,
            "raw_arm_rate": a.raw_arm_rate,
            "n_auto_decided": a.n_auto_decided,
            "n_compared": a.n_compared,
            "n_corrected_wins": a.n_corrected_wins,
            "win_rate": a.win_rate,
            "mean_margin": a.mean_margin,
            "median_margin": a.median_margin,
        }
        for a in report.arms
    ]
    cov_records = [
        {
            "model_type": p.model_type,
            "horizon_step": p.horizon_step,
            "n": p.n,
            "coverage": p.coverage,
            "nominal_coverage": report.nominal_coverage,
            "coverage_error": (
                p.coverage - report.nominal_coverage if p.coverage is not None else None
            ),
            "mean_width": p.mean_width,
        }
        for p in report.coverage
    ]
    arms_df = (
        pd.DataFrame.from_records(arm_records, columns=arm_cols)
        if arm_records
        else pd.DataFrame(columns=arm_cols)
    )
    cov_df = (
        pd.DataFrame.from_records(cov_records, columns=cov_cols)
        if cov_records
        else pd.DataFrame(columns=cov_cols)
    )
    return arms_df, cov_df


assemble_calibration = _assemble_calibration
