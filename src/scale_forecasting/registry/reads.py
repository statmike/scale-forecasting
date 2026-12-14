"""Read-side BigQuery queries over the forecast registry — backward-compatible facade."""

from __future__ import annotations

from .diagnostic_view_reads import (
    read_anomalies_view,
    read_bias_and_exceptions,
    read_executive_sop_summary,
    read_feature_attributions_view,
    read_fva_waterfall,
    read_horizon_decay_view,
)
from .metric_reads import (
    read_arm_comparison,
    read_backtest_coverage,
    read_best_params,
    read_cell_metrics,
    read_comparable_leaderboard,
    read_coverage_by_step,
    read_leaderboard,
    read_metric_aggregates,
    read_prediction_counts,
)
from .run_reads import (
    RECENT_RUNS_COLUMNS,
    read_cell_groups,
    read_cell_timing,
    read_progress,
    read_recent_runs,
    read_run_config,
    read_run_summary,
)
from .series_reads import (
    read_feature_attributions,
    read_oof,
    read_predictions,
    read_series_covariates,
    read_series_history,
)
from .tables import resolve_settings
from .time_parse import parse_ts

__all__ = [
    "RECENT_RUNS_COLUMNS",
    "parse_ts",
    "read_anomalies_view",
    "read_arm_comparison",
    "read_backtest_coverage",
    "read_best_params",
    "read_bias_and_exceptions",
    "read_cell_groups",
    "read_cell_metrics",
    "read_cell_timing",
    "read_comparable_leaderboard",
    "read_coverage_by_step",
    "read_executive_sop_summary",
    "read_feature_attributions",
    "read_feature_attributions_view",
    "read_fva_waterfall",
    "read_horizon_decay_view",
    "read_leaderboard",
    "read_metric_aggregates",
    "read_oof",
    "read_prediction_counts",
    "read_predictions",
    "read_progress",
    "read_recent_runs",
    "read_run_config",
    "read_run_summary",
    "read_series_covariates",
    "read_series_history",
    "resolve_settings",
]
