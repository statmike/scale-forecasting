"""Econometric and operational forecast diagnostics — pure DataFrame analytics."""

from __future__ import annotations

from ..elasticity import (
    PROMO_ELASTICITY_COLUMNS,
    compute_promo_elasticity,
    compute_promo_elasticity_decomposition,
    make_confounded_promo_dgp,
    plot_promo_elasticity,
    promo_elasticity_df,
    summarize_promo_elasticity,
)
from .anomalies import ANOMALY_COLUMNS as _ANOMALY_COLUMNS
from .anomalies import compute_anomalies
from .anomalies import freq_timedelta as _freq_timedelta
from .bias import compute_bias_report
from .change_points import CHANGE_POINT_COLUMNS as _CHANGE_POINT_COLUMNS
from .change_points import compute_change_points
from .change_points import segment_change_indices as _segment_change_indices
from .fva import compute_fva, plot_fva
from .fva import match_sibling_baselines as _match_sibling_baselines
from .horizon_decay import compute_horizon_decay, plot_horizon_decay
from .hypothesis_tests import diebold_mariano_test, wilcoxon_pvalue
from .inventory_policy import (
    INVENTORY_POLICY_COLUMNS,
    compute_inventory_policy,
    plot_inventory_policy,
)
from .inventory_policy import normal_loss as _normal_loss
from .inventory_policy import normalize_inventory_overrides as _normalize_inventory_overrides
from .inventory_policy import protection_sigma_vector as _protection_sigma_vector
from .inventory_policy import pub_INVENTORY_POLICY_COLUMNS as _INVENTORY_POLICY_COLUMNS
from .inventory_policy import solve_z_for_fill_rate as _solve_z_for_fill_rate
from .inventory_policy import window_sum as _window_sum
from .monitoring import (
    compute_exceptions_queue,
    compute_realized_accuracy,
    compute_revision_stability,
)
from .oof_prep import BASELINE_CANDIDATES
from .oof_prep import STAGE_ORDER as _STAGE_ORDER
from .oof_prep import ar1_sum_scale as _ar1_sum_scale
from .oof_prep import cell_metric_loss as _cell_metric_loss
from .oof_prep import classify_model_stage as _classify_model_stage
from .oof_prep import ensure_oof_columns as _ensure_oof_columns
from .oof_prep import estimate_oof_error_rho as _estimate_oof_error_rho
from .oof_prep import resolve_baseline_model as _resolve_baseline_model
from .temporal_rollup import rollup_time

__all__ = [
    "BASELINE_CANDIDATES",
    "INVENTORY_POLICY_COLUMNS",
    "PROMO_ELASTICITY_COLUMNS",
    "_ANOMALY_COLUMNS",
    "_CHANGE_POINT_COLUMNS",
    "_INVENTORY_POLICY_COLUMNS",
    "_STAGE_ORDER",
    "_ar1_sum_scale",
    "_cell_metric_loss",
    "_classify_model_stage",
    "_ensure_oof_columns",
    "_estimate_oof_error_rho",
    "_freq_timedelta",
    "_match_sibling_baselines",
    "_normal_loss",
    "_normalize_inventory_overrides",
    "_protection_sigma_vector",
    "_resolve_baseline_model",
    "_segment_change_indices",
    "_solve_z_for_fill_rate",
    "_window_sum",
    "compute_anomalies",
    "compute_bias_report",
    "compute_change_points",
    "compute_exceptions_queue",
    "compute_fva",
    "compute_horizon_decay",
    "compute_inventory_policy",
    "compute_promo_elasticity",
    "compute_promo_elasticity_decomposition",
    "compute_realized_accuracy",
    "compute_revision_stability",
    "diebold_mariano_test",
    "make_confounded_promo_dgp",
    "plot_fva",
    "plot_horizon_decay",
    "plot_inventory_policy",
    "plot_promo_elasticity",
    "promo_elasticity_df",
    "rollup_time",
    "summarize_promo_elasticity",
    "wilcoxon_pvalue",
]
