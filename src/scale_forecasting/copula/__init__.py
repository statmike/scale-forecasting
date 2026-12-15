"""Joint Gaussian/Student-t/Iman-Conover copula trajectories, proper scoring, and tail risk."""

from __future__ import annotations

from .contracts import COPULA_TYPES, VALID_COPULA_TYPES, CopulaRiskSummary
from .contracts import PROB_EPS as _PROB_EPS
from .contracts import Z_80 as _Z_80
from .contracts import CopulaType as CopulaType
from .correlation import estimate_cross_series_correlation as _estimate_cross_series_correlation
from .correlation import estimate_horizon_correlation as _estimate_horizon_correlation
from .correlation import extract_residual_series as _extract_residual_series
from .correlation import nearest_correlation_matrix as _nearest_correlation_matrix
from .correlation import randomized_pit as _randomized_pit
from .correlation import resolve_similarity_shrinkage_weight as _resolve_similarity_shrinkage_weight
from .correlation import select_copula_type as _select_copula_type
from .correlation import shrink_correlation_toward_similarity
from .sampling import invert_marginal_quantiles_for_series as _invert_marginal_quantiles_for_series
from .sampling import sample_copula_uniforms as _sample_copula_uniforms
from .scoring_and_risk import (
    compute_tail_risk,
    evaluate_trajectory_paths,
    plot_trajectories,
    summarize_trajectory_risk,
    tail_risk_df,
)
from .trajectories import sample_trajectories

__all__ = [
    "COPULA_TYPES",
    "VALID_COPULA_TYPES",
    "_PROB_EPS",
    "_Z_80",
    "CopulaRiskSummary",
    "_estimate_cross_series_correlation",
    "_estimate_horizon_correlation",
    "_extract_residual_series",
    "_invert_marginal_quantiles_for_series",
    "_nearest_correlation_matrix",
    "_randomized_pit",
    "_resolve_similarity_shrinkage_weight",
    "_sample_copula_uniforms",
    "_select_copula_type",
    "compute_tail_risk",
    "evaluate_trajectory_paths",
    "plot_trajectories",
    "sample_trajectories",
    "shrink_correlation_toward_similarity",
    "summarize_trajectory_risk",
    "tail_risk_df",
]

sample_copula_trajectories = sample_trajectories
sample_joint_trajectories = sample_trajectories
__all__ = [
    *__all__,
    "CopulaType",
    "sample_copula_trajectories",
    "sample_joint_trajectories",
    "summarize_trajectory_risk",
    "tail_risk_df",
]
