"""Top-down Goal-Seek QP allocation across spatial hierarchies and forecast horizons."""

from __future__ import annotations

from .allocator import allocate_target
from .contracts import FEAS_TOL as _FEAS_TOL
from .contracts import GOAL_SEEK_COLUMNS, GoalSeekResult
from .contracts import VAR_FLOOR as _VAR_FLOOR
from .contracts import Z_80 as _Z_80
from .hierarchy_inference import build_flat_hierarchy_spec as _build_flat_hierarchy_spec
from .hierarchy_inference import (
    canonicalize_sim_cluster_node_id as _canonicalize_sim_cluster_node_id,
)
from .hierarchy_inference import infer_hierarchy_spec_from_frame as _infer_hierarchy_spec_from_frame
from .hierarchy_inference import resolve_bottom_covariance as _resolve_bottom_covariance
from .qp_solver import solve_bounded_simplex_projection as _solve_bounded_simplex_projection
from .qp_solver import solve_constrained_qp as _solve_constrained_qp
from .summary_plots import plot_goal_seek, summarize_goal_seek

__all__ = [
    "GOAL_SEEK_COLUMNS",
    "_FEAS_TOL",
    "_VAR_FLOOR",
    "_Z_80",
    "GoalSeekResult",
    "_build_flat_hierarchy_spec",
    "_canonicalize_sim_cluster_node_id",
    "_infer_hierarchy_spec_from_frame",
    "_resolve_bottom_covariance",
    "_solve_bounded_simplex_projection",
    "_solve_constrained_qp",
    "allocate_target",
    "plot_goal_seek",
    "summarize_goal_seek",
]

allocate_forecast_target = allocate_target
__all__ = [*__all__, "allocate_forecast_target"]
