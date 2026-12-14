"""Prescriptive covariate shock simulation, monotonic clamping, and margin comparison."""

from __future__ import annotations

from ..monotonicity import audit_scenario_monotonicity
from .shocks import apply_learned_ensemble_rows as _apply_learned_ensemble_rows
from .shocks import apply_scenario_shocks
from .shocks import build_baseline_future_frame as _build_baseline_future_frame
from .shocks import clamp_monotonic_trajectories as _clamp_monotonic_trajectories
from .shocks import expected_scenario_dir as _expected_scenario_dir
from .shocks import infer_price_col as _infer_price_col
from .shocks import parse_single_shock as _parse_single_shock
from .shocks import resolve_unit_cost_array as _resolve_unit_cost_array
from .simulator import simulate_scenarios
from .summary_plots import compare_scenario_margin_curves, plot_scenarios, summarize_scenarios

__all__ = [
    "_apply_learned_ensemble_rows",
    "_build_baseline_future_frame",
    "_clamp_monotonic_trajectories",
    "_expected_scenario_dir",
    "_infer_price_col",
    "_parse_single_shock",
    "_resolve_unit_cost_array",
    "apply_scenario_shocks",
    "audit_scenario_monotonicity",
    "compare_scenario_margin_curves",
    "plot_scenarios",
    "simulate_scenarios",
    "summarize_scenarios",
]
