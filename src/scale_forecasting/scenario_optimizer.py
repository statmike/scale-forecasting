"""Prescriptive promo & pricing calendar optimizer — thin facade over ``scenario_optimization``."""

from __future__ import annotations

from .scenario_optimization.contracts import (
    SCENARIO_OPTIMIZATION_COLUMNS,
    SCENARIO_OPTIMIZATION_SUMMARY_COLUMNS,
    ScenarioOptimizationResult,
)
from .scenario_optimization.contracts import ScenarioOptimizerError as _ScenarioOptimizerError
from .scenario_optimization.milp_solver import is_schedule_feasible as _is_schedule_feasible
from .scenario_optimization.milp_solver import solve_phase1_milp as _solve_phase1_milp
from .scenario_optimization.optimizer import optimize_scenario
from .scenario_optimization.price_polish import plot_optimal_scenario
from .scenario_optimization.price_polish import polish_prices_slsqp as _polish_prices_slsqp
from .scenario_optimization.response_surface import (
    build_baseline_forecasts_from_history as _build_baseline_forecasts_from_history,
)
from .scenario_optimization.response_surface import (
    estimate_sku_structural_params as _estimate_sku_structural_params,
)
from .scenario_optimization.response_surface import resolve_inputs as _resolve_inputs

__all__ = [
    "SCENARIO_OPTIMIZATION_COLUMNS",
    "SCENARIO_OPTIMIZATION_SUMMARY_COLUMNS",
    "ScenarioOptimizationResult",
    "_ScenarioOptimizerError",
    "_build_baseline_forecasts_from_history",
    "_estimate_sku_structural_params",
    "_is_schedule_feasible",
    "_polish_prices_slsqp",
    "_resolve_inputs",
    "_solve_phase1_milp",
    "optimize_scenario",
    "plot_optimal_scenario",
]
