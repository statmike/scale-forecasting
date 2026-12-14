"""Multi-SKU portfolio inventory, pre-pack allocation, and store rebalancing — thin facade."""

from __future__ import annotations

from .diagnostics import INVENTORY_POLICY_COLUMNS as INVENTORY_POLICY_COLUMNS
from .inventory.contracts import APPENDED_OPTIMIZER_COLUMNS as _APPENDED_OPTIMIZER_COLUMNS
from .inventory.contracts import (
    DEFAULT_PREPACK_BUNDLES,
    INVENTORY_OPTIMIZER_COLUMNS,
    PREPACK_ALLOCATION_COLUMNS,
    PREPACK_ORDER_COLUMNS,
    REBALANCING_NODE_COLUMNS,
    REBALANCING_TRANSFER_COLUMNS,
    PrepackOptimizationResult,
    RebalancingOptimizationResult,
)
from .inventory.contracts import InventoryConfigError as _InventoryConfigError
from .inventory.frontier import compute_inventory_frontier, plot_inventory_frontier
from .inventory.lot_sizing import expected_shortage_for_sku as _expected_shortage_for_sku
from .inventory.lot_sizing import solve_discrete_lot_sizing_milp as _solve_discrete_lot_sizing_milp
from .inventory.policy_inputs import extract_history_df as _extract_history_df
from .inventory.policy_inputs import extract_predictions_and_oof as _extract_predictions_and_oof
from .inventory.policy_inputs import fallback_sample_trajectories as _fallback_sample_trajectories
from .inventory.policy_inputs import get_or_sample_copula_paths as _get_or_sample_copula_paths
from .inventory.policy_inputs import normal_loss as _normal_loss
from .inventory.policy_inputs import normalize_inventory_overrides as _normalize_inventory_overrides
from .inventory.policy_inputs import resolve_sku_param as _resolve_sku_param
from .inventory.policy_inputs import solve_z_for_fill_rate as _solve_z_for_fill_rate
from .inventory.policy_inputs import window_sum_1d as _window_sum_1d
from .inventory.policy_inputs import window_sum_2d as _window_sum_2d
from .inventory.portfolio import optimize_inventory_portfolio
from .inventory.prepacks import RECONCILED_SUFFIXES as _RECONCILED_SUFFIXES
from .inventory.prepacks import (
    estimate_simplex_size_curves,
    optimize_prepacks,
    optimize_prepacks_df,
)
from .inventory.prepacks import filter_leaf_and_select_model as _filter_leaf_and_select_model
from .inventory.prepacks import is_aggregate_hierarchy_node as _is_aggregate_hierarchy_node
from .inventory.rebalancing import optimize_rebalancing, optimize_rebalancing_df

__all__ = [
    "DEFAULT_PREPACK_BUNDLES",
    "INVENTORY_OPTIMIZER_COLUMNS",
    "PREPACK_ALLOCATION_COLUMNS",
    "PREPACK_ORDER_COLUMNS",
    "REBALANCING_NODE_COLUMNS",
    "REBALANCING_TRANSFER_COLUMNS",
    "_APPENDED_OPTIMIZER_COLUMNS",
    "_RECONCILED_SUFFIXES",
    "PrepackOptimizationResult",
    "RebalancingOptimizationResult",
    "_InventoryConfigError",
    "_expected_shortage_for_sku",
    "_extract_history_df",
    "_extract_predictions_and_oof",
    "_fallback_sample_trajectories",
    "_filter_leaf_and_select_model",
    "_get_or_sample_copula_paths",
    "_is_aggregate_hierarchy_node",
    "_normal_loss",
    "_normalize_inventory_overrides",
    "_resolve_sku_param",
    "_solve_discrete_lot_sizing_milp",
    "_solve_z_for_fill_rate",
    "_window_sum_1d",
    "_window_sum_2d",
    "compute_inventory_frontier",
    "estimate_simplex_size_curves",
    "optimize_inventory_portfolio",
    "optimize_prepacks",
    "optimize_prepacks_df",
    "optimize_rebalancing",
    "optimize_rebalancing_df",
    "plot_inventory_frontier",
]

optimize_inventory_df = optimize_inventory_portfolio
__all__ = [*__all__, "optimize_inventory_df"]
