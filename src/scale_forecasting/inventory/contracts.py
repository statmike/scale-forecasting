"""Inventory, pre-pack, and rebalancing column schemas and result dataclasses."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import pandas as pd

from ..diagnostics import (
    INVENTORY_POLICY_COLUMNS,
)
from ..errors import ConfigError

_APPENDED_OPTIMIZER_COLUMNS: tuple[str, ...] = (
    "unconstrained_service_level",
    "unconstrained_safety_stock",
    "unconstrained_order_qty",
    "unconstrained_total_cost",
    "unit_cost",
    "unit_volume",
    "vendor_moq",
    "order_cost",
    "order_spend",
    "order_volume",
    "allocation_ratio",
    "shadow_price_budget",
    "shadow_price_volume",
    "shadow_price_units",
    "portfolio_fill_rate",
    "binding_constraint",
    "uncertainty_source",
)

INVENTORY_OPTIMIZER_COLUMNS: tuple[str, ...] = (
    *INVENTORY_POLICY_COLUMNS,
    *_APPENDED_OPTIMIZER_COLUMNS,
)


class _InventoryConfigError(ConfigError, ValueError):
    """Inventory optimizer error inheriting from both `ConfigError` and `ValueError`."""


PREPACK_ALLOCATION_COLUMNS: tuple[str, ...] = (
    "store_id",
    "size_id",
    "ts_id",
    "simplex_size_share",
    "target_demand_units",
    "initial_inventory",
    "allocated_pack_units",
    "final_inventory_units",
    "under_allocated_units",
    "over_allocated_units",
    "allocated_size_share",
    "underage_cost",
    "overage_cost",
    "imbalance_cost",
    "status",
)

PREPACK_ORDER_COLUMNS: tuple[str, ...] = (
    "store_id",
    "pack_id",
    "packs_ordered",
    "units_per_pack",
    "total_pack_units",
    "pack_cost",
    "total_pack_spend",
    "pack_composition",
)

REBALANCING_TRANSFER_COLUMNS: tuple[str, ...] = (
    "item_id",
    "origin_id",
    "destination_id",
    "transfer_units",
    "unit_transfer_cost",
    "total_transfer_cost",
    "transfer_lead_time",
    "origin_excess_before",
    "destination_shortfall_before",
    "net_economic_benefit",
)

REBALANCING_NODE_COLUMNS: tuple[str, ...] = (
    "ts_id",
    "item_id",
    "location_id",
    "initial_inventory",
    "target_position",
    "protection_demand",
    "safety_stock",
    "outbound_transfer_units",
    "inbound_transfer_units",
    "final_inventory",
    "unbalanced_shortfall_units",
    "post_transfer_shortfall_units",
    "unbalanced_excess_units",
    "post_transfer_excess_units",
    "underage_cost",
    "overage_cost",
    "baseline_node_cost",
    "post_transfer_node_cost",
    "status",
)

DEFAULT_PREPACK_BUNDLES: Mapping[str, Mapping[str, int]] = MappingProxyType(
    {
        "pack_core": MappingProxyType({"S": 1, "M": 2, "L": 2, "XL": 1}),
        "pack_small": MappingProxyType({"S": 2, "M": 2, "L": 1, "XL": 0}),
        "pack_large": MappingProxyType({"S": 0, "M": 1, "L": 2, "XL": 2}),
    }
)


@dataclass(frozen=True)
class PrepackOptimizationResult:
    r"""Structured output of :func:`optimize_prepacks`.

    Attributes:
        allocation_df: Store x size allocation vs. simplex demand target
            (`PREPACK_ALLOCATION_COLUMNS`).
        pack_orders_df: Integer pre-pack bundle counts ordered per store (`PREPACK_ORDER_COLUMNS`).
        size_curves_df: Compositional simplex size-share curves ($\sum_k p_{s,k} = 1.0$,
            $p_{s,k} > 0$) per store.
        status: Solver status (`"optimal"`, `"feasible"`, or `"infeasible"`).
        is_feasible: True when all budget, unit, pack-cap, and fill-rate constraints are met.
        total_demand_units: Total target demand across all stores and sizes.
        total_allocated_units: Total new units delivered via integer pre-packs.
        total_under_units: Total size-level under-allocation (stockout shortfall) units.
        total_over_units: Total size-level over-allocation (leftover broken-size) units.
        fill_rate: Achieved size-level demand fill rate (`1 - under_units / demand_units`).
        size_curve_l1_error: Demand-weighted $L_1$ discrepancy between target and allocated
            size shares.
        total_cost: Total objective cost (underage + overage + pack procurement cost).
        relaxation_hint: Actionable diagnostic message when constraints are infeasible.
    """

    allocation_df: pd.DataFrame
    pack_orders_df: pd.DataFrame
    size_curves_df: pd.DataFrame
    status: str
    is_feasible: bool
    total_demand_units: float
    total_allocated_units: float
    total_under_units: float
    total_over_units: float
    fill_rate: float
    size_curve_l1_error: float
    total_cost: float
    relaxation_hint: str | None = None

    @property
    def fill_rate_pct(self) -> float:
        """Alias for ``fill_rate`` (`[0, 1]`) matching `AssortmentOptimizationResult`."""
        return self.fill_rate

    @property
    def total_overstock_units(self) -> float:
        """Alias for ``total_over_units``."""
        return self.total_over_units

    @property
    def total_shortfall_units(self) -> float:
        """Alias for ``total_under_units``."""
        return self.total_under_units


@dataclass(frozen=True)
class RebalancingOptimizationResult:
    """Structured output of :func:`optimize_rebalancing`.

    Attributes:
        transfers_df: Optimal origin-to-destination lateral inventory transfers
            (`REBALANCING_TRANSFER_COLUMNS`).
        node_summary_df: Per-node inventory position before and after lateral rebalancing
            (`REBALANCING_NODE_COLUMNS`).
        status: Solver status (`"optimal"`, `"feasible"`, or `"infeasible"`).
        is_feasible: True when all transfer budget, unit, capacity, and fill-rate constraints hold.
        total_transferred_units: Total units laterally transferred across all lanes.
        total_transfer_cost: Total freight/transshipment cost incurred.
        stockout_units_avoided: Reduction in network-wide shortfall units achieved by rebalancing.
        baseline_network_cost: Total stockout + excess holding cost with zero lateral transfers.
        optimal_network_cost: Total stockout + excess holding + transfer cost after rebalancing.
        net_cost_savings: ``baseline_network_cost - optimal_network_cost``.
        relaxation_hint: Actionable diagnostic message when constraints are infeasible.
    """

    transfers_df: pd.DataFrame
    node_summary_df: pd.DataFrame
    status: str
    is_feasible: bool
    total_transferred_units: float
    total_transfer_cost: float
    stockout_units_avoided: float
    baseline_network_cost: float
    optimal_network_cost: float
    net_cost_savings: float
    relaxation_hint: str | None = None


APPENDED_OPTIMIZER_COLUMNS = _APPENDED_OPTIMIZER_COLUMNS
InventoryConfigError = _InventoryConfigError
