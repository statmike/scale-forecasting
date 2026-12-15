"""Clearance, contract volume, and assortment schemas and result dataclasses."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

DEFAULT_DISCOUNT_LADDER: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30, 0.50)

CLEARANCE_SCHEDULE_COLUMNS: tuple[str, ...] = (
    "ts_id",
    "ds",
    "horizon_step",
    "baseline_price",
    "optimal_discount_pct",
    "optimal_price",
    "baseline_units",
    "expected_units",
    "incremental_units",
    "cumulative_units",
    "remaining_inventory",
    "unit_cost",
    "salvage_value",
    "unit_volume",
    "space_freed_step",
    "cumulative_space_freed",
    "baseline_revenue",
    "optimal_revenue",
    "baseline_margin",
    "optimal_margin",
    "cannibalization_loss",
    "net_profit_contribution",
    "is_expired_step",
    "price_elasticity",
    "elasticity_source",
)

CLEARANCE_SUMMARY_COLUMNS: tuple[str, ...] = (
    "ts_id",
    "initial_inventory",
    "expiry_step",
    "baseline_sell_through_units",
    "optimal_sell_through_units",
    "sell_through_pct",
    "unsold_terminal_units",
    "salvage_recovery",
    "spoilage_cost_incurred",
    "total_space_freed",
    "max_discount_pct",
    "first_markdown_step",
    "baseline_gross_profit",
    "optimal_gross_profit",
    "net_profit_lift",
    "price_elasticity",
    "elasticity_source",
    "status",
)

CONTRACT_VOLUME_COLUMNS: tuple[str, ...] = (
    "ts_id",
    "ds",
    "horizon_step",
    "baseline_price",
    "optimal_discount_pct",
    "optimal_price",
    "baseline_units",
    "expected_units",
    "incremental_units",
    "cumulative_portfolio_units",
    "unit_cost",
    "baseline_margin",
    "optimal_margin",
)

CONTRACT_VOLUME_SUMMARY_COLUMNS: tuple[str, ...] = (
    "ts_id",
    "baseline_units",
    "optimal_units",
    "incremental_units",
    "mean_discount_pct",
    "max_discount_pct",
    "baseline_margin",
    "optimal_margin",
    "rebate_allocated",
    "shortfall_penalty_allocated",
    "net_contract_value",
    "price_elasticity",
    "elasticity_source",
)

_MIN_ELASTICITY = -6.0
_MAX_ELASTICITY = -0.05
_MAX_DEMAND_MULTIPLIER = 8.0


@dataclass(frozen=True)
class ClearanceOptimizationResult:
    """Structured output of :func:`optimize_clearance`.

    Attributes:
        schedule_df: Step-by-step markdown schedule with columns
            :data:`CLEARANCE_SCHEDULE_COLUMNS`.
        summary_df: Per-SKU clearance & space-reclamation summary with columns
            :data:`CLEARANCE_SUMMARY_COLUMNS`.
        status: Solver status (`"optimal"`, `"feasible"`, `"infeasible"`, or `"empty"`).
        is_feasible: ``True`` when all sell-through and warehouse space targets were met without
            relaxation.
        total_baseline_profit: Portfolio net profit under a $0\\%$ discount policy (including
            terminal salvage minus spoilage).
        total_optimal_profit: Portfolio net profit under the optimized markdown schedule.
        total_profit_lift: ``total_optimal_profit - total_baseline_profit``.
        total_space_freed: Total warehouse/shelf volume freed by ``reclaim_by_step``.
        target_space_freed: Requested warehouse/shelf volume target (or ``None``).
        overall_sell_through_pct: Portfolio-wide fraction of initial inventory sold before expiry.
        relaxation_hint: Diagnostic message explaining which constraint was unreachable when
            ``is_feasible`` is ``False``.
    """

    schedule_df: pd.DataFrame
    summary_df: pd.DataFrame
    status: str
    is_feasible: bool
    total_baseline_profit: float
    total_optimal_profit: float
    total_profit_lift: float
    total_space_freed: float
    target_space_freed: float | None
    overall_sell_through_pct: float
    relaxation_hint: str | None = None
    hierarchy_rollup_df: pd.DataFrame | None = None


@dataclass(frozen=True)
class ContractVolumeOptimizationResult:
    """Structured output of :func:`optimize_contract_volume`.

    Attributes:
        schedule_df: Step-by-step promotional discount schedule with columns
            :data:`CONTRACT_VOLUME_COLUMNS`.
        summary_df: Per-SKU volume, margin, and rebate allocation summary with columns
            :data:`CONTRACT_VOLUME_SUMMARY_COLUMNS`.
        status: Solver status (`"optimal"`, `"feasible"`, `"infeasible"`, or `"empty"`).
        is_feasible: ``True`` when the contract optimization solved cleanly.
        baseline_portfolio_units: Cumulative portfolio volume at $0\\%$ discount.
        optimal_portfolio_units: Cumulative portfolio volume under the optimal discount plan.
        target_contract_units: Highest active target volume threshold ($\\tau_m$ or $Q_{\\min}$).
        achieved_tier_units: Volume threshold of the rebate tier unlocked by the optimal plan.
        rebate_earned: Lump-sum vendor rebate unlocked ($R_m$).
        shortfall_units: Remaining volume shortfall below ``min_contract_volume``.
        shortfall_penalty: Total Take-or-Pay shortfall penalty incurred.
        cvar_shortfall_units: Expected tail shortfall at ``cvar_alpha`` across demand paths.
        baseline_net_value: Baseline gross margin plus baseline rebate minus baseline penalty.
        optimal_net_value: Optimal gross margin plus earned rebate minus shortfall penalty.
        net_value_lift: ``optimal_net_value - baseline_net_value``.
        relaxation_hint: Optional diagnostic hint if ``min_contract_volume`` exceeds maximum
            physical demand.
    """

    schedule_df: pd.DataFrame
    summary_df: pd.DataFrame
    status: str
    is_feasible: bool
    baseline_portfolio_units: float
    optimal_portfolio_units: float
    target_contract_units: float
    achieved_tier_units: float
    rebate_earned: float
    shortfall_units: float
    shortfall_penalty: float
    cvar_shortfall_units: float
    baseline_net_value: float
    optimal_net_value: float
    net_value_lift: float
    relaxation_hint: str | None = None
    hierarchy_rollup_df: pd.DataFrame | None = None


ASSORTMENT_OPTIMIZER_COLUMNS: tuple[str, ...] = (
    "ts_id",
    "action",
    "is_retained",
    "baseline_units",
    "walk_rate",
    "transferable_share",
    "transferred_out_units",
    "transferred_in_units",
    "lost_walk_units",
    "post_assortment_units",
    "unit_price",
    "unit_cost",
    "unit_margin",
    "fixed_slot_cost",
    "shelf_space",
    "baseline_profit",
    "post_assortment_profit",
    "net_profit_contribution",
    "primary_substitute_ts_id",
    "max_peer_similarity",
    "status",
)

ASSORTMENT_TRANSFERENCE_COLUMNS: tuple[str, ...] = (
    "delisted_ts_id",
    "recipient_ts_id",
    "similarity",
    "transfer_share",
    "transferred_units",
    "transferred_margin",
)


@dataclass(frozen=True)
class AssortmentOptimizationResult:
    """Structured output of :func:`optimize_assortment`.

    Attributes:
        assortment_df: Per-SKU assortment decision (`"KEEP"` vs. `"DELIST"`), walk rate,
            transferred demand, and profit contribution (`ASSORTMENT_OPTIMIZER_COLUMNS`).
        transference_df: Pairwise demand transference flows from delisted SKUs to retained
            substitute SKUs (`ASSORTMENT_TRANSFERENCE_COLUMNS`).
        status: Solver status (`"optimal"`, `"feasible"`, or `"infeasible"`).
        is_feasible: True when all SKU count, shelf space, and category retention constraints
            are satisfied.
        total_candidate_skus: Total candidate SKUs evaluated.
        retained_skus: Count of SKUs kept (`action == "KEEP"`).
        delisted_skus: Count of SKUs delisted (`action == "DELIST"`).
        baseline_category_units: Total baseline demand across all candidate SKUs.
        post_assortment_units: Total retained + transferred demand after assortment rationalization.
        transferred_units: Total demand transferred from delisted SKUs to retained substitutes.
        lost_walk_units: Total category demand lost to shopper walk-away (`walk_rate`).
        category_retention_pct: Fraction of baseline category demand retained (`[0, 1]`).
        mean_walk_rate: Mean intrinsic walk rate across candidate SKUs.
        baseline_net_profit: Net profit of keeping all candidate SKUs (margin minus slot costs).
        optimal_net_profit: Net profit of the optimized assortment including demand transference.
        net_profit_lift: ``optimal_net_profit - baseline_net_profit``.
        shelf_space_used: Total shelf space / facings consumed by retained SKUs.
        relaxation_hint: Actionable diagnostic message when constraints are infeasible.
        hierarchy_rollup_df: Optional bottom-up hierarchy rollup of assortment metrics.
    """

    assortment_df: pd.DataFrame
    transference_df: pd.DataFrame
    status: str
    is_feasible: bool
    total_candidate_skus: int
    retained_skus: int
    delisted_skus: int
    baseline_category_units: float
    post_assortment_units: float
    transferred_units: float
    lost_walk_units: float
    category_retention_pct: float
    mean_walk_rate: float
    baseline_net_profit: float
    optimal_net_profit: float
    net_profit_lift: float
    shelf_space_used: float
    relaxation_hint: str | None = None
    hierarchy_rollup_df: pd.DataFrame | None = None


MIN_ELASTICITY = _MIN_ELASTICITY
MAX_ELASTICITY = _MAX_ELASTICITY
MAX_DEMAND_MULTIPLIER = _MAX_DEMAND_MULTIPLIER
