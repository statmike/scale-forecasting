"""Clearance markdown, vendor contract volume, and assortment optimization — thin facade."""

from __future__ import annotations

from .commercial.assortment import build_pairwise_similarity_map as _build_pairwise_similarity_map
from .commercial.assortment import optimize_assortment, optimize_assortment_df
from .commercial.clearance_markdown import optimize_clearance, optimize_clearance_df
from .commercial.contract_volume import optimize_contract_volume, optimize_contract_volume_df
from .commercial.contracts import (
    ASSORTMENT_OPTIMIZER_COLUMNS,
    ASSORTMENT_TRANSFERENCE_COLUMNS,
    CLEARANCE_SCHEDULE_COLUMNS,
    CLEARANCE_SUMMARY_COLUMNS,
    CONTRACT_VOLUME_COLUMNS,
    CONTRACT_VOLUME_SUMMARY_COLUMNS,
    DEFAULT_DISCOUNT_LADDER,
    AssortmentOptimizationResult,
    ClearanceOptimizationResult,
    ContractVolumeOptimizationResult,
)
from .commercial.contracts import MAX_DEMAND_MULTIPLIER as _MAX_DEMAND_MULTIPLIER
from .commercial.contracts import MAX_ELASTICITY as _MAX_ELASTICITY
from .commercial.contracts import MIN_ELASTICITY as _MIN_ELASTICITY
from .commercial.elasticity_priors import ADDITIVE_ROLLUP_CANDIDATES as _ADDITIVE_ROLLUP_CANDIDATES
from .commercial.elasticity_priors import AGGREGATE_TS_IDS as _AGGREGATE_TS_IDS
from .commercial.elasticity_priors import ENSEMBLE_PRIORITY as _ENSEMBLE_PRIORITY
from .commercial.elasticity_priors import RECONCILIATION_PRIORITY as _RECONCILIATION_PRIORITY
from .commercial.elasticity_priors import build_hierarchy_rollup_df as _build_hierarchy_rollup_df
from .commercial.elasticity_priors import demand_at_discount as _demand_at_discount
from .commercial.elasticity_priors import (
    estimate_cvar_downside_fraction as _estimate_cvar_downside_fraction,
)
from .commercial.elasticity_priors import filter_aggregate_nodes as _filter_aggregate_nodes
from .commercial.elasticity_priors import prepare_forecast_frame as _prepare_forecast_frame
from .commercial.elasticity_priors import (
    resolve_price_elasticities_and_similarity as _resolve_price_elasticities_and_similarity,
)
from .commercial.elasticity_priors import resolve_sku_param as _resolve_sku_param
from .commercial.elasticity_priors import (
    select_best_model_and_reconciliation as _select_best_model_and_reconciliation,
)
from .commercial.plots import plot_clearance_schedule

__all__ = [
    "ASSORTMENT_OPTIMIZER_COLUMNS",
    "ASSORTMENT_TRANSFERENCE_COLUMNS",
    "CLEARANCE_SCHEDULE_COLUMNS",
    "CLEARANCE_SUMMARY_COLUMNS",
    "CONTRACT_VOLUME_COLUMNS",
    "CONTRACT_VOLUME_SUMMARY_COLUMNS",
    "DEFAULT_DISCOUNT_LADDER",
    "_ADDITIVE_ROLLUP_CANDIDATES",
    "_AGGREGATE_TS_IDS",
    "_ENSEMBLE_PRIORITY",
    "_MAX_DEMAND_MULTIPLIER",
    "_MAX_ELASTICITY",
    "_MIN_ELASTICITY",
    "_RECONCILIATION_PRIORITY",
    "AssortmentOptimizationResult",
    "ClearanceOptimizationResult",
    "ContractVolumeOptimizationResult",
    "_build_hierarchy_rollup_df",
    "_build_pairwise_similarity_map",
    "_demand_at_discount",
    "_estimate_cvar_downside_fraction",
    "_filter_aggregate_nodes",
    "_prepare_forecast_frame",
    "_resolve_price_elasticities_and_similarity",
    "_resolve_sku_param",
    "_select_best_model_and_reconciliation",
    "optimize_assortment",
    "optimize_assortment_df",
    "optimize_clearance",
    "optimize_clearance_df",
    "optimize_contract_volume",
    "optimize_contract_volume_df",
    "plot_clearance_schedule",
]
