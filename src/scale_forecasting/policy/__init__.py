"""Auto-Forecaster policy engine: constants, schema inference, profiling, tier & autofocus rules."""

from __future__ import annotations

from .autofocus_dag import (
    estimate_continue_confidence,
    propose_autofocus_dag_branches,
    propose_autofocus_synthesis_pass,
)
from .autofocus_rules import propose_autofocus_pass
from .constants import (
    EXPOSURE_TIERS,
    LARGE_OR_HYPERSCALE_REGIMES,
    SCALE_REGIMES,
    classify_scale_regime,
    select_hierarchy_reconciliation_methods,
)
from .panel_profiler import (
    DEFAULT_HORIZON_BY_FREQ,
    DataProfile,
    DatasetProfile,
    PanelAutoProfile,
    inspect_panel_for_auto,
)
from .schema_inference import infer_columns_and_freq, resolve_bq_table_columns
from .thresholds import evolved_policy_thresholds
from .tier_selection import select_default_baselines, select_tier_models_and_features

__all__ = [
    "DEFAULT_HORIZON_BY_FREQ",
    "EXPOSURE_TIERS",
    "LARGE_OR_HYPERSCALE_REGIMES",
    "SCALE_REGIMES",
    "DataProfile",
    "DatasetProfile",
    "PanelAutoProfile",
    "classify_scale_regime",
    "estimate_continue_confidence",
    "evolved_policy_thresholds",
    "infer_columns_and_freq",
    "inspect_panel_for_auto",
    "propose_autofocus_dag_branches",
    "propose_autofocus_pass",
    "propose_autofocus_synthesis_pass",
    "resolve_bq_table_columns",
    "select_default_baselines",
    "select_hierarchy_reconciliation_methods",
    "select_tier_models_and_features",
]
