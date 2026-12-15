"""Auto-Forecaster policy engine — backward-compatible facade over ``policy``."""

from __future__ import annotations

from .policy.autofocus_dag import (
    estimate_continue_confidence,
    propose_autofocus_dag_branches,
    propose_autofocus_synthesis_pass,
)
from .policy.autofocus_rules import propose_autofocus_pass
from .policy.constants import (
    EXPOSURE_TIERS,
    SCALE_REGIMES,
    classify_scale_regime,
    select_hierarchy_reconciliation_methods,
)
from .policy.panel_profiler import DataProfile, DatasetProfile, PanelAutoProfile
from .policy.thresholds import evolved_policy_thresholds
from .policy.tier_selection import select_default_baselines, select_tier_models_and_features

__all__ = [
    "EXPOSURE_TIERS",
    "SCALE_REGIMES",
    "DataProfile",
    "DatasetProfile",
    "PanelAutoProfile",
    "classify_scale_regime",
    "estimate_continue_confidence",
    "evolved_policy_thresholds",
    "propose_autofocus_dag_branches",
    "propose_autofocus_pass",
    "propose_autofocus_synthesis_pass",
    "select_default_baselines",
    "select_hierarchy_reconciliation_methods",
    "select_tier_models_and_features",
]
