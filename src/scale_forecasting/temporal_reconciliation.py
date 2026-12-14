"""Backward-compatible facade for temporal (THieF) and cross-temporal reconciliation."""

from __future__ import annotations

from .reconciliation.coherent_paths import sample_coherent_paths
from .reconciliation.cross_temporal import (
    reconcile_cross_temporal,
    verify_cross_temporal_coherence,
)
from .reconciliation.temporal import (
    reconcile_series_temporal,
    reconcile_temporal_forecasts,
    reconcile_temporal_matrix,
    temporal_covariance_matrix,
)
from .reconciliation.temporal_hierarchy import (
    DEFAULT_TEMPORAL_FACTORS,
    TEMPORAL_RECONCILIATION_METHODS,
    VALID_TEMPORAL_METHODS,
    SafeArrayDict,
    TemporalHierarchySpec,
    aggregate_temporal_history,
    aggregate_temporal_series,
    build_temporal_hierarchy,
    build_temporal_summing_matrix,
    default_temporal_aggregations,
    verify_temporal_coherence,
)

_SafeArrayDict = SafeArrayDict
resolve_temporal_aggregations = default_temporal_aggregations
build_temporal_hierarchy_spec = build_temporal_hierarchy
reconcile_temporal_series = reconcile_series_temporal
cross_temporal_mint = reconcile_cross_temporal
reconcile_cross_temporal_forecasts = reconcile_cross_temporal
reconcile_forecasts_temporal = reconcile_temporal_forecasts
temporal_reconcile_df = reconcile_temporal_forecasts
reconcile_temporal = reconcile_temporal_forecasts

__all__ = [
    "DEFAULT_TEMPORAL_FACTORS",
    "TEMPORAL_RECONCILIATION_METHODS",
    "VALID_TEMPORAL_METHODS",
    "SafeArrayDict",
    "TemporalHierarchySpec",
    "aggregate_temporal_history",
    "aggregate_temporal_series",
    "build_temporal_hierarchy",
    "build_temporal_hierarchy_spec",
    "build_temporal_summing_matrix",
    "cross_temporal_mint",
    "default_temporal_aggregations",
    "reconcile_cross_temporal",
    "reconcile_cross_temporal_forecasts",
    "reconcile_forecasts_temporal",
    "reconcile_series_temporal",
    "reconcile_temporal",
    "reconcile_temporal_forecasts",
    "reconcile_temporal_matrix",
    "reconcile_temporal_series",
    "resolve_temporal_aggregations",
    "sample_coherent_paths",
    "temporal_covariance_matrix",
    "temporal_reconcile_df",
    "verify_cross_temporal_coherence",
    "verify_temporal_coherence",
]
