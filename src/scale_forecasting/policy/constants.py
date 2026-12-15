"""Scale regime definitions, exposure tiers, and reconciliation method defaults (Layer-1 leaf)."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any


def _freeze_nested(obj: Any) -> Any:
    if isinstance(obj, dict):
        return MappingProxyType({k: _freeze_nested(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_freeze_nested(v) for v in obj)
    return obj


LARGE_OR_HYPERSCALE_REGIMES: frozenset[str] = frozenset({"large", "hyperscale"})

_raw_scale_regimes: dict[str, dict[str, Any]] = {
    "micro": {
        "max_series": 14,
        "default_cloud_workers": 1,
        "title": "Micro Panel (1–14 series)",
        "strategy": (
            "Per-series local statistical, tree, and zero-shot foundation models lead; "
            "trained @global neural models deferred unless cross-series correlation is high."
        ),
    },
    "small": {
        "max_series": 199,
        "default_cloud_workers": 1,
        "title": "Small Panel (15–199 series)",
        "strategy": (
            "Hybrid local + @global crossover: runs per-series and pooled models side-by-side "
            "to measure empirical pooling FVA."
        ),
    },
    "medium": {
        "max_series": 2499,
        "default_cloud_workers": 2,
        "title": "Medium Panel (200–2,499 series)",
        "strategy": (
            "Global trees, neural nets, and foundation models lead; prunes slow O(T^2) "
            "per-series iterative statistical models on local CPU."
        ),
    },
    "large": {
        "max_series": 24999,
        "default_cloud_workers": 4,
        "title": "Large Fleet (2,500–24,999 series)",
        "strategy": (
            "Global neural/foundation + fast linear-time statistical models with multi-worker "
            "cloud sharding and top-K ensemble parsimony."
        ),
    },
    "hyperscale": {
        "max_series": 10_000_000,
        "default_cloud_workers": 8,
        "title": "Hyperscale Fleet (25,000+ series)",
        "strategy": (
            "Hyperscale distributed portfolio (Spark Serverless / Ray / Vertex GPU / BigQuery) "
            "with 1–2 fold CV and top-3 parsimony ensembling."
        ),
    },
}


SCALE_REGIMES: Mapping[str, Mapping[str, Any]] = _freeze_nested(_raw_scale_regimes)
del _raw_scale_regimes


def classify_scale_regime(n_series: int) -> str:
    """Classify panel series count `n_series` into one of the 5 canonical scale regimes."""
    if n_series < 15:
        return "micro"
    if n_series < 200:
        return "small"
    if n_series < 2500:
        return "medium"
    if n_series < 25000:
        return "large"
    return "hyperscale"


_raw_exposure_tiers: dict[str, dict[str, Any]] = {
    "first_light": {
        "title": "First Light (~20s local / ~55s BQ / ~6m cloud)",
        "description": (
            "Rapid baseline exposure: seasonal naive + fast statistical + gradient boosted trees "
            "with a 1-fold backtest to verify data plumbing and establish the FVA baseline."
        ),
        "default_max_passes": 1,
        "target_local_seconds": 25.0,
        "target_bq_minutes": 1.0,
        "target_cloud_minutes": 6.5,
    },
    "wide_field": {
        "title": "Wide Field (~2m local / ~2m BQ / ~7-16m cloud, Default)",
        "description": (
            "Balanced multi-family survey across Statistical, ML Trees, and Zero-Shot Foundation "
            "models with 2-fold CV, covariate FVA baselines, and champion selection."
        ),
        "default_max_passes": 2,
        "target_local_seconds": 120.0,
        "target_bq_minutes": 2.2,
        "target_cloud_minutes": 9.0,
    },
    "deep_sky": {
        "title": "Deep Sky (~6m local / ~4.5m BQ / ~12-22m cloud)",
        "description": (
            "Deep cross-series global + local survey adding CatBoost, TiDE/TSMixer neural "
            "architectures, 3-fold CV, fleetwide HPO, and multi-branch Tournament DAG autofocus."
        ),
        "default_max_passes": 3,
        "target_local_seconds": 360.0,
        "target_bq_minutes": 4.5,
        "target_cloud_minutes": 16.0,
    },
    "deep_field": {
        "title": "Deep Field (~15m local / ~8m BQ / ~20-35m cloud)",
        "description": (
            "Exhaustive observatory exposure across all eligible families (Statistical, ML, "
            "Deep Learning, Foundation, and BigQuery ML SQL), 3-fold CV, Optuna HPO, and "
            "learned stacking ensembles."
        ),
        "default_max_passes": 4,
        "target_local_seconds": 900.0,
        "target_bq_minutes": 8.0,
        "target_cloud_minutes": 28.0,
    },
}


EXPOSURE_TIERS: Mapping[str, Mapping[str, Any]] = _freeze_nested(_raw_exposure_tiers)
del _raw_exposure_tiers


def select_hierarchy_reconciliation_methods(
    profile: Any,
    *,
    tier: str = "wide_field",
) -> list[str]:
    """Select hierarchy reconciliation methods matched to node count ($N_{\\text{nodes}}$ vs. $T$)
    and leaf sparsity (`zero_fraction`).
    """
    n_nodes = max(profile.hierarchy_node_count, profile.n_series)
    t_obs = max(1, profile.median_n_obs)
    is_sparse_leaves = profile.zero_fraction >= 0.30 or profile.dominant_regime in (
        "intermittent",
        "lumpy",
    )

    if n_nodes > 500:
        # Large enterprise tree: O(N) diagonal & structural methods avoid O(N^3) dense covariance
        methods = ["wls_var", "wls_struct", "bottom_up"]
    elif n_nodes > 75 or n_nodes > t_obs:
        # Medium tree (N > 75 or N > T): shrinkage / diagonal WLS + non-negative projection
        primary = "mint_nonneg" if profile.non_negative else "mint_shrink"
        methods = [primary, "wls_var", "wls_struct", "bottom_up"]
    else:
        # Compact tree (N <= 75 and T >= N)
        primary = "mint_nonneg" if profile.non_negative else "mint_shrink"
        if tier in ("deep_sky", "deep_field"):
            methods = [primary, "mint_shrink", "wls_var", "bottom_up"]
        else:
            methods = [primary, "bottom_up"]

    if is_sparse_leaves and "top_down" not in methods:
        methods.append("top_down")
    return list(dict.fromkeys(methods))
