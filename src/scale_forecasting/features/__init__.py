"""Feature engineering, target hygiene, demand-regime routing, and model variants.

Uses PEP 562 lazy ``__getattr__`` so importing Layer-2 ``features.model_variants``
from ``config_schema`` never eagerly pulls Layer-3 ``feature_engineering`` or
``similarity_features``.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ..config_literals import (
    VALID_ABLATION_MODES,
    VALID_COVARIATE_MODES,
    VARIANT_FEATURE_META_KEYS,
    VARIANT_META_KEYS,
    CovProfile,
)
from ..transforms import apply_transform, fit_transform_lambda, invert_transform

if TYPE_CHECKING:
    from .demand_regime import (
        compute_demand_profile,
        regime_compatible_models,
        select_models_for_series,
    )
    from .feature_engineering import (
        build_features,
        build_future_features,
        compute_degree_days_df,
        extract_static_covariates,
        holiday_frame,
        level_shift_step,
    )
    from .model_variants import (
        ModelVariantSpec,
        clean_model_params,
        compute_cov_profile,
        effective_config_for_model,
        expand_model_variants,
        resolve_model_variant,
        should_stamp_variant_diagnostics,
        variant_diagnostics_for,
    )
    from .similarity_features import add_similarity_features
    from .target_hygiene import (
        clean_training_target,
        local_seasonal_baseline,
        regularize_series_grid,
    )

_LAZY_EXPORTS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "compute_demand_profile": (".demand_regime", "compute_demand_profile"),
        "regime_compatible_models": (".demand_regime", "regime_compatible_models"),
        "select_models_for_series": (".demand_regime", "select_models_for_series"),
        "build_features": (".feature_engineering", "build_features"),
        "build_future_features": (".feature_engineering", "build_future_features"),
        "compute_degree_days_df": (".feature_engineering", "compute_degree_days_df"),
        "extract_static_covariates": (".feature_engineering", "extract_static_covariates"),
        "holiday_frame": (".feature_engineering", "holiday_frame"),
        "level_shift_step": (".feature_engineering", "level_shift_step"),
        "ModelVariantSpec": (".model_variants", "ModelVariantSpec"),
        "clean_model_params": (".model_variants", "clean_model_params"),
        "compute_cov_profile": (".model_variants", "compute_cov_profile"),
        "effective_config_for_model": (".model_variants", "effective_config_for_model"),
        "expand_model_variants": (".model_variants", "expand_model_variants"),
        "resolve_model_variant": (".model_variants", "resolve_model_variant"),
        "should_stamp_variant_diagnostics": (".model_variants", "should_stamp_variant_diagnostics"),
        "variant_diagnostics_for": (".model_variants", "variant_diagnostics_for"),
        "add_similarity_features": (".similarity_features", "add_similarity_features"),
        "clean_training_target": (".target_hygiene", "clean_training_target"),
        "local_seasonal_baseline": (".target_hygiene", "local_seasonal_baseline"),
        "regularize_series_grid": (".target_hygiene", "regularize_series_grid"),
        "_with_inferred_freq": (".target_hygiene", "with_inferred_freq"),
        "_fourier_terms": (".feature_engineering", "_fourier_terms"),
        "_trading_day_terms": (".feature_engineering", "_trading_day_terms"),
    }
)

__all__ = [
    "VALID_ABLATION_MODES",
    "VALID_COVARIATE_MODES",
    "VARIANT_FEATURE_META_KEYS",
    "VARIANT_META_KEYS",
    "CovProfile",
    "ModelVariantSpec",
    "add_similarity_features",
    "apply_transform",
    "build_features",
    "build_future_features",
    "clean_model_params",
    "clean_training_target",
    "compute_cov_profile",
    "compute_degree_days_df",
    "compute_demand_profile",
    "effective_config_for_model",
    "expand_model_variants",
    "extract_static_covariates",
    "fit_transform_lambda",
    "holiday_frame",
    "invert_transform",
    "level_shift_step",
    "local_seasonal_baseline",
    "regime_compatible_models",
    "regularize_series_grid",
    "resolve_model_variant",
    "select_models_for_series",
    "should_stamp_variant_diagnostics",
    "variant_diagnostics_for",
]


def __getattr__(name: str) -> Any:
    """Resolve feature submodules lazily on first attribute access."""
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    mod_rel, attr = spec
    mod = importlib.import_module(mod_rel, __name__)
    return getattr(mod, attr)
