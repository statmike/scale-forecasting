"""Compositional and market-share simplex transforms (``clr``, ``ilr``) and panel closure.

Thin backward-compatible facade re-exporting pure simplex math from
``simplex.transforms``, DataFrame closure from ``simplex.closure``, and panel
execution from ``simplex.panel``.
"""

from __future__ import annotations

from .closure import enforce_simplex_closure, verify_simplex, verify_simplex_coherence
from .panel import close_simplex_cells, forecast_simplex_panel, has_simplex_models
from .transforms import (
    DEFAULT_SIMPLEX_EPS,
    DEFAULT_ZERO_DELTA,
    SIMPLEX_TRANSFORMS,
    SIMPLICIAL_TRANSFORMS,
    SimplexSpec,
    apply_helmert_forward,
    apply_helmert_inverse,
    apply_series_simplex_transform,
    clr_inverse,
    clr_transform,
    detect_simplex_sum,
    helmert_contrast_matrix,
    ilr_inverse,
    ilr_transform,
    invert_series_simplex_transform,
    multiplicative_replacement,
)

# Backward-compatible aliases.
clr_forward = clr_transform
ilr_forward = ilr_transform
close_simplex_forecasts = enforce_simplex_closure
verify_simplex_closure = verify_simplex_coherence
replace_compositional_zeros = multiplicative_replacement
multiplicative_zero_replacement = multiplicative_replacement
inverse_clr_transform = clr_inverse
inverse_ilr_transform = ilr_inverse
apply_simplex_series_transform = apply_series_simplex_transform
inverse_simplex_series_transform = invert_series_simplex_transform
transform_simplex_series = apply_series_simplex_transform
inverse_transform_simplex_series = invert_series_simplex_transform
helmert_sub_matrix = helmert_contrast_matrix
should_close_simplex = has_simplex_models
close_simplex = enforce_simplex_closure
close_simplex_predictions = enforce_simplex_closure

__all__ = [
    "DEFAULT_SIMPLEX_EPS",
    "DEFAULT_ZERO_DELTA",
    "SIMPLEX_TRANSFORMS",
    "SIMPLICIAL_TRANSFORMS",
    "SimplexSpec",
    "apply_helmert_forward",
    "apply_helmert_inverse",
    "apply_series_simplex_transform",
    "apply_simplex_series_transform",
    "close_simplex",
    "close_simplex_cells",
    "close_simplex_forecasts",
    "close_simplex_predictions",
    "clr_forward",
    "clr_inverse",
    "clr_transform",
    "detect_simplex_sum",
    "enforce_simplex_closure",
    "forecast_simplex_panel",
    "has_simplex_models",
    "helmert_contrast_matrix",
    "helmert_sub_matrix",
    "ilr_forward",
    "ilr_inverse",
    "ilr_transform",
    "inverse_clr_transform",
    "inverse_ilr_transform",
    "inverse_simplex_series_transform",
    "inverse_transform_simplex_series",
    "invert_series_simplex_transform",
    "multiplicative_replacement",
    "multiplicative_zero_replacement",
    "replace_compositional_zeros",
    "should_close_simplex",
    "transform_simplex_series",
    "verify_simplex",
    "verify_simplex_closure",
    "verify_simplex_coherence",
]
