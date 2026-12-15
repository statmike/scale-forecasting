"""Double-ML promotional & price elasticity decomposition, halo/cannibalization, and "
"pull-forward."""

from __future__ import annotations

from .dgp import make_confounded_promo_dgp
from .dml import compute_promo_elasticity_decomposition
from .nuisance import MAJOR_HOLIDAY_TOKENS as _MAJOR_HOLIDAY_TOKENS
from .nuisance import PRICE_CANDIDATES as _PRICE_CANDIDATES
from .nuisance import PROMO_CANDIDATES as _PROMO_CANDIDATES
from .nuisance import PROMO_ELASTICITY_COLUMNS, detect_treatment_cols
from .nuisance import build_holiday_nuisance_controls as _build_holiday_nuisance_controls
from .nuisance import build_seasonal_nuisance_matrix as _build_seasonal_nuisance_matrix
from .nuisance import compute_adstock_vector as _compute_adstock_vector
from .nuisance import cross_fitted_residuals as _cross_fitted_residuals
from .nuisance import fit_ridge_nuisance as _fit_ridge_nuisance
from .nuisance import pub_detect_treatment_cols as _detect_treatment_cols
from .summary_plots import plot_promo_elasticity, summarize_promo_elasticity

__all__ = [
    "PROMO_ELASTICITY_COLUMNS",
    "_MAJOR_HOLIDAY_TOKENS",
    "_PRICE_CANDIDATES",
    "_PROMO_CANDIDATES",
    "_build_holiday_nuisance_controls",
    "_build_seasonal_nuisance_matrix",
    "_compute_adstock_vector",
    "_cross_fitted_residuals",
    "_detect_treatment_cols",
    "_fit_ridge_nuisance",
    "compute_promo_elasticity_decomposition",
    "detect_treatment_cols",
    "make_confounded_promo_dgp",
    "plot_promo_elasticity",
    "summarize_promo_elasticity",
]

promo_elasticity_df = compute_promo_elasticity_decomposition
compute_promo_elasticity = compute_promo_elasticity_decomposition
estimate_promo_elasticity = compute_promo_elasticity_decomposition
__all__ = [
    *__all__,
    "detect_treatment_cols",
    "promo_elasticity_df",
    "compute_promo_elasticity",
    "estimate_promo_elasticity",
]
