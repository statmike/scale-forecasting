"""Pure ensemble model selection, weighted/learned stacking, OOF blending, and calibration."""

from __future__ import annotations

from .blend import OOF_BLEND_COLS as _OOF_BLEND_COLS
from .blend import blend_oof_strategy as _blend_oof_strategy
from .blend import carried as _carried
from .blend import combine_oof, inner_fold_mask
from .blend import filtered_unweighted_oof_blend as _filtered_unweighted_oof_blend
from .blend import fold_key as _fold_key
from .blend import group_row_indices as _group_row_indices
from .blend import horizon_specialist_oof_blend as _horizon_specialist_oof_blend
from .blend import inverse_error_blend as _inverse_error_blend
from .blend import series_oof_wape as _series_oof_wape
from .blend import weighted_blend as _weighted_blend
from .calibration import (
    calibrate_ensemble_predictions,
    ensemble_oof_bounds,
    ensemble_oof_bounds_from_arrays,
)
from .calibration import pub_ensemble_oof_bounds_from_arrays as _ensemble_oof_bounds_from_arrays
from .selection import BASELINE_MODELS as _BASELINE_MODELS
from .selection import EMPTY_X as _EMPTY_X
from .selection import EMPTY_Y as _EMPTY_Y
from .selection import ML_MODELS as _ML_MODELS
from .selection import RIDGE_ALPHA as _RIDGE_ALPHA
from .selection import STATISTICAL_MODELS as _STATISTICAL_MODELS
from .selection import (
    filter_variants_for_ensemble,
    inverse_error_weights,
    mean_combine,
    median_combine,
    smooth_oof_losses_by_similarity,
)
from .selection import model_simplicity_rank as _model_simplicity_rank
from .selection import resolve_ensemble_similarity_matrix as _resolve_ensemble_similarity_matrix
from .selection import select_or_weight_models as _select_or_weight_models
from .stacking import PRED_OUT_COLS as _PRED_OUT_COLS
from .stacking import calc_blend as _calc_blend
from .stacking import combine_calculated, fit_learned
from .stacking import fit_nnls as _fit_nnls
from .stacking import fit_ridge as _fit_ridge
from .stacking import fit_xgb as _fit_xgb
from .stacking import horizon_specialist_weight_matrix as _horizon_specialist_weight_matrix
from .stacking import inverse_error_run_weights as _inverse_error_run_weights
from .stacking import inverse_error_weight_matrix as _inverse_error_weight_matrix
from .stacking import pivot_oof as _pivot_oof
from .stacking import pruned_models as _pruned_models

build_ensembles = combine_oof
__all__ = [
    "_BASELINE_MODELS",
    "_EMPTY_X",
    "_EMPTY_Y",
    "_ML_MODELS",
    "_OOF_BLEND_COLS",
    "_PRED_OUT_COLS",
    "_RIDGE_ALPHA",
    "_STATISTICAL_MODELS",
    "_blend_oof_strategy",
    "_calc_blend",
    "_carried",
    "_ensemble_oof_bounds_from_arrays",
    "_filtered_unweighted_oof_blend",
    "_fit_nnls",
    "_fit_ridge",
    "_fit_xgb",
    "_fold_key",
    "_group_row_indices",
    "_horizon_specialist_oof_blend",
    "_horizon_specialist_weight_matrix",
    "_inverse_error_blend",
    "_inverse_error_run_weights",
    "_inverse_error_weight_matrix",
    "_model_simplicity_rank",
    "_pivot_oof",
    "_pruned_models",
    "_resolve_ensemble_similarity_matrix",
    "_select_or_weight_models",
    "_series_oof_wape",
    "_weighted_blend",
    "build_ensembles",
    "calibrate_ensemble_predictions",
    "combine_calculated",
    "combine_oof",
    "ensemble_oof_bounds",
    "ensemble_oof_bounds_from_arrays",
    "filter_variants_for_ensemble",
    "fit_learned",
    "inner_fold_mask",
    "inverse_error_weights",
    "mean_combine",
    "median_combine",
    "smooth_oof_losses_by_similarity",
]
