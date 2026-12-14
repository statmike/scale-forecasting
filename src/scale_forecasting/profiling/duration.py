"""Parametric 7-Runtime Wall-Clock & Cost Predictor — backward-compatible facade."""

from __future__ import annotations

from .duration_calibration import calibrate_duration_from_frames, calibrate_duration_from_registry
from .duration_predictor import predict_run_duration
from .duration_pricing import DurationCalibration, DurationEstimate, FamilyDurationBreakdown
from .duration_pricing import automl_budget_summary as _automl_budget_summary
from .duration_pricing import estimate_family_cost_and_basis as _estimate_family_cost_and_basis
from .duration_pricing import estimate_parallel_slots as _estimate_parallel_slots
from .duration_pricing import format_bytes as _format_bytes
from .duration_pricing import model_single_cell_seconds as _model_single_cell_seconds
from .duration_pricing import resolve_family_machine_and_gpu as _resolve_family_machine_and_gpu
from .duration_pricing import resolve_runtime_mode as _resolve_runtime_mode
from .duration_pricing import vm_hourly_usd as _vm_hourly_usd
from .duration_priors import BQ_ONDEMAND_USD_PER_TIB as _BQ_ONDEMAND_USD_PER_TIB
from .duration_priors import CPU_FAMILY_RATES as _CPU_FAMILY_RATES
from .duration_priors import DEFAULT_MODE_BY_RUNTIME as _DEFAULT_MODE_BY_RUNTIME
from .duration_priors import EMPIRICAL_MODEL_FIT_PRIORS, EMPIRICAL_PROVISIONING_PRIORS
from .duration_priors import GPU_CARD_USD_HR as _GPU_CARD_USD_HR
from .duration_priors import GPU_SPEEDUP_BY_TYPE as _GPU_SPEEDUP_BY_TYPE
from .duration_priors import REF_HORIZON as _REF_HORIZON
from .duration_priors import REF_N_OBS as _REF_N_OBS
from .duration_priors import RUNTIME_EXEC_OVERHEAD_S as _RUNTIME_EXEC_OVERHEAD_S
from .duration_priors import SERVICE_SURCHARGE as _SERVICE_SURCHARGE

__all__ = [
    "EMPIRICAL_MODEL_FIT_PRIORS",
    "EMPIRICAL_PROVISIONING_PRIORS",
    "_BQ_ONDEMAND_USD_PER_TIB",
    "_CPU_FAMILY_RATES",
    "_DEFAULT_MODE_BY_RUNTIME",
    "_GPU_CARD_USD_HR",
    "_GPU_SPEEDUP_BY_TYPE",
    "_REF_HORIZON",
    "_REF_N_OBS",
    "_RUNTIME_EXEC_OVERHEAD_S",
    "_SERVICE_SURCHARGE",
    "DurationCalibration",
    "DurationEstimate",
    "FamilyDurationBreakdown",
    "_automl_budget_summary",
    "_estimate_family_cost_and_basis",
    "_estimate_parallel_slots",
    "_format_bytes",
    "_model_single_cell_seconds",
    "_resolve_family_machine_and_gpu",
    "_resolve_runtime_mode",
    "_vm_hourly_usd",
    "calibrate_duration_from_frames",
    "calibrate_duration_from_registry",
    "predict_run_duration",
]
