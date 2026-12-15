"""Cold-start NPI diffusion (Bass, Weibull, Arps), supersession, and k-NN donor transfer."""

from __future__ import annotations

from .contracts import MAX_TRAJECTORY_LEN as _MAX_TRAJECTORY_LEN
from .contracts import ColdStartArchetype as ColdStartArchetype
from .contracts import (
    ColdStartDonorCatalog,
    ColdStartDonorPool,
    ColdStartForecastResult,
    DonorProfile,
)
from .donor_pool import build_cold_start_donor_pool
from .donor_pool import build_fallback_levels as _build_fallback_levels
from .donor_pool import compute_donor_launch_similarity as _compute_donor_launch_similarity
from .donor_pool import evaluate_lodo_cv as _evaluate_lodo_cv
from .donor_pool import format_donor_group as _format_donor_group
from .donor_pool import match_donors_hierarchical as _match_donors_hierarchical
from .donor_pool import project_archetype_from_donors as _project_archetype_from_donors
from .parametric_curves import arps_cumulative_at as _arps_cumulative_at
from .parametric_curves import arps_cumulative_eur as _arps_cumulative_eur
from .parametric_curves import arps_rate_curve as _arps_rate_curve
from .parametric_curves import arps_unit_basis as _arps_unit_basis
from .parametric_curves import bass_rate_curve as _bass_rate_curve
from .parametric_curves import extract_seasonal_indices as _extract_seasonal_indices
from .parametric_curves import fit_arps_decline, fit_bass_diffusion, fit_weibull_lifecycle
from .parametric_curves import weibull_rate_curve as _weibull_rate_curve
from .supersession import apply_supersession_map
from .transfer import (
    cold_start_diagnostic_df,
    cold_start_report_df,
    cold_start_transfer_df,
    forecast_cold_start_series,
    plot_cold_start_transfer,
)

__all__ = [
    "_MAX_TRAJECTORY_LEN",
    "ColdStartDonorCatalog",
    "ColdStartDonorPool",
    "ColdStartForecastResult",
    "DonorProfile",
    "_arps_cumulative_at",
    "_arps_cumulative_eur",
    "_arps_rate_curve",
    "_arps_unit_basis",
    "_bass_rate_curve",
    "_build_fallback_levels",
    "_compute_donor_launch_similarity",
    "_evaluate_lodo_cv",
    "_extract_seasonal_indices",
    "_format_donor_group",
    "_match_donors_hierarchical",
    "_project_archetype_from_donors",
    "_weibull_rate_curve",
    "apply_supersession_map",
    "build_cold_start_donor_pool",
    "cold_start_diagnostic_df",
    "cold_start_report_df",
    "cold_start_transfer_df",
    "fit_arps_decline",
    "fit_bass_diffusion",
    "fit_weibull_lifecycle",
    "forecast_cold_start_series",
    "plot_cold_start_transfer",
]

build_cold_start_donor_catalog = build_cold_start_donor_pool
__all__ = [
    *__all__,
    "ColdStartArchetype",
    "ColdStartDonorCatalog",
    "build_cold_start_donor_catalog",
    "cold_start_diagnostic_df",
    "cold_start_report_df",
]
