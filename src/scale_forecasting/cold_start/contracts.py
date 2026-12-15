"""DonorProfile, ColdStartDonorPool, and ColdStartForecastResult dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ..errors import get_logger

ColdStartArchetype = Literal[
    "analog_transfer", "bass_diffusion", "weibull_lifecycle", "arps_decline", "none"
]
EPS = 1e-9
DEFAULT_KAPPA = 5.0
MAX_TRAJECTORY_LEN = 120


if TYPE_CHECKING:
    pass

_log = get_logger(__name__)


_MAX_TRAJECTORY_LEN = 120


@dataclass(frozen=True)
class DonorProfile:
    """Extracted launch profile, seasonal indices, and error quantiles of one mature donor."""

    ts_id: str
    n_obs: int
    n_nonzero: int
    mean_level: float
    std_level: float
    cv: float
    zero_share: float
    slope: float
    seasonal_indices: np.ndarray
    normalized_trajectory: np.ndarray
    raw_launch_trajectory: np.ndarray
    static_features: dict[str, Any]
    residual_quantiles: dict[float, float]
    bass_params: dict[str, float] = field(default_factory=dict)
    weibull_params: dict[str, float] = field(default_factory=dict)
    arps_params: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ColdStartDonorPool:
    """Catalog of mature donor profiles, hierarchical attribute groups, and LODO-CV winners."""

    freq: str
    seasonal_period: int
    min_obs: int
    donors: tuple[DonorProfile, ...]
    pooled_residual_quantiles: dict[float, float]
    attribute_hierarchy: tuple[tuple[str, ...], ...] = ()
    group_archetypes: dict[str, str] = field(default_factory=dict)
    group_oof_lift_pct: dict[str, float] = field(default_factory=dict)
    group_kappa: dict[str, float] = field(default_factory=dict)

    @property
    def attribute_Hierarchy(self) -> tuple[tuple[str, ...], ...]:
        """Deprecated mixed-case alias for :attr:`attribute_hierarchy`."""
        return self.attribute_hierarchy


ColdStartDonorCatalog = ColdStartDonorPool


@dataclass(frozen=True)
class ColdStartForecastResult:
    """Result of cold-start NPI prior transfer and Empirical-Bayes blending for one series."""

    ts_id: str
    cold_start_flag: bool
    is_cold_start: bool
    n_obs: int
    n_nonzero: int
    donor_group: str
    matched_level: str
    selected_archetype: ColdStartArchetype
    method_used: ColdStartArchetype
    donor_ts_ids: tuple[str, ...]
    similarity_weights: tuple[float, ...]
    empirical_bayes_weight: float
    prior_scale: float
    scale_factor: float
    lifecycle_stage: str
    lifecycle_params: dict[str, float]
    pooled_q80_width: float
    oof_wape_lift_pct: float
    predictions: pd.DataFrame
    diagnostics: dict[str, Any]
    matching_mode_used: str = "attribute"
    donor_similarity_score: float = 0.0
    top_donor_ts_ids: tuple[str, ...] = ()


MAX_TRAJECTORY_LEN = _MAX_TRAJECTORY_LEN
