"""Copula constants and CopulaRiskSummary dataclass."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from ..errors import get_logger

CopulaType = Literal["auto", "gaussian", "student_t", "iman_conover", "empirical"]


_log = get_logger(__name__)


COPULA_TYPES: tuple[str, ...] = (
    "auto",
    "gaussian",
    "student_t",
    "iman_conover",
    "empirical",
)
VALID_COPULA_TYPES: frozenset[str] = frozenset(COPULA_TYPES)

_Z_80 = 1.2815515655446004  # stats.norm.ppf(0.90)
_PROB_EPS = 1e-6


@dataclass(frozen=True)
class CopulaRiskSummary:
    """Summary container for joint copula trajectory sampling and tail-risk metrics.

    Attributes:
        trajectories_df: Tidy DataFrame of simulated joint trajectories across ``n_paths``.
        tail_risk_df: Per-series cumulative and rolling-window tail-risk DataFrame.
        copula_type_selected: Resolved copula family used for sampling.
        scores: Optional dictionary of multivariate trajectory evaluation scores
            (``crps``, ``energy_score``, ``variogram_score``).
    """

    trajectories_df: pd.DataFrame
    tail_risk_df: pd.DataFrame
    copula_type_selected: str
    scores: dict[str, float]


Z_80 = _Z_80
PROB_EPS = _PROB_EPS
