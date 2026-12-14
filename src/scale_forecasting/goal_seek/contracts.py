"""Goal-seek constants, column schemas, and GoalSeekResult dataclass."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import pandas as pd

from ..errors import get_logger
from ..reconciliation import (
    HierarchySpec,
)

_log = get_logger(__name__)


_Z_80: Final[float] = 1.2815515655446004
_VAR_FLOOR: Final[float] = 1e-8
_FEAS_TOL: Final[float] = 1e-6

GOAL_SEEK_COLUMNS: Final[tuple[str, ...]] = (
    "ts_id",
    "model_type",
    "ds",
    "forecast_date",
    "horizon_step",
    "baseline_yhat",
    "allocated_yhat",
    "yhat",
    "yhat_lower",
    "yhat_upper",
    "delta_yhat",
    "delta_units",
    "delta_pct",
    "lower_bound",
    "upper_bound",
    "is_locked",
    "allocation_weight",
    "constraint_status",
)


@dataclass(frozen=True)
class GoalSeekResult:
    """Container for constrained top-down target allocation results and diagnostics."""

    allocations: pd.DataFrame
    summary: pd.DataFrame
    target_node: str
    target_total: float
    baseline_total: float
    allocated_total: float
    coherence_max_abs_error: float
    active_bound_count: int = 0
    locked_count: int = 0
    hierarchy_spec: HierarchySpec | None = None

    @property
    def max_coherence_error(self) -> float:
        """Alias for ``coherence_max_abs_error``."""
        return float(self.coherence_max_abs_error)

    @property
    def dataframe(self) -> pd.DataFrame:
        """Alias for ``allocations`` DataFrame."""
        return self.allocations

    @property
    def max_target_discrepancy(self) -> float:
        """Absolute discrepancy between ``allocated_total`` and ``target_total``."""
        return abs(float(self.allocated_total) - float(self.target_total))

    @property
    def max_coherence_discrepancy(self) -> float:
        """Alias for ``coherence_max_abs_error``."""
        return float(self.coherence_max_abs_error)


Z_80 = _Z_80
VAR_FLOOR = _VAR_FLOOR
FEAS_TOL = _FEAS_TOL
