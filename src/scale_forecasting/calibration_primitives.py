"""Zero-dependency calibration primitives shared by conformal calibration and ACI.

Extracted as a Layer-0 pure leaf so both ``calibration.py`` and ``aci.py`` can
import residual-windowing, empirical rank-corrected quantiles, and monotone
quantile rearrangement without forming an import cycle.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# Minimum residuals behind one horizon step before trusting a per-step quantile.
MIN_RESIDUALS_PER_STEP = 12

# Minimum total OOF residuals before attempting out-of-fold calibration.
MIN_RESIDUALS_TOTAL = 8


@dataclass(frozen=True)
class StepCalibration:
    """Residual statistics for one horizon step (or pooled across all steps)."""

    quantiles: dict[float, float]
    mean: float
    n: int


@dataclass(frozen=True)
class Calibration:
    """Out-of-fold residual summary for one cell, organized by horizon step.

    ``by_step`` is empty when no step cleared ``MIN_RESIDUALS_PER_STEP`` on its
    own; ``pooled`` is always populated and acts as the fallback for missing
    steps. ``source`` records which estimator produced the calibration.
    """

    by_step: dict[int, StepCalibration]
    pooled: StepCalibration
    source: str

    def for_step(self, step: int) -> StepCalibration:
        """Return per-step statistics if estimable, else the pooled fallback."""
        return self.by_step.get(step, self.pooled)


def empirical_quantile(sorted_residuals: np.ndarray, q: float) -> float:
    """Compute a finite-sample rank-corrected empirical quantile.

    Uses the ``ceil((n + 1) * q)``-th order statistic for upper quantiles and
    the ``floor((n + 1) * q)``-th for lower quantiles, leaving the median at
    the standard interpolated value so small-sample bands do not under-cover.
    """
    n = sorted_residuals.size
    if q == 0.5:
        return float(np.quantile(sorted_residuals, q))
    rank = math.ceil((n + 1) * q) if q > 0.5 else math.floor((n + 1) * q)
    return float(sorted_residuals[min(max(rank - 1, 0), n - 1)])


def window_residuals(
    by_step: dict[int, np.ndarray],
    step: int,
    steps: Sequence[int],
) -> np.ndarray:
    """Collect residuals for ``step``, widening symmetrically across neighbors.

    Returns an empty array if even the full horizon cannot reach
    ``MIN_RESIDUALS_PER_STEP``, signaling the caller to fall back to pooled.
    """
    radius = 0
    span = max(steps) - min(steps)
    while radius <= span:
        picked = [by_step[s] for s in steps if abs(s - step) <= radius and s in by_step]
        stacked = np.concatenate(picked) if picked else np.empty(0)
        if stacked.size >= MIN_RESIDUALS_PER_STEP:
            return stacked
        radius += 1
    return np.empty(0)


def rearrange_monotone_quantiles(q_map: dict[float, float]) -> dict[float, float]:
    """Apply Chernozhukov, Fernandez-Val & Galichon (2010) monotone rearrangement.

    Sorts finite quantile levels ``q_1 < ... < q_k`` and orders their values
    monotonically ``v_(1) <= ... <= v_(k)``, eliminating quantile crossings.
    """
    finite_pairs = sorted((float(q), float(v)) for q, v in q_map.items() if math.isfinite(float(v)))
    if not finite_pairs:
        return {}
    levels = [pair[0] for pair in finite_pairs]
    sorted_vals = np.sort(np.array([pair[1] for pair in finite_pairs], dtype=float))
    return {level: float(val) for level, val in zip(levels, sorted_vals, strict=True)}
