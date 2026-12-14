"""Target value transforms (``none``, ``log1p``, ``boxcox``, ``clr``, ``ilr``).

Extracted as a Layer-1 pure leaf so every forecasting model under ``models/``
can invert target transforms without importing ``features.py``, immediately
untangling all 33 model modules from SCC #2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .errors import ConfigError
from .simplex.transforms import (
    apply_series_simplex_transform,
    detect_simplex_sum,
    invert_series_simplex_transform,
)


def fit_transform_lambda(
    y: pd.Series,
    transform: str,
    *,
    simplex_sum: float | None = None,
) -> float | None:
    """Fit the stateful transform parameter on ``y``.

    - ``boxcox``: MLE ``lambda`` via ``scipy.stats.boxcox_normmax`` (requires ``y > 0``).
    - ``clr`` / ``ilr``: resolved compositional ``simplex_sum`` (requires ``y >= 0``).
    - ``none`` / ``log1p``: ``None`` (stateless).
    """
    if transform in ("clr", "ilr"):
        arr = y.to_numpy(dtype=float)
        finite = arr[np.isfinite(arr)]
        if finite.size > 0 and float(np.min(finite)) < 0.0:
            raise ConfigError(f"{transform} transform requires non-negative y (got values < 0)")
        return detect_simplex_sum(arr, simplex_sum=simplex_sum)
    if transform != "boxcox":
        return None
    from scipy.stats import boxcox_normmax

    arr = y.to_numpy(dtype=float)
    if not np.all(arr > 0):
        raise ConfigError(
            "boxcox transform requires strictly positive y (got values <= 0); "
            "use 'log1p' for non-negative data with zeros"
        )
    return float(boxcox_normmax(arr, method="mle"))


def apply_transform(y: pd.Series, transform: str, lam: float | None = None) -> pd.Series:
    """Apply the configured target transform to ``y`` (forward direction)."""
    if transform == "none":
        return y
    if transform == "log1p":
        if (y < -1).any():
            raise ConfigError("log1p transform requires y >= -1 (got values < -1)")
        return pd.Series(np.log1p(y.to_numpy()), index=y.index, name=y.name)
    if transform == "boxcox":
        if lam is None:
            raise ConfigError("boxcox requires a fitted lambda (call fit_transform_lambda first)")
        from scipy.special import boxcox as boxcox_apply

        arr = y.to_numpy(dtype=float)
        if not np.all(arr > 0):
            raise ConfigError("boxcox transform requires strictly positive y (got values <= 0)")
        return pd.Series(boxcox_apply(arr, lam), index=y.index, name=y.name)
    if transform in ("clr", "ilr"):
        return apply_series_simplex_transform(y, transform, simplex_sum=lam)
    raise ConfigError(f"unknown transform '{transform}'")


def invert_transform(values: np.ndarray, transform: str, lam: float | None = None) -> np.ndarray:
    """Invert a transform on forecasts/bounds back into original units."""
    arr = np.asarray(values, dtype=float)
    if transform == "none":
        return arr
    if transform == "log1p":
        return np.expm1(arr)
    if transform == "boxcox":
        if lam is None:
            raise ConfigError("boxcox requires a fitted lambda (call fit_transform_lambda first)")
        from scipy.special import inv_boxcox

        return np.asarray(inv_boxcox(arr, lam), dtype=float)
    if transform in ("clr", "ilr"):
        return invert_series_simplex_transform(arr, transform, simplex_sum=lam)
    raise ConfigError(f"unknown transform '{transform}'")
