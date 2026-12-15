"""Croston's method for intermittent demand (classic / SBA / TSB).

One model, one file. Runtime python, statistical family. No native intervals; uses the
residual-quantile helper. Croston decomposes a sparse (many-zero) series into demand
*sizes* and inter-arrival *intervals* and smooths each with a single exponential filter;
the flat forecast is ``size / interval``. Variants (``variant`` param, HPO-tunable):

* ``classic`` — Croston's original estimator.
* ``sba`` — Syntetos-Boylan Approximation: multiplies by ``(1 - alpha/2)`` to debias.
* ``tsb`` — Teunter-Syntetos-Babai: smooths demand *probability* instead of interval, so
  the forecast decays toward zero during long gaps (obsolescence-aware).

On a dense (non-intermittent) series every step has demand, so the estimator reduces to a
plain exponential smoother of the level.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import ModelError
from ..transforms import invert_transform
from .base_model import DEFAULT_QUANTILES, BaseModel, register

if TYPE_CHECKING:
    import optuna

_VARIANTS = ("classic", "sba", "tsb")


class Croston(BaseModel):
    """Intermittent-demand forecaster (Croston / SBA / TSB)."""

    name = "croston"
    runtime = "python"
    family = "statistical"
    supports_exog = False
    supports_native_intervals = False
    # `alpha` and `variant` are configuration, not estimates — nothing here is fit to the data, so
    # re-running the filter over a longer history conditions the level forward without re-estimating
    # anything. That is a genuine re-condition, not a refit wearing a different name.
    supports_recondition = True
    # The forecast is flat, so advancing the origin moves only the dates.
    supports_extrapolate = True

    def _estimate(self, vals: np.ndarray) -> tuple[float, np.ndarray]:
        """Return ``(level, in_sample_one_step)`` for the configured variant."""
        if self._variant == "tsb":
            return self._estimate_tsb(vals)
        alpha = self._alpha
        n = len(vals)
        fitted = np.zeros(n)
        # classic / sba: smooth demand size z and interval p, forecast z / p.
        correction = 1.0 - alpha / 2.0 if self._variant == "sba" else 1.0
        z: float | None = None
        p: float | None = None
        q = 1  # periods since the last non-zero demand
        for t in range(n):
            fitted[t] = (z / p) * correction if (z is not None and p) else 0.0
            d = vals[t]
            if d > 0:
                if z is None or p is None:
                    z, p = d, float(q)
                else:
                    z += alpha * (d - z)
                    p += alpha * (q - p)
                q = 1
            else:
                q += 1
        level = (z / p) * correction if (z is not None and p) else 0.0
        return level, fitted

    def _estimate_tsb(self, vals: np.ndarray) -> tuple[float, np.ndarray]:
        """Teunter-Syntetos-Babai: causally smooth demand probability ``p`` and size ``z``."""
        alpha = self._alpha
        n = len(vals)
        fitted = np.zeros(n)
        z: float | None = float(vals[0]) if vals[0] > 0 else None
        p = 1.0 if vals[0] > 0 else 0.0
        for t in range(n):
            fitted[t] = p * z if z is not None else 0.0
            d = vals[t]
            if d > 0:
                z = float(d) if z is None else (z + alpha * (d - z))
                p += alpha * (1.0 - p)
            else:
                p += alpha * (0.0 - p)
        level = p * z if z is not None else 0.0
        return level, fitted

    def fit(self, y: pd.Series, X: pd.DataFrame | None = None) -> None:
        vals = y.astype(float).to_numpy()
        if len(vals) < 1:
            raise ModelError("croston requires at least 1 observation")
        raw_alpha = self.params.get("alpha", 0.1)
        if isinstance(raw_alpha, bool):
            raise ModelError(f"croston alpha must be a float in (0, 1], got {raw_alpha!r}")
        self._alpha = float(raw_alpha)
        if not math.isfinite(self._alpha) or not (0.0 < self._alpha <= 1.0):
            raise ModelError(f"croston alpha must be in (0, 1], got {self._alpha!r}")
        self._variant = str(self.params.get("variant", "classic"))
        if self._variant not in _VARIANTS:
            raise ModelError(f"croston variant must be one of {_VARIANTS}, got '{self._variant}'")
        self._level, fitted = self._estimate(vals)
        # Kept so `recondition` can re-run the filter over fit history + the new observations. The
        # filter is sequential, so it needs the whole run from the start, not just the tail.
        self._history = vals
        self._last_date = y.index[-1]
        self._set_residuals(vals - fitted)

    def predict(
        self,
        horizon: int,
        X: pd.DataFrame | None = None,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    ) -> pd.DataFrame:
        mean = np.full(horizon, self._level)
        qmap_t = self.residual_intervals(mean, quantiles)
        t, lam = self.ctx.transform, self.ctx.transform_lambda
        qmap = {q: invert_transform(v, t, lam) for q, v in qmap_t.items()}
        ds = self._forecast_index(horizon)
        return self._assemble_frame(ds, qmap, raw=invert_transform(mean, t, lam))

    def recondition(self, y_new: pd.Series, X_new: pd.DataFrame | None = None) -> None:
        if len(y_new) == 0:
            return
        self._history = np.concatenate([self._history, y_new.astype(float).to_numpy()])
        self._level, fitted = self._estimate(self._history)
        self._last_date = y_new.index[-1]
        self._origin_offset = 0
        self._gap_exog = None
        self._set_residuals(self._history - fitted)

    @classmethod
    def search_space(cls, trial: optuna.Trial) -> dict[str, Any]:
        return {
            "alpha": trial.suggest_float("alpha", 0.01, 0.4),
            "variant": trial.suggest_categorical("variant", list(_VARIANTS)),
        }


register(Croston)
