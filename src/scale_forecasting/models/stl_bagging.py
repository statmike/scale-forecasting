"""STL decomposition + bagged base forecasts.

One model, one file. Runtime python, statistical family. STL splits the
series into trend + seasonal + remainder; the deseasonalized series is forecast with a
simple ARIMA and the seasonal component is projected forward periodically. Prediction
intervals come from **bagging**: block-bootstrap the STL remainder to build an ensemble of
forecast paths, then read empirical quantiles off the ensemble (so intervals are native).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import ModelError
from ..seasonality import seasonal_period
from ..transforms import invert_transform
from .base_model import DEFAULT_QUANTILES, BaseModel, register

if TYPE_CHECKING:
    import optuna

_N_BAG = 40  # bootstrap replicates for the predictive distribution


class StlBagging(BaseModel):
    """STL decomposition with a bagged remainder for native intervals."""

    name = "stl_bagging"
    runtime = "python"
    family = "statistical"
    supports_exog = False
    supports_native_intervals = True
    # Extrapolate only. The STL decomposition is a property of the fitted sample and the bagged
    # remainder is drawn from that sample's residuals; neither can take in a new observation without
    # being recomputed, which is a refit by any honest reading.
    supports_extrapolate = True
    package = "statsmodels"
    package_url = "https://www.statsmodels.org/"

    def fit(self, y: pd.Series, X: pd.DataFrame | None = None) -> None:
        # Lazy import: keep the model stack off the module top (lean launch point).
        from statsmodels.tsa.arima.model import ARIMA
        from statsmodels.tsa.seasonal import STL

        period = seasonal_period(self.ctx.freq)
        if len(y) < 2 * period:
            raise ModelError(f"stl_bagging requires at least {2 * period} observations")
        self._period = period
        self._last_date = y.index[-1]

        # HPO knobs (search_space): STL robustness + the deseasonalized ARIMA (p, q); the
        # differencing order d is held at 1. Defaults reproduce robust STL + ARIMA(1, 1, 1).
        robust = bool(self.params.get("stl_robust", True))
        p = int(self.params.get("arima_p", 1))
        q = int(self.params.get("arima_q", 1))
        stl = STL(y.astype(float), period=period, robust=robust).fit()
        self._seasonal = np.asarray(stl.seasonal, dtype=float)
        self._resid = np.asarray(stl.resid, dtype=float)
        deseasonalized = y.astype(float).to_numpy() - self._seasonal
        # Forecast the (trend + remainder) deseasonalized series with a light ARIMA.
        self._arima = ARIMA(deseasonalized, order=(p, 1, q)).fit()

    def predict(
        self,
        horizon: int,
        X: pd.DataFrame | None = None,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    ) -> pd.DataFrame:
        # Both halves are projected across the skipped span and then tailed, so the seasonal tiling
        # keeps its phase against the fit rather than restarting at the advanced origin.
        steps = self._forecast_steps(horizon)
        base = np.asarray(self._arima.forecast(steps), dtype=float)
        # Project the seasonal component forward by repeating the last full period.
        last_season = self._seasonal[-self._period :]
        seasonal_future = np.resize(last_season, steps)
        center = (base + seasonal_future)[-horizon:]

        # Bagging: add moving-block bootstrapped remainder draws preserving autocorrelation.
        rng = np.random.default_rng(self.ctx.seed)
        clean_resid = self._resid[np.isfinite(self._resid)]
        paths = np.empty((_N_BAG, horizon), dtype=float)
        n_res = len(clean_resid)
        if n_res == 0:
            paths[:] = center
        else:
            block_len = min(n_res, max(2, min(self._period, round(math.sqrt(n_res)))))
            n_blocks = math.ceil(horizon / block_len)
            max_start = n_res - block_len
            for b in range(_N_BAG):
                if max_start <= 0:
                    starts = rng.integers(0, n_res, size=horizon)
                    draw = clean_resid[starts]
                else:
                    starts = rng.integers(0, max_start + 1, size=n_blocks)
                    blocks = [clean_resid[s : s + block_len] for s in starts]
                    draw = np.concatenate(blocks)[:horizon]
                paths[b] = center + draw

        # Empirical quantiles off the bagged ensemble — monotonic in q, so bounds stay
        # ordered by construction.
        t, lam = self.ctx.transform, self.ctx.transform_lambda
        qmap = {q: invert_transform(np.quantile(paths, q, axis=0), t, lam) for q in quantiles}
        ds = self._forecast_index(horizon)
        # `center` is the raw path: the bootstrap draws are added *on top* of it, so this model's
        # 0.5 quantile is `center + median(draw)` and is shifted like a residual-interval model's,
        # even though it declares a native band. That is exactly the asymmetry `yhat_raw` exists
        # to expose — the declared capability and the actual point forecast were not the same fact.
        return self._assemble_frame(ds, qmap, raw=invert_transform(center, t, lam))

    @classmethod
    def search_space(cls, trial: optuna.Trial) -> dict[str, Any]:
        return {
            "stl_robust": trial.suggest_categorical("stl_robust", [True, False]),
            "arima_p": trial.suggest_int("arima_p", 0, 2),
            "arima_q": trial.suggest_int("arima_q", 0, 2),
        }


register(StlBagging)
