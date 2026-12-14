"""Prophet — additive trend/seasonality/holiday model.

One model, one file. Runtime python, statistical family. Prophet is an
optional dependency, imported lazily in ``fit`` so the model registers without it. It emits
its own uncertainty interval; we read the symmetric band once and place arbitrary requested
quantiles from it (same trick as ``theta``), so any quantile set is honored. That band is sampled
rather than computed, so the draw is seeded — see ``_UNCERTAINTY_SEED``. Exogenous
regressors are wired through ``add_regressor``; ``ctx.holidays`` feeds Prophet's holiday
frame when present.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import ModelError
from ..transforms import invert_transform
from .base_model import DEFAULT_QUANTILES, BaseModel, register

if TYPE_CHECKING:
    import optuna

_INTERVAL_WIDTH = 0.8  # ~10/90 band; sigma is backed out from it for arbitrary quantiles

# Prophet does not compute its interval in closed form. It draws `uncertainty_samples` (1000)
# posterior samples off numpy's *global* RNG and takes their quantiles, so two identical runs
# produce bounds that differ in the third decimal — and the metrics scored on those bounds differ
# with them. That is Monte Carlo noise in estimating a fixed quantity, not information, and a
# number written to the registry has to be reproducible from the config that produced it. So the
# draw is seeded, and the process-wide RNG state is put back exactly as it was found: seeding
# globally on a worker that fits thousands of cells would reach well past this model.
_UNCERTAINTY_SEED = 0
_PROPHET_RNG_LOCK = threading.Lock()


class ProphetModel(BaseModel):
    """Facebook Prophet forecaster."""

    name = "prophet"
    runtime = "python"
    family = "statistical"
    supports_exog = True
    supports_native_intervals = True
    # Extrapolate only. Prophet is a curve in time, so evaluating it further out is free and exact —
    # but there is no way to hand the fitted curve a new observation short of `Prophet.fit` again,
    # which is a refit. It therefore answers the staleness question and declines the frozen one.
    supports_extrapolate = True
    package = "prophet"
    package_url = "https://facebook.github.io/prophet/"
    optional_import = "prophet"
    optional_extra = "models-prophet"

    def fit(self, y: pd.Series, X: pd.DataFrame | None = None) -> None:
        try:
            from prophet import Prophet
        except ImportError as e:  # pragma: no cover - exercised only without the extra
            raise ModelError("prophet not installed; install the 'models' extra") from e
        if len(y) < 2:
            raise ModelError("prophet requires at least 2 observations")

        self._last_date = y.index[-1]
        self._exog_cols = list(X.columns) if X is not None else []

        holidays = self.ctx.holidays if self.ctx.holidays is not None else None
        supported_prophet_params = {
            "changepoint_prior_scale",
            "seasonality_prior_scale",
            "holidays_prior_scale",
            "seasonality_mode",
            "growth",
            "n_changepoints",
            "changepoint_range",
            "yearly_seasonality",
            "weekly_seasonality",
            "daily_seasonality",
        }
        prophet_kwargs = {
            k: v for k, v in self.params.items() if k in supported_prophet_params and v is not None
        }
        model = Prophet(interval_width=_INTERVAL_WIDTH, holidays=holidays, **prophet_kwargs)
        for col in self._exog_cols:
            model.add_regressor(col)

        train = pd.DataFrame({"ds": pd.DatetimeIndex(y.index), "y": y.astype(float).to_numpy()})
        for col in self._exog_cols:
            train[col] = X[col].to_numpy(dtype=float)  # type: ignore[index]
        self._model = model.fit(train)

    def predict(
        self,
        horizon: int,
        X: pd.DataFrame | None = None,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    ) -> pd.DataFrame:
        # No slicing needed: Prophet evaluates whatever dates it is handed, so an advanced origin is
        # just a later set of dates — nothing has to be rolled across the skipped span.
        ds = self._forecast_index(horizon)
        future = pd.DataFrame({"ds": ds})
        for col in self._exog_cols:
            if X is None or col not in X.columns:
                raise ModelError(f"prophet: exog column '{col}' missing at predict time")
            future[col] = X[col].to_numpy(dtype=float)[:horizon]

        from scipy.stats import norm  # lazy: keep scipy off the module top (lean launch point)

        local_rng = np.random.RandomState(_UNCERTAINTY_SEED)
        with _PROPHET_RNG_LOCK:
            rng_state = np.random.get_state()
            try:
                np.random.set_state(local_rng.get_state())
                fc = self._model.predict(future)
            finally:
                np.random.set_state(rng_state)

        mean = fc["yhat"].to_numpy(dtype=float)
        # Back out sigma from Prophet's symmetric interval, then place any quantile.
        z = norm.ppf(0.5 + _INTERVAL_WIDTH / 2.0)
        sigma_raw = (fc["yhat_upper"].to_numpy() - fc["yhat_lower"].to_numpy()) / (2.0 * z)
        sigma = np.where(np.isfinite(sigma_raw) & (sigma_raw >= 0.0), sigma_raw, 0.0)

        t, lam = self.ctx.transform, self.ctx.transform_lambda
        qmap = {q: invert_transform(mean + norm.ppf(q) * sigma, t, lam) for q in quantiles}
        return self._assemble_frame(ds, qmap, raw=invert_transform(mean, t, lam))

    @classmethod
    def search_space(cls, trial: optuna.Trial) -> dict[str, Any]:
        return {
            "changepoint_prior_scale": trial.suggest_float(
                "changepoint_prior_scale", 0.001, 0.5, log=True
            ),
            "seasonality_prior_scale": trial.suggest_float(
                "seasonality_prior_scale", 0.01, 10.0, log=True
            ),
        }


register(ProphetModel)
