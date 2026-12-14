"""LightGBM regressor on lag/calendar features.

One model, one file. Runtime python, ml family. LightGBM is an optional
dependency, imported lazily in ``fit`` so the model registers without it. Shares the
recursive multi-step forecasting + design matrix with XGBoost via ``_lag_forecaster``;
residual-quantile intervals.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import ModelError
from ..monotonicity import resolve_model_monotonic_vector
from ..transforms import invert_transform
from . import _lag_forecaster as lf
from .base_model import DEFAULT_QUANTILES, BaseModel, register

if TYPE_CHECKING:
    import optuna


class LightgbmModel(BaseModel):
    """Gradient-boosted trees (LightGBM) on lag + calendar features."""

    name = "lightgbm"
    runtime = "python"
    family = "ml"
    supports_exog = True
    supports_monotonic_constraints = True
    supports_native_intervals = False
    # Same seam as `xgboost`: the trees are the estimate, the lag buffer is not.
    supports_recondition = True
    supports_extrapolate = True
    package = "lightgbm"
    package_url = "https://lightgbm.readthedocs.io/"
    optional_import = "lightgbm"
    optional_extra = "models-trees"

    def fit(self, y: pd.Series, X: pd.DataFrame | None = None) -> None:
        try:
            from lightgbm import LGBMRegressor
        except ImportError as e:  # pragma: no cover - exercised only without the extra
            raise ModelError("lightgbm not installed; install the 'models' extra") from e
        lags = lf.resolve_lags(self.params)
        strategy = lf.resolve_strategy(self.params)
        if len(y) <= max(lags):
            raise ModelError(f"lightgbm requires more than {max(lags)} observations")

        design, y_aligned, self._features = lf.build_design(y, X, lags=lags)
        self._lags = lags
        self._strategy = strategy
        self._design_mean = design.to_numpy().mean(axis=0)
        self._baseline_score = float(y_aligned.mean())
        self._history = y.astype(float)
        self._last_date = y.index[-1]
        mono_vec = resolve_model_monotonic_vector(
            self._features,
            self.params,
            self.ctx.monotonic_constraints,
            recursive_lags_nonnegative=(strategy == "recursive"),
        )
        self._monotonic_vector = mono_vec
        has_mono = any(v != 0 for v in mono_vec)

        def _make_est() -> Any:
            extra_kw: dict[str, Any] = {}
            if has_mono:
                extra_kw["monotone_constraints"] = list(mono_vec)
            return LGBMRegressor(
                n_estimators=int(self.params.get("n_estimators", 300)),
                max_depth=int(self.params.get("max_depth", -1)),
                learning_rate=float(self.params.get("learning_rate", 0.05)),
                subsample=0.9,
                random_state=self.ctx.seed,
                n_jobs=1,
                verbose=-1,
                **extra_kw,
            )

        self._model = _make_est()
        self._model.fit(design.to_numpy(), y_aligned.to_numpy())
        fitted = self._model.predict(design.to_numpy())
        self._set_residuals(y_aligned.to_numpy() - np.asarray(fitted, dtype=float))
        self._direct_models: list[Any] | None = (
            lf.fit_direct_models(_make_est, self._model, y, X, self.ctx.horizon, lags=lags)
            if strategy == "direct"
            else None
        )

    def predict(
        self,
        horizon: int,
        X: pd.DataFrame | None = None,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    ) -> pd.DataFrame:
        # Rolled from the fit's last observation across any skipped span, then tailed — see the
        # note in `xgboost`; the three lag models share this recursion.
        lags = getattr(self, "_lags", lf.LAGS)
        full_index = self._future_index(self._last_date, self._forecast_steps(horizon))
        direct_models = getattr(self, "_direct_models", None)
        if getattr(self, "_strategy", "recursive") == "direct" and direct_models:
            mean = lf.direct_predict(
                direct_models,
                self._history,
                full_index,
                self._features,
                self._forecast_exog(X),
                lags=lags,
            )[-horizon:]
        else:
            mean = lf.recursive_predict(
                self._model,
                self._history,
                full_index,
                self._features,
                self._forecast_exog(X),
                lags=lags,
            )[-horizon:]
        ds = full_index[-horizon:]
        qmap_t = self.residual_intervals(mean, quantiles)
        t, lam = self.ctx.transform, self.ctx.transform_lambda
        qmap = {q: invert_transform(v, t, lam) for q, v in qmap_t.items()}
        return self._assemble_frame(ds, qmap, raw=invert_transform(mean, t, lam))

    def diagnostics(self) -> dict[str, Any]:
        attrs = lf.global_feature_attributions(self._model, self._features)
        return {"feature_attributions": attrs} if attrs else {}

    def explain(
        self, horizon: int, X: pd.DataFrame | None = None
    ) -> list[dict[str, Any] | None] | None:
        lags = getattr(self, "_lags", lf.LAGS)
        full_index = self._future_index(self._last_date, self._forecast_steps(horizon))
        direct_models = getattr(self, "_direct_models", None)
        if getattr(self, "_strategy", "recursive") == "direct" and direct_models:
            return lf.direct_explain(
                direct_models,
                self._history,
                full_index,
                self._features,
                self._forecast_exog(X),
                design_mean=self._design_mean,
                baseline_score=self._baseline_score,
                lags=lags,
            )[-horizon:]
        return lf.recursive_explain(
            self._model,
            self._history,
            full_index,
            self._features,
            self._forecast_exog(X),
            design_mean=self._design_mean,
            baseline_score=self._baseline_score,
            lags=lags,
        )[-horizon:]

    def recondition(self, y_new: pd.Series, X_new: pd.DataFrame | None = None) -> None:
        if len(y_new) == 0:
            return
        self._history = pd.concat([self._history, y_new.astype(float)])
        self._last_date = y_new.index[-1]
        self._origin_offset = 0
        self._gap_exog = None

    @classmethod
    def search_space(cls, trial: optuna.Trial) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        }


register(LightgbmModel)
