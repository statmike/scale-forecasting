"""Walk-forward backtest execution engine (expanding, sliding, frozen, stale)."""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Callable, Sequence
from datetime import date
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..features import build_features
from ..metrics import METRIC_NAMES, compute_metrics, loss_of
from ..seasonality import seasonal_period
from ..transforms import invert_transform
from .geometry import (
    NOMINAL_MODE,
    OOF_COLUMNS,
    BacktestOutcome,
    FitTally,
    Fold,
    as_py_date,
    make_folds,
    resolve_geometry,
)

if TYPE_CHECKING:
    from ..config_schema import RunConfig
    from ..models.base_model import BaseModel

_log = logging.getLogger(__name__)


def _as_cutoff(cutoff: object) -> pd.Timestamp | None:
    """``cutoff`` as a ``Timestamp``, or ``None`` when it is missing (``None``, ``NaT``, ``NaN``).

    A cutoff arrives as whatever the frame that carried it held: a ``Timestamp`` or ``datetime64``
    from a Python engine's OOF rows, a ``date`` from a BigQuery ``DATE`` column, a string from a
    hand-built frame. Anything else is a caller bug, and saying so beats a parse that happens to
    work.
    """
    if cutoff is None or (isinstance(cutoff, float) and math.isnan(cutoff)):
        return None
    if isinstance(cutoff, (date, np.datetime64, str)):
        ts = pd.Timestamp(cutoff)
        return None if pd.isna(ts) else ts
    raise TypeError(f"cutoff must be date-like or None, got {type(cutoff).__name__}")


def _cut(X: pd.DataFrame | None, start: int, end: int) -> pd.DataFrame | None:
    """``X[start:end]``, tolerating the no-exog case so callers need no branch of their own."""
    return None if X is None else X.iloc[start:end]


def _cut_forecast(
    X: pd.DataFrame | None,
    start: int,
    end: int,
    y: pd.Series | None = None,
    cfg: RunConfig | None = None,
) -> pd.DataFrame | None:
    """Slice ``X[start:end]`` for forecast validation without leaking ``past_covariates``.

    When all declared covariates are known in advance (`exog` / `future_covariates`), the raw slice
    ``X[start:end]`` is exact. When ``past_covariates`` are configured, values after the forecast
    origin ``start`` have not been observed yet; building the span via `build_future_features`
    anchored at ``start`` preserves true future values for `future_covariates` / `exog` / calendar
    terms while restricting `past_covariates` (and their lags) to history up to ``start``.
    """
    if X is None:
        return None
    X_out = X.copy() if "is_outlier" in X.columns else X
    if "is_outlier" in X_out.columns:
        X_out.loc[X_out.index[start:end], "is_outlier"] = 0.0
    if cfg is None or y is None or not cfg.features.past_covariates:
        return X_out.iloc[start:end]
    from ..features import build_future_features

    span = end - start
    if span <= 0:
        return X_out.iloc[start:end]
    return build_future_features(
        y.iloc[:start],
        X_out.iloc[:start],
        cfg,
        horizon=span,
        future_covariates_df=X_out.iloc[start:end],
    )


def _forecast_validation(
    est: BaseModel,
    X: pd.DataFrame | None,
    fold: Fold,
    gap: int,
    y: pd.Series | None = None,
    cfg: RunConfig | None = None,
) -> pd.DataFrame:
    """One model, already fitted to ``fold.train_end``, forecasting this fold's validation window.

    Every caller wants the same thing and the embargo is the only reason it takes a function. A
    model's forecast origin is wherever its history stopped, so with ``gap > 0`` the first ``gap``
    steps it produces cover the embargo — dates that are neither trained on nor scored. Asking for
    ``gap + val_size`` steps and discarding that prefix is what makes the returned frame line up
    with the validation window positionally, which is the alignment every consumer here assumes.

    Discarding rather than never asking: a forecast is a recursion for most of these models, so the
    embargo steps have to be produced to get past them. The cost is ``gap`` extra steps of a
    forecast, and at the default ``gap`` of 0 there is no slice at all.
    """
    frame = est.predict(gap + fold.val_size, _cut_forecast(X, fold.train_end, fold.val_end, y, cfg))
    return frame.iloc[gap:] if gap else frame


def _apply_fold_lambda(est: BaseModel, fold_lam: float | None) -> None:
    """Update a fold model's ``ModelContext.transform_lambda`` when Box-Cox is fit per fold."""
    from ..models.base_model import ModelContext

    ctx = getattr(est, "ctx", None)
    if isinstance(ctx, ModelContext) and ctx.transform_lambda != fold_lam:
        est.ctx = dataclasses.replace(ctx, transform_lambda=fold_lam)


def _needs_fold_hygiene(cfg: RunConfig | None) -> bool:
    """Return True when any target transform, feature, or grid fill must be fit per fold."""
    if cfg is None:
        return False
    return bool(
        cfg.features.censored_col
        or cfg.features.outlier_policy != "none"
        or cfg.features.transform == "boxcox"
        or cfg.features.level_shift
        or cfg.data.grid_policy != "strict"
    )


def _fold_hygiene_inputs(
    y: pd.Series,
    X: pd.DataFrame | None,
    fold: Fold,
    series: pd.DataFrame | None = None,
    cfg: RunConfig | None = None,
    lam: float | None = None,
    *,
    fixed_lam: float | None = None,
    use_fixed_lam: bool = False,
) -> tuple[pd.Series, pd.DataFrame | None, float | None, np.ndarray | None]:
    """Build fold-safe ``(y_fold, X_fold, fold_lam, y_train_orig)`` on ``train_start:train_end``.

    Fits ``grid_policy`` target filling, stockout/outlier hygiene, Box-Cox ``lambda``, and
    ``level_shift_step`` strictly on ``fold.train_start : fold.train_end`` so future validation
    observations can never leak into earlier folds (P0-43).
    """
    if series is None or cfg is None or not _needs_fold_hygiene(cfg):
        return y, X, (fixed_lam if use_fixed_lam else lam), None

    from ..features.feature_engineering import level_shift_step
    from ..features.target_hygiene import clean_training_target, fill_target_series
    from ..transforms import apply_transform, fit_transform_lambda

    sub_train = series.iloc[fold.train_start : fold.train_end]
    raw_train = pd.Series(
        pd.to_numeric(sub_train[cfg.data.target_col], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .to_numpy(dtype=float),
        index=y.index[fold.train_start : fold.train_end],
        name=cfg.data.target_col,
    )
    filled_train = fill_target_series(raw_train, cfg.data.grid_policy)
    cleaned_train, out_flag = clean_training_target(filled_train, sub_train, cfg)
    if use_fixed_lam:
        fold_lam = fixed_lam
    elif cfg.features.transform == "boxcox":
        fold_lam = fit_transform_lambda(
            cleaned_train,
            cfg.features.transform,
            simplex_sum=cfg.features.simplex_sum,
        )
    else:
        fold_lam = lam

    y_train_trans = apply_transform(cleaned_train, cfg.features.transform, fold_lam)
    y_fold = y.copy()
    y_fold.iloc[fold.train_start : fold.train_end] = y_train_trans

    X_fold = X
    needs_outlier = X is not None and "is_outlier" in X.columns
    needs_level_shift = X is not None and cfg.features.level_shift and "level_shift" in X.columns
    if X is not None and (needs_outlier or needs_level_shift):
        X_fold = X.copy()
        if needs_outlier:
            X_fold["is_outlier"] = 0.0
            if out_flag is not None:
                X_fold.loc[X_fold.index[fold.train_start : fold.train_end], "is_outlier"] = out_flag
        if needs_level_shift:
            step_train = level_shift_step(y_train_trans)
            X_fold.loc[X_fold.index[fold.train_start : fold.train_end], "level_shift"] = step_train
            carry_val = float(step_train[-1]) if len(step_train) else 0.0
            X_fold.loc[X_fold.index[fold.train_end : fold.val_end], "level_shift"] = carry_val
    return y_fold, X_fold, fold_lam, cleaned_train.to_numpy(dtype=float)


def _fit_one(
    est: BaseModel,
    y: pd.Series,
    X: pd.DataFrame | None,
    fold: Fold,
    tally: FitTally | None,
    series: pd.DataFrame | None = None,
    cfg: RunConfig | None = None,
    lam: float | None = None,
) -> tuple[BaseModel, pd.Series, pd.DataFrame | None, float | None]:
    """Fit ``est`` on ``fold``'s training window and count it (pure but for the fit itself)."""
    y_fold, X_fold, fold_lam, _ = _fold_hygiene_inputs(y, X, fold, series, cfg, lam)
    _apply_fold_lambda(est, fold_lam)
    window = y_fold.iloc[fold.train_start : fold.train_end]
    est.fit(window, _cut(X_fold, fold.train_start, fold.train_end))
    if tally is not None:
        tally.record(len(window))
    return est, y_fold, X_fold, fold_lam


def _fit_predict(
    model_factory: Callable[[], BaseModel],
    y: pd.Series,
    X: pd.DataFrame | None,
    fold: Fold,
    gap: int,
    tally: FitTally | None = None,
    cfg: RunConfig | None = None,
    series: pd.DataFrame | None = None,
    lam: float | None = None,
) -> pd.DataFrame:
    """A fresh model fit on this fold's training window and asked for its validation window."""
    est, y_fold, X_fold, _fold_lam = _fit_one(model_factory(), y, X, fold, tally, series, cfg, lam)
    return _forecast_validation(est, X_fold, fold, gap, y_fold, cfg)


def _predict_blind(
    model: BaseModel,
    X: pd.DataFrame | None,
    base: Fold,
    fold: Fold,
    gap: int,
    y: pd.Series | None = None,
    cfg: RunConfig | None = None,
) -> pd.DataFrame:
    """Push one already-fitted model's forecast origin out to ``fold`` and forecast from there.

    Nothing is refit and nothing is observed: the model is told only *how far the clock moved*, and
    any exogenous values covering the skipped span, which are inputs rather than outcomes.
    `BaseModel.advance_origin` sets an absolute offset, so the same instance can be reused across
    every fold in ascending order without the offsets compounding.
    """
    offset = fold.train_end - base.train_end
    if cfg is not None and y is not None and cfg.features.past_covariates and X is not None:
        full_span = _cut_forecast(X, base.train_end, fold.val_end, y, cfg)
        x_gap = full_span.iloc[:offset] if full_span is not None else None
        x_val = full_span.iloc[offset:] if full_span is not None else None
        model.advance_origin(offset, X_gap=x_gap)
        frame = model.predict(gap + fold.val_size, x_val)
        return frame.iloc[gap:] if gap else frame
    model.advance_origin(offset, X_gap=_cut(X, base.train_end, fold.train_end))
    return _forecast_validation(model, X, fold, gap, y, cfg)


def _walk_folds(
    folds: list[Fold],
    y: pd.Series,
    X: pd.DataFrame | None,
    model_factory: Callable[[], BaseModel],
    cfg: RunConfig,
    tally: FitTally | None = None,
    series: pd.DataFrame | None = None,
    lam: float | None = None,
) -> tuple[Sequence[tuple[pd.DataFrame, pd.DataFrame | None]], str]:
    """Produce each fold's forecast frames, and report how the model was carried between them.

    Returns ``(arms, refit_mode)``, where ``arms[i]`` is ``(primary, blind_or_None)`` for
    ``folds[i]`` and ``refit_mode`` is one of `BacktestOutcome`'s four values. ``tally``, when
    given, counts every fit this walk performs — which is a different number on each of the six
    branches below, and the reason `FitTally` exists.

    Freezing is anchored on ``folds[0]`` — the **oldest** surviving fold. Its training window is a
    prefix of every later fold's, so a model fit there has seen nothing any fold is scored on.
    Anchoring on the newest fold instead would be cheaper to write and would leak the future into
    every earlier score. The same anchor serves ``backtest.control_arm`` on the refit schemes, so a
    blind arm means one thing across all four schemes.

    A model that declares `supports_recondition` can still refuse a particular series at runtime —
    a state-space filter can fail to converge on the extension. That drops the whole cell to
    ``"unsupported"`` and refits the remaining folds, which slightly over-reports: the folds already
    walked really were re-conditioned. Erring that way is deliberate. "Some of this cell was frozen"
    is not a claim a leaderboard column can carry, and the honest summary of a cell that fell back
    partway is that it is not cleanly frozen.
    """
    scheme, gap = cfg.backtest.scheme, cfg.backtest.gap
    if scheme in ("expanding", "sliding"):
        primaries = [
            _fit_predict(model_factory, y, X, f, gap, tally, cfg, series, lam) for f in folds
        ]
        if not cfg.backtest.control_arm:
            return [(p, None) for p in primaries], "per_fold"
        # The control arm on a refit scheme: one extra fit for the whole cell, on the oldest fold's
        # window, then a forecast per fold from a model nobody ever refreshed. What it buys is the
        # counterfactual the frozen schemes get for free — how much of this cell's accuracy is the
        # refitting rather than the model. A model with no blind seam still gets its primary arm
        # and simply reports no gap; unlike the frozen schemes, the scheme itself is unaffected, so
        # ``refit_mode`` stays ``"per_fold"`` and is not downgraded to ``"unsupported"``.
        base = folds[0]
        control = model_factory()
        if not control.supports_extrapolate:
            return [(p, None) for p in primaries], "per_fold"
        control, y_base, X_base, _base_lam = _fit_one(control, y, X, base, tally, series, cfg, lam)
        control_blind = [_predict_blind(control, X_base, base, f, gap, y_base, cfg) for f in folds]
        return list(zip(primaries, control_blind, strict=True)), "per_fold"

    base = folds[0]
    blind = model_factory()
    if not blind.supports_extrapolate:
        # No blind seam at all, so neither frozen scheme can be honoured. Checked before the fit is
        # paid for. No model in this tree lands here — all sixteen opt in — but an out-of-tree model
        # inherits the ``False`` default, and it has to degrade to a refit rather than raise.
        return [
            (_fit_predict(model_factory, y, X, f, gap, tally, cfg, series, lam), None)
            for f in folds
        ], "unsupported"
    blind, y_base, X_base, _base_lam = _fit_one(blind, y, X, base, tally, series, cfg, lam)

    if scheme == "expanding_stale":
        # The primary arm *is* the blind arm here, so there is no second arm and ``yhat_stale``
        # stays NULL. That is the whole point of the scheme: one identical question, asked across
        # all registered models, with nothing varying between them but the model.
        return [
            (_predict_blind(blind, X_base, base, f, gap, y_base, cfg), None) for f in folds
        ], "extrapolate"

    if not blind.supports_recondition:
        # `expanding_frozen` on a model that cannot absorb an observation. It refits per fold and
        # says so — but the blind arm is already fitted and costs only a forecast, so the control
        # arm still runs and the staleness diagnostic is still available for this model.
        return [
            (
                _fit_predict(model_factory, y, X, f, gap, tally, cfg, series, lam),
                _predict_blind(blind, X_base, base, f, gap, y_base, cfg),
            )
            for f in folds
        ], "unsupported"

    # The frozen arm proper: a second fit on the same window, then walked forward on the real
    # observations between origins with its parameters held fixed.
    frozen, _y_f0, X_f0, frozen_lam = _fit_one(model_factory(), y, X, base, tally, series, cfg, lam)

    arms: list[tuple[pd.DataFrame, pd.DataFrame | None]] = []
    mode, cursor = "recondition", base.train_end
    for fold in folds:
        X_cur = X_f0
        y_cur = y_base
        if mode == "recondition" and fold.train_end > cursor:
            try:
                y_fold_clean, X_fold_clean, _fl, _ = _fold_hygiene_inputs(
                    y,
                    X,
                    fold,
                    series,
                    cfg,
                    lam,
                    fixed_lam=frozen_lam,
                    use_fixed_lam=True,
                )
                y_recond = y_fold_clean.iloc[cursor : fold.train_end]
                frozen.recondition(y_recond, _cut(X_fold_clean, cursor, fold.train_end))
                X_cur = X_fold_clean
                y_cur = y_fold_clean
                cursor = fold.train_end
            except Exception as exc:  # noqa: BLE001 - fall back cleanly, never fail the cell
                _log.debug("Frozen model recondition unsupported/failed; falling back: %s", exc)
                mode = "unsupported"
        primary = (
            _forecast_validation(frozen, X_cur, fold, gap, y_cur, cfg)
            if mode == "recondition"
            else _fit_predict(model_factory, y, X, fold, gap, tally, cfg, series, lam)
        )
        arms.append((primary, _predict_blind(blind, X_base, base, fold, gap, y_base, cfg)))
    return arms, mode


def _mean_loss(metric: str, panels: list[dict[str, float]]) -> float | None:
    """One arm's average loss across folds under ``metric``, or ``None`` if nothing is finite."""
    losses = [loss_of(metric, p[metric]) for p in panels if np.isfinite(p.get(metric, np.nan))]
    return float(np.mean(losses)) if losses else None


def _staleness_gap(
    primary: list[dict[str, float]], stale: list[dict[str, float]], cfg: RunConfig
) -> float | None:
    """What never refreshing cost, in the run's decision metric — see `BacktestOutcome`."""
    if not stale:
        return None
    metric = cfg.backtest.decision_metric
    kept, blind = _mean_loss(metric, primary), _mean_loss(metric, stale)
    return None if kept is None or blind is None else blind - kept


def backtest_cell(
    series: pd.DataFrame,
    model_factory: Callable[[], BaseModel],
    cfg: RunConfig,
    lam: float | None = None,
    tally: FitTally | None = None,
    owns_covariate_lags: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, float]], BacktestOutcome]:
    """Run CV for one series and model factory.

    Args:
        series: one ts_id's raw rows (date/target/exog columns).
        model_factory: returns a freshly-constructed model. Called once per fold on the refit
            schemes, so no fitted state leaks across folds; once or twice for the whole cell on the
            frozen schemes, where carrying the fit forward *is* the measurement.
        cfg: the run config (drives features, fold geometry and `backtest.scheme`).
        lam: the cell's fitted Box-Cox λ (None for stateless transforms), so the forward
            transform here matches the inverse the folds' models apply — one λ per cell.
        tally: a `FitTally` to count this cell's fold fits into, or None to count nothing. The
            caller owns it, because the final full-history fit that `worker.run_cell` performs
            afterwards belongs in the same total and does not happen here.
        owns_covariate_lags: the model's `lags_covariates_internally`, forwarded to
            `build_features` so the folds are scored on the same frame the final fit will see.

    Returns:
        ``(oof, fold_metrics, outcome)`` where ``oof`` is the canonical OOF frame (`OOF_COLUMNS`)
        concatenated across folds, ``fold_metrics`` is the per-fold metric panel (list, in
        fold order) for the **primary** arm, and ``outcome`` is the `BacktestOutcome` describing how
        the model was carried between origins. The registry later augments this frame with
        ``ts_id``/``model_type`` and renames ``ds``→``forecast_date`` before the ensembler consumes
        it (see ``ensembler._pivot_oof``) — this cell emits the bare form.

        The control arm is never scored into ``fold_metrics``: everything downstream — arm
        selection, calibration, the leaderboard — reads that panel, and a second set of numbers in
        it would be picked up as if it were a second model. It lives in ``oof["yhat_stale"]`` and is
        summarised once as ``outcome.staleness_gap``.
    """
    from ..features import fit_transform_lambda, regularize_series_grid
    from ..features.target_hygiene import fill_target_series

    raw_grid = regularize_series_grid(series, cfg, fill_target=False)
    reg_series = regularize_series_grid(series, cfg, fill_target=True)
    if cfg.data.date_col in reg_series.columns:
        raw_grid = (
            raw_grid.sort_values(cfg.data.date_col)
            .drop_duplicates(subset=[cfg.data.date_col], keep="last")
            .reset_index(drop=True)
        )
        reg_series = (
            reg_series.sort_values(cfg.data.date_col)
            .drop_duplicates(subset=[cfg.data.date_col], keep="last")
            .reset_index(drop=True)
        )
    if (
        lam is None
        and cfg.features.transform in ("clr", "ilr")
        and cfg.data.target_col in reg_series.columns
    ):
        lam = fit_transform_lambda(
            reg_series[cfg.data.target_col].astype(float),
            cfg.features.transform,
            simplex_sum=cfg.features.simplex_sum,
        )
    y, X = build_features(reg_series, cfg, lam, owns_covariate_lags)
    if len(y) < len(reg_series):
        head_dropped = len(reg_series) - len(y)
        reg_series = reg_series.iloc[head_dropped:].reset_index(drop=True)
        raw_grid = raw_grid.iloc[head_dropped:].reset_index(drop=True)
    raw_target_orig = (
        pd.to_numeric(reg_series[cfg.data.target_col], errors="coerce").to_numpy(dtype=float)
        if cfg.data.target_col in reg_series.columns and len(reg_series) == len(y)
        else invert_transform(y.to_numpy(), cfg.features.transform, lam)
    )
    unfilled_target_orig = (
        pd.to_numeric(raw_grid[cfg.data.target_col], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .to_numpy(dtype=float)
        if cfg.data.target_col in raw_grid.columns and len(raw_grid) == len(y)
        else raw_target_orig
    )
    cens_full: np.ndarray | None = None
    if (
        cfg.features.censored_col
        and cfg.features.censored_col in reg_series.columns
        and len(reg_series) == len(y)
    ):
        cens_full = (
            pd.to_numeric(reg_series[cfg.features.censored_col], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
            > 0.0
        )

    n = len(y)
    folds = make_folds(n, cfg)
    arms, refit_mode = (
        _walk_folds(folds, y, X, model_factory, cfg, tally, raw_grid, lam)
        if folds
        else ([], NOMINAL_MODE[cfg.backtest.scheme])
    )

    oof_parts: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, float]] = []
    stale_metrics: list[dict[str, float]] = []

    for fold, (pred, blind_pred) in zip(folds, arms, strict=True):
        y_val = y.iloc[fold.val_start : fold.val_end]

        # Align yhat to the true validation dates by position (folds are contiguous).
        # yhat is already in original units (predict inverts the transform), so
        # y_true / y_train are inverted here to score in the same units.
        # Both arms, always. `pred["yhat"]` is the model's own corrected point — for a
        # residual-band model that is `prediction + median(in-sample residual)` computed from *this
        # fold's* training window, so scoring it against this fold's validation slice is honest.
        # `yhat` is then whichever arm the run selected, and it is what `fold_metrics` scores.
        #
        # `mean` scores as `median` here on purpose: the mean shift is an out-of-fold statistic
        # (`calibration.StepCalibration.mean`) and a fold's model never computed one. Both arms
        # mean "corrected"; only the final forecast can tell them apart.
        yhat_raw = pred["yhat_raw"].to_numpy()[: fold.val_size]
        yhat_adjusted = pred["yhat"].to_numpy()[: fold.val_size]
        yhat = yhat_raw if cfg.output.point_forecast == "raw" else yhat_adjusted
        # Every model returns bounds — natively if it has them, from its residual quantiles if not
        # (`BaseModel.residual_intervals`), so these columns are never absent. They used to be
        # computed on every fold and then dropped on the floor: `coverage`, `pinball`,
        # `interval_score` and `interval_width` were four of the fifteen panel metrics and all four
        # were NaN for every Python cell in every run, while the BigQuery-native path scored them.
        # A leaderboard cannot compare the two engines on a metric only one of them fills.
        lower = pred["yhat_lower"].to_numpy()[: fold.val_size]
        upper = pred["yhat_upper"].to_numpy()[: fold.val_size]
        y_true = raw_target_orig[fold.val_start : fold.val_end].copy()
        y_train_slice = pd.Series(unfilled_target_orig[fold.train_start : fold.train_end])
        y_train_orig = fill_target_series(y_train_slice, cfg.data.grid_policy).to_numpy(dtype=float)
        val_dates = y_val.index
        # The control arm, selected by the same rule as the primary one so the two are comparable:
        # a gap between a raw forecast and a bias-corrected one would be measuring the correction.
        yhat_stale = (
            np.full(fold.val_size, np.nan)
            if blind_pred is None
            else (
                blind_pred["yhat_raw" if cfg.output.point_forecast == "raw" else "yhat"].to_numpy()[
                    : fold.val_size
                ]
            )
        )

        val_uncensored = np.ones(fold.val_size, dtype=bool)
        if cens_full is not None:
            vc = cens_full[fold.val_start : fold.val_end]
            if vc.any():
                val_uncensored = ~vc

        y_true_oof = np.where(val_uncensored, y_true, np.nan)

        fold_oof = pd.DataFrame(
            {
                "ds": pd.DatetimeIndex(val_dates).as_unit("ns"),
                "fold_id": fold.fold_id,
                "y_true": y_true_oof,
                "yhat": yhat,
                "yhat_raw": yhat_raw,
                "yhat_adjusted": yhat_adjusted,
                "yhat_lower": lower,
                "yhat_upper": upper,
                # The last training date — the origin the fold forecasts from, `ds <= cutoff`.
                # `fold_id` is an ordinal within one series' plan and the native path derives
                # its folds from a single global `MAX(ds)`, so on a ragged panel the same
                # `fold_id` is not the same window. The date is, which is why it is recorded
                # here rather than reconstructed by a reader who would have to know the
                # geometry to do it.
                "cutoff_date": y.index[fold.train_end - 1],
                # 1-based position within this fold's horizon, so "how fast does this model
                # decay?" is a GROUP BY instead of a re-run. Every fold answers h=1 and h=28
                # in the same rows; nothing else in the schema separates them.
                "horizon_step": range(1, fold.val_size + 1),
                "yhat_stale": yhat_stale,
            }
        )
        from ..calibration import apply_output_constraints, has_output_constraints

        if has_output_constraints(cfg.output):
            val_bounds = reg_series.iloc[fold.val_start : fold.val_end]
            fold_oof = apply_output_constraints(
                fold_oof,
                cfg.output,
                bounds_df=val_bounds,
                date_col=cfg.data.date_col,
            )
            yhat = fold_oof["yhat"].to_numpy(dtype=float)
            lower = fold_oof["yhat_lower"].to_numpy(dtype=float)
            upper = fold_oof["yhat_upper"].to_numpy(dtype=float)
            yhat_stale = fold_oof["yhat_stale"].to_numpy(dtype=float)

        oof_parts.append(fold_oof)
        if val_uncensored.any():
            fold_panel_metrics = compute_metrics(
                y_true[val_uncensored],
                yhat[val_uncensored],
                y_train=y_train_orig,
                lower=lower[val_uncensored],
                upper=upper[val_uncensored],
                seasonal_period=seasonal_period(cfg.data.freq),
            )
        else:
            fold_panel_metrics = {name: float("nan") for name in METRIC_NAMES}
        fold_metrics.append({**fold_panel_metrics, "fold_id": fold.fold_id})
        if blind_pred is not None:
            # Scored on the same dates, the same actuals and the same training window as the
            # primary arm, so the difference between the two panels is the staleness and nothing
            # else. Kept out of `fold_metrics` — see the note in this function's docstring.
            stale_frame = pd.DataFrame(
                {
                    "ds": pd.DatetimeIndex(val_dates).as_unit("ns"),
                    "yhat": yhat_stale,
                    "yhat_lower": blind_pred["yhat_lower"].to_numpy()[: fold.val_size],
                    "yhat_upper": blind_pred["yhat_upper"].to_numpy()[: fold.val_size],
                }
            )
            if has_output_constraints(cfg.output):
                val_bounds = reg_series.iloc[fold.val_start : fold.val_end]
                stale_frame = apply_output_constraints(
                    stale_frame,
                    cfg.output,
                    bounds_df=val_bounds,
                    date_col=cfg.data.date_col,
                )
            stale_yhat = stale_frame["yhat"].to_numpy(dtype=float)
            stale_lower = stale_frame["yhat_lower"].to_numpy(dtype=float)
            stale_upper = stale_frame["yhat_upper"].to_numpy(dtype=float)
            if val_uncensored.any():
                stale_metrics.append(
                    compute_metrics(
                        y_true[val_uncensored],
                        stale_yhat[val_uncensored],
                        y_train=y_train_orig,
                        # Its own bounds, not the primary arm's — an interval that widens as the
                        # model goes stale is part of what the control arm has to say, and
                        # borrowing the fresh arm's band would score `coverage` against the wrong
                        # interval.
                        lower=stale_lower[val_uncensored],
                        upper=stale_upper[val_uncensored],
                        seasonal_period=seasonal_period(cfg.data.freq),
                    )
                )
            else:
                stale_metrics.append({name: float("nan") for name in METRIC_NAMES})

    oof = (
        pd.concat(oof_parts, ignore_index=True)
        if oof_parts
        else pd.DataFrame(columns=list(OOF_COLUMNS))
    )
    # The geometry that was *used*, recovered from the folds themselves rather than from the config
    # — under `overlap` or `shrink_train` the two differ, and the whole reason to record this is the
    # case where they do. `resolve_geometry` is pure and already ran inside `make_folds`; calling it
    # again is cheaper than threading its result out through the fold list.
    geom = resolve_geometry(n, cfg)
    # Min/max rather than `folds[0]` / `folds[-1]`: survivors keep their fold_id from the full plan
    # and the oldest are the ones dropped, so ordering is an assumption this does not need to make.
    first_val = min((f.val_start for f in folds), default=None)
    last_val = max((f.val_end for f in folds), default=None)
    outcome = BacktestOutcome(
        refit_mode,
        _staleness_gap(fold_metrics, stale_metrics, cfg),
        achieved_step=geom.step if folds else None,
        achieved_min_train=geom.min_train if folds else None,
        first_val_date=as_py_date(y.index[first_val]) if first_val is not None else None,
        last_val_date=as_py_date(y.index[last_val - 1]) if last_val is not None else None,
    )
    return oof, fold_metrics, outcome
