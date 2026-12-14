"""Series grid regularization, outlier cleaning, and stockout censoring imputation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..errors import ConfigError
from ..seasonality import seasonal_period

if TYPE_CHECKING:
    from ..config_schema import RunConfig


def _with_inferred_freq(index: pd.Index) -> pd.Index:
    """``index`` with its frequency set, when the dates are regular enough to carry one.

    A series that passed pre-flight is regular by contract, but ``set_index`` does not know that,
    and a ``DatetimeIndex`` without a ``freq`` makes every statsmodels model *re-derive* it at fit
    time — correctly, and with a ``ValueWarning`` whose text is the caller's site-packages path.
    Declaring what the index already is keeps the arithmetic identical (statsmodels used the same
    inferred value) and keeps a warning that is not about the user's data out of their notebook.

    Irregular dates, duplicates, or fewer than the three points inference needs leave the index as
    it was: statsmodels then falls back exactly as it does today, and the warning it raises there
    is a true statement about that series.
    """
    if not isinstance(index, pd.DatetimeIndex) or index.freq is not None or len(index) < 3:
        return index
    try:
        inferred = pd.infer_freq(index)
    except (TypeError, ValueError):
        return index
    if inferred is None:
        return index
    with_freq = pd.DatetimeIndex(index, freq=inferred)
    with_freq.name = index.name
    return with_freq


def fill_target_series(t_series: pd.Series, grid_policy: str) -> pd.Series:
    """Fill missing target values on a single contiguous slice per ``grid_policy`` (pure)."""
    clean = pd.to_numeric(t_series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if grid_policy in ("fill_zero", "zero_fill"):
        return clean.fillna(0.0)
    if grid_policy == "ffill":
        return clean.ffill().bfill().fillna(0.0)
    if grid_policy == "linear":
        return clean.interpolate(method="linear").ffill().bfill().fillna(0.0)
    return clean


def regularize_series_grid(
    series: pd.DataFrame,
    cfg: RunConfig,
    *,
    fill_target: bool = True,
) -> pd.DataFrame:
    """Regularize missing calendar timestamps (`grid_policy`) and trim pre-launch leading zeros
    (`trim_leading_zeros`) for one series (pure).

    When ``fill_target=False``, missing calendar dates are inserted and static/known-future
    columns are aligned without interpolating or back-filling the target across future fold
    boundaries; callers in CV then call :func:`fill_target_series` strictly inside each fold's
    training window.
    """
    d, f = cfg.data, cfg.features
    if d.grid_policy == "strict" and not d.trim_leading_zeros:
        return series
    if series.empty or d.date_col not in series.columns or d.target_col not in series.columns:
        return series

    frame = series.copy()
    frame[d.date_col] = pd.to_datetime(frame[d.date_col]).astype("datetime64[ns]")
    frame = frame.sort_values(d.date_col).drop_duplicates(subset=[d.date_col], keep="last")

    if d.grid_policy != "strict" and len(frame) >= 2:
        full_idx = pd.date_range(
            start=frame[d.date_col].iloc[0],
            end=frame[d.date_col].iloc[-1],
            freq=d.freq,
        ).as_unit("ns")
        indexed = frame.set_index(d.date_col).reindex(full_idx)
        indexed.index.name = d.date_col

        # Carry series identifier and static covariates across newly inserted calendar dates.
        for scol in [d.ts_id_col, *f.static_covariates]:
            if scol in indexed.columns:
                indexed[scol] = indexed[scol].ffill().bfill()

        # Fill target column according to grid_policy (coerce ±inf to NaN first).
        t_series = pd.to_numeric(indexed[d.target_col], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        indexed[d.target_col] = (
            fill_target_series(t_series, d.grid_policy) if fill_target else t_series
        )

        # Fill dynamic covariates and censored_col on inserted calendar rows.
        past_set = set(f.past_covariates)
        for ccol in f.dynamic_covariates:
            if ccol in indexed.columns:
                c_num = pd.to_numeric(indexed[ccol], errors="coerce")
                if not fill_target and ccol in past_set:
                    indexed[ccol] = c_num.ffill().fillna(0.0)
                else:
                    indexed[ccol] = c_num.ffill().bfill().fillna(0.0)
        if f.censored_col and f.censored_col in indexed.columns:
            indexed[f.censored_col] = pd.to_numeric(
                indexed[f.censored_col], errors="coerce"
            ).fillna(0.0)
        frame = indexed.reset_index()

    if d.trim_leading_zeros and len(frame) > 1:
        y_num = (
            pd.to_numeric(frame[d.target_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        )
        nonzero_idx = np.flatnonzero(np.abs(y_num) > 0.0)
        if nonzero_idx.size > 0 and int(nonzero_idx[0]) > 0:
            frame = frame.iloc[int(nonzero_idx[0]) :].reset_index(drop=True)

    return frame


def local_seasonal_baseline(arr: np.ndarray, period: int) -> np.ndarray:
    """Fast, fold-safe local trend + seasonal baseline for outlier and stockout imputation."""
    n = arr.size
    if n < 4:
        return np.full(n, float(np.nanmedian(arr)) if n else 0.0, dtype=float)
    win = max(5, min(n // 2, max(period, 7)))
    if win % 2 == 0:
        win += 1
    trend = (
        pd.Series(arr)
        .rolling(window=win, center=True, min_periods=1)
        .median()
        .to_numpy(dtype=float)
    )
    if period >= 2 and n >= 2 * period:
        detrended = arr - trend
        slots = np.arange(n) % period
        seas = np.zeros(n, dtype=float)
        for s in range(period):
            mask = slots == s
            vals = detrended[mask]
            finite = vals[np.isfinite(vals)]
            if finite.size:
                seas[mask] = float(np.median(finite))
        return trend + seas
    return trend


_local_seasonal_baseline = local_seasonal_baseline


def clean_training_target(
    raw_y: pd.Series,
    frame: pd.DataFrame,
    cfg: RunConfig,
) -> tuple[pd.Series, np.ndarray | None]:
    """Apply fold-safe censored demand recovery (`censored_col`) and outlier treatment
    (`outlier_policy`) strictly on the provided training window (pure).

    Returns ``(cleaned_y, outlier_flag_array_or_None)``.
    """
    d, f = cfg.data, cfg.features
    if not f.censored_col and f.outlier_policy == "none":
        return raw_y, None

    arr = raw_y.to_numpy(dtype=float).copy()
    n = arr.size
    period = seasonal_period(d.freq)

    # 1. Censored demand (stockout/outage) imputation strictly from uncensored training history.
    if f.censored_col:
        if f.censored_col not in frame.columns:
            raise ConfigError(
                f"censored_col '{f.censored_col}' not found in series; has {list(frame.columns)}"
            )
        cens_mask = (
            pd.to_numeric(frame[f.censored_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            > 0.0
        )
        if cens_mask.any() and (~cens_mask).any():
            uncensored_arr = arr.copy()
            uncensored_arr[cens_mask] = np.nan
            # Interpolate uncensored series + seasonal slot medians from uncensored observations.
            interp_uncens = (
                pd.Series(uncensored_arr)
                .interpolate(method="linear")
                .ffill()
                .bfill()
                .to_numpy(dtype=float)
            )
            base_uncens = _local_seasonal_baseline(interp_uncens, period)
            # Censoring (stockout) caps observed sales below true demand, so true >= observed.
            arr[cens_mask] = np.maximum(arr[cens_mask], base_uncens[cens_mask])

    # 2. Fold-safe outlier despiking or flagging.
    outlier_flag: np.ndarray | None = None
    non_finite_mask = ~np.isfinite(arr)
    if non_finite_mask.any() and f.outlier_policy != "none":
        arr = (
            pd.Series(np.where(non_finite_mask, np.nan, arr))
            .interpolate(method="linear")
            .ffill()
            .bfill()
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
    if f.outlier_policy != "none" and n >= 6:
        baseline = _local_seasonal_baseline(arr, period)
        resid = arr - baseline
        med = float(np.nanmedian(resid))
        mad = float(np.nanmedian(np.abs(resid - med)))
        sigma = mad * 1.4826
        if not np.isfinite(sigma) or sigma <= 1e-12:
            sigma = float(np.nanstd(resid))
        if np.isfinite(sigma) and sigma > 1e-12:
            thresh = float(f.outlier_sigma) * sigma
            is_out = np.abs(resid - med) > thresh
            if f.outlier_policy in ("winsorize", "stl_resid"):
                arr = np.clip(arr, baseline + med - thresh, baseline + med + thresh)
            elif f.outlier_policy == "interpolate":
                if is_out.any():
                    arr[is_out] = baseline[is_out] + med
            elif f.outlier_policy == "flag":
                outlier_flag = is_out.astype(float)
        elif f.outlier_policy == "flag":
            outlier_flag = np.zeros(n, dtype=float)
    elif f.outlier_policy == "flag":
        outlier_flag = np.zeros(n, dtype=float)

    return pd.Series(arr, index=raw_y.index, name=raw_y.name), outlier_flag


with_inferred_freq = _with_inferred_freq
