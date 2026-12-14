"""Trend, seasonality, and covariate forecast decomposition frame builder."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from .records import num as _num

if TYPE_CHECKING:
    pass


def explain_forecast_frame(
    frame: pd.DataFrame,
    *,
    ts_id: str | None = None,
    model_type: str | None = None,
    seasonal_period: int = 7,
    covariate_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Decompose a single series' historical actuals, backtest OOF trajectory, and future forecast
    into interpretable structural components (pure, offline).

    Given a ``frame`` from `build_predictions_frame` (or `Forecaster.predictions_df`), extracts:
    1. ``trend_baseline`` & ``level_shift``: Smooth rolling/piecewise trend plus abrupt regime-jump
       detection via `features.level_shift_step`.
    2. ``seasonal_effect``: Repeating periodic cycle (period ``seasonal_period``, default ``7``)
       estimated from detrended history and projected across the forecast horizon.
    3. ``covariate_effect`` (plus ``cov_<name>`` columns when ``covariate_df`` is provided):
       Ridge-stabilized linear attribution of numeric exogenous covariates across history and the
       future forecast horizon.
    4. ``oof_residual`` & ``interval_width``: Out-of-fold error ($y - \\hat{y}_{\\text{OOF}}$) on
       backtest dates and prediction-interval width ($\\hat{y}_{\\text{upper}} -
       \\hat{y}_{\\text{lower}}$) across the future horizon.
    """
    import numpy as np
    import pandas as pd

    from ..features import level_shift_step

    base_cols = [
        "ts_id",
        "model_type",
        "segment",
        "ds",
        "y_true",
        "yhat",
        "yhat_lower",
        "yhat_upper",
        "trend_baseline",
        "level_shift",
        "seasonal_effect",
        "covariate_effect",
        "oof_residual",
        "interval_width",
    ]
    if frame.empty:
        return pd.DataFrame(columns=base_cols)

    df = frame.copy()
    if "ds" not in df.columns and "forecast_date" in df.columns:
        df["ds"] = pd.to_datetime(df["forecast_date"])
    else:
        df["ds"] = pd.to_datetime(df["ds"])
    if "segment" not in df.columns:
        df["segment"] = "forecast"

    all_ts = list(dict.fromkeys(df["ts_id"].astype(str)))
    chosen_ts = ts_id if (ts_id is not None and ts_id in set(all_ts)) else all_ts[0]
    sub = df[df["ts_id"].astype(str) == chosen_ts]

    fc_models = list(dict.fromkeys(sub[sub["segment"] != "history"]["model_type"].astype(str)))
    chosen_model = (
        model_type
        if (model_type is not None and model_type in set(fc_models))
        else (fc_models[0] if fc_models else "actual")
    )

    hist = sub[sub["segment"] == "history"].sort_values("ds").drop_duplicates(subset=["ds"])
    fc = (
        sub[(sub["segment"] == "forecast") & (sub["model_type"].astype(str) == chosen_model)]
        .sort_values("ds")
        .drop_duplicates(subset=["ds"])
    )
    oof = (
        sub[(sub["segment"] == "oof") & (sub["model_type"].astype(str) == chosen_model)]
        .sort_values("ds")
        .drop_duplicates(subset=["ds"])
    )

    timeline_parts: list[pd.DataFrame] = []
    if not hist.empty:
        timeline_parts.append(
            pd.DataFrame(
                {
                    "ds": hist["ds"].to_numpy(),
                    "segment": "history",
                    "y_true": hist["y_true"].astype(float).to_numpy(),
                    "yhat": np.nan,
                    "yhat_lower": np.nan,
                    "yhat_upper": np.nan,
                }
            )
        )
    if not fc.empty:
        timeline_parts.append(
            pd.DataFrame(
                {
                    "ds": fc["ds"].to_numpy(),
                    "segment": "forecast",
                    "y_true": np.nan,
                    "yhat": fc["yhat"].astype(float).to_numpy(),
                    "yhat_lower": (
                        fc["yhat_lower"].astype(float).to_numpy()
                        if "yhat_lower" in fc.columns
                        else np.nan
                    ),
                    "yhat_upper": (
                        fc["yhat_upper"].astype(float).to_numpy()
                        if "yhat_upper" in fc.columns
                        else np.nan
                    ),
                }
            )
        )
    if not timeline_parts:
        return pd.DataFrame(columns=base_cols)

    tl = pd.concat(timeline_parts, ignore_index=True).sort_values("ds").reset_index(drop=True)
    tl["ts_id"] = chosen_ts
    tl["model_type"] = chosen_model

    # Overlay OOF yhat & residuals on matching history dates (or append if history was omitted)
    oof_map: dict[pd.Timestamp, tuple[float | None, float | None, float | None, float | None]] = {}
    for rec in oof.to_dict(orient="records"):
        oof_map[pd.Timestamp(rec["ds"])] = (
            _num(rec.get("y_true")),
            _num(rec.get("yhat")),
            _num(rec.get("yhat_lower")),
            _num(rec.get("yhat_upper")),
        )

    oof_residuals = np.full(len(tl), np.nan)
    for idx, row_ds in enumerate(tl["ds"]):
        ts_key = pd.Timestamp(row_ds)
        if ts_key in oof_map:
            y_t, yh_oof, lo_oof, hi_oof = oof_map[ts_key]
            if tl.loc[idx, "segment"] == "history" and yh_oof is not None:
                tl.loc[idx, "yhat"] = yh_oof
                if lo_oof is not None:
                    tl.loc[idx, "yhat_lower"] = lo_oof
                if hi_oof is not None:
                    tl.loc[idx, "yhat_upper"] = hi_oof
                actual_val = _num(tl.loc[idx, "y_true"])
                if actual_val is None:
                    actual_val = y_t
                if actual_val is not None:
                    oof_residuals[idx] = actual_val - yh_oof

    # Combined continuous signal (y_true on history, yhat on forecast)
    signal = np.where(
        tl["segment"] == "history",
        tl["y_true"].to_numpy(dtype=float),
        tl["yhat"].to_numpy(dtype=float),
    )
    n_hist = int((tl["segment"] == "history").sum())

    # 1. Level-shift detection on history + rolling trend baseline
    level_shift_arr = np.zeros(len(tl), dtype=float)
    if n_hist >= 16:
        hist_series = pd.Series(signal[:n_hist])
        step_dummy = level_shift_step(hist_series)
        if step_dummy.max() > 0:
            pre_mean = float(hist_series[step_dummy == 0].mean())
            post_mean = float(hist_series[step_dummy == 1].mean())
            jump = post_mean - pre_mean
            level_shift_arr[:n_hist] = step_dummy * jump
            level_shift_arr[n_hist:] = jump

    adj_signal = signal - level_shift_arr
    win = max(3, int(seasonal_period))
    trend_adj = (
        pd.Series(adj_signal)
        .rolling(window=win, center=True, min_periods=1)
        .mean()
        .to_numpy(dtype=float)
    )
    trend_baseline = trend_adj + level_shift_arr
    detrended = signal - trend_baseline

    # 2. Periodic seasonal profile (period = seasonal_period)
    seasonal_effect = np.zeros(len(tl), dtype=float)
    p = max(1, int(seasonal_period))
    if p > 1 and len(tl) >= p:
        ref_len = n_hist if n_hist >= p else len(tl)
        phase_means = np.zeros(p, dtype=float)
        for rem in range(p):
            vals = detrended[:ref_len][np.arange(ref_len) % p == rem]
            vals = vals[np.isfinite(vals)]
            phase_means[rem] = float(vals.mean()) if vals.size else 0.0
        phase_means -= float(phase_means.mean())
        for idx in range(len(tl)):
            seasonal_effect[idx] = phase_means[idx % p]

    # 3. Exogenous covariate attribution (when covariate_df is supplied)
    covariate_effect = np.zeros(len(tl), dtype=float)
    cov_added_cols: list[str] = []
    if covariate_df is not None and not covariate_df.empty:
        cov_work = covariate_df.copy()
        if "ts_id" in cov_work.columns:
            cov_work = cov_work[cov_work["ts_id"].astype(str) == chosen_ts]
        date_c = (
            "ds"
            if "ds" in cov_work.columns
            else ("forecast_date" if "forecast_date" in cov_work.columns else None)
        )
        if date_c is not None and not cov_work.empty:
            cov_work["ds"] = pd.to_datetime(cov_work[date_c])
            cov_work = cov_work.sort_values("ds").drop_duplicates(subset=["ds"])
            exclude = {
                "ts_id",
                "ds",
                "forecast_date",
                "y",
                "y_true",
                "yhat",
                "yhat_lower",
                "yhat_upper",
                "segment",
                "fold_id",
            }
            num_cols = [
                c
                for c in cov_work.columns
                if c not in exclude and pd.api.types.is_numeric_dtype(cov_work[c])
            ]
            if num_cols:
                merged_cov = pd.merge(tl[["ds"]], cov_work[["ds", *num_cols]], on="ds", how="left")
                X_raw = merged_cov[num_cols].ffill().bfill().fillna(0.0).to_numpy(dtype=float)
                fit_n = n_hist if n_hist >= len(num_cols) + 2 else len(tl)
                col_means = X_raw[:fit_n].mean(axis=0)
                X_centered = X_raw - col_means
                target_res = (detrended - seasonal_effect)[:fit_n]
                valid_mask = np.isfinite(target_res)
                if int(valid_mask.sum()) >= 2:
                    X_fit = X_centered[:fit_n][valid_mask]
                    y_fit = target_res[valid_mask]
                    # Small ridge penalty so collinear covariates decompose cleanly
                    gram = X_fit.T @ X_fit + 1e-3 * np.eye(X_fit.shape[1])
                    betas = np.linalg.solve(gram, X_fit.T @ y_fit)
                    for c_idx, c_name in enumerate(num_cols):
                        col_contrib = X_centered[:, c_idx] * float(betas[c_idx])
                        out_col = f"cov_{c_name}"
                        tl[out_col] = col_contrib
                        cov_added_cols.append(out_col)
                        covariate_effect += col_contrib

    tl["trend_baseline"] = trend_baseline
    tl["level_shift"] = level_shift_arr
    tl["seasonal_effect"] = seasonal_effect
    tl["covariate_effect"] = covariate_effect
    tl["oof_residual"] = oof_residuals
    tl["interval_width"] = np.where(
        tl["yhat_upper"].notna() & tl["yhat_lower"].notna(),
        tl["yhat_upper"].astype(float) - tl["yhat_lower"].astype(float),
        np.nan,
    )
    return tl[[*base_cols, *cov_added_cols]]
