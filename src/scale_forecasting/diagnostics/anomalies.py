"""Out-of-fold residual and raw time-series anomaly detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

_ANOMALY_COLUMNS: tuple[str, ...] = (
    "ts_id",
    "model_type",
    "ds",
    "y",
    "yhat",
    "is_anomaly",
    "anomaly_probability",
    "lower_bound",
    "upper_bound",
)


def _freq_timedelta(freq: str) -> pd.Timedelta:
    """Approximate expected step delta for gap detection across common frequencies."""
    f = str(freq).upper().strip()
    if f.startswith("H"):
        return pd.Timedelta(hours=1)
    if f.startswith("W"):
        return pd.Timedelta(days=7)
    if f.startswith("M"):
        return pd.Timedelta(days=31)
    if f.startswith("Q"):
        return pd.Timedelta(days=92)
    if f.startswith(("Y", "A")):
        return pd.Timedelta(days=366)
    return pd.Timedelta(days=1)


def compute_anomalies(
    oof_df: pd.DataFrame | None = None,
    *,
    series_df: pd.DataFrame | None = None,
    predictions_df: pd.DataFrame | None = None,
    actuals_df: pd.DataFrame | None = None,
    model_name: str | None = None,
    anomaly_prob_threshold: float = 0.95,
    confidence_level: float = 0.80,
    anomalies_only: bool = False,
    freq: str = "D",
) -> pd.DataFrame:
    """Universal time-series anomaly detection across any of the 37 models, 8 ensembles, or STL.

    Computes the exact two-sided Gaussian / conformal tail probability used by BigQuery ML
    (`ML.DETECT_ANOMALIES`):

    $$p_{\\text{anom}}(t) = 2\\,\\Phi\\left(|y_t - \\hat{y}_t| / \\hat{\\sigma}_t\\right) - 1$$

    where $\\hat{\\sigma}_t = (U_t - L_t) / (2\\,z_{1-\\alpha/2})$ is recovered from each model's
    prediction interval $[L_t, U_t]$ at ``confidence_level`` (falling back to the per-series
    robust MAD scale $1.4826 \\cdot \\text{median}(|y - \\hat{y}|)$ when intervals are absent or
    degenerate), and rescales ``lower_bound`` and ``upper_bound`` to
    ``anomaly_prob_threshold`` ($\\tau \\in (0, 1)$).

    Supports three input modes:
    1. **Out-of-fold backtest predictions (``oof_df``):** Evaluates any Python, AutoML, BigQuery, or
       Ensemble model (or ``model_name="all"``) over its out-of-fold predictions (`backtest_oof`).
    2. **Published forecasts + new actuals (``predictions_df`` + ``actuals_df``):** Flags live
       anomalies as new actuals arrive against published `forecast_predictions`.
    3. **Model-free historical series (``series_df`` or ``model_name="stl"``):** Decomposes raw
       historical series via seasonal-trend baseline + robust MAD residuals when no model OOF frame
       is provided.

    Returns a tidy ``DataFrame`` with columns ``["ts_id", "model_type", "ds", "y", "yhat",
    "is_anomaly", "anomaly_probability", "lower_bound", "upper_bound"]``.
    """
    from ..errors import ConfigError
    from ..features import local_seasonal_baseline
    from ..seasonality import seasonal_period

    if not (0.0 < float(anomaly_prob_threshold) < 1.0):
        raise ConfigError(
            f"anomaly_prob_threshold={anomaly_prob_threshold!r} must lie strictly in (0.0, 1.0)."
        )
    eff_conf = float(confidence_level) if 0.0 < float(confidence_level) < 1.0 else 0.80
    z_conf = float(stats.norm.ppf(0.5 + 0.5 * eff_conf))
    z_thresh = float(stats.norm.ppf(0.5 + 0.5 * float(anomaly_prob_threshold)))

    # 1. Join predictions_df + actuals_df if provided.
    work_df: pd.DataFrame | None = None
    if (
        predictions_df is not None
        and not predictions_df.empty
        and actuals_df is not None
        and not actuals_df.empty
    ):
        p = predictions_df.copy()
        a = actuals_df.copy()
        p_date = (
            "forecast_date"
            if "forecast_date" in p.columns
            else ("target_date" if "target_date" in p.columns else "ds")
        )
        a_date = (
            "ds"
            if "ds" in a.columns
            else ("target_date" if "target_date" in a.columns else "forecast_date")
        )
        a_val = "y" if "y" in a.columns else "y_true"
        p["ds"] = pd.to_datetime(p[p_date]).dt.date
        a["ds"] = pd.to_datetime(a[a_date]).dt.date
        if "ts_id" not in p.columns:
            p["ts_id"] = "series_0"
        if "ts_id" not in a.columns:
            a["ts_id"] = "series_0"
        if "model_type" not in p.columns:
            p["model_type"] = model_name or "model"
        merged = p.merge(
            a[["ts_id", "ds", a_val]].rename(columns={a_val: "y"}),
            on=["ts_id", "ds"],
            how="inner",
        )
        if not merged.empty:
            work_df = merged

    # 2. Otherwise use oof_df when available (unless model_name == "stl" explicitly).
    if (
        work_df is None
        and oof_df is not None
        and not oof_df.empty
        and (model_name is None or str(model_name).lower() != "stl")
    ):
        work_df = oof_df.copy()

    if work_df is not None and not work_df.empty:
        df = work_df.copy()
        if "ts_id" not in df.columns:
            df["ts_id"] = "series_0"
        if "model_type" not in df.columns:
            df["model_type"] = model_name or "model"
        date_col = (
            "ds"
            if "ds" in df.columns
            else ("target_date" if "target_date" in df.columns else "forecast_date")
        )
        y_col = "y" if "y" in df.columns else "y_true"
        yhat_col = "yhat" if "yhat" in df.columns else "forecast"
        df["ds"] = pd.to_datetime(df[date_col]).dt.date
        df["y"] = pd.to_numeric(df[y_col], errors="coerce")
        df["yhat"] = pd.to_numeric(df[yhat_col], errors="coerce")
        df["yhat_lower"] = (
            pd.to_numeric(df["yhat_lower"], errors="coerce")
            if "yhat_lower" in df.columns
            else np.nan
        )
        df["yhat_upper"] = (
            pd.to_numeric(df["yhat_upper"], errors="coerce")
            if "yhat_upper" in df.columns
            else np.nan
        )

        if model_name is not None and str(model_name).lower() not in ("all", "*"):
            req = str(model_name).strip()
            exact = df[df["model_type"] == req]
            if exact.empty and req == "arima_plus_xreg":
                exact = df[df["model_type"] == "arima_plus@xreg"]
            df = exact

        df = df.dropna(subset=["ds", "y", "yhat"])
        df = df[
            np.isfinite(df["y"].to_numpy(dtype=float))
            & np.isfinite(df["yhat"].to_numpy(dtype=float))
        ]
        if df.empty:
            return pd.DataFrame(columns=_ANOMALY_COLUMNS)

        # Deduplicate overlapping backtest fold dates by keeping the latest fold.
        fold_col = (
            "fold_id" if "fold_id" in df.columns else ("fold" if "fold" in df.columns else None)
        )
        if fold_col is not None:
            df = (
                df.sort_values(["ts_id", "model_type", "ds", fold_col])
                .drop_duplicates(subset=["ts_id", "model_type", "ds"], keep="last")
                .reset_index(drop=True)
            )
        else:
            df = (
                df.sort_values(["ts_id", "model_type", "ds"])
                .drop_duplicates(subset=["ts_id", "model_type", "ds"], keep="last")
                .reset_index(drop=True)
            )

        out_frames: list[pd.DataFrame] = []
        for (tid, mtype), grp in df.groupby(["ts_id", "model_type"], sort=False):
            g = grp.sort_values("ds").copy()
            y_arr = g["y"].to_numpy(dtype=float)
            yhat_arr = g["yhat"].to_numpy(dtype=float)
            lo_arr = g["yhat_lower"].to_numpy(dtype=float)
            hi_arr = g["yhat_upper"].to_numpy(dtype=float)

            abs_err = np.abs(y_arr - yhat_arr)
            med_err = float(np.nanmedian(abs_err))
            mad_sigma = max(1.4826 * med_err, float(np.nanstd(y_arr - yhat_arr)), 1e-6)

            width = hi_arr - lo_arr
            sigma = np.where(
                np.isfinite(width) & (width > 1e-9),
                width / (2.0 * max(z_conf, 1e-6)),
                mad_sigma,
            )
            sigma = np.maximum(sigma, 1e-6)

            z_val = abs_err / sigma
            prob = np.clip(2.0 * stats.norm.cdf(z_val) - 1.0, 0.0, 1.0)
            lower_b = yhat_arr - z_thresh * sigma
            upper_b = yhat_arr + z_thresh * sigma
            is_anom = (
                (prob >= float(anomaly_prob_threshold)) | (y_arr < lower_b) | (y_arr > upper_b)
            )

            out_frames.append(
                pd.DataFrame(
                    {
                        "ts_id": str(tid),
                        "model_type": str(mtype),
                        "ds": g["ds"].to_numpy(),
                        "y": y_arr,
                        "yhat": yhat_arr,
                        "is_anomaly": is_anom.astype(bool),
                        "anomaly_probability": np.round(prob, 6),
                        "lower_bound": lower_b,
                        "upper_bound": upper_b,
                    }
                )
            )
        if not out_frames:
            return pd.DataFrame(columns=_ANOMALY_COLUMNS)
        res = pd.concat(out_frames, ignore_index=True)
        if anomalies_only:
            res = res.loc[res["is_anomaly"] == True].reset_index(drop=True)  # noqa: E712
        return res

    # 3. Model-free seasonal-trend + MAD decomposition on series_df.
    if series_df is None or series_df.empty:
        return pd.DataFrame(columns=_ANOMALY_COLUMNS)

    s = series_df.copy()
    if "ts_id" not in s.columns:
        s["ts_id"] = "series_0"
    date_c = "ds" if "ds" in s.columns else ("date" if "date" in s.columns else s.columns[1])
    y_c = "y" if "y" in s.columns else ("y_true" if "y_true" in s.columns else s.columns[-1])
    s["ds"] = pd.to_datetime(s[date_c]).dt.date
    s["y"] = pd.to_numeric(s[y_c], errors="coerce")
    s = s.dropna(subset=["ds", "y"]).sort_values(["ts_id", "ds"])
    if s.empty:
        return pd.DataFrame(columns=_ANOMALY_COLUMNS)

    period = max(1, int(seasonal_period(freq)))
    label_model = str(model_name) if model_name and str(model_name).lower() != "all" else "stl"
    stl_frames: list[pd.DataFrame] = []
    for tid, grp in s.groupby("ts_id", sort=False):
        g = grp.sort_values("ds")
        y_arr = g["y"].to_numpy(dtype=float)
        baseline = local_seasonal_baseline(y_arr, period)
        resid = y_arr - baseline
        med = float(np.nanmedian(resid))
        yhat_arr = baseline + med
        abs_dev = np.abs(y_arr - yhat_arr)
        mad_sigma = max(1.4826 * float(np.nanmedian(abs_dev)), float(np.nanstd(resid)), 1e-6)
        z_val = abs_dev / mad_sigma
        prob = np.clip(2.0 * stats.norm.cdf(z_val) - 1.0, 0.0, 1.0)
        lower_b = yhat_arr - z_thresh * mad_sigma
        upper_b = yhat_arr + z_thresh * mad_sigma
        is_anom = (prob >= float(anomaly_prob_threshold)) | (y_arr < lower_b) | (y_arr > upper_b)
        stl_frames.append(
            pd.DataFrame(
                {
                    "ts_id": str(tid),
                    "model_type": label_model,
                    "ds": g["ds"].to_numpy(),
                    "y": y_arr,
                    "yhat": yhat_arr,
                    "is_anomaly": is_anom.astype(bool),
                    "anomaly_probability": np.round(prob, 6),
                    "lower_bound": lower_b,
                    "upper_bound": upper_b,
                }
            )
        )
    res_stl = pd.concat(stl_frames, ignore_index=True)
    if anomalies_only:
        res_stl = res_stl.loc[res_stl["is_anomaly"] == True].reset_index(drop=True)  # noqa: E712
    return res_stl


ANOMALY_COLUMNS = _ANOMALY_COLUMNS
freq_timedelta = _freq_timedelta
