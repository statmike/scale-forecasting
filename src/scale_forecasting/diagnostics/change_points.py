"""Structural break and regime change-point detection."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .anomalies import freq_timedelta as _freq_timedelta

_CHANGE_POINT_COLUMNS: tuple[str, ...] = (
    "ts_id",
    "model_type",
    "begin_date",
    "end_date",
    "window_count",
    "window_avg",
    "window_min",
    "window_max",
    "window_stddev",
    "gap_edge_missing_steps",
    "is_gap_edge",
    "status",
)


def _segment_change_indices(
    values: np.ndarray,
    *,
    min_segment: int = 7,
    sigma_threshold: float = 3.0,
    max_breaks: int = 5,
) -> list[int]:
    """Recursive binary segmentation returning sorted change-point indices in ``values``."""
    n = int(values.size)
    if n < 2 * min_segment:
        return []
    diffs = np.diff(values)
    mad = float(np.median(np.abs(diffs - np.median(diffs))))
    sigma = mad * 1.4826 / math.sqrt(2.0)
    if not math.isfinite(sigma) or sigma <= 1e-9:
        sigma = float(np.std(diffs)) / math.sqrt(2.0)
    if not math.isfinite(sigma) or sigma <= 1e-9:
        return []

    found: list[int] = []

    def _recurse(start: int, end: int, depth: int) -> None:
        if depth >= max_breaks or (end - start) < 2 * min_segment:
            return
        seg = values[start:end]
        m = seg.size
        csum = np.cumsum(seg)
        total = csum[-1]
        k = np.arange(min_segment, m - min_segment + 1)
        left_mean = csum[k - 1] / k
        right_mean = (total - csum[k - 1]) / (m - k)
        se = sigma * np.sqrt(1.0 / k + 1.0 / (m - k))
        z_scores = np.abs(right_mean - left_mean) / np.maximum(se, 1e-12)
        best_pos = int(np.argmax(z_scores))
        if float(z_scores[best_pos]) < float(sigma_threshold):
            return
        split_idx = start + int(k[best_pos])
        found.append(split_idx)
        _recurse(start, split_idx, depth + 1)
        _recurse(split_idx, end, depth + 1)

    _recurse(0, n, 0)
    return sorted(set(found))


def compute_change_points(
    series_df: pd.DataFrame | None = None,
    *,
    oof_df: pd.DataFrame | None = None,
    model_name: str | None = None,
    exclude_gap_edges: bool = True,
    min_gap_steps: int = 1,
    freq: str = "D",
    sigma_threshold: float = 3.0,
    min_segment: int = 7,
) -> pd.DataFrame:
    """Detect sustained structural change-point windows on raw series or model residuals (pure).

    - When ``model_name`` is ``None`` (or ``"raw"``) and ``series_df`` is provided, segments the
      raw target series $y_t$ to identify sustained level shifts (`model_type = "raw"`).
    - When ``oof_df`` is provided with ``model_name`` (e.g. ``"xgboost"``, ``"tide"``,
      ``"arima_plus@xreg"``, ``"ensemble_champion"``, or ``"all"``), segments each model's
      **residuals ($e_t = y_t - \\hat{y}_t$)** to identify structural regime shifts that the model
      failed to absorb (`window_avg`, `window_min`, `window_max`, and `window_stddev` are reported
      in the series' original $y_t$ units over the detected break window so they remain directly
      comparable to BigQuery `ML.DETECT_CHANGE_POINTS`).

    Annotates each detected window with ``gap_edge_missing_steps`` and ``is_gap_edge`` (filtering
    out ingestion outage boundaries when ``exclude_gap_edges=True``).

    Returns a tidy ``DataFrame`` with columns ``["ts_id", "model_type", "begin_date", "end_date",
    "window_count", "window_avg", "window_min", "window_max", "window_stddev",
    "gap_edge_missing_steps", "is_gap_edge", "status"]``.
    """
    from ..errors import ConfigError

    if isinstance(min_gap_steps, bool) or not isinstance(min_gap_steps, int) or min_gap_steps < 1:
        raise ConfigError(f"min_gap_steps={min_gap_steps!r} must be an integer >= 1.")

    expected_step = _freq_timedelta(freq)
    half_win = max(2, min(int(min_segment) // 2, 5))
    records: list[dict[str, Any]] = []

    def _scan_group(
        tid: str,
        mtype: str,
        dates_ts: pd.Series,
        signal_arr: np.ndarray,
        raw_y_arr: np.ndarray,
    ) -> None:
        n = int(signal_arr.size)
        if n < 2 * min_segment:
            return
        breaks = _segment_change_indices(
            signal_arr,
            min_segment=max(3, int(min_segment)),
            sigma_threshold=float(sigma_threshold),
        )
        if not breaks:
            return
        dt_vals = pd.to_datetime(dates_ts).reset_index(drop=True)
        diffs = dt_vals.diff()
        step_days = max(1.0, float(expected_step.total_seconds()) / 86400.0)
        missing_steps_arr = np.maximum(
            0,
            np.floor(
                diffs.dt.total_seconds().fillna(0.0).to_numpy() / (step_days * 86400.0) + 1e-6
            ).astype(int)
            - 1,
        )

        for b_idx in breaks:
            w_start = max(0, b_idx - half_win)
            w_end = min(n - 1, b_idx + half_win)
            win_y = raw_y_arr[w_start : w_end + 1]
            # Check whether any gap edge falls inside [w_start, w_end]
            win_gaps = missing_steps_arr[w_start : w_end + 1]
            qualifying_gaps = win_gaps[win_gaps >= int(min_gap_steps)]
            max_gap = int(qualifying_gaps.max()) if qualifying_gaps.size > 0 else 0
            is_gap = bool(max_gap > 0)
            if exclude_gap_edges and is_gap:
                continue
            records.append(
                {
                    "ts_id": str(tid),
                    "model_type": str(mtype),
                    "begin_date": dt_vals.iloc[w_start].date(),
                    "end_date": dt_vals.iloc[w_end].date(),
                    "window_count": int(win_y.size),
                    "window_avg": float(np.mean(win_y)),
                    "window_min": float(np.min(win_y)),
                    "window_max": float(np.max(win_y)),
                    "window_stddev": float(np.std(win_y, ddof=1)) if win_y.size > 1 else 0.0,
                    "gap_edge_missing_steps": max_gap,
                    "is_gap_edge": is_gap,
                    "status": "",
                }
            )

    # 1. Model-residual mode when oof_df is provided and (model_name is set (non-raw) or series_df
    # is None)
    use_residual_mode = (
        oof_df is not None
        and not oof_df.empty
        and (
            (model_name is not None and str(model_name).strip().lower() != "raw")
            or series_df is None
        )
    )
    if use_residual_mode and oof_df is not None:
        df = oof_df.copy()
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
        df["ds"] = pd.to_datetime(df[date_col])
        df["y"] = pd.to_numeric(df[y_col], errors="coerce")
        df["yhat"] = pd.to_numeric(df[yhat_col], errors="coerce")
        if model_name is not None and str(model_name).lower() not in ("all", "*", "raw"):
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
        for (tid, mtype), grp in df.groupby(["ts_id", "model_type"], sort=False):
            g = grp.sort_values("ds").reset_index(drop=True)
            y_arr = g["y"].to_numpy(dtype=float)
            yhat_arr = g["yhat"].to_numpy(dtype=float)
            resid_arr = y_arr - yhat_arr
            _scan_group(str(tid), str(mtype), g["ds"], resid_arr, y_arr)
        if not records:
            return pd.DataFrame(columns=_CHANGE_POINT_COLUMNS)
        return pd.DataFrame.from_records(records, columns=_CHANGE_POINT_COLUMNS).sort_values(
            ["ts_id", "model_type", "begin_date"], ignore_index=True
        )

    # 2. Raw series mode
    if series_df is None or series_df.empty:
        return pd.DataFrame(columns=_CHANGE_POINT_COLUMNS)
    s = series_df.copy()
    if "ts_id" not in s.columns:
        s["ts_id"] = "series_0"
    date_c = "ds" if "ds" in s.columns else ("date" if "date" in s.columns else s.columns[1])
    y_c = "y" if "y" in s.columns else ("y_true" if "y_true" in s.columns else s.columns[-1])
    s["ds"] = pd.to_datetime(s[date_c])
    s["y"] = pd.to_numeric(s[y_c], errors="coerce")
    s = s.dropna(subset=["ds", "y"]).sort_values(["ts_id", "ds"])
    label_m = str(model_name) if model_name else "raw"
    for tid, grp in s.groupby("ts_id", sort=False):
        g = grp.sort_values("ds").reset_index(drop=True)
        y_arr = g["y"].to_numpy(dtype=float)
        _scan_group(str(tid), label_m, g["ds"], y_arr, y_arr)
    if not records:
        return pd.DataFrame(columns=_CHANGE_POINT_COLUMNS)
    return pd.DataFrame.from_records(records, columns=_CHANGE_POINT_COLUMNS).sort_values(
        ["ts_id", "model_type", "begin_date"], ignore_index=True
    )


CHANGE_POINT_COLUMNS = _CHANGE_POINT_COLUMNS
segment_change_indices = _segment_change_indices
