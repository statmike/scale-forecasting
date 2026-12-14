"""Panel series extraction, z-score normalization, PSD projection, and RBF kernels."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from ..config_schema import RunConfig
from ..errors import get_logger

_log = get_logger(__name__)


def _resolve_cols(
    panel_df: pd.DataFrame,
    cfg: RunConfig | None,
    ts_id_col: str,
    date_col: str,
    target_col: str,
) -> tuple[str, str, str]:
    if cfg is not None:
        if ts_id_col == "ts_id" and cfg.data.ts_id_col in panel_df.columns:
            ts_id_col = cfg.data.ts_id_col
        if date_col == "ds" and cfg.data.date_col in panel_df.columns:
            date_col = cfg.data.date_col
        if target_col == "y" and cfg.data.target_col in panel_df.columns:
            target_col = cfg.data.target_col
    return ts_id_col, date_col, target_col


def _clean_series_values(raw: np.ndarray) -> np.ndarray:
    """Return a finite 1D float64 array with NaNs/infinities interpolated cleanly."""
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return np.zeros(1, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return np.zeros(arr.size, dtype=np.float64)
    if not np.all(finite_mask):
        idx = np.arange(arr.size, dtype=np.float64)
        arr = np.interp(idx, idx[finite_mask], arr[finite_mask])
    return arr


def _extract_panel_series(
    panel_df: pd.DataFrame | Mapping[str, Any],
    *,
    cfg: RunConfig | None = None,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Extract sorted series IDs and cleaned 1D float64 target arrays from a panel DataFrame."""
    if panel_df is None:
        return [], {}
    if isinstance(panel_df, Mapping) and not isinstance(panel_df, pd.DataFrame):
        if not panel_df:
            return [], {}
        s_map = {
            str(k): _clean_series_values(np.asarray(v, dtype=np.float64))
            for k, v in panel_df.items()
        }
        return sorted(s_map.keys()), s_map
    if panel_df.empty:
        return [], {}
    ts_id_col, date_col, target_col = _resolve_cols(panel_df, cfg, ts_id_col, date_col, target_col)
    if target_col not in panel_df.columns:
        for fallback in ("y", "yhat", "value", "target"):
            if fallback in panel_df.columns:
                target_col = fallback
                break
        else:
            raise ValueError(f"Target column {target_col!r} not found in DataFrame.")

    if ts_id_col not in panel_df.columns:
        vals = _clean_series_values(panel_df[target_col].to_numpy())
        return ["series_0"], {"series_0": vals}

    work = panel_df
    if date_col in work.columns:
        work = work.sort_values([ts_id_col, date_col], kind="mergesort")
    else:
        work = work.sort_values([ts_id_col], kind="mergesort")

    series_map: dict[str, np.ndarray] = {}
    for raw_id, grp in work.groupby(ts_id_col, sort=True):
        sid = str(raw_id)
        if sid == "__total__" or "=" in sid:
            continue
        series_map[sid] = _clean_series_values(grp[target_col].to_numpy())

    if not series_map:
        for raw_id, grp in work.groupby(ts_id_col, sort=True):
            sid = str(raw_id)
            series_map[sid] = _clean_series_values(grp[target_col].to_numpy())

    series_ids = sorted(series_map.keys())
    return series_ids, series_map


def _zscore(y: np.ndarray) -> tuple[np.ndarray, float, float, bool]:
    """Return ``(z_normalized, mean, std, is_flat)`` safely handling constant/zero series."""
    if y.size == 0:
        return np.zeros(1, dtype=np.float64), 0.0, 0.0, True
    mu = float(np.mean(y))
    sd = float(np.std(y))
    if not math.isfinite(sd) or sd < 1e-12:
        return np.zeros_like(y, dtype=np.float64), mu, 0.0, True
    return (y - mu) / sd, mu, sd, False


def _project_to_psd_similarity(mat: np.ndarray) -> np.ndarray:
    """Project an :math:`(N \\times N)` matrix onto the nearest symmetric PSD matrix in
    :math:`[0, 1]` with unit diagonal."""
    n = mat.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n == 1:
        return np.ones((1, 1), dtype=np.float64)

    sym = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    sym = np.nan_to_num(sym, nan=0.0, posinf=1.0, neginf=0.0)
    sym = np.clip(sym, 0.0, 1.0)
    np.fill_diagonal(sym, 1.0)

    try:
        eigvals, eigvecs = np.linalg.eigh(sym)
        eigvals_clipped = np.maximum(eigvals, 1e-7)
        psd = (eigvecs * eigvals_clipped) @ eigvecs.T
        d = np.sqrt(np.maximum(np.diag(psd), 1e-12))
        psd = psd / np.outer(d, d)
        psd = 0.5 * (psd + psd.T)
        psd = np.clip(psd, 0.0, 1.0)
        np.fill_diagonal(psd, 1.0)
        # Final eigenvalue guard after [0, 1] clipping.
        min_ev = float(np.min(np.linalg.eigvalsh(psd)))
        if min_ev < 0.0:
            alpha = min(1.0, max(0.0, -min_ev / (1.0 - min_ev) + 1e-6))
            psd = (1.0 - alpha) * psd + alpha * np.eye(n, dtype=np.float64)
            np.fill_diagonal(psd, 1.0)
        return psd
    except np.linalg.LinAlgError:
        return np.eye(n, dtype=np.float64)


def _distances_to_rbf_similarity(dist_mat: np.ndarray) -> np.ndarray:
    """Convert a symmetric non-negative distance matrix into an RBF similarity kernel in
    :math:`[0, 1]`."""
    n = dist_mat.shape[0]
    if n <= 1:
        return np.ones((n, n), dtype=np.float64)
    d = np.nan_to_num(np.asarray(dist_mat, dtype=np.float64), nan=0.0, posinf=1e6, neginf=0.0)
    d = np.maximum(0.5 * (d + d.T), 0.0)
    np.fill_diagonal(d, 0.0)
    triu = d[np.triu_indices(n, k=1)]
    pos = triu[triu > 1e-12]
    if pos.size == 0:
        return np.ones((n, n), dtype=np.float64)
    scale = float(np.median(pos))
    if not math.isfinite(scale) or scale < 1e-9:
        scale = float(np.mean(pos)) if pos.size > 0 else 1.0
    scale = max(scale, 1e-6)
    sim = np.exp(-d / (scale * 1.25))
    np.fill_diagonal(sim, 1.0)
    return _project_to_psd_similarity(sim)


resolve_cols = _resolve_cols
clean_series_values = _clean_series_values
extract_panel_series = _extract_panel_series
zscore = _zscore
project_to_psd_similarity = _project_to_psd_similarity
distances_to_rbf_similarity = _distances_to_rbf_similarity
