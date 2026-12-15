"""Nearest-PSD correlation projection, PIT residuals, copula selection, and similarity shrinkage."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from ..errors import ConfigError, get_logger
from ..reconciliation import (
    schafer_strimmer_shrinkage,
)
from .contracts import PROB_EPS as _PROB_EPS
from .contracts import VALID_COPULA_TYPES

_log = get_logger(__name__)

DEFAULT_MAX_DENSE_SERIES: int = 2500
DEFAULT_LOW_RANK_FACTORS: int = 16


def _nearest_correlation_matrix(mat: np.ndarray, min_eig: float = 1e-6) -> np.ndarray:
    """Project a symmetric matrix onto the space of SPD correlation matrices with unit diagonal."""
    arr = np.asarray(mat, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ConfigError(f"Correlation matrix must be square 2-D, got shape {arr.shape}")
    d = arr.shape[0]
    if d == 0:
        return np.empty((0, 0), dtype=float)
    if d == 1:
        return np.ones((1, 1), dtype=float)

    sym = 0.5 * (arr + arr.T)
    sym = np.where(np.isfinite(sym), sym, 0.0)
    np.fill_diagonal(sym, 1.0)
    sym = np.clip(sym, -0.999, 0.999)
    np.fill_diagonal(sym, 1.0)

    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals_clipped = np.maximum(eigvals, float(min_eig))
    rebuilt = (eigvecs * eigvals_clipped[np.newaxis, :]) @ eigvecs.T
    diag = np.sqrt(np.maximum(np.diag(rebuilt), 1e-12))
    corr = rebuilt / np.outer(diag, diag)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    # Final small jitter check to guarantee Cholesky succeeds.
    try:
        np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:
        corr = (1.0 - min_eig) * corr + min_eig * np.eye(d, dtype=float)
    return corr


def _randomized_pit(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Compute randomized Probability Integral Transform (PIT) uniforms in ``(0, 1)``.

    For discrete or zero-inflated series with ties, replaces tie ranks with uniform draws on
    ``[F(y^-), F(y)]`` (Czado et al. 2012) so rank correlation does not collapse at zero.
    """
    arr = np.asarray(values, dtype=float).reshape(-1)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=float)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.full(n, 0.5, dtype=float)

    clean = np.where(finite, arr, float(np.nanmedian(arr[finite])))
    u_out = np.empty(n, dtype=float)
    unique_vals, inverse_idx, counts = np.unique(clean, return_inverse=True, return_counts=True)
    if len(unique_vals) == n:
        ranks = np.argsort(np.argsort(clean)) + 1.0
        u_out = (ranks - 0.5) / float(n)
    else:
        cum_counts = np.cumsum(counts)
        low_bounds = np.concatenate([[0], cum_counts[:-1]]) / float(n)
        high_bounds = cum_counts / float(n)
        lo = low_bounds[inverse_idx]
        hi = high_bounds[inverse_idx]
        u_out = rng.uniform(lo, hi)

    return np.clip(u_out, _PROB_EPS, 1.0 - _PROB_EPS)


def _extract_residual_series(
    oof_df: pd.DataFrame | None,
    history_df: pd.DataFrame | None,
    *,
    ts_id: str | None = None,
    model_type: str | None = None,
    ts_id_col: str = "ts_id",
) -> np.ndarray:
    """Extract a 1-D time-ordered residual vector for ``(ts_id, model_type)``."""
    if oof_df is not None and not oof_df.empty and {"y_true", "yhat"}.issubset(oof_df.columns):
        sub = oof_df
        if ts_id is not None and ts_id_col in sub.columns:
            m_ts = sub[ts_id_col].astype(str) == str(ts_id)
            if m_ts.any():
                sub = sub[m_ts]
        if model_type is not None and "model_type" in sub.columns:
            m_mod = sub["model_type"].astype(str) == str(model_type)
            if m_mod.any():
                sub = sub[m_mod]
        for dcol in ("ds", "forecast_date", "date"):
            if dcol in sub.columns:
                sub = sub.sort_values(dcol, kind="mergesort")
                break
        res = sub["y_true"].to_numpy(dtype=float) - sub["yhat"].to_numpy(dtype=float)
        res = res[np.isfinite(res)]
        if len(res) >= 3:
            return res

    if history_df is not None and not history_df.empty:
        sub_h = history_df
        if ts_id is not None and ts_id_col in sub_h.columns:
            m_ts = sub_h[ts_id_col].astype(str) == str(ts_id)
            if m_ts.any():
                sub_h = sub_h[m_ts]
        for dcol in ("ds", "forecast_date", "date"):
            if dcol in sub_h.columns:
                sub_h = sub_h.sort_values(dcol, kind="mergesort")
                break
        for ycol in ("y", "y_true", "yhat"):
            if ycol in sub_h.columns:
                y_vals = sub_h[ycol].to_numpy(dtype=float)
                y_vals = y_vals[np.isfinite(y_vals)]
                if len(y_vals) >= 4:
                    # Detrended innovations capture serial persistence around local trend.
                    t_idx = np.arange(len(y_vals), dtype=float)
                    slope, intercept = np.polyfit(t_idx, y_vals, 1)
                    return y_vals - (intercept + slope * t_idx)
    return np.empty(0, dtype=float)


def _select_copula_type(
    requested: str,
    residuals: np.ndarray,
) -> tuple[str, float]:
    """Resolve ``copula_type`` and Student-$t$ degrees of freedom ``df_t``."""
    norm = str(requested or "auto").strip().lower()
    if norm == "empirical":
        norm = "iman_conover"
    if norm not in VALID_COPULA_TYPES:
        raise ConfigError(
            f"Unknown copula_type {requested!r}; expected one of {sorted(VALID_COPULA_TYPES)}"
        )

    clean = np.asarray(residuals, dtype=float).reshape(-1)
    clean = clean[np.isfinite(clean)]
    if norm != "auto":
        return norm, 4.0

    if len(clean) >= 12 and float(np.std(clean)) > 1e-10:
        kurt_raw = float(stats.kurtosis(clean, fisher=True, bias=False))
        kurt_innov = kurt_raw
        if len(clean) >= 16:
            c0 = clean[:-1] - float(np.mean(clean[:-1]))
            c1 = clean[1:] - float(np.mean(clean[1:]))
            denom = float(np.dot(c0, c0))
            if denom > 1e-12:
                rho1 = float(np.clip(np.dot(c0, c1) / denom, -0.95, 0.95))
                innov = clean[1:] - rho1 * clean[:-1]
                if float(np.std(innov)) > 1e-10:
                    kurt_innov = float(stats.kurtosis(innov, fisher=True, bias=False))
        kurt = max(
            kurt_raw if np.isfinite(kurt_raw) else 0.0,
            kurt_innov if np.isfinite(kurt_innov) else 0.0,
        )
        skew = float(stats.skew(clean, bias=False))
        if kurt > 1.0:
            est_df = float(np.clip(4.0 + 6.0 / max(kurt, 0.2), 3.0, 10.0))
            return "student_t", est_df
        if np.isfinite(skew) and abs(skew) > 1.0 and len(clean) >= 20:
            return "iman_conover", 4.0
    return "gaussian", 4.0


def _estimate_horizon_correlation(
    horizon: int,
    oof_df: pd.DataFrame | None = None,
    history_df: pd.DataFrame | None = None,
    *,
    ts_id: str | None = None,
    model_type: str | None = None,
    ts_id_col: str = "ts_id",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Estimate the $H \\times H$ SPD horizon error correlation matrix $\\Sigma_H$.

    Combines empirical multi-step fold correlations (when ``fold_id`` is available) with a
    Toeplitz lag-autocorrelation matrix $T_{h, h'} = \\hat{\\rho}_{|h - h'|}$ estimated from
    time-ordered residuals so serial correlation across consecutive horizon dates is always
    preserved even when $n_{\\text{folds}} < H$.
    """
    h = max(1, int(horizon))
    if h == 1:
        return np.ones((1, 1), dtype=float)

    res_1d = _extract_residual_series(
        oof_df,
        history_df,
        ts_id=ts_id,
        model_type=model_type,
        ts_id_col=ts_id_col,
    )

    # 1. Build Toeplitz lag-autocorrelation matrix from time-ordered residuals.
    toeplitz_corr = np.eye(h, dtype=float)
    if len(res_1d) >= 4 and float(np.std(res_1d)) > 1e-12:
        # If discrete/zero-inflated ties exist, blend raw and randomized-PIT normal scores.
        unique_ratio = len(np.unique(np.round(res_1d, 8))) / float(len(res_1d))
        if unique_ratio < 0.75 and rng is not None:
            u_pit = _randomized_pit(res_1d, rng)
            series_for_acf = 0.5 * (
                (res_1d - np.mean(res_1d)) / max(float(np.std(res_1d)), 1e-12)
                + stats.norm.ppf(u_pit)
            )
        else:
            series_for_acf = (res_1d - np.mean(res_1d)) / max(float(np.std(res_1d)), 1e-12)

        n_obs = len(series_for_acf)
        centered = series_for_acf - np.mean(series_for_acf)
        var0 = float(np.dot(centered, centered)) / float(n_obs)
        if var0 > 1e-12:
            rho1 = float(np.dot(centered[1:], centered[:-1])) / (float(n_obs) * var0)
            rho1 = float(np.clip(rho1, -0.92, 0.92))
            lags = np.abs(np.subtract.outer(np.arange(h), np.arange(h)))
            ar1_mat = rho1**lags

            emp_acf = np.ones(h, dtype=float)
            max_lag = min(h - 1, max(1, n_obs // 3))
            for k in range(1, max_lag + 1):
                rk = float(np.dot(centered[k:], centered[:-k])) / (float(n_obs) * var0)
                # Bartlett window damping for finite-sample stability.
                weight_k = max(0.0, 1.0 - float(k) / float(max(max_lag + 2, h)))
                emp_acf[k] = float(
                    np.clip(weight_k * rk + (1.0 - weight_k) * (rho1**k), -0.92, 0.92)
                )
            for k in range(max_lag + 1, h):
                emp_acf[k] = float(rho1**k)
            toeplitz_corr = _nearest_correlation_matrix(0.5 * emp_acf[lags] + 0.5 * ar1_mat)

    # 2. Check if multi-fold, multi-step OOF matrix is available.
    if (
        oof_df is not None
        and not oof_df.empty
        and {"y_true", "yhat"}.issubset(oof_df.columns)
        and ("fold_id" in oof_df.columns or "cutoff_date" in oof_df.columns)
    ):
        sub = oof_df
        if ts_id is not None and ts_id_col in sub.columns:
            m_ts = sub[ts_id_col].astype(str) == str(ts_id)
            if m_ts.any():
                sub = sub[m_ts]
        if model_type is not None and "model_type" in sub.columns:
            m_mod = sub["model_type"].astype(str) == str(model_type)
            if m_mod.any():
                sub = sub[m_mod]

        fold_col = "fold_id" if "fold_id" in sub.columns else "cutoff_date"
        dcol = (
            "ds"
            if "ds" in sub.columns
            else ("forecast_date" if "forecast_date" in sub.columns else None)
        )
        if dcol is not None and sub[fold_col].nunique() >= 3:
            tmp = sub.sort_values([fold_col, dcol], kind="mergesort").copy()
            tmp["_step"] = tmp.groupby(fold_col, sort=False).cumcount() + 1
            tmp["_res"] = tmp["y_true"].to_numpy(dtype=float) - tmp["yhat"].to_numpy(dtype=float)
            tmp = tmp[tmp["_step"] <= h]
            piv = tmp.pivot_table(index=fold_col, columns="_step", values="_res", aggfunc="mean")
            if piv.shape[0] >= 3 and piv.shape[1] >= 2:
                piv_reindexed = (
                    piv.reindex(columns=range(1, h + 1)).fillna(0.0).to_numpy(dtype=float)
                )
                cov_shrunk, _ = schafer_strimmer_shrinkage(piv_reindexed)
                d_std = np.sqrt(np.maximum(np.diag(cov_shrunk), 1e-12))
                fold_corr = cov_shrunk / np.outer(d_std, d_std)
                fold_corr = _nearest_correlation_matrix(fold_corr)
                alpha_fold = min(0.65, float(piv.shape[0]) / float(piv.shape[0] + h))
                return _nearest_correlation_matrix(
                    alpha_fold * fold_corr + (1.0 - alpha_fold) * toeplitz_corr
                )

    return toeplitz_corr


def _extract_panel_innovation_matrix(
    series_ids: Sequence[str],
    oof_df: pd.DataFrame | None = None,
    history_df: pd.DataFrame | None = None,
    *,
    model_type: str | None = None,
    ts_id_col: str = "ts_id",
) -> np.ndarray | None:
    """Return a ``(T, N)`` matrix of aligned OOF residuals or differenced histories."""
    if oof_df is not None and not oof_df.empty and {"y_true", "yhat"}.issubset(oof_df.columns):
        sub = oof_df
        if model_type is not None and "model_type" in sub.columns:
            m_mod = sub["model_type"].astype(str) == str(model_type)
            if m_mod.any():
                sub = sub[m_mod]
        dcol = (
            "ds"
            if "ds" in sub.columns
            else ("forecast_date" if "forecast_date" in sub.columns else None)
        )
        if dcol is not None and ts_id_col in sub.columns:
            tmp = sub.copy()
            tmp["_res"] = tmp["y_true"].to_numpy(dtype=float) - tmp["yhat"].to_numpy(dtype=float)
            piv = (
                tmp.pivot_table(index=dcol, columns=ts_id_col, values="_res", aggfunc="mean")
                .reindex(columns=list(series_ids))
                .dropna(how="all")
                .fillna(0.0)
            )
            if piv.shape[0] >= 3:
                return piv.to_numpy(dtype=float)

    if history_df is not None and not history_df.empty and ts_id_col in history_df.columns:
        dcol = (
            "ds"
            if "ds" in history_df.columns
            else ("forecast_date" if "forecast_date" in history_df.columns else None)
        )
        ycol = (
            "y"
            if "y" in history_df.columns
            else ("y_true" if "y_true" in history_df.columns else None)
        )
        if dcol is not None and ycol is not None:
            piv_h = (
                history_df.pivot_table(index=dcol, columns=ts_id_col, values=ycol, aggfunc="mean")
                .reindex(columns=list(series_ids))
                .ffill()
                .bfill()
                .fillna(0.0)
            )
            if piv_h.shape[0] >= 4:
                return np.diff(piv_h.to_numpy(dtype=float), axis=0)

    return None


def estimate_low_rank_cross_series_factors(
    series_ids: Sequence[str],
    oof_df: pd.DataFrame | None = None,
    history_df: pd.DataFrame | None = None,
    *,
    model_type: str | None = None,
    ts_id_col: str = "ts_id",
    max_factors: int = DEFAULT_LOW_RANK_FACTORS,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate low-rank cross-series correlation factors ``(L, d)`` in $O(T N K)$ memory.

    Produces factor loadings ``L`` of shape ``(N, K)`` and idiosyncratic standard deviations ``d``
    of shape ``(N,)`` such that the implied correlation matrix ``L @ L.T + diag(d**2)`` has exact
    unit diagonal and strict positive-definiteness without ever materializing an ``(N, N)`` matrix.
    """
    n_series = len(series_ids)
    if n_series <= 1:
        return np.zeros((max(1, n_series), 0), dtype=float), np.ones(max(1, n_series), dtype=float)

    eff_k = max(1, int(max_factors))
    mat = _extract_panel_innovation_matrix(
        series_ids,
        oof_df=oof_df,
        history_df=history_df,
        model_type=model_type,
        ts_id_col=ts_id_col,
    )
    if mat is None or mat.shape[0] < 3:
        return np.zeros((n_series, 0), dtype=float), np.ones(n_series, dtype=float)

    n_obs = int(mat.shape[0])
    centered = mat - np.mean(mat, axis=0, keepdims=True)
    col_std = np.std(centered, axis=0, keepdims=True)
    z_mat = np.where(col_std > 1e-12, centered / np.where(col_std > 1e-12, col_std, 1.0), 0.0)
    z_mat = np.where(np.isfinite(z_mat), z_mat, 0.0)

    # Dual T x T Gram eigendecomposition avoids O(N^2) covariance allocation completely.
    gram_t = (z_mat @ z_mat.T) / float(n_obs)
    gram_t = 0.5 * (gram_t + gram_t.T)
    eigvals, eigvecs = np.linalg.eigh(gram_t)
    order = np.argsort(eigvals)[::-1]
    k_keep = min(eff_k, n_obs, n_series)
    top_vals = np.maximum(eigvals[order[:k_keep]], 0.0)
    valid_mask = top_vals > 1e-10
    if not np.any(valid_mask):
        return np.zeros((n_series, 0), dtype=float), np.ones(n_series, dtype=float)

    top_vals = top_vals[valid_mask]
    top_u = eigvecs[:, order[:k_keep]][:, valid_mask]
    # Singular values of Z / sqrt(T) are sqrt(top_vals); loadings F = Z.T @ U / sqrt(T) = V @ Sigma.
    raw_loadings = (z_mat.T @ top_u) / float(np.sqrt(n_obs))
    # Shrink loadings gently toward independence so diagonal dominance holds in high dimensions.
    shrink_lam = float(np.clip(n_series / float(n_series + 4 * n_obs), 0.15, 0.65))
    loadings = np.sqrt(1.0 - shrink_lam) * raw_loadings
    row_energy = np.sum(loadings**2, axis=1)
    max_communality = 0.95
    over_mask = row_energy > max_communality
    if np.any(over_mask):
        scale = np.sqrt(max_communality / np.maximum(row_energy[over_mask], 1e-12))
        loadings[over_mask] *= scale[:, np.newaxis]
        row_energy = np.sum(loadings**2, axis=1)
    idio_std = np.sqrt(np.maximum(1.0 - row_energy, 1.0 - max_communality))
    return loadings, idio_std


def _estimate_cross_series_correlation(
    series_ids: Sequence[str],
    oof_df: pd.DataFrame | None = None,
    history_df: pd.DataFrame | None = None,
    *,
    model_type: str | None = None,
    ts_id_col: str = "ts_id",
    max_dense_series: int = DEFAULT_MAX_DENSE_SERIES,
) -> np.ndarray:
    """Estimate the $N \\times N$ SPD cross-series residual correlation matrix $\\Sigma_N$."""
    n_series = len(series_ids)
    if max_dense_series < 1:
        raise ConfigError(f"max_dense_series must be >= 1, got {max_dense_series!r}")
    if n_series > max_dense_series:
        raise ConfigError(
            f"Dense cross-series correlation matrix ({n_series}x{n_series}) exceeds "
            f"max_dense_series={max_dense_series}. Use estimate_low_rank_cross_series_factors() "
            f"or sample_trajectories(..., max_dense_series={max_dense_series}) for O(T*N*K) "
            f"low-rank factor fallback."
        )
    if n_series <= 1:
        return np.ones((max(1, n_series), max(1, n_series)), dtype=float)

    mat = _extract_panel_innovation_matrix(
        series_ids,
        oof_df=oof_df,
        history_df=history_df,
        model_type=model_type,
        ts_id_col=ts_id_col,
    )
    if mat is not None and mat.shape[0] >= 3:
        cov_n, _ = schafer_strimmer_shrinkage(mat)
        std_n = np.sqrt(np.maximum(np.diag(cov_n), 1e-12))
        corr_n = cov_n / np.outer(std_n, std_n)
        return _nearest_correlation_matrix(corr_n)

    return np.eye(n_series, dtype=float)


def _resolve_similarity_shrinkage_weight(
    n_series: int,
    n_samples: int,
    weight: float | Literal["auto"] = "auto",
) -> float:
    """Resolve the convex similarity shrinkage weight $\\lambda_{\\text{sim}} \\in [0, 1]$."""
    if isinstance(weight, str):
        if weight != "auto":
            raise ConfigError(
                f"similarity_weight must be 'auto' or a float in [0.0, 1.0], got {weight!r}"
            )
        n_s = max(1, int(n_series))
        t_obs = max(0, int(n_samples))
        lam = float(np.clip(n_s / float(n_s + 2 * t_obs), 0.10, 0.75))
        if t_obs < 3:
            lam = max(lam, 0.50)
        return lam

    if isinstance(weight, bool) or not isinstance(weight, (int, float, np.number)):
        raise ConfigError(
            f"similarity_weight must be 'auto' or a float in [0.0, 1.0], got {weight!r}"
        )
    w_val = float(weight)
    if not np.isfinite(w_val) or w_val < 0.0 or w_val > 1.0:
        raise ConfigError(f"similarity_weight must be in [0.0, 1.0], got {weight!r}")
    return w_val


def shrink_correlation_toward_similarity(
    emp_corr: np.ndarray,
    sim_matrix: np.ndarray | pd.DataFrame,
    *,
    n_samples: int = 0,
    weight: float | Literal["auto"] = "auto",
    series_ids: Sequence[str] | None = None,
) -> np.ndarray:
    """Shrink an empirical $(N, N)$ correlation matrix toward a trajectory similarity prior.

    Computes
    $$R_{\\text{reg}} = \\text{NearestPSD}\\!\\big((1 - \\lambda_{\\text{sim}})\\,
    \\hat{R}_{\\text{emp}} + \\lambda_{\\text{sim}}\\,\\text{NearestPSD}(S_{\\text{sim}})\\big)$$
    where $\\lambda_{\\text{sim}} = \\text{clip}(N / (N + 2 T_{\\text{OOF}}), 0.10, 0.75)$ (with a
    minimum floor of $0.50$ when $T_{\\text{OOF}} < 3$) when ``weight="auto"``.
    """
    emp_arr = np.asarray(emp_corr, dtype=float)
    if emp_arr.ndim != 2 or emp_arr.shape[0] != emp_arr.shape[1]:
        raise ConfigError(f"emp_corr must be a square 2D matrix, got shape {emp_arr.shape}")
    n_series = int(emp_arr.shape[0])
    if n_series <= 1:
        return np.ones((max(1, n_series), max(1, n_series)), dtype=float)

    if isinstance(sim_matrix, pd.DataFrame):
        if series_ids is not None:
            aligned_df = sim_matrix.reindex(index=list(series_ids), columns=list(series_ids))
            sim_arr = aligned_df.to_numpy(dtype=float).copy()
            nan_mask = ~np.isfinite(sim_arr)
            sim_arr[nan_mask] = 0.0
            np.fill_diagonal(sim_arr, 1.0)
        else:
            sim_arr = sim_matrix.to_numpy(dtype=float).copy()
    else:
        sim_arr = np.asarray(sim_matrix, dtype=float).copy()

    if sim_arr.shape != (n_series, n_series):
        raise ConfigError(
            f"sim_matrix shape {sim_arr.shape} does not match emp_corr shape {(n_series, n_series)}"
        )

    lam = _resolve_similarity_shrinkage_weight(n_series, n_samples, weight)
    emp_psd = _nearest_correlation_matrix(emp_arr)
    if lam <= 0.0:
        return emp_psd
    sim_psd = _nearest_correlation_matrix(sim_arr)
    if lam >= 1.0:
        return sim_psd
    blended = (1.0 - lam) * emp_psd + lam * sim_psd
    return _nearest_correlation_matrix(blended)


nearest_correlation_matrix = _nearest_correlation_matrix
randomized_pit = _randomized_pit
extract_residual_series = _extract_residual_series
select_copula_type = _select_copula_type
estimate_horizon_correlation = _estimate_horizon_correlation
estimate_cross_series_correlation = _estimate_cross_series_correlation
resolve_similarity_shrinkage_weight = _resolve_similarity_shrinkage_weight
