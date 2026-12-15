"""Schafer-Strimmer covariance shrinkage, scale-invariant SPD regularization, and residual "
"matrices."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

VAR_FLOOR: float = 1e-8
_VAR_FLOOR = VAR_FLOOR


def regularize_spd(w_mat: np.ndarray, *, rel_floor: float = 1e-8) -> np.ndarray:
    """Return a symmetric positive-definite copy of ``w_mat`` with scale-invariant jitter."""
    w_sym = 0.5 * (np.asarray(w_mat, dtype=float) + np.asarray(w_mat, dtype=float).T)
    n = w_sym.shape[0]
    if n == 0:
        return w_sym
    scale = max(float(np.trace(w_sym)) / max(1, n), 1e-30)
    w_norm = w_sym / scale
    eigvals, eigvecs = np.linalg.eigh(w_norm)
    floored = np.maximum(eigvals, rel_floor)
    w_spd = (eigvecs * floored[np.newaxis, :]) @ eigvecs.T
    return (0.5 * (w_spd + w_spd.T)) * scale


def solve_mint_projection(s_mat: np.ndarray, w_mat: np.ndarray) -> np.ndarray:
    r"""Solve scale-invariant MinT $G = (S^\top W^{-1} S)^{-1} S^\top W^{-1}$ cleanly.

    Normalizes ``w_mat`` by its mean diagonal scale $s_W = \max(\text{tr}(W)/n, 10^{-30})$
    because $G$ is algebraically invariant to positive scalar rescaling of $W$. This
    eliminates 50%–99% forecast shrinkage on large-magnitude revenue series ($y \sim 10^6$)
    and weight distortion on small-magnitude rate/share series ($y \sim 10^{-4}$).
    """
    n_nodes, n_bottom = s_mat.shape
    scale = max(float(np.trace(w_mat)) / max(1, n_nodes), 1e-30)
    w_norm = np.asarray(w_mat, dtype=float) / scale
    w_reg = w_norm + 1e-8 * np.eye(n_nodes, dtype=float)
    try:
        winv_s = np.linalg.solve(w_reg, s_mat)
    except np.linalg.LinAlgError:
        w_spd = regularize_spd(w_norm, rel_floor=1e-6)
        winv_s = np.linalg.solve(w_spd, s_mat)
    st_winv_s = s_mat.T @ winv_s
    try:
        return np.linalg.solve(st_winv_s, winv_s.T)
    except np.linalg.LinAlgError:
        st_scale = max(float(np.trace(st_winv_s)) / max(1, n_bottom), 1e-30)
        try:
            return np.linalg.solve(
                st_winv_s + (1e-10 * st_scale) * np.eye(n_bottom, dtype=float),
                winv_s.T,
            )
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(st_winv_s, winv_s.T, rcond=None)[0]


def schafer_strimmer_shrinkage(residuals: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute the Schäfer-Strimmer (2005) shrinkage covariance matrix and shrinkage intensity.

    Given a residual matrix ``E`` of shape ``(T, n)`` (rows = time points, columns = series),
    shrinks the sample covariance ``W_hat = (E.T @ E) / T`` toward its diagonal variance target
    ``W_diag = diag(diag(W_hat))``:

        ``W_shrink = lambda_D * W_diag + (1 - lambda_D) * W_hat``

    where the analytical shrinkage intensity ``lambda_D in [0, 1]`` is estimated from the sample
    correlations ``r_ij`` of the standardized residuals (Wickramasuriya et al. 2019, §2.4).
    """
    e = np.asarray(residuals, dtype=float)
    if e.ndim != 2:
        raise ValueError(f"residuals must be a 2-D array of shape (T, n), got shape {e.shape}")
    n_obs, n_series = e.shape
    if n_obs == 0:
        return np.eye(n_series, dtype=float), 1.0

    # Replace any non-finite residual entries with 0.0 (unobserved dates in ragged panels).
    e_clean = np.where(np.isfinite(e), e, 0.0)
    w_sample = (e_clean.T @ e_clean) / max(1, n_obs)
    diag_var = np.maximum(np.diag(w_sample), _VAR_FLOOR)
    w_diag = np.diag(diag_var)

    if n_obs <= 2 or n_series <= 1:
        return w_diag, 1.0

    std = np.sqrt(diag_var)
    z = e_clean / std[np.newaxis, :]
    # Sample correlation matrix R = (Z.T @ Z) / T and pairwise products w_k = z_{k,i} * z_{k,j}.
    corr = (z.T @ z) / n_obs
    np.fill_diagonal(corr, 1.0)

    # Analytical sum_{i != j} Var(r_ij) without materializing a (T, n, n) tensor:
    # sum_{t} (z_{t,i} z_{t,j} - r_ij)^2 = sum_t z_{t,i}^2 z_{t,j}^2 - T * r_ij^2.
    z2 = z**2
    sum_z2_prod = z2.T @ z2
    sum_sq_dev = np.maximum(0.0, sum_z2_prod - n_obs * (corr**2))
    var_r = (n_obs / ((n_obs - 1.0) ** 3)) * sum_sq_dev

    off_diag = ~np.eye(n_series, dtype=bool)
    num = float(var_r[off_diag].sum())
    den = float((corr[off_diag] ** 2).sum())
    lam = 1.0 if den <= 1e-12 else float(np.clip(num / den, 0.0, 1.0))

    w_shrink = lam * w_diag + (1.0 - lam) * w_sample
    # Guarantee strict diagonal positivity.
    idx = np.arange(n_series)
    w_shrink[idx, idx] = np.maximum(w_shrink[idx, idx], _VAR_FLOOR)
    return w_shrink, lam


def residual_matrix(
    residuals_df: pd.DataFrame | None,
    node_ids: Sequence[str],
    *,
    date_col: str = "forecast_date",
    ts_id_col: str = "ts_id",
) -> np.ndarray | None:
    """Pivot a residual/OOF DataFrame into a ``(T, n_nodes)`` matrix aligned to ``node_ids``."""
    if residuals_df is None or residuals_df.empty:
        return None
    df = residuals_df.copy()
    if "residual" not in df.columns:
        if {"y_true", "yhat"}.issubset(df.columns):
            df["residual"] = df["y_true"].astype(float) - df["yhat"].astype(float)
        else:
            return None
    dcol = date_col if date_col in df.columns else ("ds" if "ds" in df.columns else None)
    if dcol is None:
        return None
    index_cols = ["cutoff_date", dcol] if "cutoff_date" in df.columns else [dcol]
    wide = (
        df.pivot_table(index=index_cols, columns=ts_id_col, values="residual", aggfunc="mean")
        .reindex(columns=list(node_ids))
        .dropna(how="all")
    )
    if wide.empty:
        return None
    return wide.fillna(0.0).to_numpy(dtype=float)


_residual_matrix = residual_matrix
