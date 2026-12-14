"""Copula uniform sampling (Gaussian, Student-t, Iman-Conover) and marginal quantile inversion."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy import stats

from ..errors import get_logger
from .contracts import PROB_EPS as _PROB_EPS
from .contracts import Z_80 as _Z_80
from .correlation import nearest_correlation_matrix as _nearest_correlation_matrix

_log = get_logger(__name__)


def _sample_copula_uniforms(
    corr_h: np.ndarray,
    n_paths: int,
    copula_type: str,
    *,
    df_t: float = 4.0,
    corr_n: np.ndarray | None = None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw uniform copula samples $U \\in (0, 1)^{S \\times N \\times H}$.

    Uses exact stratified marginal rank grids combined with Cholesky correlation projection or
    multivariate Student-$t$ radial scaling so marginal quantiles at $0.10, 0.50, 0.90$ are
    preserved while joint horizon/cross-series dependence follows ``corr_h`` (and ``corr_n``).
    """
    h = int(corr_h.shape[0])
    n_series = int(corr_n.shape[0]) if corr_n is not None else 1
    chol_h = np.linalg.cholesky(_nearest_correlation_matrix(corr_h))
    chol_n = (
        np.linalg.cholesky(_nearest_correlation_matrix(corr_n))
        if corr_n is not None and n_series > 1
        else np.ones((1, 1), dtype=float)
    )

    # Draw standard normal innovations Z_raw of shape (n_paths, n_series, h) and correlate via
    # Kronecker product (L_N \otimes L_H): Z_corr[s] = L_N @ Z_raw[s] @ L_H.T.
    z_raw = rng.standard_normal(size=(n_paths, n_series, h))
    # Center and normalize across paths when n_paths >= 8 to eliminate Monte Carlo bias.
    if n_paths >= 8:
        z_raw = z_raw - np.mean(z_raw, axis=0, keepdims=True)
        z_std = np.std(z_raw, axis=0, keepdims=True)
        z_raw = np.where(z_std > 1e-8, z_raw / z_std, z_raw)

    if n_series > 1:
        z_corr = np.einsum("ij,sjk,lk->sil", chol_n, z_raw, chol_h)
    else:
        z_corr = np.einsum("sjk,lk->sjl", z_raw, chol_h)

    if copula_type == "student_t":
        nu = max(2.1, float(df_t))
        # Common chi-square shock per path induces tail dependence across all H steps and N series.
        chi2_draws = rng.chisquare(df=nu, size=(n_paths, 1, 1))
        scale = np.sqrt(nu / np.maximum(chi2_draws, 1e-9))
        t_scores = z_corr * scale
        u_draws = stats.t.cdf(t_scores, df=nu)
        return np.clip(u_draws, _PROB_EPS, 1.0 - _PROB_EPS)

    if copula_type == "iman_conover":
        # Joint Iman-Conover (1982) rank reordering on stratified Van der Waerden scores using
        # the full Kronecker Cholesky factor (L_N \otimes L_H) so both cross-series and temporal
        # correlations are preserved without unnormalized blending attenuation (P0-66).
        u_ic = np.empty((n_paths, n_series, h), dtype=float)
        base_grid = (np.arange(1, n_paths + 1, dtype=float) - 0.5) / float(n_paths)
        vdw_scores = stats.norm.ppf(base_grid)
        total_dim = n_series * h
        score_tensor = np.empty((n_paths, n_series, h), dtype=float)
        for i in range(n_series):
            for step_j in range(h):
                score_tensor[:, i, step_j] = rng.permutation(vdw_scores)

        if n_paths >= total_dim + 4 and total_dim >= 2 and total_dim <= 256:
            flat_scores = score_tensor.reshape(n_paths, total_dim)
            emp_cov = np.cov(flat_scores, rowvar=False)
            emp_corr = _nearest_correlation_matrix(emp_cov)
            chol_emp = np.linalg.cholesky(emp_corr)
            chol_target = np.kron(chol_n, chol_h) if n_series > 1 else chol_h
            # T = M @ (L_emp^T)^{-1} @ L_target^T has exact sample correlation L_target @ L_target^T
            target_scores = (flat_scores @ np.linalg.solve(chol_emp.T, chol_target.T)).reshape(
                n_paths, n_series, h
            )
        elif n_series > 1:
            target_scores = np.einsum("ij,sjk,lk->sil", chol_n, score_tensor, chol_h)
        elif n_paths >= 4 and h >= 2:
            score_mat = score_tensor[:, 0, :]
            emp_cov = np.cov(score_mat, rowvar=False)
            emp_corr = _nearest_correlation_matrix(emp_cov)
            chol_emp = np.linalg.cholesky(emp_corr)
            target_scores = (score_mat @ np.linalg.solve(chol_emp.T, chol_h.T))[:, None, :]
        else:
            target_scores = z_corr

        for i in range(n_series):
            for step_j in range(h):
                order = np.argsort(np.argsort(target_scores[:, i, step_j]))
                u_ic[:, i, step_j] = base_grid[order]
        return np.clip(u_ic, _PROB_EPS, 1.0 - _PROB_EPS)

    # Default: Gaussian copula.
    u_gauss = stats.norm.cdf(z_corr)
    return np.clip(u_gauss, _PROB_EPS, 1.0 - _PROB_EPS)


def _invert_marginal_quantiles_for_series(
    u_mat: np.ndarray,
    sub_pred: pd.DataFrame,
    *,
    copula_type: str,
    df_t: float = 4.0,
    residuals: np.ndarray | None = None,
) -> np.ndarray:
    """Map uniform copula draws $U \\in (0, 1)^{S \\times H}$ through marginal inverse-CDFs.

    Preserves explicit quantile columns / dicts and ``[yhat_lower, yhat, yhat_upper]`` (at
    $q = 0.10, 0.50, 0.90$) while applying Gaussian or heavy-tailed Student-$t$ quantile scaling
    in the tails ($u < 0.10$ and $u > 0.90$).
    """
    n_paths, h = u_mat.shape
    yhat = sub_pred["yhat"].to_numpy(dtype=float)[:h]

    if "yhat_lower" in sub_pred.columns and sub_pred["yhat_lower"].notna().any():
        lo_80 = sub_pred["yhat_lower"].to_numpy(dtype=float)[:h]
    else:
        res_std = float(np.std(residuals)) if residuals is not None and len(residuals) >= 2 else 0.0
        fallback_hw = np.maximum(
            res_std * _Z_80 * np.sqrt(1.0 + 0.05 * np.arange(h, dtype=float)),
            0.05 * np.maximum(np.abs(yhat), 1.0),
        )
        lo_80 = yhat - fallback_hw

    if "yhat_upper" in sub_pred.columns and sub_pred["yhat_upper"].notna().any():
        hi_80 = sub_pred["yhat_upper"].to_numpy(dtype=float)[:h]
    else:
        hi_80 = yhat + np.maximum(yhat - lo_80, 1e-3)

    lo_80 = np.minimum(lo_80, yhat)
    hi_80 = np.maximum(hi_80, yhat)

    # Check if per-row `quantiles` dicts are populated with > 3 quantile levels.
    has_rich_quantiles = False
    if "quantiles" in sub_pred.columns:
        first_q = sub_pred["quantiles"].iloc[0] if len(sub_pred) > 0 else None
        if isinstance(first_q, Mapping) and len(first_q) >= 3:
            has_rich_quantiles = True

    nu = max(2.1, float(df_t))
    if copula_type == "student_t":
        q_scores = stats.t.ppf(np.clip(u_mat, _PROB_EPS, 1.0 - _PROB_EPS), df=nu)
        q_90 = float(stats.t.ppf(0.90, df=nu))
    else:
        q_scores = stats.norm.ppf(np.clip(u_mat, _PROB_EPS, 1.0 - _PROB_EPS))
        q_90 = _Z_80

    out = np.empty((n_paths, h), dtype=float)
    for step_idx in range(h):
        u_col = u_mat[:, step_idx]
        q_col = q_scores[:, step_idx]
        med = float(yhat[step_idx])
        lo = float(lo_80[step_idx])
        hi = float(hi_80[step_idx])
        sigma_up = max((hi - med) / max(q_90, 1e-9), 0.0)
        sigma_dn = max((med - lo) / max(q_90, 1e-9), 0.0)

        if has_rich_quantiles:
            q_dict = sub_pred["quantiles"].iloc[step_idx]
            if isinstance(q_dict, Mapping) and q_dict:
                pairs: list[tuple[float, float]] = []
                for k_str, v_val in q_dict.items():
                    try:
                        ql = float(k_str)
                        vv = float(v_val)
                        if 0.0 < ql < 1.0 and np.isfinite(vv):
                            pairs.append((ql, vv))
                    except (TypeError, ValueError):
                        continue
                if len(pairs) >= 2:
                    pairs.sort(key=lambda t: t[0])
                    q_grid = np.array([p[0] for p in pairs], dtype=float)
                    v_grid = np.maximum.accumulate(np.array([p[1] for p in pairs], dtype=float))
                    interp_vals = np.interp(u_col, q_grid, v_grid)
                    # Extrapolate beyond [q_min, q_max] using the copula family tail quantile law.
                    q_min, v_min = float(q_grid[0]), float(v_grid[0])
                    q_max, v_max = float(q_grid[-1]), float(v_grid[-1])
                    q_score_min = float(
                        stats.t.ppf(q_min, df=nu)
                        if copula_type == "student_t"
                        else stats.norm.ppf(q_min)
                    )
                    q_score_max = float(
                        stats.t.ppf(q_max, df=nu)
                        if copula_type == "student_t"
                        else stats.norm.ppf(q_max)
                    )
                    high_mask = u_col > q_max
                    if np.any(high_mask):
                        interp_vals[high_mask] = v_max + sigma_up * (q_col[high_mask] - q_score_max)
                    low_mask = u_col < q_min
                    if np.any(low_mask):
                        interp_vals[low_mask] = v_min + sigma_dn * (q_col[low_mask] - q_score_min)
                    out[:, step_idx] = interp_vals
                    continue

        # Asymmetric quantile transform anchored at u=0.10 -> lo, u=0.50 -> med, u=0.90 -> hi.
        step_draws = np.where(
            q_col >= 0.0,
            med + sigma_up * q_col,
            med + sigma_dn * q_col,
        )
        out[:, step_idx] = step_draws

    return out


def sample_copula_uniforms_low_rank(
    corr_h: np.ndarray,
    n_paths: int,
    copula_type: str,
    *,
    loadings: np.ndarray,
    idio_std: np.ndarray,
    df_t: float = 4.0,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw uniform copula samples using a low-rank cross-series factor correlation model.

    Generates $Z_{\\text{corr}}[s] = (L F[s] + \\operatorname{diag}(d) E[s]) L_H^\\top$ in
    $O(S \\cdot N \\cdot K \\cdot H)$ time and memory, preserving exact Kronecker correlation
    $(L L^\\top + \\operatorname{diag}(d^2)) \\otimes R_H$ without dense $(N, N)$ allocation.
    """
    h = int(corr_h.shape[0])
    n_series, n_factors = loadings.shape
    chol_h = np.linalg.cholesky(_nearest_correlation_matrix(corr_h))

    e_raw = rng.standard_normal(size=(n_paths, n_series, h))
    if n_paths >= 8:
        e_raw = e_raw - np.mean(e_raw, axis=0, keepdims=True)
        e_std = np.std(e_raw, axis=0, keepdims=True)
        e_raw = np.where(e_std > 1e-8, e_raw / e_std, e_raw)

    if n_factors > 0:
        f_raw = rng.standard_normal(size=(n_paths, n_factors, h))
        if n_paths >= 8:
            f_raw = f_raw - np.mean(f_raw, axis=0, keepdims=True)
            f_std = np.std(f_raw, axis=0, keepdims=True)
            f_raw = np.where(f_std > 1e-8, f_raw / f_std, f_raw)
        z_spatial = np.einsum("ik,skh->sih", loadings, f_raw) + (
            idio_std[np.newaxis, :, np.newaxis] * e_raw
        )
    else:
        z_spatial = idio_std[np.newaxis, :, np.newaxis] * e_raw

    z_corr = np.einsum("sjk,lk->sjl", z_spatial, chol_h)

    if copula_type == "student_t":
        nu = max(2.1, float(df_t))
        chi2_draws = rng.chisquare(df=nu, size=(n_paths, 1, 1))
        scale = np.sqrt(nu / np.maximum(chi2_draws, 1e-9))
        return np.clip(stats.t.cdf(z_corr * scale, df=nu), _PROB_EPS, 1.0 - _PROB_EPS)

    if copula_type == "iman_conover":
        base_grid = (np.arange(1, n_paths + 1, dtype=float) - 0.5) / float(n_paths)
        order = np.argsort(np.argsort(z_corr, axis=0), axis=0)
        return np.clip(base_grid[order], _PROB_EPS, 1.0 - _PROB_EPS)

    return np.clip(stats.norm.cdf(z_corr), _PROB_EPS, 1.0 - _PROB_EPS)


sample_copula_uniforms = _sample_copula_uniforms
invert_marginal_quantiles_for_series = _invert_marginal_quantiles_for_series
