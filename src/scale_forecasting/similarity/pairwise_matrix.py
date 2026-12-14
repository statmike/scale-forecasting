"""Spectral 2D embedding, canopy Nystrom approximation, and multi-lens similarity matrix engine."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from scipy.spatial import distance as sp_distance

from ..config_literals import SimilarityMethod

if TYPE_CHECKING:
    from ..config_schema import RunConfig
from ..errors import get_logger
from .contracts import (
    SimilarityMatrixResult,
)
from .contracts import (
    resolve_similarity_method as _resolve_similarity_method,
)
from .kernels import (
    extract_panel_series as _extract_panel_series,
)
from .kernels import (
    project_to_psd_similarity as _project_to_psd_similarity,
)
from .kernels import (
    resolve_cols as _resolve_cols,
)
from .lenses_trajectory import (
    compute_elastic_dtw_matrix as _compute_elastic_dtw_matrix,
)
from .lenses_trajectory import (
    compute_minirocket_embeddings_and_matrix as _compute_minirocket_embeddings_and_matrix,
)
from .lenses_trajectory import (
    compute_physics_attractor_matrix as _compute_physics_attractor_matrix,
)
from .lenses_trajectory import (
    compute_spectral_phase_matrix as _compute_spectral_phase_matrix,
)
from .lenses_trajectory import (
    compute_structural_signature_matrix as _compute_structural_signature_matrix,
)
from .lenses_trajectory import (
    extract_foundation_embeddings,
)
from .multimodal import (
    compute_hierarchy_lca_matrix as _compute_hierarchy_lca_matrix,
)
from .multimodal import (
    compute_semantic_similarity_matrix as _compute_semantic_similarity_matrix,
)
from .multimodal import (
    count_valid_panel_obs as _count_valid_panel_obs,
)
from .multimodal import (
    extract_series_metadata as _extract_series_metadata,
)
from .multimodal import (
    normalize_col_list as _normalize_col_list,
)

_log = get_logger(__name__)


def _spectral_2d_coords(sim_mat: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Project an :math:`(N \\times N)` PSD similarity matrix into deterministic 2D coordinates."""
    n = sim_mat.shape[0]
    k = max(2, int(n_components))
    if n == 0:
        return np.zeros((0, k), dtype=np.float64)
    if n == 1:
        return np.zeros((1, k), dtype=np.float64)
    if n == 2:
        d01 = float(math.sqrt(max(0.0, 1.0 - sim_mat[0, 1])))
        coords = np.zeros((2, k), dtype=np.float64)
        coords[0, 0] = -0.5 * d01
        coords[1, 0] = 0.5 * d01
        return coords

    # Double-centered kernel PCA / classical MDS on S
    h_mat = np.eye(n, dtype=np.float64) - np.full((n, n), 1.0 / float(n), dtype=np.float64)
    centered = h_mat @ sim_mat @ h_mat
    centered = 0.5 * (centered + centered.T)
    eigvals, eigvecs = np.linalg.eigh(centered)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    coords = np.zeros((n, k), dtype=np.float64)
    n_avail = min(k, eigvecs.shape[1])
    for c in range(n_avail):
        vec = eigvecs[:, c] * math.sqrt(float(eigvals[c]))
        # Deterministic sign canonicalization: largest-magnitude entry is positive
        max_idx = int(np.argmax(np.abs(vec)))
        if vec[max_idx] < 0.0:
            vec = -vec
        coords[:, c] = vec
    return coords


# ---------------------------------------------------------------------------
# Public Function 1: embed_series_df
# ---------------------------------------------------------------------------


def embed_series_df(
    panel_df: pd.DataFrame,
    *,
    cfg: RunConfig | None = None,
    method: str = "hybrid",
    n_components: int = 2,
    text_cols: Sequence[str] | str | None = None,
    embedding_col: str | None = None,
    attribute_cols: Sequence[str] | None = None,
    hierarchy_cols: Sequence[str] | None = None,
    within_hierarchy_level: str | Sequence[str] | None = None,
    semantic_weight: float | Literal["auto"] = "auto",
    hierarchy_weight: float | Literal["auto"] = "auto",
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    allow_fallback: bool = True,
    **kwargs: Any,
) -> pd.DataFrame:
    """Compute per-series physical & econometric invariants and low-dimensional embedding
    coordinates.

    Returns a DataFrame with one row per ``ts_id`` containing dynamical invariants
    (``lyapunov_exp``, ``hurst_exp``, ``perm_entropy``, ``sample_entropy``, ``ou_damping_rate``,
    ``dominant_period``, ``kuramoto_sync_mean``), structural statistics (``trend_strength``,
    ``seasonal_strength``, ``spectral_entropy``, ``adi_log``, ``cv2_log``, ``skewness``,
    ``kurtosis``, ``arch_volatility``, ``zero_fraction``), 2D coordinates (``embed_x``,
    ``embed_y``), ``embedding_json``, and ``embedding_backend_used``.
    """
    canon_method = _resolve_similarity_method(method)
    res = compute_similarity_matrix(
        panel_df,
        cfg=cfg,
        method=canon_method,
        n_components=n_components,
        text_cols=text_cols,
        embedding_col=embedding_col,
        attribute_cols=attribute_cols,
        hierarchy_cols=hierarchy_cols,
        within_hierarchy_level=within_hierarchy_level,
        semantic_weight=semantic_weight,
        hierarchy_weight=hierarchy_weight,
        ts_id_col=ts_id_col,
        date_col=date_col,
        target_col=target_col,
        allow_fallback=allow_fallback,
        **kwargs,
    )
    return res.embeddings_df.copy()


# ---------------------------------------------------------------------------
# Public Function 2: compute_similarity_matrix
# ---------------------------------------------------------------------------


def _compute_canopy_similarity_matrix(
    panel_df: pd.DataFrame,
    *,
    cfg: RunConfig | None = None,
    canon_method: SimilarityMethod = "hybrid",
    top_k: int = 10,
    n_components: int = 2,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    embed_cols: list[str],
    pair_cols: list[str],
) -> SimilarityMatrixResult:
    """Fast :math:`O(N \\cdot K)` vectorized canopy / medoid-anchor similarity for large panels
    (:math:`N > 2500` series) without allocating an :math:`O(N^2)` dense matrix.
    """
    ts_id_col, date_col, target_col = _resolve_cols(panel_df, cfg, ts_id_col, date_col, target_col)
    if target_col not in panel_df.columns:
        for fallback in ("y", "yhat", "value", "target"):
            if fallback in panel_df.columns:
                target_col = fallback
                break
        else:
            raise ValueError(f"Target column {target_col!r} not found in DataFrame.")

    ts_col_vals = panel_df[ts_id_col].to_numpy()
    y_raw = pd.to_numeric(panel_df[target_col], errors="coerce").to_numpy(dtype=np.float64)
    y_raw = np.nan_to_num(y_raw, nan=0.0, posinf=0.0, neginf=0.0)
    total_rows = int(y_raw.size)

    # Fast path for contiguous equal-length panels (zero 2.4M-element string copy or lexsort)
    first_id = ts_col_vals[0]
    t_first = int(np.argmax(ts_col_vals[: min(total_rows, 512)] != first_id))
    if t_first == 0:
        t_first = total_rows
    if (
        1 <= t_first <= 64
        and total_rows % t_first == 0
        and np.array_equal(ts_col_vals[::t_first], ts_col_vals[t_first - 1 :: t_first])
    ):
        block_ids = ts_col_vals[::t_first].astype(str)
        block_order = np.argsort(block_ids, kind="mergesort")
        series_ids = [str(s) for s in block_ids[block_order]]
        n = len(series_ids)
        t_win = t_first
        y_mat = y_raw.reshape(n, t_win)[block_order]
    else:
        ts_raw = ts_col_vals.astype(str)
        if date_col in panel_df.columns:
            ds_raw = panel_df[date_col].to_numpy()
            order = np.lexsort((ds_raw, ts_raw))
        else:
            order = np.argsort(ts_raw, kind="mergesort")
        ts_sorted = ts_raw[order]
        y_sorted = y_raw[order]

        uniq_ids, start_idx, counts = np.unique(ts_sorted, return_index=True, return_counts=True)
        n = int(uniq_ids.size)
        series_ids = [str(s) for s in uniq_ids]
        t_win = min(64, max(4, int(np.median(counts))))

        if np.all(counts == counts[0]) and int(counts[0]) <= 64:
            t_win = int(counts[0])
            y_mat = y_sorted.reshape(n, t_win)
        else:
            y_mat = np.zeros((n, t_win), dtype=np.float64)
            x_dst = np.linspace(0.0, 1.0, t_win)
            for i in range(n):
                seg = y_sorted[start_idx[i] : start_idx[i] + counts[i]]
                if seg.size == t_win:
                    y_mat[i] = seg
                elif seg.size > t_win:
                    y_mat[i] = seg[-t_win:]
                elif seg.size >= 2:
                    y_mat[i] = np.interp(x_dst, np.linspace(0.0, 1.0, seg.size), seg)
                elif seg.size == 1:
                    y_mat[i] = seg[0]

    # Vectorized per-series invariants across (N, T)
    mu = np.mean(y_mat, axis=1, keepdims=True)
    sd = np.std(y_mat, axis=1, keepdims=True)
    flat_mask = (sd.reshape(-1) < 1e-12) | ~np.isfinite(sd.reshape(-1))
    safe_sd = np.where(sd < 1e-12, 1.0, sd)
    z_mat = np.where(flat_mask[:, None], 0.0, (y_mat - mu) / safe_sd)

    dz = np.diff(z_mat, axis=1)
    d2z = np.diff(dz, axis=1) if dz.shape[1] >= 2 else np.zeros((n, 1), dtype=np.float64)
    vel_std = np.where(flat_mask, 0.0, np.std(dz, axis=1))
    acc_std = np.where(flat_mask, 0.0, np.std(d2z, axis=1))
    del dz, d2z, acc_std

    # Lag-1 autocorrelation & Ornstein-Uhlenbeck damping rate
    phi1 = np.sum(z_mat[:, :-1] * z_mat[:, 1:], axis=1) / max(float(t_win - 1), 1.0)
    phi1_c = np.clip(phi1, 0.02, 0.999)
    ou_kappa = np.where(flat_mask | (phi1 >= 0.999), 0.0, np.clip(-np.log(phi1_c), 0.0, 4.0))

    # Rescaled-range Hurst exponent
    cum_dev = np.cumsum(z_mat, axis=1)
    r_range = np.max(cum_dev, axis=1) - np.min(cum_dev, axis=1)
    del cum_dev
    hurst_exp = np.where(
        flat_mask,
        0.5,
        np.clip(np.log(np.maximum(r_range, 1.0)) / max(math.log(float(t_win)), 1.0), 0.05, 0.99),
    )

    # Trend strength via correlation with linear time index
    t_vec = np.arange(t_win, dtype=np.float64)
    t_norm = (t_vec - np.mean(t_vec)) / max(float(np.std(t_vec)), 1e-9)
    r_trend = (z_mat @ t_norm) / float(t_win)
    trend_strength = np.where(flat_mask, 0.0, np.clip(r_trend**2, 0.0, 1.0))

    # Vectorized FFT power spectrum for dominant period, seasonal strength & spectral entropy
    fft_vals = np.fft.rfft(z_mat * np.hanning(t_win)[None, :], axis=1)
    power = np.abs(fft_vals) ** 2
    del fft_vals
    if power.shape[1] > 1:
        power[:, 0] = 0.0
    p_sum = np.sum(power, axis=1, keepdims=True)
    safe_p_sum = np.where(p_sum <= 1e-12, 1.0, p_sum)
    psd_prob = np.where(
        p_sum <= 1e-12,
        1.0 / max(float(power.shape[1]), 1.0),
        np.maximum(power / safe_p_sum, 1e-12),
    )
    psd_prob = psd_prob / np.sum(psd_prob, axis=1, keepdims=True)
    spec_ent = np.where(
        flat_mask,
        0.0,
        np.clip(
            -np.sum(psd_prob * np.log(np.maximum(psd_prob, 1e-12)), axis=1)
            / max(math.log(float(power.shape[1])), 1.0),
            0.0,
            1.0,
        ),
    )
    if power.shape[1] > 1:
        peak_idx = np.argmax(power[:, 1:], axis=1) + 1
        freqs = np.fft.rfftfreq(t_win)
        peak_f = np.maximum(freqs[peak_idx], 1e-6)
        dom_period = np.where(flat_mask, 1.0, np.clip(np.round(1.0 / peak_f, 2), 1.0, float(t_win)))
        seas_strength = np.where(
            flat_mask, 0.0, np.clip(np.max(psd_prob[:, 1:], axis=1) * 2.5, 0.0, 1.0)
        )
    else:
        dom_period = np.ones(n, dtype=np.float64)
        seas_strength = np.zeros(n, dtype=np.float64)
    del power, psd_prob, p_sum, safe_p_sum

    zero_frac = np.mean(np.abs(y_mat) < 1e-9, axis=1)
    adi_log = np.log1p(1.0 / np.maximum(1.0 - zero_frac, 1e-3) - 1.0)
    pos_mean = np.maximum(np.mean(np.abs(y_mat), axis=1), 1e-6)
    del y_mat
    cv2_log = np.where(flat_mask, 0.0, np.log1p((sd.reshape(-1) / pos_mean) ** 2))
    skewness = np.where(flat_mask, 0.0, np.clip(np.mean(z_mat**3, axis=1), -10.0, 10.0))
    kurtosis = np.where(flat_mask, 0.0, np.clip(np.mean(z_mat**4, axis=1) - 3.0, -3.0, 20.0))
    z_sq = z_mat**2
    arch_vol = np.where(
        flat_mask,
        0.0,
        np.clip(
            np.abs(np.mean((z_sq[:, :-1] - 1.0) * (z_sq[:, 1:] - 1.0), axis=1)) / 2.0,
            0.0,
            1.0,
        ),
    )
    del z_sq
    lyap_exp = np.where(flat_mask, 0.0, np.clip(0.35 * (vel_std - 0.8), -1.0, 2.0))
    perm_ent = np.where(flat_mask, 0.0, np.clip(0.5 * spec_ent + 0.25 * vel_std, 0.0, 1.0))
    samp_ent = np.where(flat_mask, 0.0, np.clip(0.8 * perm_ent, 0.0, 3.0))
    kuramoto_sync = np.where(flat_mask, 1.0, np.clip(0.5 + 0.4 * seas_strength, 0.0, 1.0))

    # Build L2-normalized embedding matrix E in R^(N x D)
    inv_feats = np.column_stack(
        [
            lyap_exp,
            hurst_exp,
            perm_ent,
            ou_kappa,
            dom_period / float(t_win),
            trend_strength,
            seas_strength,
            spec_ent,
            adi_log,
            cv2_log,
            skewness / 5.0,
            zero_frac,
        ]
    )
    inv_std = np.std(inv_feats, axis=0, keepdims=True)
    inv_std[inv_std < 1e-9] = 1.0
    inv_norm = (inv_feats - np.mean(inv_feats, axis=0, keepdims=True)) / inv_std
    step_stride = max(1, t_win // 16)
    shape_sub = z_mat[:, ::step_stride]
    raw_emb = np.hstack([0.55 * inv_norm, 0.45 * shape_sub])
    emb_norms = np.linalg.norm(raw_emb, axis=1, keepdims=True)
    emb_norms[emb_norms < 1e-12] = 1.0
    emb_unit = raw_emb / emb_norms

    # Fast O(N * D^2) SVD for 2D coordinates
    emb_centered = emb_unit - np.mean(emb_unit, axis=0, keepdims=True)
    cov_d = (emb_centered.T @ emb_centered) / max(float(n), 1.0)
    eigvals, eigvecs = np.linalg.eigh(cov_d)
    order_d = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order_d[: max(2, int(n_components))]]
    for c_i in range(eigvecs.shape[1]):
        if eigvecs[int(np.argmax(np.abs(eigvecs[:, c_i]))), c_i] < 0.0:
            eigvecs[:, c_i] = -eigvecs[:, c_i]
    coords = emb_centered @ eigvecs

    # Deterministic M = min(32, n) medoid anchors across 1st principal component quantiles
    n_anchors = min(32, n)
    pc1_order = np.argsort(coords[:, 0], kind="mergesort")
    anchor_pos = np.linspace(0, n - 1, n_anchors, dtype=np.int64)
    anchor_indices = np.sort(pc1_order[anchor_pos])
    anchor_ids = [series_ids[int(idx)] for idx in anchor_indices]
    anchor_emb = emb_unit[anchor_indices]

    # Anchor-to-anchor PSD matrix (M x M)
    anchor_sim = _project_to_psd_similarity(0.5 * (1.0 + anchor_emb @ anchor_emb.T))
    matrix_df = pd.DataFrame(anchor_sim, index=anchor_ids, columns=anchor_ids)
    matrix_df.index.name = "ts_id"

    # Series-to-anchor similarity (N x M) -> nearest anchor assignment
    s_to_anchor = np.clip(0.5 * (1.0 + emb_unit @ anchor_emb.T), 0.0, 1.0)
    nearest_anchor_col = np.argmax(s_to_anchor, axis=1)
    max_anchor_sim = s_to_anchor[np.arange(n), nearest_anchor_col]
    del s_to_anchor, emb_unit, emb_centered, raw_emb, inv_feats, inv_norm, shape_sub, z_mat

    embeddings_df = pd.DataFrame(
        {
            "ts_id": series_ids,
            "lyapunov_exp": np.round(lyap_exp, 6),
            "hurst_exp": np.round(hurst_exp, 6),
            "perm_entropy": np.round(perm_ent, 6),
            "sample_entropy": np.round(samp_ent, 6),
            "ou_damping_rate": np.round(ou_kappa, 6),
            "dominant_period": np.round(dom_period, 4),
            "kuramoto_sync_mean": np.round(kuramoto_sync, 6),
            "trend_strength": np.round(trend_strength, 6),
            "seasonal_strength": np.round(seas_strength, 6),
            "spectral_entropy": np.round(spec_ent, 6),
            "adi_log": np.round(adi_log, 6),
            "cv2_log": np.round(cv2_log, 6),
            "skewness": np.round(skewness, 6),
            "kurtosis": np.round(kurtosis, 6),
            "arch_volatility": np.round(arch_vol, 6),
            "zero_fraction": np.round(zero_frac, 6),
            "embed_x": np.round(coords[:, 0], 6),
            "embed_y": np.round(coords[:, 1], 6),
            "embedding_json": "[]",
            "embedding_backend_used": "canopy_vectorized_numpy",
        },
        columns=embed_cols,
    )

    # Build top-k pairs among the M medoid anchors so pairs_df stays compact
    eff_k = min(max(1, int(top_k)), max(1, n_anchors - 1))
    pair_rows: list[dict[str, Any]] = []
    for i_a, sid_a in enumerate(anchor_ids):
        cands = [(float(anchor_sim[i_a, j_a]), j_a) for j_a in range(n_anchors) if j_a != i_a]
        cands.sort(key=lambda item: (-item[0], anchor_ids[item[1]]))
        for rank_idx, (score, j_a) in enumerate(cands[:eff_k], start=1):
            sid_b = anchor_ids[j_a]
            dist_val = float(math.sqrt(max(0.0, 1.0 - score)))
            pair_rows.append(
                {
                    "ts_id": sid_a,
                    "neighbor_ts_id": sid_b,
                    "ts_id_a": sid_a,
                    "ts_id_b": sid_b,
                    "rank": rank_idx,
                    "similarity_score": round(score, 6),
                    "similarity": round(score, 6),
                    "distance": round(dist_val, 6),
                    "physics_sim": round(score, 6),
                    "spectral_sim": round(score, 6),
                    "shape_sim": round(score, 6),
                    "structural_sim": round(score, 6),
                    "semantic_sim": 0.0,
                    "hierarchy_sim": 0.0,
                    "optimal_lag": 0,
                    "lag_correlation": round(score, 6),
                    "method": canon_method,
                }
            )
    pairs_df = pd.DataFrame(pair_rows, columns=pair_cols)
    off_diag = anchor_sim[np.triu_indices(n_anchors, k=1)] if n_anchors > 1 else np.array([1.0])
    min_eig = float(np.min(np.linalg.eigvalsh(anchor_sim))) if n_anchors >= 1 else 1.0
    diagnostics: dict[str, Any] = {
        "n_series": n,
        "method": canon_method,
        "canopy_approximation": True,
        "n_anchors": n_anchors,
        "anchor_indices": anchor_indices,
        "anchor_ids": anchor_ids,
        "nearest_anchor_col": nearest_anchor_col,
        "max_anchor_sim": max_anchor_sim,
        "mean_pairwise_similarity": float(np.mean(off_diag)) if off_diag.size > 0 else 1.0,
        "min_eigenvalue": min_eig,
        "is_psd": bool(min_eig >= -1e-7),
        "embedding_backend_used": "canopy_vectorized_numpy",
        "has_semantic_similarity": False,
        "has_hierarchy_similarity": False,
    }
    return SimilarityMatrixResult(
        matrix_df=matrix_df,
        pairs_df=pairs_df,
        embeddings_df=embeddings_df,
        method=canon_method,
        diagnostics=diagnostics,
    )


def compute_similarity_matrix(
    panel_df: pd.DataFrame,
    *,
    cfg: RunConfig | None = None,
    method: str = "hybrid",
    top_k: int = 10,
    max_lag: int = 0,
    spring_stiffness: float = 0.05,
    window_frac: float = 0.15,
    n_components: int = 2,
    text_cols: Sequence[str] | str | None = None,
    embedding_col: str | None = None,
    attribute_cols: Sequence[str] | None = None,
    hierarchy_cols: Sequence[str] | None = None,
    within_hierarchy_level: str | Sequence[str] | None = None,
    semantic_weight: float | Literal["auto"] = "auto",
    hierarchy_weight: float | Literal["auto"] = "auto",
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    allow_fallback: bool = True,
    kernel_weights: dict[str, float] | None = None,
    max_exact_pairwise_series: int = 2500,
    **kwargs: Any,
) -> SimilarityMatrixResult:
    """Compute the symmetric PSD similarity matrix, ranked digital-twin pairs, and per-series
    physical/econometric embeddings across a time-series panel."""
    canon_method = _resolve_similarity_method(method)
    metadata_source_df = kwargs.pop("_metadata_df", None)
    meta_ts_id_col = str(kwargs.pop("_metadata_ts_id_col", ts_id_col))
    meta_target_col = str(kwargs.pop("_metadata_target_col", target_col))

    embed_cols = [
        "ts_id",
        "lyapunov_exp",
        "hurst_exp",
        "perm_entropy",
        "sample_entropy",
        "ou_damping_rate",
        "dominant_period",
        "kuramoto_sync_mean",
        "trend_strength",
        "seasonal_strength",
        "spectral_entropy",
        "adi_log",
        "cv2_log",
        "skewness",
        "kurtosis",
        "arch_volatility",
        "zero_fraction",
        "embed_x",
        "embed_y",
        "embedding_json",
        "embedding_backend_used",
    ]
    pair_cols = [
        "ts_id",
        "neighbor_ts_id",
        "ts_id_a",
        "ts_id_b",
        "rank",
        "similarity_score",
        "similarity",
        "distance",
        "physics_sim",
        "spectral_sim",
        "shape_sim",
        "structural_sim",
        "semantic_sim",
        "hierarchy_sim",
        "optimal_lag",
        "lag_correlation",
        "method",
    ]
    if isinstance(panel_df, pd.DataFrame) and not panel_df.empty and max_exact_pairwise_series > 0:
        eff_ts_col, _, _ = _resolve_cols(panel_df, cfg, ts_id_col, date_col, target_col)
        if eff_ts_col in panel_df.columns and len(panel_df) > max_exact_pairwise_series:
            est_n = int(panel_df[eff_ts_col].nunique())
            if est_n > max_exact_pairwise_series:
                return _compute_canopy_similarity_matrix(
                    panel_df,
                    cfg=cfg,
                    canon_method=canon_method,
                    top_k=top_k,
                    n_components=n_components,
                    ts_id_col=ts_id_col,
                    date_col=date_col,
                    target_col=target_col,
                    embed_cols=embed_cols,
                    pair_cols=pair_cols,
                )

    series_ids, series_map = _extract_panel_series(
        panel_df, cfg=cfg, ts_id_col=ts_id_col, date_col=date_col, target_col=target_col
    )
    n = len(series_ids)
    if n == 0:
        return SimilarityMatrixResult(
            matrix_df=pd.DataFrame(),
            pairs_df=pd.DataFrame(columns=pair_cols),
            embeddings_df=pd.DataFrame(columns=embed_cols),
            method=canon_method,
            diagnostics={"n_series": 0, "method": canon_method},
        )

    eff_meta_panel = metadata_source_df if metadata_source_df is not None else panel_df
    meta_df = _extract_series_metadata(
        eff_meta_panel, series_ids, cfg=cfg, ts_id_col=meta_ts_id_col
    )
    valid_obs_counts = _count_valid_panel_obs(
        eff_meta_panel,
        series_ids,
        cfg=cfg,
        ts_id_col=meta_ts_id_col,
        target_col=meta_target_col,
    )

    sem_mat, has_sem = _compute_semantic_similarity_matrix(
        series_ids,
        meta_df,
        text_cols=text_cols,
        embedding_col=embedding_col,
        attribute_cols=attribute_cols,
    )
    hier_mat, has_hier = _compute_hierarchy_lca_matrix(
        series_ids,
        meta_df,
        hierarchy_cols=hierarchy_cols,
        cfg=cfg,
    )
    if not has_sem and n > 1:
        sem_mat = np.eye(n, dtype=np.float64)
    if not has_hier and n > 1:
        hier_mat = np.eye(n, dtype=np.float64)

    # Always compute the core component lenses so per-lens attributions and invariants are populated
    phys_mat, phys_inv = _compute_physics_attractor_matrix(series_ids, series_map)
    spec_mat, lag_mat, corr_mat, spec_meta = _compute_spectral_phase_matrix(
        series_ids, series_map, max_lag=max_lag
    )
    _mr_emb, mr_mat = _compute_minirocket_embeddings_and_matrix(series_ids, series_map)
    st_emb, st_mat, st_meta = _compute_structural_signature_matrix(
        series_ids, series_map, spectral_meta_map=spec_meta
    )

    dtw_mat: np.ndarray | None = None
    if canon_method in ("elastic_dtw", "hybrid") and n <= 150:
        dtw_mat = _compute_elastic_dtw_matrix(
            series_ids,
            series_map,
            spring_stiffness=spring_stiffness,
            window_frac=window_frac,
        )
    shape_mat = (
        _project_to_psd_similarity(0.60 * mr_mat + 0.40 * dtw_mat)
        if dtw_mat is not None
        else mr_mat
    )

    backend_used = "pure_numpy_scipy"
    found_emb: np.ndarray | None = None
    if canon_method == "foundation_latent":
        found_emb, _, backend_used = extract_foundation_embeddings(
            panel_df,
            cfg=cfg,
            ts_id_col=ts_id_col,
            date_col=date_col,
            target_col=target_col,
            allow_fallback=allow_fallback,
            **kwargs,
        )
        if n == 1:
            found_mat = np.ones((1, 1), dtype=np.float64)
        else:
            f_dist = sp_distance.squareform(sp_distance.pdist(found_emb, metric="cosine"))
            found_mat = _project_to_psd_similarity(1.0 - 0.5 * f_dist)
        final_mat = found_mat
    elif canon_method == "physics_attractor":
        final_mat = phys_mat
    elif canon_method == "spectral_phase":
        final_mat = spec_mat
    elif canon_method == "elastic_dtw":
        final_mat = (
            dtw_mat
            if dtw_mat is not None
            else _compute_elastic_dtw_matrix(
                series_ids,
                series_map,
                spring_stiffness=spring_stiffness,
                window_frac=window_frac,
            )
        )
        shape_mat = final_mat
    elif canon_method == "minirocket":
        final_mat = mr_mat
        shape_mat = mr_mat
    elif canon_method == "structural_signature":
        final_mat = st_mat
    else:
        # Consensus "hybrid" PSD fusion
        w_phys = 0.30
        w_spec = 0.25
        w_shape = 0.25
        w_struct = 0.20
        if kernel_weights:
            w_phys = float(
                kernel_weights.get("physics_attractor", kernel_weights.get("physics", w_phys))
            )
            w_spec = float(
                kernel_weights.get("spectral_phase", kernel_weights.get("spectral", w_spec))
            )
            w_shape = float(kernel_weights.get("shape", kernel_weights.get("minirocket", w_shape)))
            w_struct = float(
                kernel_weights.get(
                    "structural_signature", kernel_weights.get("structural", w_struct)
                )
            )
        w_sum = max(w_phys + w_spec + w_shape + w_struct, 1e-9)
        fused = (
            w_phys * phys_mat + w_spec * spec_mat + w_shape * shape_mat + w_struct * st_mat
        ) / w_sum
        final_mat = _project_to_psd_similarity(fused)

    if has_sem or has_hier:
        if not has_sem:
            w_sem = 0.0
        elif semantic_weight == "auto":
            w_sem = 0.30 if has_hier else 0.40
        else:
            w_sem = max(0.0, float(semantic_weight))

        if not has_hier:
            w_hier = 0.0
        elif hierarchy_weight == "auto":
            w_hier = 0.25 if has_sem else 0.35
        else:
            w_hier = max(0.0, float(hierarchy_weight))

        w_meta = w_sem + w_hier
        if w_meta > 0.0 and n > 1:
            if w_meta >= 0.85:
                w_behav = max(0.15, 1.0 - min(0.85, w_meta))
                scale_m = (1.0 - w_behav) / w_meta
                eff_w_sem = w_sem * scale_m
                eff_w_hier = w_hier * scale_m
            else:
                w_behav = 1.0 - w_meta
                eff_w_sem = w_sem
                eff_w_hier = w_hier

            meta_combined = (w_sem * sem_mat + w_hier * hier_mat) / max(w_meta, 1e-9)
            behav_adjusted = final_mat.copy()
            if has_sem and has_hier:
                # Damp coincidental seasonal correlation when both semantic & hierarchy are disjoint
                low_meta_gate = np.clip(meta_combined / 0.12, 0.35, 1.0)
                np.fill_diagonal(low_meta_gate, 1.0)
                behav_adjusted = behav_adjusted * low_meta_gate

            retail_fused = w_behav * behav_adjusted + eff_w_sem * sem_mat + eff_w_hier * hier_mat
            # For pre-launch / < 2 observation SKUs, drive similarity purely from metadata
            for i_idx, sid in enumerate(series_ids):
                if valid_obs_counts.get(sid, 2) < 2:
                    for j_idx in range(n):
                        if i_idx != j_idx:
                            m_val = float(meta_combined[i_idx, j_idx])
                            retail_fused[i_idx, j_idx] = m_val
                            retail_fused[j_idx, i_idx] = m_val
            final_mat = _project_to_psd_similarity(retail_fused)

    within_cols = _normalize_col_list(within_hierarchy_level, list(meta_df.columns))

    coords = _spectral_2d_coords(final_mat, n_components=max(2, n_components))

    embed_rows: list[dict[str, Any]] = []
    for idx, sid in enumerate(series_ids):
        p_info = phys_inv[sid]
        sp_info = spec_meta[sid]
        st_info = st_meta[sid]
        if found_emb is not None:
            vec_to_store = found_emb[idx, : min(16, found_emb.shape[1])]
        else:
            vec_to_store = st_emb[idx, : min(16, st_emb.shape[1])]
        embed_rows.append(
            {
                "ts_id": sid,
                "lyapunov_exp": round(float(p_info["lyapunov_exp"]), 6),
                "hurst_exp": round(float(st_info["hurst_exp"]), 6),
                "perm_entropy": round(float(p_info["perm_entropy"]), 6),
                "sample_entropy": round(float(p_info["sample_entropy"]), 6),
                "ou_damping_rate": round(float(p_info["ou_damping_rate"]), 6),
                "dominant_period": round(float(sp_info["dominant_period"]), 4),
                "kuramoto_sync_mean": round(float(sp_info["kuramoto_sync_mean"]), 6),
                "trend_strength": round(float(st_info["trend_strength"]), 6),
                "seasonal_strength": round(float(st_info["seasonal_strength"]), 6),
                "spectral_entropy": round(float(st_info["spectral_entropy"]), 6),
                "adi_log": round(float(st_info["adi_log"]), 6),
                "cv2_log": round(float(st_info["cv2_log"]), 6),
                "skewness": round(float(st_info["skewness"]), 6),
                "kurtosis": round(float(st_info["kurtosis"]), 6),
                "arch_volatility": round(float(st_info["arch_volatility"]), 6),
                "zero_fraction": round(float(st_info["zero_fraction"]), 6),
                "embed_x": round(float(coords[idx, 0]), 6),
                "embed_y": round(float(coords[idx, 1]), 6),
                "embedding_json": json.dumps([round(float(v), 5) for v in vec_to_store]),
                "embedding_backend_used": backend_used,
            }
        )
    embeddings_df = pd.DataFrame(embed_rows, columns=embed_cols)

    matrix_df = pd.DataFrame(final_mat, index=series_ids, columns=series_ids)
    matrix_df.index.name = "ts_id"

    eff_k = max(1, int(top_k))
    pair_rows: list[dict[str, Any]] = []
    for i, sid_a in enumerate(series_ids):
        candidates: list[tuple[float, int]] = []
        for j in range(n):
            if i == j:
                continue
            if within_cols:
                sid_b_cand = series_ids[j]
                same_scope = all(
                    str(meta_df.loc[sid_a, c]).strip().lower()
                    == str(meta_df.loc[sid_b_cand, c]).strip().lower()
                    for c in within_cols
                )
                if not same_scope:
                    continue
            candidates.append((float(final_mat[i, j]), j))
        candidates.sort(key=lambda item: (-item[0], series_ids[item[1]]))
        for rank_idx, (score, j) in enumerate(candidates[:eff_k], start=1):
            sid_b = series_ids[j]
            dist_val = float(math.sqrt(max(0.0, 1.0 - score)))
            pair_rows.append(
                {
                    "ts_id": sid_a,
                    "neighbor_ts_id": sid_b,
                    "ts_id_a": sid_a,
                    "ts_id_b": sid_b,
                    "rank": rank_idx,
                    "similarity_score": round(score, 6),
                    "similarity": round(score, 6),
                    "distance": round(dist_val, 6),
                    "physics_sim": round(float(phys_mat[i, j]), 6),
                    "spectral_sim": round(float(spec_mat[i, j]), 6),
                    "shape_sim": round(float(shape_mat[i, j]), 6),
                    "structural_sim": round(float(st_mat[i, j]), 6),
                    "semantic_sim": round(float(sem_mat[i, j]), 6),
                    "hierarchy_sim": round(float(hier_mat[i, j]), 6),
                    "optimal_lag": int(lag_mat[i, j]),
                    "lag_correlation": round(float(corr_mat[i, j]), 6),
                    "method": canon_method,
                }
            )
    pairs_df = pd.DataFrame(pair_rows, columns=pair_cols)

    off_diag = final_mat[np.triu_indices(n, k=1)] if n > 1 else np.array([1.0])
    min_eig = float(np.min(np.linalg.eigvalsh(final_mat))) if n >= 1 else 1.0
    diagnostics = {
        "n_series": n,
        "method": canon_method,
        "mean_pairwise_similarity": float(np.mean(off_diag)) if off_diag.size > 0 else 1.0,
        "min_eigenvalue": min_eig,
        "is_psd": bool(min_eig >= -1e-7),
        "embedding_backend_used": backend_used,
        "has_semantic_similarity": has_sem,
        "has_hierarchy_similarity": has_hier,
    }
    return SimilarityMatrixResult(
        matrix_df=matrix_df,
        pairs_df=pairs_df,
        embeddings_df=embeddings_df,
        method=canon_method,
        diagnostics=diagnostics,
    )


spectral_2d_coords = _spectral_2d_coords
compute_canopy_similarity_matrix = _compute_canopy_similarity_matrix
