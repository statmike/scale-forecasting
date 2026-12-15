"""Similarity clustering, silhouette scoring, kinematic analog search, and 2D similarity plots."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from scipy import cluster as sp_cluster
from scipy.spatial import distance as sp_distance

from .kernels import extract_panel_series as _extract_panel_series
from .kernels import zscore as _zscore
from .multimodal import (
    count_valid_panel_obs as _count_valid_panel_obs,
)
from .multimodal import (
    extract_series_metadata as _extract_series_metadata,
)
from .multimodal import (
    normalize_col_list as _normalize_col_list,
)

if TYPE_CHECKING:
    from ..config_schema import RunConfig
from ..errors import get_logger
from .contracts import (
    SimilarityMatrixResult,
)
from .contracts import (
    resolve_matching_mode as _resolve_matching_mode,
)
from .contracts import (
    resolve_similarity_method as _resolve_similarity_method,
)
from .pairwise_matrix import compute_similarity_matrix

_log = get_logger(__name__)


def _describe_cluster_archetype(sub_embed: pd.DataFrame) -> str:
    """Assign a plain-English physical archetype label to a similarity cluster."""
    if sub_embed.empty:
        return "steady_baseline"
    zero_f = float(sub_embed["zero_fraction"].mean())
    seas = float(sub_embed["seasonal_strength"].mean())
    trend = float(sub_embed["trend_strength"].mean())
    hurst = float(sub_embed["hurst_exp"].mean())
    ou_rate = float(sub_embed["ou_damping_rate"].mean())
    lyap = float(sub_embed["lyapunov_exp"].mean())

    if zero_f >= 0.35 or float(sub_embed["adi_log"].mean()) >= 0.45:
        return "lumpy_intermittent"
    if seas >= 0.40:
        return "smooth_seasonal_sync"
    if trend >= 0.45 or hurst >= 0.65:
        return "high_velocity_trending"
    if lyap >= 0.20:
        return "chaotic_volatile"
    if ou_rate >= 0.45 or hurst <= 0.45:
        return "damped_mean_reverting"
    return "steady_baseline"


def _compute_silhouette_scores(dist_mat: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute per-series silhouette scores in :math:`[-1, 1]` from a symmetric distance matrix."""
    n = dist_mat.shape[0]
    sil = np.zeros(n, dtype=np.float64)
    uniq = np.unique(labels)
    if uniq.size <= 1 or n <= 2:
        return sil

    for i in range(n):
        own_c = labels[i]
        own_mask = (labels == own_c) & (np.arange(n) != i)
        a_i = float(np.mean(dist_mat[i, own_mask])) if np.any(own_mask) else 0.0
        b_i = math.inf
        for other_c in uniq:
            if other_c == own_c:
                continue
            other_mask = labels == other_c
            if np.any(other_mask):
                b_i = min(b_i, float(np.mean(dist_mat[i, other_mask])))
        if not math.isfinite(b_i):
            sil[i] = 0.0
        else:
            denom = max(a_i, b_i, 1e-12)
            sil[i] = (b_i - a_i) / denom
    return np.clip(sil, -1.0, 1.0)


def _merge_small_clusters(
    labels: np.ndarray,
    sim_mat: np.ndarray,
    min_cluster_size: int,
) -> np.ndarray:
    """Merge any cluster smaller than ``min_cluster_size`` into its highest-similarity neighbor
    cluster and relabel clusters ``0 .. K-1`` deterministically."""
    n = labels.size
    eff_min = max(1, int(min_cluster_size))
    if n < eff_min:
        return np.zeros(n, dtype=np.int64)

    work = labels.astype(np.int64).copy()
    while True:
        uniq, counts = np.unique(work, return_counts=True)
        if uniq.size <= 1:
            break
        small = uniq[counts < eff_min]
        if small.size == 0:
            break
        # Merge the smallest cluster first
        smallest_c = int(uniq[int(np.argmin(counts))])
        members = np.flatnonzero(work == smallest_c)
        other_clusters = [int(c) for c in uniq if int(c) != smallest_c]
        if not other_clusters:
            break
        best_target = other_clusters[0]
        best_sim = -1.0
        for cand_c in other_clusters:
            cand_members = np.flatnonzero(work == cand_c)
            mean_sim = float(np.mean(sim_mat[np.ix_(members, cand_members)]))
            if mean_sim > best_sim:
                best_sim = mean_sim
                best_target = cand_c
        work[members] = best_target

    # Canonicalize cluster integer IDs by lowest member index so cluster_0 always contains the
    # earliest series ID in sorted order.
    uniq_final = np.unique(work)
    order_pairs = sorted((int(np.min(np.flatnonzero(work == c))), int(c)) for c in uniq_final)
    remap = {old_c: new_idx for new_idx, (_, old_c) in enumerate(order_pairs)}
    return np.array([remap[int(c)] for c in work], dtype=np.int64)


def cluster_by_similarity_df(
    panel_df: pd.DataFrame,
    *,
    cfg: RunConfig | None = None,
    n_clusters: int | Literal["auto"] = "auto",
    method: str = "hybrid",
    min_cluster_size: int = 2,
    max_clusters: int = 8,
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
    similarity_result: SimilarityMatrixResult | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Partition a panel of time series into coherent similarity clusters via Ward linkage on the
    PSD similarity kernel, automatically selecting silhouette-optimal :math:`K^*` when
    ``n_clusters="auto"`` and merging clusters smaller than ``min_cluster_size``."""
    out_cols = [
        "ts_id",
        "similarity_cluster_id",
        "cluster_int_id",
        "cluster_id",
        "cluster_medoid_ts_id",
        "medoid_ts_id",
        "is_medoid",
        "similarity_to_medoid",
        "cluster_silhouette",
        "silhouette_score",
        "cluster_size",
        "cluster_archetype",
        "cluster_label",
    ]
    sim_res = (
        similarity_result
        if similarity_result is not None
        else compute_similarity_matrix(
            panel_df,
            cfg=cfg,
            method=method,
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
            **kwargs,
        )
    )
    series_ids = list(sim_res.matrix_df.index)
    n = len(series_ids)
    if n == 0:
        return pd.DataFrame(columns=out_cols)

    is_canopy = bool(sim_res.diagnostics.get("canopy_approximation"))
    eff_min_size = 1 if is_canopy else max(1, int(min_cluster_size))
    sim_mat = sim_res.matrix_df.to_numpy(dtype=np.float64)
    dist_mat = np.sqrt(np.maximum(0.0, 1.0 - sim_mat))
    np.fill_diagonal(dist_mat, 0.0)

    max_feasible_k = min(int(max_clusters), n // eff_min_size if eff_min_size > 1 else n)
    if n <= 2 or max_feasible_k < 2 or (isinstance(n_clusters, int) and n_clusters <= 1):
        labels = np.zeros(n, dtype=np.int64)
    else:
        condensed = sp_distance.squareform(dist_mat, checks=False)
        if np.all(condensed < 1e-9):
            labels = np.zeros(n, dtype=np.int64)
        else:
            linkage = sp_cluster.hierarchy.linkage(condensed, method="ward")
            if n_clusters != "auto":
                req_k = min(int(n_clusters), max(2, max_feasible_k), n)
                raw_labels = (
                    sp_cluster.hierarchy.fcluster(linkage, t=req_k, criterion="maxclust") - 1
                )
                labels = _merge_small_clusters(raw_labels, sim_mat, eff_min_size)
            else:
                best_k = 1
                best_score = -1.0
                best_labels = np.zeros(n, dtype=np.int64)
                for cand_k in range(2, max_feasible_k + 1):
                    cand_raw = (
                        sp_cluster.hierarchy.fcluster(linkage, t=cand_k, criterion="maxclust") - 1
                    )
                    cand_merged = _merge_small_clusters(cand_raw, sim_mat, eff_min_size)
                    if np.unique(cand_merged).size < 2:
                        continue
                    sil_vals = _compute_silhouette_scores(dist_mat, cand_merged)
                    mean_sil = float(np.mean(sil_vals))
                    if mean_sil > best_score + 1e-4:
                        best_score = mean_sil
                        best_k = int(np.unique(cand_merged).size)
                        best_labels = cand_merged
                labels = best_labels if best_k >= 2 else np.zeros(n, dtype=np.int64)

    sil_scores = _compute_silhouette_scores(dist_mat, labels)
    if is_canopy:
        all_ids = sim_res.embeddings_df["ts_id"].to_numpy()
        nearest_anchor_col = np.asarray(sim_res.diagnostics["nearest_anchor_col"], dtype=np.int64)
        max_anchor_sim = np.asarray(sim_res.diagnostics["max_anchor_sim"], dtype=np.float64)
        full_labels = labels[nearest_anchor_col]
        full_sil = sil_scores[nearest_anchor_col]
        uniq_c, counts_c = np.unique(full_labels, return_counts=True)
        size_map = {int(c): int(cnt) for c, cnt in zip(uniq_c, counts_c, strict=False)}
        medoid_sid_by_c: dict[int, str] = {}
        arch_by_c: dict[int, str] = {}
        for c_val in uniq_c:
            c_int = int(c_val)
            a_mask = np.flatnonzero(labels == c_int)
            med_a_idx = int(a_mask[0]) if a_mask.size > 0 else 0
            medoid_sid_by_c[c_int] = series_ids[med_a_idx]
            sub_emb = sim_res.embeddings_df.iloc[np.flatnonzero(full_labels == c_int)[:256]]
            arch_by_c[c_int] = _describe_cluster_archetype(sub_emb)
        max_c = int(np.max(full_labels)) if full_labels.size > 0 else 0
        c_str_lut = np.array([f"cluster_{c}" for c in range(max_c + 1)], dtype=object)
        med_sid_lut = np.array(
            [medoid_sid_by_c.get(c, series_ids[0]) for c in range(max_c + 1)], dtype=object
        )
        arch_lut = np.array(
            [arch_by_c.get(c, "steady_baseline") for c in range(max_c + 1)], dtype=object
        )
        label_lut = np.array(
            [f"cluster_{c}:{arch_by_c.get(c, 'steady_baseline')}" for c in range(max_c + 1)],
            dtype=object,
        )
        size_lut = np.array([size_map.get(c, 0) for c in range(max_c + 1)], dtype=np.int64)
        c_strs = c_str_lut[full_labels]
        med_sids = med_sid_lut[full_labels]
        archs = arch_lut[full_labels]
        c_labels = label_lut[full_labels]
        c_sizes = size_lut[full_labels]
        return pd.DataFrame(
            {
                "ts_id": all_ids,
                "similarity_cluster_id": c_strs,
                "cluster_int_id": full_labels,
                "cluster_id": c_strs,
                "cluster_medoid_ts_id": med_sids,
                "medoid_ts_id": med_sids,
                "is_medoid": all_ids == med_sids,
                "similarity_to_medoid": np.round(max_anchor_sim, 6),
                "cluster_silhouette": np.round(full_sil, 6),
                "silhouette_score": np.round(full_sil, 6),
                "cluster_size": c_sizes,
                "cluster_archetype": archs,
                "cluster_label": c_labels,
            },
            columns=out_cols,
        )

    embed_df = sim_res.embeddings_df.set_index("ts_id")

    # Identify medoid and archetype per cluster
    medoid_by_cluster: dict[int, int] = {}
    archetype_by_cluster: dict[int, str] = {}
    size_by_cluster: dict[int, int] = {}
    for cid in np.unique(labels):
        c_int = int(cid)
        idx_members = np.flatnonzero(labels == c_int)
        size_by_cluster[c_int] = int(idx_members.size)
        sub_sim = sim_mat[np.ix_(idx_members, idx_members)]
        mean_sim_in_c = np.mean(sub_sim, axis=1)
        medoid_local_idx = int(np.argmax(mean_sim_in_c))
        medoid_by_cluster[c_int] = int(idx_members[medoid_local_idx])
        member_sids = [series_ids[i] for i in idx_members]
        archetype_by_cluster[c_int] = _describe_cluster_archetype(embed_df.loc[member_sids])

    rows: list[dict[str, Any]] = []
    for i, sid in enumerate(series_ids):
        c_int = int(labels[i])
        c_str = f"cluster_{c_int}"
        med_idx = medoid_by_cluster[c_int]
        med_sid = series_ids[med_idx]
        sim_to_med = float(sim_mat[i, med_idx])
        sil_val = float(sil_scores[i])
        arch = archetype_by_cluster[c_int]
        rows.append(
            {
                "ts_id": sid,
                "similarity_cluster_id": c_str,
                "cluster_int_id": c_int,
                "cluster_id": c_str,
                "cluster_medoid_ts_id": med_sid,
                "medoid_ts_id": med_sid,
                "is_medoid": bool(i == med_idx),
                "similarity_to_medoid": round(sim_to_med, 6),
                "cluster_silhouette": round(sil_val, 6),
                "silhouette_score": round(sil_val, 6),
                "cluster_size": size_by_cluster[c_int],
                "cluster_archetype": arch,
                "cluster_label": f"{c_str}:{arch}",
            }
        )
    return pd.DataFrame(rows, columns=out_cols)


# ---------------------------------------------------------------------------
# Public Function 4: find_similar_series_df
# ---------------------------------------------------------------------------


def _kinematic_velocity_acceleration_sim(
    ya: np.ndarray,
    yb: np.ndarray,
) -> tuple[float, float, float, float]:
    """Return ``(scale_ratio, level_offset, velocity_sim, acceleration_sim)`` between two aligned
    slices ``ya`` and ``yb``."""
    mean_a = float(np.mean(np.abs(ya))) if ya.size > 0 else 1.0
    mean_b = float(np.mean(np.abs(yb))) if yb.size > 0 else 1.0
    scale_ratio = mean_a / max(mean_b, 1e-9)
    level_offset = float(np.mean(ya) - np.mean(yb)) if (ya.size > 0 and yb.size > 0) else 0.0

    za, _, _, flat_a = _zscore(ya)
    zb, _, _, flat_b = _zscore(yb)
    if flat_a and flat_b:
        return scale_ratio, level_offset, 1.0, 1.0
    if flat_a or flat_b:
        return scale_ratio, level_offset, 0.0, 0.0

    m = min(za.size, zb.size)
    if m < 2:
        return scale_ratio, level_offset, 0.5, 0.5

    dza = np.diff(za[:m])
    dzb = np.diff(zb[:m])
    na = float(np.linalg.norm(dza))
    nb = float(np.linalg.norm(dzb))
    if na < 1e-12 and nb < 1e-12:
        vel_sim = 1.0
    elif na < 1e-12 or nb < 1e-12:
        vel_sim = 0.0
    else:
        cos_v = float(np.clip(np.dot(dza, dzb) / (na * nb), -1.0, 1.0))
        vel_sim = 0.5 * (cos_v + 1.0)

    if m < 3:
        return scale_ratio, level_offset, vel_sim, vel_sim

    d2za = np.diff(dza)
    d2zb = np.diff(dzb)
    n2a = float(np.linalg.norm(d2za))
    n2b = float(np.linalg.norm(d2zb))
    if n2a < 1e-12 and n2b < 1e-12:
        acc_sim = 1.0
    elif n2a < 1e-12 or n2b < 1e-12:
        acc_sim = 0.0
    else:
        cos_a = float(np.clip(np.dot(d2za, d2zb) / (n2a * n2b), -1.0, 1.0))
        acc_sim = 0.5 * (cos_a + 1.0)

    return scale_ratio, level_offset, vel_sim, acc_sim


def find_similar_series_df(
    panel_df: pd.DataFrame,
    *,
    query_ts_id: str | None = None,
    top_k: int = 5,
    mode: str = "full_history",
    method: str = "hybrid",
    prefix_len: int | None = None,
    window: int | None = None,
    max_lag: int = 0,
    text_cols: Sequence[str] | str | None = None,
    embedding_col: str | None = None,
    attribute_cols: Sequence[str] | None = None,
    hierarchy_cols: Sequence[str] | None = None,
    within_hierarchy_level: str | Sequence[str] | None = None,
    semantic_weight: float | Literal["auto"] = "auto",
    hierarchy_weight: float | Literal["auto"] = "auto",
    cfg: RunConfig | None = None,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    candidate_ts_ids: Sequence[str] | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Find top-:math:`K` digital-twin series across full history, relative-age launch prefixes
    (``mode="launch_prefix"``), or recent rolling windows (``mode="recent_window"``)."""
    canon_mode = _resolve_matching_mode(mode)
    canon_method = _resolve_similarity_method(method)
    out_cols = [
        "query_ts_id",
        "ts_id",
        "neighbor_ts_id",
        "match_ts_id",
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
        "scale_ratio",
        "level_offset",
        "velocity_sim",
        "acceleration_sim",
        "matching_mode",
        "method",
    ]
    series_ids, series_map = _extract_panel_series(
        panel_df, cfg=cfg, ts_id_col=ts_id_col, date_col=date_col, target_col=target_col
    )
    if len(series_ids) <= 1:
        return pd.DataFrame(columns=out_cols)

    if query_ts_id is not None and str(query_ts_id) not in series_map:
        raise ValueError(
            f"query_ts_id {query_ts_id!r} not found in panel series {series_ids[:10]}."
        )

    meta_df = _extract_series_metadata(panel_df, series_ids, cfg=cfg, ts_id_col=ts_id_col)
    valid_obs_counts = _count_valid_panel_obs(
        panel_df, series_ids, cfg=cfg, ts_id_col=ts_id_col, target_col=target_col
    )
    within_cols = _normalize_col_list(within_hierarchy_level, list(meta_df.columns))

    # Slice series according to matching mode before computing similarity
    sliced_rows: list[dict[str, Any]] = []
    sliced_map: dict[str, np.ndarray] = {}
    if canon_mode == "launch_prefix":
        if prefix_len is not None and int(prefix_len) >= 1:
            eff_len = int(prefix_len)
        elif query_ts_id is not None:
            eff_len = max(1, int(series_map[str(query_ts_id)].size))
        else:
            eff_len = max(3, int(min(arr.size for arr in series_map.values())))
        for sid in series_ids:
            arr = series_map[sid][:eff_len]
            sliced_map[sid] = arr
            for t_idx, val in enumerate(arr):
                sliced_rows.append({"ts_id": sid, "ds": t_idx, "y": float(val)})
    elif canon_mode == "recent_window":
        eff_win = (
            max(2, int(window))
            if window is not None
            else (
                max(2, int(prefix_len))
                if prefix_len is not None
                else max(3, min(28, min(arr.size for arr in series_map.values())))
            )
        )
        for sid in series_ids:
            arr = series_map[sid][-eff_win:]
            sliced_map[sid] = arr
            for t_idx, val in enumerate(arr):
                sliced_rows.append({"ts_id": sid, "ds": t_idx, "y": float(val)})
    else:
        for sid in series_ids:
            arr = series_map[sid]
            sliced_map[sid] = arr
            for t_idx, val in enumerate(arr):
                sliced_rows.append({"ts_id": sid, "ds": t_idx, "y": float(val)})

    sliced_df = pd.DataFrame(sliced_rows)
    sim_res = compute_similarity_matrix(
        sliced_df,
        cfg=cfg,
        method=canon_method,
        top_k=len(series_ids),
        max_lag=max_lag,
        text_cols=text_cols,
        embedding_col=embedding_col,
        attribute_cols=attribute_cols,
        hierarchy_cols=hierarchy_cols,
        within_hierarchy_level=within_hierarchy_level,
        semantic_weight=semantic_weight,
        hierarchy_weight=hierarchy_weight,
        ts_id_col="ts_id",
        date_col="ds",
        target_col="y",
        _metadata_df=panel_df,
        _metadata_ts_id_col=ts_id_col,
        _metadata_target_col=target_col,
        **kwargs,
    )

    cand_set = {str(c) for c in candidate_ts_ids} if candidate_ts_ids is not None else None
    queries = [str(query_ts_id)] if query_ts_id is not None else series_ids
    eff_k = max(1, int(top_k))

    pairs_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for row in sim_res.pairs_df.to_dict(orient="records"):
        pairs_lookup[(str(row["ts_id"]), str(row["neighbor_ts_id"]))] = {
            str(k): v for k, v in row.items()
        }

    result_rows: list[dict[str, Any]] = []
    for q_id in queries:
        ya = sliced_map[q_id]
        q_obs = valid_obs_counts.get(q_id, int(ya.size))
        scored_neighbors: list[tuple[float, str, dict[str, Any]]] = []
        for n_id in series_ids:
            if n_id == q_id:
                continue
            if cand_set is not None and n_id not in cand_set:
                continue
            if within_cols:
                same_scope = all(
                    str(meta_df.loc[q_id, c]).strip().lower()
                    == str(meta_df.loc[n_id, c]).strip().lower()
                    for c in within_cols
                )
                if not same_scope:
                    continue
            p_info = pairs_lookup.get((q_id, n_id))
            if p_info is None:
                continue
            yb = sliced_map[n_id]
            scale_r, lvl_off, vel_sim, acc_sim = _kinematic_velocity_acceleration_sim(ya, yb)
            base_sim = float(p_info["similarity_score"])
            if canon_mode == "launch_prefix" and min(ya.size, yb.size) >= 2 and q_obs >= 2:
                # Blend prefix shape similarity with initial kinematic velocity & acceleration
                z_a, _, _, flat_a = _zscore(ya)
                z_b, _, _, flat_b = _zscore(yb[: ya.size])
                if flat_a and flat_b:
                    corr_p = 1.0
                elif flat_a or flat_b or z_a.size != z_b.size:
                    corr_p = base_sim
                else:
                    c_raw = float(np.dot(z_a, z_b) / max(float(z_a.size), 1.0))
                    corr_p = 0.5 * (float(np.clip(c_raw, -1.0, 1.0)) + 1.0)
                combined_sim = float(
                    np.clip(
                        0.45 * base_sim + 0.25 * corr_p + 0.20 * vel_sim + 0.10 * acc_sim,
                        0.0,
                        1.0,
                    )
                )
            else:
                combined_sim = base_sim

            enriched = dict(p_info)
            enriched["similarity_score"] = round(combined_sim, 6)
            enriched["similarity"] = round(combined_sim, 6)
            enriched["distance"] = round(float(math.sqrt(max(0.0, 1.0 - combined_sim))), 6)
            enriched["scale_ratio"] = round(scale_r, 6)
            enriched["level_offset"] = round(lvl_off, 6)
            enriched["velocity_sim"] = round(vel_sim, 6)
            enriched["acceleration_sim"] = round(acc_sim, 6)
            scored_neighbors.append((combined_sim, n_id, enriched))

        scored_neighbors.sort(key=lambda item: (-item[0], item[1]))
        for rank_idx, (_, n_id, info) in enumerate(scored_neighbors[:eff_k], start=1):
            result_rows.append(
                {
                    "query_ts_id": q_id,
                    "ts_id": q_id,
                    "neighbor_ts_id": n_id,
                    "match_ts_id": n_id,
                    "rank": rank_idx,
                    "similarity_score": info["similarity_score"],
                    "similarity": info["similarity"],
                    "distance": info["distance"],
                    "physics_sim": info["physics_sim"],
                    "spectral_sim": info["spectral_sim"],
                    "shape_sim": info["shape_sim"],
                    "structural_sim": info["structural_sim"],
                    "semantic_sim": info["semantic_sim"],
                    "hierarchy_sim": info["hierarchy_sim"],
                    "optimal_lag": info["optimal_lag"],
                    "lag_correlation": info["lag_correlation"],
                    "scale_ratio": info["scale_ratio"],
                    "level_offset": info["level_offset"],
                    "velocity_sim": info["velocity_sim"],
                    "acceleration_sim": info["acceleration_sim"],
                    "matching_mode": canon_mode,
                    "method": canon_method,
                }
            )
    return pd.DataFrame(result_rows, columns=out_cols)


# ---------------------------------------------------------------------------
# Public Function 5: plot_similarity_map
# ---------------------------------------------------------------------------


def plot_similarity_map(
    panel_or_result: pd.DataFrame | SimilarityMatrixResult,
    *,
    method: str = "hybrid",
    n_clusters: int | Literal["auto"] = "auto",
    ax: Any | None = None,
    title: str | None = None,
    **kwargs: Any,
) -> Any:
    """Plot a 2D similarity embedding & cluster map (or 2-panel map + sorted similarity heatmap
    when ``ax=None``), returning the matplotlib ``Axes``."""
    import matplotlib.pyplot as plt

    if isinstance(panel_or_result, SimilarityMatrixResult):
        sim_res = panel_or_result
        clusters_df = cluster_by_similarity_df(
            pd.DataFrame(),
            n_clusters=n_clusters,
            method=sim_res.method,
            similarity_result=sim_res,
        )
    else:
        sim_res = compute_similarity_matrix(panel_or_result, method=method, **kwargs)
        clusters_df = cluster_by_similarity_df(
            panel_or_result,
            n_clusters=n_clusters,
            method=method,
            similarity_result=sim_res,
        )

    embed_df = sim_res.embeddings_df
    if ax is None:
        _, axes = plt.subplots(1, 2, figsize=(12, 5))
        ax_scatter, ax_heat = axes[0], axes[1]
    else:
        ax_scatter = ax
        ax_heat = None

    if not embed_df.empty and not clusters_df.empty:
        merged = embed_df.merge(
            clusters_df[
                [
                    "ts_id",
                    "similarity_cluster_id",
                    "cluster_int_id",
                    "is_medoid",
                    "cluster_archetype",
                ]
            ],
            on="ts_id",
            how="left",
        )
        for cid, grp in merged.groupby("similarity_cluster_id", sort=True):
            arch = str(grp["cluster_archetype"].iloc[0])
            ax_scatter.scatter(
                grp["embed_x"],
                grp["embed_y"],
                label=f"{cid} ({arch})",
                s=60,
                alpha=0.85,
            )
            meds = grp[grp["is_medoid"]]
            if not meds.empty:
                ax_scatter.scatter(
                    meds["embed_x"],
                    meds["embed_y"],
                    marker="*",
                    s=180,
                    edgecolors="black",
                    linewidths=1.0,
                )
        for row in merged.to_dict(orient="records"):
            ax_scatter.annotate(
                str(row["ts_id"]),
                (float(row["embed_x"]), float(row["embed_y"])),
                fontsize=8,
                alpha=0.8,
            )
        ax_scatter.legend(loc="best", fontsize=8)

    ax_scatter.set_xlabel("Similarity Embedding Axis 1 (embed_x)")
    ax_scatter.set_ylabel("Similarity Embedding Axis 2 (embed_y)")
    ax_scatter.set_title(title or f"Time-Series Similarity Map ({sim_res.method})")
    ax_scatter.grid(True, alpha=0.25)

    if ax_heat is not None and not sim_res.matrix_df.empty:
        order_ids = (
            clusters_df.sort_values(["cluster_int_id", "ts_id"])["ts_id"].tolist()
            if not clusters_df.empty
            else list(sim_res.matrix_df.index)
        )
        sorted_mat = sim_res.matrix_df.loc[order_ids, order_ids].to_numpy(dtype=np.float64)
        im = ax_heat.imshow(sorted_mat, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
        ax_heat.set_xticks(range(len(order_ids)))
        ax_heat.set_yticks(range(len(order_ids)))
        ax_heat.set_xticklabels(order_ids, rotation=45, ha="right", fontsize=7)
        ax_heat.set_yticklabels(order_ids, fontsize=7)
        ax_heat.set_title("Block-Diagonal Similarity Matrix")
        plt.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)

    return ax_scatter


describe_cluster_archetype = _describe_cluster_archetype
compute_silhouette_scores = _compute_silhouette_scores
merge_small_clusters = _merge_small_clusters
kinematic_velocity_acceleration_sim = _kinematic_velocity_acceleration_sim
