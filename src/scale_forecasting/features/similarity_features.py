"""Causal similarity cluster feature augmentation for forecasting panels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from ..config_schema import RunConfig


def _parse_similarity_cluster_col(series: pd.Series) -> np.ndarray:
    """Parse numeric or string ``similarity_cluster_id`` values into a float array."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return numeric.to_numpy(dtype=float)
    out = np.zeros(len(series), dtype=float)
    for idx, val in enumerate(series):
        if pd.isna(val):
            out[idx] = 0.0
            continue
        if isinstance(val, (int, float, np.number)):
            out[idx] = float(val)
            continue
        text = str(val).strip()
        digits = "".join(ch for ch in text if ch.isdigit())
        out[idx] = float(int(digits)) if digits else 0.0
    return out


def add_similarity_features(
    panel_df: pd.DataFrame,
    cfg: RunConfig,
    *,
    cutoff_ds: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Attach fold-safe ``similarity_cluster_id`` and ``similarity_to_medoid`` to ``panel_df``.

    When ``cutoff_ds`` is provided (e.g., inside a walk-forward backtest fold), similarity
    clustering is computed strictly on rows with ``ds <= cutoff_ds`` so future validation targets
    never leak into the cluster assignment or medoid proximity score.
    """
    if panel_df.empty:
        return panel_df.copy()
    d, f = cfg.data, cfg.features
    id_col = d.ts_id_col
    date_col = d.date_col
    target_col = d.target_col
    if id_col not in panel_df.columns or target_col not in panel_df.columns:
        out = panel_df.copy()
        out["similarity_cluster_id"] = 0
        out["similarity_to_medoid"] = 1.0
        return out

    source_df = panel_df
    if cutoff_ds is not None and date_col in panel_df.columns:
        cutoff_ts = pd.Timestamp(cutoff_ds)
        ds_parsed = pd.to_datetime(panel_df[date_col])
        sliced = panel_df.loc[ds_parsed <= cutoff_ts]
        if not sliced.empty:
            source_df = sliced

    from ..similarity import cluster_by_similarity_df

    clusters_df = cluster_by_similarity_df(
        source_df,
        cfg=cfg,
        n_clusters=f.similarity_n_clusters,
        method=f.similarity_method,
        min_cluster_size=2,
        ts_id_col=id_col,
        date_col=date_col,
        target_col=target_col,
    )
    cluster_int_map: dict[str, int] = {}
    sim_medoid_map: dict[str, float] = {}
    for _, row in clusters_df.iterrows():
        uid = str(row["ts_id"])
        cluster_int_map[uid] = int(row.get("cluster_int_id", 0))
        sim_medoid_map[uid] = float(row.get("similarity_to_medoid", 1.0))

    out = panel_df.copy()
    uid_str = out[id_col].astype(str)
    out["similarity_cluster_id"] = uid_str.map(lambda u: cluster_int_map.get(u, 0)).astype(int)
    out["similarity_to_medoid"] = uid_str.map(lambda u: sim_medoid_map.get(u, 1.0)).astype(float)
    return out
