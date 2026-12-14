"""MCP handler and public API for multi-modal ``compute_time_series_similarity``.

Fixes P0-02 (workspace-confined file reads), P0-06 (finite metrics), P0-55 (no
silent synthetic fallback on missing files/BQ tables), and P1-G2-07 (passes
``similarity_result=sim_res`` to avoid 2-3x redundant matrix recomputation, plus
bounds serialized output rows).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..errors import ConfigError
from .validation import resolve_safe_read_path

_MAX_SIMILARITY_OUTPUT_ROWS = 500


def compute_time_series_similarity(
    source_path_or_table: str | None = None,
    *,
    preset: str = "retail_daily",
    method: str = "hybrid",
    query_ts_id: str | None = None,
    mode: str = "full_history",
    n_clusters: int | str = "auto",
    top_k: int = 5,
    max_lag: int = 0,
    window: int = 14,
    include_substitutes: bool = False,
    include_emerging_trends: bool = False,
    text_cols: Sequence[str] | str | None = None,
    attribute_cols: Sequence[str] | None = None,
    hierarchy_cols: Sequence[str] | None = None,
    within_hierarchy_level: str | Sequence[str] | None = None,
    inventory_records: list[dict[str, Any]] | None = None,
    require_in_stock: bool = True,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    freq: str = "D",
    project_id: str | None = None,
    records: list[dict[str, Any]] | None = None,
    n_series: int = 4,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Compute multi-modal time-series similarity, clusters, substitutes, and trends."""
    import pandas as pd

    from ..benchmarks import BENCHMARK_NAMES, load_benchmark
    from ..data_gen.samples import sample_data
    from ..similarity import (
        cluster_by_similarity_df,
        compute_similarity_matrix,
        detect_emerging_trends_df,
        find_similar_series_df,
        recommend_substitutes_df,
    )

    _ = (preset, project_id)
    if isinstance(records, list) and records:
        panel_df = pd.DataFrame.from_records(records)
    elif source_path_or_table and str(source_path_or_table).strip().lower() not in (
        "playground",
        "none",
        "",
    ):
        src_str = str(source_path_or_table).strip()
        if src_str in BENCHMARK_NAMES:
            panel_df = load_benchmark(src_str).df.copy()
        else:
            safe_path = resolve_safe_read_path(src_str, repo_root=repo_root)
            suffix = safe_path.suffix.lower()
            if suffix == ".parquet":
                panel_df = pd.read_parquet(safe_path)
            elif suffix == ".json":
                panel_df = pd.read_json(safe_path)
            else:
                panel_df = pd.read_csv(safe_path)
    else:
        panel_df = sample_data(n_series=max(2, int(n_series)), freq=freq)

    if panel_df.empty:
        raise ConfigError("Input panel for compute_time_series_similarity is empty.")

    eff_top_k = max(1, int(top_k))
    eff_max_lag = max(0, int(max_lag))
    sim_res = compute_similarity_matrix(
        panel_df,
        method=method,
        top_k=eff_top_k,
        max_lag=eff_max_lag,
        text_cols=text_cols,
        attribute_cols=attribute_cols,
        hierarchy_cols=hierarchy_cols,
        within_hierarchy_level=within_hierarchy_level,
        ts_id_col=ts_id_col,
        date_col=date_col,
        target_col=target_col,
    )
    eff_n_clusters: Any = (
        "auto"
        if isinstance(n_clusters, str) and n_clusters.strip().lower() == "auto"
        else int(n_clusters)
    )
    clusters_df = cluster_by_similarity_df(
        panel_df,
        n_clusters=eff_n_clusters,
        method=method,
        text_cols=text_cols,
        attribute_cols=attribute_cols,
        hierarchy_cols=hierarchy_cols,
        ts_id_col=ts_id_col,
        date_col=date_col,
        target_col=target_col,
        similarity_result=sim_res,
    )
    canon_mode = str(mode).strip().lower()
    inv_df = (
        pd.DataFrame.from_records(inventory_records)
        if isinstance(inventory_records, list) and inventory_records
        else None
    )
    subs_df: pd.DataFrame | None = None
    trends_df: pd.DataFrame | None = None

    if canon_mode == "substitutes" or include_substitutes:
        subs_df = recommend_substitutes_df(
            panel_df,
            inventory_df=inv_df,
            query_ts_id=query_ts_id,
            top_k=eff_top_k,
            text_cols=text_cols,
            attribute_cols=attribute_cols,
            hierarchy_cols=hierarchy_cols,
            within_hierarchy_level=within_hierarchy_level,
            require_in_stock=require_in_stock,
            method=method,
            ts_id_col=ts_id_col,
            date_col=date_col,
            target_col=target_col,
            similarity_result=sim_res,
        )
    if canon_mode == "emerging_trends" or include_emerging_trends:
        trends_df = detect_emerging_trends_df(
            panel_df,
            window=max(3, int(window)),
            top_k_related=eff_top_k,
            text_cols=text_cols,
            attribute_cols=attribute_cols,
            hierarchy_cols=hierarchy_cols,
            max_lag=eff_max_lag if eff_max_lag > 0 else 7,
            method=method,
            ts_id_col=ts_id_col,
            date_col=date_col,
            target_col=target_col,
            similarity_result=sim_res,
        )

    if canon_mode == "substitutes" and subs_df is not None:
        matches_df = subs_df
    elif canon_mode == "emerging_trends" and trends_df is not None:
        matches_df = trends_df
    elif query_ts_id is not None or canon_mode != "full_history":
        matches_df = find_similar_series_df(
            panel_df,
            query_ts_id=query_ts_id,
            method=method,
            top_k=eff_top_k,
            mode=canon_mode,
            max_lag=eff_max_lag,
            text_cols=text_cols,
            attribute_cols=attribute_cols,
            hierarchy_cols=hierarchy_cols,
            within_hierarchy_level=within_hierarchy_level,
            ts_id_col=ts_id_col,
            date_col=date_col,
            target_col=target_col,
            similarity_result=sim_res if canon_mode == "full_history" else None,
        )
    else:
        matches_df = sim_res.pairs_df

    opt_k = (
        int(clusters_df["similarity_cluster_id"].nunique())
        if not clusters_df.empty and "similarity_cluster_id" in clusters_df.columns
        else 1
    )
    raw_sil = (
        float(clusters_df["silhouette_score"].mean())
        if not clusters_df.empty and "silhouette_score" in clusters_df.columns
        else 0.0
    )
    sil_val = round(raw_sil, 6) if math.isfinite(raw_sil) else None
    raw_mean_sim = float(sim_res.diagnostics.get("mean_pairwise_similarity", 1.0))
    mean_sim = round(raw_mean_sim, 6) if math.isfinite(raw_mean_sim) else None

    pair_limit = min(
        _MAX_SIMILARITY_OUTPUT_ROWS, max(1, eff_top_k * max(1, len(sim_res.matrix_df)))
    )
    out_dict: dict[str, Any] = {
        "status": "ok",
        "method": sim_res.method,
        "mode": str(mode),
        "n_series": len(sim_res.matrix_df),
        "optimal_n_clusters": opt_k,
        "silhouette_score": sil_val,
        "mean_similarity": mean_sim,
        "top_pairs": sim_res.pairs_df.head(pair_limit).to_dict(orient="records"),
        "clusters": clusters_df.head(_MAX_SIMILARITY_OUTPUT_ROWS).to_dict(orient="records"),
        "embeddings": sim_res.embeddings_df.head(_MAX_SIMILARITY_OUTPUT_ROWS).to_dict(
            orient="records"
        ),
        "analog_matches": matches_df.head(_MAX_SIMILARITY_OUTPUT_ROWS).to_dict(orient="records"),
        "diagnostics": dict(sim_res.diagnostics),
    }
    if subs_df is not None:
        out_dict["substitutes"] = subs_df.head(_MAX_SIMILARITY_OUTPUT_ROWS).to_dict(
            orient="records"
        )
    if trends_df is not None:
        out_dict["emerging_trends"] = trends_df.head(_MAX_SIMILARITY_OUTPUT_ROWS).to_dict(
            orient="records"
        )
    return out_dict


def handle_similarity_tool(
    name: str,
    args: dict[str, Any],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Dispatch ``compute_time_series_similarity`` MCP tool calls."""
    _ = name
    return compute_time_series_similarity(
        source_path_or_table=args.get("source_path_or_table"),
        preset=str(args.get("preset", "retail_daily")),
        method=str(args.get("method", "hybrid")),
        query_ts_id=args.get("query_ts_id"),
        mode=str(args.get("mode", "full_history")),
        n_clusters=args.get("n_clusters", "auto"),
        top_k=int(args.get("top_k", 5)),
        max_lag=int(args.get("max_lag", 0)),
        window=int(args.get("window", 14)),
        include_substitutes=bool(args.get("include_substitutes", False)),
        include_emerging_trends=bool(args.get("include_emerging_trends", False)),
        text_cols=args.get("text_cols"),
        attribute_cols=args.get("attribute_cols"),
        hierarchy_cols=args.get("hierarchy_cols"),
        within_hierarchy_level=args.get("within_hierarchy_level"),
        inventory_records=args.get("inventory_records"),
        require_in_stock=bool(args.get("require_in_stock", True)),
        ts_id_col=str(args.get("ts_id_col", "ts_id")),
        date_col=str(args.get("date_col", "ds")),
        target_col=str(args.get("target_col", "y")),
        freq=str(args.get("freq", "D")),
        project_id=args.get("project_id"),
        records=args.get("records"),
        n_series=int(args.get("n_series", 4)),
        repo_root=repo_root,
    )
