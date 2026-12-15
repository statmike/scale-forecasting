"""MCP handler and public API for multi-modal ``compute_time_series_similarity``.

Fixes P0-02 (workspace-confined file reads), P0-06 (finite metrics), P0-55 (no
silent synthetic fallback on missing files/BQ tables), and P1-G2-07 (passes
``similarity_result=sim_res`` to avoid 2-3x redundant matrix recomputation, plus
bounds serialized output rows).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ..errors import ConfigError
from .validation import resolve_safe_read_path

_MAX_SIMILARITY_OUTPUT_ROWS = 500
_MAX_BQ_SIMILARITY_ROWS = 100_000
_LOCAL_FILE_SUFFIXES: frozenset[str] = frozenset(
    {".csv", ".parquet", ".json", ".tsv", ".txt", ".xlsx", ".feather"}
)
_BQ_TABLE_REF_RE = re.compile(r"^[A-Za-z0-9_-]+\.[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)?$")
_BQ_TABLE_FQN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}\.[A-Za-z0-9_]+\.[A-Za-z0-9_]+$")
_BQ_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_BQ_COL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,299}$")
_PLAYGROUND_PRESETS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "retail_daily": MappingProxyType(
            {"freq": "D", "history": 365, "with_exog": True, "with_hierarchy": True}
        ),
        "retail_weekly": MappingProxyType(
            {"freq": "W", "history": 156, "with_exog": True, "with_hierarchy": True}
        ),
        "energy_hourly": MappingProxyType(
            {"freq": "H", "history": 336, "with_exog": True, "with_hierarchy": False}
        ),
        "hourly": MappingProxyType(
            {"freq": "H", "history": 336, "with_exog": True, "with_hierarchy": False}
        ),
        "finance_monthly": MappingProxyType(
            {"freq": "MS", "history": 60, "with_exog": True, "with_hierarchy": False}
        ),
        "monthly": MappingProxyType(
            {"freq": "MS", "history": 60, "with_exog": True, "with_hierarchy": False}
        ),
        "supply_chain": MappingProxyType(
            {"freq": "D", "history": 365, "with_exog": True, "with_hierarchy": True}
        ),
    }
)


def _looks_like_bq_table_ref(src: str, repo_root: Path | None) -> bool:
    """Return True when ``src`` is a 2- or 3-part BigQuery table ref rather than a local path."""
    if "/" in src or "\\" in src or ".." in src or src.startswith((".", "~")):
        return False
    suffix = Path(src).suffix.lower()
    if suffix in _LOCAL_FILE_SUFFIXES:
        return False
    if Path(src).exists() or (repo_root is not None and (repo_root / src).exists()):
        return False
    return bool(_BQ_TABLE_REF_RE.fullmatch(src))


def _load_bigquery_similarity_panel(
    table_ref: str,
    *,
    project_id: str | None,
    ts_id_col: str,
    date_col: str,
    target_col: str,
    extra_cols: Sequence[str],
) -> Any:
    """Load a bounded panel DataFrame from BigQuery with validated backtick-quoted identifiers."""
    from ..registry.tables import bigquery_client
    from ..settings import Settings

    if not isinstance(table_ref, str) or not _BQ_TABLE_REF_RE.fullmatch(table_ref):
        raise ConfigError(f"Invalid BigQuery table reference: {table_ref!r}")
    if project_id is not None and (
        not isinstance(project_id, str) or not _BQ_PROJECT_ID_RE.fullmatch(project_id)
    ):
        raise ConfigError(f"Invalid BigQuery project_id: {project_id!r}")

    parts = table_ref.split(".")
    eff_project: str | None
    if len(parts) == 3:
        eff_project = project_id or parts[0]
        full_table = table_ref
    elif len(parts) == 2:
        eff_project = project_id
        if not eff_project:
            try:
                eff_project = Settings.resolve().project_id
            except ConfigError:
                eff_project = None
        if not eff_project:
            raise ConfigError(
                "BigQuery table reference requires a 3-part 'project.dataset.table' name or "
                "explicit 'project_id'."
            )
        full_table = f"{eff_project}.{table_ref}"
    else:
        raise ConfigError(f"Invalid BigQuery table reference: {table_ref!r}")

    if not _BQ_PROJECT_ID_RE.fullmatch(eff_project):
        raise ConfigError(f"Invalid BigQuery project_id: {eff_project!r}")
    if not _BQ_TABLE_FQN_RE.fullmatch(full_table):
        raise ConfigError(f"Invalid fully qualified BigQuery table reference: {full_table!r}")

    select_cols: list[str] = []
    for col in (ts_id_col, date_col, target_col, *extra_cols):
        if col and col not in select_cols:
            if not _BQ_COL_RE.fullmatch(col):
                raise ConfigError(f"Invalid BigQuery column identifier: {col!r}")
            select_cols.append(col)

    q_cols = ", ".join(f"`{col}`" for col in select_cols)
    sql = (
        f"SELECT {q_cols} FROM `{full_table}` "
        f"ORDER BY `{ts_id_col}`, `{date_col}` "
        f"LIMIT {_MAX_BQ_SIMILARITY_ROWS}"
    )
    client = bigquery_client(
        eff_project,
        purpose="compute_time_series_similarity BigQuery table read",
    )
    return client.query(sql).to_dataframe()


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

    extra_cols: list[str] = []
    if isinstance(text_cols, str):
        extra_cols.append(text_cols)
    elif text_cols:
        extra_cols.extend(str(c) for c in text_cols)
    if attribute_cols:
        extra_cols.extend(str(c) for c in attribute_cols)
    if hierarchy_cols:
        extra_cols.extend(str(c) for c in hierarchy_cols)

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
        elif _looks_like_bq_table_ref(src_str, repo_root):
            panel_df = _load_bigquery_similarity_panel(
                src_str,
                project_id=project_id,
                ts_id_col=ts_id_col,
                date_col=date_col,
                target_col=target_col,
                extra_cols=extra_cols,
            )
        else:
            safe_path = resolve_safe_read_path(
                src_str,
                repo_root=repo_root,
                allowed_suffixes=frozenset({".csv", ".parquet", ".json"}),
            )
            suffix = safe_path.suffix.lower()
            if suffix == ".parquet":
                panel_df = pd.read_parquet(safe_path)
            elif suffix == ".json":
                panel_df = pd.read_json(safe_path)
            else:
                panel_df = pd.read_csv(safe_path)
    else:
        preset_key = str(preset or "retail_daily").strip()
        if preset_key in BENCHMARK_NAMES:
            panel_df = load_benchmark(preset_key, n_series=max(2, int(n_series))).df.copy()
        elif preset_key in _PLAYGROUND_PRESETS:
            preset_cfg = _PLAYGROUND_PRESETS[preset_key]
            eff_freq = freq if freq != "D" else str(preset_cfg["freq"])
            panel_df = sample_data(
                n_series=max(2, int(n_series)),
                history=int(preset_cfg["history"]),
                freq=eff_freq,
                with_exog=bool(preset_cfg["with_exog"]),
                with_hierarchy=bool(preset_cfg["with_hierarchy"]),
            )
        else:
            raise ConfigError(
                f"Unknown playground preset {preset_key!r}. Supported presets: "
                f"{sorted(_PLAYGROUND_PRESETS)} or a benchmark name in BENCHMARK_NAMES."
            )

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
