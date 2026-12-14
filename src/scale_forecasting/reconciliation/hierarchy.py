"""Spatial hierarchy specification, summing matrix construction, and node completeness."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ..errors import ConfigError, DataError

if TYPE_CHECKING:
    from ..config_schema import RunConfig

TOTAL_NODE_ID = "__total__"

TOTAL_NODE_ID = "__total__"
# 80% normal quantile (z_{0.90}) matching the suite's 80% prediction interval convention.
_Z_80 = 1.2815515655446004
_VAR_FLOOR = 1e-8


@dataclass(frozen=True)
class HierarchySpec:
    """The structural definition of a hierarchical or grouped time-series panel.

    Attributes:
        node_ids: Ordered tuple of all ``n`` series identifiers in the hierarchy
            (``n_aggregated`` upper nodes followed by ``n_bottom`` bottom-level series).
        bottom_ids: Ordered tuple of the ``n_bottom`` leaf series identifiers.
        level_nodes: Mapping from level key (``"__total__"``, ``"region"``,
            ``"region/category"``, ``"__bottom__"``) to the ordered node identifiers at that level.
        summing_matrix: Binary matrix ``S`` of shape ``(n_nodes, n_bottom)`` with ``S[i, j] = 1.0``
            iff bottom series ``j`` aggregates into node ``i``. The bottom ``n_bottom`` rows form
            the identity matrix ``I_{n_bottom}``.
    """

    node_ids: tuple[str, ...]
    bottom_ids: tuple[str, ...]
    level_nodes: dict[str, tuple[str, ...]]
    summing_matrix: np.ndarray

    @property
    def n_nodes(self) -> int:
        """Total number of series in the hierarchy (`n_aggregated + n_bottom`)."""
        return len(self.node_ids)

    @property
    def n_bottom(self) -> int:
        """Number of bottom-level leaf series (`n_b`)."""
        return len(self.bottom_ids)

    @property
    def n_aggregated(self) -> int:
        """Number of upper-level aggregated series (`n_a = n_nodes - n_bottom`)."""
        return len(self.node_ids) - len(self.bottom_ids)

    @property
    def structural_weights(self) -> np.ndarray:
        """Number of bottom-level series summed into each node (`w = S @ 1_{n_b}`)."""
        return self.summing_matrix.sum(axis=1)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HierarchySpec):
            return False
        return (
            self.node_ids == other.node_ids
            and self.bottom_ids == other.bottom_ids
            and self.level_nodes == other.level_nodes
            and np.array_equal(self.summing_matrix, other.summing_matrix)
        )


def _level_key(cols: Sequence[str]) -> str:
    return "/".join(cols)


def _format_node_id(cols: Sequence[str], values: tuple[object, ...]) -> str:
    return "/".join(f"{col}={val}" for col, val in zip(cols, values, strict=True))


def materialize_similarity_hierarchy(
    panel: pd.DataFrame,
    cfg: RunConfig | None = None,
    *,
    n_clusters: int | Literal["auto"] = "auto",
    method: str = "hybrid",
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    cluster_col: str = "similarity_cluster_id",
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Cluster bottom-level series by trajectory similarity and attach ``similarity_cluster_id``."""
    id_col = cfg.data.ts_id_col if cfg is not None else ts_id_col
    dcol = cfg.data.date_col if cfg is not None else date_col
    tcol = cfg.data.target_col if cfg is not None else target_col
    if cfg is not None:
        if n_clusters == "auto":
            n_clusters = getattr(cfg.hierarchy, "similarity_n_clusters", "auto")
        if method == "hybrid":
            method = str(getattr(cfg.hierarchy, "similarity_method", "hybrid"))

    if panel.empty:
        out = panel.copy()
        if cluster_col not in out.columns:
            out[cluster_col] = pd.Series(dtype=str)
        return out, {}

    from ..similarity import cluster_by_similarity_df

    id_series = panel[id_col].astype(str)
    is_agg = id_series.str.startswith(TOTAL_NODE_ID) | id_series.str.contains("=", regex=False)
    bottom_only = panel[~is_agg].copy()
    if bottom_only.empty:
        bottom_only = panel.copy()

    eff_min_size = 1 if (isinstance(n_clusters, int) or bottom_only[id_col].nunique() < 4) else 2
    cluster_res = cluster_by_similarity_df(
        bottom_only,
        n_clusters=n_clusters,
        method=method,
        min_cluster_size=eff_min_size,
        ts_id_col=id_col,
        date_col=dcol,
        target_col=tcol,
        cluster_col=cluster_col,
    )
    if isinstance(cluster_res, tuple):
        _, cluster_map = cluster_res
    else:
        c_col = (
            cluster_col
            if cluster_col in cluster_res.columns
            else (
                "similarity_cluster_id"
                if "similarity_cluster_id" in cluster_res.columns
                else "cluster_id"
            )
        )
        t_col_res = id_col if id_col in cluster_res.columns else "ts_id"
        cluster_map = dict(
            zip(
                cluster_res[t_col_res].astype(str),
                cluster_res[c_col].astype(str),
                strict=False,
            )
        )
    out = panel.copy()
    out[cluster_col] = out[id_col].astype(str).map(cluster_map).fillna(TOTAL_NODE_ID)
    return out, dict(cluster_map)


def build_hierarchy(
    panel: pd.DataFrame,
    cfg: RunConfig,
) -> tuple[pd.DataFrame, HierarchySpec]:
    """Aggregate a bottom-level panel across ``cfg.hierarchy.levels`` and build ``S`` (pure).

    Given a bottom-level DataFrame containing ``cfg.data.ts_id_col``, ``cfg.data.date_col``,
    ``cfg.data.target_col``, the hierarchy attribute columns named in ``cfg.hierarchy.levels``
    (including auto-discovered ``similarity_cluster_id`` when ``cfg.hierarchy.similarity_hierarchy``
    is enabled), and any declared covariates:

    1. Prepends the top-level total series (``ts_id == "__total__"``).
    2. Builds one aggregated series per distinct group tuple at each level in
       ``cfg.hierarchy.levels`` (skipping any level whose node IDs would duplicate an already-added
       level). Target values (``y``) are summed across constituent bottom series at each date;
       numeric covariate columns are averaged across constituent bottom series so rates and
       bounded indicators stay on scale.
    3. Appends the bottom-level leaf series and constructs the binary summing matrix
       ``S`` of shape ``(n_total, n_bottom)``.

    Returns ``(hierarchical_panel, HierarchySpec)``.
    """
    eff_levels_attr = getattr(cfg.hierarchy, "effective_levels", None)
    raw_levels = eff_levels_attr if eff_levels_attr is not None else cfg.hierarchy.levels
    levels: list[list[str]] = [list(lvl) for lvl in raw_levels]
    if (
        getattr(cfg.hierarchy, "similarity_hierarchy", False)
        and ["similarity_cluster_id"] not in levels
    ):
        levels.append(["similarity_cluster_id"])

    if not levels:
        raise ConfigError(
            "build_hierarchy requires at least one level in cfg.hierarchy.levels "
            "(e.g. [['region'], ['region', 'category']]) or similarity_hierarchy=True"
        )

    id_col = cfg.data.ts_id_col
    date_col = cfg.data.date_col
    target_col = cfg.data.target_col

    all_level_cols = {col for level in levels for col in level}
    if "similarity_cluster_id" in all_level_cols and "similarity_cluster_id" not in panel.columns:
        panel, _ = materialize_similarity_hierarchy(
            panel,
            cfg,
            ts_id_col=id_col,
            date_col=date_col,
            target_col=target_col,
        )

    required_cols = {id_col, date_col, target_col, *all_level_cols}
    missing = sorted(required_cols - set(panel.columns))
    if missing:
        raise DataError(f"Panel is missing required hierarchy/data columns: {missing}")

    # Filter out any pre-existing aggregate nodes if build_hierarchy is called idempotently.
    agg_prefixes = (TOTAL_NODE_ID, *(f"{col}=" for col in all_level_cols))
    bottom_df = panel[~panel[id_col].astype(str).str.startswith(agg_prefixes)].copy()
    bottom_df[id_col] = bottom_df[id_col].astype(str)
    bottom_ids = tuple(sorted(bottom_df[id_col].unique()))
    if not bottom_ids:
        raise DataError("Cannot build hierarchy from an empty bottom-level panel")

    bottom_idx = {ts_id: idx for idx, ts_id in enumerate(bottom_ids)}
    n_b = len(bottom_ids)

    # Map each bottom series to its hierarchy attributes (one row per bottom series).
    attr_cols = sorted(all_level_cols)
    if attr_cols:
        nunique_per_series = bottom_df.groupby(id_col, sort=False)[attr_cols].nunique(dropna=False)
        if not nunique_per_series.empty and int(nunique_per_series.to_numpy().max()) > 1:
            raise DataError(
                "Each bottom-level series must have unambiguous, time-invariant hierarchy "
                "attributes"
            )
    series_attrs = (
        bottom_df[[id_col, *attr_cols]]
        .drop_duplicates(subset=[id_col], keep="first")
        .set_index(id_col)
    )
    if len(series_attrs) != n_b:
        raise DataError("Each bottom-level series must have unambiguous hierarchy attributes")

    cov_cols = [
        c
        for c in cfg.features.all_covariates
        if c in bottom_df.columns and c not in {id_col, date_col, target_col}
    ]

    agg_frames: list[pd.DataFrame] = []
    s_rows: list[np.ndarray] = []
    node_ids: list[str] = []
    level_nodes: dict[str, tuple[str, ...]] = {}

    def _aggregate_group(group_df: pd.DataFrame, node_id: str) -> pd.DataFrame:
        grouped = group_df.groupby(date_col, as_index=False, sort=True)
        agg_spec: dict[str, str] = {target_col: "sum"}
        non_num_vals: dict[str, Any] = {}
        for cov in cov_cols:
            if pd.api.types.is_numeric_dtype(group_df[cov]):
                agg_spec[cov] = "mean"
            else:
                uniq = group_df[cov].dropna().unique()
                non_num_vals[cov] = uniq[0] if len(uniq) == 1 else TOTAL_NODE_ID
        out = grouped.agg(agg_spec)
        for cov, val in non_num_vals.items():
            out[cov] = val
        out[id_col] = node_id
        return out[[id_col, date_col, target_col, *[c for c in cov_cols if c in out.columns]]]

    # 1. Total node ("__total__").
    agg_frames.append(_aggregate_group(bottom_df, TOTAL_NODE_ID))
    s_rows.append(np.ones(n_b, dtype=float))
    node_ids.append(TOTAL_NODE_ID)
    level_nodes[TOTAL_NODE_ID] = (TOTAL_NODE_ID,)

    # 2. Intermediate levels in levels.
    seen_nodes: set[str] = {TOTAL_NODE_ID, *bottom_ids}
    for level in levels:
        lkey = _level_key(level)
        current_level_nodes: list[str] = []
        for raw_vals, grp in bottom_df.groupby(list(level), sort=True):
            vals = raw_vals if isinstance(raw_vals, tuple) else (raw_vals,)
            nid = _format_node_id(level, vals)
            if nid in seen_nodes:
                raise DataError(
                    f"Hierarchy node ID collision on '{nid}' at level {level}; "
                    "ensure level column names and values produce distinct node IDs."
                )
            seen_nodes.add(nid)
            current_level_nodes.append(nid)
            node_ids.append(nid)
            agg_frames.append(_aggregate_group(grp, nid))

            member_ids = grp[id_col].unique()
            row = np.zeros(n_b, dtype=float)
            for mid in member_ids:
                row[bottom_idx[str(mid)]] = 1.0
            s_rows.append(row)
        level_nodes[lkey] = tuple(current_level_nodes)

    # 3. Bottom level.
    keep_cols = [id_col, date_col, target_col, *cov_cols]
    bottom_clean = (
        bottom_df[keep_cols]
        .sort_values([id_col, date_col], kind="mergesort")
        .reset_index(drop=True)
    )
    node_ids.extend(bottom_ids)
    level_nodes["__bottom__"] = bottom_ids
    s_bottom = np.eye(n_b, dtype=float)
    s_matrix = np.vstack([*s_rows, s_bottom]) if s_rows else s_bottom

    full_panel = pd.concat([*agg_frames, bottom_clean], ignore_index=True)
    spec = HierarchySpec(
        node_ids=tuple(node_ids),
        bottom_ids=bottom_ids,
        level_nodes=level_nodes,
        summing_matrix=s_matrix,
    )
    return full_panel, spec


def ensure_hierarchy_nodes_present(
    df: pd.DataFrame,
    spec: HierarchySpec,
    *,
    ts_id_col: str = "ts_id",
    date_col: str = "forecast_date",
    target_col: str = "yhat",
) -> pd.DataFrame:
    """Synthesize any missing upper-level hierarchy nodes from bottom-level rows when all bottom
    series in ``spec.bottom_ids`` are present.
    """
    if df is None or df.empty or ts_id_col not in df.columns or spec.n_aggregated == 0:
        return df

    present_ids = set(df[ts_id_col].astype(str).unique())
    agg_ids = list(spec.node_ids[: spec.n_aggregated])
    bottom_ids = list(spec.bottom_ids)
    # Fast path: all nodes already present, or bottom nodes themselves are incomplete.
    if all(nid in present_ids for nid in spec.node_ids) or not all(
        bid in present_ids for bid in bottom_ids
    ):
        return df

    dcol = date_col
    if dcol not in df.columns:
        for cand in ("forecast_date", "ds", "date"):
            if cand in df.columns:
                dcol = cand
                break
    if dcol not in df.columns:
        return df

    group_cols = [c for c in ("model_type", "fold_id", "cutoff_date", dcol) if c in df.columns]
    s_agg = spec.summing_matrix[: spec.n_aggregated]
    sum_cols = [
        c
        for c in ("yhat", "yhat_raw", "yhat_adjusted", "y_true", "y", target_col)
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]
    # Deduplicate sum_cols while preserving order.
    sum_cols = list(dict.fromkeys(sum_cols))
    has_intervals = (
        "yhat" in df.columns
        and "yhat_lower" in df.columns
        and "yhat_upper" in df.columns
        and pd.api.types.is_numeric_dtype(df["yhat_lower"])
        and pd.api.types.is_numeric_dtype(df["yhat_upper"])
    )

    synth_rows: list[dict[str, Any]] = []
    for _gkey, grp in df.groupby(group_cols, sort=False):
        grp_ids = set(grp[ts_id_col].astype(str).unique())
        missing_agg_indices = [i for i, nid in enumerate(agg_ids) if nid not in grp_ids]
        if not missing_agg_indices or not all(bid in grp_ids for bid in bottom_ids):
            continue

        indexed = grp.drop_duplicates(subset=[ts_id_col], keep="first").set_index(ts_id_col)
        b_slice = indexed.reindex(bottom_ids)
        template_row = b_slice.iloc[0].to_dict()

        col_mats: dict[str, np.ndarray] = {}
        for col in sum_cols:
            col_mats[col] = s_agg @ b_slice[col].to_numpy(dtype=float)

        hw_agg: np.ndarray | None = None
        if has_intervals:
            b_hw = 0.5 * np.maximum(
                0.0,
                b_slice["yhat_upper"].to_numpy(dtype=float)
                - b_slice["yhat_lower"].to_numpy(dtype=float),
            )
            hw_agg = np.sqrt(np.maximum(0.0, s_agg @ (b_hw**2)))

        for agg_idx in missing_agg_indices:
            nid = agg_ids[agg_idx]
            row_dict: dict[str, Any] = {str(k): v for k, v in template_row.items()}
            row_dict[ts_id_col] = nid
            for col, agg_vals in col_mats.items():
                row_dict[col] = float(agg_vals[agg_idx])
            if hw_agg is not None and "yhat" in col_mats:
                yhat_val = float(col_mats["yhat"][agg_idx])
                row_dict["yhat_lower"] = yhat_val - float(hw_agg[agg_idx])
                row_dict["yhat_upper"] = yhat_val + float(hw_agg[agg_idx])
            if "residual" in row_dict and "y_true" in row_dict and "yhat" in row_dict:
                row_dict["residual"] = float(row_dict["y_true"]) - float(row_dict["yhat"])
            synth_rows.append(row_dict)

    if not synth_rows:
        return df

    synth_df = pd.DataFrame(synth_rows, columns=df.columns)
    out = pd.concat([df, synth_df], ignore_index=True)
    out.attrs.update(df.attrs)
    return out


level_key = _level_key
