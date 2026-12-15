"""Hierarchy specification inference and bottom covariance matrix construction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from ..config import RunConfig
from ..errors import ConfigError, get_logger
from ..reconciliation import (
    TOTAL_NODE_ID,
    HierarchySpec,
    build_hierarchy,
    residual_matrix,
    schafer_strimmer_shrinkage,
)
from .contracts import VAR_FLOOR as _VAR_FLOOR

_log = get_logger(__name__)


def _build_flat_hierarchy_spec(
    bottom_ids: Sequence[str], total_id: str = TOTAL_NODE_ID
) -> HierarchySpec:
    b_tuple = tuple(str(x) for x in bottom_ids)
    n_b = len(b_tuple)
    s_mat = np.vstack([np.ones((1, n_b), dtype=float), np.eye(n_b, dtype=float)])
    return HierarchySpec(
        node_ids=(total_id, *b_tuple),
        bottom_ids=b_tuple,
        level_nodes={total_id: (total_id,), "__bottom__": b_tuple},
        summing_matrix=s_mat,
    )


def _canonicalize_sim_cluster_node_id(
    nid: str,
    *,
    bottom_ids: set[str] | None = None,
) -> str:
    """Canonicalize shorthand similarity-cluster aliases (e.g. ``'__sim_cluster_0__'``,
    ``'sim_cluster_0'``, ``'cluster_0'``) to ``'similarity_cluster_id=cluster_0'``."""
    s = str(nid).strip()
    if s.startswith("__sim_cluster_") and s.endswith("__"):
        cid = s[len("__sim_cluster_") : -2]
        if cid:
            return f"similarity_cluster_id=cluster_{cid}"
    if s.startswith("sim_cluster_"):
        cid = s[len("sim_cluster_") :]
        if cid:
            return f"similarity_cluster_id=cluster_{cid}"
    if s.startswith("__cluster_") and s.endswith("__"):
        cid = s[len("__cluster_") : -2]
        if cid:
            return f"similarity_cluster_id=cluster_{cid}"
    if (
        s.startswith("cluster_")
        and s[len("cluster_") :].isdigit()
        and (bottom_ids is None or s not in bottom_ids)
    ):
        return f"similarity_cluster_id={s}"
    return s


def _infer_hierarchy_spec_from_frame(
    df: pd.DataFrame,
    *,
    hier_spec: HierarchySpec | None,
    cfg: RunConfig | Mapping[str, Any] | None,
    history_df: pd.DataFrame | None,
    ts_id_col: str,
    date_col: str,
    target_node: str | None = None,
    raw_target: Any = None,
    similarity_hierarchy: bool = False,
    similarity_n_clusters: int | Literal["auto"] = "auto",
    similarity_method: str = "hybrid",
) -> tuple[HierarchySpec, bool]:
    """Resolve `(HierarchySpec, include_agg_nodes_in_output)` from spec, config, or frame IDs."""
    if hier_spec is not None:
        return hier_spec, True

    parsed_cfg: RunConfig | None = None
    if isinstance(cfg, RunConfig):
        parsed_cfg = cfg
    elif isinstance(cfg, Mapping):
        try:
            parsed_cfg = RunConfig.model_validate(cfg)
        except Exception as _exc:  # noqa: BLE001 - fallback when partial dict is passed
            _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
            parsed_cfg = None

    if (
        parsed_cfg is not None
        and (
            parsed_cfg.hierarchy.levels
            or getattr(parsed_cfg.hierarchy, "similarity_hierarchy", False)
        )
        and history_df is not None
        and not history_df.empty
    ):
        needed = {c for lvl in parsed_cfg.hierarchy.levels for c in lvl} - {"similarity_cluster_id"}
        if needed.issubset(history_df.columns):
            _, built_spec = build_hierarchy(history_df, parsed_cfg)
            return built_spec, True

    unique_ids = [str(x) for x in df[ts_id_col].drop_duplicates().tolist()]
    has_total = TOTAL_NODE_ID in unique_ids
    inter_ids = [nid for nid in unique_ids if nid != TOTAL_NODE_ID and "=" in nid]
    bottom_ids = sorted([nid for nid in unique_ids if nid != TOTAL_NODE_ID and "=" not in nid])

    if not bottom_ids:
        # All IDs have '=' or only __total__ exists; treat non-total IDs as bottom leaves.
        bottom_ids = sorted([nid for nid in unique_ids if nid != TOTAL_NODE_ID])
        inter_ids = []
        if not bottom_ids and has_total:
            bottom_ids = [TOTAL_NODE_ID]
            has_total = False

    bottom_set = set(bottom_ids)
    # Inspect target_node and raw_target for any requested intermediate nodes (e.g.,
    # "similarity_cluster_id=cluster_0", "__sim_cluster_0__", or "region=North") even when df only
    # has flat leaf rows.
    extra_inter_candidates: list[str] = []
    if target_node:
        cand_tn = _canonicalize_sim_cluster_node_id(str(target_node), bottom_ids=bottom_set)
        if cand_tn != TOTAL_NODE_ID and "=" in cand_tn:
            extra_inter_candidates.append(cand_tn)
    if isinstance(raw_target, Mapping):
        for k in raw_target:
            ks = _canonicalize_sim_cluster_node_id(str(k), bottom_ids=bottom_set)
            if ks != TOTAL_NODE_ID and "=" in ks:
                extra_inter_candidates.append(ks)
    elif isinstance(raw_target, pd.DataFrame) and ts_id_col in raw_target.columns:
        for k in raw_target[ts_id_col].dropna().astype(str).unique().tolist():
            ks = _canonicalize_sim_cluster_node_id(k, bottom_ids=bottom_set)
            if ks != TOTAL_NODE_ID and "=" in ks:
                extra_inter_candidates.append(ks)

    ref_df = history_df.copy() if (history_df is not None and not history_df.empty) else df.copy()
    needs_sim_cluster = (
        bool(similarity_hierarchy)
        or (parsed_cfg is not None and getattr(parsed_cfg.hierarchy, "similarity_hierarchy", False))
        or any("similarity_cluster_id=" in cand for cand in [*inter_ids, *extra_inter_candidates])
    )

    if needs_sim_cluster and "similarity_cluster_id" not in ref_df.columns and len(bottom_ids) >= 1:
        from ..similarity import cluster_by_similarity_df

        ref_dcol = "ds" if "ds" in ref_df.columns else date_col
        ref_tcol = "y" if "y" in ref_df.columns else ("yhat" if "yhat" in ref_df.columns else "y")
        n_clust: int | Literal["auto"] = (
            similarity_n_clusters
            if similarity_n_clusters != "auto"
            else (
                getattr(parsed_cfg.hierarchy, "similarity_n_clusters", "auto")
                if parsed_cfg is not None
                else "auto"
            )
        )
        sim_method = (
            str(similarity_method)
            if similarity_method != "hybrid"
            else (
                str(getattr(parsed_cfg.hierarchy, "similarity_method", "hybrid"))
                if parsed_cfg is not None
                else "hybrid"
            )
        )
        bottom_ref = ref_df[ref_df[ts_id_col].astype(str).isin(bottom_ids)].copy()
        if not bottom_ref.empty and ref_tcol in bottom_ref.columns:
            eff_min_size = 1 if (isinstance(n_clust, int) or len(bottom_ids) < 4) else 2
            cluster_res = cluster_by_similarity_df(
                bottom_ref,
                n_clusters=n_clust,
                method=sim_method,
                min_cluster_size=eff_min_size,
                ts_id_col=ts_id_col,
                date_col=ref_dcol,
                target_col=ref_tcol,
                cluster_col="similarity_cluster_id",
            )
            if isinstance(cluster_res, tuple):
                _, cmap = cluster_res
            else:
                c_col = (
                    "similarity_cluster_id"
                    if "similarity_cluster_id" in cluster_res.columns
                    else "cluster_id"
                )
                t_col_res = ts_id_col if ts_id_col in cluster_res.columns else "ts_id"
                cmap = dict(
                    zip(
                        cluster_res[t_col_res].astype(str),
                        cluster_res[c_col].astype(str),
                        strict=False,
                    )
                )
            ref_df["similarity_cluster_id"] = (
                ref_df[ts_id_col].astype(str).map(cmap).fillna(TOTAL_NODE_ID)
            )

    if needs_sim_cluster and "similarity_cluster_id" in ref_df.columns:
        for cval in sorted(
            ref_df.loc[ref_df[ts_id_col].astype(str).isin(bottom_ids), "similarity_cluster_id"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        ):
            cand_nid = f"similarity_cluster_id={cval}"
            if cand_nid not in inter_ids:
                inter_ids.append(cand_nid)

    for cand_nid in extra_inter_candidates:
        if cand_nid not in inter_ids and cand_nid not in bottom_ids:
            inter_ids.append(cand_nid)

    if not inter_ids:
        return _build_flat_hierarchy_spec(bottom_ids), has_total

    # Reconstruct S for intermediate nodes ("col=val") from attribute columns or baseline sums.
    n_b = len(bottom_ids)
    b_idx = {bid: i for i, bid in enumerate(bottom_ids)}
    s_rows: list[np.ndarray] = [np.ones(n_b, dtype=float)]
    node_ids: list[str] = [TOTAL_NODE_ID]
    level_nodes: dict[str, list[str]] = {TOTAL_NODE_ID: [TOTAL_NODE_ID]}

    piv_yhat = (
        df.pivot_table(index=date_col, columns=ts_id_col, values="yhat", aggfunc="first")
        if "yhat" in df.columns and date_col in df.columns
        else None
    )

    for nid in inter_ids:
        row = np.zeros(n_b, dtype=float)
        parts = [p.split("=", 1) for p in nid.split("/") if "=" in p]
        lkey = "/".join(p[0] for p in parts) if parts else "level"
        matched = False
        if parts and all(col in ref_df.columns for col, _ in parts):
            mask = pd.Series(True, index=ref_df.index)
            for col, val in parts:
                mask = mask & (ref_df[col].astype(str) == val)
            members = ref_df.loc[mask, ts_id_col].astype(str).unique().tolist()
            for m in members:
                if m in b_idx:
                    row[b_idx[m]] = 1.0
                    matched = True
        if not matched and parts:
            # Match by substring token (e.g., "North" in "North_SKU_1") or exact sum match.
            tokens = [val for _, val in parts]
            for bid, idx in b_idx.items():
                if all(tok in bid for tok in tokens):
                    row[idx] = 1.0
                    matched = True
        if not matched and piv_yhat is not None and nid in piv_yhat.columns and n_b <= 16:
            target_vec = piv_yhat[nid].to_numpy(dtype=float)
            b_mat = piv_yhat.reindex(columns=bottom_ids).to_numpy(dtype=float)
            best_err = float("inf")
            best_mask = np.ones(n_b, dtype=float)
            for mask_int in range(1, 1 << n_b):
                cand = np.array([(mask_int >> j) & 1 for j in range(n_b)], dtype=float)
                err = float(np.max(np.abs(b_mat @ cand - target_vec)))
                if err < best_err:
                    best_err = err
                    best_mask = cand
            if best_err <= 1e-3 * max(1.0, float(np.max(np.abs(target_vec)))):
                row = best_mask
                matched = True
        if not matched:
            row[:] = 1.0

        s_rows.append(row)
        node_ids.append(nid)
        level_nodes.setdefault(lkey, []).append(nid)

    s_mat = np.vstack([*s_rows, np.eye(n_b, dtype=float)])
    node_ids.extend(bottom_ids)
    level_nodes_tuple = {k: tuple(v) for k, v in level_nodes.items()}
    level_nodes_tuple["__bottom__"] = tuple(bottom_ids)
    return (
        HierarchySpec(
            node_ids=tuple(node_ids),
            bottom_ids=tuple(bottom_ids),
            level_nodes=level_nodes_tuple,
            summing_matrix=s_mat,
        ),
        True,
    )


def _resolve_bottom_covariance(
    spec: HierarchySpec,
    method: str,
    weights: str | Mapping[str, float] | Sequence[float] | np.ndarray | None,
    *,
    b_hat: np.ndarray,
    b_var_from_intervals: np.ndarray | None,
    oof_df: pd.DataFrame | None,
    ts_id_col: str,
) -> np.ndarray:
    """Build the `(n_bottom, n_bottom)` covariance matrix `W_cs` for the bottom leaves."""
    n_b = spec.n_bottom
    eff_mode = str(weights if isinstance(weights, str) else method).strip().lower()

    if isinstance(weights, Mapping):
        w_vec = np.array(
            [max(float(weights.get(bid, 1.0)), _VAR_FLOOR) for bid in spec.bottom_ids],
            dtype=float,
        )
        return np.diag(w_vec)
    if isinstance(weights, (Sequence, np.ndarray)) and not isinstance(weights, str):
        arr = np.asarray(weights, dtype=float).reshape(-1)
        if len(arr) != n_b:
            raise ConfigError(
                f"weights array length ({len(arr)}) must match number of bottom series ({n_b})"
            )
        return np.diag(np.maximum(arr, _VAR_FLOOR))

    if eff_mode in {"ols", "wls_struct", "struc", "uniform", "equal"}:
        return np.eye(n_b, dtype=float)

    if eff_mode in {"proportional", "baseline"}:
        scale = np.maximum(np.mean(np.abs(b_hat), axis=1), 1e-3)
        return np.diag(scale)

    res_mat = residual_matrix(oof_df, spec.bottom_ids, ts_id_col=ts_id_col)
    if res_mat is not None and res_mat.shape[0] >= 1:
        if eff_mode in {"wls_var", "oof_variance", "variance"} or res_mat.shape[0] < 2 or n_b == 1:
            var_diag = np.maximum(np.mean(res_mat**2, axis=0), _VAR_FLOOR)
            return np.diag(var_diag)
        w_shrink, _ = schafer_strimmer_shrinkage(res_mat)
        return w_shrink

    if b_var_from_intervals is not None:
        mean_var = np.maximum(np.mean(b_var_from_intervals, axis=1), _VAR_FLOOR)
        return np.diag(mean_var)

    scale = np.maximum(np.mean(np.abs(b_hat), axis=1), 1.0) ** 2
    return np.diag(scale)


build_flat_hierarchy_spec = _build_flat_hierarchy_spec
canonicalize_sim_cluster_node_id = _canonicalize_sim_cluster_node_id
infer_hierarchy_spec_from_frame = _infer_hierarchy_spec_from_frame
resolve_bottom_covariance = _resolve_bottom_covariance
