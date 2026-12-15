"""Predecessor-to-successor SKU supersession stitching."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

if TYPE_CHECKING:
    pass
from ..errors import get_logger

_log = get_logger(__name__)


def apply_supersession_map(
    panel_df: pd.DataFrame,
    supersession_map: Mapping[str, str] | None,
    *,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    overlap_mode: Literal["auto", "sum", "successor_only"] = "auto",
    drop_predecessors: bool = False,
) -> pd.DataFrame:
    """Splice predecessor SKU histories onto successor SKUs across multi-generation chains.

    Supports both ``{successor_id: predecessor_id}`` and ``{predecessor_id: successor_id}`` map
    orientations by automatically orienting each linked pair from the earlier-starting series
    (predecessor) to the later-starting series (successor), resolving multi-generation chains
    (``v1 -> v2 -> v3``) in topological order, and reconciling phase-out/phase-in overlap windows.
    """
    if (
        panel_df is None
        or panel_df.empty
        or not supersession_map
        or ts_id_col not in panel_df.columns
    ):
        return panel_df.copy() if panel_df is not None else pd.DataFrame()

    work = panel_df.copy()
    has_dates = date_col in work.columns
    has_target = target_col in work.columns

    # Summarize start date and observation count per ts_id to orient edges deterministically.
    min_ds_by_id: dict[str, Any] = {}
    n_obs_by_id: dict[str, int] = {}
    frames_by_id: dict[str, pd.DataFrame] = {}
    for raw_id, grp in work.groupby(ts_id_col, sort=False):
        tid = str(raw_id)
        sorted_grp = grp.sort_values(date_col).reset_index(drop=True) if has_dates else grp.copy()
        frames_by_id[tid] = sorted_grp
        if has_dates and not sorted_grp.empty:
            non_na_ds = sorted_grp[date_col].dropna()
            if not non_na_ds.empty:
                min_ds_by_id[tid] = non_na_ds.iloc[0]
        if has_target and not sorted_grp.empty:
            n_obs_by_id[tid] = int(
                pd.to_numeric(sorted_grp[target_col], errors="coerce").notna().sum()
            )
        else:
            n_obs_by_id[tid] = len(sorted_grp)

    # Orient each (k, v) pair into pred -> succ
    pred_of: dict[str, str] = {}
    for raw_k, raw_v in supersession_map.items():
        k, v = str(raw_k).strip(), str(raw_v).strip()
        if not k or not v or k == v:
            continue
        ds_k, ds_v = min_ds_by_id.get(k), min_ds_by_id.get(v)
        n_k, n_v = n_obs_by_id.get(k, 0), n_obs_by_id.get(v, 0)
        if ds_k is not None and ds_v is not None and ds_k != ds_v:
            if ds_k < ds_v:
                pred, succ = k, v
            else:
                pred, succ = v, k
        elif n_k != n_v:
            if n_k > n_v:
                pred, succ = k, v
            else:
                pred, succ = v, k
        else:
            # Default orientation: {successor_id: predecessor_id}
            pred, succ = v, k
        pred_of[succ] = pred

    if not pred_of:
        return work

    # Resolve topological order across multi-generation chains (v1 -> v2 -> v3)
    chains_by_succ: dict[str, list[str]] = {}
    for succ in sorted(pred_of.keys()):
        chain: list[str] = []
        curr = succ
        visited: set[str] = {succ}
        while curr in pred_of:
            p = pred_of[curr]
            if p in visited:
                break
            visited.add(p)
            chain.append(p)
            curr = p
        chain.reverse()  # oldest ancestor first: [v1, v2] for succ=v3
        chains_by_succ[succ] = chain

    # Sort successors by chain depth so v1 -> v2 splices before v2 -> v3
    ordered_succs = sorted(chains_by_succ.keys(), key=lambda s: (len(chains_by_succ[s]), s))
    all_predecessors: set[str] = set(pred_of.values())

    meta_cols = [c for c in work.columns if c not in {ts_id_col, date_col, target_col}]

    for succ in ordered_succs:
        pred = pred_of[succ]
        df_pred = frames_by_id.get(pred)
        df_succ = frames_by_id.get(succ)
        if df_pred is None or df_pred.empty:
            continue
        if df_succ is None or df_succ.empty:
            spliced = df_pred.copy()
            spliced[ts_id_col] = succ
            frames_by_id[succ] = spliced
            continue

        if not has_dates:
            spliced = pd.concat([df_pred.assign(**{ts_id_col: succ}), df_succ], ignore_index=True)
            frames_by_id[succ] = spliced
            continue

        succ_min_ds = df_succ[date_col].min()
        df_before = df_pred[df_pred[date_col] < succ_min_ds].copy()
        df_overlap_pred = df_pred[df_pred[date_col] >= succ_min_ds].copy()

        # Stamp successor ID and constant static metadata onto prepended predecessor rows
        df_before[ts_id_col] = succ
        for mcol in meta_cols:
            if mcol in df_succ.columns:
                non_na = df_succ[mcol].dropna()
                if not non_na.empty and non_na.nunique() == 1:
                    df_before[mcol] = non_na.iloc[0]

        df_succ_adj = df_succ.copy()
        if not df_overlap_pred.empty and has_target:
            ov_map = df_overlap_pred.groupby(date_col, sort=False)[target_col].sum().to_dict()
            common_mask = df_succ_adj[date_col].isin(ov_map.keys())
            if common_mask.any():
                y_succ_ov = pd.to_numeric(
                    df_succ_adj.loc[common_mask, target_col], errors="coerce"
                ).fillna(0.0)
                y_pred_ov = (
                    df_succ_adj.loc[common_mask, date_col].map(ov_map).astype(float).fillna(0.0)
                )
                should_sum = overlap_mode == "sum"
                if overlap_mode == "auto":
                    if not df_before.empty:
                        mu_pre = float(pd.to_numeric(df_before[target_col], errors="coerce").mean())
                        mu_succ = float(y_succ_ov.mean())
                        mu_sum = float((y_succ_ov + y_pred_ov).mean())
                        should_sum = abs(mu_sum - mu_pre) <= abs(mu_succ - mu_pre)
                    else:
                        should_sum = True
                if should_sum:
                    df_succ_adj.loc[common_mask, target_col] = (y_succ_ov + y_pred_ov).to_numpy(
                        dtype=float
                    )

        spliced = (
            pd.concat([df_before, df_succ_adj], ignore_index=True)
            .sort_values(date_col)
            .reset_index(drop=True)
        )
        frames_by_id[succ] = spliced

    kept_ids = [
        tid
        for tid in frames_by_id
        if not (drop_predecessors and tid in all_predecessors and tid not in chains_by_succ)
    ]
    if drop_predecessors:
        kept_ids = [tid for tid in frames_by_id if tid not in all_predecessors]

    out_frames = [frames_by_id[tid] for tid in kept_ids if not frames_by_id[tid].empty]
    out_df = pd.concat(out_frames, ignore_index=True) if out_frames else work.iloc[0:0].copy()
    out_df.attrs["supersession_chains"] = {
        succ: {
            "predecessors": chains_by_succ[succ],
            "spliced_n_obs": len(frames_by_id.get(succ, ())),
        }
        for succ in ordered_succs
    }
    return out_df
