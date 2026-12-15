"""Per-series ensemble weight resolution, blending, and hierarchy/simplex projection."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..reconciliation import reconcile_matrix
from ..simplex import enforce_simplex_closure

if TYPE_CHECKING:
    from ..reconciliation import HierarchySpec


def _resolve_series_weights(
    weights: Any,
    ts_ids: Sequence[str],
    available_models: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Normalize global `dict[str, float]`, per-series dict, or DataFrame weights."""
    ts_list = [str(t) for t in ts_ids]
    avail_set = {str(m) for m in available_models}

    if isinstance(weights, pd.DataFrame):
        if not {"ts_id", "model_type", "weight"}.issubset(set(weights.columns)):
            raise ValueError(
                "Weights DataFrame must contain columns ['ts_id', 'model_type', 'weight']."
            )
        out_df_map: dict[str, dict[str, float]] = {}
        for _, row in weights.iterrows():
            tid = str(row["ts_id"])
            m_name = str(row["model_type"])
            w_val = float(row["weight"])
            if m_name in avail_set and math.isfinite(w_val):
                out_df_map.setdefault(tid, {})[m_name] = w_val
        if not out_df_map:
            raise ValueError("Weights DataFrame contained no valid model weights.")
        default_w = next(iter(out_df_map.values()))
        return {tid: out_df_map.get(tid, default_w) for tid in ts_list}

    if isinstance(weights, Mapping) and weights:
        first_val = next(iter(weights.values()))
        if isinstance(first_val, Mapping):
            per_series: dict[str, dict[str, float]] = {}
            for tid_k, m_map in weights.items():
                if not isinstance(m_map, Mapping):
                    continue
                filt = {
                    str(m): float(w)
                    for m, w in m_map.items()
                    if str(m) in avail_set and math.isfinite(float(w))
                }
                if filt:
                    per_series[str(tid_k)] = filt
            if not per_series:
                raise ValueError("Per-series weights dict matched no available models.")
            fallback_w = next(iter(per_series.values()))
            return {tid: per_series.get(tid, fallback_w) for tid in ts_list}

        global_w = {
            str(m): float(w)
            for m, w in weights.items()
            if str(m) in avail_set and math.isfinite(float(w))
        }
        if not global_w:
            raise ValueError("Global weights dict matched no available models.")
        return {tid: dict(global_w) for tid in ts_list}

    raise ValueError("compute_evolved_weights returned empty or unsupported weights structure.")


def _project_blended_hierarchy(
    blended: pd.DataFrame,
    spec: HierarchySpec,
    *,
    date_col: str,
    value_col: str = "yhat_blend",
) -> pd.DataFrame:
    """Project per-series blended predictions onto the coherent subspace ``y_t = S @ b_t``."""
    if blended.empty or value_col not in blended.columns or date_col not in blended.columns:
        return blended
    ts_present = set(blended["ts_id"].astype(str))
    if not set(spec.node_ids).issubset(ts_present):
        return blended

    g_mat = reconcile_matrix(spec, "wls_struct")
    p_mat = spec.summing_matrix @ g_mat
    s_mat = spec.summing_matrix
    n_agg = spec.n_aggregated
    all_vals = pd.to_numeric(blended[value_col], errors="coerce").to_numpy(dtype=float)
    is_nonneg = bool(np.all(all_vals[np.isfinite(all_vals)] >= -1e-9))

    out_parts: list[pd.DataFrame] = []
    for _dt, grp in blended.groupby(date_col, sort=False):
        indexed = grp.drop_duplicates(subset=["ts_id"], keep="first").set_index("ts_id")
        aligned = indexed.reindex(list(spec.node_ids)).reset_index()
        y_vec = pd.to_numeric(aligned[value_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        y_proj = p_mat @ y_vec
        b_proj = y_proj[n_agg:]
        if is_nonneg:
            b_proj = np.maximum(0.0, b_proj)
        y_coherent = s_mat @ b_proj
        aligned[value_col] = y_coherent

        for lo_col, hi_col in (
            ("yhat_lower_blend", "yhat_upper_blend"),
            ("yhat_lower", "yhat_upper"),
        ):
            if lo_col in aligned.columns and hi_col in aligned.columns:
                lo_v = pd.to_numeric(aligned[lo_col], errors="coerce").to_numpy(dtype=float)
                hi_v = pd.to_numeric(aligned[hi_col], errors="coerce").to_numpy(dtype=float)
                if np.all(np.isfinite(lo_v)) and np.all(np.isfinite(hi_v)):
                    hw = np.maximum(0.0, 0.5 * (hi_v - lo_v))
                    hw_proj = np.sqrt(np.maximum(0.0, (p_mat**2) @ (hw**2)))
                    lo_new = y_coherent - hw_proj
                    hi_new = y_coherent + hw_proj
                    if is_nonneg:
                        lo_new = np.maximum(0.0, lo_new)
                        hi_new = np.maximum(y_coherent, hi_new)
                    aligned[lo_col] = lo_new
                    aligned[hi_col] = hi_new
        out_parts.append(aligned)

    return pd.concat(out_parts, ignore_index=True) if out_parts else blended


def _blend_frame_with_series_weights(
    frame: pd.DataFrame,
    weights: Any,
    *,
    date_col: str,
    simplex_sum: float | None = None,
    hierarchy_spec: HierarchySpec | None = None,
) -> pd.DataFrame:
    """Blend ``frame`` (`ts_id`, `date_col`, `model_type`, `yhat`) by ``weights``."""
    if frame.empty:
        return pd.DataFrame()
    ts_ids = sorted(frame["ts_id"].astype(str).unique())
    avail_models = sorted(frame["model_type"].astype(str).unique())
    series_w = _resolve_series_weights(weights, ts_ids, avail_models)

    parts: list[pd.DataFrame] = []
    has_y_true = "y_true" in frame.columns
    has_lower = "yhat_lower" in frame.columns
    has_upper = "yhat_upper" in frame.columns

    for tid, grp in frame.groupby("ts_id", sort=True):
        tid_str = str(tid)
        w_map = series_w.get(tid_str, {})
        sub = grp[grp["model_type"].astype(str).isin(w_map.keys())].copy()
        if sub.empty:
            continue
        raw_w = np.array([float(w_map.get(str(m), 0.0)) for m in sub["model_type"]], dtype=float)
        yh_num = pd.to_numeric(sub["yhat"], errors="coerce").to_numpy(dtype=float)
        valid_yh = np.isfinite(yh_num)
        eff_w = np.where(valid_yh, raw_w, 0.0)
        sub["w"] = eff_w
        sub["wy"] = np.where(valid_yh, yh_num * eff_w, 0.0)
        agg_spec: dict[str, Any] = {
            "wy_sum": ("wy", "sum"),
            "w_sum": ("w", "sum"),
        }
        if has_y_true:
            agg_spec["y_true"] = ("y_true", "first")
        if has_lower:
            sub["wl"] = pd.to_numeric(sub["yhat_lower"], errors="coerce") * sub["w"]
            agg_spec["wl_sum"] = ("wl", "sum")
        if has_upper:
            sub["wu"] = pd.to_numeric(sub["yhat_upper"], errors="coerce") * sub["w"]
            agg_spec["wu_sum"] = ("wu", "sum")

        grouped = (
            sub.groupby(["ts_id", date_col], as_index=False)
            .agg(**agg_spec)
            .sort_values(["ts_id", date_col])
        )
        denom = np.where(np.abs(grouped["w_sum"]) > 1e-9, grouped["w_sum"], 1.0)
        grouped["yhat_blend"] = grouped["wy_sum"] / denom
        if has_lower:
            grouped["yhat_lower_blend"] = grouped["wl_sum"] / denom
        if has_upper:
            grouped["yhat_upper_blend"] = grouped["wu_sum"] / denom
        parts.append(grouped)

    if not parts:
        return pd.DataFrame()

    blended = pd.concat(parts, ignore_index=True)
    if hierarchy_spec is not None:
        blended = _project_blended_hierarchy(
            blended,
            hierarchy_spec,
            date_col=date_col,
            value_col="yhat_blend",
        )
    if simplex_sum is not None and float(simplex_sum) > 0.0:
        blended = enforce_simplex_closure(
            blended,
            value_col="yhat_blend",
            simplex_sum=float(simplex_sum),
            ts_id_col="ts_id",
            date_col=date_col,
        )
    return blended


blend_frame_with_series_weights = _blend_frame_with_series_weights
resolve_series_weights = _resolve_series_weights
project_blended_hierarchy = _project_blended_hierarchy
