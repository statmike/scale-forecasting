"""Cross-series simplex closure and coherence verification for forecast DataFrames."""

from __future__ import annotations

import re
from collections.abc import Mapping

import numpy as np
import pandas as pd

from ..errors import DataError
from .transforms import DEFAULT_SIMPLEX_EPS, detect_simplex_sum

_QUANTILE_COL_RE = re.compile(r"^yhat_p(\d+(?:\.\d+)?)$")


def _infer_frame_simplex_sum(
    df: pd.DataFrame,
    val_col: str,
    group_cols: list[str],
    simplex_sum: float | None,
) -> float:
    """Infer ``1.0`` vs ``100.0`` from median per-group sums when multi-series."""
    if simplex_sum is not None:
        return detect_simplex_sum(np.array([1.0]), simplex_sum=simplex_sum)
    vals = pd.to_numeric(df[val_col], errors="coerce").to_numpy(dtype=float)
    if group_cols:
        grp_sizes = df.groupby(group_cols, sort=False, dropna=False)[val_col].transform("size")
        if int(grp_sizes.max()) >= 2:
            grp_sums = (
                df.groupby(group_cols, sort=False, dropna=False)[val_col]
                .sum()
                .to_numpy(dtype=float)
            )
            pos = grp_sums[np.isfinite(grp_sums) & (grp_sums > 0.0)]
            if pos.size > 0:
                med = float(np.median(pos))
                return 100.0 if abs(med - 100.0) < abs(med - 1.0) else 1.0
    return detect_simplex_sum(vals, simplex_sum=None)


def _monotone_finite_array(values: list[float]) -> np.ndarray:
    """Enforce non-decreasing order over finite entries without NaN poisoning."""
    arr = np.asarray(values, dtype=float)
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return arr
    out = arr.copy()
    out[finite_mask] = np.maximum.accumulate(arr[finite_mask])
    return out


def enforce_simplex_closure(
    predictions_df: pd.DataFrame,
    *,
    simplex_sum: float | None = None,
    target_sum: float | None = None,
    value_col: str | None = None,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    eps: float = DEFAULT_SIMPLEX_EPS,
) -> pd.DataFrame:
    """Enforce exact cross-series simplex closure on a forecast or OOF DataFrame.

    Guarantees strictly positive point forecasts summing to ``simplex_sum`` per
    timestamp cross-section, safely rescales prediction intervals even when raw
    forecasts are negative, and preserves monotone ordering across quantile
    columns and per-row ``quantiles`` maps.
    """
    _ = ts_id_col
    if predictions_df is None or predictions_df.empty:
        return predictions_df.copy() if predictions_df is not None else pd.DataFrame()

    df = predictions_df.copy()
    dcol = (
        date_col
        if date_col in df.columns
        else ("forecast_date" if "forecast_date" in df.columns else "ds")
    )
    val_col = (
        value_col
        if (value_col is not None and value_col in df.columns)
        else ("yhat" if "yhat" in df.columns else ("y" if "y" in df.columns else None))
    )
    if val_col is None or dcol not in df.columns:
        return df

    group_cols: list[str] = []
    for cand in ("path_id", "scenario", "model_type", "fold_id", "cutoff_date", dcol):
        if cand in df.columns and cand not in group_cols:
            group_cols.append(cand)

    eff_sum = simplex_sum if simplex_sum is not None else target_sum
    s_val = _infer_frame_simplex_sum(df, val_col, group_cols, eff_sum)
    eps_floor = max(float(eps) * s_val, 1e-12 * s_val)

    parts: list[pd.DataFrame] = []
    for _key, grp in df.groupby(group_cols, sort=False, dropna=False):
        sub = grp.copy()
        yhat_orig = sub[val_col].to_numpy(dtype=float)
        yhat_pos = np.where(np.isfinite(yhat_orig), np.maximum(yhat_orig, eps_floor), eps_floor)
        n_rows = len(sub)

        if n_rows >= 2:
            total = float(np.sum(yhat_pos))
            if total <= 0.0 or not np.isfinite(total):
                yhat_closed = np.full(n_rows, s_val / float(n_rows), dtype=float)
                fallback_scale = 1.0
            else:
                yhat_closed = yhat_pos * (s_val / total)
                if np.any(yhat_closed <= 0.0):
                    yhat_closed = np.maximum(yhat_closed, eps_floor)
                    yhat_closed *= s_val / float(np.sum(yhat_closed))
                fallback_scale = s_val / max(total, 1e-12)
            # Guard strictly on positive yhat_orig so negative raw predictions do
            # not divide by 1e-12 and blow intervals up by 1e6x.
            scale_factors = np.where(
                np.isfinite(yhat_orig) & (yhat_orig > 1e-12),
                yhat_closed / np.where(yhat_orig > 1e-12, yhat_orig, 1.0),
                fallback_scale,
            )
        else:
            yhat_closed = np.clip(yhat_pos, eps_floor, s_val - eps_floor)
            scale_factors = np.where(
                np.isfinite(yhat_orig) & (yhat_orig > 1e-12),
                yhat_closed / np.where(yhat_orig > 1e-12, yhat_orig, 1.0),
                1.0,
            )

        sub[val_col] = yhat_closed
        for aux_col in ("yhat_sample", "yhat_raw", "yhat_adjusted"):
            if aux_col != val_col and aux_col in sub.columns and sub[aux_col].notna().any():
                aux_vals = sub[aux_col].to_numpy(dtype=float)
                aux_pos = np.where(
                    np.isfinite(aux_vals), np.maximum(aux_vals, eps_floor), yhat_closed
                )
                if n_rows >= 2:
                    aux_tot = float(np.sum(aux_pos))
                    sub[aux_col] = (
                        aux_pos * (s_val / aux_tot) if aux_tot > 0.0 else yhat_closed.copy()
                    )
                else:
                    sub[aux_col] = np.clip(aux_pos, eps_floor, s_val - eps_floor)

        if "yhat_lower" in sub.columns and "yhat_upper" in sub.columns:
            lo_raw = sub["yhat_lower"].to_numpy(dtype=float)
            hi_raw = sub["yhat_upper"].to_numpy(dtype=float)
            lo_scaled = np.where(np.isfinite(lo_raw), lo_raw * scale_factors, yhat_closed)
            hi_scaled = np.where(np.isfinite(hi_raw), hi_raw * scale_factors, yhat_closed)
            lo_clamped = np.clip(np.minimum(lo_scaled, yhat_closed), 0.0, s_val)
            hi_clamped = np.clip(np.maximum(hi_scaled, yhat_closed), 0.0, s_val)
            sub["yhat_lower"] = np.minimum(lo_clamped, yhat_closed)
            sub["yhat_upper"] = np.maximum(hi_clamped, yhat_closed)

        q_cols = [
            col
            for col in sub.columns
            if col.startswith(("yhat_p", "yhat_lower_", "yhat_upper_"))
            and pd.api.types.is_numeric_dtype(sub[col])
        ]
        p_cols_with_level: list[tuple[float, str]] = []
        for qc in q_cols:
            q_vals = sub[qc].to_numpy(dtype=float) * scale_factors
            q_clamped = np.where(np.isfinite(q_vals), np.clip(q_vals, 0.0, s_val), np.nan)
            if "lower" in qc:
                q_clamped = np.where(
                    np.isfinite(q_clamped), np.minimum(q_clamped, yhat_closed), np.nan
                )
            elif "upper" in qc:
                q_clamped = np.where(
                    np.isfinite(q_clamped), np.maximum(q_clamped, yhat_closed), np.nan
                )
            sub[qc] = q_clamped
            match = _QUANTILE_COL_RE.match(qc)
            if match:
                p_cols_with_level.append((float(match.group(1)), qc))

        if len(p_cols_with_level) >= 2:
            p_cols_with_level.sort(key=lambda pair: pair[0])
            ordered_cols = [col for _, col in p_cols_with_level]
            p_mat = sub[ordered_cols].to_numpy(dtype=float)
            for row_i in range(n_rows):
                p_mat[row_i] = _monotone_finite_array(p_mat[row_i].tolist())
            for col_j, col_name in enumerate(ordered_cols):
                sub[col_name] = p_mat[:, col_j]

        if "quantiles" in sub.columns:
            new_q_dicts: list[dict[str, float] | None] = []
            for idx_r, q_item in enumerate(sub["quantiles"].tolist()):
                if not isinstance(q_item, Mapping) or not q_item:
                    new_q_dicts.append(q_item if isinstance(q_item, dict) else None)
                    continue
                sf = float(scale_factors[idx_r])
                yh_r = float(yhat_closed[idx_r])
                parsed_pairs: list[tuple[float, str, float]] = []
                for k_str, v_num in q_item.items():
                    try:
                        q_lvl = float(k_str)
                        v_float = float(v_num)
                        if not np.isfinite(v_float):
                            continue
                        v_scaled = float(np.clip(v_float * sf, 0.0, s_val))
                        parsed_pairs.append((q_lvl, str(k_str), v_scaled))
                    except (TypeError, ValueError):
                        continue
                parsed_pairs.sort(key=lambda pair: pair[0])
                vals_sorted = _monotone_finite_array([pair[2] for pair in parsed_pairs])
                vals_sorted = np.clip(vals_sorted, 0.0, s_val)
                rebuilt: dict[str, float] = {}
                for (q_lvl, k_orig, _), v_mon in zip(parsed_pairs, vals_sorted, strict=True):
                    if q_lvl < 0.5:
                        rebuilt[k_orig] = float(min(v_mon, yh_r))
                    elif q_lvl > 0.5:
                        rebuilt[k_orig] = float(max(v_mon, yh_r))
                    else:
                        rebuilt[k_orig] = yh_r
                new_q_dicts.append(rebuilt)
            sub["quantiles"] = pd.Series(new_q_dicts, index=sub.index, dtype=object)

        parts.append(sub)

    return pd.concat(parts, ignore_index=True) if parts else df


def verify_simplex_coherence(
    predictions_df: pd.DataFrame,
    *,
    simplex_sum: float | None = None,
    value_col: str = "yhat",
    target_col: str | None = None,
    date_col: str | None = "ds",
    ts_id_col: str = "ts_id",
    atol: float = 1e-6,
    raise_on_error: bool = False,
) -> float:
    """Compute maximum simplex discrepancy across timestamps and interval ordering."""
    _ = ts_id_col
    if predictions_df is None or predictions_df.empty:
        return 0.0

    df = predictions_df
    if "segment" in df.columns:
        df = df[df["segment"] == "forecast"]
        if df.empty:
            return 0.0

    dcol = date_col if (date_col is not None and date_col in df.columns) else None
    if dcol is None:
        for cand in ("forecast_date", "ds", "date"):
            if cand in df.columns:
                dcol = cand
                break
    vcol = target_col if target_col is not None else value_col
    if (
        target_col is None
        and value_col == "yhat"
        and "path_id" in df.columns
        and "yhat_sample" in df.columns
    ):
        vcol = "yhat_sample"
    elif vcol not in df.columns:
        for cand in ("yhat", "yhat_sample", "y"):
            if cand in df.columns:
                vcol = cand
                break
    if dcol is None or vcol not in df.columns or dcol not in df.columns:
        return 0.0

    group_cols: list[str] = []
    for cand in ("path_id", "scenario", "model_type", "fold_id", "cutoff_date", dcol):
        if cand in df.columns and cand not in group_cols:
            group_cols.append(cand)

    s_val = _infer_frame_simplex_sum(df, vcol, group_cols, simplex_sum)

    max_err = 0.0
    for _key, grp in df.groupby(group_cols, sort=False, dropna=False):
        vals = grp[vcol].to_numpy(dtype=float)
        if not np.all(np.isfinite(vals)):
            max_err = float("inf")
            break
        neg_err = float(np.max(np.maximum(0.0, -vals)))
        over_err = float(np.max(np.maximum(0.0, vals - s_val)))
        sum_err = abs(float(np.sum(vals)) - s_val) if len(vals) >= 2 else 0.0
        order_err = 0.0
        if "yhat_lower" in grp.columns and "yhat_upper" in grp.columns:
            lo = grp["yhat_lower"].to_numpy(dtype=float)
            hi = grp["yhat_upper"].to_numpy(dtype=float)
            order_err = float(
                max(
                    np.max(np.maximum(0.0, -lo)),
                    np.max(np.maximum(0.0, lo - vals)),
                    np.max(np.maximum(0.0, vals - hi)),
                    np.max(np.maximum(0.0, hi - s_val)),
                )
            )
        max_err = max(max_err, neg_err, over_err, sum_err, order_err)

    if raise_on_error and (not np.isfinite(max_err) or max_err > atol):
        raise DataError(
            f"Simplex coherence check failed: max discrepancy {max_err:.3e} > {atol:.3e}"
        )
    return float(max_err)


def verify_simplex(
    df: pd.DataFrame,
    target_col: str = "yhat",
    date_col: str | None = None,
    simplex_sum: float | None = None,
    *,
    value_col: str | None = None,
    ts_id_col: str = "ts_id",
    atol: float = 1e-6,
    raise_on_error: bool = False,
) -> float:
    """Verify compositional simplex closure (alias for ``verify_simplex_coherence``)."""
    eff_val_col = value_col if value_col is not None else target_col
    return verify_simplex_coherence(
        df,
        simplex_sum=simplex_sum,
        value_col=eff_val_col,
        date_col=date_col,
        ts_id_col=ts_id_col,
        atol=atol,
        raise_on_error=raise_on_error,
    )
