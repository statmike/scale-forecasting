"""Normal-loss primitives, SKU parameter resolution, and copula trajectory extraction."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from .contracts import InventoryConfigError as _InventoryConfigError


def _normal_loss(z: float) -> float:
    """Standard normal first-order loss function $G(z) = \\phi(z) - z\\,(1 - \\Phi(z))$."""
    zf = float(z)
    if zf >= 8.0:
        return 0.0
    if zf <= -8.0:
        return -zf
    return float(stats.norm.pdf(zf) - zf * stats.norm.sf(zf))


def _solve_z_for_fill_rate(
    fill_rate: float,
    protection_demand: float,
    protection_std: float,
) -> float:
    """Invert $G(z) = (1 - \\beta)\\,\\mu_P / \\sigma_P$ for the non-negative safety factor $z$."""
    if protection_std <= 1e-12:
        return 0.0
    target_g = (1.0 - float(fill_rate)) * max(float(protection_demand), 1e-9) / protection_std
    g_zero = _normal_loss(0.0)
    if target_g >= g_zero:
        return 0.0
    if target_g <= _normal_loss(6.0):
        return 6.0
    lo, hi = 0.0, 6.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _normal_loss(mid) > target_g:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _window_sum_1d(values: np.ndarray, steps: float) -> float:
    """Sum the first ``steps`` elements of 1D ``values``, extrapolating with the mean."""
    if values.size == 0 or steps <= 0.0:
        return 0.0
    mean_v = float(np.nanmean(values)) if np.isfinite(values).any() else 0.0
    full_steps = math.floor(steps)
    frac = float(steps) - full_steps
    avail = min(full_steps, int(values.size))
    total = float(np.nansum(values[:avail])) if avail > 0 else 0.0
    if full_steps > avail:
        total += float(full_steps - avail) * mean_v
    if frac > 1e-9:
        next_val = float(values[avail]) if avail < int(values.size) else mean_v
        total += frac * (next_val if math.isfinite(next_val) else mean_v)
    return max(0.0, total)


def _window_sum_2d(paths_matrix: np.ndarray, steps: float) -> np.ndarray:
    """Compute protection-window demand per path across ``(n_paths, horizon)`` matrix."""
    n_paths, n_steps = paths_matrix.shape
    if n_paths == 0 or n_steps == 0 or steps <= 0.0:
        return np.zeros(max(1, n_paths), dtype=float)
    row_means = np.nanmean(paths_matrix, axis=1)
    row_means = np.where(np.isfinite(row_means), row_means, 0.0)
    full_steps = math.floor(steps)
    frac = float(steps) - full_steps
    avail = min(full_steps, n_steps)
    total = np.nansum(paths_matrix[:, :avail], axis=1) if avail > 0 else np.zeros(n_paths)
    if full_steps > avail:
        total = total + float(full_steps - avail) * row_means
    if frac > 1e-9:
        if avail < n_steps:
            next_col = paths_matrix[:, avail]
            next_col = np.where(np.isfinite(next_col), next_col, row_means)
        else:
            next_col = row_means
        total = total + frac * next_col
    return np.maximum(0.0, total)


def _extract_predictions_and_oof(
    predictions_or_obj: Any,
    oof_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Extract `(predictions_df, oof_df)` from a DataFrame, `Forecaster`, or `BakeOff`."""
    if isinstance(predictions_or_obj, pd.DataFrame):
        return predictions_or_obj, oof_df
    if hasattr(predictions_or_obj, "predictions") and isinstance(
        predictions_or_obj.predictions, pd.DataFrame
    ):
        pred = predictions_or_obj.predictions
        oof = oof_df if oof_df is not None else getattr(predictions_or_obj, "oof", None)
        return pred, oof
    if hasattr(predictions_or_obj, "_resolve_track_k_frames"):
        pred, resolved_oof, _ = predictions_or_obj._resolve_track_k_frames(oof_df=oof_df)
        return pred, resolved_oof
    raise _InventoryConfigError(
        "predictions_df must be a DataFrame or a fitted Forecaster / BakeOff / PlaygroundRun."
    )


def _extract_history_df(
    predictions_or_obj: Any,
    history_df: pd.DataFrame | None,
) -> pd.DataFrame | None:
    """Resolve `history_df` from an explicit DataFrame or a fitted `Forecaster` / `BakeOff`."""
    if history_df is not None:
        return history_df
    if isinstance(predictions_or_obj, pd.DataFrame):
        hist_attr = predictions_or_obj.attrs.get("history_df")
        return hist_attr if isinstance(hist_attr, pd.DataFrame) else None
    for attr in ("_history_df", "history_df", "series"):
        cand = getattr(predictions_or_obj, attr, None)
        if isinstance(cand, pd.DataFrame):
            return cand
    return None


def _resolve_sku_param(
    param: Any,
    tid: str,
    sku_override: Mapping[str, Any],
    field_name: str,
    default_val: Any,
    *,
    alt_field_names: tuple[str, ...] = (),
) -> Any:
    """Resolve a scalar or per-SKU mapping/dataframe override for ``tid``."""
    for key in (field_name, *alt_field_names):
        if key in sku_override and sku_override[key] is not None:
            return sku_override[key]
    if isinstance(param, Mapping):
        if tid in param and param[tid] is not None:
            return param[tid]
        return default_val
    if param is not None:
        return param
    return default_val


def _normalize_inventory_overrides(
    inventory_df: pd.DataFrame | Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Normalize per-SKU inventory overrides into ``{ts_id: {field: value}}``."""
    if inventory_df is None:
        return {}
    if isinstance(inventory_df, Mapping):
        return {str(k): dict(v) for k, v in inventory_df.items() if isinstance(v, Mapping)}
    if isinstance(inventory_df, pd.DataFrame):
        if inventory_df.empty:
            return {}
        df = inventory_df.copy()
        if "ts_id" not in df.columns:
            df = df.reset_index().rename(columns={df.index.name or "index": "ts_id"})
        out: dict[str, dict[str, Any]] = {}
        for row in df.to_dict(orient="records"):
            tid = str(row.get("ts_id", ""))
            if tid:
                out[tid] = {
                    str(k): v
                    for k, v in row.items()
                    if k != "ts_id"
                    and v is not None
                    and not (isinstance(v, float) and math.isnan(v))
                }
        return out
    return {}


def _fallback_sample_trajectories(
    predictions_df: pd.DataFrame,
    oof_df: pd.DataFrame | None,
    *,
    n_paths: int = 500,
    copula_type: str = "auto",
    seed: int = 42,
    confidence_level: float = 0.80,
) -> pd.DataFrame:
    """Internal Gaussian / Student-t AR(1) trajectory sampler when `copula.py` is not invoked."""
    rng = np.random.default_rng(int(seed))
    df = predictions_df.copy()
    if "segment" in df.columns and (df["segment"] == "forecast").any():
        df = df[df["segment"] == "forecast"].copy()
    date_col = (
        "forecast_date"
        if "forecast_date" in df.columns
        else ("target_date" if "target_date" in df.columns else "ds")
    )
    yhat_col = "yhat" if "yhat" in df.columns else "forecast"
    lo_col = "yhat_lower" if "yhat_lower" in df.columns else "lower_bound"
    hi_col = "yhat_upper" if "yhat_upper" in df.columns else "upper_bound"
    if "ts_id" not in df.columns:
        df["ts_id"] = "series_0"
    if "model_type" not in df.columns:
        df["model_type"] = "model"

    eff_conf = float(confidence_level) if 0.0 < float(confidence_level) < 1.0 else 0.80
    z_conf = max(float(stats.norm.ppf(0.5 + 0.5 * eff_conf)), 1e-6)

    # Estimate per-series lag-1 residual autocorrelation and excess kurtosis from oof_df
    rho_map: dict[tuple[str, str], float] = {}
    kurt_list: list[float] = []
    if oof_df is not None and not oof_df.empty:
        o_tid = "ts_id" if "ts_id" in oof_df.columns else None
        o_mt = "model_type" if "model_type" in oof_df.columns else None
        y_col = "y_true" if "y_true" in oof_df.columns else ("y" if "y" in oof_df.columns else None)
        yh_o = "yhat" if "yhat" in oof_df.columns else None
        if o_tid and y_col and yh_o:
            work_o = oof_df.copy()
            if o_mt is None:
                work_o["model_type"] = str(df["model_type"].iloc[0])
                o_mt = "model_type"
            for (tid_k, mt_k), grp_o in work_o.groupby([o_tid, o_mt], sort=False):
                e = (
                    (
                        pd.to_numeric(grp_o[y_col], errors="coerce")
                        - pd.to_numeric(grp_o[yh_o], errors="coerce")
                    )
                    .dropna()
                    .to_numpy(dtype=float)
                )
                if e.size >= 4:
                    e_c = e - float(np.mean(e))
                    denom = float(np.dot(e_c, e_c))
                    if denom > 1e-12:
                        rho_est = float(np.dot(e_c[:-1], e_c[1:]) / denom)
                        rho_map[(str(tid_k), str(mt_k))] = float(np.clip(rho_est, -0.5, 0.92))
                    if e.size >= 8:
                        kurt_list.append(float(stats.kurtosis(e, fisher=True, bias=False)))

    use_t = copula_type == "student_t" or (
        copula_type == "auto" and bool(kurt_list) and float(np.nanmedian(kurt_list)) > 1.0
    )
    df_t = 4.0

    out_parts: list[pd.DataFrame] = []
    df["_dt"] = pd.to_datetime(df[date_col])
    df = df.sort_values(["ts_id", "model_type", "_dt"])

    for (tid, mtype), grp in df.groupby(["ts_id", "model_type"], sort=False):
        yh = np.maximum(
            0.0,
            pd.to_numeric(grp[yhat_col], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        )
        h_steps = len(yh)
        if h_steps == 0:
            continue
        if hi_col in grp.columns:
            yu_raw = pd.to_numeric(grp[hi_col], errors="coerce").to_numpy(dtype=float)
            yu = np.where(np.isfinite(yu_raw), yu_raw, yh)
            if lo_col in grp.columns:
                yl_raw = pd.to_numeric(grp[lo_col], errors="coerce").to_numpy(dtype=float)
                yl = np.where(np.isfinite(yl_raw), yl_raw, yh)
                half_w = np.maximum(yu - yh, 0.5 * (yu - yl))
            else:
                half_w = np.maximum(0.0, yu - yh)
            sigmas = np.maximum(half_w / z_conf, 1e-6)
        else:
            sigmas = np.maximum(0.15 * yh, 1e-6)

        rho = rho_map.get((str(tid), str(mtype)), 0.35)
        idx = np.arange(h_steps)
        corr = rho ** np.abs(idx[:, None] - idx[None, :])
        corr = 0.98 * corr + 0.02 * np.eye(h_steps)
        chol = np.linalg.cholesky(corr)

        z = rng.standard_normal((int(n_paths), h_steps)) @ chol.T
        if use_t:
            chi = rng.chisquare(df_t, size=(int(n_paths), 1))
            z = z / np.sqrt(np.maximum(chi / df_t, 1e-6))

        samples = np.maximum(0.0, yh[None, :] + z * sigmas[None, :])
        path_ids = np.repeat(np.arange(int(n_paths), dtype=int), h_steps)
        step_ids = np.tile(np.arange(1, h_steps + 1, dtype=int), int(n_paths))
        ds_vals = np.tile(grp[date_col].to_numpy(), int(n_paths))
        yh_tile = np.tile(yh, int(n_paths))
        part = pd.DataFrame(
            {
                "path_id": path_ids,
                "ts_id": str(tid),
                "model_type": str(mtype),
                "forecast_date": ds_vals,
                "ds": ds_vals,
                "horizon_step": step_ids,
                "yhat_sample": samples.reshape(-1),
                "yhat": yh_tile,
            }
        )
        out_parts.append(part)

    if not out_parts:
        return pd.DataFrame(
            columns=[
                "path_id",
                "ts_id",
                "model_type",
                "forecast_date",
                "ds",
                "horizon_step",
                "yhat_sample",
                "yhat",
            ]
        )
    res = pd.concat(out_parts, ignore_index=True)
    res.attrs["copula_type_selected"] = "student_t" if use_t else "gaussian"
    return res


def _get_or_sample_copula_paths(
    predictions_df: pd.DataFrame,
    oof_df: pd.DataFrame | None,
    *,
    history_df: pd.DataFrame | None = None,
    trajectories_df: pd.DataFrame | None,
    copula_paths: pd.DataFrame | None,
    copula_type: str,
    n_paths: int,
    seed: int,
    confidence_level: float,
    similarity_shrinkage: bool = True,
    similarity_weight: float | Literal["auto"] = "auto",
    similarity_matrix: pd.DataFrame | np.ndarray | None = None,
    similarity_method: str = "hybrid",
) -> pd.DataFrame:
    """Resolve pre-computed copula trajectories or sample them via `copula.py` (with fallback)."""
    if trajectories_df is not None and not trajectories_df.empty:
        return trajectories_df
    if copula_paths is not None and not copula_paths.empty:
        return copula_paths

    try:
        from .. import copula as copula_mod

        sample_fn = getattr(copula_mod, "sample_trajectories", None)
        if sample_fn is not None:
            return sample_fn(
                predictions_df,
                oof_df=oof_df,
                history_df=history_df,
                n_paths=int(n_paths),
                copula_type=copula_type,
                cross_series=True,
                reconcile=False,
                similarity_shrinkage=bool(similarity_shrinkage),
                similarity_weight=similarity_weight,
                similarity_matrix=similarity_matrix,
                similarity_method=similarity_method,
                seed=int(seed),
            )
    except Exception as exc:  # noqa: BLE001 - fallback when copula module is unavailable or fails
        logging.getLogger(__name__).debug(
            "Copula trajectory sampling fell back to parametric simulation: %s", exc
        )

    return _fallback_sample_trajectories(
        predictions_df,
        oof_df=oof_df,
        n_paths=int(n_paths),
        copula_type=copula_type,
        seed=int(seed),
        confidence_level=confidence_level,
    )


normal_loss = _normal_loss
solve_z_for_fill_rate = _solve_z_for_fill_rate
window_sum_1d = _window_sum_1d
window_sum_2d = _window_sum_2d
extract_predictions_and_oof = _extract_predictions_and_oof
extract_history_df = _extract_history_df
resolve_sku_param = _resolve_sku_param
normalize_inventory_overrides = _normalize_inventory_overrides
fallback_sample_trajectories = _fallback_sample_trajectories
get_or_sample_copula_paths = _get_or_sample_copula_paths
