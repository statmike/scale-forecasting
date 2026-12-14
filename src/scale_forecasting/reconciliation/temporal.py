"""Temporal hierarchical reconciliation (THieF) matrix & series projection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import ConfigError, DataError
from ..seasonality import seasonal_period
from .shrinkage import schafer_strimmer_shrinkage
from .temporal_hierarchy import (
    VALID_TEMPORAL_METHODS,
    SafeArrayDict,
    TemporalHierarchySpec,
    aggregate_temporal_history,
    build_temporal_hierarchy,
    normalize_freq_key,
    verify_temporal_coherence,
)

if TYPE_CHECKING:
    from ..config_schema import RunConfig

_Z_80: float = 1.2815515655446004
_VAR_FLOOR: float = 1e-8
_SafeArrayDict = SafeArrayDict
_normalize_freq_key = normalize_freq_key


def _normalize_temporal_method(method: str) -> str:
    m = str(method).strip().lower()
    if m == "struc":
        return "wls_struct"
    if m not in VALID_TEMPORAL_METHODS:
        raise ConfigError(
            f"Unknown temporal reconciliation method '{method}'; "
            f"available: {sorted(VALID_TEMPORAL_METHODS)}"
        )
    return m


def _build_cycle_residual_matrix(
    spec: TemporalHierarchySpec,
    residuals_by_k: Mapping[int, np.ndarray] | None,
) -> np.ndarray | None:
    """Stack multi-frequency residuals into ``(n_cycles, n_temp_nodes)`` aligned to ``spec``."""
    if not residuals_by_k:
        return None
    m = spec.macro_period
    cycle_counts: list[int] = []
    for k in spec.aggregations:
        res_k = residuals_by_k.get(int(k))
        if res_k is None:
            return None
        arr = np.asarray(res_k, dtype=float).reshape(-1)
        arr = arr[np.isfinite(arr)]
        buckets_per_cycle = m // int(k)
        n_cyc = len(arr) // buckets_per_cycle
        if n_cyc < 1:
            return None
        cycle_counts.append(n_cyc)

    n_cycles = min(cycle_counts)
    if n_cycles < 1:
        return None

    blocks: list[np.ndarray] = []
    for k in reversed(spec.aggregations):
        arr = np.asarray(residuals_by_k[int(k)], dtype=float).reshape(-1)
        arr = arr[np.isfinite(arr)]
        buckets_per_cycle = m // int(k)
        need = n_cycles * buckets_per_cycle
        tail = arr[-need:]
        blocks.append(tail.reshape(n_cycles, buckets_per_cycle))

    return np.hstack(blocks)


def _temporal_covariance(
    spec: TemporalHierarchySpec,
    method: str,
    residuals_by_k: Mapping[int, np.ndarray] | None = None,
) -> np.ndarray:
    """Return the single-cycle ``(n_temp_nodes, n_temp_nodes)`` covariance matrix ``W_temp``."""
    norm_method = _normalize_temporal_method(method)
    n_nodes = spec.n_total_per_cycle
    if norm_method == "ols":
        return np.eye(n_nodes, dtype=float)
    if norm_method == "wls_struct":
        return np.diag(np.maximum(spec.structural_weights, _VAR_FLOOR))

    # Variance or shrinkage methods:
    if norm_method == "wls_var" or residuals_by_k:
        var_vec = np.zeros(n_nodes, dtype=float)
        has_any_res = False
        for k in reversed(spec.aggregations):
            sl = spec.level_slices[int(k)]
            res_k = residuals_by_k.get(int(k)) if residuals_by_k else None
            if res_k is not None:
                clean = np.asarray(res_k, dtype=float).reshape(-1)
                clean = clean[np.isfinite(clean)]
                if len(clean) > 0:
                    var_vec[sl] = max(float(np.mean(clean**2)), _VAR_FLOOR)
                    has_any_res = True
                    continue
            var_vec[sl] = max(float(k), _VAR_FLOOR)

        if norm_method == "wls_var" or not has_any_res:
            return np.diag(var_vec)

        cycle_mat = _build_cycle_residual_matrix(spec, residuals_by_k)
        if cycle_mat is not None and cycle_mat.shape[0] >= 2:
            w_shrink, _lam = schafer_strimmer_shrinkage(cycle_mat)
            return w_shrink
        return np.diag(var_vec)

    return np.diag(np.maximum(spec.structural_weights, _VAR_FLOOR))


def reconcile_temporal_matrix(
    spec: TemporalHierarchySpec,
    method: str = "wls_struct",
    *,
    residuals_by_k: Mapping[int, np.ndarray] | None = None,
    history_by_k: Mapping[int, np.ndarray] | None = None,
    use_full_horizon: bool = False,
) -> np.ndarray:
    """Compute the temporal reconciliation matrix ``G_temp`` of shape ``(m, n_temp_nodes)``.

    Given stacked single-cycle forecasts ``y_hat_cycle`` ordered from coarsest factor ``k_max`` to
    finest ``k=1``, the reconciled bottom-level trajectory is ``b_tilde = G_temp @ y_hat_cycle``
    and the coherent hierarchy is ``y_tilde = S_temp @ b_tilde``.
    When ``use_full_horizon=True``, returns ``I_P \\otimes G_temp`` of shape
    ``(padded_horizon, P * n_temp_nodes)``.
    """
    norm_method = _normalize_temporal_method(method)
    s_mat = spec.summing_matrix
    n_nodes, m = s_mat.shape
    n_agg = n_nodes - m

    if norm_method == "bottom_up":
        g_single = np.hstack([np.zeros((m, n_agg), dtype=float), np.eye(m, dtype=float)])
    elif norm_method == "top_down":
        g_single = np.zeros((m, n_nodes), dtype=float)
        props = np.full(m, 1.0 / max(1, m), dtype=float)
        if history_by_k and 1 in history_by_k:
            y1 = np.asarray(history_by_k[1], dtype=float).reshape(-1)
            y1 = y1[np.isfinite(y1)]
            n_cyc = len(y1) // m
            if n_cyc >= 1:
                cyc = y1[-n_cyc * m :].reshape(n_cyc, m)
                totals = cyc.sum(axis=1)
                valid = np.abs(totals) > 1e-12
                if np.any(valid):
                    raw_p = np.maximum(0.0, (cyc[valid] / totals[valid, np.newaxis]).mean(axis=0))
                    if raw_p.sum() > 1e-12:
                        props = raw_p / raw_p.sum()
        g_single[:, 0] = props
    elif norm_method == "middle_out":
        coarse_factors = [k for k in spec.aggregations if k > 1]
        if len(coarse_factors) < 2:
            # Fall back to wls_struct when no intermediate temporal level exists.
            w_mat = _temporal_covariance(spec, "wls_struct", residuals_by_k)
            winv_s = np.linalg.solve(w_mat, s_mat)
            g_single = np.linalg.solve(s_mat.T @ winv_s, winv_s.T)
        else:
            mid_k = coarse_factors[len(coarse_factors) // 2]
            sl = spec.level_slices[mid_k]
            n_mid = m // mid_k
            g_single = np.zeros((m, n_nodes), dtype=float)
            for b_idx in range(n_mid):
                col_idx = sl.start + b_idx
                start_step = b_idx * mid_k
                end_step = start_step + mid_k
                g_single[start_step:end_step, col_idx] = 1.0 / float(mid_k)
    else:
        w_mat = _temporal_covariance(spec, norm_method, residuals_by_k)
        # G = (S^T W^{-1} S)^{-1} S^T W^{-1} is strictly invariant to positive rescaling of W.
        # Normalize W by its mean diagonal before adding relative ridge jitter so large-magnitude
        # series (y ~ 1e6) never suffer unscaled +1e-10*I shrinkage (P0-59).
        w_scale = max(float(np.trace(w_mat)) / max(1, n_nodes), 1e-30)
        w_norm = w_mat / w_scale
        w_reg = w_norm + 1e-8 * np.eye(n_nodes, dtype=float)
        winv_s = np.linalg.solve(w_reg, s_mat)
        st_winv_s = s_mat.T @ winv_s
        st_scale = max(float(np.trace(st_winv_s)) / max(1, m), 1e-30)
        try:
            g_single = np.linalg.solve(
                st_winv_s + 1e-12 * st_scale * np.eye(m, dtype=float),
                winv_s.T,
            )
        except np.linalg.LinAlgError:
            g_single, _, _, _ = np.linalg.lstsq(st_winv_s, winv_s.T, rcond=None)

    if use_full_horizon and spec.n_macro_periods > 1:
        return np.kron(np.eye(spec.n_macro_periods, dtype=float), g_single)
    return g_single


def _fast_coarse_forecast_and_residuals(
    y_k: np.ndarray,
    horizon_k: int,
    seasonal_m: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a fast deterministic trend + seasonal model on ``y_k`` and forecast ``horizon_k``."""
    vals = np.asarray(y_k, dtype=float).reshape(-1)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    h = max(1, int(horizon_k))
    if n == 0:
        return np.zeros(h, dtype=float), np.zeros(1, dtype=float)
    if n == 1:
        return np.full(h, float(vals[0]), dtype=float), np.zeros(1, dtype=float)

    s_period = max(1, int(seasonal_m))
    # Estimate seasonal indices when at least 2 full seasonal cycles exist.
    seas = np.zeros(s_period, dtype=float)
    if s_period > 1 and n >= 2 * s_period:
        n_full = (n // s_period) * s_period
        reshaped = vals[-n_full:].reshape(-1, s_period)
        row_means = reshaped.mean(axis=1, keepdims=True)
        seas = (reshaped - row_means).mean(axis=0)
        seas -= seas.mean()
        deseasonalized = np.array(
            [vals[t] - seas[(t - (n - n_full)) % s_period] for t in range(n)],
            dtype=float,
        )
    else:
        deseasonalized = vals.copy()

    # Exponentially weighted level + damped trend (Theta / Holt-like smoothing).
    alpha = 0.4
    beta = 0.15
    phi = 0.90
    level = float(deseasonalized[0])
    trend = float(deseasonalized[1] - deseasonalized[0]) if n >= 2 else 0.0
    fitted = np.empty(n, dtype=float)
    fitted[0] = level + (seas[(0 - (n % s_period)) % s_period] if s_period > 1 else 0.0)

    for t in range(1, n):
        pred_deseas = level + phi * trend
        s_offset = seas[(t - (n % s_period)) % s_period] if s_period > 1 else 0.0
        fitted[t] = pred_deseas + s_offset
        err = float(deseasonalized[t]) - pred_deseas
        prev_level = level
        level = pred_deseas + alpha * err
        trend = phi * trend + beta * (level - prev_level)

    residuals = vals - fitted
    forecasts = np.empty(h, dtype=float)
    cum_phi = 0.0
    phi_pow = 1.0
    for step in range(1, h + 1):
        phi_pow *= phi
        cum_phi += phi_pow
        s_offset = seas[(step - 1) % s_period] if s_period > 1 else 0.0
        forecasts[step - 1] = level + cum_phi * trend + s_offset

    if np.all(vals >= 0.0):
        forecasts = np.maximum(0.0, forecasts)
    return forecasts, residuals


def _pad_base_forecast(yhat: np.ndarray, padded_horizon: int, seasonal_m: int) -> np.ndarray:
    """Extend a base forecast of length ``H`` to ``padded_horizon >= H`` via seasonal repeat."""
    arr = np.asarray(yhat, dtype=float).reshape(-1)
    h = len(arr)
    if h >= padded_horizon:
        return arr[:padded_horizon].copy()
    if h == 0:
        return np.zeros(padded_horizon, dtype=float)

    out = np.empty(padded_horizon, dtype=float)
    out[:h] = arr
    s_period = max(1, min(int(seasonal_m), h))
    for t in range(h, padded_horizon):
        out[t] = out[t - s_period] if s_period > 1 else arr[-1]
    return out


def _project_temporal_cycles(
    spec: TemporalHierarchySpec,
    forecasts_by_k: Mapping[int, np.ndarray],
    g_single: np.ndarray,
    *,
    nonneg: bool | None = None,
    w_mat: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Project per-level forecasts across ``spec.n_macro_periods`` cycles onto coherent subspace."""
    m = spec.macro_period
    n_macro = spec.n_macro_periods
    s_temp = spec.summing_matrix

    nonneg_lhs: np.ndarray | None = None
    w_inv_sqrt: np.ndarray | None = None
    if nonneg:
        w_use = (
            w_mat if w_mat is not None else np.diag(np.maximum(spec.structural_weights, _VAR_FLOOR))
        )
        eigvals, eigvecs = np.linalg.eigh(w_use)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, _VAR_FLOOR))
        w_inv_sqrt = (eigvecs * inv_sqrt[np.newaxis, :]) @ eigvecs.T
        nonneg_lhs = w_inv_sqrt @ s_temp

    reconciled_bottom_cycles: list[np.ndarray] = []
    reconciled_by_k_lists: dict[int, list[np.ndarray]] = {int(k): [] for k in spec.aggregations}

    for cyc_idx in range(n_macro):
        y_hat_parts: list[np.ndarray] = []
        for k in reversed(spec.aggregations):
            buckets_per_cycle = m // int(k)
            arr_k = np.asarray(forecasts_by_k[int(k)], dtype=float).reshape(-1)
            start = cyc_idx * buckets_per_cycle
            end = start + buckets_per_cycle
            if end <= len(arr_k):
                slice_k = arr_k[start:end]
            else:
                slice_k = _pad_base_forecast(arr_k, end, buckets_per_cycle)[start:end]
            y_hat_parts.append(slice_k)

        y_hat_cycle = np.concatenate(y_hat_parts)
        b_tilde = g_single @ y_hat_cycle
        if nonneg and np.any(b_tilde < 0.0):
            if nonneg_lhs is not None and w_inv_sqrt is not None:
                from scipy.optimize import nnls

                b_nnls, _ = nnls(nonneg_lhs, w_inv_sqrt @ y_hat_cycle)
                b_tilde = np.maximum(0.0, b_nnls)
            else:
                b_tilde = np.maximum(0.0, b_tilde)

        y_tilde_cycle = s_temp @ b_tilde
        reconciled_bottom_cycles.append(b_tilde)
        for k in spec.aggregations:
            sl = spec.level_slices[int(k)]
            reconciled_by_k_lists[int(k)].append(y_tilde_cycle[sl])

    full_bottom = np.concatenate(reconciled_bottom_cycles)
    reconciled_by_k: dict[int, np.ndarray] = {
        int(k): np.concatenate(parts) for k, parts in reconciled_by_k_lists.items()
    }
    return full_bottom, reconciled_by_k


def reconcile_series_temporal(
    series_df: pd.DataFrame | None,
    base_predictions_df: pd.DataFrame,
    cfg: RunConfig | None = None,
    *,
    freq: str | None = None,
    horizon: int | None = None,
    temporal_aggregations: Sequence[int] | None = None,
    model_name: str | None = None,
    method: str = "mint_shrink",
    oof_df: pd.DataFrame | None = None,
    coarse_forecasts: Mapping[int, np.ndarray] | None = None,
    nonneg: bool | None = None,
    date_col: str = "ds",
    target_col: str = "y",
) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """Perform `THieF` temporal reconciliation for a single series (pure).

    Returns ``(reconciled_predictions_df, reconciled_by_k)`` where ``reconciled_predictions_df``
    has length ``horizon`` and ``reconciled_by_k[k]`` holds the coherent coarse trajectory at
    every aggregation factor ``k`` in ``spec.aggregations``.
    """
    if base_predictions_df.empty:
        return base_predictions_df.copy(), {1: np.empty(0, dtype=float)}

    eff_freq = freq or (cfg.data.freq if cfg is not None else "D")
    pred_df = base_predictions_df.copy()
    dcol = (
        date_col
        if date_col in pred_df.columns
        else ("forecast_date" if "forecast_date" in pred_df.columns else None)
    )
    if dcol is not None:
        pred_df = pred_df.sort_values(dcol, kind="mergesort").reset_index(drop=True)

    h = int(horizon) if horizon is not None else len(pred_df)
    eff_aggs = temporal_aggregations
    if eff_aggs is None and cfg is not None and cfg.hierarchy.temporal_aggregations is not None:
        eff_aggs = cfg.hierarchy.temporal_aggregations

    y_hist = np.empty(0, dtype=float)
    if series_df is not None and not series_df.empty:
        hist_dcol = (
            date_col
            if date_col in series_df.columns
            else ("ds" if "ds" in series_df.columns else None)
        )
        s_df = (
            series_df.sort_values(hist_dcol, kind="mergesort")
            if hist_dcol is not None
            else series_df
        )
        tcol = target_col if target_col in s_df.columns else ("y" if "y" in s_df.columns else None)
        if tcol is not None:
            raw_y = s_df[tcol].to_numpy(dtype=float)
            y_hist = raw_y[np.isfinite(raw_y)]

    hist_len = len(y_hist) if len(y_hist) > 0 else None
    spec = build_temporal_hierarchy(
        eff_freq,
        h,
        eff_aggs,
        history_len=hist_len if coarse_forecasts is None else None,
    )

    base_yhat = pred_df["yhat"].to_numpy(dtype=float)
    base_season = seasonal_period(eff_freq)
    padded_base = _pad_base_forecast(base_yhat, spec.padded_horizon, base_season)

    forecasts_by_k: dict[int, np.ndarray] = {1: padded_base}
    residuals_by_k: dict[int, np.ndarray] = {}
    history_by_k: dict[int, np.ndarray] = {}

    if len(y_hist) > 0:
        history_by_k[1] = y_hist

    # Extract k=1 residuals from oof_df if provided, else 1-step in-sample residuals from history.
    if oof_df is not None and not oof_df.empty and {"y_true", "yhat"}.issubset(oof_df.columns):
        residuals_by_k[1] = oof_df["y_true"].to_numpy(dtype=float) - oof_df["yhat"].to_numpy(
            dtype=float
        )
    elif len(y_hist) >= 2:
        _, res_1 = _fast_coarse_forecast_and_residuals(y_hist, spec.padded_horizon, base_season)
        residuals_by_k[1] = res_1

    for k in spec.aggregations:
        if k == 1:
            continue
        buckets_needed = spec.n_macro_periods * (spec.macro_period // int(k))
        if coarse_forecasts is not None and int(k) in coarse_forecasts:
            forecasts_by_k[int(k)] = _pad_base_forecast(
                np.asarray(coarse_forecasts[int(k)], dtype=float),
                buckets_needed,
                max(1, base_season // int(k)),
            )
        elif len(y_hist) >= 2 * int(k):
            y_k = aggregate_temporal_history(y_hist, int(k))
            history_by_k[int(k)] = y_k
            f_k, r_k = _fast_coarse_forecast_and_residuals(
                y_k,
                buckets_needed,
                max(1, base_season // int(k)),
            )
            forecasts_by_k[int(k)] = f_k
            residuals_by_k[int(k)] = r_k
        else:
            # Aggregate padded base forecast when history is absent or shorter than 2*k.
            forecasts_by_k[int(k)] = aggregate_temporal_history(padded_base, int(k))

    norm_method = _normalize_temporal_method(method)
    is_nonneg = bool(
        nonneg
        or norm_method == "mint_nonneg"
        or (cfg is not None and cfg.output.floor is not None and cfg.output.floor >= 0.0)
        or (len(y_hist) > 0 and np.all(y_hist >= 0.0) and np.all(base_yhat >= 0.0))
    )
    g_single = reconcile_temporal_matrix(
        spec,
        norm_method,
        residuals_by_k=residuals_by_k if residuals_by_k else None,
        history_by_k=history_by_k if history_by_k else None,
    )
    w_mat = _temporal_covariance(
        spec,
        norm_method,
        residuals_by_k=residuals_by_k if residuals_by_k else None,
    )
    reconciled_padded, reconciled_by_k = _project_temporal_cycles(
        spec,
        forecasts_by_k,
        g_single,
        nonneg=is_nonneg,
        w_mat=w_mat,
    )

    reconciled_yhat = reconciled_padded[: len(pred_df)]
    delta = reconciled_yhat - base_yhat
    pred_df["yhat"] = reconciled_yhat
    if "yhat_raw" in pred_df.columns and pred_df["yhat_raw"].notna().all():
        pred_df["yhat_raw"] = pred_df["yhat_raw"].to_numpy(dtype=float) + delta
    if "yhat_adjusted" in pred_df.columns and pred_df["yhat_adjusted"].notna().all():
        pred_df["yhat_adjusted"] = reconciled_yhat

    # Shift prediction intervals coherently around reconciled_yhat while preserving interval width.
    if (
        "yhat_lower" in pred_df.columns
        and "yhat_upper" in pred_df.columns
        and pred_df["yhat_lower"].notna().all()
        and pred_df["yhat_upper"].notna().all()
    ):
        half_w = np.maximum(
            0.0,
            0.5
            * (
                pred_df["yhat_upper"].to_numpy(dtype=float)
                - pred_df["yhat_lower"].to_numpy(dtype=float)
            ),
        )
        lo = reconciled_yhat - half_w
        hi = reconciled_yhat + half_w
        if is_nonneg:
            lo = np.maximum(0.0, lo)
            hi = np.maximum(reconciled_yhat, hi)
        pred_df["yhat_lower"] = np.minimum(lo, reconciled_yhat)
        pred_df["yhat_upper"] = np.maximum(hi, reconciled_yhat)

    for col in pred_df.columns:
        if col.startswith("yhat_lower_"):
            q_suffix = col[len("yhat_lower_") :]
            u_col = f"yhat_upper_{q_suffix}"
            if u_col in pred_df.columns:
                hw = np.maximum(
                    0.0,
                    0.5
                    * (pred_df[u_col].to_numpy(dtype=float) - pred_df[col].to_numpy(dtype=float)),
                )
                lo = reconciled_yhat - hw
                hi = reconciled_yhat + hw
                if is_nonneg:
                    lo = np.maximum(0.0, lo)
                    hi = np.maximum(reconciled_yhat, hi)
                pred_df[col] = np.minimum(lo, reconciled_yhat)
                pred_df[u_col] = np.maximum(hi, reconciled_yhat)

    if "quantiles" in pred_df.columns:
        new_q_col: list[Any] = []
        for idx, qdict in enumerate(pred_df["quantiles"]):
            if isinstance(qdict, dict) and qdict:
                shifted = {}
                for qk, qv in qdict.items():
                    val = float(qv) + float(delta[idx])
                    if is_nonneg:
                        val = max(0.0, val)
                    shifted[qk] = val
                new_q_col.append(shifted)
            else:
                new_q_col.append(qdict)
        pred_df["quantiles"] = new_q_col

    if model_name is not None and "model_type" in pred_df.columns:
        pred_df["model_type"] = model_name

    reconciled_by_k[1] = reconciled_yhat.copy()
    safe_by_k: dict[int, np.ndarray] = _SafeArrayDict(reconciled_by_k)
    pred_df.attrs["temporal_spec"] = spec
    pred_df.attrs["aggregated_by_k"] = safe_by_k
    return pred_df, safe_by_k


reconcile_temporal_series = reconcile_series_temporal
temporal_covariance_matrix = _temporal_covariance


def reconcile_temporal_forecasts(
    forecasts_df: pd.DataFrame,
    *,
    history_df: pd.DataFrame | None = None,
    oof_df: pd.DataFrame | None = None,
    cfg: RunConfig | None = None,
    freq: str | None = None,
    horizon: int | None = None,
    temporal_aggregations: Sequence[int] | None = None,
    aggregations: Sequence[int] | None = None,
    method: str = "mint_shrink",
    model_type: str | None = None,
    coarse_forecasts: Mapping[int, np.ndarray] | None = None,
    nonneg: bool | None = None,
    stamp_method: bool = False,
    return_aggregations: bool = False,
    date_col: str = "ds",
    ts_id_col: str = "ts_id",
    target_col: str = "y",
) -> pd.DataFrame | tuple[pd.DataFrame, dict[Any, np.ndarray]]:
    """Reconcile a single-series or multi-series forecast DataFrame across temporal aggregations.

    Attaches ``df.attrs["temporal_spec"]``, ``df.attrs["aggregated_by_k"]`` (for single series),
    and ``df.attrs["aggregated_by_node_k"]`` (mapping ``(ts_id, k) -> np.ndarray``) so downstream
    callers and `verify_temporal_coherence` can inspect exact bucket coherence at every factor.
    """
    if forecasts_df.empty:
        empty_agg: dict[Any, np.ndarray] = _SafeArrayDict()
        return (forecasts_df.copy(), empty_agg) if return_aggregations else forecasts_df.copy()

    df = forecasts_df.copy()
    if model_type is not None and "model_type" in df.columns:
        df = df[df["model_type"] == model_type].copy()
        if df.empty:
            raise DataError(f"No forecast rows found for model_type='{model_type}'")

    eff_aggs = temporal_aggregations if temporal_aggregations is not None else aggregations
    if eff_aggs is None and cfg is not None:
        eff_aggs = cfg.hierarchy.temporal_aggregations
    eff_freq = freq or (cfg.data.freq if cfg is not None else "D")

    has_ts_id = ts_id_col in df.columns
    has_model = "model_type" in df.columns
    group_cols = ([ts_id_col] if has_ts_id else []) + (["model_type"] if has_model else [])

    parts: list[pd.DataFrame] = []
    agg_by_node_k: dict[tuple[str, int], np.ndarray] = _SafeArrayDict()
    last_agg_by_k: dict[int, np.ndarray] = _SafeArrayDict()
    last_spec: TemporalHierarchySpec | None = None

    groups = df.groupby(group_cols, sort=False) if group_cols else [(None, df)]
    for key, grp in groups:
        if isinstance(key, tuple):
            tid = str(key[0]) if has_ts_id else "__series__"
            mname = str(key[1]) if has_model and len(key) > 1 else None
        elif key is not None:
            tid = str(key) if has_ts_id else "__series__"
            mname = str(key) if has_model and not has_ts_id else None
        else:
            tid = "__series__"
            mname = None

        s_hist: pd.DataFrame | None = None
        if history_df is not None and not history_df.empty:
            if ts_id_col in history_df.columns and has_ts_id:
                s_hist = history_df[history_df[ts_id_col].astype(str) == tid]
            else:
                s_hist = history_df

        s_oof: pd.DataFrame | None = None
        if oof_df is not None and not oof_df.empty:
            s_oof = oof_df
            if ts_id_col in s_oof.columns and has_ts_id:
                s_oof = s_oof[s_oof[ts_id_col].astype(str) == tid]
            if "model_type" in s_oof.columns and mname is not None:
                s_oof = s_oof[s_oof["model_type"] == mname]

        stamped = f"{mname}_{method}" if (stamp_method and mname is not None) else mname
        rec_grp, rec_by_k = reconcile_series_temporal(
            s_hist,
            grp,
            cfg,
            freq=eff_freq,
            horizon=horizon,
            temporal_aggregations=eff_aggs,
            model_name=stamped,
            method=method,
            oof_df=s_oof,
            coarse_forecasts=coarse_forecasts,
            nonneg=nonneg,
            date_col=date_col,
            target_col=target_col,
        )
        last_spec = rec_grp.attrs.get("temporal_spec")
        last_agg_by_k = _SafeArrayDict(rec_by_k)
        for k, arr in rec_by_k.items():
            agg_by_node_k[(tid, int(k))] = arr
        rec_grp.attrs.clear()
        parts.append(rec_grp)

    out = pd.concat(parts, ignore_index=True) if parts else df.copy()
    if last_spec is not None:
        out.attrs["temporal_spec"] = last_spec
    out.attrs["aggregated_by_k"] = last_agg_by_k
    out.attrs["aggregated_by_node_k"] = agg_by_node_k
    final_temp_disc = (
        float(
            verify_temporal_coherence(
                out,
                agg_by_node_k if has_ts_id else last_agg_by_k,
                spec=last_spec,
                raise_on_error=False,
            )
        )
        if not out.empty
        else 0.0
    )
    out.attrs["cross_temporal_diagnostics"] = {
        "mode": "temporal_only",
        "spatial_weight_alpha": 0.0,
        "cs_first_discrepancy": 0.0,
        "temp_first_discrepancy": 0.0,
        "final_cs_discrepancy": 0.0,
        "final_temp_discrepancy": final_temp_disc,
    }
    if return_aggregations:
        return out, (agg_by_node_k if has_ts_id else last_agg_by_k)
    return out


normalize_temporal_method = _normalize_temporal_method
pad_base_forecast = _pad_base_forecast
fast_coarse_forecast_and_residuals = _fast_coarse_forecast_and_residuals
