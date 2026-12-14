"""Input resolution, baseline forecast building, and structural elasticity estimation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..config import RunConfig
from ..elasticity import compute_promo_elasticity_decomposition, detect_treatment_cols
from ..errors import get_logger

_log = get_logger(__name__)


def _resolve_inputs(
    forecaster_or_df: Any,
    *,
    config: RunConfig | Mapping[str, Any] | None,
    predictions_df: pd.DataFrame | None,
    oof_df: pd.DataFrame | None,
    history_df: pd.DataFrame | None,
    ts_id_col: str,
    date_col: str,
    target_col: str,
    horizon: int | None,
    freq: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, RunConfig | None]:
    """Resolve `(predictions_df, oof_df, history_df, parsed_cfg)` from flexible caller inputs."""
    parsed_cfg: RunConfig | None = None
    if isinstance(config, RunConfig):
        parsed_cfg = config
    elif isinstance(config, Mapping):
        try:
            parsed_cfg = RunConfig.model_validate(config)
        except Exception as _exc:  # noqa: BLE001 - partial dict fallback
            _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
            parsed_cfg = None

    if isinstance(forecaster_or_df, tuple):
        forecaster_or_df = forecaster_or_df[0]
    if isinstance(history_df, tuple):
        history_df = history_df[0]

    pred = predictions_df
    oof = oof_df
    hist = history_df

    if not isinstance(forecaster_or_df, pd.DataFrame) and forecaster_or_df is not None:
        if parsed_cfg is None and hasattr(forecaster_or_df, "config"):
            cfg_attr = getattr(forecaster_or_df, "config", None)
            if isinstance(cfg_attr, RunConfig):
                parsed_cfg = cfg_attr
        if hasattr(forecaster_or_df, "_resolve_track_k_frames"):
            p_res, o_res, h_res = forecaster_or_df._resolve_track_k_frames(
                forecasts_df=pred,
                oof_df=oof,
                data=hist,
            )
            pred = p_res if pred is None else pred
            oof = o_res if oof is None else oof
            hist = h_res if hist is None else hist
        elif hasattr(forecaster_or_df, "predictions"):
            p_attr = getattr(forecaster_or_df, "predictions", None)
            if pred is None and isinstance(p_attr, pd.DataFrame):
                pred = p_attr
            if oof is None and isinstance(getattr(forecaster_or_df, "oof", None), pd.DataFrame):
                oof = forecaster_or_df.oof
            if hist is None and isinstance(getattr(forecaster_or_df, "series", None), pd.DataFrame):
                hist = forecaster_or_df.series
    elif isinstance(forecaster_or_df, pd.DataFrame):
        df_in = forecaster_or_df.copy()
        has_yhat = "yhat" in df_in.columns or "forecast" in df_in.columns
        has_y = target_col in df_in.columns or "y" in df_in.columns
        if has_yhat and not has_y:
            if pred is None:
                pred = df_in
        elif has_y and not has_yhat:
            if hist is None:
                hist = df_in
        else:
            # Combined frame or predictions frame with actuals
            if "segment" in df_in.columns and (df_in["segment"] == "forecast").any():
                if pred is None:
                    pred = df_in[df_in["segment"] == "forecast"].copy()
                if hist is None:
                    hist = df_in[df_in["segment"] != "forecast"].copy()
            elif has_yhat:
                if pred is None:
                    pred = df_in
                if hist is None and has_y:
                    hist = df_in
            else:
                if hist is None:
                    hist = df_in

    # If only historical panel was provided, build a baseline forward forecast DataFrame
    if (pred is None or pred.empty) and hist is not None and not hist.empty:
        eff_h = (
            int(horizon)
            if horizon is not None
            else (int(parsed_cfg.data.horizon) if parsed_cfg is not None else 14)
        )
        eff_freq = (
            str(freq)
            if freq is not None
            else (str(parsed_cfg.data.freq) if parsed_cfg is not None else "D")
        )
        pred = _build_baseline_forecasts_from_history(
            hist,
            ts_id_col=ts_id_col,
            date_col=date_col,
            target_col=target_col,
            horizon=eff_h,
            freq=eff_freq,
        )

    if pred is None:
        pred = pd.DataFrame()
    return pred, oof, hist, parsed_cfg


def _build_baseline_forecasts_from_history(
    hist_df: pd.DataFrame,
    *,
    ts_id_col: str,
    date_col: str,
    target_col: str,
    horizon: int,
    freq: str,
) -> pd.DataFrame:
    """Construct baseline forward predictions from history when `predictions_df` is omitted."""
    work = hist_df.copy()
    if ts_id_col not in work.columns:
        work[ts_id_col] = "series_0"
    eff_date = date_col if date_col in work.columns else "ds"
    eff_target = target_col if target_col in work.columns else "y"
    work[eff_date] = pd.to_datetime(work[eff_date])
    work = work.sort_values([ts_id_col, eff_date])

    decomp = compute_promo_elasticity_decomposition(
        work,
        ts_id_col=ts_id_col,
        date_col=eff_date,
        target_col=eff_target,
    )
    base_by_tid: dict[str, np.ndarray] = {}
    if not decomp.empty and "baseline_demand" in decomp.columns:
        for tid_d, grp_d in decomp.groupby("ts_id", sort=False):
            base_by_tid[str(tid_d)] = grp_d["baseline_demand"].to_numpy(dtype=float)

    promo_col, price_col = detect_treatment_cols(
        work,
        exclude_cols={ts_id_col, eff_date, eff_target},
    )

    parts: list[pd.DataFrame] = []
    for tid, grp in work.groupby(ts_id_col, sort=False):
        tid_s = str(tid)
        y_vals = pd.to_numeric(grp[eff_target], errors="coerce").dropna().to_numpy(dtype=float)
        if y_vals.size == 0:
            continue
        base_hist = base_by_tid.get(tid_s, y_vals)
        period = min(7, len(base_hist))
        tail_pattern = base_hist[-period:] if period > 0 else np.array([float(np.mean(y_vals))])
        yh = np.resize(tail_pattern, int(horizon)).astype(float)
        yh = np.maximum(0.1, yh)
        sigma = max(
            float(np.std(y_vals - base_hist[-len(y_vals) :]))
            if len(base_hist) >= len(y_vals)
            else float(np.std(y_vals)) * 0.15,
            1e-3,
        )

        last_dt = pd.Timestamp(grp[eff_date].max())
        try:
            fut_dates = pd.date_range(start=last_dt, periods=int(horizon) + 1, freq=freq)[1:]
        except Exception as _exc:  # noqa: BLE001 - fallback to daily frequency
            _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
            fut_dates = pd.date_range(start=last_dt, periods=int(horizon) + 1, freq="D")[1:]

        part_dict: dict[str, Any] = {
            "ts_id": tid_s,
            "model_type": "causal_baseline",
            "ds": fut_dates,
            "forecast_date": fut_dates,
            "yhat": yh,
            "yhat_lower": np.maximum(0.0, yh - 1.2816 * sigma),
            "yhat_upper": yh + 1.2816 * sigma,
        }
        if price_col and price_col in grp.columns:
            pr_vals = pd.to_numeric(grp[price_col], errors="coerce").dropna().to_numpy(dtype=float)
            reg_p = float(np.nanpercentile(pr_vals, 75)) if pr_vals.size > 0 else 10.0
            part_dict[price_col] = reg_p
        if promo_col and promo_col in grp.columns:
            part_dict[promo_col] = 0.0
        parts.append(pd.DataFrame(part_dict))

    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _estimate_sku_structural_params(
    *,
    bottom_ids: Sequence[str],
    horizon: int,
    base_yhat: np.ndarray,
    base_price: np.ndarray,
    base_promo: np.ndarray,
    history_df: pd.DataFrame | None,
    ts_id_col: str,
    date_col: str,
    target_col: str,
    promo_col: str | None,
    price_col: str | None,
    pull_forward_lags: int,
    cannibalization_weight: float,
    use_similarity_priors: bool = True,
    similarity_matrix: pd.DataFrame | np.ndarray | None = None,
    similarity_method: str = "hybrid",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate `(price_elasticity, promo_lift_rate, lag_dip_rates, cannib_matrix)` for leaf SKUs.

    Guarantees `@monotone` sign compliance:
    - Own-price elasticity $\\epsilon_i < 0$ for every SKU $i$,
    - Direct promotional lift rate $\\beta_{\\text{promo}, i} > 0$,
    - Post-promotion pull-forward dip lags $\\gamma_{i, 1 \\dots L} \\le 0$,
    - Cross-SKU cannibalization matrix $\\Gamma_{i, j} \\le 0$ ($j \\ne i$).
    """
    n_b = len(bottom_ids)
    eff_lags = max(1, int(pull_forward_lags))

    # Sensible causal defaults when history lacks independent price/promo variation
    eps_vec = np.full(n_b, -1.35, dtype=float)
    promo_lift_rate = np.full(n_b, 0.28, dtype=float)
    # Post-promo pull-forward dip decays geometrically across lags 1..L
    default_lag_weights = np.array([-0.08 * (0.6**k) for k in range(eff_lags)], dtype=float)
    lag_dip_rates = np.tile(default_lag_weights[None, :], (n_b, 1))
    decomp_sim_weights: pd.DataFrame | None = None

    if history_df is not None and not history_df.empty:
        work = history_df.copy()
        h_tid = (
            ts_id_col
            if ts_id_col in work.columns
            else ("ts_id" if "ts_id" in work.columns else None)
        )
        h_dt = date_col if date_col in work.columns else ("ds" if "ds" in work.columns else None)
        h_y = target_col if target_col in work.columns else ("y" if "y" in work.columns else None)
        if h_tid and h_dt and h_y:
            decomp = compute_promo_elasticity_decomposition(
                work,
                ts_id_col=h_tid,
                date_col=h_dt,
                target_col=h_y,
                promo_col=promo_col,
                price_col=price_col,
                pull_forward_lags=eff_lags,
                use_similarity_priors=use_similarity_priors,
                similarity_matrix=similarity_matrix,
                similarity_method=similarity_method,
            )
            sw_attr = decomp.attrs.get("similarity_weights")
            if isinstance(sw_attr, pd.DataFrame):
                decomp_sim_weights = sw_attr
            _, det_price = detect_treatment_cols(
                work,
                promo_col=promo_col,
                price_col=price_col,
                exclude_cols={h_tid, h_dt, h_y},
            )
            for idx_b, bid in enumerate(bottom_ids):
                sub_h = work[work[h_tid].astype(str) == str(bid)]
                sub_d = (
                    decomp[decomp["ts_id"].astype(str) == str(bid)]
                    if not decomp.empty
                    else pd.DataFrame()
                )
                if not sub_d.empty:
                    base_mean = max(float(sub_d["baseline_demand"].mean()), 1.0)
                    pos_lift = sub_d["incremental_promo_lift"].to_numpy(dtype=float)
                    active_mask = pos_lift > 1e-6
                    if active_mask.any():
                        est_lift = float(np.mean(pos_lift[active_mask])) / base_mean
                        promo_lift_rate[idx_b] = float(np.clip(est_lift, 0.08, 1.50))

                    pf_vals = sub_d["pull_forward_dip"].to_numpy(dtype=float)
                    pf_mask = pf_vals < -1e-6
                    if pf_mask.any():
                        n_promo_ev = max(int(np.sum(active_mask)), 1)
                        total_pf_rate = float(np.sum(pf_vals[pf_mask])) / (n_promo_ev * base_mean)
                        total_pf_rate = float(
                            np.clip(total_pf_rate, -1.50 * promo_lift_rate[idx_b], -0.02)
                        )
                        decay = np.array([0.6**k for k in range(eff_lags)], dtype=float)
                        decay = decay / np.sum(decay)
                        lag_dip_rates[idx_b, :] = total_pf_rate * decay

                # Estimate own-price elasticity if price column varies in history
                if det_price and det_price in sub_h.columns and len(sub_h) >= 8:
                    pr_s = pd.to_numeric(sub_h[det_price], errors="coerce").to_numpy(dtype=float)
                    y_s = pd.to_numeric(sub_h[h_y], errors="coerce").to_numpy(dtype=float)
                    valid = np.isfinite(pr_s) & np.isfinite(y_s) & (pr_s > 1e-6) & (y_s > 0.0)
                    if int(np.sum(valid)) >= 8 and float(np.std(pr_s[valid])) > 1e-6:
                        p_rel = (pr_s[valid] - float(np.mean(pr_s[valid]))) / float(
                            np.mean(pr_s[valid])
                        )
                        y_rel = (y_s[valid] - float(np.mean(y_s[valid]))) / max(
                            float(np.mean(y_s[valid])), 1e-6
                        )
                        denom = float(np.dot(p_rel, p_rel))
                        if denom > 1e-9:
                            raw_eps = float(np.dot(p_rel, y_rel) / denom)
                            # Enforce `@monotone` negative own-price elasticity in [-3.5, -0.45]
                            eps_vec[idx_b] = float(np.clip(min(raw_eps, -0.45), -3.50, -0.45))

    # Cross-SKU cannibalization matrix Gamma_{i, j} <= 0 for j != i
    cannib_matrix = np.zeros((n_b, n_b), dtype=float)
    if n_b >= 2 and float(cannibalization_weight) > 0.0:
        w_tilde = np.zeros((n_b, n_b), dtype=float)
        b_list = [str(b) for b in bottom_ids]
        if use_similarity_priors:
            if decomp_sim_weights is not None:
                w_arr = (
                    decomp_sim_weights.reindex(index=b_list, columns=b_list)
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
            elif similarity_matrix is not None:
                if isinstance(similarity_matrix, pd.DataFrame):
                    s_arr = (
                        similarity_matrix.reindex(index=b_list, columns=b_list)
                        .fillna(0.0)
                        .to_numpy(dtype=float)
                    )
                else:
                    s_arr = np.asarray(similarity_matrix, dtype=float).copy()
                w_arr = np.maximum(0.0, s_arr) if s_arr.shape == (n_b, n_b) else np.ones((n_b, n_b))
            else:
                w_arr = np.ones((n_b, n_b), dtype=float)

            np.fill_diagonal(w_arr, 0.0)
            for i in range(n_b):
                r_sum = float(np.sum(w_arr[i]))
                if r_sum > 1e-12:
                    w_tilde[i] = w_arr[i] / r_sum
                else:
                    for j in range(n_b):
                        if i != j:
                            w_tilde[i, j] = 1.0 / float(n_b - 1)
        else:
            for i in range(n_b):
                for j in range(n_b):
                    if i != j:
                        w_tilde[i, j] = 1.0 / float(n_b - 1)

        for i in range(n_b):
            total_row_cannib = -0.06 * float(cannibalization_weight) * promo_lift_rate[i]
            for j in range(n_b):
                if i != j:
                    cannib_matrix[i, j] = total_row_cannib * float(w_tilde[i, j])

    _ = (horizon, base_yhat, base_price, base_promo)
    return eps_vec, promo_lift_rate, lag_dip_rates, cannib_matrix


resolve_inputs = _resolve_inputs
build_baseline_forecasts_from_history = _build_baseline_forecasts_from_history
estimate_sku_structural_params = _estimate_sku_structural_params
