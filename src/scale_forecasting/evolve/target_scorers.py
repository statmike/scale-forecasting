"""Per-target inner-CV and held-out lockdown evaluators (features, ensemble, model, similarity,
policy).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..errors import ConfigError
from ..models.base_model import ModelContext
from ..simplex import enforce_simplex_closure
from .ensemble_blending import (
    blend_frame_with_series_weights as _blend_frame_with_series_weights,
)
from .ensemble_blending import project_blended_hierarchy as _project_blended_hierarchy
from .ratchet_metrics import series_wape as _series_wape
from .sandbox import evaluate_model_candidate_in_sandbox, execute_in_sandbox


def score_features_ridge(
    ev: Any,
    panel_df: pd.DataFrame,
    feature_fn: Any | None,
    *,
    is_lockdown: bool,
    lockdown_truth_df: pd.DataFrame | None = None,
    candidate_code: str | None = None,
    entrypoint: str | None = None,
    timeout_seconds: float = 10.0,
) -> tuple[list[float], list[float]]:
    """Evaluate causal feature synthesis using Ridge lag + exogenous regression."""
    h = ev.horizon
    series_losses: list[float] = []
    point_losses: list[float] = []

    if not is_lockdown:
        # Causally mask the last eff_h target values per series before calling feature_fn so
        # inner CV cannot leak true validation y into evolved features (P0-3).
        true_val_by_id: dict[str, np.ndarray] = {}
        masked_parts: list[pd.DataFrame] = []
        for tid_k, grp_raw in panel_df.groupby(ev.ts_id_col, sort=True):
            grp_s = grp_raw.sort_values(ev.date_col).reset_index(drop=True)
            y_full = pd.to_numeric(grp_s[ev.target_col], errors="coerce").to_numpy(dtype=float)
            eff_h = min(h, max(2, len(y_full) // 4))
            true_val_by_id[str(tid_k)] = y_full[-eff_h:].copy()
            last_tr = float(y_full[-eff_h - 1]) if len(y_full) > eff_h else 0.0
            grp_s = grp_s.copy()
            grp_s.loc[grp_s.index[-eff_h:], ev.target_col] = last_tr
            masked_parts.append(grp_s)
        masked_panel = (
            pd.concat(masked_parts, ignore_index=True) if masked_parts else panel_df.copy()
        )
        if candidate_code is not None and entrypoint is not None:
            feat_df = execute_in_sandbox(
                candidate_code,
                entrypoint,
                masked_panel.copy(),
                ev.profile_dict,
                timeout_seconds=timeout_seconds,
            )
        elif feature_fn is not None:
            feat_df = feature_fn(masked_panel.copy(), ev.profile_dict)
        else:
            feat_df = masked_panel.copy()
        evolved_cols = [
            c
            for c in feat_df.columns
            if str(c).startswith("evolved_feat_") and pd.api.types.is_numeric_dtype(feat_df[c])
        ]
        for tid_k, grp in feat_df.groupby(ev.ts_id_col, sort=True):
            grp_s = grp.sort_values(ev.date_col).reset_index(drop=True)
            y_all = pd.to_numeric(grp_s[ev.target_col], errors="coerce").to_numpy(dtype=float)
            n = len(y_all)
            eff_h = min(h, max(2, n // 4))
            y_tr = y_all[:-eff_h]
            y_val = true_val_by_id.get(str(tid_k), y_all[-eff_h:])
            if not evolved_cols:
                # Baseline without evolved features: simple damped mean/lag anchor
                pred = np.full(eff_h, float(np.mean(y_tr[-min(len(y_tr), 5) :])), dtype=float)
            else:
                x_all = (
                    grp_s[evolved_cols]
                    .apply(pd.to_numeric, errors="coerce")
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
                x_tr = x_all[:-eff_h]
                x_val = x_all[-eff_h:]
                x_mean = np.mean(x_tr, axis=0)
                x_std = np.where(np.std(x_tr, axis=0) > 1e-8, np.std(x_tr, axis=0), 1.0)
                x_tr_n = (x_tr - x_mean) / x_std
                x_val_n = (x_val - x_mean) / x_std
                y_mean = float(np.mean(y_tr))
                gram = x_tr_n.T @ x_tr_n + 1.5 * np.eye(x_tr_n.shape[1])
                coef = np.linalg.solve(gram, x_tr_n.T @ (y_tr - y_mean))
                seasonal_anchor = np.array(
                    [
                        y_tr[-min(len(y_tr), max(1, min(7, len(y_tr)))) + (i % min(7, len(y_tr)))]
                        for i in range(eff_h)
                    ],
                    dtype=float,
                )
                pred = 0.55 * (y_mean + x_val_n @ coef) + 0.45 * seasonal_anchor

            series_losses.append(_series_wape(y_val, pred))
            denom_pt = max(1e-6, float(np.mean(np.abs(y_val))))
            point_losses.extend((np.abs(y_val - pred) / denom_pt).tolist())
        return series_losses, point_losses

    # Lockdown evaluation: combine inner_df with lockdown future covariates (y masked with
    # causal forward-fill from inner_df so lockdown actuals are never seen by feature_fn!)
    if lockdown_truth_df is None:
        raise ConfigError("lockdown_truth_df is required when is_lockdown=True")
    masked_lock = lockdown_truth_df.copy()
    last_y_by_id = (
        panel_df.sort_values([ev.ts_id_col, ev.date_col])
        .groupby(ev.ts_id_col)[ev.target_col]
        .last()
        .to_dict()
    )
    masked_lock[ev.target_col] = [
        float(last_y_by_id.get(tid, 0.0)) for tid in masked_lock[ev.ts_id_col]
    ]
    combined_input = pd.concat([panel_df, masked_lock], ignore_index=True)
    combined_input = combined_input.sort_values([ev.ts_id_col, ev.date_col]).reset_index(drop=True)
    if candidate_code is not None and entrypoint is not None:
        feat_full = execute_in_sandbox(
            candidate_code,
            entrypoint,
            combined_input.copy(),
            ev.profile_dict,
            timeout_seconds=timeout_seconds,
        )
    elif feature_fn is not None:
        feat_full = feature_fn(combined_input.copy(), ev.profile_dict)
    else:
        feat_full = combined_input.copy()
    evolved_cols = [
        c
        for c in feat_full.columns
        if str(c).startswith("evolved_feat_") and pd.api.types.is_numeric_dtype(feat_full[c])
    ]
    truth_by_id = {
        str(tid): grp.sort_values(ev.date_col)[ev.target_col].to_numpy(dtype=float)
        for tid, grp in lockdown_truth_df.groupby(ev.ts_id_col, sort=False)
    }
    for tid, grp in feat_full.groupby(ev.ts_id_col, sort=True):
        grp_s = grp.sort_values(ev.date_col).reset_index(drop=True)
        y_lock = truth_by_id.get(str(tid))
        if y_lock is None or len(y_lock) == 0:
            continue
        eff_h = len(y_lock)
        y_tr = pd.to_numeric(grp_s[ev.target_col].iloc[:-eff_h], errors="coerce").to_numpy(
            dtype=float
        )
        if len(y_tr) == 0:
            continue
        if not evolved_cols:
            pred = np.full(eff_h, float(np.mean(y_tr[-min(len(y_tr), 5) :])), dtype=float)
        else:
            x_all = (
                grp_s[evolved_cols]
                .apply(pd.to_numeric, errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            x_tr = x_all[:-eff_h]
            x_val = x_all[-eff_h:]
            x_mean = np.mean(x_tr, axis=0)
            x_std = np.where(np.std(x_tr, axis=0) > 1e-8, np.std(x_tr, axis=0), 1.0)
            x_tr_n = (x_tr - x_mean) / x_std
            x_val_n = (x_val - x_mean) / x_std
            y_mean = float(np.mean(y_tr))
            gram = x_tr_n.T @ x_tr_n + 1.5 * np.eye(x_tr_n.shape[1])
            coef = np.linalg.solve(gram, x_tr_n.T @ (y_tr - y_mean))
            seasonal_anchor = np.array(
                [
                    y_tr[-min(len(y_tr), max(1, min(7, len(y_tr)))) + (i % min(7, len(y_tr)))]
                    for i in range(eff_h)
                ],
                dtype=float,
            )
            pred = 0.55 * (y_mean + x_val_n @ coef) + 0.45 * seasonal_anchor

        series_losses.append(_series_wape(y_lock, pred))
        denom_pt = max(1e-6, float(np.mean(np.abs(y_lock))))
        point_losses.extend((np.abs(y_lock - pred) / denom_pt).tolist())
    return series_losses, point_losses


def score_ensemble_weights_inner(ev: Any, weights: Any) -> tuple[list[float], list[float]]:
    """Blend ``ev.oof_df`` using ``weights`` (global, per-series, or DataFrame)."""
    date_key = "ds" if "ds" in ev.oof_df.columns else "forecast_date"
    blended = _blend_frame_with_series_weights(
        ev.oof_df,
        weights,
        date_col=date_key,
        simplex_sum=ev.simplex_sum,
        hierarchy_spec=ev.hierarchy_spec,
    )
    if blended.empty:
        return [float("inf")], [float("inf")]

    series_losses: list[float] = []
    point_losses: list[float] = []
    for _, grp in blended.groupby("ts_id", sort=True):
        yt = pd.to_numeric(grp["y_true"], errors="coerce").to_numpy(dtype=float)
        yh = pd.to_numeric(grp["yhat_blend"], errors="coerce").to_numpy(dtype=float)
        series_losses.append(_series_wape(yt, yh))
        denom_pt = max(1e-6, float(np.mean(np.abs(yt))))
        point_losses.extend((np.abs(yt - yh) / denom_pt).tolist())
    return series_losses, point_losses


def score_ensemble_weights_lockdown(ev: Any, weights: Any) -> float:
    """Blend over the held-out Lockdown Fold (`lockdown_oof_df` or `raw_predictions_df`)."""
    if ev.mode == "post_run_pool" and not ev.lockdown_oof_df.empty:
        date_key = "ds" if "ds" in ev.lockdown_oof_df.columns else "forecast_date"
        blended_lock = _blend_frame_with_series_weights(
            ev.lockdown_oof_df,
            weights,
            date_col=date_key,
            simplex_sum=ev.simplex_sum,
            hierarchy_spec=ev.hierarchy_spec,
        )
        if blended_lock.empty:
            return float("inf")
        losses_pool: list[float] = []
        for _, grp in blended_lock.groupby("ts_id", sort=True):
            yt = pd.to_numeric(grp["y_true"], errors="coerce").to_numpy(dtype=float)
            yh = pd.to_numeric(grp["yhat_blend"], errors="coerce").to_numpy(dtype=float)
            losses_pool.append(_series_wape(yt, yh))
        return float(np.mean(losses_pool)) if losses_pool else float("inf")

    blended = _blend_frame_with_series_weights(
        ev.raw_predictions_df,
        weights,
        date_col="forecast_date",
        simplex_sum=ev.simplex_sum,
        hierarchy_spec=ev.hierarchy_spec,
    )
    if blended.empty:
        return float("inf")

    losses: list[float] = []
    for tid, grp_t in ev.lockdown_truth_df.groupby(ev.ts_id_col, sort=True):
        yt = pd.to_numeric(grp_t.sort_values(ev.date_col)[ev.target_col], errors="coerce").to_numpy(
            dtype=float
        )
        sub_p = blended[blended["ts_id"].astype(str) == str(tid)].sort_values("forecast_date")
        if sub_p.empty:
            continue
        yh = sub_p["yhat_blend"].to_numpy(dtype=float)[: len(yt)]
        losses.append(_series_wape(yt[: len(yh)], yh))
    return float(np.mean(losses)) if losses else float("inf")


def materialize_ensemble_predictions(
    ev: Any,
    weights: Any,
    *,
    model_label: str = "ensemble_evolved",
) -> pd.DataFrame:
    """Materialize blended forward forecasts with empirical conformal 80% intervals."""
    source_preds = ev.raw_predictions_df.copy()
    date_col = "forecast_date"
    if source_preds.empty and not ev.lockdown_oof_df.empty:
        source_preds = ev.lockdown_oof_df.copy()
        if "forecast_date" not in source_preds.columns and "ds" in source_preds.columns:
            source_preds["forecast_date"] = source_preds["ds"]
    if source_preds.empty:
        return pd.DataFrame(
            columns=["ts_id", "forecast_date", "yhat", "yhat_lower", "yhat_upper", "model_type"]
        )

    avail_pred_models = sorted(source_preds["model_type"].astype(str).unique())
    eff_weights = weights
    if (
        isinstance(weights, Mapping)
        and len(weights) == 1
        and not isinstance(next(iter(weights.values())), Mapping)
        and str(next(iter(weights.keys()))) not in avail_pred_models
        and avail_pred_models
    ):
        only_key = str(next(iter(weights.keys())))
        base_prefix = only_key.split("@", 1)[0]
        matched_m = [
            m for m in avail_pred_models if m == base_prefix or m.startswith(f"{base_prefix}_")
        ]
        base_m = (
            matched_m
            or [m for m in avail_pred_models if not m.startswith("ensemble_")]
            or avail_pred_models
        )
        eff_weights = {m: 1.0 / len(base_m) for m in base_m}

    blended_preds = _blend_frame_with_series_weights(
        source_preds,
        eff_weights,
        date_col=date_col,
        simplex_sum=ev.simplex_sum,
        hierarchy_spec=ev.hierarchy_spec,
    )
    if blended_preds.empty:
        return pd.DataFrame(
            columns=["ts_id", "forecast_date", "yhat", "yhat_lower", "yhat_upper", "model_type"]
        )

    # Compute empirical 80th percentile absolute residual per series on OOF
    oof_date_col = "ds" if "ds" in ev.oof_df.columns else "forecast_date"
    oof_avail = sorted(ev.oof_df["model_type"].astype(str).unique()) if not ev.oof_df.empty else []
    oof_weights = eff_weights
    if (
        isinstance(weights, Mapping)
        and not isinstance(next(iter(weights.values()), None), Mapping)
        and any(str(k) in oof_avail for k in weights)
    ):
        oof_weights = weights
    blended_oof = _blend_frame_with_series_weights(
        ev.oof_df,
        oof_weights,
        date_col=oof_date_col,
        simplex_sum=ev.simplex_sum,
        hierarchy_spec=ev.hierarchy_spec,
    )
    q80_by_ts: dict[str, float] = {}
    if not blended_oof.empty and "y_true" in blended_oof.columns:
        for tid, grp_o in blended_oof.groupby("ts_id", sort=False):
            abs_res = np.abs(
                pd.to_numeric(grp_o["y_true"], errors="coerce").to_numpy(dtype=float)
                - pd.to_numeric(grp_o["yhat_blend"], errors="coerce").to_numpy(dtype=float)
            )
            finite_res = abs_res[np.isfinite(abs_res)]
            if len(finite_res) > 0:
                q80_by_ts[str(tid)] = float(np.quantile(finite_res, 0.80))

    out_rows: list[dict[str, Any]] = []
    for _, row in blended_preds.iterrows():
        tid_s = str(row["ts_id"])
        yh_val = float(row["yhat_blend"])
        q80 = q80_by_ts.get(tid_s, max(1e-3, 0.10 * abs(yh_val)))
        low_val = (
            float(row["yhat_lower_blend"])
            if "yhat_lower_blend" in row and pd.notna(row["yhat_lower_blend"])
            else (yh_val - q80)
        )
        high_val = (
            float(row["yhat_upper_blend"])
            if "yhat_upper_blend" in row and pd.notna(row["yhat_upper_blend"])
            else (yh_val + q80)
        )
        # Enforce conformal coverage floor from OOF residuals
        half_w = max(0.5 * abs(high_val - low_val), q80)
        out_rows.append(
            {
                "ts_id": tid_s,
                "forecast_date": row[date_col],
                "yhat": yh_val,
                "yhat_lower": yh_val - half_w,
                "yhat_upper": yh_val + half_w,
                "model_type": model_label,
            }
        )
    out_df = pd.DataFrame(out_rows)
    if ev.hierarchy_spec is not None and not out_df.empty:
        out_df = _project_blended_hierarchy(
            out_df,
            ev.hierarchy_spec,
            date_col="forecast_date",
            value_col="yhat",
        )
    if ev.simplex_sum is not None and float(ev.simplex_sum) > 0.0 and not out_df.empty:
        out_df = enforce_simplex_closure(
            out_df,
            value_col="yhat",
            simplex_sum=float(ev.simplex_sum),
            ts_id_col="ts_id",
            date_col="forecast_date",
        )
    return out_df


def score_naive_baseline_inner(ev: Any) -> tuple[list[float], list[float]]:
    """Evaluate baseline rolling anchor on the inner evolution panel."""
    series_losses: list[float] = []
    point_losses: list[float] = []
    for _, grp in ev.inner_df.groupby(ev.ts_id_col, sort=True):
        grp_s = grp.sort_values(ev.date_col).reset_index(drop=True)
        y_all = pd.to_numeric(grp_s[ev.target_col], errors="coerce").to_numpy(dtype=float)
        eff_h = min(ev.horizon, max(2, len(y_all) // 4))
        y_tr = y_all[:-eff_h]
        y_val = y_all[-eff_h:]
        if len(y_tr) == 0:
            continue
        pred = np.full(eff_h, float(y_tr[-1]), dtype=float)
        series_losses.append(_series_wape(y_val, pred))
        denom_pt = max(1e-6, float(np.mean(np.abs(y_val))))
        point_losses.extend((np.abs(y_val - pred) / denom_pt).tolist())
    return series_losses, point_losses


def score_naive_baseline_lockdown(ev: Any) -> float:
    """Evaluate baseline rolling anchor on the held-out Lockdown Fold."""
    losses: list[float] = []
    for tid, grp_lock in ev.lockdown_truth_df.groupby(ev.ts_id_col, sort=True):
        grp_in = ev.inner_df[ev.inner_df[ev.ts_id_col].astype(str) == str(tid)].sort_values(
            ev.date_col
        )
        if grp_in.empty:
            continue
        y_tr = pd.to_numeric(grp_in[ev.target_col], errors="coerce").to_numpy(dtype=float)
        y_lock = pd.to_numeric(
            grp_lock.sort_values(ev.date_col)[ev.target_col], errors="coerce"
        ).to_numpy(dtype=float)
        pred = np.full(len(y_lock), float(y_tr[-1]), dtype=float)
        losses.append(_series_wape(y_lock, pred))
    return float(np.mean(losses)) if losses else float("inf")


def score_model_class(
    ev: Any,
    model_cls: Any,
    *,
    is_lockdown: bool,
    candidate_code: str | None = None,
    entrypoint: str | None = None,
    timeout_seconds: float = 10.0,
) -> tuple[list[float], list[float]]:
    """Evaluate a candidate ``EvolvedForecaster(BaseModel)`` on inner CV or Lockdown Fold."""
    series_losses: list[float] = []
    point_losses: list[float] = []
    freq_str = str(getattr(ev.profile, "freq", None) or "D")
    ctx = ModelContext(freq=freq_str, horizon=ev.horizon)

    tasks: list[tuple[pd.Series, int, np.ndarray]] = []
    if not is_lockdown:
        for _, grp in ev.inner_df.groupby(ev.ts_id_col, sort=True):
            grp_s = grp.sort_values(ev.date_col).reset_index(drop=True)
            y_all = pd.to_numeric(grp_s[ev.target_col], errors="coerce").to_numpy(dtype=float)
            eff_h = min(ev.horizon, max(2, len(y_all) // 4))
            y_tr = pd.Series(
                y_all[:-eff_h],
                index=pd.to_datetime(grp_s[ev.date_col].iloc[:-eff_h]),
            )
            y_val = y_all[-eff_h:]
            tasks.append((y_tr, eff_h, y_val))
    else:
        for tid, grp_lock in ev.lockdown_truth_df.groupby(ev.ts_id_col, sort=True):
            grp_in = ev.inner_df[ev.inner_df[ev.ts_id_col].astype(str) == str(tid)].sort_values(
                ev.date_col
            )
            if grp_in.empty:
                continue
            y_tr = pd.Series(
                pd.to_numeric(grp_in[ev.target_col], errors="coerce").to_numpy(dtype=float),
                index=pd.to_datetime(grp_in[ev.date_col]),
            )
            y_lock = pd.to_numeric(
                grp_lock.sort_values(ev.date_col)[ev.target_col], errors="coerce"
            ).to_numpy(dtype=float)
            tasks.append((y_tr, len(y_lock), y_lock))

    if candidate_code is not None and entrypoint is not None:
        preds_list = evaluate_model_candidate_in_sandbox(
            candidate_code,
            entrypoint,
            [(y_tr, eff_h) for y_tr, eff_h, _ in tasks],
            freq=freq_str,
            horizon=ev.horizon,
            timeout_seconds=timeout_seconds,
        )
        for (_, eff_h, y_true_arr), yh in zip(tasks, preds_list, strict=True):
            yh_arr = np.asarray(yh, dtype=float)[:eff_h]
            series_losses.append(_series_wape(y_true_arr, yh_arr))
            denom_pt = max(1e-6, float(np.mean(np.abs(y_true_arr))))
            point_losses.extend((np.abs(y_true_arr - yh_arr) / denom_pt).tolist())
        return series_losses, point_losses

    for y_tr, eff_h, y_true_arr in tasks:
        m = model_cls({}, ctx)
        m.fit(y_tr)
        pred_df = m.predict(eff_h)
        yh = pd.to_numeric(pred_df["yhat"], errors="coerce").to_numpy(dtype=float)[:eff_h]
        series_losses.append(_series_wape(y_true_arr, yh))
        denom_pt = max(1e-6, float(np.mean(np.abs(y_true_arr))))
        point_losses.extend((np.abs(y_true_arr - yh) / denom_pt).tolist())
    return series_losses, point_losses


def score_similarity_kernel(
    ev: Any,
    panel_df: pd.DataFrame,
    kernel_fn: Any | None,
    *,
    is_lockdown: bool,
    lockdown_truth_df: pd.DataFrame | None = None,
    candidate_code: str | None = None,
    entrypoint: str | None = None,
    timeout_seconds: float = 10.0,
) -> tuple[list[float], list[float]]:
    """Evaluate a candidate similarity kernel via analog/k-NN cross-series pooling."""
    series_records: list[tuple[np.ndarray, np.ndarray]] = []
    if not is_lockdown:
        for _, grp in panel_df.groupby(ev.ts_id_col, sort=True):
            grp_s = grp.sort_values(ev.date_col).reset_index(drop=True)
            y_all = (
                pd.to_numeric(grp_s[ev.target_col], errors="coerce")
                .ffill()
                .bfill()
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            eff_h = min(ev.horizon, max(2, len(y_all) // 4))
            if len(y_all) <= eff_h:
                continue
            series_records.append((y_all[:-eff_h], y_all[-eff_h:]))
    else:
        if not (lockdown_truth_df is not None):
            raise RuntimeError("Invariant failed: lockdown_truth_df is not None")
        for tid, grp_lock in lockdown_truth_df.groupby(ev.ts_id_col, sort=True):
            grp_in = panel_df[panel_df[ev.ts_id_col].astype(str) == str(tid)].sort_values(
                ev.date_col
            )
            if grp_in.empty:
                continue
            y_tr = (
                pd.to_numeric(grp_in[ev.target_col], errors="coerce")
                .ffill()
                .bfill()
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            y_lock = (
                pd.to_numeric(grp_lock.sort_values(ev.date_col)[ev.target_col], errors="coerce")
                .ffill()
                .bfill()
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            if len(y_tr) == 0 or len(y_lock) == 0:
                continue
            series_records.append((y_tr, y_lock))

    if not series_records:
        return [float("inf")], [float("inf")]

    n_series = len(series_records)
    max_h = max(len(y_v) for _, y_v in series_records)
    feat_rows: list[np.ndarray] = []
    cont_rows: list[np.ndarray] = []
    means: list[float] = []
    stds: list[float] = []
    last_vals: list[float] = []

    for y_tr, _ in series_records:
        mu = float(np.mean(y_tr))
        sd = max(1e-6, float(np.std(y_tr)))
        z_tr = (y_tr - mu) / sd
        means.append(mu)
        stds.append(sd)
        last_vals.append(float(y_tr[-1]))

        tail_len = 14
        if len(z_tr) >= tail_len:
            z_tail = z_tr[-tail_len:]
        else:
            z_tail = np.pad(z_tr, (tail_len - len(z_tr), 0), mode="edge")
        vel_tail = np.diff(z_tail, prepend=z_tail[0])
        acc_tail = np.diff(vel_tail, prepend=vel_tail[0])

        period = min(7, max(2, len(z_tr) // 2))
        t_idx = np.arange(len(z_tr), dtype=float)
        t_mean = float(np.mean(t_idx))
        denom = float(np.dot(t_idx - t_mean, t_idx - t_mean)) + 1e-6
        slope = float(np.dot(t_idx - t_mean, z_tr)) / denom if len(z_tr) >= 4 else 0.0
        trend_tr = slope * (t_idx - t_mean)
        detrended = z_tr - trend_tr

        s_prof = np.zeros(7, dtype=float)
        for rem in range(7):
            r_mod = rem % period
            vals_rem = detrended[r_mod::period]
            s_prof[rem] = float(np.mean(vals_rem)) if len(vals_rem) > 0 else 0.0
        s_prof -= float(np.mean(s_prof[:period]))
        feat_rows.append(np.concatenate([z_tail, vel_tail, acc_tail, s_prof]))

        term_trend = float(trend_tr[-1])
        cont = np.zeros(max_h, dtype=float)
        for step in range(max_h):
            idx_rem = (len(z_tr) + step) % period
            cont[step] = term_trend + float(s_prof[idx_rem]) + 0.5 * slope * float(step + 1)
        cont_rows.append(cont)

    features_mat = np.vstack(feat_rows)
    cont_mat = np.vstack(cont_rows)

    if kernel_fn is None and candidate_code is None:
        sim_mat = np.ones((n_series, n_series), dtype=float) / max(1, n_series)
    else:
        if candidate_code is not None and entrypoint is not None:
            raw_sim = execute_in_sandbox(
                candidate_code,
                entrypoint,
                features_mat.copy(),
                ev.profile_dict,
                timeout_seconds=timeout_seconds,
            )
        elif kernel_fn is not None:
            raw_sim = kernel_fn(features_mat.copy(), ev.profile_dict)
        else:
            raise ValueError("No similarity kernel callable or candidate_code provided.")
        sim_arr = np.asarray(raw_sim, dtype=float)
        if sim_arr.ndim != 2 or sim_arr.shape != (n_series, n_series):
            raise ValueError(
                "compute_evolved_similarity_kernel must return shape "
                f"({n_series}, {n_series}); got {sim_arr.shape}."
            )
        if not np.all(np.isfinite(sim_arr)):
            raise ValueError("compute_evolved_similarity_kernel returned non-finite values.")
        sim_mat = np.clip(sim_arr, 0.0, 1.0)

    series_losses: list[float] = []
    point_losses: list[float] = []
    is_candidate_kernel = kernel_fn is not None or candidate_code is not None
    for idx_i, (_, y_val) in enumerate(series_records):
        eff_h = len(y_val)
        if not is_candidate_kernel:
            w_row = sim_mat[idx_i]
            w_sum = max(1e-9, float(np.sum(w_row)))
            z_pool = (w_row / w_sum) @ cont_mat[:, :eff_h]
            pred_pool = means[idx_i] + stds[idx_i] * z_pool
            pred = 0.50 * pred_pool + 0.50 * last_vals[idx_i]
        else:
            w_row = np.power(np.maximum(0.0, sim_mat[idx_i]), 3.0)
            w_sum = float(np.sum(w_row))
            if w_sum <= 1e-9:
                w_row = np.zeros(n_series, dtype=float)
                w_row[idx_i] = 1.0
                w_sum = 1.0
            z_pool = (w_row / w_sum) @ cont_mat[:, :eff_h]
            pred = means[idx_i] + stds[idx_i] * z_pool

        series_losses.append(_series_wape(y_val, pred))
        denom_pt = max(1e-6, float(np.mean(np.abs(y_val))))
        point_losses.extend((np.abs(y_val - pred) / denom_pt).tolist())
    return series_losses, point_losses


def compute_policy_oof_weights(oof_df: pd.DataFrame, evolved_w: Any) -> dict[str, float]:
    """Derive normalized non-NaN model weights guided by all 19 ``AutoPolicyWeights`` fields."""
    decay = max(0.1, min(0.99, float(evolved_w.pass_decay_factor)))
    interm_min = max(0.0, float(evolved_w.intermittent_share_min))
    log1p_corr_min = max(0.0, float(evolved_w.log1p_level_vol_corr_min))
    log1p_growth_min = max(0.1, float(evolved_w.log1p_growth_ratio_min))
    resid_hetero_min = max(0.0, float(evolved_w.resid_hetero_min))
    break_min = max(0.0, float(evolved_w.structural_break_share_min))
    spike_min = max(0.0, float(evolved_w.outlier_spike_share_min))
    decay_ratio_min = max(0.1, float(evolved_w.direct_horizon_decay_ratio_min))
    acf1_min = max(0.0, float(evolved_w.resid_acf1_escalate_min))
    fva_min = max(0.0, float(evolved_w.fva_escalate_min_pct))
    wn_growth_tol = max(0.0, float(evolved_w.white_noise_growth_tol))
    wn_acf_max = max(0.0, float(evolved_w.white_noise_acf_season_max))
    req_wn_stop = bool(evolved_w.require_white_noise_stop)
    incl_reg_lags = bool(evolved_w.first_light_include_regression_lags)
    sel_rule = str(getattr(evolved_w, "first_light_selection_rule", "best_single")).strip().lower()
    tree_est = max(1, int(evolved_w.tree_n_estimators_fast))
    enable_sim_glob = bool(evolved_w.enable_similarity_global)
    sim_sil_thresh = max(0.0, float(evolved_w.similarity_silhouette_threshold))
    act_weights = getattr(evolved_w, "action_weights", None) or {}

    # Aggregate action priority intensity from action_weights (gain / cost ratio).
    act_ratios: list[float] = []
    if isinstance(act_weights, Mapping):
        for pair in act_weights.values():
            if isinstance(pair, (tuple, list)) and len(pair) == 2:
                gain = float(pair[0])
                cost = max(0.25, float(pair[1]))
                if math.isfinite(gain) and math.isfinite(cost):
                    act_ratios.append(gain / cost)
    action_intensity = float(np.mean(act_ratios)) if act_ratios else 0.10

    # Derive continuous policy sharpness factor from selection, escalation, and parsimony fields.
    rule_mult = 1.12 if sel_rule == "best_single" else (0.88 if sel_rule == "ensemble" else 1.0)
    wn_mult = 0.96 if req_wn_stop else 1.04
    sim_mult = 1.03 if enable_sim_glob else 0.97
    reg_mult = 1.02 if incl_reg_lags else 0.98
    tree_factor = 1.0 + 0.04 * math.tanh((tree_est - 60.0) / 100.0)
    fva_factor = 1.0 - 0.06 * math.tanh((fva_min - 3.0) / 10.0)
    wn_tol_factor = 1.0 - 0.04 * math.tanh((wn_growth_tol - 0.18) + (wn_acf_max - 0.17))
    sil_factor = 1.0 - 0.03 * math.tanh(sim_sil_thresh - 0.30)
    act_factor = 1.0 + 0.08 * math.tanh(action_intensity - 0.10)
    # Diagnostic threshold aggressiveness posture (lower thresholds -> stronger escalation).
    thresh_posture = (
        0.15 * (0.165 - interm_min)
        + 0.12 * (0.635 - log1p_corr_min)
        + 0.06 * (1.336 - log1p_growth_min)
        + 0.12 * (0.30 - resid_hetero_min)
        + 0.10 * (0.251 - break_min)
        + 0.10 * (0.195 - spike_min)
        + 0.08 * (1.323 - decay_ratio_min)
        + 0.12 * (0.309 - acf1_min)
    )
    posture_factor = 1.0 + 0.12 * math.tanh(thresh_posture)

    eff_exponent = max(
        0.5,
        (2.0 / decay)
        * rule_mult
        * wn_mult
        * sim_mult
        * reg_mult
        * tree_factor
        * fva_factor
        * wn_tol_factor
        * sil_factor
        * act_factor
        * posture_factor,
    )

    w_pol: dict[str, float] = {}
    for m_name, grp_m in oof_df.groupby("model_type", sort=False):
        name_s = str(m_name)
        if name_s.startswith("ensemble_"):
            continue
        yt = pd.to_numeric(grp_m["y_true"], errors="coerce").to_numpy(dtype=float)
        yh = pd.to_numeric(grp_m["yhat"], errors="coerce").to_numpy(dtype=float)
        raw_wape = _series_wape(yt, yh)
        # P0-52: skip models with non-finite WAPE (max(1e-6, nan) would return 1e-6 -> 1e12 weight!)
        if not math.isfinite(raw_wape):
            continue

        valid = np.isfinite(yt) & np.isfinite(yh)
        yt_v = yt[valid]
        yh_v = yh[valid]
        err = yt_v - yh_v
        abs_err = np.abs(err)
        n_pts = len(err)

        # Per-model OOF diagnostic alignment against evolved policy thresholds.
        diag_pen = 0.0
        if n_pts >= 2:
            half = max(1, n_pts // 2)
            early_mae = float(np.mean(abs_err[:half])) + 1e-6
            late_mae = float(np.mean(abs_err[half:]))
            decay_ratio = late_mae / early_mae
            diag_pen += 0.05 * max(0.0, decay_ratio - decay_ratio_min)

            mad = float(np.median(abs_err)) + 1e-6
            spike_share = float(np.mean(abs_err > 2.5 * mad))
            break_share = float(np.mean(np.abs(np.diff(err)) > 2.0 * mad))
            diag_pen += 0.08 * max(0.0, spike_share - spike_min)
            diag_pen += 0.08 * max(0.0, break_share - break_min)

            zero_share = float(np.mean(np.abs(yt_v) <= 1e-9))
            diag_pen += 0.06 * max(0.0, zero_share - interm_min)

            if n_pts >= 3 and float(np.std(err[:-1])) > 1e-9 and float(np.std(err[1:])) > 1e-9:
                acf1 = abs(float(np.corrcoef(err[:-1], err[1:])[0, 1]))
                if math.isfinite(acf1):
                    diag_pen += 0.10 * max(0.0, acf1 - acf1_min)
            if n_pts >= 3 and float(np.std(np.abs(yt_v))) > 1e-9 and float(np.std(abs_err)) > 1e-9:
                h_corr = abs(float(np.corrcoef(np.abs(yt_v), abs_err)[0, 1]))
                if math.isfinite(h_corr):
                    diag_pen += 0.06 * max(0.0, h_corr - resid_hetero_min)
                    diag_pen += 0.05 * max(0.0, h_corr - log1p_corr_min)

        # Capability bonus for matching model families/tags when policy enables them.
        cap_mult = 1.0
        lower_name = name_s.lower()
        if enable_sim_glob and "@similarity_global" in lower_name:
            cap_mult *= 1.0 + 0.06 * max(0.0, 1.0 - sim_sil_thresh)
        if incl_reg_lags and "regression_lags" in lower_name:
            cap_mult *= 1.04
        if any(tok in lower_name for tok in ("lightgbm", "xgboost", "catboost", "random_forest")):
            cap_mult *= tree_factor

        eff_loss = max(1e-6, raw_wape * (1.0 + diag_pen))
        w_pol[name_s] = cap_mult / (eff_loss**eff_exponent)

    tot_w = sum(w_pol.values())
    if not w_pol or not math.isfinite(tot_w) or tot_w <= 0.0:
        raise ValueError("No finite base model OOF scores available for policy weighting.")
    return {k: v / tot_w for k, v in w_pol.items()}
