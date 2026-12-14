"""Forecast frame preparation, price elasticity & similarity resolution, hierarchy rollup, and "
"CVaR."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..prescriptive_frames import resolve_oof_target_col
from .contracts import (
    MAX_DEMAND_MULTIPLIER as _MAX_DEMAND_MULTIPLIER,
)
from .contracts import (
    MAX_ELASTICITY as _MAX_ELASTICITY,
)
from .contracts import (
    MIN_ELASTICITY as _MIN_ELASTICITY,
)


def _resolve_sku_param(
    spec: float | int | Mapping[str, float | int] | str | None,
    ts_ids: Sequence[str],
    default: float,
    *,
    df: pd.DataFrame | None = None,
    ts_id_col: str = "ts_id",
) -> dict[str, float]:
    """Resolve a scalar, per-SKU mapping, or DataFrame column name into a ``{ts_id: float}`` map."""
    if spec is None:
        return {ts: float(default) for ts in ts_ids}
    if isinstance(spec, str):
        if df is not None and spec in df.columns and ts_id_col in df.columns:
            grouped = (
                df.groupby(df[ts_id_col].astype(str))[spec]
                .apply(lambda s: float(pd.to_numeric(s, errors="coerce").dropna().median()))
                .to_dict()
            )
            return {
                ts: (
                    float(grouped[ts])
                    if ts in grouped and np.isfinite(grouped[ts])
                    else float(default)
                )
                for ts in ts_ids
            }
        return {ts: float(default) for ts in ts_ids}
    if isinstance(spec, Mapping):
        str_map = {str(k): float(v) for k, v in spec.items() if v is not None and np.isfinite(v)}
        return {ts: float(str_map.get(ts, default)) for ts in ts_ids}
    val = float(spec) if np.isfinite(float(spec)) else float(default)
    return dict.fromkeys(ts_ids, val)


_AGGREGATE_TS_IDS = frozenset({"__total__", "Total", "TOTAL", "ALL", "__all__"})
_RECONCILIATION_PRIORITY: tuple[str, ...] = (
    "cross_temporal_mint",
    "mint_nonneg",
    "mint_shrink",
    "wls_struct",
    "wls_var",
    "ols",
    "bottom_up",
    "top_down",
)
_ENSEMBLE_PRIORITY: tuple[str, ...] = (
    "ensemble_champion",
    "champion",
    "ensemble_nnls",
    "ensemble_ridge",
    "ensemble_xgb",
    "ensemble_inverse_error",
    "ensemble_mean",
    "ensemble_median",
)


def _filter_aggregate_nodes(
    df: pd.DataFrame,
    *,
    history_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Filter out aggregate hierarchy rollup nodes so leaf SKUs are never double-counted."""
    if df.empty or "ts_id" not in df.columns:
        return df

    out = df[~df["ts_id"].isin(_AGGREGATE_TS_IDS)].copy()
    if "is_aggregate" in out.columns:
        non_agg = out[~out["is_aggregate"].fillna(False).astype(bool)]
        if not non_agg.empty:
            out = non_agg.copy()
    if "hierarchy_level" in out.columns:
        leaf_mask = (
            out["hierarchy_level"]
            .fillna("leaf")
            .astype(str)
            .str.lower()
            .isin({"leaf", "bottom", ""})
        )
        if leaf_mask.any():
            out = out[leaf_mask].copy()

    # If history_df is provided, restrict to leaf ts_ids present in history_df when they overlap.
    if history_df is not None and not history_df.empty and "ts_id" in history_df.columns:
        hist_ids = {
            str(x)
            for x in history_df["ts_id"].dropna().unique()
            if str(x) not in _AGGREGATE_TS_IDS
            and not str(x).startswith("level_")
            and "=" not in str(x)
        }
        if hist_ids:
            matched = out[out["ts_id"].isin(hist_ids)]
            if not matched.empty:
                out = matched.copy()
    else:
        # Exclude synthetic rollup IDs like "region=East" or "East::Beverages" when plain leaves
        # exist.
        plain_mask = (
            ~out["ts_id"].str.startswith("level_")
            & ~out["ts_id"].str.contains("=", regex=False)
            & ~out["ts_id"].str.contains("::", regex=False)
        )
        if plain_mask.any() and not plain_mask.all():
            out = out[plain_mask].copy()

    return out


def _select_best_model_and_reconciliation(
    df: pd.DataFrame,
    *,
    model_type: str | None = None,
    reconciliation_method: str | None = None,
    prefer_reconciled: bool = True,
    oof_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Select a single coherent model/reconciliation slice and deduplicate `(ts_id, ds)`."""
    if df.empty:
        return df

    out = df.copy()
    # 1. Exclude backtest fold rows if final forecast horizon rows are present alongside them.
    if "is_backtest" in out.columns:
        final_mask = ~out["is_backtest"].fillna(False).astype(bool)
        if final_mask.any():
            out = out[final_mask].copy()
    elif "fold" in out.columns:
        na_mask = out["fold"].isna() | (pd.to_numeric(out["fold"], errors="coerce") < 0)
        if na_mask.any():
            out = out[na_mask].copy()

    # 2. Filter by reconciliation_method / is_reconciled when present.
    if "reconciliation_method" in out.columns:
        rec_series = out["reconciliation_method"].fillna("").astype(str)
        if reconciliation_method is not None:
            exact_rec = out[rec_series == str(reconciliation_method)]
            if not exact_rec.empty:
                out = exact_rec.copy()
        elif prefer_reconciled:
            for cand_rec in _RECONCILIATION_PRIORITY:
                cand_rows = out[rec_series == cand_rec]
                if not cand_rows.empty:
                    out = cand_rows.copy()
                    break
    elif prefer_reconciled and "is_reconciled" in out.columns and model_type is None:
        rec_mask = out["is_reconciled"].fillna(False).astype(bool)
        if rec_mask.any():
            out = out[rec_mask].copy()

    # 3. Filter or select model_type across base models, @<tag> variants, ensembles, and OOF
    # champions.
    if "model_type" in out.columns and out["model_type"].dropna().nunique() > 0:
        m_col = out["model_type"].astype(str)
        if model_type is not None:
            req = str(model_type)
            exact = out[m_col == req]
            if not exact.empty:
                out = exact.copy()
            else:
                prefix_match = out[
                    m_col.str.startswith(req + "@") | m_col.str.startswith(req + "_")
                ]
                if not prefix_match.empty:
                    first_m = str(prefix_match["model_type"].dropna().iloc[0])
                    out = prefix_match[prefix_match["model_type"].astype(str) == first_m].copy()
        elif out["model_type"].dropna().nunique() > 1:
            avail_models = list(dict.fromkeys(out["model_type"].dropna().astype(str)))
            chosen_global: str | None = None
            # a) Prefer reconciled model_type suffix if prefer_reconciled is True.
            if prefer_reconciled:
                for cand_rec in _RECONCILIATION_PRIORITY:
                    rec_m = next((m for m in avail_models if cand_rec in m), None)
                    if rec_m is not None:
                        chosen_global = rec_m
                        break
            # b) Prefer ensemble strategies in priority order.
            if chosen_global is None:
                for ens_m in _ENSEMBLE_PRIORITY:
                    if ens_m in avail_models:
                        chosen_global = ens_m
                        break
            # c) If OOF predictions are available, select per-SKU champion (lowest OOF WAPE/MAE).
            if (
                chosen_global is None
                and oof_df is not None
                and not oof_df.empty
                and (
                    resolve_oof_target_col(oof_df) is not None
                    and {"ts_id", "model_type", "yhat"}.issubset(oof_df.columns)
                )
            ):
                oof_sub = oof_df[oof_df["model_type"].astype(str).isin(avail_models)].copy()
                if not oof_sub.empty:
                    oof_sub["abs_err"] = (
                        pd.to_numeric(
                            oof_sub[resolve_oof_target_col(oof_sub) or "y"], errors="coerce"
                        )
                        - pd.to_numeric(oof_sub["yhat"], errors="coerce")
                    ).abs()
                    sku_errs = (
                        oof_sub.groupby(
                            [oof_sub["ts_id"].astype(str), oof_sub["model_type"].astype(str)]
                        )["abs_err"]
                        .mean()
                        .reset_index()
                    )
                    best_per_sku = (
                        sku_errs.sort_values(["ts_id", "abs_err"])
                        .drop_duplicates(subset=["ts_id"], keep="first")
                        .set_index("ts_id")["model_type"]
                        .to_dict()
                    )
                    if best_per_sku:
                        default_m = str(sku_errs.groupby("model_type")["abs_err"].mean().idxmin())
                        mapped_m = out["ts_id"].map(lambda t: best_per_sku.get(str(t), default_m))
                        filtered_oof = out[out["model_type"].astype(str) == mapped_m]
                        if not filtered_oof.empty:
                            out = filtered_oof.copy()
                            chosen_global = "__per_sku_oof_champion__"
            # d) Prefer specialized @<tag> variants (@monotone, @similarity_*, @transform_*) or
            # first model.
            if chosen_global is None:
                tagged = [m for m in avail_models if "@" in m]
                chosen_global = tagged[0] if tagged else avail_models[0]
            if chosen_global != "__per_sku_oof_champion__":
                out = out[out["model_type"].astype(str) == chosen_global].copy()

    return out


def _prepare_forecast_frame(
    predictions_or_panel_df: pd.DataFrame,
    *,
    history_df: pd.DataFrame | None = None,
    oof_df: pd.DataFrame | None = None,
    model_type: str | None = None,
    reconciliation_method: str | None = None,
    prefer_reconciled: bool = True,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    horizon: int = 14,
    freq: str = "D",
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Normalize input into a clean `(forecasts_df, history_df)` pair."""
    if predictions_or_panel_df is None or predictions_or_panel_df.empty:
        return pd.DataFrame(), history_df

    df = predictions_or_panel_df.copy()
    if ts_id_col != "ts_id" and ts_id_col in df.columns and "ts_id" not in df.columns:
        df = df.rename(columns={ts_id_col: "ts_id"})
    if "ts_id" not in df.columns:
        df["ts_id"] = "series_0"
    df["ts_id"] = df["ts_id"].astype(str)

    if "forecast_date" in df.columns and "ds" not in df.columns:
        df = df.rename(columns={"forecast_date": "ds"})
    elif date_col != "ds" and date_col in df.columns and "ds" not in df.columns:
        df = df.rename(columns={date_col: "ds"})

    if "segment" in df.columns and (df["segment"] == "forecast").any():
        if history_df is None and (df["segment"] == "history").any():
            history_df = df[df["segment"] == "history"].copy()
        df = df[df["segment"] == "forecast"].copy()

    if history_df is not None and not history_df.empty:
        h_copy = history_df.copy()
        if ts_id_col != "ts_id" and ts_id_col in h_copy.columns and "ts_id" not in h_copy.columns:
            h_copy = h_copy.rename(columns={ts_id_col: "ts_id"})
        if "ts_id" in h_copy.columns:
            h_copy["ts_id"] = h_copy["ts_id"].astype(str)
            h_copy = _filter_aggregate_nodes(h_copy)
        history_df = h_copy

    df = _filter_aggregate_nodes(df, history_df=history_df)

    if "yhat" in df.columns:
        df = _select_best_model_and_reconciliation(
            df,
            model_type=model_type,
            reconciliation_method=reconciliation_method,
            prefer_reconciled=prefer_reconciled,
            oof_df=oof_df,
        )
        df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
        df["yhat"] = pd.to_numeric(df["yhat"], errors="coerce").fillna(0.0).clip(lower=0.0)
        df = (
            df.dropna(subset=["ds"])
            .sort_values(["ts_id", "ds"])
            .drop_duplicates(subset=["ts_id", "ds"], keep="last")
            .reset_index(drop=True)
        )
        return df, history_df

    # Input is a historical panel without 'yhat'; synthesize baseline horizon forecasts.
    eff_hist = history_df if history_df is not None else df.copy()
    val_col = target_col if target_col in df.columns else ("y" if "y" in df.columns else None)
    if val_col is None:
        return pd.DataFrame(), eff_hist

    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    df = (
        df.dropna(subset=["ds", val_col])
        .sort_values(["ts_id", "ds"])
        .drop_duplicates(subset=["ts_id", "ds"], keep="last")
        .reset_index(drop=True)
    )
    if df.empty:
        return pd.DataFrame(), eff_hist

    eff_h = max(1, int(horizon))
    rows: list[dict[str, Any]] = []
    for ts_id, grp in df.groupby("ts_id", sort=True):
        y_vals = grp[val_col].to_numpy(dtype=float)
        y_vals = y_vals[np.isfinite(y_vals)]
        base_level = float(np.nanmean(y_vals[-min(len(y_vals), 14) :])) if len(y_vals) else 10.0
        base_level = max(0.0, base_level)
        last_ds = pd.Timestamp(grp["ds"].max())
        try:
            future_dates = pd.date_range(last_ds, periods=eff_h + 1, freq=freq)[1:]
        except ValueError:
            future_dates = pd.date_range(last_ds, periods=eff_h + 1, freq="D")[1:]
        for step_idx, f_ds in enumerate(future_dates):
            seasonal_val = (
                float(max(0.0, y_vals[-(7 - (step_idx % 7))])) if len(y_vals) >= 7 else base_level
            )
            yhat_val = 0.7 * base_level + 0.3 * seasonal_val
            rows.append({"ts_id": str(ts_id), "ds": f_ds, "yhat": float(max(0.0, yhat_val))})
    return pd.DataFrame(rows), eff_hist


def _resolve_price_elasticities_and_similarity(
    ts_ids: Sequence[str],
    *,
    history_df: pd.DataFrame | None,
    price_elasticity: float | Mapping[str, float] | None,
    price_col: str | None,
    covariate_cols: Sequence[str] | None = None,
    elasticity_df: pd.DataFrame | None = None,
    use_digital_twin_elasticity: bool,
    default_elasticity: float,
    similarity_df: pd.DataFrame | None,
    similarity_method: str,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
) -> tuple[dict[str, float], dict[str, str], dict[str, float]]:
    """Resolve per-SKU own-price elasticity, elasticity provenance, and peer similarity weights.

    Returns:
        Tuple of ``(elasticity_map, source_map, mean_peer_similarity_map)``.
    """
    fallback_elast = float(
        np.clip(-abs(float(default_elasticity)), _MIN_ELASTICITY, _MAX_ELASTICITY)
    )
    elast_map: dict[str, float] = {}
    source_map: dict[str, str] = {}

    if isinstance(price_elasticity, (int, float)) and np.isfinite(float(price_elasticity)):
        val = float(np.clip(-abs(float(price_elasticity)), _MIN_ELASTICITY, _MAX_ELASTICITY))
        for ts in ts_ids:
            elast_map[ts] = val
            source_map[ts] = "own_history"
    elif isinstance(price_elasticity, Mapping):
        for k, v in price_elasticity.items():
            if v is not None and np.isfinite(float(v)):
                elast_map[str(k)] = float(np.clip(-abs(float(v)), _MIN_ELASTICITY, _MAX_ELASTICITY))
                source_map[str(k)] = "own_history"

    # Ingest precomputed own-price elasticity frame (never treat fractional promo lift
    # `net_causal_elasticity` as own-price elasticity d(ln Q)/d(ln P) — P0-79).
    if elasticity_df is not None and not elasticity_df.empty and "ts_id" in elasticity_df.columns:
        for cand_ecol in (
            "price_elasticity",
            "own_price_elasticity",
            "elasticity",
        ):
            if cand_ecol in elasticity_df.columns:
                grouped_e = (
                    elasticity_df.groupby(elasticity_df["ts_id"].astype(str))[cand_ecol]
                    .apply(lambda s: float(pd.to_numeric(s, errors="coerce").dropna().median()))
                    .to_dict()
                )
                for ts_k, e_val in grouped_e.items():
                    if ts_k not in elast_map and np.isfinite(e_val) and float(e_val) != 0.0:
                        elast_map[str(ts_k)] = float(
                            np.clip(-abs(float(e_val)), _MIN_ELASTICITY, _MAX_ELASTICITY)
                        )
                        source_map[str(ts_k)] = "own_history"
                break

    # Estimate own-history price elasticity from history_df when not explicitly provided.
    hist_norm: pd.DataFrame | None = None
    if history_df is not None and not history_df.empty:
        hist_norm = history_df.copy()
        if (
            ts_id_col != "ts_id"
            and ts_id_col in hist_norm.columns
            and "ts_id" not in hist_norm.columns
        ):
            hist_norm = hist_norm.rename(columns={ts_id_col: "ts_id"})
        if date_col != "ds" and date_col in hist_norm.columns and "ds" not in hist_norm.columns:
            hist_norm = hist_norm.rename(columns={date_col: "ds"})
        if target_col != "y" and target_col in hist_norm.columns and "y" not in hist_norm.columns:
            hist_norm = hist_norm.rename(columns={target_col: "y"})
        if "ts_id" in hist_norm.columns:
            hist_norm["ts_id"] = hist_norm["ts_id"].astype(str)

        eff_pcol = price_col
        if eff_pcol is None:
            for cand in ("price", "unit_price", "price_index", "base_price"):
                if cand in hist_norm.columns:
                    eff_pcol = cand
                    break

        if eff_pcol is not None and eff_pcol in hist_norm.columns and "y" in hist_norm.columns:
            # Auto-detect exogenous control covariates (promotions, holidays, weather degree-days)
            # so simultaneous promo/weather spikes never confound own-price elasticity.
            ctrl_candidates: list[str] = []
            if covariate_cols:
                ctrl_candidates.extend(
                    str(c)
                    for c in covariate_cols
                    if str(c) in hist_norm.columns and str(c) not in {eff_pcol, "y", "ts_id", "ds"}
                )
            for col_name in hist_norm.columns:
                c_str = str(col_name)
                c_low = c_str.lower()
                if (
                    c_str not in {eff_pcol, "y", "ts_id", "ds"}
                    and c_str not in ctrl_candidates
                    and any(
                        tok in c_low
                        for tok in (
                            "promo",
                            "holiday",
                            "hdd",
                            "cdd",
                            "adstock",
                            "feature",
                            "marketing",
                            "temp",
                            "event",
                            "is_weekend",
                        )
                    )
                ):
                    ctrl_candidates.append(c_str)

            for ts_key, grp in hist_norm.sort_values("ds").groupby("ts_id"):
                ts_str = str(ts_key)
                if ts_str in elast_map:
                    continue
                use_cols = [eff_pcol, "y", *[c for c in ctrl_candidates if c in grp.columns]]
                sub_raw = grp[use_cols].apply(pd.to_numeric, errors="coerce")
                valid_mask = sub_raw[eff_pcol].notna() & sub_raw["y"].notna()
                sub = sub_raw.loc[valid_mask].fillna(0.0)
                if len(sub) < 6:
                    continue
                p_vals = sub[eff_pcol].to_numpy(dtype=float)
                y_vals = sub["y"].to_numpy(dtype=float)
                p_med = float(np.median(p_vals))
                p_min = float(np.min(p_vals))
                p_std = float(np.std(p_vals))
                has_markdown_history = (
                    p_med > 0.0 and p_std > 1e-4 and (p_med - p_min) / p_med >= 0.03
                )
                if not has_markdown_history or np.all(y_vals <= 0.0):
                    continue

                # Frisch-Waugh-Lovell log-log own-price elasticity partialling out trend,
                # weekly harmonics, and any exogenous promotional/holiday/weather covariates.
                n_obs = len(p_vals)
                t_grid = np.arange(n_obs, dtype=float)
                nuisance_cols = [
                    np.ones(n_obs, dtype=float),
                    t_grid / float(max(n_obs, 1)),
                    np.sin(2.0 * np.pi * t_grid / 7.0),
                    np.cos(2.0 * np.pi * t_grid / 7.0),
                    np.sin(4.0 * np.pi * t_grid / 7.0),
                    np.cos(4.0 * np.pi * t_grid / 7.0),
                ]
                for c_col in ctrl_candidates:
                    if c_col in sub.columns:
                        c_vec = sub[c_col].to_numpy(dtype=float)
                        c_std = float(np.std(c_vec))
                        if c_std > 1e-8:
                            nuisance_cols.append((c_vec - float(np.mean(c_vec))) / c_std)
                w_mat = np.column_stack(nuisance_cols)
                log_p = np.log(np.maximum(p_vals, 1e-6))
                log_y = np.log(np.maximum(y_vals, 1e-6))
                gram = w_mat.T @ w_mat + 1e-4 * np.eye(w_mat.shape[1])
                p_tilde = log_p - w_mat @ np.linalg.solve(gram, w_mat.T @ log_p)
                y_tilde = log_y - w_mat @ np.linalg.solve(gram, w_mat.T @ log_y)
                denom = float(np.dot(p_tilde, p_tilde))
                if denom > 1e-8:
                    est_val = float(np.dot(p_tilde, y_tilde) / denom)
                    if np.isfinite(est_val) and est_val < -0.05:
                        elast_map[ts_str] = float(
                            np.clip(est_val, _MIN_ELASTICITY, _MAX_ELASTICITY)
                        )
                        source_map[ts_str] = "own_history"

    # Compute or normalize pairwise similarity for digital-twin borrowing & cannibalization.
    pairs_df = similarity_df
    need_twin_borrowing = (
        use_digital_twin_elasticity
        and bool(elast_map)
        and any(ts not in elast_map for ts in ts_ids)
    )
    if (
        pairs_df is None
        and need_twin_borrowing
        and hist_norm is not None
        and "ts_id" in hist_norm.columns
        and "y" in hist_norm.columns
        and hist_norm["ts_id"].nunique() >= 2
    ):
        from ..similarity import compute_similarity_matrix

        eff_sim_method = "spectral_phase" if similarity_method == "hybrid" else similarity_method
        sim_res = compute_similarity_matrix(
            hist_norm,
            method=eff_sim_method,
            ts_id_col="ts_id",
            date_col="ds",
            target_col="y",
        )
        pairs_df = sim_res.pairs_df

    peer_sim_map: dict[str, float] = {ts: (0.25 if len(ts_ids) > 1 else 0.0) for ts in ts_ids}
    donor_weights: dict[str, list[tuple[str, float]]] = {ts: [] for ts in ts_ids}

    if pairs_df is not None and not pairs_df.empty:
        col_a = "ts_id" if "ts_id" in pairs_df.columns else pairs_df.columns[0]
        col_b = (
            "neighbor_ts_id"
            if "neighbor_ts_id" in pairs_df.columns
            else ("peer_ts_id" if "peer_ts_id" in pairs_df.columns else pairs_df.columns[1])
        )
        score_col = (
            "similarity"
            if "similarity" in pairs_df.columns
            else ("composite_similarity" if "composite_similarity" in pairs_df.columns else None)
        )
        if score_col is not None:
            for row in pairs_df.itertuples(index=False):
                a = str(getattr(row, col_a))
                b = str(getattr(row, col_b))
                s = float(getattr(row, score_col))
                if a != b and np.isfinite(s) and s > 0.0:
                    if a in donor_weights:
                        donor_weights[a].append((b, float(np.clip(s, 0.0, 1.0))))
                    if b in donor_weights:
                        donor_weights[b].append((a, float(np.clip(s, 0.0, 1.0))))

    for ts in ts_ids:
        neighbors = donor_weights.get(ts, [])
        if neighbors:
            active_peers = [w for peer, w in neighbors if peer in ts_ids and peer != ts]
            if active_peers:
                peer_sim_map[ts] = float(np.clip(np.mean(active_peers), 0.0, 1.0))
        if ts not in elast_map and use_digital_twin_elasticity:
            valid_donors = [(peer, w) for peer, w in neighbors if peer in elast_map and w > 0.0]
            if not valid_donors and elast_map:
                # Borrow from any in-panel peer with measured own_history elasticity.
                valid_donors = [(peer, 0.5) for peer in elast_map if peer != ts]
            if valid_donors:
                valid_donors.sort(key=lambda item: item[1], reverse=True)
                top_donors = valid_donors[:3]
                w_sum = sum(w for _, w in top_donors)
                borrowed = sum(w * elast_map[p] for p, w in top_donors) / max(w_sum, 1e-9)
                elast_map[ts] = float(np.clip(borrowed, _MIN_ELASTICITY, _MAX_ELASTICITY))
                source_map[ts] = "digital_twin_borrowed"

    for ts in ts_ids:
        if ts not in elast_map:
            elast_map[ts] = fallback_elast
            source_map[ts] = "prior_default"

    return elast_map, source_map, peer_sim_map


def _demand_at_discount(base_units: float, discount_pct: float, elasticity: float) -> float:
    """Compute expected units demanded at ``discount_pct`` under constant-elasticity demand."""
    if base_units <= 0.0:
        return 0.0
    d = float(np.clip(discount_pct, 0.0, 0.95))
    if d <= 0.0:
        return float(base_units)
    elast = float(np.clip(elasticity, _MIN_ELASTICITY, _MAX_ELASTICITY))
    multiplier = float(min(_MAX_DEMAND_MULTIPLIER, (1.0 - d) ** elast))
    return float(base_units * multiplier)


_ADDITIVE_ROLLUP_CANDIDATES: tuple[str, ...] = (
    "initial_inventory",
    "baseline_sell_through_units",
    "optimal_sell_through_units",
    "unsold_terminal_units",
    "salvage_recovery",
    "spoilage_cost_incurred",
    "total_space_freed",
    "baseline_gross_profit",
    "optimal_gross_profit",
    "net_profit_lift",
    "baseline_units",
    "optimal_units",
    "incremental_units",
    "baseline_margin",
    "optimal_margin",
    "rebate_allocated",
    "shortfall_penalty_allocated",
    "net_contract_value",
    "transferred_out_units",
    "transferred_in_units",
    "lost_walk_units",
    "post_assortment_units",
    "fixed_slot_cost",
    "shelf_space",
    "baseline_profit",
    "post_assortment_profit",
    "net_profit_contribution",
)


def _build_hierarchy_rollup_df(
    summary_df: pd.DataFrame,
    *,
    ref_df: pd.DataFrame | None = None,
    source_df: pd.DataFrame | None = None,
    hierarchy_cols: Sequence[str] | str | None = "auto",
    additive_cols: Sequence[str] | None = None,
    ts_id_col: str = "ts_id",
) -> pd.DataFrame | None:
    """Build a bottom-up coherent hierarchical summary across ``__total__``, intermediate levels,
    and ``leaf`` SKUs when ``hierarchy_cols`` are present on ``ref_df`` / ``source_df``.
    """
    eff_ref = ref_df if ref_df is not None else source_df
    if summary_df.empty or eff_ref is None or eff_ref.empty or ts_id_col not in eff_ref.columns:
        return None

    eff_cols: list[str] = []
    if isinstance(hierarchy_cols, str):
        if hierarchy_cols == "auto":
            for cand in (
                "region",
                "category",
                "department",
                "store",
                "brand",
                "similarity_cluster_id",
            ):
                if cand in eff_ref.columns:
                    eff_cols.append(cand)
        elif hierarchy_cols in eff_ref.columns:
            eff_cols.append(hierarchy_cols)
    elif hierarchy_cols is not None:
        for item in hierarchy_cols:
            if isinstance(item, (list, tuple)):
                for sub_c in item:
                    if str(sub_c) in eff_ref.columns and str(sub_c) not in eff_cols:
                        eff_cols.append(str(sub_c))
            elif str(item) in eff_ref.columns and str(item) not in eff_cols:
                eff_cols.append(str(item))

    if not eff_cols:
        return None

    meta = (
        eff_ref[[ts_id_col, *eff_cols]]
        .rename(columns={ts_id_col: "ts_id"})
        .assign(ts_id=lambda d: d["ts_id"].astype(str))
        .drop_duplicates(subset=["ts_id"], keep="last")
    )
    merged = summary_df.merge(meta, on="ts_id", how="left")
    cand_cols = additive_cols if additive_cols is not None else _ADDITIVE_ROLLUP_CANDIDATES
    sum_cols = [c for c in cand_cols if c in merged.columns]
    if not sum_cols:
        return None

    rollup_rows: list[dict[str, Any]] = []
    # 1. Grand total (__total__)
    tot_row: dict[str, Any] = {
        "hierarchy_level": "__total__",
        "node_id": "__total__",
        "n_skus": len(merged),
    }
    for c in sum_cols:
        tot_row[c] = float(merged[c].sum())
    rollup_rows.append(tot_row)

    # 2. Each declared hierarchy level column (e.g. "region", "category")
    for col in eff_cols:
        for val, grp in merged.groupby(col, dropna=False):
            row_d: dict[str, Any] = {
                "hierarchy_level": col,
                "node_id": f"{col}={val}",
                "n_skus": len(grp),
            }
            for c in sum_cols:
                row_d[c] = float(grp[c].sum())
            rollup_rows.append(row_d)

    # 3. Bottom leaf rows
    for _, r in merged.iterrows():
        leaf_d: dict[str, Any] = {
            "hierarchy_level": "leaf",
            "node_id": str(r["ts_id"]),
            "n_skus": 1,
        }
        for c in sum_cols:
            leaf_d[c] = float(r[c])
        rollup_rows.append(leaf_d)

    return pd.DataFrame(rollup_rows)


def _estimate_cvar_downside_fraction(
    *,
    trajectories_df: pd.DataFrame | None,
    fc_df: pd.DataFrame,
    oof_df: pd.DataFrame | None,
    cvar_alpha: float,
    risk_aversion_lambda: float,
) -> float:
    """Estimate portfolio relative downside shortfall fraction at ``cvar_alpha`` from:
    1. Copula trajectory simulations (``trajectories_df``),
    2. Calibrated lower prediction intervals on ``fc_df`` (``aci_lower``, ``yhat_lower``),
    3. Out-of-fold empirical residuals on ``oof_df`` (``y`` vs. ``yhat``), or
    4. Conservative parametric fallback when ``risk_aversion_lambda > 0``.
    """
    q_tail = float(np.clip(1.0 - float(cvar_alpha), 0.01, 0.49))
    if (
        trajectories_df is not None
        and not trajectories_df.empty
        and "yhat_sim" in trajectories_df.columns
    ):
        path_col = "path_id" if "path_id" in trajectories_df.columns else "sample_id"
        if path_col in trajectories_df.columns:
            path_totals = trajectories_df.groupby(path_col)["yhat_sim"].sum().to_numpy(dtype=float)
            if len(path_totals) >= 5:
                mean_tot = float(np.mean(path_totals))
                q_cutoff = float(np.quantile(path_totals, q_tail))
                tail_vals = path_totals[path_totals <= q_cutoff]
                cvar_low = float(np.mean(tail_vals)) if len(tail_vals) else q_cutoff
                if mean_tot > 0.0:
                    return float(np.clip((mean_tot - cvar_low) / mean_tot, 0.0, 0.50))

    # Check calibrated lower prediction bounds (Online ACI, Conformal, or Quantiles) on fc_df.
    if not fc_df.empty and "yhat" in fc_df.columns:
        yhat_sum = float(pd.to_numeric(fc_df["yhat"], errors="coerce").fillna(0.0).sum())
        if yhat_sum > 0.0:
            for low_col in (
                "aci_lower",
                "yhat_lower",
                "q_0.05",
                "q_0.1",
                "q_0.10",
                "q05",
                "q10",
                "lower",
            ):
                if low_col in fc_df.columns:
                    low_vals = pd.to_numeric(fc_df[low_col], errors="coerce")
                    if low_vals.notna().any():
                        low_sum = float(low_vals.fillna(fc_df["yhat"]).clip(lower=0.0).sum())
                        if low_sum < yhat_sum:
                            return float(np.clip((yhat_sum - low_sum) / yhat_sum, 0.0, 0.50))

    # Check empirical OOF relative residuals when oof_df is available.
    if (
        oof_df is not None
        and not oof_df.empty
        and (resolve_oof_target_col(oof_df) is not None and "yhat" in oof_df.columns)
    ):
        y_oof = pd.to_numeric(
            oof_df[resolve_oof_target_col(oof_df) or "y"], errors="coerce"
        ).to_numpy(dtype=float)
        yh_oof = pd.to_numeric(oof_df["yhat"], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(y_oof) & np.isfinite(yh_oof) & (yh_oof > 1e-6)
        if int(np.sum(mask)) >= 5:
            rel_shortfall = np.clip((yh_oof[mask] - y_oof[mask]) / yh_oof[mask], -1.0, 1.0)
            q_cut = float(np.quantile(rel_shortfall, 1.0 - q_tail))
            tail_s = rel_shortfall[rel_shortfall >= q_cut]
            cvar_s = float(np.mean(tail_s)) if len(tail_s) else q_cut
            if cvar_s > 0.0:
                return float(np.clip(cvar_s, 0.0, 0.50))

    if float(risk_aversion_lambda) > 0.0:
        return 0.12
    return 0.0


resolve_sku_param = _resolve_sku_param
AGGREGATE_TS_IDS = _AGGREGATE_TS_IDS
RECONCILIATION_PRIORITY = _RECONCILIATION_PRIORITY
ENSEMBLE_PRIORITY = _ENSEMBLE_PRIORITY
filter_aggregate_nodes = _filter_aggregate_nodes
select_best_model_and_reconciliation = _select_best_model_and_reconciliation
prepare_forecast_frame = _prepare_forecast_frame
resolve_price_elasticities_and_similarity = _resolve_price_elasticities_and_similarity
demand_at_discount = _demand_at_discount
ADDITIVE_ROLLUP_CANDIDATES = _ADDITIVE_ROLLUP_CANDIDATES
build_hierarchy_rollup_df = _build_hierarchy_rollup_df
estimate_cvar_downside_fraction = _estimate_cvar_downside_fraction
