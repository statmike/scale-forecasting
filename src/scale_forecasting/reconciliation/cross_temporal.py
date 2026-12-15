"""Cross-temporal reconciliation uniting spatial MinT with temporal THieF hierarchies."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd

from ..errors import ConfigError, DataError
from ..seasonality import seasonal_period
from .hierarchy import HierarchySpec, ensure_hierarchy_nodes_present
from .spatial import (
    mint_whitener,
    project_slice,
    reconcile_matrix,
    verify_coherence,
)
from .temporal import (
    SafeArrayDict,
    TemporalHierarchySpec,
    aggregate_temporal_history,
    build_temporal_hierarchy,
    normalize_temporal_method,
    pad_base_forecast,
    reconcile_temporal_forecasts,
    reconcile_temporal_matrix,
    verify_temporal_coherence,
)

if TYPE_CHECKING:
    from ..config_schema import RunConfig

_SafeArrayDict = SafeArrayDict


def reconcile_spatial_matrix_frame(
    predictions_df: pd.DataFrame,
    spec: HierarchySpec,
    method: str = "mint_shrink",
    *,
    residuals_df: pd.DataFrame | None = None,
    oof_df: pd.DataFrame | None = None,
    history_df: pd.DataFrame | None = None,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    middle_level: Sequence[str] | str | int | None = None,
    stamp_method: bool = False,
    cfg: RunConfig | None = None,
) -> pd.DataFrame:
    """Pure spatial reconciliation helper used inside cross-temporal composition."""
    _ = (stamp_method, cfg)
    eff_residuals = residuals_df if residuals_df is not None else oof_df
    df = ensure_hierarchy_nodes_present(
        predictions_df, spec, ts_id_col=ts_id_col, date_col=date_col
    )
    g_mat = reconcile_matrix(
        spec,
        cast(Any, method),
        residuals_df=eff_residuals,
        history_df=history_df,
        ts_id_col=ts_id_col,
        date_col=date_col,
        target_col=target_col,
        middle_level=cast(Any, middle_level),
    )
    p_mat = spec.summing_matrix @ g_mat
    is_nonneg = method == "mint_nonneg"
    nonneg_lhs, w_inv_sqrt = (
        mint_whitener(spec, eff_residuals, ts_id_col=ts_id_col) if is_nonneg else (None, None)
    )
    dcol = (
        date_col
        if date_col in df.columns
        else ("forecast_date" if "forecast_date" in df.columns else "ds")
    )
    group_cols = [c for c in ("model_type", "fold_id", "cutoff_date", dcol) if c in df.columns]
    parts = [
        project_slice(
            grp,
            spec,
            p_mat,
            ts_id_col=ts_id_col,
            nonneg_lhs=nonneg_lhs,
            w_inv_sqrt=w_inv_sqrt,
        )
        for _, grp in df.groupby(group_cols, sort=False, dropna=False)
    ]
    return pd.concat(parts, ignore_index=True) if parts else df


def _learn_spatial_temporal_alpha(
    hier_spec: HierarchySpec,
    tspec: TemporalHierarchySpec,
    *,
    oof_df: pd.DataFrame | None,
    history_df: pd.DataFrame | None,
    piv_a: np.ndarray,
    piv_b: np.ndarray,
    ts_id_col: str,
    date_col: str,
    target_col: str,
) -> float:
    """Learn optimal convex weight ``alpha in [0.05, 0.95]`` from OOF or in-sample residuals."""
    _ = (piv_a, piv_b)
    # 1. Try out-of-fold residuals when available.
    if oof_df is not None and not oof_df.empty and {"y_true", "yhat"}.issubset(oof_df.columns):
        oof_dcol = (
            "ds"
            if "ds" in oof_df.columns
            else ("forecast_date" if "forecast_date" in oof_df.columns else date_col)
        )
        if ts_id_col in oof_df.columns and oof_dcol in oof_df.columns:
            work_oof = oof_df.copy()
            work_oof["_res"] = work_oof["y_true"].to_numpy(dtype=float) - work_oof["yhat"].to_numpy(
                dtype=float
            )
            res_piv = (
                work_oof.pivot_table(
                    index=ts_id_col, columns=oof_dcol, values="_res", aggfunc="mean"
                )
                .reindex(index=list(hier_spec.node_ids))
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            if res_piv.size > 0 and float(np.max(np.abs(res_piv))) > 1e-12:
                n_agg = hier_spec.n_aggregated
                bot_res = res_piv[n_agg:]
                agg_res = res_piv[:n_agg] if n_agg > 0 else bot_res
                # Spatial residual variance across hierarchy levels
                s_upper = (
                    hier_spec.summing_matrix[:n_agg] if n_agg > 0 else hier_spec.summing_matrix
                )
                cs_coh_err = agg_res - (s_upper @ bot_res)
                sigma2_cs = float(np.mean(cs_coh_err**2) + 0.5 * np.mean(agg_res**2))

                # Temporal residual variance across coarse calendar buckets k > 1
                temp_vars: list[float] = []
                for k in tspec.aggregations:
                    if int(k) <= 1:
                        continue
                    k_int = int(k)
                    if res_piv.shape[1] >= k_int:
                        n_blk = res_piv.shape[1] // k_int
                        trimmed = bot_res[:, -n_blk * k_int :].reshape(
                            bot_res.shape[0], n_blk, k_int
                        )
                        blk_mean_err = np.mean(trimmed, axis=2)
                        temp_vars.append(float(np.mean(blk_mean_err**2)))
                sigma2_temp = float(np.mean(temp_vars)) if temp_vars else float(np.mean(bot_res**2))
                denom = sigma2_cs + sigma2_temp
                if denom > 1e-12:
                    return float(np.clip(sigma2_temp / denom, 0.05, 0.95))

    # 2. Fallback to in-sample first-difference residuals from history_df when available.
    if (
        history_df is not None
        and not history_df.empty
        and ts_id_col in history_df.columns
        and target_col in history_df.columns
    ):
        h_dcol = (
            date_col
            if date_col in history_df.columns
            else ("ds" if "ds" in history_df.columns else "forecast_date")
        )
        if h_dcol in history_df.columns:
            h_piv = (
                history_df.pivot_table(
                    index=ts_id_col, columns=h_dcol, values=target_col, aggfunc="mean"
                )
                .reindex(index=list(hier_spec.bottom_ids))
                .ffill(axis=1)
                .bfill(axis=1)
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            if h_piv.shape[1] >= 4:
                diff1 = np.diff(h_piv, axis=1)
                if float(np.max(np.abs(diff1))) > 1e-12:
                    sigma2_cs = float(np.mean(np.var(diff1, axis=1)))
                    temp_vars_h: list[float] = []
                    for k in tspec.aggregations:
                        if int(k) <= 1:
                            continue
                        k_int = int(k)
                        if h_piv.shape[1] >= 2 * k_int:
                            n_blk = h_piv.shape[1] // k_int
                            blk = (
                                h_piv[:, -n_blk * k_int :]
                                .reshape(h_piv.shape[0], n_blk, k_int)
                                .mean(axis=2)
                            )
                            temp_vars_h.append(float(np.mean(np.diff(blk, axis=1) ** 2)))
                    sigma2_temp = (
                        float(np.mean(temp_vars_h)) if temp_vars_h else float(np.var(diff1))
                    )
                    denom = sigma2_cs + sigma2_temp
                    if denom > 1e-12:
                        return float(np.clip(sigma2_temp / denom, 0.05, 0.95))

    return 0.5


def reconcile_cross_temporal(
    predictions_df: pd.DataFrame,
    hier_spec: HierarchySpec,
    temp_spec: TemporalHierarchySpec | None = None,
    *,
    history_df: pd.DataFrame | None = None,
    oof_df: pd.DataFrame | None = None,
    cfg: RunConfig | None = None,
    freq: str | None = None,
    temporal_aggregations: Sequence[int] | None = None,
    method: str = "mint_shrink",
    middle_level: Sequence[str] | None = None,
    spatial_temporal_weight: float | Literal["auto"] | None = None,
    nonneg: bool = False,
    stamp_method: bool = False,
    return_aggregations: bool = False,
    date_col: str = "ds",
    ts_id_col: str = "ts_id",
    target_col: str = "y",
) -> pd.DataFrame | tuple[pd.DataFrame, dict[tuple[str, int], np.ndarray]]:
    """Simultaneous Cross-Sectional and Temporal (`cross_temporal_mint`) Reconciliation (pure).

    Projects base forecasts across both the cross-sectional hierarchy ``hier_spec`` (``S_cs``) and
    the temporal hierarchy ``temp_spec`` (``S_temp``) via the Di Fonzo & Girolimetto (2023)
    cross-temporal Minimum-Trace projection:

    1. Temporally reconciles every cross-sectional node ``i in hier_spec.node_ids`` across
       ``temp_spec.aggregations`` to obtain coherent temporal trajectories ``Y_hat_temp``.
    2. Cross-sectionally reconciles the base panel across ``hier_spec`` via ``G_cs`` and
       temporally reconciles the resulting cross-sectional trajectories.
    3. Combines the two orthogonal projections in bottom-leaf base-frequency space ``B_tilde``
       using ``spatial_temporal_weight`` (explicit float in ``[0, 1]`` or ``"auto"`` inverse
       residual variance learning) with alternating projection refinement, and maps through
       ``Y_tilde = S_cs @ B_tilde`` and ``Y_tilde^(k) = Y_tilde @ S_temp^(k).T``, guaranteeing
       ``< 1e-6`` discrepancy across every cross-sectional level and every temporal aggregation
       factor ``k`` simultaneously.
    """
    if predictions_df.empty:
        empty_map: dict[tuple[str, int], np.ndarray] = {}
        return (predictions_df.copy(), empty_map) if return_aggregations else predictions_df.copy()

    eff_weight: float | Literal["auto"] = (
        spatial_temporal_weight
        if spatial_temporal_weight is not None
        else (cfg.hierarchy.spatial_temporal_weight if cfg is not None else "auto")
    )
    if eff_weight != "auto":
        if isinstance(eff_weight, bool) or not isinstance(eff_weight, (int, float)):
            raise ConfigError("spatial_temporal_weight must be 'auto' or a float in [0.0, 1.0].")
        w_val = float(eff_weight)
        if not math.isfinite(w_val) or w_val < 0.0 or w_val > 1.0:
            raise ConfigError(f"spatial_temporal_weight must be in [0.0, 1.0], got {eff_weight!r}.")
        eff_weight = w_val

    dcol = (
        date_col
        if date_col in predictions_df.columns
        else ("forecast_date" if "forecast_date" in predictions_df.columns else "ds")
    )
    predictions_df = ensure_hierarchy_nodes_present(
        predictions_df,
        hier_spec,
        ts_id_col=ts_id_col,
        date_col=dcol,
        target_col="yhat",
    )
    if oof_df is not None and not oof_df.empty:
        oof_dcol = "forecast_date" if "forecast_date" in oof_df.columns else "ds"
        oof_df = ensure_hierarchy_nodes_present(
            oof_df,
            hier_spec,
            ts_id_col=ts_id_col,
            date_col=oof_dcol,
            target_col="yhat",
        )
    if history_df is not None and not history_df.empty:
        hist_dcol = "ds" if "ds" in history_df.columns else dcol
        history_df = ensure_hierarchy_nodes_present(
            history_df,
            hier_spec,
            ts_id_col=ts_id_col,
            date_col=hist_dcol,
            target_col=target_col,
        )
    eff_freq = freq or (cfg.data.freq if cfg is not None else "D")
    eff_aggs = temporal_aggregations
    if eff_aggs is None and cfg is not None:
        eff_aggs = cfg.hierarchy.temporal_aggregations

    cs_method_map = {
        "cross_temporal_mint": "mint_shrink",
        "struc": "wls_struct",
    }
    norm_method = normalize_temporal_method(method)
    cs_method: Any = cs_method_map.get(norm_method, norm_method)
    is_nonneg = bool(
        nonneg
        or norm_method == "mint_nonneg"
        or (cfg is not None and cfg.output.floor is not None and cfg.output.floor >= 0.0)
    )

    has_model = "model_type" in predictions_df.columns
    models = predictions_df["model_type"].drop_duplicates().tolist() if has_model else [None]

    all_reconciled_parts: list[pd.DataFrame] = []
    agg_by_node_k: dict[tuple[str, int], np.ndarray] = _SafeArrayDict()
    resolved_temp_spec = temp_spec
    last_alpha = 0.5 if eff_weight == "auto" else float(eff_weight)
    last_cs_first_disc = 0.0
    last_temp_first_disc = 0.0

    for model_name in models:
        m_preds = (
            predictions_df[predictions_df["model_type"] == model_name].copy()
            if model_name is not None
            else predictions_df.copy()
        )
        m_oof = (
            oof_df[oof_df["model_type"] == model_name].copy()
            if (
                oof_df is not None
                and not oof_df.empty
                and "model_type" in oof_df.columns
                and model_name is not None
            )
            else oof_df
        )

        dates = sorted(m_preds[dcol].unique())
        h = len(dates)
        if resolved_temp_spec is None or resolved_temp_spec.horizon != h:
            resolved_temp_spec = build_temporal_hierarchy(eff_freq, max(1, h), eff_aggs)
        tspec = resolved_temp_spec

        # Step 1: Temporal reconciliation of each cross-sectional node i in hier_spec.node_ids.
        temp_rec_res = reconcile_temporal_forecasts(
            m_preds,
            history_df=history_df,
            oof_df=m_oof,
            cfg=cfg,
            freq=eff_freq,
            horizon=h,
            temporal_aggregations=tspec.aggregations,
            method=norm_method,
            nonneg=is_nonneg,
            stamp_method=False,
            date_col=dcol,
            ts_id_col=ts_id_col,
            target_col=target_col,
        )
        if not (isinstance(temp_rec_res, pd.DataFrame)):
            raise TypeError("Expected isinstance(temp_rec_res, pd.DataFrame)")
        temp_rec_df = temp_rec_res
        temp_first_agg_map = temp_rec_df.attrs.get("aggregated_by_node_k")

        # Step 2: Cross-sectional reconciliation first, then temporal reconciliation.
        cs_first_df = reconcile_spatial_matrix_frame(
            m_preds,
            hier_spec,
            cs_method,
            history_df=history_df,
            oof_df=m_oof,
            middle_level=middle_level,
            date_col=dcol,
            ts_id_col=ts_id_col,
            target_col=target_col,
            stamp_method=False,
        )
        cs_then_temp_res = reconcile_temporal_forecasts(
            cs_first_df,
            history_df=history_df,
            oof_df=m_oof,
            cfg=cfg,
            freq=eff_freq,
            horizon=h,
            temporal_aggregations=tspec.aggregations,
            method=norm_method,
            nonneg=is_nonneg,
            stamp_method=False,
            date_col=dcol,
            ts_id_col=ts_id_col,
            target_col=target_col,
        )
        if not (isinstance(cs_then_temp_res, pd.DataFrame)):
            raise TypeError("Expected isinstance(cs_then_temp_res, pd.DataFrame)")
        cs_then_temp_df = cs_then_temp_res

        # Step 3: Cross-sectional reconciliation of the temporally reconciled node forecasts.
        temp_then_cs_df = reconcile_spatial_matrix_frame(
            temp_rec_df,
            hier_spec,
            cs_method,
            history_df=history_df,
            oof_df=m_oof,
            middle_level=middle_level,
            date_col=dcol,
            ts_id_col=ts_id_col,
            target_col=target_col,
            stamp_method=False,
        )

        # Record single-order discrepancies prior to joint blending & refinement.
        last_cs_first_disc = float(
            verify_coherence(
                cs_then_temp_df,
                hier_spec,
                date_col=dcol,
                ts_id_col=ts_id_col,
                atol=float("inf"),
            )
        )
        last_temp_first_disc = (
            float(
                verify_temporal_coherence(
                    temp_then_cs_df,
                    temp_first_agg_map,
                    spec=tspec,
                    raise_on_error=False,
                )
            )
            if temp_first_agg_map
            else 0.0
        )

        # Step 4: Blend the two cross-temporal projections on bottom leaves B_tilde(alpha).
        piv_a = (
            temp_then_cs_df.pivot_table(
                index=ts_id_col, columns=dcol, values="yhat", aggfunc="first"
            )
            .reindex(index=list(hier_spec.bottom_ids), columns=dates)
            .to_numpy(dtype=float)
        )
        piv_b = (
            cs_then_temp_df.pivot_table(
                index=ts_id_col, columns=dcol, values="yhat", aggfunc="first"
            )
            .reindex(index=list(hier_spec.bottom_ids), columns=dates)
            .to_numpy(dtype=float)
        )
        if eff_weight == "auto":
            alpha = _learn_spatial_temporal_alpha(
                hier_spec,
                tspec,
                oof_df=m_oof,
                history_df=history_df,
                piv_a=piv_a,
                piv_b=piv_b,
                ts_id_col=ts_id_col,
                date_col=dcol,
                target_col=target_col,
            )
        else:
            alpha = float(eff_weight)
        last_alpha = alpha

        b_tilde_h = alpha * piv_a + (1.0 - alpha) * piv_b
        if is_nonneg:
            b_tilde_h = np.maximum(0.0, b_tilde_h)

        # Compute padded bottom matrix and run alternating projection refinement across S_temp/S_cs.
        base_season = seasonal_period(eff_freq)
        b_tilde_padded = np.vstack(
            [
                pad_base_forecast(b_tilde_h[b_idx], tspec.padded_horizon, base_season)
                for b_idx in range(hier_spec.n_bottom)
            ]
        )
        # True Di Fonzo & Girolimetto alternating projection between cross-sectional
        # coherent subspace (P_cs = S_cs @ G_cs) and temporal coherent subspace
        # (P_temp = S_temp @ G_temp) over the full (n_nodes x n_temp_total) matrix.
        g_cs_mat = reconcile_matrix(
            hier_spec,
            cs_method,
            residuals_df=oof_df,
            history_df=history_df,
            ts_id_col=ts_id_col,
            date_col=date_col,
            target_col=target_col,
        )
        p_cs = hier_spec.summing_matrix @ g_cs_mat
        g_temp_struct = reconcile_temporal_matrix(tspec, "wls_struct", use_full_horizon=True)
        p_temp = tspec.full_summing_matrix @ g_temp_struct
        bot_row_indices = np.concatenate(
            [
                np.arange(
                    cyc * tspec.n_total_per_cycle + tspec.level_slices[1].start,
                    cyc * tspec.n_total_per_cycle + tspec.level_slices[1].stop,
                )
                for cyc in range(tspec.n_macro_periods)
            ]
        )
        # Assemble the incoherent base (n_nodes x n_temp_total) cross-temporal matrix combining
        # base node forecasts at k=1 with independent coarse temporal forecasts at k>1, then run
        # Di Fonzo & Girolimetto alternating projection between S_cs and S_temp (P0-60).
        base_piv = (
            m_preds.pivot_table(index=ts_id_col, columns=dcol, values="yhat", aggfunc="first")
            .reindex(index=list(hier_spec.node_ids), columns=dates)
            .to_numpy(dtype=float)
        )
        y_init_h = hier_spec.summing_matrix @ b_tilde_h
        y_base_h = np.where(np.isfinite(base_piv), base_piv, y_init_h)
        y_base_padded = np.vstack(
            [
                pad_base_forecast(y_base_h[n_idx], tspec.padded_horizon, base_season)
                for n_idx in range(hier_spec.n_nodes)
            ]
        )
        n_temp_full = int(tspec.full_summing_matrix.shape[0])
        y_full_ct = np.zeros((hier_spec.n_nodes, n_temp_full), dtype=float)
        for n_idx, nid in enumerate(hier_spec.node_ids):
            node_pad = y_base_padded[n_idx]
            for cyc in range(tspec.n_macro_periods):
                cyc_offset = cyc * tspec.n_total_per_cycle
                cyc_base = node_pad[cyc * tspec.m : (cyc + 1) * tspec.m]
                for k_agg in tspec.aggregations:
                    sl = tspec.level_slices[int(k_agg)]
                    n_bk = sl.stop - sl.start
                    if k_agg == 1:
                        vals_k = cyc_base
                    else:
                        coarse_all = (
                            temp_first_agg_map.get((nid, int(k_agg)))
                            if isinstance(temp_first_agg_map, Mapping)
                            else None
                        )
                        if coarse_all is not None and len(coarse_all) >= (cyc + 1) * n_bk:
                            vals_k = np.asarray(
                                coarse_all[cyc * n_bk : (cyc + 1) * n_bk], dtype=float
                            )
                        else:
                            vals_k = aggregate_temporal_history(cyc_base, int(k_agg))
                    y_full_ct[n_idx, cyc_offset + sl.start : cyc_offset + sl.stop] = vals_k

        # Blend the projected incoherent base matrix with the alpha-weighted sequential consensus
        # so explicit spatial_temporal_weight stays honored while coarse forecasts enter jointly.
        y_anchor = (hier_spec.summing_matrix @ b_tilde_padded) @ tspec.full_summing_matrix.T
        y_work = 0.5 * y_full_ct + 0.5 * y_anchor
        for _iter in range(15):
            y_cs_proj = p_cs @ y_work
            y_next = y_cs_proj @ p_temp.T
            if is_nonneg:
                y_next = np.maximum(0.0, y_next)
            if float(np.max(np.abs(y_next - y_work))) < 1e-9:
                y_work = y_next
                break
            y_work = y_next
        y_full_ct = y_work
        b_tilde_padded = y_full_ct[-hier_spec.n_bottom :, :][:, bot_row_indices]
        if is_nonneg:
            b_tilde_padded = np.maximum(0.0, b_tilde_padded)

        b_tilde_h = b_tilde_padded[:, :h].copy()
        if is_nonneg:
            b_tilde_h = np.maximum(0.0, b_tilde_h)
            b_tilde_padded[:, :h] = b_tilde_h

        # Full cross-sectional hierarchy matrix Y_tilde of shape (n_nodes, H) = S_cs @ B_tilde_H.
        y_tilde_h = hier_spec.summing_matrix @ b_tilde_h
        y_tilde_padded = hier_spec.summing_matrix @ b_tilde_padded

        for node_idx, nid in enumerate(hier_spec.node_ids):
            node_series_padded = y_tilde_padded[node_idx]
            node_series_h = y_tilde_h[node_idx]
            agg_by_node_k[(nid, 1)] = node_series_h.copy()
            for k in tspec.aggregations:
                if k == 1:
                    continue
                # Aggregate over the padded horizon so every bucket b has exact sum of k base steps.
                agg_by_node_k[(nid, int(k))] = aggregate_temporal_history(
                    node_series_padded, int(k)
                )

        # Rebuild coherent DataFrame aligned with temp_then_cs_df schema and interval widths.
        node_to_idx = {nid: i for i, nid in enumerate(hier_spec.node_ids)}
        date_to_idx = {dt: j for j, dt in enumerate(dates)}

        rec_model_df = temp_then_cs_df.copy()
        new_yhat = np.array(
            [
                y_tilde_h[node_to_idx[str(row_id)], date_to_idx[row_dt]]
                for row_id, row_dt in zip(rec_model_df[ts_id_col], rec_model_df[dcol], strict=True)
            ],
            dtype=float,
        )
        old_yhat = rec_model_df["yhat"].to_numpy(dtype=float)
        delta_yhat = new_yhat - old_yhat
        rec_model_df["yhat"] = new_yhat
        if "yhat_raw" in rec_model_df.columns and rec_model_df["yhat_raw"].notna().all():
            rec_model_df["yhat_raw"] = rec_model_df["yhat_raw"].to_numpy(dtype=float) + delta_yhat
        if "yhat_adjusted" in rec_model_df.columns and rec_model_df["yhat_adjusted"].notna().all():
            rec_model_df["yhat_adjusted"] = new_yhat

        if (
            "yhat_lower" in rec_model_df.columns
            and "yhat_upper" in rec_model_df.columns
            and rec_model_df["yhat_lower"].notna().all()
            and rec_model_df["yhat_upper"].notna().all()
        ):
            hw = np.maximum(
                0.0,
                0.5
                * (
                    rec_model_df["yhat_upper"].to_numpy(dtype=float)
                    - rec_model_df["yhat_lower"].to_numpy(dtype=float)
                ),
            )
            lo = new_yhat - hw
            hi = new_yhat + hw
            if is_nonneg:
                lo = np.maximum(0.0, lo)
                hi = np.maximum(new_yhat, hi)
            rec_model_df["yhat_lower"] = np.minimum(lo, new_yhat)
            rec_model_df["yhat_upper"] = np.maximum(hi, new_yhat)

        if stamp_method and model_name is not None:
            rec_model_df["model_type"] = f"{model_name}_{method}"

        rec_model_df.attrs.clear()
        all_reconciled_parts.append(rec_model_df)

    out_df = (
        pd.concat(all_reconciled_parts, ignore_index=True)
        if all_reconciled_parts
        else predictions_df.copy()
    )
    out_df.attrs["hierarchy_spec"] = hier_spec
    if resolved_temp_spec is not None:
        out_df.attrs["temporal_spec"] = resolved_temp_spec
    out_df.attrs["aggregated_by_node_k"] = agg_by_node_k

    final_cs_disc = (
        float(
            verify_coherence(
                out_df,
                hier_spec,
                date_col=dcol,
                ts_id_col=ts_id_col,
                atol=float("inf"),
            )
        )
        if not out_df.empty
        else 0.0
    )
    final_temp_disc = (
        float(
            verify_temporal_coherence(
                out_df,
                agg_by_node_k,
                spec=resolved_temp_spec,
                raise_on_error=False,
            )
        )
        if not out_df.empty
        else 0.0
    )
    out_df.attrs["cross_temporal_diagnostics"] = {
        "mode": "cross_temporal",
        "spatial_weight_alpha": float(last_alpha),
        "cs_first_discrepancy": float(last_cs_first_disc),
        "temp_first_discrepancy": float(last_temp_first_disc),
        "final_cs_discrepancy": final_cs_disc,
        "final_temp_discrepancy": final_temp_disc,
    }

    if return_aggregations:
        return out_df, agg_by_node_k
    return out_df


def verify_cross_temporal_coherence(
    reconciled_df: pd.DataFrame,
    hier_spec: HierarchySpec,
    aggregated_by_node_k: Mapping[tuple[str, int], np.ndarray]
    | TemporalHierarchySpec
    | None = None,
    temp_spec: TemporalHierarchySpec | None = None,
    *,
    cfg: RunConfig | None = None,
    date_col: str = "ds",
    ts_id_col: str = "ts_id",
    atol: float = 1e-6,
    raise_on_error: bool = True,
) -> float:
    """Verify simultaneous cross-sectional and temporal coherence across nodes and factors ``k``.

    Returns ``max(cross_sectional_discrepancy, temporal_discrepancy)`` and raises `DataError` if
    either axis exceeds ``atol``.
    """
    _ = cfg
    if reconciled_df.empty:
        return 0.0
    dcol = (
        date_col
        if date_col in reconciled_df.columns
        else ("forecast_date" if "forecast_date" in reconciled_df.columns else "ds")
    )
    if raise_on_error:
        cs_err = verify_coherence(
            reconciled_df,
            hier_spec,
            date_col=dcol,
            ts_id_col=ts_id_col,
            atol=atol,
        )
    else:
        try:
            cs_err = verify_coherence(
                reconciled_df,
                hier_spec,
                date_col=dcol,
                ts_id_col=ts_id_col,
                atol=float("inf"),
            )
        except DataError:
            cs_err = float("inf")

    if isinstance(aggregated_by_node_k, TemporalHierarchySpec) and temp_spec is None:
        temp_spec = aggregated_by_node_k
        node_k_map = reconciled_df.attrs.get("aggregated_by_node_k")
    else:
        node_k_map = aggregated_by_node_k or reconciled_df.attrs.get("aggregated_by_node_k")

    temp_err = 0.0
    if node_k_map or reconciled_df.attrs.get("aggregated_by_path_node_k"):
        temp_err = verify_temporal_coherence(
            reconciled_df,
            node_k_map,
            spec=temp_spec,
            atol=atol,
            raise_on_error=raise_on_error,
        )
    return max(cs_err, temp_err)


learn_spatial_temporal_alpha = _learn_spatial_temporal_alpha
