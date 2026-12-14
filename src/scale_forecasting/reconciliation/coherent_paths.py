"""Jointly coherent Monte Carlo path sampling across spatial and temporal hierarchies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import ConfigError
from ..seasonality import seasonal_period
from .cross_temporal import (
    reconcile_cross_temporal,
)
from .cross_temporal import (
    reconcile_spatial_matrix_frame as reconcile_forecasts,
)
from .hierarchy import HierarchySpec, build_hierarchy, ensure_hierarchy_nodes_present
from .shrinkage import regularize_spd, schafer_strimmer_shrinkage
from .temporal import (
    SafeArrayDict,
    TemporalHierarchySpec,
    aggregate_temporal_history,
    build_temporal_hierarchy,
    pad_base_forecast,
    reconcile_temporal_forecasts,
)

if TYPE_CHECKING:
    from ..config_schema import RunConfig

_SafeArrayDict = SafeArrayDict
_Z_80: float = 1.2815515655446004


def sample_coherent_paths(
    predictions_df: pd.DataFrame,
    spec: HierarchySpec | None = None,
    *,
    hier_spec: HierarchySpec | None = None,
    history_df: pd.DataFrame | None = None,
    oof_df: pd.DataFrame | None = None,
    cfg: RunConfig | None = None,
    n_paths: int = 200,
    seed: int = 42,
    method: str = "mint_shrink",
    nonneg: bool = False,
    temporal_aggregations: Sequence[int] | None = None,
    aggregations: Sequence[int] | None = None,
    freq: str | None = None,
    date_col: str = "forecast_date",
    ts_id_col: str = "ts_id",
    target_col: str = "y",
) -> pd.DataFrame:
    """Draw ``n_paths`` joint Gaussian/residual sample paths projected onto the coherent subspace.

    Returns a tidy DataFrame with columns ``["path_id", "ts_id", "forecast_date", "yhat_sample"]``
    (plus ``"model_type"`` when present in ``predictions_df``, and ``"ds"`` when ``"ds"`` was in
    ``predictions_df``) where every simulated ``path_id`` satisfies exact cross-sectional and
    temporal additive coherence (``< 1e-6``).
    """
    if isinstance(n_paths, bool) or not isinstance(n_paths, int) or n_paths < 1:
        raise ConfigError(f"n_paths must be a positive integer >= 1, got {n_paths!r}")

    if predictions_df is None or predictions_df.empty:
        return pd.DataFrame(columns=["path_id", ts_id_col, "forecast_date", "yhat_sample"])

    eff_spec = spec if spec is not None else hier_spec
    if eff_spec is None:
        eff_spec = predictions_df.attrs.get("hierarchy_spec")
    if (
        eff_spec is None
        and cfg is not None
        and cfg.hierarchy.enabled
        and (cfg.hierarchy.levels or getattr(cfg.hierarchy, "similarity_hierarchy", False))
        and history_df is not None
        and not history_df.empty
    ):
        needed_cols = {c for lvl in cfg.hierarchy.levels for c in lvl} - {"similarity_cluster_id"}
        if needed_cols.issubset(history_df.columns):
            _, eff_spec = build_hierarchy(history_df, cfg)

    had_ds = "ds" in predictions_df.columns
    has_model_in_input = "model_type" in predictions_df.columns
    dcol = date_col
    if dcol not in predictions_df.columns:
        for cand in ("forecast_date", "ds", "date"):
            if cand in predictions_df.columns:
                dcol = cand
                break
    if eff_spec is not None:
        predictions_df = ensure_hierarchy_nodes_present(
            predictions_df,
            eff_spec,
            ts_id_col=ts_id_col,
            date_col=dcol,
            target_col="yhat",
        )

    eff_aggs = temporal_aggregations if temporal_aggregations is not None else aggregations
    if eff_aggs is None and cfg is not None:
        eff_aggs = cfg.hierarchy.temporal_aggregations
    eff_freq = freq or (cfg.data.freq if cfg is not None else "D")
    is_nonneg = bool(
        nonneg
        or method == "mint_nonneg"
        or (cfg is not None and cfg.output.floor is not None and cfg.output.floor >= 0.0)
    )

    # Step 1: Reconcile point forecasts so the mean trajectory is coherent.
    use_temporal = bool(
        eff_aggs is not None
        or method == "cross_temporal_mint"
        or (cfg is not None and (cfg.hierarchy.reconcile_temporal or cfg.hierarchy.cross_temporal))
        or eff_spec is None
    )
    if eff_spec is not None and use_temporal:
        base_rec_res = reconcile_cross_temporal(
            predictions_df,
            eff_spec,
            history_df=history_df,
            oof_df=oof_df,
            cfg=cfg,
            freq=eff_freq,
            temporal_aggregations=eff_aggs,
            method=method,
            nonneg=is_nonneg,
            stamp_method=False,
            return_aggregations=False,
            date_col=dcol,
            ts_id_col=ts_id_col,
            target_col=target_col,
        )
        if not (isinstance(base_rec_res, pd.DataFrame)):
            raise TypeError("Expected isinstance(base_rec_res, pd.DataFrame)")
        base_rec_df = base_rec_res
    elif eff_spec is not None:
        cs_m: Any = "mint_shrink" if method == "cross_temporal_mint" else method
        base_rec_df = reconcile_forecasts(
            predictions_df,
            eff_spec,
            cs_m,
            cfg=cfg,
            history_df=history_df,
            oof_df=oof_df,
            date_col=dcol,
            ts_id_col=ts_id_col,
            target_col=target_col,
            stamp_method=False,
        )
    else:
        t_m = "mint_shrink" if method == "cross_temporal_mint" else method
        t_res = reconcile_temporal_forecasts(
            predictions_df,
            history_df=history_df,
            oof_df=oof_df,
            cfg=cfg,
            freq=eff_freq,
            temporal_aggregations=eff_aggs,
            method=t_m,
            nonneg=is_nonneg,
            stamp_method=False,
            return_aggregations=False,
            date_col=dcol,
            ts_id_col=ts_id_col,
            target_col=target_col,
        )
        if not (isinstance(t_res, pd.DataFrame)):
            raise TypeError("Expected isinstance(t_res, pd.DataFrame)")
        base_rec_df = t_res

    models = (
        base_rec_df["model_type"].drop_duplicates().tolist()
        if has_model_in_input and "model_type" in base_rec_df.columns
        else [None]
    )
    rng = np.random.default_rng(seed)

    path_frames: list[pd.DataFrame] = []
    agg_by_path_node_k: dict[tuple[int, str, int], np.ndarray] = _SafeArrayDict()
    agg_by_node_k_p0: dict[tuple[str, int], np.ndarray] = _SafeArrayDict()
    resolved_tspec: TemporalHierarchySpec | None = None

    for m_name in models:
        m_df = (
            base_rec_df[base_rec_df["model_type"] == m_name].copy()
            if m_name is not None
            else base_rec_df.copy()
        )
        dates = sorted(m_df[dcol].unique())
        h = len(dates)
        if h == 0:
            continue

        resolved_tspec = build_temporal_hierarchy(eff_freq, max(1, h), eff_aggs)
        bottom_ids = (
            list(eff_spec.bottom_ids)
            if eff_spec is not None
            else (
                sorted(m_df[ts_id_col].astype(str).unique().tolist())
                if ts_id_col in m_df.columns
                else ["series_0"]
            )
        )
        node_ids = list(eff_spec.node_ids) if eff_spec is not None else bottom_ids
        n_b = len(bottom_ids)

        if ts_id_col not in m_df.columns:
            m_df = m_df.assign(**{ts_id_col: bottom_ids[0]})

        piv_b = (
            m_df.pivot_table(index=ts_id_col, columns=dcol, values="yhat", aggfunc="first")
            .reindex(index=bottom_ids, columns=dates)
            .ffill(axis=1)
            .bfill(axis=1)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )

        # Estimate bottom-series innovation covariance W_b of shape (n_b, n_b).
        w_b: np.ndarray | None = None
        if oof_df is not None and not oof_df.empty and {"y_true", "yhat"}.issubset(oof_df.columns):
            m_oof = (
                oof_df[oof_df["model_type"] == m_name]
                if ("model_type" in oof_df.columns and m_name is not None)
                else oof_df
            )
            oof_dcol = (
                "ds"
                if "ds" in m_oof.columns
                else ("forecast_date" if "forecast_date" in m_oof.columns else dcol)
            )
            if ts_id_col in m_oof.columns and oof_dcol in m_oof.columns:
                tmp_oof = m_oof.copy()
                tmp_oof["_res"] = tmp_oof["y_true"].to_numpy(dtype=float) - tmp_oof[
                    "yhat"
                ].to_numpy(dtype=float)
                res_mat = (
                    tmp_oof.pivot_table(
                        index=oof_dcol, columns=ts_id_col, values="_res", aggfunc="mean"
                    )
                    .reindex(columns=bottom_ids)
                    .dropna(how="all")
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
                if res_mat.shape[0] >= 2 and float(np.max(np.abs(res_mat))) > 1e-12:
                    w_b, _ = schafer_strimmer_shrinkage(res_mat)

        if w_b is None:
            if "yhat_lower" in m_df.columns and "yhat_upper" in m_df.columns:
                piv_lo = (
                    m_df.pivot_table(
                        index=ts_id_col, columns=dcol, values="yhat_lower", aggfunc="first"
                    )
                    .reindex(index=bottom_ids, columns=dates)
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
                piv_hi = (
                    m_df.pivot_table(
                        index=ts_id_col, columns=dcol, values="yhat_upper", aggfunc="first"
                    )
                    .reindex(index=bottom_ids, columns=dates)
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
                sigma_vec = np.maximum(np.mean(0.5 * np.abs(piv_hi - piv_lo) / _Z_80, axis=1), 1e-3)
                w_b = np.diag(sigma_vec**2)
            elif (
                history_df is not None
                and not history_df.empty
                and ts_id_col in history_df.columns
                and target_col in history_df.columns
            ):
                h_dcol = (
                    dcol
                    if dcol in history_df.columns
                    else ("ds" if "ds" in history_df.columns else "forecast_date")
                )
                h_piv = (
                    history_df.pivot_table(
                        index=ts_id_col, columns=h_dcol, values=target_col, aggfunc="mean"
                    )
                    .reindex(index=bottom_ids)
                    .ffill(axis=1)
                    .bfill(axis=1)
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
                if h_piv.shape[1] >= 2:
                    sigma_vec = np.maximum(np.std(np.diff(h_piv, axis=1), axis=1), 1e-3)
                else:
                    sigma_vec = np.maximum(0.05 * np.mean(np.abs(piv_b), axis=1), 1e-2)
                w_b = np.diag(sigma_vec**2)
            else:
                sigma_vec = np.maximum(0.05 * np.mean(np.abs(piv_b), axis=1), 1e-2)
                w_b = np.diag(sigma_vec**2)

        # Cholesky factor of W_b for fast vectorized sampling across (n_paths, n_b, h).
        try:
            w_spd = regularize_spd(w_b, rel_floor=1e-8)
            chol_l = np.linalg.cholesky(w_spd)
        except np.linalg.LinAlgError:
            eigvals, eigvecs = np.linalg.eigh(0.5 * (w_b + w_b.T))
            chol_l = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 1e-8)))
        z_std = rng.standard_normal(size=(n_paths, n_b, h))
        step_scale = np.sqrt(1.0 + 0.05 * np.arange(h, dtype=float))[None, None, :]
        noise = np.einsum("ij,njt->nit", chol_l, z_std) * step_scale
        b_draws = piv_b[None, :, :] + noise
        if is_nonneg:
            b_draws = np.maximum(0.0, b_draws)

        # Project onto S_cs across all hierarchy nodes.
        if eff_spec is not None:
            y_draws = np.einsum("ij,njt->nit", eff_spec.summing_matrix, b_draws)
        else:
            y_draws = b_draws

        # Compute coherent temporal bucket sums for every path and node.
        base_season = seasonal_period(eff_freq)
        for p_idx in range(n_paths):
            for n_idx, nid in enumerate(node_ids):
                series_h = y_draws[p_idx, n_idx]
                padded_s = pad_base_forecast(series_h, resolved_tspec.padded_horizon, base_season)
                agg_by_path_node_k[(p_idx, nid, 1)] = series_h.copy()
                if p_idx == 0:
                    agg_by_node_k_p0[(nid, 1)] = series_h.copy()
                for k in resolved_tspec.aggregations:
                    if int(k) == 1:
                        continue
                    k_int = int(k)
                    agg_arr = aggregate_temporal_history(padded_s, k_int)
                    agg_by_path_node_k[(p_idx, nid, k_int)] = agg_arr
                    if p_idx == 0:
                        agg_by_node_k_p0[(nid, k_int)] = agg_arr

        # Vectorized tidy DataFrame construction of length n_paths * n_nodes * h.
        n_nodes = len(node_ids)
        path_col = np.repeat(np.arange(n_paths, dtype=int), n_nodes * h)
        ts_col = np.tile(np.repeat(np.asarray(node_ids, dtype=object), h), n_paths)
        dt_col = np.tile(np.asarray(dates), n_paths * n_nodes)
        val_col = y_draws.reshape(-1)

        data_dict: dict[str, Any] = {
            "path_id": path_col,
            ts_id_col: ts_col,
        }
        if m_name is not None:
            data_dict["model_type"] = m_name
        data_dict["forecast_date"] = dt_col
        if had_ds:
            data_dict["ds"] = dt_col
        data_dict["yhat_sample"] = val_col
        path_frames.append(pd.DataFrame(data_dict))

    out_df = (
        pd.concat(path_frames, ignore_index=True)
        if path_frames
        else pd.DataFrame(columns=["path_id", ts_id_col, "forecast_date", "yhat_sample"])
    )
    if eff_spec is not None:
        out_df.attrs["hierarchy_spec"] = eff_spec
    if resolved_tspec is not None:
        out_df.attrs["temporal_spec"] = resolved_tspec
    out_df.attrs["aggregated_by_node_k"] = agg_by_node_k_p0
    out_df.attrs["aggregated_by_path_node_k"] = agg_by_path_node_k
    return out_df
