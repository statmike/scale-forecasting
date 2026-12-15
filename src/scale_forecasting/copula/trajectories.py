"""Joint multi-series coherent trajectory sampling."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

from ..config import RunConfig
from ..errors import ConfigError, get_logger
from ..reconciliation import (
    HierarchySpec,
    build_hierarchy,
    reconcile_matrix,
)
from ..seasonality import seasonal_period
from ..simplex import detect_simplex_sum, enforce_simplex_closure
from ..temporal_reconciliation import (
    TemporalHierarchySpec,
    aggregate_temporal_history,
    build_temporal_hierarchy,
    reconcile_temporal_matrix,
)
from .contracts import VALID_COPULA_TYPES, CopulaType
from .correlation import (
    DEFAULT_LOW_RANK_FACTORS,
    DEFAULT_MAX_DENSE_SERIES,
    estimate_low_rank_cross_series_factors,
    shrink_correlation_toward_similarity,
)
from .correlation import (
    estimate_cross_series_correlation as _estimate_cross_series_correlation,
)
from .correlation import (
    estimate_horizon_correlation as _estimate_horizon_correlation,
)
from .correlation import (
    extract_residual_series as _extract_residual_series,
)
from .correlation import (
    nearest_correlation_matrix as _nearest_correlation_matrix,
)
from .correlation import (
    resolve_similarity_shrinkage_weight as _resolve_similarity_shrinkage_weight,
)
from .correlation import (
    select_copula_type as _select_copula_type,
)
from .sampling import (
    invert_marginal_quantiles_for_series as _invert_marginal_quantiles_for_series,
)
from .sampling import (
    sample_copula_uniforms as _sample_copula_uniforms,
)
from .sampling import (
    sample_copula_uniforms_low_rank as _sample_copula_uniforms_low_rank,
)

_log = get_logger(__name__)


def sample_trajectories(
    predictions_df: pd.DataFrame,
    oof_df: pd.DataFrame | None = None,
    *,
    history_df: pd.DataFrame | None = None,
    cfg: RunConfig | None = None,
    hier_spec: HierarchySpec | None = None,
    spec: HierarchySpec | None = None,
    temp_spec: TemporalHierarchySpec | None = None,
    n_paths: int = 500,
    copula_type: CopulaType | str = "auto",
    copula: str | None = None,
    df_t: float = 4.0,
    df: float | None = None,
    cross_series: bool = False,
    reconcile: bool = True,
    simplex_sum: float | None = None,
    floor: float | None = None,
    cap: float | None = None,
    discrete_pit: bool | None = None,
    similarity_shrinkage: bool = True,
    similarity_weight: float | Literal["auto"] = "auto",
    similarity_matrix: pd.DataFrame | np.ndarray | None = None,
    similarity_method: str = "hybrid",
    max_dense_series: int = DEFAULT_MAX_DENSE_SERIES,
    max_low_rank_factors: int = DEFAULT_LOW_RANK_FACTORS,
    seed: int = 42,
    random_seed: int | None = None,
    ts_id_col: str = "ts_id",
    date_col: str = "forecast_date",
    target_col: str = "y",
) -> pd.DataFrame:
    """Sample ``n_paths`` coherent multi-horizon and cross-series forecast trajectories (pure).

    Args:
        predictions_df: Horizon forecast DataFrame containing ``ts_id``, ``ds`` or
            ``forecast_date``, ``yhat``, and optional ``yhat_lower``, ``yhat_upper``, ``quantiles``.
        oof_df: Optional out-of-fold backtest DataFrame with ``y_true`` and ``yhat`` used to
            estimate empirical error autocorrelation and cross-series covariance.
        history_df: Optional historical training DataFrame used when ``oof_df`` is absent or to
            build hierarchy specs and trajectory similarity priors.
        cfg: Optional `RunConfig` supplying ``output.floor``, ``output.cap``,
            ``features.simplex_sum``, and ``hierarchy`` settings.
        hier_spec: Optional compiled `HierarchySpec` for cross-sectional or cross-temporal
            reconciliation of every sampled path.
        spec: Alias for ``hier_spec``.
        temp_spec: Optional compiled `TemporalHierarchySpec` for `THieF` temporal or cross-temporal
            reconciliation of every sampled path.
        n_paths: Number of joint Monte Carlo trajectories to generate (``>= 1``).
        copula_type: Copula family in
            ``("auto", "gaussian", "student_t", "iman_conover", "empirical")``.
        copula: Alias for ``copula_type``.
        df_t: Degrees of freedom $\\nu > 2$ for the multivariate Student-$t$ copula.
        df: Alias for ``df_t``.
        cross_series: When ``True``, couples trajectories across all series via a Kronecker
            $(N \\times H)$ correlation structure in addition to across horizon steps.
        reconcile: When ``True``, projects every sampled path onto active cross-sectional,
            temporal, or cross-temporal hierarchy constraints (``< 1e-6`` discrepancy).
        simplex_sum: Optional compositional sum $S > 0$; when provided (or active on ``cfg``),
            closes every sampled path across series to sum to $S$ at each timestamp.
        floor: Optional hard lower bound applied to every sampled path.
        cap: Optional hard upper bound applied to every sampled path.
        discrete_pit: Optional override enabling randomized PIT for discrete count residuals.
        similarity_shrinkage: When ``True`` (default), regularizes the cross-series correlation
            matrix toward the pairwise trajectory similarity matrix when OOF samples are scarce or
            high-dimensional.
        similarity_weight: Shrinkage weight $\\lambda_{\\text{sim}} \\in [0, 1]$ or ``"auto"``.
        similarity_matrix: Optional precomputed $(N, N)$ pairwise trajectory similarity matrix.
        similarity_method: Similarity kernel method used when computing the similarity prior on
            the fly (default ``"hybrid"``).
        seed: Deterministic random seed.
        random_seed: Alias for ``seed``.
        ts_id_col: Series identifier column name.
        date_col: Forecast timestamp column name.
        target_col: Historical target column name.

    Returns:
        Tidy DataFrame with columns ``["path_id", "ts_id", "model_type", "forecast_date",
        "ds", "horizon_step", "yhat_sample", "yhat"]``
        (plus ``"yhat_point"`` holding the base point forecast) and `.attrs` metadata for
        downstream coherence verification and tail-risk computation.
    """
    _ = discrete_pit
    if isinstance(n_paths, bool) or not isinstance(n_paths, int) or n_paths < 1:
        raise ConfigError(f"n_paths must be a positive integer >= 1, got {n_paths!r}")

    eff_copula_req = str(copula if copula is not None else copula_type).strip().lower()
    if eff_copula_req not in VALID_COPULA_TYPES:
        raise ConfigError(
            f"Unknown copula_type {eff_copula_req!r}; expected one of {sorted(VALID_COPULA_TYPES)}"
        )
    eff_df_t = float(df if df is not None else df_t)
    if eff_df_t <= 2.0:
        raise ConfigError(f"Student-t degrees of freedom df_t must be > 2.0, got {eff_df_t}")
    _ = _resolve_similarity_shrinkage_weight(2, 0, similarity_weight)

    if predictions_df is None or predictions_df.empty:
        return pd.DataFrame(
            columns=[
                "path_id",
                ts_id_col,
                "model_type",
                "forecast_date",
                "ds",
                "horizon_step",
                "yhat_sample",
                "yhat",
            ]
        )

    eff_seed = int(random_seed if random_seed is not None else seed)
    rng = np.random.default_rng(eff_seed)

    eff_floor = floor if floor is not None else (cfg.output.floor if cfg is not None else None)
    eff_cap = cap if cap is not None else (cfg.output.cap if cfg is not None else None)
    if eff_floor is not None and eff_cap is not None and float(eff_floor) > float(eff_cap):
        raise ConfigError(f"floor ({eff_floor}) cannot exceed cap ({eff_cap})")

    eff_simplex_sum = simplex_sum
    if eff_simplex_sum is None and cfg is not None:
        if cfg.features.simplex_sum is not None:
            eff_simplex_sum = float(cfg.features.simplex_sum)
        elif cfg.features.transform in ("clr", "ilr"):
            eff_simplex_sum = detect_simplex_sum(predictions_df["yhat"].to_numpy(dtype=float))

    eff_hier_spec = hier_spec if hier_spec is not None else spec
    if eff_hier_spec is None:
        eff_hier_spec = predictions_df.attrs.get("hierarchy_spec")
    if (
        eff_hier_spec is None
        and cfg is not None
        and cfg.hierarchy.enabled
        and (cfg.hierarchy.levels or getattr(cfg.hierarchy, "similarity_hierarchy", False))
        and history_df is not None
        and not history_df.empty
    ):
        needed_cols = {c for lvl in cfg.hierarchy.levels for c in lvl} - {"similarity_cluster_id"}
        if needed_cols.issubset(history_df.columns):
            _, eff_hier_spec = build_hierarchy(history_df, cfg)

    eff_temp_spec = temp_spec
    if eff_temp_spec is None:
        eff_temp_spec = predictions_df.attrs.get("temporal_spec")

    dcol = date_col
    if dcol not in predictions_df.columns:
        for cand in ("forecast_date", "ds", "date"):
            if cand in predictions_df.columns:
                dcol = cand
                break

    work_df = predictions_df.copy()
    if ts_id_col not in work_df.columns:
        work_df[ts_id_col] = "series_0"
    if "model_type" not in work_df.columns:
        work_df["model_type"] = "forecaster"

    eff_freq = cfg.data.freq if cfg is not None else "D"
    base_season = seasonal_period(eff_freq)

    # Resolve overall copula family if "auto" was requested.
    all_res = _extract_residual_series(oof_df, history_df, ts_id_col=ts_id_col)
    selected_copula, auto_df_t = _select_copula_type(eff_copula_req, all_res)
    if eff_copula_req == "auto" and df is None and df_t == 4.0:
        eff_df_t = auto_df_t

    use_temporal_reconcile = bool(
        reconcile
        and (
            eff_temp_spec is not None
            or (
                cfg is not None
                and (
                    cfg.hierarchy.reconcile_temporal
                    or cfg.hierarchy.cross_temporal
                    or cfg.hierarchy.temporal_aggregations is not None
                )
            )
        )
    )
    use_cs_reconcile = bool(reconcile and eff_hier_spec is not None)

    models = work_df["model_type"].astype(str).drop_duplicates().tolist()
    path_frames: list[pd.DataFrame] = []
    agg_by_path_node_k: dict[tuple[int, str, int], np.ndarray] = {}
    agg_by_node_k_p0: dict[tuple[str, int], np.ndarray] = {}
    resolved_tspec: TemporalHierarchySpec | None = eff_temp_spec
    last_sim_shrinkage_weight: float = 0.0
    last_corr_n: np.ndarray | None = None
    last_cross_series_mode: str = "independent"

    for m_name in models:
        m_df = work_df[work_df["model_type"].astype(str) == m_name].copy()
        dates = sorted(m_df[dcol].drop_duplicates().tolist())
        h = len(dates)
        if h == 0:
            continue

        if eff_hier_spec is not None:
            present_ids = set(m_df[ts_id_col].astype(str).unique())
            if set(eff_hier_spec.node_ids).issubset(present_ids):
                series_ids = list(eff_hier_spec.node_ids)
            else:
                series_ids = [
                    tid for tid in eff_hier_spec.bottom_ids if tid in present_ids
                ] or sorted(present_ids)
        else:
            series_ids = m_df[ts_id_col].astype(str).drop_duplicates().tolist()

        n_series = len(series_ids)
        # Pre-group OOF and history once to avoid O(N^2) DataFrame scans on large panels.
        oof_for_model = oof_df
        if (
            oof_for_model is not None
            and not oof_for_model.empty
            and "model_type" in oof_for_model.columns
        ):
            m_oof = oof_for_model[oof_for_model["model_type"].astype(str) == m_name]
            if not m_oof.empty:
                oof_for_model = m_oof
        oof_groups: dict[str, pd.DataFrame] = (
            {str(k): g for k, g in oof_for_model.groupby(ts_id_col, sort=False)}
            if (
                oof_for_model is not None
                and not oof_for_model.empty
                and ts_id_col in oof_for_model.columns
            )
            else {}
        )
        hist_groups: dict[str, pd.DataFrame] = (
            {str(k): g for k, g in history_df.groupby(ts_id_col, sort=False)}
            if (history_df is not None and not history_df.empty and ts_id_col in history_df.columns)
            else {}
        )
        pred_groups: dict[str, pd.DataFrame] = {
            str(k): g for k, g in m_df.groupby(ts_id_col, sort=False)
        }

        # Estimate horizon correlation matrices per series and average for cross-series sampling.
        corr_h_by_series: dict[str, np.ndarray] = {}
        res_by_series: dict[str, np.ndarray] = {}
        for tid in series_ids:
            o_sub_tid = oof_groups.get(tid)
            h_sub_tid = hist_groups.get(tid)
            res_by_series[tid] = _extract_residual_series(
                o_sub_tid,
                h_sub_tid,
                ts_id=tid,
                model_type=m_name,
                ts_id_col=ts_id_col,
            )
            corr_h_by_series[tid] = _estimate_horizon_correlation(
                h,
                oof_df=o_sub_tid,
                history_df=h_sub_tid,
                ts_id=tid,
                model_type=m_name,
                ts_id_col=ts_id_col,
                rng=rng,
            )

        if (cross_series or use_cs_reconcile or eff_simplex_sum is not None) and n_series > 1:
            mean_corr_h = _nearest_correlation_matrix(
                np.mean([corr_h_by_series[tid] for tid in series_ids], axis=0)
            )
            if n_series > max_dense_series:
                _log.warning(
                    "sample_trajectories: n_series=%d exceeds max_dense_series=%d; "
                    "falling back to O(T*N*K) low-rank factor copula (K<=%d).",
                    n_series,
                    max_dense_series,
                    max_low_rank_factors,
                )
                loadings, idio_std = estimate_low_rank_cross_series_factors(
                    series_ids,
                    oof_df=oof_for_model,
                    history_df=history_df,
                    model_type=m_name,
                    ts_id_col=ts_id_col,
                    max_factors=max_low_rank_factors,
                )
                last_cross_series_mode = "low_rank_factor"
                u_all = _sample_copula_uniforms_low_rank(
                    mean_corr_h,
                    n_paths,
                    selected_copula,
                    loadings=loadings,
                    idio_std=idio_std,
                    df_t=eff_df_t,
                    rng=rng,
                )
            else:
                corr_n = _estimate_cross_series_correlation(
                    series_ids,
                    oof_df=oof_for_model,
                    history_df=history_df,
                    model_type=m_name,
                    ts_id_col=ts_id_col,
                    max_dense_series=max_dense_series,
                )
                if similarity_shrinkage:
                    n_oof_dates = 0
                    if (
                        oof_for_model is not None
                        and not oof_for_model.empty
                        and ts_id_col in oof_for_model.columns
                    ):
                        oof_sub = oof_for_model[
                            oof_for_model[ts_id_col].astype(str).isin(series_ids)
                        ]
                        oof_dcol = (
                            "forecast_date"
                            if "forecast_date" in oof_sub.columns
                            else ("ds" if "ds" in oof_sub.columns else None)
                        )
                        if oof_dcol is not None and not oof_sub.empty:
                            n_oof_dates = int(oof_sub[oof_dcol].nunique())

                    sim_prior: pd.DataFrame | np.ndarray | None = similarity_matrix
                    if sim_prior is None:
                        sim_prior = predictions_df.attrs.get("similarity_matrix")
                    if sim_prior is None:
                        from ..similarity import compute_similarity_matrix

                        if (
                            history_df is not None
                            and not history_df.empty
                            and ts_id_col in history_df.columns
                        ):
                            h_dcol = (
                                "ds"
                                if "ds" in history_df.columns
                                else (
                                    "forecast_date"
                                    if "forecast_date" in history_df.columns
                                    else dcol
                                )
                            )
                            h_ycol = (
                                target_col
                                if target_col in history_df.columns
                                else ("y" if "y" in history_df.columns else "y_true")
                            )
                            h_sub = history_df[history_df[ts_id_col].astype(str).isin(series_ids)]
                            if (
                                not h_sub.empty
                                and h_dcol in h_sub.columns
                                and h_ycol in h_sub.columns
                            ):
                                sim_prior = compute_similarity_matrix(
                                    h_sub,
                                    method=similarity_method,
                                    ts_id_col=ts_id_col,
                                    date_col=h_dcol,
                                    target_col=h_ycol,
                                ).matrix_df
                        elif (
                            oof_for_model is not None
                            and not oof_for_model.empty
                            and ts_id_col in oof_for_model.columns
                            and "y_true" in oof_for_model.columns
                        ):
                            o_dcol = (
                                "forecast_date"
                                if "forecast_date" in oof_for_model.columns
                                else "ds"
                            )
                            o_sub = oof_for_model[
                                oof_for_model[ts_id_col].astype(str).isin(series_ids)
                            ]
                            if not o_sub.empty and o_dcol in o_sub.columns:
                                sim_prior = compute_similarity_matrix(
                                    o_sub,
                                    method=similarity_method,
                                    ts_id_col=ts_id_col,
                                    date_col=o_dcol,
                                    target_col="y_true",
                                ).matrix_df
                        elif h >= 3 and "yhat" in m_df.columns:
                            sim_prior = compute_similarity_matrix(
                                m_df,
                                method=similarity_method,
                                ts_id_col=ts_id_col,
                                date_col=dcol,
                                target_col="yhat",
                            ).matrix_df

                    if sim_prior is not None:
                        last_sim_shrinkage_weight = _resolve_similarity_shrinkage_weight(
                            n_series,
                            n_oof_dates,
                            similarity_weight,
                        )
                        corr_n = shrink_correlation_toward_similarity(
                            corr_n,
                            sim_prior,
                            n_samples=n_oof_dates,
                            weight=similarity_weight,
                            series_ids=series_ids,
                        )
                last_corr_n = corr_n
                last_cross_series_mode = "dense"
                u_all = _sample_copula_uniforms(
                    mean_corr_h,
                    n_paths,
                    selected_copula,
                    df_t=eff_df_t,
                    corr_n=corr_n,
                    rng=rng,
                )
        else:
            u_all = np.empty((n_paths, n_series, h), dtype=float)
            for idx_s, tid in enumerate(series_ids):
                u_s = _sample_copula_uniforms(
                    corr_h_by_series[tid],
                    n_paths,
                    selected_copula,
                    df_t=eff_df_t,
                    corr_n=None,
                    rng=rng,
                )
                u_all[:, idx_s, :] = u_s[:, 0, :]

        # Map uniform draws through each series' marginal quantile function -> y_draws.
        y_draws = np.empty((n_paths, n_series, h), dtype=float)
        point_mat = np.empty((n_series, h), dtype=float)
        for idx_s, tid in enumerate(series_ids):
            sub_raw = pred_groups.get(tid)
            sub_s = (
                sub_raw.sort_values(dcol, kind="mergesort").reset_index(drop=True)
                if sub_raw is not None
                else pd.DataFrame({dcol: dates, "yhat": np.zeros(h, dtype=float)})
            )
            if len(sub_s) < h:
                sub_s = (
                    sub_s.set_index(dcol).reindex(dates).ffill().bfill().fillna(0.0).reset_index()
                )
            point_mat[idx_s, :] = sub_s["yhat"].to_numpy(dtype=float)[:h]
            y_draws[:, idx_s, :] = _invert_marginal_quantiles_for_series(
                u_all[:, idx_s, :],
                sub_s,
                copula_type=selected_copula,
                df_t=eff_df_t,
                residuals=res_by_series[tid],
            )

        # Apply floor / cap prior to compositional or hierarchical projection.
        if eff_floor is not None:
            y_draws = np.maximum(float(eff_floor), y_draws)
        if eff_cap is not None:
            y_draws = np.minimum(float(eff_cap), y_draws)

        # Apply temporal and/or cross-sectional reconciliation across every path when requested.
        node_ids = list(series_ids)
        if use_temporal_reconcile:
            eff_aggs = (
                list(eff_temp_spec.aggregations)
                if eff_temp_spec is not None
                else (
                    list(cfg.hierarchy.temporal_aggregations)
                    if (cfg is not None and cfg.hierarchy.temporal_aggregations is not None)
                    else None
                )
            )
            resolved_tspec = (
                eff_temp_spec
                if (eff_temp_spec is not None and eff_temp_spec.horizon == h)
                else build_temporal_hierarchy(eff_freq, h, eff_aggs)
            )
            g_temp_full = reconcile_temporal_matrix(
                resolved_tspec, "wls_struct", use_full_horizon=True
            )
            bot_row_indices = np.concatenate(
                [
                    np.arange(
                        cyc * resolved_tspec.n_total_per_cycle
                        + resolved_tspec.level_slices[1].start,
                        cyc * resolved_tspec.n_total_per_cycle
                        + resolved_tspec.level_slices[1].stop,
                    )
                    for cyc in range(resolved_tspec.n_macro_periods)
                ]
            )
            p_temp_bottom = resolved_tspec.full_summing_matrix[bot_row_indices, :] @ g_temp_full
            s_temp_full = resolved_tspec.full_summing_matrix
            pad_h = resolved_tspec.padded_horizon

            for idx_s in range(n_series):
                mat_s = y_draws[:, idx_s, :]
                if pad_h > h:
                    s_period = max(1, min(base_season, h))
                    padded_mat = np.empty((n_paths, pad_h), dtype=float)
                    padded_mat[:, :h] = mat_s
                    for t_pad in range(h, pad_h):
                        padded_mat[:, t_pad] = (
                            padded_mat[:, t_pad - s_period] if s_period > 1 else mat_s[:, -1]
                        )
                else:
                    padded_mat = mat_s[:, :pad_h].copy()

                y_cycles = padded_mat @ s_temp_full.T
                b_proj = y_cycles @ p_temp_bottom.T
                if eff_floor is not None:
                    b_proj = np.maximum(float(eff_floor), b_proj)
                if eff_cap is not None:
                    b_proj = np.minimum(float(eff_cap), b_proj)
                y_draws[:, idx_s, :] = b_proj[:, :h]

        if use_cs_reconcile and eff_hier_spec is not None:
            node_ids = list(eff_hier_spec.node_ids)
            bottom_ids = list(eff_hier_spec.bottom_ids)
            id_to_idx = {tid: i for i, tid in enumerate(series_ids)}
            if set(node_ids).issubset(set(series_ids)):
                # Full hierarchy present: reconcile via G matrix then lift via S_cs @ b_tilde.
                full_idx = [id_to_idx[nid] for nid in node_ids]
                y_full = y_draws[:, full_idx, :]
                point_full = point_mat[full_idx, :]
                cs_method: Any = (
                    cfg.hierarchy.reconciliation_methods[0]
                    if (cfg is not None and cfg.hierarchy.reconciliation_methods)
                    else "wls_struct"
                )
                if cs_method in ("cross_temporal_mint", "mint_nonneg"):
                    cs_method = "wls_struct"
                hist_dcol = (
                    "ds"
                    if (history_df is not None and "ds" in history_df.columns)
                    else (
                        "forecast_date"
                        if (history_df is not None and "forecast_date" in history_df.columns)
                        else dcol
                    )
                )
                try:
                    g_cs = reconcile_matrix(
                        eff_hier_spec,
                        cs_method,
                        history_df=history_df,
                        residuals_df=oof_for_model,
                        date_col=hist_dcol,
                        ts_id_col=ts_id_col,
                        target_col=target_col,
                    )
                except Exception as _exc:  # noqa: BLE001 - fallback to structural WLS if residual matrix is unavailable
                    _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
                    g_cs = reconcile_matrix(eff_hier_spec, "wls_struct")
                b_tilde = np.einsum("ij,sjt->sit", g_cs, y_full)
                b_point = g_cs @ point_full
            else:
                bot_idx = [id_to_idx[bid] for bid in bottom_ids if bid in id_to_idx]
                b_tilde = y_draws[:, bot_idx, :]
                b_point = point_mat[bot_idx, :]

            if eff_floor is not None:
                b_tilde = np.maximum(float(eff_floor), b_tilde)
                b_point = np.maximum(float(eff_floor), b_point)
            if eff_cap is not None and eff_hier_spec.n_aggregated == 0:
                b_tilde = np.minimum(float(eff_cap), b_tilde)
                b_point = np.minimum(float(eff_cap), b_point)

            y_draws = np.einsum("ij,sjt->sit", eff_hier_spec.summing_matrix, b_tilde)
            point_mat = eff_hier_spec.summing_matrix @ b_point
            n_series = len(node_ids)

        # Populate temporal bucket aggregations for temporal and cross-temporal coherence checks.
        if resolved_tspec is None:
            resolved_tspec = build_temporal_hierarchy(eff_freq, max(1, h))
        pad_h_final = resolved_tspec.padded_horizon
        s_period_final = max(1, min(base_season, h))
        for p_idx in range(n_paths):
            for n_idx, nid in enumerate(node_ids):
                series_h = y_draws[p_idx, n_idx, :]
                if pad_h_final > h:
                    padded_s = np.empty(pad_h_final, dtype=float)
                    padded_s[:h] = series_h
                    for t_pad in range(h, pad_h_final):
                        padded_s[t_pad] = (
                            padded_s[t_pad - s_period_final] if s_period_final > 1 else series_h[-1]
                        )
                else:
                    padded_s = series_h[:pad_h_final].copy()

                agg_by_path_node_k[(p_idx, nid, 1)] = series_h.copy()
                if p_idx == 0:
                    agg_by_node_k_p0[(nid, 1)] = series_h.copy()
                for k_fac in resolved_tspec.aggregations:
                    k_int = int(k_fac)
                    if k_int == 1:
                        continue
                    agg_arr = aggregate_temporal_history(padded_s, k_int)
                    agg_by_path_node_k[(p_idx, nid, k_int)] = agg_arr
                    if p_idx == 0:
                        agg_by_node_k_p0[(nid, k_int)] = agg_arr

        # Vectorized tidy DataFrame construction of length n_paths * n_series * h.
        path_col = np.repeat(np.arange(n_paths, dtype=int), n_series * h)
        ts_col = np.tile(np.repeat(np.asarray(node_ids, dtype=object), h), n_paths)
        dt_col = np.tile(np.asarray(dates), n_paths * n_series)
        step_col = np.tile(np.arange(1, h + 1, dtype=int), n_paths * n_series)
        val_col = y_draws.reshape(-1)
        pt_col = np.tile(point_mat.reshape(-1), n_paths)

        m_frame = pd.DataFrame(
            {
                "path_id": path_col,
                ts_id_col: ts_col,
                "model_type": m_name,
                "forecast_date": dt_col,
                "ds": dt_col,
                "horizon_step": step_col,
                "yhat_sample": val_col,
                "yhat": val_col.copy(),
                "yhat_point": pt_col,
            }
        )
        if eff_simplex_sum is not None:
            m_frame = enforce_simplex_closure(
                m_frame,
                simplex_sum=float(eff_simplex_sum),
                ts_id_col=ts_id_col,
                date_col="forecast_date",
                value_col="yhat_sample",
            )
            m_frame["yhat"] = m_frame["yhat_sample"].to_numpy(dtype=float)

        path_frames.append(m_frame)

    out_df = (
        pd.concat(path_frames, ignore_index=True)
        if path_frames
        else pd.DataFrame(
            columns=[
                "path_id",
                ts_id_col,
                "model_type",
                "forecast_date",
                "ds",
                "horizon_step",
                "yhat_sample",
                "yhat",
            ]
        )
    )
    out_df.attrs["copula_type_selected"] = selected_copula
    out_df.attrs["df_t"] = eff_df_t
    out_df.attrs["cross_series"] = bool(cross_series)
    out_df.attrs["cross_series_mode"] = last_cross_series_mode
    out_df.attrs["similarity_shrinkage_weight"] = float(last_sim_shrinkage_weight)
    if last_corr_n is not None:
        out_df.attrs["cross_series_correlation"] = last_corr_n
    if eff_hier_spec is not None:
        out_df.attrs["hierarchy_spec"] = eff_hier_spec
    if resolved_tspec is not None:
        out_df.attrs["temporal_spec"] = resolved_tspec
    from ..temporal_reconciliation import SafeArrayDict

    out_df.attrs["aggregated_by_node_k"] = SafeArrayDict(agg_by_node_k_p0)
    out_df.attrs["aggregated_by_path_node_k"] = SafeArrayDict(agg_by_path_node_k)
    return out_df
