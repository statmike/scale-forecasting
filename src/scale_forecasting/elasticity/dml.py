"""Double-ML promo/price elasticity, halo, cannibalization, and pull-forward decomposition."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..errors import get_logger
from .nuisance import (
    PROMO_ELASTICITY_COLUMNS,
)
from .nuisance import (
    build_holiday_nuisance_controls as _build_holiday_nuisance_controls,
)
from .nuisance import (
    build_seasonal_nuisance_matrix as _build_seasonal_nuisance_matrix,
)
from .nuisance import (
    compute_adstock_vector as _compute_adstock_vector,
)
from .nuisance import (
    cross_fitted_residuals as _cross_fitted_residuals,
)
from .nuisance import (
    detect_treatment_cols as _detect_treatment_cols,
)
from .nuisance import fit_ridge_nuisance as _fit_ridge_nuisance

_log = get_logger(__name__)


def compute_promo_elasticity_decomposition(
    df: pd.DataFrame | tuple[pd.DataFrame, Any],
    *,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    promo_col: str | None = None,
    price_col: str | None = None,
    control_cols: Sequence[str] | None = None,
    confounders: Sequence[str] | None = None,
    freq: str | None = None,
    holidays: Sequence[str] | None = None,
    cfg: Any = None,
    pull_forward_lags: int = 3,
    adstock_decay: float | str = 0.0,
    include_halo: bool = True,
    n_folds: int = 5,
    l2_alpha: float = 1.0,
    use_similarity_priors: bool = True,
    similarity_matrix: pd.DataFrame | np.ndarray | None = None,
    similarity_method: str = "hybrid",
) -> pd.DataFrame:
    """Decompose observed demand into baseline, causal promo lift, ad-stock carryover,
    complementary halo lift, pull-forward dip, and substitute cannibalization.

    Uses cross-fitted Robinson (1988) / Chernozhukov et al. (2018) Double/Debiased ML
    partialing-out to orthogonalize both demand $y_{i,t}$ and promotional/price treatments
    against seasonal Fourier harmonics, day-of-week effects, and trend controls before
    estimating structural treatment effects.

    Args:
        df: Historical panel DataFrame containing ``ts_id_col``, ``date_col``, ``target_col``, and
            at least one promotional or price covariate.
        ts_id_col: Series identifier column name.
        date_col: Timestamp column name.
        target_col: Target demand column name.
        promo_col: Explicit promotional indicator/depth column name (auto-detected if ``None``).
        price_col: Explicit price column name (auto-detected if ``None``).
        control_cols: Optional additional nuisance control columns (e.g. holiday window features).
        confounders: Alias for ``control_cols`` (additional nuisance confounder columns).
        freq: Optional series frequency hint.
        holidays: Optional country holiday codes to include in nuisance controls.
        cfg: Optional :class:`~scale_forecasting.config.RunConfig` or mapping from which
            ``features.holidays`` is resolved when ``holidays`` is ``None``.
        pull_forward_lags: Number of post-promotion lag steps $L$ used to estimate pantry-loading
            pull-forward dips.
        adstock_decay: Geometric promotional ad-stock decay rate $\\lambda \\in [0, 1)$
            ($A_{i,t} = D_{i,t} + \\lambda A_{i,t-1}$) or ``"auto"`` to estimate $\\hat{\\lambda}$
            on orthogonalized DML residuals. Defaults to ``0.0`` (instantaneous promo + lag dips).
        include_halo: When ``True`` (default), partitions peer SKUs into negative substitute
            cannibals ($\\gamma_{ij} < 0$) and positive complementary halo drivers
            ($\\gamma_{ij} > 0$).
        n_folds: Number of cross-fitting folds for DML residualization.
        l2_alpha: L2 regularization penalty on nuisance seasonal/trend controls.
        use_similarity_priors: When ``True`` (default), weights cross-SKU peer promotional
            exposure $P^{\\text{peer}}_{i,t} = \\sum_{j \\ne i} \\tilde{W}_{i,j} P_{j,t}$ by
            pairwise trajectory similarity so substitute SKUs receive higher cannibalization weight
            than unrelated SKUs.
        similarity_matrix: Optional precomputed $(N, N)$ trajectory similarity matrix.
        similarity_method: Similarity kernel method used when computing the similarity prior on
            the fly (default ``"hybrid"``).

    Returns:
        DataFrame with canonical columns :data:`PROMO_ELASTICITY_COLUMNS`.
    """
    if isinstance(df, tuple):
        df = df[0]
    if df is None or df.empty:
        return pd.DataFrame(columns=list(PROMO_ELASTICITY_COLUMNS))

    eff_controls = list(dict.fromkeys([*(control_cols or ()), *(confounders or ())]))
    eff_holidays: Sequence[Any] | pd.DataFrame | None = holidays
    if eff_holidays is None and cfg is not None:
        feat_obj = getattr(cfg, "features", None)
        if feat_obj is not None:
            eff_holidays = getattr(feat_obj, "holidays", None)
        elif isinstance(cfg, Mapping):
            eff_holidays = cfg.get("features", {}).get("holidays")
    eff_freq: str | None = freq
    if eff_freq is None and cfg is not None:
        data_obj = getattr(cfg, "data", None)
        if data_obj is not None:
            eff_freq = getattr(data_obj, "freq", None)
        elif isinstance(cfg, Mapping):
            eff_freq = cfg.get("data", {}).get("freq")

    work = df.copy()
    if ts_id_col not in work.columns:
        work[ts_id_col] = "series_001"
    if date_col not in work.columns or target_col not in work.columns:
        return pd.DataFrame(columns=list(PROMO_ELASTICITY_COLUMNS))

    # Filter to historical rows where target is observed
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
    work = work[work[target_col].notna()].copy()
    if work.empty:
        return pd.DataFrame(columns=list(PROMO_ELASTICITY_COLUMNS))

    work[date_col] = pd.to_datetime(work[date_col])
    work = work.sort_values([ts_id_col, date_col]).reset_index(drop=True)

    excl = {ts_id_col, date_col, target_col, *eff_controls}
    eff_promo_col, eff_price_col = _detect_treatment_cols(
        work,
        promo_col=promo_col,
        price_col=price_col,
        exclude_cols=excl,
    )

    # Construct per-row active promotional intensity D_{i,t} >= 0.
    # If promo_col is present, use its non-negative intensity.
    # If price_col is also/instead present, compute relative discount depth.
    work["_promo_intensity"] = 0.0
    if eff_promo_col is not None and eff_promo_col in work.columns:
        p_vals = (
            pd.to_numeric(work[eff_promo_col], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        work["_promo_intensity"] = np.maximum(0.0, p_vals)

    work["_price_discount"] = 0.0
    if eff_price_col is not None and eff_price_col in work.columns:
        for _tid, grp in work.groupby(ts_id_col, sort=False):
            pr = (
                pd.to_numeric(grp[eff_price_col], errors="coerce")
                .ffill()
                .bfill()
                .fillna(1.0)
                .to_numpy(dtype=np.float64)
            )
            reg_price = float(np.nanpercentile(pr, 75)) if len(pr) > 0 else 1.0
            disc = np.maximum(0.0, (reg_price - pr) / max(1e-6, reg_price))
            work.loc[grp.index, "_price_discount"] = disc
        promo_std = float(np.nanstd(work["_promo_intensity"].to_numpy(dtype=np.float64)))
        if eff_promo_col is None or promo_std < 1e-8:
            work["_promo_intensity"] = work["_price_discount"]
            eff_promo_col = None

    # Compute peer promotion intensity across other series on the same date, partitioning
    # peers into negative substitutes (cannibalization) and positive complements (halo lift).
    series_ids = [str(x) for x in work[ts_id_col].drop_duplicates().tolist()]
    n_series = len(series_ids)
    top_cannibal_by_series: dict[str, tuple[str | None, float]] = dict.fromkeys(
        series_ids, (None, 0.0)
    )
    top_halo_by_series: dict[str, tuple[str | None, float]] = dict.fromkeys(series_ids, (None, 0.0))
    w_tilde = np.zeros((n_series, n_series), dtype=np.float64)
    w_halo = np.zeros((n_series, n_series), dtype=np.float64)
    adstock_by_series: dict[str, float] = dict.fromkeys(series_ids, 0.0)

    if n_series >= 2:
        if use_similarity_priors:
            sim_prior = similarity_matrix
            if sim_prior is None:
                sim_prior = df.attrs.get("similarity_matrix")
            if sim_prior is None:
                from ..similarity import compute_similarity_matrix

                sim_prior = compute_similarity_matrix(
                    work,
                    method=similarity_method,
                    ts_id_col=ts_id_col,
                    date_col=date_col,
                    target_col=target_col,
                ).matrix_df

            if isinstance(sim_prior, pd.DataFrame):
                sim_arr = (
                    sim_prior.reindex(index=series_ids, columns=series_ids)
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                )
            else:
                sim_arr = np.asarray(sim_prior, dtype=np.float64).copy()
                if sim_arr.shape != (n_series, n_series):
                    sim_arr = np.ones((n_series, n_series), dtype=np.float64)
        else:
            sim_arr = np.ones((n_series, n_series), dtype=np.float64)
            np.fill_diagonal(sim_arr, 0.0)

        piv_promo = (
            work.pivot_table(
                index=date_col,
                columns=ts_id_col,
                values="_promo_intensity",
                aggfunc="mean",
            )
            .reindex(columns=series_ids)
            .fillna(0.0)
        )
        promo_mat_aligned = piv_promo.to_numpy(dtype=np.float64)

        # Estimate preliminary own-promo + seasonal residuals per series to detect positive
        # complementary halo peers (t-stat > 1.96) vs negative substitute cannibals.
        halo_affinity = np.zeros((n_series, n_series), dtype=np.float64)
        if include_halo and len(piv_promo) >= 12:
            piv_y = (
                work.pivot_table(
                    index=date_col,
                    columns=ts_id_col,
                    values=target_col,
                    aggfunc="mean",
                )
                .reindex(index=piv_promo.index, columns=series_ids)
                .ffill()
                .bfill()
                .fillna(0.0)
            )
            y_mat_aligned = piv_y.to_numpy(dtype=np.float64)
            W_base = _build_seasonal_nuisance_matrix(
                pd.Series(piv_promo.index, index=range(len(piv_promo)))
            )
            own_resids = np.zeros_like(y_mat_aligned, dtype=np.float64)
            for idx_i in range(n_series):
                d_i = promo_mat_aligned[:, idx_i]
                W_i = np.column_stack([W_base, d_i]) if float(np.std(d_i)) > 1e-9 else W_base
                own_resids[:, idx_i] = y_mat_aligned[:, idx_i] - _fit_ridge_nuisance(
                    W_i, y_mat_aligned[:, idx_i], l2_alpha=l2_alpha
                )
            n_obs_piv = len(piv_promo)
            for idx_i in range(n_series):
                r_i = own_resids[:, idx_i] - float(np.mean(own_resids[:, idx_i]))
                d_i = promo_mat_aligned[:, idx_i] - float(np.mean(promo_mat_aligned[:, idx_i]))
                di_norm2 = float(np.dot(d_i, d_i))
                for idx_j in range(n_series):
                    if idx_i == idx_j:
                        continue
                    p_j = promo_mat_aligned[:, idx_j] - float(np.mean(promo_mat_aligned[:, idx_j]))
                    if di_norm2 > 1e-9:
                        p_j = p_j - (float(np.dot(p_j, d_i)) / di_norm2) * d_i
                    pj_norm2 = float(np.dot(p_j, p_j))
                    if pj_norm2 <= 1e-9:
                        continue
                    beta_ij = float(np.dot(p_j, r_i)) / pj_norm2
                    if beta_ij <= 0.0:
                        continue
                    err_ij = r_i - beta_ij * p_j
                    se_ij = float(
                        np.sqrt(float(np.dot(err_ij, err_ij)) / (max(1, n_obs_piv - 3) * pj_norm2))
                    )
                    t_stat = beta_ij / max(1e-9, se_ij)
                    if t_stat > 2.20:
                        halo_affinity[idx_i, idx_j] = beta_ij

        w_pos = np.maximum(0.0, sim_arr.copy())
        np.fill_diagonal(w_pos, 0.0)
        for idx_i, tid_i in enumerate(series_ids):
            peer_indices = [j for j in range(n_series) if j != idx_i]
            halo_peers = [j for j in peer_indices if halo_affinity[idx_i, j] > 0.0]
            sub_peers = [j for j in peer_indices if j not in halo_peers]

            if halo_peers:
                best_h = max(halo_peers, key=lambda j: float(halo_affinity[idx_i, j]))
                h_sum = float(np.sum(halo_affinity[idx_i, halo_peers]))
                for j in halo_peers:
                    w_halo[idx_i, j] = float(halo_affinity[idx_i, j]) / max(1e-12, h_sum)
                h_sim_score = (
                    float(w_pos[idx_i, best_h])
                    if use_similarity_priors and float(w_pos[idx_i, best_h]) > 0.0
                    else float(w_halo[idx_i, best_h])
                )
                top_halo_by_series[tid_i] = (series_ids[best_h], round(h_sim_score, 4))

            if sub_peers:
                if use_similarity_priors:
                    best_j = max(
                        sub_peers,
                        key=lambda j: (float(w_pos[idx_i, j]), float(sim_arr[idx_i, j])),
                    )
                    top_cannibal_by_series[tid_i] = (
                        series_ids[best_j],
                        round(float(w_pos[idx_i, best_j]), 4),
                    )
                    sub_sum = float(np.sum(w_pos[idx_i, sub_peers]))
                    if sub_sum > 1e-12:
                        for j in sub_peers:
                            w_tilde[idx_i, j] = float(w_pos[idx_i, j]) / sub_sum
                    else:
                        for j in sub_peers:
                            w_tilde[idx_i, j] = 1.0 / float(len(sub_peers))
                else:
                    top_cannibal_by_series[tid_i] = (
                        series_ids[sub_peers[0]],
                        round(1.0 / float(len(sub_peers)), 4),
                    )
                    for j in sub_peers:
                        w_tilde[idx_i, j] = 1.0 / float(len(sub_peers))

        peer_mat = promo_mat_aligned @ w_tilde.T
        peer_wide = pd.DataFrame(peer_mat, index=piv_promo.index, columns=series_ids)
        peer_long = peer_wide.melt(
            ignore_index=False,
            var_name=ts_id_col,
            value_name="_peer_weighted",
        ).reset_index()
        peer_long[ts_id_col] = peer_long[ts_id_col].astype(str)

        halo_mat = promo_mat_aligned @ w_halo.T
        halo_wide = pd.DataFrame(halo_mat, index=piv_promo.index, columns=series_ids)
        halo_long = halo_wide.melt(
            ignore_index=False,
            var_name=ts_id_col,
            value_name="_halo_promo",
        ).reset_index()
        halo_long[ts_id_col] = halo_long[ts_id_col].astype(str)

        work[ts_id_col] = work[ts_id_col].astype(str)
        work = work.merge(peer_long, on=[date_col, ts_id_col], how="left")
        work = work.merge(halo_long, on=[date_col, ts_id_col], how="left")
        peer_weighted = work["_peer_weighted"].fillna(0.0).to_numpy(dtype=np.float64)
        work["_peer_promo"] = np.maximum(
            0.0, peer_weighted - work["_promo_intensity"].to_numpy(dtype=np.float64)
        )
        work["_halo_promo"] = np.maximum(
            0.0, work["_halo_promo"].fillna(0.0).to_numpy(dtype=np.float64)
        )
    else:
        work["_peer_promo"] = 0.0
        work["_halo_promo"] = 0.0

    eff_lags = max(1, int(pull_forward_lags))
    out_frames: list[pd.DataFrame] = []

    for tid, grp in work.groupby(ts_id_col, sort=False):
        tid_str = str(tid)
        top_can_id, top_can_score = top_cannibal_by_series.get(tid_str, (None, 0.0))
        top_halo_id, top_halo_score = top_halo_by_series.get(tid_str, (None, 0.0))
        grp = grp.sort_values(date_col).reset_index(drop=True)
        n_t = len(grp)
        y_vec = grp[target_col].to_numpy(dtype=np.float64)
        d_vec = grp["_promo_intensity"].to_numpy(dtype=np.float64)
        disc_vec = grp["_price_discount"].to_numpy(dtype=np.float64)
        peer_vec = grp["_peer_promo"].to_numpy(dtype=np.float64)
        halo_vec = grp["_halo_promo"].to_numpy(dtype=np.float64)

        has_treatment = (
            float(np.std(d_vec)) > 1e-9
            or float(np.std(disc_vec)) > 1e-9
            or float(np.std(halo_vec)) > 1e-9
        )
        if not has_treatment or n_t < 12:
            out_frames.append(
                pd.DataFrame(
                    {
                        "ts_id": tid_str,
                        "ds": grp[date_col],
                        "y": y_vec,
                        "baseline_demand": y_vec.copy(),
                        "baseline_yhat": y_vec.copy(),
                        "net_causal_lift": np.zeros(n_t, dtype=np.float64),
                        "incremental_promo_lift": np.zeros(n_t, dtype=np.float64),
                        "adstock_effect": np.zeros(n_t, dtype=np.float64),
                        "halo_lift": np.zeros(n_t, dtype=np.float64),
                        "halo_effect": np.zeros(n_t, dtype=np.float64),
                        "cannibalization_dip": np.zeros(n_t, dtype=np.float64),
                        "cannibalization_effect": np.zeros(n_t, dtype=np.float64),
                        "pull_forward_dip": np.zeros(n_t, dtype=np.float64),
                        "net_incremental_units": np.zeros(n_t, dtype=np.float64),
                        "net_causal_elasticity": np.zeros(n_t, dtype=np.float64),
                        "net_promo_lift_pct": np.zeros(n_t, dtype=np.float64),
                        "own_price_elasticity": np.full(n_t, np.nan, dtype=np.float64),
                        "promo_lift_pct": np.zeros(n_t, dtype=np.float64),
                        "naive_ols_lift": np.zeros(n_t, dtype=np.float64),
                        "confounding_bias_pct": np.zeros(n_t, dtype=np.float64),
                        "top_cannibal_ts_id": top_can_id,
                        "cannibal_similarity_score": float(top_can_score),
                        "top_halo_ts_id": top_halo_id,
                        "halo_similarity_score": float(top_halo_score),
                    }
                )
            )
            continue

        # Build nuisance control matrix W_t (including explicit controls and holiday windows)
        ctrl_parts: list[pd.DataFrame] = []
        if eff_controls:
            present_ctrls = [c for c in eff_controls if c in grp.columns]
            if present_ctrls:
                ctrl_parts.append(grp[present_ctrls])
        hol_ctrl_df = _build_holiday_nuisance_controls(grp[date_col], eff_holidays)
        if hol_ctrl_df is not None:
            ctrl_parts.append(hol_ctrl_df)
        extra_ctrl_df = pd.concat(ctrl_parts, axis=1) if ctrl_parts else None
        W_mat = _build_seasonal_nuisance_matrix(
            grp[date_col], extra_controls=extra_ctrl_df, freq=eff_freq
        )

        # Resolve geometric ad-stock decay rate lambda in [0, 0.98)
        eff_lambda = 0.0
        if isinstance(adstock_decay, str) and adstock_decay.strip().lower() == "auto":
            if float(np.std(d_vec)) > 1e-9:
                cand_lambdas = np.linspace(0.0, 0.85, 18)
                cand_cols = [y_vec] + [
                    _compute_adstock_vector(d_vec, float(lam_c)) for lam_c in cand_lambdas
                ]
                cand_res = _cross_fitted_residuals(
                    W_mat,
                    np.column_stack(cand_cols),
                    n_folds=n_folds,
                    l2_alpha=l2_alpha,
                )
                y_r = cand_res[:, 0]
                best_score = -1.0
                base_score = 0.0
                for c_idx, lam_c in enumerate(cand_lambdas):
                    a_r = cand_res[:, c_idx + 1]
                    denom = float(np.dot(a_r, a_r))
                    if denom <= 1e-9:
                        continue
                    dot_pos = max(0.0, float(np.dot(a_r, y_r)))
                    explained = (dot_pos * dot_pos) / denom
                    if c_idx == 0:
                        base_score = explained
                    if explained > best_score:
                        best_score = explained
                        eff_lambda = float(lam_c)
                if best_score <= base_score * 1.02:
                    eff_lambda = 0.0
        elif isinstance(adstock_decay, (int, float)) and not isinstance(adstock_decay, bool):
            eff_lambda = float(np.clip(float(adstock_decay), 0.0, 0.98))

        adstock_by_series[tid_str] = round(eff_lambda, 4)
        a_vec = _compute_adstock_vector(d_vec, eff_lambda) if eff_lambda > 1e-6 else d_vec

        # Build post-promo pull-forward lag features (D_{t} == 0 and D_{t-k} > 0) independently of
        # ad-stock carryover so pantry-loading dips are identified even when adstock_decay > 0.
        unpromoted_mask = (d_vec <= 1e-9).astype(np.float64)
        lag_cols: list[np.ndarray] = []
        for k in range(1, eff_lags + 1):
            d_lag = np.zeros(n_t, dtype=np.float64)
            if n_t > k:
                d_lag[k:] = d_vec[:-k] * unpromoted_mask[k:]
            lag_cols.append(d_lag)

        # Assemble treatment matrix T = [a_vec, (opt disc_vec), lag_1..lag_L, peer_vec, halo_vec]
        treat_list: list[np.ndarray] = [a_vec]
        lb_list: list[float] = [0.0]
        ub_list: list[float] = [np.inf]

        include_separate_disc = (
            eff_promo_col is not None
            and eff_price_col is not None
            and float(np.std(disc_vec)) > 1e-9
        )
        if include_separate_disc:
            treat_list.append(disc_vec)
            lb_list.append(0.0)
            ub_list.append(np.inf)

        lag_start_idx = len(treat_list)
        for l_col in lag_cols:
            treat_list.append(l_col)
            lb_list.append(-np.inf)
            ub_list.append(0.0)

        has_peer = float(np.std(peer_vec)) > 1e-9
        peer_idx: int | None = None
        if has_peer:
            peer_idx = len(treat_list)
            treat_list.append(peer_vec)
            lb_list.append(-np.inf)
            ub_list.append(0.0)

        has_halo = float(np.std(halo_vec)) > 1e-9
        halo_idx: int | None = None
        if has_halo:
            halo_idx = len(treat_list)
            treat_list.append(halo_vec)
            lb_list.append(0.0)
            ub_list.append(np.inf)

        T_mat = np.column_stack(treat_list)

        # Cross-fitted DML residualization: partial out W_mat from both y_vec and T_mat
        residuals = _cross_fitted_residuals(
            W_mat,
            np.column_stack([y_vec, T_mat]),
            n_folds=n_folds,
            l2_alpha=l2_alpha,
        )
        y_tilde = residuals[:, 0]
        T_tilde = residuals[:, 1:]

        # Fit sign-constrained second-stage DML estimator on (T_tilde, y_tilde)
        from scipy.optimize import lsq_linear

        lb_arr = np.asarray(lb_list, dtype=np.float64)
        ub_arr = np.asarray(ub_list, dtype=np.float64)
        res_dml = lsq_linear(
            T_tilde,
            y_tilde,
            bounds=(lb_arr, ub_arr),
            lsmr_tol="auto",
        )
        if not res_dml.success or not np.all(np.isfinite(res_dml.x)):
            _log.warning(
                "DML lsq_linear did not converge cleanly for series %s (status=%s); "
                "retrying with ridge stabilization.",
                tid_str,
                getattr(res_dml, "status", "unknown"),
            )
            n_treat = T_tilde.shape[1]
            t_aug = np.vstack([T_tilde, np.eye(n_treat, dtype=np.float64) * 1e-2])
            y_aug = np.concatenate([y_tilde, np.zeros(n_treat, dtype=np.float64)])
            res_dml = lsq_linear(t_aug, y_aug, bounds=(lb_arr, ub_arr), lsmr_tol="auto")
        theta_dml = (
            np.asarray(res_dml.x, dtype=np.float64)
            if (res_dml.success and np.all(np.isfinite(res_dml.x)))
            else np.zeros(T_tilde.shape[1], dtype=np.float64)
        )

        # Compute structural component series
        adstock_effect = (
            np.maximum(0.0, theta_dml[0] * (a_vec - d_vec))
            if eff_lambda > 1e-6
            else np.zeros(n_t, dtype=np.float64)
        )
        causal_lift = theta_dml[0] * a_vec
        if include_separate_disc:
            causal_lift = causal_lift + theta_dml[1] * disc_vec

        pull_forward_dip = np.zeros(n_t, dtype=np.float64)
        for idx_l, l_col in enumerate(lag_cols):
            pull_forward_dip += theta_dml[lag_start_idx + idx_l] * l_col
        pull_forward_dip = np.minimum(0.0, pull_forward_dip)

        cannib_dip = (
            np.minimum(0.0, theta_dml[peer_idx] * peer_vec)
            if peer_idx is not None
            else np.zeros(n_t, dtype=np.float64)
        )
        halo_lift = (
            np.maximum(0.0, theta_dml[halo_idx] * halo_vec)
            if halo_idx is not None
            else np.zeros(n_t, dtype=np.float64)
        )

        # Reconstruct de-promoted structural baseline g_0(W_t)
        total_treatment_effect = causal_lift + pull_forward_dip + cannib_dip + halo_lift
        y_depromoted = y_vec - total_treatment_effect
        baseline_demand = _fit_ridge_nuisance(W_mat, y_depromoted, l2_alpha=l2_alpha)
        if np.all(y_vec >= 0.0):
            baseline_demand = np.maximum(0.0, baseline_demand)

        # Naive uncontrolled OLS regression of y on [1, a_vec] (ignores seasonal confounding W_t)
        d_centered = a_vec - float(np.mean(a_vec))
        d_var = float(np.dot(d_centered, d_centered))
        if d_var > 1e-9:
            theta_ols = max(0.0, float(np.dot(d_centered, y_vec - float(np.mean(y_vec))) / d_var))
        else:
            theta_ols = float(theta_dml[0])
        naive_ols_lift = theta_ols * a_vec
        if include_separate_disc:
            disc_c = disc_vec - float(np.mean(disc_vec))
            disc_var = float(np.dot(disc_c, disc_c))
            if disc_var > 1e-9:
                theta_ols_disc = max(
                    0.0, float(np.dot(disc_c, y_vec - float(np.mean(y_vec))) / disc_var)
                )
                naive_ols_lift = naive_ols_lift + theta_ols_disc * disc_vec

        net_incremental = causal_lift + pull_forward_dip + cannib_dip + halo_lift
        series_floor = max(1.0, 0.05 * float(np.nanmean(np.abs(y_vec))))
        safe_base = np.maximum(series_floor, np.abs(baseline_demand))
        net_causal_elasticity = net_incremental / safe_base
        net_promo_lift_pct = 100.0 * net_causal_elasticity
        promo_lift_pct = np.where(a_vec > 1e-9, 100.0 * causal_lift / safe_base, 0.0)
        # True own-price elasticity d(ln Q)/d(ln P) is defined only when price variation exists.
        if include_separate_disc and float(np.std(disc_vec)) > 1e-9:
            mean_base_q = max(series_floor, float(np.nanmean(safe_base)))
            mean_rel_p = max(0.05, 1.0 - float(np.nanmean(disc_vec)))
            own_price_elast_val = -float(theta_dml[1]) * mean_rel_p / mean_base_q
            own_price_elast = np.full(n_t, round(own_price_elast_val, 6), dtype=np.float64)
        else:
            own_price_elast = np.full(n_t, np.nan, dtype=np.float64)

        # Confounding bias (%): how much naive OLS over-estimates true causal lift
        confounding_bias_pct = np.where(
            causal_lift > 1e-6,
            100.0 * (naive_ols_lift - causal_lift) / np.maximum(1e-6, causal_lift),
            0.0,
        )

        out_frames.append(
            pd.DataFrame(
                {
                    "ts_id": tid_str,
                    "ds": grp[date_col],
                    "y": np.round(y_vec, 4),
                    "baseline_demand": np.round(baseline_demand, 4),
                    "baseline_yhat": np.round(baseline_demand, 4),
                    "net_causal_lift": np.round(causal_lift, 4),
                    "incremental_promo_lift": np.round(causal_lift, 4),
                    "adstock_effect": np.round(adstock_effect, 4),
                    "halo_lift": np.round(halo_lift, 4),
                    "halo_effect": np.round(halo_lift, 4),
                    "cannibalization_dip": np.round(cannib_dip, 4),
                    "cannibalization_effect": np.round(cannib_dip, 4),
                    "pull_forward_dip": np.round(pull_forward_dip, 4),
                    "net_incremental_units": np.round(net_incremental, 4),
                    "net_causal_elasticity": np.round(net_causal_elasticity, 6),
                    "net_promo_lift_pct": np.round(net_promo_lift_pct, 4),
                    "own_price_elasticity": own_price_elast,
                    "promo_lift_pct": np.round(promo_lift_pct, 4),
                    "naive_ols_lift": np.round(naive_ols_lift, 4),
                    "confounding_bias_pct": np.round(confounding_bias_pct, 4),
                    "top_cannibal_ts_id": top_can_id,
                    "cannibal_similarity_score": float(top_can_score),
                    "top_halo_ts_id": top_halo_id,
                    "halo_similarity_score": float(top_halo_score),
                }
            )
        )

    if not out_frames:
        return pd.DataFrame(columns=list(PROMO_ELASTICITY_COLUMNS))
    res_df = pd.concat(out_frames, ignore_index=True)
    res_df.attrs["similarity_weights"] = pd.DataFrame(
        w_tilde,
        index=series_ids,
        columns=series_ids,
    )
    res_df.attrs["halo_weights"] = pd.DataFrame(
        w_halo,
        index=series_ids,
        columns=series_ids,
    )
    res_df.attrs["top_cannibal_by_series"] = top_cannibal_by_series
    res_df.attrs["top_halo_by_series"] = top_halo_by_series
    res_df.attrs["adstock_decay_by_series"] = adstock_by_series
    return res_df
