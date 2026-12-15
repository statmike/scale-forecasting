"""Out-of-fold econometric diagnostics extraction for closed-loop Autofocus."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ..config_schema import RunConfig
from ..seasonality import seasonal_period


def _summarize_pass_diagnostics(
    *,
    cfg: RunConfig,
    leaderboard_df: pd.DataFrame,
    fva_df: pd.DataFrame,
    horizon_decay_df: pd.DataFrame,
    bias_df: pd.DataFrame,
    attributions_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    hist_df: pd.DataFrame | None = None,
    reconciliation_lift_pct: float = 0.0,
) -> dict[str, Any]:
    """Distill post-pass diagnostic frames into the compact summary dict read by `auto_policy`."""
    decision = cfg.backtest.decision_metric
    metric_col = f"mean_{decision}" if f"mean_{decision}" in leaderboard_df.columns else decision

    univariate_stat_bases = {
        "naive_seasonal",
        "naive_mean",
        "naive_drift",
        "snaive",
        "theta",
        "holtwinters",
        "ets",
        "autoets",
        "autoarima",
        "mstl",
        "stl_arima",
        "stl_bagging",
        "fft",
        "croston",
        "tbats",
        "theta_boxcox",
    }
    foundation_bases = {"chronos_bolt", "timesfm_torch", "chronos2", "timesfm"}

    def _is_univariate_model_spec(m_spec: str) -> bool:
        if "@univariate" in m_spec:
            return True
        if "@cov_all" in m_spec or "@cov_" in m_spec:
            return False
        b_name = m_spec.split("@", 1)[0]
        if b_name in univariate_stat_bases or b_name == "chronos_bolt":
            return True
        return bool(b_name in foundation_bases and not cfg.features.future_covariates)

    best_model = "naive_seasonal"
    best_base_model = "naive_seasonal"
    best_score = float("nan")
    naive_score = float("nan")
    univariate_score = float("nan")
    foundation_score = float("nan")
    beaten_challengers: list[str] = []
    champion_is_univariate = False

    if not leaderboard_df.empty:
        col = metric_col if metric_col in leaderboard_df.columns else leaderboard_df.columns[-1]
        model_col = "model_type" if "model_type" in leaderboard_df.columns else "model"
        valid_lb = leaderboard_df.dropna(subset=[col]).sort_values(col, ascending=True)
        if not valid_lb.empty:
            best_row = valid_lb.iloc[0]
            best_model = str(best_row[model_col])
            best_score = float(best_row[col])
            non_ens = valid_lb[
                ~valid_lb[model_col].astype(str).str.startswith(("naive_", "ensemble_"))
            ]
            best_base_model = str(non_ens.iloc[0][model_col]) if not non_ens.empty else best_model
            naive_rows = valid_lb[
                valid_lb[model_col].astype(str).isin(("naive_seasonal", "naive_mean"))
                | valid_lb[model_col].astype(str).str.startswith("naive_seasonal_")
            ]
            if not naive_rows.empty:
                naive_score = float(naive_rows.iloc[0][col])

            uni_rows = valid_lb[
                valid_lb[model_col]
                .astype(str)
                .apply(
                    lambda m: (
                        not m.startswith(("naive_", "ensemble_"))
                        and _is_univariate_model_spec(m)
                        and m.split("@", 1)[0] not in foundation_bases
                    )
                )
            ]
            if not uni_rows.empty:
                univariate_score = float(uni_rows[col].min())

            fnd_rows = valid_lb[
                valid_lb[model_col]
                .astype(str)
                .apply(lambda m: m.split("@", 1)[0] in foundation_bases)
            ]
            if not fnd_rows.empty:
                foundation_score = float(fnd_rows[col].min())

            # Detect when a plain univariate (or univariate foundation) model beats complex
            # multivariate/global challengers
            champ_check_model = (
                best_base_model if best_model.startswith("ensemble_") else best_model
            )
            if _is_univariate_model_spec(champ_check_model):
                for _, r_ch in valid_lb.iterrows():
                    m_ch = str(r_ch[model_col])
                    sc_ch = float(r_ch[col])
                    if (
                        m_ch == champ_check_model
                        or m_ch.startswith(("naive_", "ensemble_"))
                        or _is_univariate_model_spec(m_ch)
                    ):
                        continue
                    if math.isfinite(sc_ch) and sc_ch >= best_score - 1e-9:
                        beaten_challengers.append(m_ch)
                if beaten_challengers and (
                    _is_univariate_model_spec(best_model) or not cfg.features.future_covariates
                ):
                    champion_is_univariate = True

    # FVA vs Naive & DM p-value (compute_fva stores fva_pct as a fraction, e.g. 0.25 = +25%)
    fva_vs_naive_pct = 0.0
    dm_pvalue: float | None = None
    covariate_fva_pct = 0.0
    pooling_fva_pct = 0.0
    if not fva_df.empty and "model_type" in fva_df.columns:
        champ_fva = fva_df[fva_df["model_type"] == best_model]
        if champ_fva.empty:
            champ_fva = fva_df[fva_df["model_type"] == best_base_model]
        if champ_fva.empty:
            champ_fva = fva_df.iloc[[0]]
        row0 = champ_fva.iloc[0]
        if "fva_vs_baseline_pct" in row0 and pd.notna(row0["fva_vs_baseline_pct"]):
            fva_vs_naive_pct = float(row0["fva_vs_baseline_pct"])
        elif "fva_pct" in row0 and pd.notna(row0["fva_pct"]):
            raw_fva = float(row0["fva_pct"])
            fva_vs_naive_pct = raw_fva * 100.0 if abs(raw_fva) <= 5.0 else raw_fva
        if "dm_pvalue" in row0 and pd.notna(row0["dm_pvalue"]):
            dm_pvalue = float(row0["dm_pvalue"])
        elif "p_value_dm" in row0 and pd.notna(row0["p_value_dm"]):
            dm_pvalue = float(row0["p_value_dm"])
        if "covariate_fva_pct" in fva_df.columns:
            cov_vals = pd.to_numeric(fva_df["covariate_fva_pct"], errors="coerce").dropna()
            if not cov_vals.empty:
                raw_cov = float(cov_vals.max())
                covariate_fva_pct = raw_cov * 100.0 if abs(raw_cov) <= 5.0 else raw_cov
        if "pooling_fva_pct" in fva_df.columns:
            pool_vals = pd.to_numeric(fva_df["pooling_fva_pct"], errors="coerce").dropna()
            if not pool_vals.empty:
                raw_pool = float(pool_vals.max())
                pooling_fva_pct = raw_pool * 100.0 if abs(raw_pool) <= 5.0 else raw_pool

    # Fallback to leaderboard relative gain over naive when decision_metric is an interval metric
    # (e.g. pinball, interval_score) not directly evaluated by point-based compute_fva
    if (
        abs(fva_vs_naive_pct) < 1e-9
        and math.isfinite(best_score)
        and math.isfinite(naive_score)
        and naive_score > 1e-9
    ):
        fva_vs_naive_pct = round(100.0 * (naive_score - best_score) / naive_score, 4)

    fva_vs_univariate_pct = (
        round(100.0 * (univariate_score - best_score) / max(1e-9, univariate_score), 4)
        if math.isfinite(best_score) and math.isfinite(univariate_score) and univariate_score > 1e-9
        else 0.0
    )
    fva_vs_foundation_pct = (
        round(100.0 * (foundation_score - best_score) / max(1e-9, foundation_score), 4)
        if math.isfinite(best_score) and math.isfinite(foundation_score) and foundation_score > 1e-9
        else 0.0
    )

    # Feature attributions + detrended covariate signal -> true positive drivers vs decoy noise
    positive_covariates: list[str] = []
    zero_or_negative_covariates: list[str] = []
    exog_lag_signal = False
    declared_fut = list(cfg.features.future_covariates)
    if declared_fut:
        cov_scores: dict[str, float] = dict.fromkeys(declared_fut, 0.0)
        if not attributions_df.empty and "feature" in attributions_df.columns:
            imp_col = "importance" if "importance" in attributions_df.columns else "attribution"
            if imp_col in attributions_df.columns:
                agg_imp = (
                    attributions_df.groupby("feature")[imp_col]
                    .apply(
                        lambda s: float(
                            np.mean(np.abs(pd.to_numeric(s, errors="coerce").fillna(0.0)))
                        )
                    )
                    .to_dict()
                )
                for c in declared_fut:
                    cov_scores[c] = float(agg_imp.get(c, 0.0))

        if hist_df is not None and not hist_df.empty and "y" in hist_df.columns:
            avail_covs = [c for c in declared_fut if c in hist_df.columns]
            if avail_covs:
                eff_by_cov: dict[str, list[float]] = {c: [] for c in avail_covs}
                lag_eff_by_cov: dict[str, list[float]] = {c: [] for c in avail_covs}
                group_iter_cov = (
                    hist_df.groupby("ts_id", sort=False)
                    if "ts_id" in hist_df.columns
                    else [(None, hist_df)]
                )
                s_per = max(2, seasonal_period(cfg.data.freq))
                for _tid, g_df in group_iter_cov:
                    y_raw = pd.to_numeric(g_df["y"], errors="coerce").to_numpy(dtype=np.float64)
                    finite_mask = np.isfinite(y_raw)
                    if int(finite_mask.sum()) < max(16, len(avail_covs) + 6):
                        continue
                    y_arr = y_raw[finite_mask]
                    g_valid = g_df.iloc[np.flatnonzero(finite_mask)]
                    n_t = len(y_arr)
                    if np.std(y_arr) < 1e-6:
                        continue
                    t_vec = np.arange(n_t, dtype=np.float64)
                    t_c = t_vec - np.mean(t_vec)
                    y_mean = float(np.mean(y_arr))
                    slope = float(np.dot(t_c, y_arr - y_mean) / max(1e-9, np.dot(t_c, t_c)))
                    y_det = y_arr - (y_mean + slope * t_c)
                    for rem in range(s_per):
                        idx_rem = np.arange(rem, n_t, s_per)
                        if idx_rem.size > 0:
                            y_det[idx_rem] -= float(np.mean(y_det[idx_rem]))
                    y_std = float(np.std(y_det))
                    if y_std < 1e-6:
                        continue
                    X_cols: list[np.ndarray] = []
                    for c in avail_covs:
                        x_raw = (
                            pd.to_numeric(g_valid[c], errors="coerce")
                            .fillna(0.0)
                            .to_numpy(dtype=np.float64)
                        )
                        x_c = x_raw - float(np.mean(x_raw))
                        x_std = float(np.std(x_c))
                        X_cols.append(x_c / x_std if x_std > 1e-6 else np.zeros_like(x_c))
                    X_mat = np.column_stack(X_cols)
                    gram = X_mat.T @ X_mat + 1.0 * np.eye(len(avail_covs))
                    y_norm = y_det / y_std
                    betas = np.linalg.solve(gram, X_mat.T @ y_norm)
                    resid_xt = y_norm - X_mat @ betas
                    r_std = float(np.std(resid_xt))
                    for idx_c, c in enumerate(avail_covs):
                        eff_by_cov[c].append(abs(float(betas[idx_c])))
                        if r_std > 1e-6 and n_t >= 12:
                            x_lag1 = X_mat[:-1, idx_c]
                            r_tail = resid_xt[1:]
                            if np.std(x_lag1) > 1e-6:
                                c_lag = abs(float(np.corrcoef(x_lag1, r_tail)[0, 1]))
                                if math.isfinite(c_lag):
                                    lag_eff_by_cov[c].append(c_lag)
                med_eff = {
                    c: (float(np.median(vals)) if vals else 0.0) for c, vals in eff_by_cov.items()
                }
                med_lag_eff = {
                    c: (float(np.median(vals)) if vals else 0.0)
                    for c, vals in lag_eff_by_cov.items()
                }
                if any(
                    med_lag_eff.get(c, 0.0) >= 0.38
                    and (med_eff.get(c, 0.0) >= 0.15 or med_lag_eff.get(c, 0.0) >= 0.45)
                    for c in avail_covs
                ):
                    exog_lag_signal = True
                # Override cov_scores from detrended partial regression when hist_df has covariates
                for c in avail_covs:
                    eff_val = (
                        max(med_eff[c], med_lag_eff[c]) if med_lag_eff[c] >= 0.38 else med_eff[c]
                    )
                    cov_scores[c] = eff_val if eff_val >= 0.12 else 0.0

        total_cov_imp = sum(cov_scores.values())
        if total_cov_imp > 1e-9:
            for c, sc in cov_scores.items():
                share = sc / total_cov_imp
                threshold = 0.08 if len(declared_fut) >= 4 else 0.04
                if share >= threshold:
                    positive_covariates.append(c)
                else:
                    zero_or_negative_covariates.append(c)
        else:
            zero_or_negative_covariates.extend(declared_fut)
            for c in declared_fut:
                label_decoy = f"decoy_covariate:{c}"
                if label_decoy not in beaten_challengers:
                    beaten_challengers.append(label_decoy)
            if beaten_challengers:
                champion_is_univariate = True

    # Horizon crossover step & late-horizon degradation ratio on base models
    horizon_crossover_step: int | None = None
    late_horizon_degradation_ratio = 1.0
    if not horizon_decay_df.empty and "horizon_step" in horizon_decay_df.columns:
        base_hd = horizon_decay_df[
            ~horizon_decay_df["model_type"].astype(str).str.startswith(("naive_", "ensemble_"))
        ]
        best_hd = horizon_decay_df[horizon_decay_df["model_type"] == best_base_model]
        if best_hd.empty:
            best_hd = base_hd
        if not best_hd.empty and "metric_value" in best_hd.columns:
            half_h = max(2, cfg.data.horizon // 2)
            early = best_hd[best_hd["horizon_step"] <= half_h]["metric_value"].median()
            late = best_hd[best_hd["horizon_step"] > half_h]["metric_value"].median()
            if (
                pd.notna(early)
                and pd.notna(late)
                and float(early) > 1e-6
                and (float(late) - float(early)) >= 0.015
            ):
                late_horizon_degradation_ratio = float(late) / float(early)
        if not base_hd.empty and "metric_value" in base_hd.columns:
            split_h = min(5, max(2, cfg.data.horizon // 3))
            early_by_m = (
                base_hd[base_hd["horizon_step"] <= split_h]
                .groupby("model_type")["metric_value"]
                .median()
            )
            late_by_m = (
                base_hd[base_hd["horizon_step"] > split_h]
                .groupby("model_type")["metric_value"]
                .median()
            )
            if not early_by_m.empty and not late_by_m.empty:
                early_winner = str(early_by_m.idxmin())
                late_winner = str(late_by_m.idxmin())
                if (
                    early_winner in late_by_m.index
                    and float(early_by_m[early_winner]) > 1e-6
                    and (float(late_by_m[early_winner]) - float(early_by_m[early_winner])) >= 0.015
                ):
                    ew_ratio = float(late_by_m[early_winner]) / float(early_by_m[early_winner])
                    late_horizon_degradation_ratio = max(late_horizon_degradation_ratio, ew_ratio)
                    if early_winner != late_winner and ew_ratio >= 1.20:
                        horizon_crossover_step = split_h
        if (
            horizon_crossover_step is None
            and not best_hd.empty
            and "crossover_step" in best_hd.columns
        ):
            c_steps = pd.to_numeric(best_hd["crossover_step"], errors="coerce").dropna()
            if not c_steps.empty:
                cand_step = int(c_steps.iloc[0])
                if cand_step >= 3 and late_horizon_degradation_ratio >= 1.25:
                    horizon_crossover_step = cand_step

    # Residual autocorrelation & heteroskedasticity on best model's OOF rows (within each ts_id)
    resid_acf1 = 0.0
    resid_hetero = 0.0
    white_noise_residuals = True
    if not oof_df.empty and {"y_true", "yhat", "model_type"}.issubset(oof_df.columns):
        champ_oof = oof_df[oof_df["model_type"] == best_model].copy()
        if champ_oof.empty:
            champ_oof = oof_df.copy()
        champ_oof["resid"] = pd.to_numeric(champ_oof["y_true"], errors="coerce") - pd.to_numeric(
            champ_oof["yhat"], errors="coerce"
        )
        champ_oof = champ_oof.dropna(subset=["resid", "y_true"])
        if len(champ_oof) >= 8:
            acf_vals: list[float] = []
            het_vals: list[float] = []
            zero_shares: list[float] = []
            group_iter = (
                champ_oof.groupby("ts_id", sort=False)
                if "ts_id" in champ_oof.columns
                else [(None, champ_oof)]
            )
            for _tid, g_sub in group_iter:
                sort_cols = [c for c in ("fold_id", "ds", "forecast_date") if c in g_sub.columns]
                g_sorted = g_sub.sort_values(sort_cols) if sort_cols else g_sub
                r_arr = g_sorted["resid"].to_numpy(dtype=np.float64)
                y_arr = np.abs(g_sorted["y_true"].to_numpy(dtype=np.float64))
                zero_shares.append(float(np.mean(y_arr == 0.0)))
                if len(r_arr) >= 6 and np.std(r_arr) > 1e-6:
                    r0 = r_arr[:-1] - np.mean(r_arr[:-1])
                    r1 = r_arr[1:] - np.mean(r_arr[1:])
                    denom = float(np.linalg.norm(r0) * np.linalg.norm(r1))
                    if denom > 1e-9:
                        acf_vals.append(float(np.dot(r0, r1) / denom))
                if len(y_arr) >= 6 and np.std(y_arr) > 1e-6 and np.std(np.abs(r_arr)) > 1e-6:
                    c_het = float(np.corrcoef(y_arr, np.abs(r_arr))[0, 1])
                    if math.isfinite(c_het):
                        het_vals.append(max(0.0, c_het))
            if acf_vals:
                resid_acf1 = float(np.median(acf_vals))
            if het_vals:
                resid_hetero = float(np.median(het_vals))
            med_zero = float(np.median(zero_shares)) if zero_shares else 0.0
            white_noise_residuals = (
                abs(resid_acf1) < 0.25 and resid_hetero < 0.32 and med_zero < 0.20
            )

    # Bias report summary
    bias_flagged_share = 0.0
    mean_bias_pct = 0.0
    if not bias_df.empty:
        if "bias_flagged" in bias_df.columns:
            bias_flagged_share = float(bias_df["bias_flagged"].mean())
        if "bias_pct" in bias_df.columns:
            mean_bias_pct = float(pd.to_numeric(bias_df["bias_pct"], errors="coerce").abs().mean())

    return {
        "best_model": best_model,
        "best_score": best_score,
        "decision_metric": decision,
        "fva_vs_naive_pct": fva_vs_naive_pct,
        "fva_vs_univariate_pct": fva_vs_univariate_pct,
        "fva_vs_foundation_pct": fva_vs_foundation_pct,
        "covariate_lift_pct": round(covariate_fva_pct, 4),
        "reconciliation_lift_pct": round(reconciliation_lift_pct, 4),
        "champion_is_univariate": champion_is_univariate,
        "beaten_challengers": tuple(beaten_challengers),
        "dm_pvalue": dm_pvalue,
        "covariate_fva_pct": covariate_fva_pct,
        "pooling_fva_pct": pooling_fva_pct,
        "positive_covariates": positive_covariates,
        "zero_or_negative_covariates": zero_or_negative_covariates,
        "exog_lag_signal": exog_lag_signal,
        "horizon_crossover_step": horizon_crossover_step,
        "late_horizon_degradation_ratio": round(late_horizon_degradation_ratio, 4),
        "residual_autocorr_lag1": round(resid_acf1, 4),
        "residual_heteroskedasticity": round(resid_hetero, 4),
        "white_noise_residuals": white_noise_residuals,
        "bias_flagged_share": round(bias_flagged_share, 4),
        "mean_bias_pct": round(mean_bias_pct, 4),
    }


summarize_pass_diagnostics = _summarize_pass_diagnostics
