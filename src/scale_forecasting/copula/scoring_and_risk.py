"""Proper scoring rules (CRPS, Energy, Variogram), VaR/CVaR tail risk, and trajectory plots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..errors import DataError, get_logger
from .contracts import Z_80 as _Z_80
from .trajectories import sample_trajectories

_log = get_logger(__name__)


def evaluate_trajectory_paths(
    trajectories_df: pd.DataFrame,
    actuals_df: pd.DataFrame,
    *,
    p: float = 0.5,
    ts_id_col: str = "ts_id",
    date_col: str = "forecast_date",
    target_col: str = "y",
) -> dict[str, float]:
    """Compute multivariate probabilistic trajectory scores (`CRPS`, `Energy`, `Variogram`).

    Args:
        trajectories_df: Output DataFrame from `sample_trajectories`.
        actuals_df: Realized future actuals DataFrame containing ``ts_id``, ``ds`` or
            ``forecast_date``, and ``y`` or ``y_true``.
        p: Variogram order $p > 0$ (default ``0.5`` per Scheuerer & Hamill 2015).
        ts_id_col: Series identifier column name.
        date_col: Timestamp column name.
        target_col: Realized target value column name.

    Returns:
        Dictionary with keys ``crps``, ``energy_score``, ``variogram_score``, and
        ``variogram_score_p1``.
    """
    if trajectories_df is None or trajectories_df.empty or actuals_df is None or actuals_df.empty:
        return {
            "crps": float("nan"),
            "energy_score": float("nan"),
            "variogram_score": float("nan"),
            "variogram_score_p1": float("nan"),
        }

    t_dcol = (
        date_col
        if date_col in trajectories_df.columns
        else ("ds" if "ds" in trajectories_df.columns else "forecast_date")
    )
    a_dcol = (
        date_col
        if date_col in actuals_df.columns
        else ("ds" if "ds" in actuals_df.columns else "forecast_date")
    )
    a_ycol = (
        target_col
        if target_col in actuals_df.columns
        else (
            "y_true"
            if "y_true" in actuals_df.columns
            else ("y" if "y" in actuals_df.columns else "yhat")
        )
    )
    vcol = "yhat_sample" if "yhat_sample" in trajectories_df.columns else "yhat"

    act = actuals_df.copy()
    if ts_id_col not in act.columns:
        act[ts_id_col] = (
            trajectories_df[ts_id_col].iloc[0]
            if ts_id_col in trajectories_df.columns
            else "series_0"
        )
    act[a_dcol] = pd.to_datetime(act[a_dcol])

    traj = trajectories_df.copy()
    if ts_id_col not in traj.columns:
        traj[ts_id_col] = "series_0"
    traj[t_dcol] = pd.to_datetime(traj[t_dcol])

    crps_vals: list[float] = []
    energy_vals: list[float] = []
    vario_p_vals: list[float] = []
    vario_1_vals: list[float] = []

    group_cols = [ts_id_col] + (["model_type"] if "model_type" in traj.columns else [])
    for key, grp in traj.groupby(group_cols, sort=False):
        tid = key[0] if isinstance(key, tuple) else key
        act_sub = act[act[ts_id_col].astype(str) == str(tid)].sort_values(a_dcol, kind="mergesort")
        if act_sub.empty:
            continue
        piv = grp.pivot_table(index="path_id", columns=t_dcol, values=vcol, aggfunc="first")
        common_dates = [dt for dt in act_sub[a_dcol].tolist() if dt in piv.columns]
        if not common_dates:
            continue

        y_true_vec = act_sub.set_index(a_dcol).reindex(common_dates)[a_ycol].to_numpy(dtype=float)
        valid_mask = np.isfinite(y_true_vec)
        if not np.any(valid_mask):
            continue
        y_true_vec = y_true_vec[valid_mask]
        paths_mat = piv[common_dates].to_numpy(dtype=float)[:, valid_mask]
        n_paths, h_len = paths_mat.shape
        if n_paths < 1 or h_len < 1:
            continue

        # 1. Marginal CRPS averaged across horizon steps using O(S log S) sorted order statistics.
        step_crps: list[float] = []
        for h_idx in range(h_len):
            col_sorted = np.sort(paths_mat[:, h_idx])
            term1 = float(np.mean(np.abs(col_sorted - y_true_vec[h_idx])))
            if n_paths >= 2:
                weights = 2.0 * np.arange(1, n_paths + 1, dtype=float) - float(n_paths) - 1.0
                term2 = float(np.sum(weights * col_sorted)) / float(n_paths * n_paths)
            else:
                term2 = 0.0
            step_crps.append(max(0.0, term1 - term2))
        crps_vals.append(float(np.mean(step_crps)))

        # 2. Multivariate Energy Score across the H-dimensional trajectory vector.
        diff_true = np.linalg.norm(paths_mat - y_true_vec[np.newaxis, :], axis=1)
        es_term1 = float(np.mean(diff_true))
        if n_paths >= 2:
            # Subsample up to 250 paths for O(S^2) pairwise norm calculation to stay fast.
            sub_mat = paths_mat[: min(n_paths, 250)]
            s_sub = len(sub_mat)
            pw_diffs = np.linalg.norm(sub_mat[:, np.newaxis, :] - sub_mat[np.newaxis, :, :], axis=2)
            es_term2 = 0.5 * float(np.sum(pw_diffs)) / float(s_sub * s_sub)
        else:
            es_term2 = 0.0
        energy_vals.append(max(0.0, es_term1 - es_term2))

        # 3. Variogram Score of order p and order 1 across all horizon pairs (i < j).
        if h_len >= 2:
            true_diff = np.abs(y_true_vec[:, np.newaxis] - y_true_vec[np.newaxis, :])
            path_diffs = np.abs(paths_mat[:, :, np.newaxis] - paths_mat[:, np.newaxis, :])
            tri_i, tri_j = np.triu_indices(h_len, k=1)

            true_p = np.power(true_diff[tri_i, tri_j], float(p))
            sim_p = np.mean(np.power(path_diffs[:, tri_i, tri_j], float(p)), axis=0)
            vario_p_vals.append(float(np.mean((true_p - sim_p) ** 2)))

            true_1 = true_diff[tri_i, tri_j]
            sim_1 = np.mean(path_diffs[:, tri_i, tri_j], axis=0)
            vario_1_vals.append(float(np.mean((true_1 - sim_1) ** 2)))
        else:
            vario_p_vals.append(float(crps_vals[-1] ** 2))
            vario_1_vals.append(float(crps_vals[-1] ** 2))

    return {
        "crps": float(np.mean(crps_vals)) if crps_vals else float("nan"),
        "energy_score": float(np.mean(energy_vals)) if energy_vals else float("nan"),
        "variogram_score": float(np.mean(vario_p_vals)) if vario_p_vals else float("nan"),
        "variogram_score_p1": float(np.mean(vario_1_vals)) if vario_1_vals else float("nan"),
    }


def compute_tail_risk(
    trajectories_df: pd.DataFrame,
    *,
    predictions_df: pd.DataFrame | None = None,
    actuals_df: pd.DataFrame | None = None,
    oof_df: pd.DataFrame | None = None,
    lead_times: Mapping[str, float | int] | float | int | None = None,
    lead_time: int | float | None = None,
    window: int = 7,
    alphas: Sequence[float] = (0.90, 0.95, 0.99),
    alpha: float = 0.95,
    threshold: float | Mapping[str, float] | None = None,
    holding_cost: float | None = None,
    stockout_cost: float | None = None,
    ts_id_col: str = "ts_id",
    date_col: str = "forecast_date",
) -> pd.DataFrame:
    """Compute cumulative multi-horizon and rolling-window tail-risk (`VaR`/`CVaR`) per series.

    Args:
        trajectories_df: Tidy trajectory DataFrame returned by `sample_trajectories` (or a standard
            predictions DataFrame, in which case trajectories are sampled automatically).
        predictions_df: Optional point/interval forecast DataFrame.
        actuals_df: Optional realized actuals DataFrame for computing `crps`, `energy_score`, and
            `variogram_score`.
        oof_df: Optional OOF backtest DataFrame used if trajectories need to be sampled or scored.
        lead_times: Optional per-series or scalar lead-time horizon $L \\le H$ over which cumulative
            demand is summed.
        lead_time: Alias for scalar ``lead_times``.
        window: Rolling peak-demand window length $W \\ge 1$ (default ``7``).
        alphas: Sequence of quantile levels for Value-at-Risk and Conditional Value-at-Risk.
        alpha: Primary quantile level for ``var_alpha`` and ``cvar_alpha`` (default ``0.95``).
        threshold: Optional capacity/SLA threshold $\\tau$ for ``exceedance_prob`` and
            ``expected_shortfall_units``.
        holding_cost: Optional per-unit holding cost $h$ to compute optimal newsvendor quantile.
        stockout_cost: Optional per-unit stockout penalty $b$ for optimal newsvendor quantile.
        ts_id_col: Series identifier column name.
        date_col: Forecast timestamp column name.

    Returns:
        DataFrame with one row per ``(ts_id, model_type)`` containing cumulative demand moments,
        ``iid_std_cumulative_demand``, ``copula_amplification_ratio``, ``var_90``, ``cvar_90``,
        ``var_95``, ``cvar_95``, ``var_99``, ``cvar_99``, ``var_alpha``, ``cvar_alpha``, rolling
        peak-window tail risk, ``exceedance_prob``, ``expected_shortfall_units``, proper scoring
        rules, and ``risk_verdict``.
    """
    if trajectories_df is None or trajectories_df.empty:
        return pd.DataFrame(
            columns=[
                ts_id_col,
                "model_type",
                "copula_type",
                "n_paths",
                "horizon",
                "window",
                "expected_cumulative_demand",
                "std_cumulative_demand",
                "iid_std_cumulative_demand",
                "copula_amplification_ratio",
                "var_90",
                "cvar_90",
                "var_95",
                "cvar_95",
                "var_99",
                "cvar_99",
                "var_alpha",
                "cvar_alpha",
                "peak_window_mean",
                "peak_window_var",
                "peak_window_cvar",
                "exceedance_prob",
                "expected_shortfall_units",
                "crps",
                "energy_score",
                "variogram_score",
                "risk_verdict",
            ]
        )

    # If the caller passed point predictions without `path_id`, sample trajectories first.
    if "path_id" not in trajectories_df.columns:
        traj_df = sample_trajectories(
            trajectories_df,
            oof_df=oof_df,
            ts_id_col=ts_id_col,
            date_col=date_col,
        )
    else:
        traj_df = trajectories_df

    copula_used = str(traj_df.attrs.get("copula_type_selected", "gaussian"))
    dcol = (
        date_col
        if date_col in traj_df.columns
        else ("ds" if "ds" in traj_df.columns else "forecast_date")
    )
    vcol = "yhat_sample" if "yhat_sample" in traj_df.columns else "yhat"

    work = traj_df.copy()
    if ts_id_col not in work.columns:
        work[ts_id_col] = "series_0"
    if "model_type" not in work.columns:
        work["model_type"] = "forecaster"

    eff_alpha = float(alpha)
    if (
        holding_cost is not None
        and stockout_cost is not None
        and (float(holding_cost) + float(stockout_cost)) > 0.0
    ):
        eff_alpha = float(
            np.clip(
                float(stockout_cost) / (float(holding_cost) + float(stockout_cost)),
                0.01,
                0.999,
            )
        )

    all_alphas = sorted({0.90, 0.95, 0.99, eff_alpha, *(float(a) for a in alphas)})
    eff_lead = lead_time if lead_time is not None else lead_times

    preds_by_tid: dict[str, pd.DataFrame] = (
        {
            str(k): g
            for k, g in predictions_df.groupby(predictions_df[ts_id_col].astype(str), sort=False)
        }
        if predictions_df is not None
        and not predictions_df.empty
        and ts_id_col in predictions_df.columns
        else {}
    )
    rows: list[dict[str, Any]] = []
    for (tid, m_name), grp in work.groupby([ts_id_col, "model_type"], sort=False):
        tid_str = str(tid)
        piv = grp.pivot_table(index="path_id", columns=dcol, values=vcol, aggfunc="first")
        piv = piv.reindex(columns=sorted(piv.columns))
        paths_mat = piv.to_numpy(dtype=float)
        n_paths, h_full = paths_mat.shape
        if n_paths == 0 or h_full == 0:
            continue

        if isinstance(eff_lead, Mapping):
            lt_val = round(float(eff_lead.get(tid_str, h_full)))
        elif isinstance(eff_lead, (int, float, np.number)):
            lt_val = round(float(eff_lead))
        else:
            lt_val = h_full
        lt_steps = max(1, min(lt_val, h_full))

        lead_mat = paths_mat[:, :lt_steps]
        cum_demand = np.sum(lead_mat, axis=1)
        exp_cum = float(np.mean(cum_demand))
        std_cum = float(np.std(cum_demand, ddof=1 if n_paths > 1 else 0))

        # Independent-horizon (i.i.d.) cumulative std from per-step marginal variances.
        step_vars = np.var(lead_mat, axis=0, ddof=1 if n_paths > 1 else 0)
        iid_std = float(np.sqrt(np.maximum(np.sum(step_vars), 0.0)))
        if tid_str in preds_by_tid:
            p_sub = preds_by_tid[tid_str]
            if "model_type" in p_sub.columns:
                p_m = p_sub[p_sub["model_type"].astype(str) == str(m_name)]
                if not p_m.empty:
                    p_sub = p_m
            if not p_sub.empty and "yhat_lower" in p_sub.columns and "yhat_upper" in p_sub.columns:
                p_dcol = (
                    dcol if dcol in p_sub.columns else ("ds" if "ds" in p_sub.columns else None)
                )
                if p_dcol is not None:
                    p_sub = p_sub.sort_values(p_dcol, kind="mergesort")
                lo_v = p_sub["yhat_lower"].to_numpy(dtype=float)[:lt_steps]
                hi_v = p_sub["yhat_upper"].to_numpy(dtype=float)[:lt_steps]
                sig_p = 0.5 * np.abs(hi_v - lo_v) / _Z_80
                iid_from_pred = float(np.sqrt(np.maximum(np.sum(sig_p**2), 0.0)))
                if iid_std <= 1e-12 and iid_from_pred > 0.0:
                    iid_std = iid_from_pred

        amp_ratio = float(std_cum / max(iid_std, 1e-12)) if iid_std > 1e-12 else 1.0

        var_map: dict[float, float] = {}
        cvar_map: dict[float, float] = {}
        for a_lvl in all_alphas:
            q_val = float(np.quantile(cum_demand, a_lvl))
            tail_vals = cum_demand[cum_demand >= q_val - 1e-12]
            cvar_val = float(np.mean(tail_vals)) if len(tail_vals) > 0 else q_val
            var_map[a_lvl] = q_val
            cvar_map[a_lvl] = max(q_val, cvar_val)

        # Enforce exact monotonicity across quantile levels.
        var_90 = var_map[0.90]
        var_95 = max(var_90, var_map[0.95])
        var_99 = max(var_95, var_map[0.99])
        cvar_90 = max(var_90, cvar_map[0.90])
        cvar_95 = max(var_95, cvar_90, cvar_map[0.95])
        cvar_99 = max(var_99, cvar_95, cvar_map[0.99])
        var_a = var_map[eff_alpha]
        cvar_a = max(var_a, cvar_map[eff_alpha])

        # Rolling window peak demand across the full horizon H.
        win_len = max(1, min(int(window), h_full))
        if win_len == 1:
            peak_per_path = np.max(paths_mat, axis=1)
        elif win_len >= h_full:
            peak_per_path = np.sum(paths_mat, axis=1)
        else:
            csum = np.pad(np.cumsum(paths_mat, axis=1), ((0, 0), (1, 0)), mode="constant")
            rolling_sums = csum[:, win_len:] - csum[:, :-win_len]
            peak_per_path = np.max(rolling_sums, axis=1)

        peak_mean = float(np.mean(peak_per_path))
        peak_var = float(np.quantile(peak_per_path, eff_alpha))
        peak_tail = peak_per_path[peak_per_path >= peak_var - 1e-12]
        peak_cvar = float(np.mean(peak_tail)) if len(peak_tail) > 0 else peak_var

        if isinstance(threshold, Mapping):
            tau = float(threshold.get(tid_str, var_90))
        elif threshold is not None:
            tau = float(threshold)
        else:
            tau = var_90
        exceed_prob = float(np.mean(cum_demand > tau))
        shortfall_units = float(np.mean(np.maximum(0.0, cum_demand - tau)))

        # Compute trajectory scores if actuals_df (or oof_df) is provided.
        eval_ref = actuals_df if (actuals_df is not None and not actuals_df.empty) else None
        if eval_ref is not None:
            score_dict = evaluate_trajectory_paths(
                grp,
                eval_ref,
                ts_id_col=ts_id_col,
                date_col=dcol,
            )
        else:
            # Self-consistency dispersion scores around point trajectory when actuals are absent.
            if "yhat_point" in grp.columns:
                ref_df = (
                    grp[[ts_id_col, dcol, "yhat_point"]]
                    .drop_duplicates(subset=[ts_id_col, dcol])
                    .rename(columns={"yhat_point": "y"})
                )
            else:
                ref_df = pd.DataFrame(
                    grp.groupby([ts_id_col, dcol], as_index=False)[vcol].mean()
                ).rename(columns={vcol: "y"})
            score_dict = evaluate_trajectory_paths(
                grp,
                ref_df,
                ts_id_col=ts_id_col,
                date_col=dcol,
                target_col="y",
            )

        if amp_ratio >= 1.15 or ((cvar_95 - exp_cum) / max(abs(exp_cum), 1e-6) >= 0.35):
            verdict = "amplified_tail_risk"
        elif amp_ratio >= 1.03:
            verdict = "moderate_tail_risk"
        else:
            verdict = "nominal_tail_risk"

        row_dict: dict[str, Any] = {
            ts_id_col: tid_str,
            "model_type": str(m_name),
            "copula_type": copula_used,
            "n_paths": int(n_paths),
            "horizon": int(lt_steps),
            "window": int(win_len),
            "expected_cumulative_demand": exp_cum,
            "std_cumulative_demand": std_cum,
            "iid_std_cumulative_demand": iid_std,
            "copula_amplification_ratio": amp_ratio,
            "var_90": var_90,
            "cvar_90": cvar_90,
            "var_95": var_95,
            "cvar_95": cvar_95,
            "var_99": var_99,
            "cvar_99": cvar_99,
            "var_alpha": var_a,
            "cvar_alpha": cvar_a,
            "peak_window_mean": peak_mean,
            "peak_window_var": peak_var,
            "peak_window_cvar": max(peak_var, peak_cvar),
            "exceedance_prob": exceed_prob,
            "expected_shortfall_units": shortfall_units,
            "crps": float(score_dict["crps"]),
            "energy_score": float(score_dict["energy_score"]),
            "variogram_score": float(score_dict["variogram_score"]),
            "risk_verdict": verdict,
        }
        rows.append(row_dict)

    return pd.DataFrame(rows)


tail_risk_df = compute_tail_risk
summarize_trajectory_risk = compute_tail_risk


def plot_trajectories(
    trajectories_df: pd.DataFrame,
    *,
    tail_risk: pd.DataFrame | None = None,
    ts_id: str | None = None,
    max_spaghetti_paths: int = 40,
    ax: Any | None = None,
    title: str | None = None,
) -> Any:
    """Plot joint trajectory spaghetti fan chart and cumulative tail-risk markers.

    Args:
        trajectories_df: Output DataFrame from `sample_trajectories`.
        tail_risk: Optional output DataFrame from `compute_tail_risk`.
        ts_id: Optional series ID filter; defaults to the first series in ``trajectories_df``.
        max_spaghetti_paths: Maximum number of individual sample paths to overlay.
        ax: Optional existing matplotlib ``Axes``.
        title: Optional custom plot title.

    Returns:
        The matplotlib ``Axes`` containing the rendered trajectory fan chart.
    """
    import matplotlib.pyplot as plt

    if trajectories_df is None or trajectories_df.empty:
        raise DataError("trajectories_df is empty; nothing to plot")

    work = trajectories_df.copy()
    id_col = "ts_id" if "ts_id" in work.columns else work.columns[1]
    selected_id = str(ts_id) if ts_id is not None else str(work[id_col].iloc[0])
    sub = work[work[id_col].astype(str) == selected_id].copy()
    if sub.empty:
        sub = work.copy()

    dcol = (
        "forecast_date"
        if "forecast_date" in sub.columns
        else ("ds" if "ds" in sub.columns else "horizon_step")
    )
    vcol = "yhat_sample" if "yhat_sample" in sub.columns else "yhat"

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4.5))

    piv = sub.pivot_table(index="path_id", columns=dcol, values=vcol, aggfunc="first")
    piv = piv.reindex(columns=sorted(piv.columns))
    x_vals = list(piv.columns)
    mat = piv.to_numpy(dtype=float)

    n_show = min(int(max_spaghetti_paths), mat.shape[0])
    for idx in range(n_show):
        ax.plot(x_vals, mat[idx], color="#94a3b8", alpha=0.18, linewidth=0.8)

    q10 = np.quantile(mat, 0.10, axis=0)
    q50 = np.quantile(mat, 0.50, axis=0)
    q90 = np.quantile(mat, 0.90, axis=0)
    q99 = np.quantile(mat, 0.99, axis=0)

    ax.fill_between(x_vals, q10, q90, color="#3b82f6", alpha=0.25, label="80% Copula Band")
    ax.plot(x_vals, q50, color="#1d4ed8", linewidth=2.0, label="Median Trajectory")
    ax.plot(
        x_vals,
        q99,
        color="#dc2626",
        linestyle="--",
        linewidth=1.4,
        label="99th Percentile Envelope",
    )

    cop_name = str(trajectories_df.attrs.get("copula_type_selected", "copula"))
    subtitle = f" ({cop_name})"
    if tail_risk is not None and not tail_risk.empty and id_col in tail_risk.columns:
        tr_sub = tail_risk[tail_risk[id_col].astype(str) == selected_id]
        if not tr_sub.empty and "copula_amplification_ratio" in tr_sub.columns:
            amp = float(tr_sub["copula_amplification_ratio"].iloc[0])
            subtitle = f" ({cop_name}, amplification={amp:.2f}x)"

    ax.set_title(title or f"Joint Copula Trajectories — {selected_id}{subtitle}")
    ax.set_xlabel("Forecast Horizon")
    ax.set_ylabel("Forecast Value")
    ax.legend(loc="best")
    return ax
