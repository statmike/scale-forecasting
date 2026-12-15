"""Elasticity executive summary table and waterfall/decomposition plotting."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..errors import get_logger

_log = get_logger(__name__)


def summarize_promo_elasticity(decomp_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate row-level promo elasticity decomposition frame to one summary row per ``ts_id``."""
    summary_cols = [
        "ts_id",
        "promo_days",
        "mean_baseline_demand",
        "mean_causal_promo_lift",
        "mean_naive_ols_lift",
        "confounding_bias_pct",
        "total_gross_causal_lift",
        "total_adstock_effect",
        "total_halo_lift",
        "total_pull_forward_dip",
        "total_cannibalization_dip",
        "total_net_incremental_units",
        "net_to_gross_lift_ratio",
        "top_cannibal_ts_id",
        "cannibal_similarity_score",
        "top_halo_ts_id",
        "halo_similarity_score",
    ]
    if decomp_df is None or decomp_df.empty or "ts_id" not in decomp_df.columns:
        return pd.DataFrame(columns=summary_cols)

    rows: list[dict[str, Any]] = []
    for tid, grp in decomp_df.groupby("ts_id", sort=False):
        direct_lift = (
            grp["net_causal_lift"] - grp["adstock_effect"]
            if "adstock_effect" in grp.columns
            else grp["net_causal_lift"]
        )
        promo_mask = direct_lift > 1e-6
        n_promo = int(promo_mask.sum())
        mean_base = float(grp["baseline_demand"].mean())
        mean_causal = float(grp.loc[promo_mask, "net_causal_lift"].mean()) if n_promo > 0 else 0.0
        mean_ols = float(grp.loc[promo_mask, "naive_ols_lift"].mean()) if n_promo > 0 else 0.0
        bias_pct = (
            100.0 * (mean_ols - mean_causal) / max(1e-6, mean_causal) if mean_causal > 1e-6 else 0.0
        )
        tot_gross = float(grp["net_causal_lift"].sum())
        tot_adstock = float(grp["adstock_effect"].sum()) if "adstock_effect" in grp.columns else 0.0
        tot_halo = float(grp["halo_lift"].sum()) if "halo_lift" in grp.columns else 0.0
        tot_pf = float(grp["pull_forward_dip"].sum())
        tot_can = float(grp["cannibalization_dip"].sum())
        tot_net = float(grp["net_incremental_units"].sum())
        ratio = tot_net / max(1e-6, tot_gross) if tot_gross > 1e-6 else 0.0
        top_can_id = (
            grp["top_cannibal_ts_id"].iloc[0] if "top_cannibal_ts_id" in grp.columns else None
        )
        top_can_score = (
            float(grp["cannibal_similarity_score"].iloc[0])
            if "cannibal_similarity_score" in grp.columns
            else 0.0
        )
        top_halo_id = grp["top_halo_ts_id"].iloc[0] if "top_halo_ts_id" in grp.columns else None
        top_halo_score = (
            float(grp["halo_similarity_score"].iloc[0])
            if "halo_similarity_score" in grp.columns
            else 0.0
        )
        rows.append(
            {
                "ts_id": str(tid),
                "promo_days": n_promo,
                "mean_baseline_demand": round(mean_base, 4),
                "mean_causal_promo_lift": round(mean_causal, 4),
                "mean_naive_ols_lift": round(mean_ols, 4),
                "confounding_bias_pct": round(bias_pct, 2),
                "total_gross_causal_lift": round(tot_gross, 4),
                "total_adstock_effect": round(tot_adstock, 4),
                "total_halo_lift": round(tot_halo, 4),
                "total_pull_forward_dip": round(tot_pf, 4),
                "total_cannibalization_dip": round(tot_can, 4),
                "total_net_incremental_units": round(tot_net, 4),
                "net_to_gross_lift_ratio": round(ratio, 4),
                "top_cannibal_ts_id": top_can_id,
                "cannibal_similarity_score": round(top_can_score, 4),
                "top_halo_ts_id": top_halo_id,
                "halo_similarity_score": round(top_halo_score, 4),
            }
        )
    return pd.DataFrame(rows, columns=summary_cols)


def plot_promo_elasticity(
    decomp_df: pd.DataFrame,
    *,
    ts_id: str | None = None,
    ax: Any = None,
    title: str | None = None,
    figsize: tuple[float, float] = (12.0, 5.5),
) -> Any:
    """Plot baseline demand, causal promotional lift, pull-forward dip, and cannibalization dip."""
    import matplotlib.pyplot as plt

    _ = ax
    if decomp_df is None or decomp_df.empty:
        fig, ax_empty = plt.subplots(figsize=figsize)
        ax_empty.set_title(title or "Promo Elasticity Decomposition (empty)")
        return fig

    sub = decomp_df.copy()
    if ts_id is not None and "ts_id" in sub.columns:
        matched = sub[sub["ts_id"].astype(str) == str(ts_id)].copy()
        if matched.empty:
            matched = sub[sub["ts_id"].astype(str).str.lower() == str(ts_id).lower()].copy()
        if matched.empty:
            first_id = str(sub["ts_id"].iloc[0])
            matched = sub[sub["ts_id"].astype(str) == first_id].copy()
            ts_id = first_id
        sub = matched
    elif "ts_id" in sub.columns:
        first_id = str(sub["ts_id"].iloc[0])
        sub = sub[sub["ts_id"].astype(str) == first_id].copy()
        ts_id = first_id

    sub = sub.sort_values("ds").reset_index(drop=True)
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [1.6, 1.0]}
    )

    ax_top.plot(sub["ds"], sub["y"], label="Observed Demand (y)", color="#1f2937", linewidth=1.4)
    ax_top.plot(
        sub["ds"],
        sub["baseline_demand"],
        label="DML Structural Baseline g0(W)",
        color="#2563eb",
        linestyle="--",
        linewidth=1.5,
    )
    ax_top.set_ylabel("Units")
    ax_top.set_title(title or f"Double-ML Promo Elasticity Decomposition — {ts_id or 'Panel'}")
    ax_top.legend(loc="upper left")
    ax_top.grid(True, alpha=0.25)

    ax_bot.bar(
        sub["ds"],
        sub["net_causal_lift"],
        label="Net Causal Promo Lift (+)",
        color="#16a34a",
        alpha=0.8,
    )
    if "halo_lift" in sub.columns and float(sub["halo_lift"].max()) > 1e-6:
        ax_bot.bar(
            sub["ds"],
            sub["halo_lift"],
            bottom=sub["net_causal_lift"],
            label="Complementary Halo Lift (+)",
            color="#0284c7",
            alpha=0.8,
        )
    ax_bot.bar(
        sub["ds"],
        sub["pull_forward_dip"],
        label="Post-Promo Pull-Forward Dip (-)",
        color="#dc2626",
        alpha=0.8,
    )
    ax_bot.bar(
        sub["ds"],
        sub["cannibalization_dip"],
        bottom=sub["pull_forward_dip"],
        label="Cross-SKU Cannibalization Dip (-)",
        color="#d97706",
        alpha=0.8,
    )
    ax_bot.axhline(0.0, color="#6b7280", linewidth=0.8)
    ax_bot.set_ylabel("Incremental Units")
    ax_bot.set_xlabel("Date")
    ax_bot.legend(loc="upper left")
    ax_bot.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig
