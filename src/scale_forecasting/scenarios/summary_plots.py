"""Scenario summary aggregation, margin curve comparison, and plotting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..errors import get_logger

_log = get_logger(__name__)


def summarize_scenarios(sim_df: pd.DataFrame) -> pd.DataFrame:
    """Roll up step-level `simulate_scenarios` output into horizon totals per
    ``(scenario, ts_id, model_type)``.
    """
    base_cols = [
        "scenario",
        "ts_id",
        "model_type",
        "n_steps",
        "baseline_units",
        "scenario_units",
        "delta_units",
        "delta_pct",
    ]
    rev_cols = [
        "baseline_revenue",
        "scenario_revenue",
        "revenue_delta",
        "revenue_delta_pct",
        "mean_implied_elasticity",
    ]
    gm_cols = [
        "baseline_gross_margin",
        "scenario_gross_margin",
        "gross_margin_delta",
        "gross_margin_delta_pct",
    ]
    inv_cols = [
        "baseline_reorder_point",
        "scenario_reorder_point",
        "delta_reorder_point",
        "reorder_point_delta",
        "baseline_safety_stock",
        "scenario_safety_stock",
        "delta_safety_stock",
        "safety_stock_delta",
        "baseline_order_qty",
        "scenario_order_qty",
        "delta_order_qty",
        "recommended_order_qty_delta",
    ]
    if sim_df is None or sim_df.empty:
        return pd.DataFrame(columns=base_cols)

    has_rev = "scenario_revenue" in sim_df.columns
    has_gm = "scenario_gross_margin" in sim_df.columns
    has_inv = "scenario_reorder_point" in sim_df.columns
    records: list[dict[str, Any]] = []
    for (scen, tid, mtype), grp in sim_df.groupby(["scenario", "ts_id", "model_type"], sort=False):
        b_u = float(pd.to_numeric(grp["baseline_yhat"], errors="coerce").sum())
        s_u = float(pd.to_numeric(grp["yhat"], errors="coerce").sum())
        d_u = s_u - b_u
        d_pct = (d_u / abs(b_u)) if abs(b_u) > 1e-12 else 0.0
        rec: dict[str, Any] = {
            "scenario": str(scen),
            "ts_id": str(tid),
            "model_type": str(mtype),
            "n_steps": len(grp),
            "baseline_units": b_u,
            "scenario_units": s_u,
            "delta_units": d_u,
            "delta_pct": d_pct,
        }
        if has_rev:
            b_r = float(pd.to_numeric(grp["baseline_revenue"], errors="coerce").sum())
            s_r = float(pd.to_numeric(grp["scenario_revenue"], errors="coerce").sum())
            d_r = s_r - b_r
            r_pct = (d_r / abs(b_r)) if abs(b_r) > 1e-12 else 0.0
            el_vals = pd.to_numeric(grp["implied_elasticity"], errors="coerce").dropna()
            finite_el = el_vals[np.isfinite(el_vals)]
            rec.update(
                {
                    "baseline_revenue": b_r,
                    "scenario_revenue": s_r,
                    "revenue_delta": d_r,
                    "revenue_delta_pct": r_pct,
                    "mean_implied_elasticity": (
                        float(finite_el.mean()) if not finite_el.empty else float("nan")
                    ),
                }
            )
        if has_gm:
            b_gm = float(pd.to_numeric(grp["baseline_gross_margin"], errors="coerce").sum())
            s_gm = float(pd.to_numeric(grp["scenario_gross_margin"], errors="coerce").sum())
            d_gm = s_gm - b_gm
            gm_pct = (d_gm / abs(b_gm)) if abs(b_gm) > 1e-12 else 0.0
            rec.update(
                {
                    "baseline_gross_margin": b_gm,
                    "scenario_gross_margin": s_gm,
                    "gross_margin_delta": d_gm,
                    "gross_margin_delta_pct": gm_pct,
                }
            )
        if has_inv:
            first_row = grp.iloc[0]
            for ic in inv_cols:
                if ic in first_row:
                    rec[ic] = float(first_row[ic])
                elif ic == "reorder_point_delta" and "delta_reorder_point" in first_row:
                    rec[ic] = float(first_row["delta_reorder_point"])
                elif ic == "safety_stock_delta" and "delta_safety_stock" in first_row:
                    rec[ic] = float(first_row["delta_safety_stock"])
                elif ic == "recommended_order_qty_delta" and "delta_order_qty" in first_row:
                    rec[ic] = float(first_row["delta_order_qty"])
                else:
                    rec[ic] = 0.0
        records.append(rec)

    cols = (
        base_cols
        + (rev_cols if has_rev else [])
        + (gm_cols if has_gm else [])
        + (inv_cols if has_inv else [])
    )
    return pd.DataFrame.from_records(records, columns=cols)


def compare_scenario_margin_curves(
    sim_df: pd.DataFrame,
    *,
    ts_id: str | None = None,
    model_type: str | None = None,
) -> pd.DataFrame:
    """Compare counterfactual scenarios ranked by gross-margin delta (or revenue/unit delta).

    Wraps :func:`summarize_scenarios` and sorts candidate scenarios descending by
    ``gross_margin_delta`` (when ``unit_cost`` was supplied), ``revenue_delta`` (when price
    is present), or ``delta_units``.
    """
    summary = summarize_scenarios(sim_df)
    if summary.empty:
        return summary
    if ts_id is not None and "ts_id" in summary.columns:
        summary = summary[summary["ts_id"].astype(str) == str(ts_id)].copy()
    if model_type is not None and "model_type" in summary.columns:
        summary = summary[summary["model_type"].astype(str) == str(model_type)].copy()
    sort_col = (
        "gross_margin_delta"
        if "gross_margin_delta" in summary.columns
        else ("revenue_delta" if "revenue_delta" in summary.columns else "delta_units")
    )
    if sort_col in summary.columns:
        summary = summary.sort_values(sort_col, ascending=False).reset_index(drop=True)
    return summary


def plot_scenarios(
    sim_df: pd.DataFrame,
    *,
    ts_id: str | None = None,
    model_type: str | None = None,
    show_revenue: bool = False,
    show_gross_margin: bool = False,
    ax: Any = None,
    title: str | None = None,
) -> Any:
    """Plot baseline vs. counterfactual scenario forecast trajectories."""
    from ..errors import require_extra

    require_extra("notebook", purpose="Plotting scenario simulations")
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))
    if sim_df is None or sim_df.empty:
        ax.set_title(title or "Scenario Simulation (empty)")
        return ax

    sub = sim_df.copy()
    chosen_ts = ts_id or str(sub["ts_id"].iloc[0])
    sub = sub[sub["ts_id"].astype(str) == str(chosen_ts)]
    if sub.empty:
        ax.set_title(title or f"Scenario Simulation ({chosen_ts}: no rows)")
        return ax
    chosen_model = model_type or str(sub["model_type"].iloc[0])
    sub = sub[sub["model_type"].astype(str) == str(chosen_model)]

    if show_gross_margin and "scenario_gross_margin" in sub.columns:
        val_col = "scenario_gross_margin"
        y_label = "Gross Margin"
    elif show_revenue and "scenario_revenue" in sub.columns:
        val_col = "scenario_revenue"
        y_label = "Revenue"
    else:
        val_col = "yhat"
        y_label = "Forecast Units (yhat)"

    for scen, grp in sub.groupby("scenario", sort=False):
        ordered = grp.sort_values("ds")
        style = "--" if scen == "baseline" else "-"
        lw = 2.2 if scen == "baseline" else 1.8
        ax.plot(ordered["ds"], ordered[val_col], linestyle=style, linewidth=lw, label=str(scen))
        if val_col == "yhat" and scen == "baseline":
            ax.fill_between(
                ordered["ds"],
                ordered["yhat_lower"],
                ordered["yhat_upper"],
                alpha=0.15,
                label="baseline 80% PI",
            )

    ax.set_xlabel("Forecast Date")
    ax.set_ylabel(y_label)
    ax.set_title(title or f"What-If Scenarios — {chosen_ts} ({chosen_model})")
    ax.legend(loc="best", frameon=True)
    ax.grid(alpha=0.25)
    return ax
