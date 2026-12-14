"""Goal-seek executive summary table and diagnostic plot helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..errors import DataError, get_logger
from ..reconciliation import (
    TOTAL_NODE_ID,
)
from .contracts import GoalSeekResult

_log = get_logger(__name__)


def summarize_goal_seek(
    goal_seek_df: pd.DataFrame | GoalSeekResult,
    *,
    ts_id_col: str = "ts_id",
) -> pd.DataFrame:
    """Aggregate per-series goal-seek allocations across the forecast horizon (pure)."""
    if isinstance(goal_seek_df, GoalSeekResult):
        goal_seek_df = goal_seek_df.allocations
    if goal_seek_df is None or goal_seek_df.empty:
        return pd.DataFrame(
            columns=[
                ts_id_col,
                "model_type",
                "baseline_total_units",
                "allocated_total_units",
                "y_allocated_sum",
                "delta_units",
                "delta_pct",
                "allocation_weight",
                "constraint_status",
            ]
        )

    id_col = ts_id_col if ts_id_col in goal_seek_df.columns else "ts_id"
    rows: list[dict[str, Any]] = []
    for tid, grp in goal_seek_df.groupby(id_col, sort=False):
        b_tot = float(grp["baseline_yhat"].sum())
        a_tot = float(grp["allocated_yhat"].sum())
        d_u = a_tot - b_tot
        d_pct = (100.0 * d_u / abs(b_tot)) if abs(b_tot) > 1e-12 else 0.0
        statuses = (
            set(grp["constraint_status"].astype(str).tolist())
            if "constraint_status" in grp.columns
            else {"FREE"}
        )
        if "LOCKED" in statuses:
            dom_status = "LOCKED"
        elif "AT_CAP" in statuses:
            dom_status = "AT_CAP"
        elif "AT_FLOOR" in statuses:
            dom_status = "AT_FLOOR"
        else:
            dom_status = "FREE"

        rec: dict[str, Any] = {
            id_col: str(tid),
            "model_type": str(grp["model_type"].iloc[0])
            if "model_type" in grp.columns
            else "default",
            "baseline_total_units": b_tot,
            "allocated_total_units": a_tot,
            "y_allocated_sum": a_tot,
            "baseline_yhat": b_tot,
            "allocated_yhat": a_tot,
            "delta_units": d_u,
            "delta_yhat": d_u,
            "delta_pct": d_pct,
            "allocation_weight": float(grp["allocation_weight"].mean())
            if "allocation_weight" in grp.columns
            else 0.0,
            "constraint_status": dom_status,
        }
        if "baseline_revenue" in grp.columns and "allocated_revenue" in grp.columns:
            b_rev = float(grp["baseline_revenue"].sum())
            a_rev = float(grp["allocated_revenue"].sum())
            rec["baseline_revenue"] = b_rev
            rec["allocated_revenue"] = a_rev
            rec["revenue_delta"] = a_rev - b_rev
            rec["delta_revenue"] = a_rev - b_rev
        if "baseline_gross_margin" in grp.columns and "allocated_gross_margin" in grp.columns:
            b_gm = float(grp["baseline_gross_margin"].sum())
            a_gm = float(grp["allocated_gross_margin"].sum())
            rec["baseline_gross_margin"] = b_gm
            rec["allocated_gross_margin"] = a_gm
            rec["gross_margin_delta"] = a_gm - b_gm
            rec["delta_gross_margin"] = a_gm - b_gm
        if "delta_reorder_point" in grp.columns:
            rec["baseline_reorder_point"] = float(grp["baseline_reorder_point"].iloc[0])
            rec["allocated_reorder_point"] = float(grp["allocated_reorder_point"].iloc[0])
            rec["delta_reorder_point"] = float(grp["delta_reorder_point"].iloc[0])
            rec["baseline_safety_stock"] = float(grp["baseline_safety_stock"].iloc[0])
            rec["allocated_safety_stock"] = float(grp["allocated_safety_stock"].iloc[0])
            rec["delta_safety_stock"] = float(grp["delta_safety_stock"].iloc[0])
            rec["baseline_order_qty"] = float(grp["baseline_order_qty"].iloc[0])
            rec["allocated_order_qty"] = float(grp["allocated_order_qty"].iloc[0])
            rec["delta_order_qty"] = float(grp["delta_order_qty"].iloc[0])
        rows.append(rec)

    return pd.DataFrame.from_records(rows)


def plot_goal_seek(
    goal_seek_df: pd.DataFrame | GoalSeekResult,
    *,
    ts_id: str | None = None,
    top_n: int = 10,
    ax: Any = None,
    title: str | None = None,
) -> Any:
    """Plot baseline vs. goal-seek allocated forecasts (bar summary or single-series trajectory)."""
    import matplotlib.pyplot as plt

    if isinstance(goal_seek_df, GoalSeekResult):
        goal_seek_df = goal_seek_df.allocations
    if goal_seek_df is None or goal_seek_df.empty:
        raise DataError("plot_goal_seek requires a non-empty goal_seek_df DataFrame")

    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        created_fig = True
    else:
        fig = ax.figure

    id_col = "ts_id" if "ts_id" in goal_seek_df.columns else goal_seek_df.columns[0]
    dcol = (
        "ds"
        if "ds" in goal_seek_df.columns
        else ("forecast_date" if "forecast_date" in goal_seek_df.columns else None)
    )

    unique_ids = goal_seek_df[id_col].astype(str).unique().tolist()
    if ts_id is not None or len(unique_ids) == 1:
        target_id = str(ts_id) if ts_id is not None else unique_ids[0]
        sub = goal_seek_df[goal_seek_df[id_col].astype(str) == target_id].copy()
        if sub.empty:
            raise DataError(f"ts_id='{target_id}' not found in goal_seek_df")
        x_vals: Any
        if dcol is not None:
            sub = sub.sort_values(dcol, kind="mergesort")
            x_vals = sub[dcol]
        else:
            x_vals = np.arange(len(sub))

        ax.plot(
            x_vals,
            sub["baseline_yhat"],
            label="Baseline Forecast",
            linestyle="--",
            color="#64748b",
            linewidth=1.8,
        )
        ax.plot(
            x_vals,
            sub["allocated_yhat"],
            label="Goal-Seek Allocated",
            color="#2563eb",
            linewidth=2.2,
        )
        if "yhat_lower" in sub.columns and "yhat_upper" in sub.columns:
            ax.fill_between(
                x_vals,
                sub["yhat_lower"].to_numpy(dtype=float),
                sub["yhat_upper"].to_numpy(dtype=float),
                color="#2563eb",
                alpha=0.15,
                label="Allocated 80% PI",
            )
        ax.set_title(title or f"Top-Down Goal-Seek Allocation — {target_id}")
        ax.set_ylabel("Forecast Units")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.25)
    else:
        summary = summarize_goal_seek(goal_seek_df, ts_id_col=id_col)
        non_total = summary[summary[id_col] != TOTAL_NODE_ID]
        if not non_total.empty:
            summary = non_total
        summary = summary.reindex(
            summary["delta_units"].abs().sort_values(ascending=False).index
        ).head(max(1, int(top_n)))

        y_pos = np.arange(len(summary))
        height = 0.36
        ax.barh(
            y_pos - height / 2,
            summary["baseline_total_units"],
            height=height,
            label="Baseline Total",
            color="#94a3b8",
        )
        ax.barh(
            y_pos + height / 2,
            summary["allocated_total_units"],
            height=height,
            label="Allocated Total",
            color="#2563eb",
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(summary[id_col].tolist())
        ax.invert_yaxis()
        ax.set_xlabel("Horizon Total Units")
        ax.set_title(title or "Top-Down Goal-Seek Disaggregation across Series")
        ax.legend(loc="best")
        ax.grid(True, axis="x", alpha=0.25)

    if created_fig:
        fig.tight_layout()
    return fig
