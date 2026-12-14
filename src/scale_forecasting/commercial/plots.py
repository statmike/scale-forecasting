"""Clearance markdown schedule plotting helper."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .contracts import ClearanceOptimizationResult


def plot_clearance_schedule(
    result_or_df: ClearanceOptimizationResult | pd.DataFrame,
    *,
    ts_id: str | None = None,
    ax: Any = None,
    title: str | None = None,
) -> Any:
    """Plot the optimal markdown discount ladder, inventory depletion trajectory, and profit/space
    summary for a clearance optimization run.
    """
    import matplotlib.pyplot as plt

    if isinstance(result_or_df, ClearanceOptimizationResult):
        sched_df = result_or_df.schedule_df
        sum_df = result_or_df.summary_df
    elif isinstance(result_or_df, pd.DataFrame):
        stored = result_or_df.attrs.get("clearance_result")
        if isinstance(stored, ClearanceOptimizationResult):
            sched_df = stored.schedule_df
            sum_df = stored.summary_df
        elif "horizon_step" in result_or_df.columns:
            sched_df = result_or_df
            sum_df = pd.DataFrame()
        else:
            sched_df = pd.DataFrame()
            sum_df = result_or_df
    else:
        raise TypeError("result_or_df must be a ClearanceOptimizationResult or pandas DataFrame.")

    if ax is None:
        _, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        ax_left, ax_right = axes[0], axes[1]
    elif isinstance(ax, (Sequence, np.ndarray)) and len(ax) >= 2:
        ax_left, ax_right = ax[0], ax[1]
    else:
        ax_left = ax
        ax_right = None

    if not sched_df.empty:
        chosen_ts = (
            str(ts_id)
            if ts_id is not None and str(ts_id) in set(sched_df["ts_id"].astype(str))
            else str(sched_df["ts_id"].astype(str).iloc[0])
        )
        sub = sched_df[sched_df["ts_id"].astype(str) == chosen_ts].sort_values("horizon_step")
        steps = sub["horizon_step"].to_numpy(dtype=float)
        disc_pct = sub["optimal_discount_pct"].to_numpy(dtype=float) * 100.0
        rem_inv = sub["remaining_inventory"].to_numpy(dtype=float)

        ax_left.step(
            steps,
            disc_pct,
            where="post",
            color="#d93025",
            linewidth=2.2,
            label="Markdown Discount (%)",
        )
        ax_left.set_xlabel("Horizon Step")
        ax_left.set_ylabel("Markdown Discount (%)", color="#d93025")
        ax_left.set_ylim(bottom=-2.0, top=max(55.0, float(np.max(disc_pct)) + 8.0))
        ax_left.grid(True, linestyle="--", alpha=0.35)

        ax_inv = ax_left.twinx()
        ax_inv.plot(
            steps,
            rem_inv,
            color="#1a73e8",
            marker="o",
            markersize=4,
            linewidth=1.8,
            label="Remaining Inventory (units)",
        )
        ax_inv.set_ylabel("Remaining Inventory (units)", color="#1a73e8")
        if "is_expired_step" in sub.columns and sub["is_expired_step"].any():
            first_exp = int(sub.loc[sub["is_expired_step"], "horizon_step"].min())
            ax_left.axvline(
                first_exp - 0.5,
                color="#5f6368",
                linestyle=":",
                linewidth=1.5,
                label="Expiry Deadline",
            )
        ax_left.set_title(title or f"Clearance Ladder & Inventory Depletion ({chosen_ts})")

    if ax_right is not None and not sum_df.empty:
        skus = sum_df["ts_id"].astype(str).tolist()
        x = np.arange(len(skus))
        width = 0.36
        ax_right.bar(
            x - width / 2,
            sum_df["baseline_gross_profit"].to_numpy(dtype=float),
            width=width,
            color="#9aa0a6",
            label="Baseline Profit (0% Markdown)",
        )
        ax_right.bar(
            x + width / 2,
            sum_df["optimal_gross_profit"].to_numpy(dtype=float),
            width=width,
            color="#1e8e3e",
            label="Optimal Clearance Profit",
        )
        ax_right.set_xticks(x)
        ax_right.set_xticklabels(skus, rotation=20, ha="right")
        ax_right.set_ylabel("Net Profit ($)")
        ax_right.set_title("Baseline vs. Optimal Clearance Profit by SKU")
        ax_right.legend(loc="best", frameon=False)
        ax_right.grid(True, axis="y", linestyle="--", alpha=0.35)

    return ax_left
