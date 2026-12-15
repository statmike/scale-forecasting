"""Efficient budget/service-level frontier sweep and plotting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..errors import require_extra
from .policy_inputs import extract_predictions_and_oof as _extract_predictions_and_oof
from .portfolio import optimize_inventory_portfolio


def compute_inventory_frontier(
    predictions_df: pd.DataFrame,
    oof_df: pd.DataFrame | None = None,
    *,
    budgets: list[float] | np.ndarray | None = None,
    n_points: int = 8,
    **kwargs: Any,
) -> pd.DataFrame:
    """Evaluate portfolio replenishment policies across a working-capital budget grid.

    Returns a tidy Pareto efficiency frontier DataFrame with columns:
    ``["budget_cap", "total_order_spend", "total_order_volume", "total_order_units",
    "portfolio_fill_rate", "total_expected_cost", "shadow_price_budget", "binding_constraint"]``.
    """
    kw = dict(kwargs)
    kw.pop("max_budget", None)
    unconstrained = optimize_inventory_portfolio(
        predictions_df, oof_df=oof_df, max_budget=None, **kw
    )
    if unconstrained.empty:
        return pd.DataFrame(
            columns=[
                "budget_cap",
                "total_order_spend",
                "total_order_volume",
                "total_order_units",
                "portfolio_fill_rate",
                "total_expected_cost",
                "shadow_price_budget",
                "binding_constraint",
            ]
        )

    max_spend = max(float(unconstrained["order_spend"].sum()), 1.0)
    if budgets is None:
        pts = max(2, int(n_points))
        budget_grid = np.linspace(0.20 * max_spend, 1.05 * max_spend, pts)
    else:
        budget_grid = np.asarray(budgets, dtype=float)

    records: list[dict[str, Any]] = []
    for b_cap in budget_grid:
        pol = optimize_inventory_portfolio(
            predictions_df,
            oof_df=oof_df,
            max_budget=float(b_cap),
            **kw,
        )
        summary = pol.attrs.get("portfolio_summary", {})
        records.append(
            {
                "budget_cap": float(b_cap),
                "total_order_spend": float(
                    summary.get("total_order_spend", pol["order_spend"].sum())
                ),
                "total_order_volume": float(
                    summary.get("total_order_volume", pol["order_volume"].sum())
                ),
                "total_order_units": float(
                    summary.get("total_order_units", pol["recommended_order_qty"].sum())
                ),
                "portfolio_fill_rate": float(
                    summary.get("portfolio_fill_rate", pol["portfolio_fill_rate"].mean())
                ),
                "total_expected_cost": float(
                    summary.get("total_expected_cost", pol["expected_total_cost"].sum())
                ),
                "shadow_price_budget": float(
                    summary.get("shadow_price_budget", pol["shadow_price_budget"].iloc[0])
                ),
                "binding_constraint": str(
                    summary.get("binding_constraint", pol["binding_constraint"].iloc[0])
                ),
            }
        )
    return pd.DataFrame.from_records(records)


def plot_inventory_frontier(
    policy_or_predictions_df: pd.DataFrame,
    oof_df: pd.DataFrame | None = None,
    *,
    budgets: list[float] | np.ndarray | None = None,
    n_points: int = 8,
    max_rows: int = 15,
    ax: Any = None,
    title: str | None = None,
    **kwargs: Any,
) -> Any:
    """Plot the Portfolio Inventory Trade-off Frontier or Constrained vs. Unconstrained Allocation.

    Accepts either:
    - An already-computed portfolio policy DataFrame (from :func:`optimize_inventory_portfolio`),
    - A budget frontier DataFrame (from :func:`compute_inventory_frontier`), or
    - A forecast ``predictions_df`` DataFrame (evaluating :func:`compute_inventory_frontier`
      across ``n_points`` budget levels).
    """
    require_extra("notebook", purpose="Plotting portfolio inventory frontier")
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))

    df, resolved_oof = _extract_predictions_and_oof(policy_or_predictions_df, oof_df)
    if df is None or df.empty:
        ax.set_title(title or "Portfolio Inventory Frontier (no rows)")
        return ax

    # Case 1: Frontier table with `budget_cap` and `portfolio_fill_rate`
    if "budget_cap" in df.columns and "portfolio_fill_rate" in df.columns:
        frontier_df = df.sort_values("budget_cap")
        ax.plot(
            frontier_df["total_order_spend"].to_numpy(dtype=float),
            frontier_df["portfolio_fill_rate"].to_numpy(dtype=float) * 100.0,
            marker="o",
            linewidth=2.2,
            color="#2563eb",
            label="Portfolio Fill Rate (%)",
        )
        ax.set_xlabel("Total Order Spend ($)")
        ax.set_ylabel("Portfolio Fill Rate (%)")
        ax.set_title(title or "Working-Capital Budget vs. Portfolio Fill Rate Frontier")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", frameon=True)
        return ax

    # Case 2: Policy table from `optimize_inventory_portfolio`
    if "recommended_order_qty" in df.columns and "unconstrained_order_qty" in df.columns:
        sub = df.head(max(1, int(max_rows))).copy()
        labels = [f"{r.ts_id} ({r.model_type})" for r in sub.itertuples(index=False)]
        y_pos = np.arange(len(labels))
        q_unc = sub["unconstrained_order_qty"].to_numpy(dtype=float)
        q_opt = sub["recommended_order_qty"].to_numpy(dtype=float)
        height = 0.38
        ax.barh(
            y_pos - height / 2,
            q_unc,
            height=height,
            color="#94a3b8",
            alpha=0.85,
            label="Unconstrained Order Qty",
        )
        ax.barh(
            y_pos + height / 2,
            q_opt,
            height=height,
            color="#2563eb",
            alpha=0.90,
            label="Constrained Optimal Order Qty",
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel("Order Quantity (Units)")
        summary = df.attrs.get("portfolio_summary", {})
        lam_b = float(summary.get("shadow_price_budget", sub["shadow_price_budget"].iloc[0]))
        fill_r = float(summary.get("portfolio_fill_rate", sub["portfolio_fill_rate"].iloc[0]))
        default_title = (
            f"Portfolio Inventory Allocation (Fill Rate={fill_r * 100:.1f}%, λ_budget={lam_b:.3f})"
        )
        ax.set_title(title or default_title)
        ax.legend(loc="best", frameon=True)
        ax.grid(axis="x", alpha=0.25)
        return ax

    # Case 3: Raw predictions DataFrame -> compute and plot Pareto frontier
    frontier_df = compute_inventory_frontier(
        df,
        oof_df=resolved_oof,
        budgets=budgets,
        n_points=n_points,
        **kwargs,
    )
    return plot_inventory_frontier(frontier_df, ax=ax, title=title)
