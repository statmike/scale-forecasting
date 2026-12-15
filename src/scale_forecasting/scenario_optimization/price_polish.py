"""Phase 2 SLSQP continuous price polishing and plotting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..errors import get_logger, require_extra
from ..reconciliation import TOTAL_NODE_ID
from .contracts import ScenarioOptimizationResult

_log = get_logger(__name__)


def _polish_prices_slsqp(
    *,
    init_rel_p: np.ndarray,
    fixed_promo: np.ndarray,
    price_bounds_per_sku: list[tuple[float, float]],
    evaluate_fn: Any,
    min_margin_pct: float | None,
    min_gross_margin: float | None,
    min_total_units: float | None,
    max_total_units: float | None,
) -> np.ndarray:
    """Refine continuous relative prices via `scipy.optimize.minimize(..., method="SLSQP")`."""
    n_bottom, h_steps = init_rel_p.shape
    x0 = init_rel_p.reshape(-1).copy()
    bounds_list: list[tuple[float, float]] = []
    for i in range(n_bottom):
        lo_i, hi_i = price_bounds_per_sku[i]
        for _ in range(h_steps):
            bounds_list.append((lo_i, hi_i))

    def _obj(x_vec: np.ndarray) -> float:
        rp = x_vec.reshape(n_bottom, h_steps)
        ev = evaluate_fn(rp, fixed_promo)
        return -float(ev["obj_val"])

    slsqp_constraints: list[dict[str, Any]] = []
    if min_margin_pct is not None:
        m_floor = float(min_margin_pct)
        slsqp_constraints.append(
            {
                "type": "ineq",
                "fun": lambda x_vec: (
                    float(evaluate_fn(x_vec.reshape(n_bottom, h_steps), fixed_promo)["margin_pct"])
                    - m_floor
                ),
            }
        )
    if min_gross_margin is not None:
        gm_floor = float(min_gross_margin)
        slsqp_constraints.append(
            {
                "type": "ineq",
                "fun": lambda x_vec: (
                    float(evaluate_fn(x_vec.reshape(n_bottom, h_steps), fixed_promo)["tot_gm"])
                    - gm_floor
                ),
            }
        )
    if min_total_units is not None:
        u_floor = float(min_total_units)
        slsqp_constraints.append(
            {
                "type": "ineq",
                "fun": lambda x_vec: (
                    float(evaluate_fn(x_vec.reshape(n_bottom, h_steps), fixed_promo)["tot_units"])
                    - u_floor
                ),
            }
        )
    if max_total_units is not None:
        u_cap = float(max_total_units)
        slsqp_constraints.append(
            {
                "type": "ineq",
                "fun": lambda x_vec: (
                    u_cap
                    - float(evaluate_fn(x_vec.reshape(n_bottom, h_steps), fixed_promo)["tot_units"])
                ),
            }
        )

    res = minimize(
        _obj,
        x0,
        method="SLSQP",
        bounds=bounds_list,
        constraints=slsqp_constraints,
        options={"ftol": 1e-8, "maxiter": 80},
    )
    if res.success and res.x is not None:
        return np.asarray(res.x, dtype=float).reshape(n_bottom, h_steps)
    return init_rel_p


def plot_optimal_scenario(
    result_or_df: ScenarioOptimizationResult | pd.DataFrame,
    *,
    ts_id: str | None = None,
    ax: Any = None,
    title: str | None = None,
) -> Any:
    """Plot Baseline vs. Optimal Scenario Demand, Price Schedule, and Promotional Pulses."""
    require_extra("notebook", purpose="Plotting optimal scenario schedule")
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))

    sched_df = (
        result_or_df.schedule_df
        if isinstance(result_or_df, ScenarioOptimizationResult)
        else result_or_df
    )
    if sched_df is None or sched_df.empty:
        ax.set_title(title or "Optimal Scenario Schedule (no rows)")
        return ax

    sub = sched_df.copy()
    if ts_id is not None and "ts_id" in sub.columns:
        sub = sub[sub["ts_id"].astype(str) == str(ts_id)].copy()
    elif "ts_id" in sub.columns:
        all_ids = [str(x) for x in sub["ts_id"].drop_duplicates().tolist()]
        chosen_id = TOTAL_NODE_ID if TOTAL_NODE_ID in all_ids else all_ids[0]
        sub = sub[sub["ts_id"].astype(str) == chosen_id].copy()

    if sub.empty:
        ax.set_title(title or "Optimal Scenario Schedule (empty selection)")
        return ax

    dt_col = "ds" if "ds" in sub.columns else "forecast_date"
    sub = sub.sort_values(dt_col)
    x_dates = pd.to_datetime(sub[dt_col])
    base_y = sub["baseline_yhat"].to_numpy(dtype=float)
    opt_y = sub["optimal_yhat"].to_numpy(dtype=float)

    ax.plot(
        x_dates, base_y, linestyle="--", linewidth=1.8, color="#64748b", label="Baseline Demand"
    )
    ax.plot(
        x_dates, opt_y, marker="o", linewidth=2.2, color="#2563eb", label="Optimal Scenario Demand"
    )

    if "optimal_promo" in sub.columns:
        promo_mask = sub["optimal_promo"].to_numpy(dtype=float) >= 0.5
        if promo_mask.any():
            ax.scatter(
                x_dates[promo_mask],
                opt_y[promo_mask],
                color="#dc2626",
                s=65,
                zorder=5,
                label="Active Promo Pulse",
            )

    if isinstance(result_or_df, ScenarioOptimizationResult):
        default_title = (
            f"Prescriptive Scenario Optimization ({result_or_df.objective}: "
            f"{result_or_df.objective_improvement_pct:+.1f}% Lift)"
        )
    else:
        default_title = "Prescriptive Scenario Schedule: Baseline vs. Optimal Demand"

    ax.set_xlabel("Date")
    ax.set_ylabel("Forecast Demand (Units)")
    ax.set_title(title or default_title)
    ax.legend(loc="best", frameon=True)
    ax.grid(True, alpha=0.25)
    return ax


polish_prices_slsqp = _polish_prices_slsqp
