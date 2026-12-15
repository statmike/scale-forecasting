"""Scenario optimization columns, exception, and ScenarioOptimizationResult."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pandas as pd

from ..errors import ConfigError, get_logger

_log = get_logger(__name__)


SCENARIO_OPTIMIZATION_COLUMNS: tuple[str, ...] = (
    "ts_id",
    "model_type",
    "ds",
    "forecast_date",
    "horizon_step",
    "baseline_price",
    "optimal_price",
    "price",
    "price_change_pct",
    "baseline_promo",
    "optimal_promo",
    "promo",
    "baseline_yhat",
    "optimal_yhat",
    "yhat",
    "yhat_lower",
    "yhat_upper",
    "delta_yhat",
    "delta_pct",
    "price_lift",
    "incremental_promo_lift",
    "pull_forward_dip",
    "pull_forward_effect",
    "cannibalization_effect",
    "cannibalization_dip",
    "net_incremental_units",
    "unit_cost",
    "baseline_revenue",
    "optimal_revenue",
    "scenario_revenue",
    "revenue_delta",
    "revenue_delta_pct",
    "baseline_gross_margin",
    "optimal_gross_margin",
    "scenario_gross_margin",
    "gross_margin_delta",
    "gross_margin_delta_pct",
    "margin_pct",
    "baseline_reorder_point",
    "optimal_reorder_point",
    "delta_reorder_point",
    "baseline_safety_stock",
    "optimal_safety_stock",
    "delta_safety_stock",
    "baseline_order_qty",
    "optimal_order_qty",
    "delta_order_qty",
)

SCENARIO_OPTIMIZATION_SUMMARY_COLUMNS: tuple[str, ...] = (
    "ts_id",
    "model_type",
    "horizon",
    "promo_days",
    "mean_baseline_price",
    "mean_optimal_price",
    "mean_price_change_pct",
    "baseline_total_units",
    "optimal_total_units",
    "delta_units",
    "delta_units_pct",
    "total_pull_forward_dip",
    "total_cannibalization_effect",
    "baseline_total_revenue",
    "optimal_total_revenue",
    "revenue_delta",
    "revenue_delta_pct",
    "baseline_total_gross_margin",
    "optimal_total_gross_margin",
    "gross_margin_delta",
    "gross_margin_delta_pct",
    "optimal_margin_pct",
    "delta_reorder_point",
    "delta_safety_stock",
    "delta_order_qty",
)


class _ScenarioOptimizerError(ConfigError, ValueError):
    """Scenario optimizer error inheriting from both `ConfigError` and `ValueError`."""


@dataclass(frozen=True)
class ScenarioOptimizationResult:
    """Container for prescriptive price and promotional calendar optimization results.

    Provides both structured attributes (``.schedule_df``, ``.summary_df``,
    ``.inventory_delta_df``, ``.optimal_objective_value``, ``.recommended_shocks``) and
    DataFrame-like delegation (``len(res)``, ``res["optimal_price"]``, ``res.columns``,
    ``res.head()``) for ergonomic interactive and programmatic use.
    """

    schedule_df: pd.DataFrame
    summary_df: pd.DataFrame
    inventory_delta_df: pd.DataFrame
    objective: str
    feasibility_status: str
    baseline_objective_value: float
    optimal_objective_value: float
    objective_improvement: float
    objective_improvement_pct: float
    baseline_total_units: float
    optimal_total_units: float
    delta_units_pct: float
    baseline_total_revenue: float
    optimal_total_revenue: float
    revenue_delta: float
    revenue_delta_pct: float
    baseline_total_gross_margin: float
    optimal_total_gross_margin: float
    gross_margin_delta: float
    gross_margin_delta_pct: float
    cvar_profit: float
    baseline_cvar_profit: float
    promo_budget_used: float
    coherence_max_abs_error: float
    recommended_shocks: dict[str, Any]

    @property
    def dataframe(self) -> pd.DataFrame:
        """Return the step-level optimal schedule DataFrame (``self.schedule_df``)."""
        return self.schedule_df

    @property
    def df(self) -> pd.DataFrame:
        """Alias for ``self.schedule_df``."""
        return self.schedule_df

    @property
    def baseline_profit(self) -> float:
        """Alias for ``self.baseline_total_gross_margin``."""
        return float(self.baseline_total_gross_margin)

    @property
    def optimal_profit(self) -> float:
        """Alias for ``self.optimal_total_gross_margin``."""
        return float(self.optimal_total_gross_margin)

    @property
    def columns(self) -> pd.Index:
        """Delegate ``.columns`` to ``self.schedule_df``."""
        return self.schedule_df.columns

    @property
    def empty(self) -> bool:
        """Delegate ``.empty`` to ``self.schedule_df``."""
        return bool(self.schedule_df.empty)

    @property
    def shape(self) -> tuple[int, int]:
        """Delegate ``.shape`` to ``self.schedule_df``."""
        return self.schedule_df.shape

    @property
    def attrs(self) -> dict[Any, Any]:
        """Delegate ``.attrs`` to ``self.schedule_df.attrs``."""
        return self.schedule_df.attrs

    def __len__(self) -> int:
        return len(self.schedule_df)

    def __getitem__(self, key: Any) -> Any:
        return self.schedule_df[key]

    def __iter__(self) -> Iterator[Any]:
        return iter(self.schedule_df)

    def head(self, n: int = 5) -> pd.DataFrame:
        """Return the first ``n`` rows of ``self.schedule_df``."""
        return self.schedule_df.head(n)

    def tail(self, n: int = 5) -> pd.DataFrame:
        """Return the last ``n`` rows of ``self.schedule_df``."""
        return self.schedule_df.tail(n)

    def to_dict(self) -> dict[str, Any]:
        """Serialize scalar summary metrics and recommended shocks to a plain dictionary."""
        return {
            "objective": self.objective,
            "feasibility_status": self.feasibility_status,
            "baseline_objective_value": float(self.baseline_objective_value),
            "optimal_objective_value": float(self.optimal_objective_value),
            "objective_improvement": float(self.objective_improvement),
            "objective_improvement_pct": float(self.objective_improvement_pct),
            "baseline_total_units": float(self.baseline_total_units),
            "optimal_total_units": float(self.optimal_total_units),
            "delta_units_pct": float(self.delta_units_pct),
            "baseline_total_revenue": float(self.baseline_total_revenue),
            "optimal_total_revenue": float(self.optimal_total_revenue),
            "revenue_delta": float(self.revenue_delta),
            "revenue_delta_pct": float(self.revenue_delta_pct),
            "baseline_total_gross_margin": float(self.baseline_total_gross_margin),
            "optimal_total_gross_margin": float(self.optimal_total_gross_margin),
            "gross_margin_delta": float(self.gross_margin_delta),
            "gross_margin_delta_pct": float(self.gross_margin_delta_pct),
            "cvar_profit": float(self.cvar_profit),
            "baseline_cvar_profit": float(self.baseline_cvar_profit),
            "promo_budget_used": float(self.promo_budget_used),
            "coherence_max_abs_error": float(self.coherence_max_abs_error),
            "recommended_shocks": dict(self.recommended_shocks),
        }

    def summary_text(self) -> str:
        """Render a concise plain-English executive summary of the optimal prescription."""
        return (
            f"ScenarioOptimizationResult(objective={self.objective!r}, "
            f"status={self.feasibility_status!r}): "
            f"objective {self.baseline_objective_value:,.2f} -> "
            f"{self.optimal_objective_value:,.2f} "
            f"({self.objective_improvement:+,.2f}, {self.objective_improvement_pct:+.2f}%), "
            f"units {self.baseline_total_units:,.1f} -> {self.optimal_total_units:,.1f} "
            f"({self.delta_units_pct:+.2f}%), "
            f"revenue ${self.baseline_total_revenue:,.2f} -> ${self.optimal_total_revenue:,.2f} "
            f"({self.revenue_delta_pct:+.2f}%), "
            f"gross_margin ${self.baseline_total_gross_margin:,.2f} -> "
            f"${self.optimal_total_gross_margin:,.2f} ({self.gross_margin_delta_pct:+.2f}%), "
            f"CVaR=${self.cvar_profit:,.2f}, coherence_err={self.coherence_max_abs_error:.2e}"
        )


ScenarioOptimizerError = _ScenarioOptimizerError
