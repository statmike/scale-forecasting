"""PlaygroundRun single-model offline experiment result with workbench methods."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from ..config import RunConfig
from ..workbench import PlaygroundWorkbenchMixin
from ..worker import CellResult
from .catalog import build_config
from .catalog import resolve_pg_panel as _resolve_pg_panel


@dataclass(frozen=True)
class PlaygroundRun(PlaygroundWorkbenchMixin):
    """One model run on one series — the CellResult plus the series it ran on."""

    result: CellResult
    series: pd.DataFrame
    backtest: bool
    panel_df: pd.DataFrame | None = None

    @property
    def _config(self) -> RunConfig:  # type: ignore[override]
        return build_config(
            self.result.model_type,
            horizon=len(self.result.predictions) or 14,
            backtest=self.backtest,
        )

    def _wb_default_ts_id(self) -> str | None:
        return self.result.ts_id

    def _resolve_similarity_panel(
        self,
        data: pd.DataFrame | None = None,
        run_id: str | None = None,
    ) -> pd.DataFrame:
        _ = run_id
        return _resolve_pg_panel(self.series, self.panel_df, data)

    @property
    def predictions(self) -> pd.DataFrame:
        """Convenience alias for ``self.result.predictions``."""
        return self.result.predictions

    @property
    def oof(self) -> pd.DataFrame:
        """Convenience alias for ``self.result.oof``."""
        return self.result.oof  # type: ignore[return-value]

    def horizon_decay_df(self, *, metric: str = "wape") -> pd.DataFrame:
        """Compute lead-time error decay across horizon steps for this run's backtest OOF."""
        from ..diagnostics import compute_horizon_decay

        if self.result.oof is None or self.result.oof.empty:
            return compute_horizon_decay(pd.DataFrame(), metric=metric)
        oof = self.result.oof.assign(ts_id=self.result.ts_id, model_type=self.result.model_type)
        return compute_horizon_decay(oof, metric=metric)

    def bias_report_df(self) -> pd.DataFrame:
        """Compute directional bias and Trigg Tracking Signal for this run's backtest OOF."""
        from ..diagnostics import compute_bias_report

        if self.result.oof is None or self.result.oof.empty:
            return compute_bias_report(pd.DataFrame())
        oof = self.result.oof.assign(ts_id=self.result.ts_id, model_type=self.result.model_type)
        return compute_bias_report(oof)

    def bias_df(self) -> pd.DataFrame:
        """Alias for :meth:`bias_report_df` matching ``Forecaster.bias_df()``."""
        return self.bias_report_df()

    def rollup_time(self, freq: str = "W", *, level: float = 0.80) -> pd.DataFrame:
        """Aggregate this run's future predictions to coarser calendar buckets with AR(1) bounds."""
        from ..diagnostics import rollup_time

        preds = self.result.predictions.assign(
            ts_id=self.result.ts_id, model_type=self.result.model_type
        )
        oof = (
            self.result.oof.assign(ts_id=self.result.ts_id, model_type=self.result.model_type)
            if self.result.oof is not None and not self.result.oof.empty
            else None
        )
        return rollup_time(preds, freq=freq, oof_df=oof, level=level)

    def inventory_policy_df(
        self,
        *,
        inventory_df: pd.DataFrame | dict[str, dict[str, Any]] | None = None,
        lead_time: float = 7.0,
        lead_time_std: float = 0.0,
        review_period: float = 0.0,
        service_level: float | None = 0.95,
        fill_rate: float | None = None,
        on_hand: float = 0.0,
        on_order: float = 0.0,
        backorders: float = 0.0,
        holding_cost: float = 1.0,
        stockout_cost: float = 9.0,
        min_order_qty: float = 0.0,
        order_multiple: float = 0.0,
        max_budget: float | None = None,
        max_volume: float | None = None,
        max_total_units: float | None = None,
        target_portfolio_fill_rate: float | None = None,
        unit_cost: float | dict[str, float] | str = 1.0,
        unit_volume: float | dict[str, float] | str = 1.0,
        vendor_moq: float | dict[str, float] | None = None,
        uncertainty_source: str = "ar1",
        trajectories_df: pd.DataFrame | None = None,
        copula_paths: pd.DataFrame | None = None,
        copula_type: str = "gaussian",
        n_paths: int = 300,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Translate this run's calibrated forecasts into an operational inventory policy."""
        if (
            max_budget is not None
            or max_volume is not None
            or max_total_units is not None
            or target_portfolio_fill_rate is not None
            or vendor_moq is not None
            or uncertainty_source == "copula"
            or trajectories_df is not None
            or copula_paths is not None
        ):
            out = self.optimize_inventory_df(
                inventory_df=inventory_df,
                trajectories_df=trajectories_df,
                copula_paths=copula_paths,
                lead_time=lead_time,
                lead_time_std=lead_time_std,
                review_period=review_period,
                service_level=service_level,
                fill_rate=fill_rate,
                target_portfolio_fill_rate=target_portfolio_fill_rate,
                max_budget=max_budget,
                max_volume=max_volume,
                max_total_units=max_total_units,
                holding_cost=holding_cost,
                stockout_cost=stockout_cost,
                unit_cost=unit_cost,
                unit_volume=unit_volume,
                min_order_qty=min_order_qty,
                order_multiple=order_multiple,
                vendor_moq=vendor_moq,
                on_hand=on_hand,
                on_order=on_order,
                backorders=backorders,
                uncertainty_source=uncertainty_source,
                copula_type=copula_type,
                n_paths=n_paths,
                seed=seed,
                return_result=False,
            )
            if not (isinstance(out, pd.DataFrame)):
                raise TypeError("Expected isinstance(out, pd.DataFrame)")
            return out

        from ..diagnostics import compute_inventory_policy

        preds = self.result.predictions.assign(
            ts_id=self.result.ts_id, model_type=self.result.model_type
        )
        oof = (
            self.result.oof.assign(ts_id=self.result.ts_id, model_type=self.result.model_type)
            if self.result.oof is not None and not self.result.oof.empty
            else None
        )
        return compute_inventory_policy(
            preds,
            oof_df=oof,
            inventory_df=inventory_df,
            lead_time=lead_time,
            lead_time_std=lead_time_std,
            review_period=review_period,
            service_level=service_level,
            fill_rate=fill_rate,
            on_hand=on_hand,
            on_order=on_order,
            backorders=backorders,
            holding_cost=holding_cost,
            stockout_cost=stockout_cost,
            min_order_qty=min_order_qty,
            order_multiple=order_multiple,
        )

    def plot_inventory_policy(
        self,
        *,
        inventory_df: pd.DataFrame | dict[str, dict[str, Any]] | None = None,
        lead_time: float = 7.0,
        lead_time_std: float = 0.0,
        review_period: float = 0.0,
        service_level: float | None = 0.95,
        fill_rate: float | None = None,
        on_hand: float = 0.0,
        on_order: float = 0.0,
        backorders: float = 0.0,
        holding_cost: float = 1.0,
        stockout_cost: float = 9.0,
        min_order_qty: float = 0.0,
        order_multiple: float = 0.0,
        max_budget: float | None = None,
        max_volume: float | None = None,
        max_total_units: float | None = None,
        target_portfolio_fill_rate: float | None = None,
        unit_cost: float | dict[str, float] | str = 1.0,
        unit_volume: float | dict[str, float] | str = 1.0,
        vendor_moq: float | dict[str, float] | None = None,
        uncertainty_source: str = "ar1",
        trajectories_df: pd.DataFrame | None = None,
        copula_paths: pd.DataFrame | None = None,
        copula_type: str = "gaussian",
        n_paths: int = 300,
        seed: int = 42,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot Reorder Point (`ROP`), Safety Stock (`SS`), and Order Quantity for this run."""
        from ..diagnostics import plot_inventory_policy

        df = self.inventory_policy_df(
            inventory_df=inventory_df,
            lead_time=lead_time,
            lead_time_std=lead_time_std,
            review_period=review_period,
            service_level=service_level,
            fill_rate=fill_rate,
            on_hand=on_hand,
            on_order=on_order,
            backorders=backorders,
            holding_cost=holding_cost,
            stockout_cost=stockout_cost,
            min_order_qty=min_order_qty,
            order_multiple=order_multiple,
            max_budget=max_budget,
            max_volume=max_volume,
            max_total_units=max_total_units,
            target_portfolio_fill_rate=target_portfolio_fill_rate,
            unit_cost=unit_cost,
            unit_volume=unit_volume,
            vendor_moq=vendor_moq,
            uncertainty_source=uncertainty_source,
            trajectories_df=trajectories_df,
            copula_paths=copula_paths,
            copula_type=copula_type,
            n_paths=n_paths,
            seed=seed,
        )
        return plot_inventory_policy(df, ax=ax, title=title)

    def simulate_scenarios(
        self,
        scenarios: dict[str, dict[str, Any]],
        *,
        price_col: str | None = None,
        unit_cost: float | str | dict[str, float] | None = None,
        reconcile: bool = True,
        include_inventory_impact: bool = False,
        lead_time: float = 7.0,
        lead_time_std: float = 0.0,
        service_level: float = 0.95,
        inventory_params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Run counterfactual future covariate scenarios on this single-series run."""
        from ..scenarios import simulate_scenarios

        fut_covs = [
            c for c in ("promo_flag", "price_index", "is_holiday") if c in self.series.columns
        ]
        cfg = build_config(
            self.result.model_type,
            horizon=len(self.result.predictions) or 14,
            backtest=self.backtest,
            future_covariates=fut_covs or None,
        )
        oof = (
            self.result.oof.assign(ts_id=self.result.ts_id, model_type=self.result.model_type)
            if self.result.oof is not None and not self.result.oof.empty
            else None
        )
        return simulate_scenarios(
            self.series,
            cfg,
            scenarios,
            models=[self.result.model_type],
            price_col=price_col,
            unit_cost=unit_cost,
            reconcile=reconcile,
            include_inventory_impact=include_inventory_impact,
            lead_time=lead_time,
            lead_time_std=lead_time_std,
            service_level=service_level,
            oof_df=oof,
            inventory_params=inventory_params,
        )

    def promo_elasticity_df(
        self,
        *,
        promo_col: str | None = None,
        price_col: str | None = None,
        confounders: list[str] | None = None,
        summary: bool = False,
        use_similarity_priors: bool = True,
        similarity_pooling: bool | None = None,
        similarity_weight: float | None = None,
        similarity_matrix: pd.DataFrame | Any = None,
        similarity_method: str = "hybrid",
    ) -> pd.DataFrame:
        """Compute cross-fitted Double-ML promo & price elasticity decomposition on this series."""
        from ..elasticity import compute_promo_elasticity_decomposition, summarize_promo_elasticity

        eff_use_sim = (
            bool(similarity_pooling)
            and (similarity_weight is None or float(similarity_weight) > 0.0)
            if similarity_pooling is not None
            else (
                bool(use_similarity_priors)
                and (similarity_weight is None or float(similarity_weight) > 0.0)
            )
        )
        src_panel = (
            self.panel_df
            if (self.panel_df is not None and not self.panel_df.empty and eff_use_sim)
            else self.series
        )
        decomp = compute_promo_elasticity_decomposition(
            src_panel,
            promo_col=promo_col,
            price_col=price_col,
            confounders=confounders,
            use_similarity_priors=eff_use_sim,
            similarity_matrix=similarity_matrix,
            similarity_method=similarity_method,
        )
        return summarize_promo_elasticity(decomp) if summary else decomp

    promo_elasticity = promo_elasticity_df

    def plot_promo_elasticity(
        self,
        *,
        promo_col: str | None = None,
        price_col: str | None = None,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot organic baseline vs. promotional lift and post-promo dip for this series."""
        from ..elasticity import plot_promo_elasticity

        decomp = self.promo_elasticity_df(promo_col=promo_col, price_col=price_col, summary=False)
        return plot_promo_elasticity(decomp, ts_id=self.result.ts_id, ax=ax, title=title)

    def exceptions_df(self, *, top_n: int = 50) -> pd.DataFrame:
        """Return the exception triage queue for this playground run."""
        from ..diagnostics import compute_exceptions_queue

        oof = (
            self.result.oof.assign(ts_id=self.result.ts_id, model_type=self.result.model_type)
            if self.result.oof is not None and not self.result.oof.empty
            else None
        )
        preds = self.result.predictions.assign(
            ts_id=self.result.ts_id, model_type=self.result.model_type
        )
        return compute_exceptions_queue(oof_df=oof, predictions_df=preds, top_n=top_n)

    def temporal_reconcile_df(
        self,
        *,
        method: str = "mint_shrink",
        aggregations: list[int] | None = None,
        temporal_aggregations: list[int] | None = None,
        stamp_method: bool = False,
    ) -> pd.DataFrame:
        """Reconcile this run's forecast across temporal aggregations (`THieF`)."""
        from ..temporal_reconciliation import reconcile_temporal_forecasts

        preds = self.result.predictions.assign(
            ts_id=self.result.ts_id, model_type=self.result.model_type
        )
        oof = (
            self.result.oof.assign(ts_id=self.result.ts_id, model_type=self.result.model_type)
            if self.result.oof is not None and not self.result.oof.empty
            else None
        )
        eff_aggs = temporal_aggregations if temporal_aggregations is not None else aggregations
        rec = reconcile_temporal_forecasts(
            preds,
            history_df=self.series,
            oof_df=oof,
            temporal_aggregations=eff_aggs,
            method=method,
            stamp_method=stamp_method,
        )
        if not (isinstance(rec, pd.DataFrame)):
            raise TypeError("Expected isinstance(rec, pd.DataFrame)")
        return rec

    def sample_coherent_paths(
        self,
        *,
        n_paths: int = 200,
        seed: int = 42,
        method: str = "mint_shrink",
        nonneg: bool = False,
    ) -> pd.DataFrame:
        """Draw ``n_paths`` coherent probabilistic trajectory scenarios for this playground run."""
        from ..temporal_reconciliation import sample_coherent_paths as _sample_coherent_paths

        preds = self.result.predictions.assign(
            ts_id=self.result.ts_id, model_type=self.result.model_type
        )
        oof = (
            self.result.oof.assign(ts_id=self.result.ts_id, model_type=self.result.model_type)
            if self.result.oof is not None and not self.result.oof.empty
            else None
        )
        return _sample_coherent_paths(
            preds,
            history_df=self.series,
            oof_df=oof,
            n_paths=n_paths,
            seed=seed,
            method=method,
            nonneg=nonneg,
        )

    def allocate_target(
        self,
        target_total: Any = None,
        *,
        target: Any = None,
        targets: Any = None,
        target_sum: Any = None,
        locked_nodes: Any = None,
        locks: Any = None,
        lower_bounds: Any = None,
        upper_bounds: Any = None,
        bounds: Any = None,
        floor: float | None = 0.0,
        cap: float | None = None,
        method: str = "mint_shrink",
        weights: Any = None,
        smoothness_weight: float = 0.0,
        price_col: str | dict[str, float] | float | None = None,
        prices: dict[str, float] | float | pd.DataFrame | None = None,
        unit_cost: float | dict[str, float] | str | None = None,
        include_inventory_impact: bool = False,
        lead_time: float = 7.0,
        lead_time_std: float = 0.0,
        service_level: float = 0.95,
        inventory_params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Allocate a top-down target across this series' forecast horizon
        (`goal_seek.allocate_target`).
        """
        from ..goal_seek import allocate_target as _allocate_target

        preds = self.result.predictions.assign(
            ts_id=self.result.ts_id, model_type=self.result.model_type
        )
        oof = (
            self.result.oof.assign(ts_id=self.result.ts_id, model_type=self.result.model_type)
            if self.result.oof is not None and not self.result.oof.empty
            else None
        )
        out = _allocate_target(
            preds,
            target_total=target_total,
            target=target,
            targets=targets,
            target_sum=target_sum,
            locked_nodes=locked_nodes,
            locks=locks,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            bounds=bounds,
            floor=floor,
            cap=cap,
            method=method,
            weights=weights,
            smoothness_weight=smoothness_weight,
            history_df=self.series,
            oof_df=oof,
            price_col=price_col,
            prices=prices,
            unit_cost=unit_cost,
            include_inventory_impact=include_inventory_impact,
            lead_time=lead_time,
            lead_time_std=lead_time_std,
            service_level=service_level,
            inventory_params=inventory_params,
        )
        if not (isinstance(out, pd.DataFrame)):
            raise TypeError("Expected isinstance(out, pd.DataFrame)")
        return out

    def cold_start_transfer_df(
        self,
        *,
        min_obs: int | None = None,
        min_history_points: int = 14,
        method: Any = None,
        matching: str | None = None,
        cold_start_matching: str | None = None,
        similarity_method: str | None = None,
        text_cols: Sequence[str] | str | None = None,
        attribute_cols: Sequence[str] | None = None,
        hierarchy_cols: Sequence[str] | None = None,
        top_k_donors: int = 3,
        donor_pool_df: pd.DataFrame | None = None,
        return_result: bool = False,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Synthesize cold-start / NPI trajectories via analog donor matching (`cold_start`)."""
        from ..cold_start import cold_start_transfer_df as _cold_start_transfer_df

        _ = return_result
        preds = self.result.predictions.assign(
            ts_id=self.result.ts_id, model_type=self.result.model_type
        )
        oof = (
            self.result.oof.assign(ts_id=self.result.ts_id, model_type=self.result.model_type)
            if self.result.oof is not None and not self.result.oof.empty
            else None
        )
        panel = (
            donor_pool_df
            if donor_pool_df is not None
            else (self.panel_df if self.panel_df is not None else self.series)
        )
        eff_matching = cold_start_matching if cold_start_matching is not None else matching
        return _cold_start_transfer_df(
            panel,
            forecasts_df=preds,
            oof_df=oof,
            min_obs=min_obs if min_obs is not None else min_history_points,
            method=method,
            matching=eff_matching,  # type: ignore[arg-type]
            similarity_method=similarity_method,  # type: ignore[arg-type]
            text_cols=text_cols,
            attribute_cols=attribute_cols,
            hierarchy_cols=list(hierarchy_cols) if hierarchy_cols is not None else (),
            top_k_donors=top_k_donors,
            horizon=len(self.result.predictions) or 14,
            **kwargs,
        )

    def aci_df(
        self,
        *,
        actuals_df: pd.DataFrame | None = None,
        target_coverage: float = 0.80,
        target_alpha: float | None = None,
        gamma: float = 0.05,
        normalized: bool = True,
        method: Any = "aci_normalized",
        horizon_delay: bool = True,
        window: int | None = None,
        return_result: bool = False,
    ) -> pd.DataFrame:
        """Compute Adaptive Conformal Inference (ACI) online coverage tracking (`aci`)."""
        from ..aci import compute_aci_df

        _ = (window, return_result)
        preds = self.result.predictions.assign(
            ts_id=self.result.ts_id, model_type=self.result.model_type
        )
        oof = (
            self.result.oof.assign(ts_id=self.result.ts_id, model_type=self.result.model_type)
            if self.result.oof is not None and not self.result.oof.empty
            else None
        )
        eff_cov = (1.0 - float(target_alpha)) if target_alpha is not None else target_coverage
        if oof is not None and not oof.empty:
            source_oof = oof
        elif actuals_df is not None and not actuals_df.empty:
            source_oof = actuals_df
        else:
            from ..errors import ConfigError

            raise ConfigError(
                "PlaygroundRun.aci_df() requires backtest OOF predictions (re-run with "
                "backtest=True) or an explicit actuals_df; refusing to fabricate synthetic "
                "rolling-mean OOF residuals."
            )
        return compute_aci_df(
            source_oof,
            predictions_df=preds if not preds.empty else None,
            gamma=gamma,
            target_coverage=eff_cov,
            normalized=normalized,
            method=method,
            horizon_delay=horizon_delay,
        )

    def sample_trajectories(
        self,
        *,
        n_paths: int = 500,
        copula_type: str = "auto",
        df_t: float = 4.0,
        cross_series: bool = True,
        reconcile: bool = True,
        similarity_shrinkage: bool = True,
        similarity_weight: float | str = "auto",
        similarity_matrix: pd.DataFrame | Any = None,
        similarity_method: str = "hybrid",
        floor: float | None = None,
        cap: float | None = None,
        seed: int = 42,
        nonneg: bool = False,
        return_result: bool = False,
        **_kwargs: Any,
    ) -> pd.DataFrame:
        """Generate joint copula trajectory paths (`copula.sample_trajectories`)."""
        from ..copula import sample_trajectories as _sample_trajectories

        _ = return_result
        preds = self.result.predictions.assign(
            ts_id=self.result.ts_id, model_type=self.result.model_type
        )
        oof = (
            self.result.oof.assign(ts_id=self.result.ts_id, model_type=self.result.model_type)
            if self.result.oof is not None and not self.result.oof.empty
            else None
        )
        eff_floor = 0.0 if (nonneg and floor is None) else floor
        return _sample_trajectories(
            preds,
            oof_df=oof,
            history_df=self.series,
            n_paths=n_paths,
            copula_type=copula_type,
            df_t=df_t,
            cross_series=cross_series,
            reconcile=reconcile,
            similarity_shrinkage=similarity_shrinkage,
            similarity_weight=similarity_weight,  # type: ignore[arg-type]
            similarity_matrix=similarity_matrix,
            similarity_method=similarity_method,
            floor=eff_floor,
            cap=cap,
            seed=seed,
        )

    def tail_risk_df(
        self,
        trajectories_df: pd.DataFrame | None = None,
        *,
        actuals_df: pd.DataFrame | None = None,
        lead_time: int | float | None = None,
        window: int = 7,
        alphas: tuple[float, ...] = (0.90, 0.95, 0.99),
        alpha: float = 0.95,
        threshold: float | dict[str, float] | None = None,
        holding_cost: float | None = None,
        stockout_cost: float | None = None,
        n_paths: int = 300,
        copula_type: str = "auto",
        reconcile: bool = True,
        similarity_shrinkage: bool = True,
        similarity_weight: float | str = "auto",
        similarity_matrix: pd.DataFrame | Any = None,
        similarity_method: str = "hybrid",
        seed: int = 42,
        **_kwargs: Any,
    ) -> pd.DataFrame:
        """Compute VaR and CVaR tail-risk summary (`copula.compute_tail_risk`)."""
        from ..copula import compute_tail_risk

        preds = self.result.predictions.assign(
            ts_id=self.result.ts_id, model_type=self.result.model_type
        )
        oof = (
            self.result.oof.assign(ts_id=self.result.ts_id, model_type=self.result.model_type)
            if self.result.oof is not None and not self.result.oof.empty
            else None
        )
        eff_traj = (
            trajectories_df
            if trajectories_df is not None
            else self.sample_trajectories(
                n_paths=n_paths,
                copula_type=copula_type,
                reconcile=reconcile,
                similarity_shrinkage=similarity_shrinkage,
                similarity_weight=similarity_weight,
                similarity_matrix=similarity_matrix,
                similarity_method=similarity_method,
                seed=seed,
            )
        )
        return compute_tail_risk(
            eff_traj,
            predictions_df=preds,
            actuals_df=actuals_df,
            oof_df=oof,
            lead_time=lead_time,
            window=window,
            alphas=alphas,
            alpha=alpha,
            threshold=threshold,
            holding_cost=holding_cost,
            stockout_cost=stockout_cost,
        )

    def optimize_inventory_df(
        self,
        *,
        inventory_df: pd.DataFrame | dict[str, dict[str, Any]] | None = None,
        trajectories_df: pd.DataFrame | None = None,
        copula_paths: pd.DataFrame | None = None,
        lead_time: float | dict[str, float] = 7.0,
        lead_time_std: float | dict[str, float] = 0.0,
        review_period: float | dict[str, float] = 0.0,
        service_level: float | str | dict[str, float | str] | None = 0.95,
        fill_rate: float | dict[str, float] | None = None,
        target_portfolio_fill_rate: float | None = None,
        min_portfolio_fill_rate: float | None = None,
        max_budget: float | None = None,
        max_volume: float | None = None,
        max_total_units: float | None = None,
        holding_cost: float | dict[str, float] = 1.0,
        stockout_cost: float | dict[str, float] = 9.0,
        unit_cost: float | dict[str, float] | str = 10.0,
        unit_volume: float | dict[str, float] | str = 1.0,
        min_order_qty: float | dict[str, float] = 0.0,
        order_multiple: float | dict[str, float] | None = None,
        vendor_moq: float | dict[str, float] | None = None,
        on_hand: float | dict[str, float] = 0.0,
        on_order: float | dict[str, float] = 0.0,
        backorders: float | dict[str, float] = 0.0,
        uncertainty_source: str = "copula",
        copula_type: str = "auto",
        similarity_shrinkage: bool = True,
        similarity_pooling: bool | None = None,
        similarity_weight: float | str = "auto",
        similarity_matrix: pd.DataFrame | Any = None,
        similarity_method: str = "hybrid",
        n_paths: int = 300,
        seed: int = 42,
        return_result: bool = False,
    ) -> pd.DataFrame:
        """Solve portfolio-constrained inventory replenishment (`inventory_optimizer`)."""
        from ..inventory_optimizer import optimize_inventory_portfolio

        _ = return_result
        preds = self.result.predictions.assign(
            ts_id=self.result.ts_id, model_type=self.result.model_type
        )
        oof = (
            self.result.oof.assign(ts_id=self.result.ts_id, model_type=self.result.model_type)
            if self.result.oof is not None and not self.result.oof.empty
            else None
        )
        eff_source: Any = "analytical" if uncertainty_source == "ar1" else uncertainty_source
        eff_uc = unit_cost if not isinstance(unit_cost, str) else 10.0
        eff_uv = unit_volume if not isinstance(unit_volume, str) else 1.0
        eff_sim_shrink = (
            bool(similarity_pooling)
            if similarity_pooling is not None
            else bool(similarity_shrinkage)
        )
        return optimize_inventory_portfolio(
            preds,
            oof_df=oof,
            history_df=self.series,
            inventory_df=inventory_df,
            trajectories_df=trajectories_df,
            copula_paths=copula_paths,
            lead_time=lead_time,
            lead_time_std=lead_time_std,
            review_period=review_period,
            service_level=service_level,
            fill_rate=fill_rate,
            target_portfolio_fill_rate=target_portfolio_fill_rate,
            min_portfolio_fill_rate=min_portfolio_fill_rate,
            max_budget=max_budget,
            max_volume=max_volume,
            max_total_units=max_total_units,
            holding_cost=holding_cost,
            stockout_cost=stockout_cost,
            unit_cost=eff_uc,
            unit_volume=eff_uv,
            min_order_qty=min_order_qty,
            order_multiple=order_multiple,
            vendor_moq=vendor_moq,
            on_hand=on_hand,
            on_order=on_order,
            backorders=backorders,
            uncertainty_source=eff_source,
            copula_type=copula_type,
            similarity_shrinkage=eff_sim_shrink,
            similarity_weight=similarity_weight,  # type: ignore[arg-type]
            similarity_matrix=similarity_matrix,
            similarity_method=similarity_method,
            n_paths=n_paths,
            seed=seed,
        )

    def optimize_scenario(
        self,
        *,
        future_covariates_df: pd.DataFrame | None = None,
        trajectories_df: pd.DataFrame | None = None,
        objective: Any = "gross_profit",
        price_col: str | None = None,
        promo_col: str | None = None,
        price_bounds: tuple[float, float] = (-0.15, 0.15),
        price_grid: Any = None,
        promo_bounds: tuple[float, float] = (0.0, 1.0),
        binary_promo: bool = True,
        max_promo_days: int | dict[str, int] | None = None,
        max_promo_periods: int | dict[str, int] | None = None,
        min_cooldown_days: int = 0,
        min_promo_gap: int = 0,
        min_margin_pct: float | None = None,
        min_gross_margin: float | None = None,
        min_total_units: float | None = None,
        max_total_units: float | None = None,
        target_total_units: float | None = None,
        max_promo_budget: float | None = None,
        inventory_cap: float | dict[str, float] | None = None,
        unit_cost: float | dict[str, float] | None = 4.0,
        promo_fixed_cost: float | dict[str, float] = 0.0,
        risk_aversion_lambda: float = 0.0,
        cvar_alpha: float = 0.95,
        pull_forward_lags: int = 3,
        cannibalization_weight: float = 1.0,
        cannibalization_strength: float | None = None,
        use_similarity_priors: bool = True,
        cross_sku_elasticity: bool | None = None,
        similarity_matrix: pd.DataFrame | Any = None,
        similarity_method: str = "hybrid",
        reconcile: bool = True,
        include_inventory_impact: bool = True,
        lead_time: float = 7.0,
        lead_time_std: float = 0.0,
        service_level: float | None = 0.95,
        n_paths: int = 250,
        copula_type: str = "auto",
        seed: int = 42,
        **_kwargs: Any,
    ) -> Any:
        """Solve prescriptive price & promotional calendar optimization (`scenario_optimizer`)."""
        from ..scenario_optimizer import optimize_scenario as _optimize_scenario

        preds = self.result.predictions.assign(
            ts_id=self.result.ts_id, model_type=self.result.model_type
        )
        oof = (
            self.result.oof.assign(ts_id=self.result.ts_id, model_type=self.result.model_type)
            if self.result.oof is not None and not self.result.oof.empty
            else None
        )
        eff_cannib = (
            float(cannibalization_strength)
            if cannibalization_strength is not None
            else float(cannibalization_weight)
        )
        eff_use_sim = (
            bool(cross_sku_elasticity)
            if cross_sku_elasticity is not None
            else bool(use_similarity_priors)
        )
        return _optimize_scenario(
            self.series,
            predictions_df=preds,
            oof_df=oof,
            history_df=self.series,
            future_covariates_df=future_covariates_df,
            trajectories_df=trajectories_df,
            model_type=self.result.model_type,
            objective=objective,
            price_col=price_col,
            promo_col=promo_col,
            price_bounds=price_bounds,
            price_grid=price_grid,
            promo_bounds=promo_bounds,
            binary_promo=binary_promo,
            max_promo_days=max_promo_days if max_promo_days is not None else max_promo_periods,
            min_cooldown_days=min_cooldown_days if min_cooldown_days else min_promo_gap,
            unit_cost=unit_cost,
            promo_fixed_cost=promo_fixed_cost,
            min_margin_pct=min_margin_pct,
            min_gross_margin=min_gross_margin,
            min_total_units=min_total_units,
            max_total_units=max_total_units,
            target_total_units=target_total_units,
            max_promo_budget=max_promo_budget,
            inventory_cap=inventory_cap,
            risk_aversion_lambda=risk_aversion_lambda,
            cvar_alpha=cvar_alpha,
            pull_forward_lags=pull_forward_lags,
            cannibalization_weight=eff_cannib,
            use_similarity_priors=eff_use_sim,
            similarity_matrix=similarity_matrix,
            similarity_method=similarity_method,
            reconcile=reconcile,
            include_inventory_impact=include_inventory_impact,
            lead_time=lead_time,
            lead_time_std=lead_time_std,
            service_level=service_level,
            n_paths=n_paths,
            copula_type=copula_type,
            seed=seed,
            horizon=len(self.result.predictions) or 14,
        )

    def export_report(
        self,
        out_path: str | Any,
        *,
        title: str | None = None,
        goal_seek_df: pd.DataFrame | None = None,
        aci_df: pd.DataFrame | None = None,
        tail_risk_df: pd.DataFrame | None = None,
        cold_start_df: pd.DataFrame | None = None,
        inventory_opt_df: pd.DataFrame | None = None,
        scenario_opt_df: pd.DataFrame | None = None,
        similarity_df: pd.DataFrame | None = None,
        similarity_clusters_df: pd.DataFrame | None = None,
        substitutes_df: pd.DataFrame | None = None,
        emerging_trends_df: pd.DataFrame | None = None,
        write_json: bool = False,
        include_json_sidecar: bool = False,
    ) -> Any:
        """Export a self-contained `.html` report for this playground run."""
        from ..report.exporter import export_report

        return export_report(
            self,
            out_path,
            title=title,
            goal_seek_df=goal_seek_df,
            aci_df=aci_df,
            tail_risk_df=tail_risk_df,
            cold_start_df=cold_start_df,
            inventory_opt_df=inventory_opt_df,
            scenario_opt_df=scenario_opt_df,
            similarity_df=similarity_df,
            similarity_clusters_df=similarity_clusters_df,
            substitutes_df=substitutes_df,
            emerging_trends_df=emerging_trends_df,
            write_json=write_json,
            include_json_sidecar=include_json_sidecar,
        )
