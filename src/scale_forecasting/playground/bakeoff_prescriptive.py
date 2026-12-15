"""Prescriptive optimization, copula, cold-start, and report export methods for BakeOff."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from ..config import RunConfig


class BakeOffPrescriptiveMixin:
    """Prescriptive and probabilistic workbench methods mixed into :class:`BakeOff`."""

    if TYPE_CHECKING:
        leaderboard: pd.DataFrame
        predictions: pd.DataFrame
        series: pd.DataFrame
        config: RunConfig
        oof: pd.DataFrame | None
        panel_df: pd.DataFrame | None

    def temporal_reconcile_df(
        self,
        *,
        method: str = "mint_shrink",
        model_type: str | None = None,
        aggregations: list[int] | None = None,
        temporal_aggregations: list[int] | None = None,
    ) -> pd.DataFrame:
        """Reconcile bake-off forecasts across temporal aggregations (`THieF`)."""
        from ..temporal_reconciliation import reconcile_temporal_forecasts

        eff_aggs = temporal_aggregations if temporal_aggregations is not None else aggregations
        rec = reconcile_temporal_forecasts(
            self.predictions,
            history_df=self.series,
            oof_df=self.oof,
            cfg=self.config,
            freq=self.config.data.freq,
            horizon=self.config.data.horizon,
            temporal_aggregations=eff_aggs,
            method=method,
            model_type=model_type,
        )
        if not (isinstance(rec, pd.DataFrame)):
            raise TypeError("Expected isinstance(rec, pd.DataFrame)")
        return rec

    def sample_coherent_paths(
        self,
        *,
        model_type: str | None = None,
        n_paths: int = 200,
        seed: int = 42,
        method: str = "mint_shrink",
        nonneg: bool = False,
    ) -> pd.DataFrame:
        """Draw ``n_paths`` coherent probabilistic trajectory scenarios for this bake-off."""
        from ..temporal_reconciliation import sample_coherent_paths as _sample_coherent_paths

        eff_model = model_type
        if eff_model is None and not self.leaderboard.empty:
            for col in ("model_type", "model"):
                if col in self.leaderboard.columns:
                    eff_model = str(self.leaderboard[col].iloc[0])
                    break
        preds = self.predictions
        if eff_model is not None and "model_type" in preds.columns:
            preds = preds[preds["model_type"].astype(str) == eff_model].copy()
        return _sample_coherent_paths(
            preds,
            history_df=self.series,
            oof_df=self.oof,
            cfg=self.config,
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
        model_type: str | None = None,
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
        """Allocate a top-down target across this bake-off's forecasts
        (`goal_seek.allocate_target`).
        """
        from ..goal_seek import allocate_target as _allocate_target

        eff_model = model_type
        if eff_model is None and not self.leaderboard.empty:
            for col in ("model_type", "model"):
                if col in self.leaderboard.columns:
                    eff_model = str(self.leaderboard[col].iloc[0])
                    break
        out = _allocate_target(
            self.predictions,
            target_total=target_total,
            target=target,
            targets=targets,
            target_sum=target_sum,
            model_type=eff_model,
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
            cfg=self.config,
            history_df=self.series,
            oof_df=self.oof,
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

    def _champion_model(self, model_type: str | None = None) -> str | None:
        if model_type is not None:
            return model_type
        if not self.leaderboard.empty:
            for col in ("model_type", "model"):
                if col in self.leaderboard.columns:
                    return str(self.leaderboard[col].iloc[0])
        return None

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
        model_type: str | None = None,
        return_result: bool = False,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Synthesize cold-start / NPI trajectories via analog donor matching (`cold_start`)."""
        from ..cold_start import cold_start_transfer_df as _cold_start_transfer_df

        _ = return_result
        eff_model = self._champion_model(model_type)
        preds = self.predictions
        if eff_model is not None and "model_type" in preds.columns:
            preds = preds[preds["model_type"].astype(str) == eff_model].copy()
        panel = (
            donor_pool_df
            if donor_pool_df is not None
            else (self.panel_df if self.panel_df is not None else self.series)
        )
        eff_matching = cold_start_matching if cold_start_matching is not None else matching
        eff_hier_cols = (
            list(hierarchy_cols)
            if hierarchy_cols is not None
            else [c for lvl in self.config.hierarchy.levels for c in lvl]
        )
        return _cold_start_transfer_df(
            panel,
            cfg=self.config,
            forecasts_df=preds,
            oof_df=self.oof,
            min_obs=min_obs if min_obs is not None else min_history_points,
            method=method,
            matching=eff_matching,  # type: ignore[arg-type]
            similarity_method=similarity_method,  # type: ignore[arg-type]
            text_cols=text_cols,
            attribute_cols=attribute_cols,
            static_covariates=self.config.features.static_covariates,
            hierarchy_cols=eff_hier_cols,
            top_k_donors=top_k_donors,
            ts_id_col=self.config.data.ts_id_col,
            date_col=self.config.data.date_col,
            target_col=self.config.data.target_col,
            horizon=self.config.data.horizon,
            freq=self.config.data.freq,
            **kwargs,
        )

    def aci_df(
        self,
        *,
        actuals_df: pd.DataFrame | None = None,
        target_coverage: float = 0.80,
        target_alpha: float | None = None,
        gamma: float | None = None,
        normalized: bool = True,
        method: Any = None,
        horizon_delay: bool = True,
        window: int | None = None,
        model_type: str | None = None,
        return_result: bool = False,
    ) -> pd.DataFrame:
        """Compute Adaptive Conformal Inference (ACI) online coverage tracking (`aci`)."""
        from ..aci import compute_aci_df

        _ = (window, return_result)
        eff_model = self._champion_model(model_type)
        preds = self.predictions
        oof = self.oof
        if eff_model is not None:
            if "model_type" in preds.columns:
                preds = preds[preds["model_type"].astype(str) == eff_model].copy()
            if oof is not None and not oof.empty and "model_type" in oof.columns:
                oof = oof[oof["model_type"].astype(str) == eff_model].copy()
        eff_gamma = gamma if gamma is not None else float(self.config.output.aci_gamma)
        eff_cov = (1.0 - float(target_alpha)) if target_alpha is not None else target_coverage
        eff_method = method or self.config.output.calibration_method
        if eff_method == "conformal":
            eff_method = "aci_normalized" if normalized else "aci"
        source_oof = (
            oof
            if (oof is not None and not oof.empty)
            else (actuals_df if actuals_df is not None else preds)
        )
        return compute_aci_df(
            source_oof,
            predictions_df=preds if not preds.empty else None,
            gamma=eff_gamma,
            target_coverage=eff_cov,
            normalized=normalized,
            method=eff_method,
            horizon_delay=horizon_delay,
            ts_id_col=self.config.data.ts_id_col,
        )

    def sample_trajectories(
        self,
        *,
        n_paths: int = 500,
        copula_type: str = "auto",
        df_t: float = 4.0,
        cross_series: bool = True,
        similarity_shrinkage: bool = True,
        similarity_weight: float | str = "auto",
        similarity_matrix: pd.DataFrame | Any = None,
        similarity_df: pd.DataFrame | None = None,
        similarity_method: str = "hybrid",
        reconcile: bool = True,
        reconcile_hierarchy: bool = True,
        floor: float | None = None,
        cap: float | None = None,
        seed: int = 42,
        nonneg: bool = False,
        model_type: str | None = None,
        return_result: bool = False,
        **_kwargs: Any,
    ) -> pd.DataFrame:
        """Generate joint copula trajectory paths (`copula.sample_trajectories`)."""
        from ..copula import sample_trajectories as _sample_trajectories

        _ = return_result
        eff_model = self._champion_model(model_type)
        preds = self.predictions
        oof = self.oof
        if eff_model is not None:
            if "model_type" in preds.columns:
                preds = preds[preds["model_type"].astype(str) == eff_model].copy()
            if oof is not None and not oof.empty and "model_type" in oof.columns:
                oof = oof[oof["model_type"].astype(str) == eff_model].copy()
        eff_floor = floor if floor is not None else (0.0 if nonneg else self.config.output.floor)
        eff_cap = cap if cap is not None else self.config.output.cap
        return _sample_trajectories(
            preds,
            oof_df=oof,
            history_df=self.panel_df if self.panel_df is not None else self.series,
            cfg=self.config,
            n_paths=n_paths,
            copula_type=copula_type,
            df_t=df_t,
            cross_series=cross_series,
            similarity_shrinkage=similarity_shrinkage,
            similarity_weight=similarity_weight,  # type: ignore[arg-type]
            similarity_matrix=(
                similarity_matrix if similarity_matrix is not None else similarity_df
            ),
            similarity_method=similarity_method,
            reconcile=reconcile and reconcile_hierarchy,
            floor=eff_floor,
            cap=eff_cap,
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
        similarity_shrinkage: bool = False,
        similarity_df: pd.DataFrame | None = None,
        seed: int = 42,
        model_type: str | None = None,
        **_kwargs: Any,
    ) -> pd.DataFrame:
        """Compute VaR and CVaR tail-risk summary (`copula.compute_tail_risk`)."""
        from ..copula import compute_tail_risk

        eff_model = self._champion_model(model_type)
        preds = self.predictions
        oof = self.oof
        if eff_model is not None:
            if "model_type" in preds.columns:
                preds = preds[preds["model_type"].astype(str) == eff_model].copy()
            if oof is not None and not oof.empty and "model_type" in oof.columns:
                oof = oof[oof["model_type"].astype(str) == eff_model].copy()
        eff_traj = (
            trajectories_df
            if trajectories_df is not None
            else self.sample_trajectories(
                n_paths=n_paths,
                copula_type=copula_type,
                similarity_shrinkage=similarity_shrinkage,
                similarity_df=similarity_df,
                seed=seed,
                model_type=model_type,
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
        model_name: str | None = None,
        model_type: str | None = None,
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
        similarity_df: pd.DataFrame | None = None,
        similarity_method: str = "hybrid",
        n_paths: int = 300,
        seed: int = 42,
        return_result: bool = False,
    ) -> pd.DataFrame:
        """Solve portfolio-constrained inventory replenishment (`inventory_optimizer`)."""
        from ..inventory_optimizer import optimize_inventory_portfolio

        _ = return_result
        eff_model = self._champion_model(model_name or model_type)
        eff_source: Any = "analytical" if uncertainty_source == "ar1" else uncertainty_source
        eff_uc = unit_cost if not isinstance(unit_cost, str) else 10.0
        eff_uv = unit_volume if not isinstance(unit_volume, str) else 1.0
        eff_sim_shrink = (
            bool(similarity_pooling)
            if similarity_pooling is not None
            else bool(similarity_shrinkage)
        )
        return optimize_inventory_portfolio(
            self.predictions,
            oof_df=self.oof,
            inventory_df=inventory_df,
            trajectories_df=trajectories_df,
            copula_paths=copula_paths,
            model_name=eff_model,
            model_type=eff_model,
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
            similarity_matrix=(
                similarity_matrix if similarity_matrix is not None else similarity_df
            ),
            similarity_method=similarity_method,
            history_df=self.panel_df if self.panel_df is not None else self.series,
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
        similarity_cannibalization: bool | None = None,
        similarity_matrix: pd.DataFrame | Any = None,
        similarity_df: pd.DataFrame | None = None,
        similarity_method: str = "hybrid",
        reconcile: bool = True,
        include_inventory_impact: bool = True,
        lead_time: float = 7.0,
        lead_time_std: float = 0.0,
        service_level: float | None = 0.95,
        n_paths: int = 250,
        copula_type: str = "auto",
        seed: int = 42,
        model_type: str | None = None,
        **_kwargs: Any,
    ) -> Any:
        """Solve prescriptive price & promotional calendar optimization (`scenario_optimizer`)."""
        from ..scenario_optimizer import optimize_scenario as _optimize_scenario

        eff_model = self._champion_model(model_type)
        preds = self.predictions
        oof = self.oof
        if eff_model is not None:
            if "model_type" in preds.columns:
                preds = preds[preds["model_type"].astype(str) == eff_model].copy()
            if oof is not None and not oof.empty and "model_type" in oof.columns:
                oof = oof[oof["model_type"].astype(str) == eff_model].copy()
        eff_cannib = (
            float(cannibalization_strength)
            if cannibalization_strength is not None
            else float(cannibalization_weight)
        )
        eff_use_sim = (
            bool(similarity_cannibalization)
            if similarity_cannibalization is not None
            else (
                bool(cross_sku_elasticity)
                if cross_sku_elasticity is not None
                else bool(use_similarity_priors)
            )
        )
        return _optimize_scenario(
            self.series,
            config=self.config,
            predictions_df=preds,
            oof_df=oof,
            history_df=self.panel_df if self.panel_df is not None else self.series,
            future_covariates_df=future_covariates_df,
            trajectories_df=trajectories_df,
            model_type=eff_model,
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
            similarity_matrix=(
                similarity_matrix if similarity_matrix is not None else similarity_df
            ),
            similarity_method=similarity_method,
            reconcile=reconcile,
            include_inventory_impact=include_inventory_impact,
            lead_time=lead_time,
            lead_time_std=lead_time_std,
            service_level=service_level,
            n_paths=n_paths,
            copula_type=copula_type,
            seed=seed,
            horizon=self.config.data.horizon,
            freq=self.config.data.freq,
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
        """Export a self-contained interactive `.html` report for this bake-off."""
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
