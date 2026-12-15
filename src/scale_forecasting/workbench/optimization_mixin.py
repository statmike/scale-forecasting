"""ACI, copula trajectories, tail risk, inventory/scenario optimization, and realized scoring."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ..config import RunConfig

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from ..settings import Settings

from ..errors import get_logger

_log = get_logger(__name__)


class WorkbenchOptimizationMixin:
    """Probabilistic risk, portfolio optimization, and realized scoring methods for Forecaster."""

    if TYPE_CHECKING:
        _config: RunConfig
        _settings: Settings | None
        _data: pd.DataFrame | None
        _auto_session: Any
        _oof_df: pd.DataFrame | None
        _predictions_df: pd.DataFrame | None

        @property
        def run_id(self) -> str: ...
        def predictions_df(
            self,
            run_id: str | None = None,
            *,
            ts_id: str | None = None,
            ts_ids: Sequence[str] | None = None,
            models: Sequence[str] | None = None,
            include_history: bool = False,
            include_oof: bool = False,
            history_tail: int = 180,
            series_limit: int | None = None,
            limit: int = 20000,
        ) -> pd.DataFrame: ...
        def leaderboard_df(
            self, run_id: str | None = None, *, all_metrics: bool = False
        ) -> pd.DataFrame: ...
        def registry(self) -> Any: ...
        def _resolve_track_k_frames(
            self, **kwargs: Any
        ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]: ...
        def inventory_policy_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def bias_report_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def fva_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...

    def aci_df(
        self,
        *,
        forecasts_df: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        actuals_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        run_id: str | None = None,
        gamma: float | None = None,
        target_coverage: float = 0.80,
        target_alpha: float | None = None,
        normalized: bool = True,
        method: str | None = None,
        horizon_delay: bool = True,
        model_type: str | None = None,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Compute Adaptive Conformal Inference (ACI) online coverage tracking and recalibrated
        forward intervals (`aci.compute_aci_df`).
        """
        from ..aci import compute_aci_df

        preds_df, eff_oof, _ = self._resolve_track_k_frames(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
            limit=limit,
        )
        eff_gamma = gamma if gamma is not None else float(self._config.output.aci_gamma)
        eff_cov = (1.0 - float(target_alpha)) if target_alpha is not None else target_coverage
        eff_method = method or self._config.output.calibration_method
        if eff_method == "conformal":
            eff_method = "aci_normalized" if normalized else "aci"
        source_oof = (
            eff_oof
            if (eff_oof is not None and not eff_oof.empty)
            else (actuals_df if actuals_df is not None else preds_df)
        )
        return compute_aci_df(
            source_oof,
            predictions_df=preds_df if not preds_df.empty else None,
            gamma=eff_gamma,
            target_coverage=eff_cov,
            normalized=normalized,
            method=eff_method,  # type: ignore[arg-type]
            horizon_delay=horizon_delay,
            ts_id_col=self._config.data.ts_id_col,
        )

    def sample_trajectories(
        self,
        *,
        forecasts_df: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        run_id: str | None = None,
        n_paths: int = 500,
        copula_type: str = "auto",
        df_t: float = 4.0,
        cross_series: bool = True,
        reconcile: bool = True,
        reconcile_hierarchy: bool = True,
        similarity_shrinkage: bool = True,
        similarity_weight: float | str = "auto",
        similarity_matrix: pd.DataFrame | Any = None,
        similarity_method: str | None = None,
        floor: float | None = None,
        cap: float | None = None,
        seed: int = 42,
        model_type: str | None = None,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Generate joint cross-series & cross-horizon copula trajectory paths
        (`copula.sample_trajectories`).
        """
        from ..copula import sample_trajectories as _sample_trajectories
        from ..reconciliation import build_hierarchy

        preds_df, eff_oof, hist_df = self._resolve_track_k_frames(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
            limit=limit,
        )
        eff_reconcile = reconcile and reconcile_hierarchy
        hier_spec = None
        if (
            eff_reconcile
            and (self._config.hierarchy.levels or self._config.hierarchy.similarity_hierarchy)
            and hist_df is not None
            and not hist_df.empty
        ):
            needed = {c for lvl in self._config.hierarchy.levels for c in lvl}
            if needed.issubset(hist_df.columns) or self._config.hierarchy.similarity_hierarchy:
                _, hier_spec = build_hierarchy(hist_df, self._config)
        eff_sim_method = similarity_method or self._config.features.similarity_method
        return _sample_trajectories(
            preds_df,
            oof_df=eff_oof,
            history_df=hist_df,
            cfg=self._config,
            hier_spec=hier_spec,
            n_paths=n_paths,
            copula_type=copula_type,
            df_t=df_t,
            cross_series=cross_series,
            reconcile=eff_reconcile,
            simplex_sum=self._config.features.simplex_sum,
            floor=floor if floor is not None else self._config.output.floor,
            cap=cap if cap is not None else self._config.output.cap,
            similarity_shrinkage=similarity_shrinkage,
            similarity_weight=similarity_weight,  # type: ignore[arg-type]
            similarity_matrix=similarity_matrix,
            similarity_method=eff_sim_method,
            seed=seed,
        )

    def tail_risk_df(
        self,
        trajectories_df: pd.DataFrame | None = None,
        *,
        forecasts_df: pd.DataFrame | None = None,
        actuals_df: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        run_id: str | None = None,
        lead_time: int | None = None,
        window: int = 7,
        alphas: Sequence[float] = (0.90, 0.95, 0.99),
        alpha: float = 0.95,
        threshold: float | Mapping[str, float] | None = None,
        holding_cost: float | Mapping[str, float] | None = None,
        stockout_cost: float | Mapping[str, float] | None = None,
        n_paths: int = 300,
        copula_type: str = "auto",
        reconcile: bool = True,
        similarity_shrinkage: bool = True,
        similarity_weight: float | str = "auto",
        similarity_matrix: pd.DataFrame | Any = None,
        similarity_method: str | None = None,
        seed: int = 42,
        model_type: str | None = None,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Compute portfolio Value-at-Risk (VaR) and Conditional Value-at-Risk (CVaR / Expected
        Shortfall) across joint copula trajectories (`copula.compute_tail_risk`).
        """
        from ..copula import compute_tail_risk

        preds_df, eff_oof, _ = self._resolve_track_k_frames(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
            limit=limit,
        )
        eff_traj = (
            trajectories_df
            if trajectories_df is not None
            else self.sample_trajectories(
                forecasts_df=preds_df,
                oof_df=eff_oof,
                data=data,
                run_id=run_id,
                n_paths=n_paths,
                copula_type=copula_type,
                reconcile=reconcile,
                similarity_shrinkage=similarity_shrinkage,
                similarity_weight=similarity_weight,
                similarity_matrix=similarity_matrix,
                similarity_method=similarity_method,
                seed=seed,
                model_type=model_type,
                limit=limit,
            )
        )
        return compute_tail_risk(
            eff_traj,
            predictions_df=preds_df if not preds_df.empty else None,
            actuals_df=actuals_df,
            oof_df=eff_oof,
            lead_time=lead_time,
            window=window,
            alphas=alphas,
            alpha=alpha,
            threshold=threshold,
            holding_cost=holding_cost,  # type: ignore[arg-type]
            stockout_cost=stockout_cost,  # type: ignore[arg-type]
        )

    def optimize_inventory_df(
        self,
        *,
        forecasts_df: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        run_id: str | None = None,
        inventory_df: pd.DataFrame | Mapping[str, Mapping[str, Any]] | None = None,
        trajectories_df: pd.DataFrame | None = None,
        copula_paths: pd.DataFrame | None = None,
        model_name: str | None = None,
        model_type: str | None = None,
        lead_time: float = 7.0,
        lead_time_std: float = 0.0,
        review_period: float = 0.0,
        service_level: float = 0.95,
        fill_rate: float | None = None,
        target_portfolio_fill_rate: float | None = None,
        max_budget: float | None = None,
        max_volume: float | None = None,
        max_total_units: float | None = None,
        holding_cost: float = 1.0,
        stockout_cost: float = 9.0,
        unit_cost: float | Mapping[str, float] | str = 10.0,
        unit_volume: float | Mapping[str, float] | str = 1.0,
        min_order_qty: float = 0.0,
        order_multiple: float = 0.0,
        vendor_moq: float | Mapping[str, float] | str | None = None,
        on_hand: float = 0.0,
        on_order: float = 0.0,
        backorders: float = 0.0,
        uncertainty_source: str = "analytical",
        copula_type: str = "auto",
        similarity_shrinkage: bool = True,
        similarity_pooling: bool | None = None,
        similarity_weight: float | str = "auto",
        similarity_matrix: pd.DataFrame | Any = None,
        similarity_method: str | None = None,
        n_paths: int = 300,
        seed: int = 42,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Solve multi-SKU portfolio-constrained inventory replenishment under working-capital,
        warehouse-volume, or aggregate service-level targets
        (`inventory_optimizer.optimize_inventory_portfolio`).
        """
        from ..inventory_optimizer import optimize_inventory_portfolio

        eff_model = model_name or model_type
        preds_df, eff_oof, hist_df = self._resolve_track_k_frames(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=eff_model,
            limit=limit,
        )
        ts_col = self._config.data.ts_id_col
        if (
            forecasts_df is None
            and hist_df is not None
            and not hist_df.empty
            and ts_col in hist_df.columns
            and "ts_id" in preds_df.columns
        ):
            leaf_ids = set(hist_df[ts_col].astype(str).unique())
            if preds_df["ts_id"].astype(str).isin(leaf_ids).any():
                preds_df = preds_df[preds_df["ts_id"].astype(str).isin(leaf_ids)].copy()
                if eff_oof is not None and not eff_oof.empty and "ts_id" in eff_oof.columns:
                    eff_oof = eff_oof[eff_oof["ts_id"].astype(str).isin(leaf_ids)].copy()
        eff_unc = "copula" if uncertainty_source == "copula" else "analytical"
        eff_sim_shrink = (
            bool(similarity_pooling)
            if similarity_pooling is not None
            else bool(similarity_shrinkage)
        )
        eff_sim_method = similarity_method or self._config.features.similarity_method
        return optimize_inventory_portfolio(
            preds_df,
            oof_df=eff_oof,
            history_df=hist_df,
            inventory_df=inventory_df,
            trajectories_df=trajectories_df,
            copula_paths=copula_paths,
            model_name=eff_model,
            lead_time=lead_time,
            lead_time_std=lead_time_std,
            review_period=review_period,
            service_level=service_level if service_level is not None else 0.95,
            fill_rate=fill_rate,
            target_portfolio_fill_rate=target_portfolio_fill_rate,
            max_budget=max_budget,
            max_volume=max_volume,
            max_total_units=max_total_units,
            holding_cost=holding_cost,
            stockout_cost=stockout_cost,
            unit_cost=unit_cost,  # type: ignore[arg-type]
            unit_volume=unit_volume,  # type: ignore[arg-type]
            min_order_qty=min_order_qty,
            order_multiple=order_multiple,
            vendor_moq=vendor_moq if vendor_moq is not None else min_order_qty,  # type: ignore[arg-type]
            on_hand=on_hand,
            on_order=on_order,
            backorders=backorders,
            uncertainty_source=eff_unc,  # type: ignore[arg-type]
            copula_type=copula_type,
            similarity_shrinkage=eff_sim_shrink,
            similarity_weight=similarity_weight,  # type: ignore[arg-type]
            similarity_matrix=similarity_matrix,
            similarity_method=eff_sim_method,
            n_paths=n_paths,
            seed=seed,
        )

    def optimize_scenario(
        self,
        *,
        data: pd.DataFrame | None = None,
        future_covariates_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        objective: str = "gross_profit",
        price_col: str | None = None,
        promo_col: str | None = None,
        price_bounds: tuple[float, float] = (-0.15, 0.15),
        price_grid: Sequence[float] | None = None,
        max_promo_days: int | None = None,
        max_promo_periods: int | None = None,
        min_cooldown_days: int = 0,
        min_promo_gap: int = 0,
        min_margin_pct: float | None = None,
        min_total_units: float | None = None,
        max_total_units: float | None = None,
        max_promo_budget: float | None = None,
        inventory_cap: float | Mapping[str, float] | None = None,
        unit_cost: float | str | Mapping[str, float] | None = None,
        promo_fixed_cost: float = 0.0,
        risk_aversion_lambda: float = 0.0,
        cvar_alpha: float = 0.95,
        cannibalization_weight: float = 1.0,
        cannibalization_strength: float | None = None,
        use_similarity_priors: bool = True,
        cross_sku_elasticity: bool | None = None,
        similarity_matrix: pd.DataFrame | Any = None,
        similarity_method: str | None = None,
        reconcile: bool = True,
        include_inventory_impact: bool = True,
        lead_time: float = 7.0,
        lead_time_std: float = 0.0,
        service_level: float = 0.95,
        n_paths: int = 250,
        copula_type: str = "auto",
        seed: int = 42,
        oof_df: pd.DataFrame | None = None,
        model_type: str | None = None,
        strict_feasibility: bool = False,
    ) -> Any:
        """Solve prescriptive price & promotional calendar optimization over Double-ML elasticity
        surfaces (`scenario_optimizer.optimize_scenario`).
        """
        from ..data_gen.samples import sample_data
        from ..scenario_optimizer import optimize_scenario as _optimize_scenario

        preds_df, eff_oof, hist_df = self._resolve_track_k_frames(
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
        )
        panel = hist_df if hist_df is not None else data
        if panel is None or panel.empty:
            panel = sample_data(
                n_series=min(self._config.data.series_limit or 3, 5),
                freq=self._config.data.freq,
                with_exog=True,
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
        eff_sim_method = similarity_method or self._config.features.similarity_method
        return _optimize_scenario(
            panel,
            config=self._config,
            predictions_df=preds_df if not preds_df.empty else None,
            oof_df=eff_oof,
            history_df=panel,
            future_covariates_df=future_covariates_df,
            model_type=model_type,
            objective=objective,  # type: ignore[arg-type]
            price_col=price_col,
            promo_col=promo_col,
            price_bounds=price_bounds,
            price_grid=price_grid,
            max_promo_days=max_promo_days if max_promo_days is not None else max_promo_periods,
            min_cooldown_days=min_cooldown_days if min_cooldown_days else min_promo_gap,
            unit_cost=unit_cost,  # type: ignore[arg-type]
            promo_fixed_cost=promo_fixed_cost,
            min_margin_pct=min_margin_pct,
            min_total_units=min_total_units,
            max_total_units=max_total_units,
            max_promo_budget=max_promo_budget,
            inventory_cap=inventory_cap,
            risk_aversion_lambda=risk_aversion_lambda,
            cvar_alpha=cvar_alpha,
            cannibalization_weight=eff_cannib,
            use_similarity_priors=eff_use_sim,
            similarity_matrix=similarity_matrix,
            similarity_method=eff_sim_method,
            reconcile=reconcile,
            include_inventory_impact=include_inventory_impact,
            lead_time=lead_time,
            lead_time_std=lead_time_std,
            service_level=service_level,
            n_paths=n_paths,
            copula_type=copula_type,
            seed=seed,
            strict_feasibility=strict_feasibility,
        )

    def score_realized(
        self,
        actuals_df: pd.DataFrame,
        *,
        run_id: str | None = None,
        metric: str | None = None,
        drift_threshold: float = 1.5,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Score published forward predictions for ``run_id`` against newly arrived ``actuals_df``
        and flag series whose live error exceeds ``drift_threshold`` times backtest expectation.
        """
        import pandas as pd

        from ..diagnostics import compute_realized_accuracy
        from ..registry.reads import read_oof, read_predictions

        rid = run_id or self.run_id
        eff_metric = metric or self._config.backtest.decision_metric
        is_local = (run_id is None or run_id == self.run_id) and (
            getattr(self, "_predictions_df", None) is not None
            or getattr(self, "_data", None) is not None
            or (
                getattr(self, "_auto_session", None) is not None
                and self._auto_session.where == "local"
            )
        )
        if is_local:
            pred_df, oof_df, _ = self._resolve_track_k_frames(run_id=run_id, limit=limit)
            if pred_df is not None and not pred_df.empty and "segment" in pred_df.columns:
                fc_only = pred_df[pred_df["segment"] == "forecast"]
                if not fc_only.empty:
                    pred_df = fc_only
            return compute_realized_accuracy(
                pred_df if pred_df is not None else pd.DataFrame(),
                actuals_df,
                oof_df=oof_df if (oof_df is not None and not oof_df.empty) else None,
                metric=eff_metric,
                drift_threshold=drift_threshold,
            )
        pred_rows = read_predictions(rid, limit=limit, settings=self._settings)
        oof_rows = read_oof(rid, limit=limit, settings=self._settings)
        pred_df = pd.DataFrame.from_records(pred_rows) if pred_rows else pd.DataFrame()
        oof_df = pd.DataFrame.from_records(oof_rows) if oof_rows else None
        return compute_realized_accuracy(
            pred_df,
            actuals_df,
            oof_df=oof_df,
            metric=eff_metric,
            drift_threshold=drift_threshold,
        )

    def revision_stability_df(
        self,
        run_ids: Sequence[str],
        *,
        jump_threshold_pct: float = 0.30,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Measure cross-run forecast revision stability ("whipsaw") across ``run_ids``."""
        return self.registry().revision_stability_df(
            run_ids, jump_threshold_pct=jump_threshold_pct, limit=limit
        )

    def _effective_config_for_run(self, run_id: str) -> RunConfig:
        """Return the stored `RunConfig` for ``run_id`` when inspecting a past run, falling back
        to ``self._config``.
        """
        if run_id == self.run_id:
            return self._config
        try:
            from ..registry.reads import read_run_config

            raw = read_run_config(run_id, settings=self._settings)
            if raw:
                try:
                    return RunConfig.model_validate(raw)
                except Exception as _exc:  # noqa: BLE001 - legacy past run config fallback
                    _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
                    data_blk = raw.get("data") if isinstance(raw.get("data"), dict) else {}
                    if data_blk and "source_table" in data_blk:
                        return RunConfig.model_validate(
                            {
                                "run_name": str(raw.get("run_name") or "past-run"),
                                "data": {
                                    k: v
                                    for k, v in data_blk.items()
                                    if k
                                    in (
                                        "source_table",
                                        "ts_id_col",
                                        "date_col",
                                        "target_col",
                                        "freq",
                                        "horizon",
                                        "series_limit",
                                    )
                                },
                                "models": ["naive_seasonal"],
                            }
                        )
        except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
            _log.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)
        return self._config
