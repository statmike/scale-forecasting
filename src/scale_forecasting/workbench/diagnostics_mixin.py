"""FVA, horizon decay, bias, rollup, inventory policy, and scenario workbench methods."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ..registry.tables import bigquery_client

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from ..config import RunConfig
    from ..settings import Settings

from ..errors import get_logger

_log = get_logger(__name__)


class WorkbenchDiagnosticsMixin:
    """Diagnostic, FVA, rollup, inventory policy, and scenario methods for Forecaster."""

    if TYPE_CHECKING:
        _config: RunConfig
        _settings: Settings | None
        _data: pd.DataFrame | None
        _auto_session: Any
        _oof_df: pd.DataFrame | None
        _predictions_df: pd.DataFrame | None

        def _effective_config_for_run(self, run_id: str) -> RunConfig: ...
        def _resolve_similarity_panel(
            self, data: pd.DataFrame | None = None, run_id: str | None = None
        ) -> pd.DataFrame: ...
        def _resolve_track_k_frames(
            self, **kwargs: Any
        ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]: ...
        def optimize_inventory_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...

    @property
    def run_id(self) -> str:
        raise NotImplementedError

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
    ) -> pd.DataFrame:
        raise NotImplementedError

    def leaderboard_df(
        self, run_id: str | None = None, *, all_metrics: bool = False
    ) -> pd.DataFrame:
        raise NotImplementedError

    def autofocus_ledger_df(self) -> pd.DataFrame:
        raise NotImplementedError

    def registry(self) -> Any:
        raise NotImplementedError

    def fva_df(
        self,
        run_id: str | None = None,
        *,
        baseline: str | None = None,
        metric: str | None = None,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Compute Forecast Value Added (FVA) & Diebold–Mariano statistical significance for
        ``run_id`` (`diagnostics.compute_fva`).
        """
        import pandas as pd

        from ..diagnostics import compute_fva
        from ..registry.reads import read_oof

        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            if baseline is None and metric is None:
                return self._auto_session.fva_df.copy()
            eff_metric = metric or self._config.backtest.decision_metric
            return compute_fva(self._auto_session.oof_df, baseline=baseline, metric=eff_metric)

        if (
            self._auto_session is None
            and (self._oof_df is not None or self._data is not None)
            and (run_id is None or run_id == self.run_id)
        ):
            _, loc_oof, loc_hist = self._resolve_track_k_frames(limit=limit)
            eff_metric = metric or self._config.backtest.decision_metric
            return compute_fva(
                loc_oof if loc_oof is not None else pd.DataFrame(),
                baseline=baseline,
                metric=eff_metric,
                series_df=loc_hist,
            )

        rid = run_id or self.run_id
        oof_rows = read_oof(rid, limit=limit, settings=self._settings)
        oof_df = pd.DataFrame.from_records(oof_rows) if oof_rows else pd.DataFrame()
        eff_metric = metric or self._config.backtest.decision_metric
        return compute_fva(oof_df, baseline=baseline, metric=eff_metric)

    def fva_cascade_df(
        self,
        run_id: str | None = None,
        *,
        baseline: str | None = None,
        metric: str | None = None,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Return the Forecast Value Added (FVA) cascade or baseline value ladder DataFrame."""
        if self._auto_session is not None and (run_id is None or run_id == self.run_id):
            bv = self._auto_session.baseline_value_df()
            if not bv.empty:
                return bv
        return self.fva_df(run_id, baseline=baseline, metric=metric, limit=limit)

    def plot_fva(
        self,
        run_id: str | None = None,
        *,
        baseline: str | None = None,
        metric: str | None = None,
        limit: int = 20000,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot the Forecast Value Added (FVA) accuracy waterfall for ``run_id``."""
        from ..diagnostics import plot_fva

        rid = run_id or self.run_id
        df = self.fva_df(rid, baseline=baseline, metric=metric, limit=limit)
        return plot_fva(df, ax=ax, title=title or f"{rid} — Forecast Value Added")

    def horizon_decay_df(
        self,
        run_id: str | None = None,
        *,
        metric: str | None = None,
        baseline: str | None = None,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Compute lead-time accuracy decay across horizon steps ($h = 1 \\dots H$)."""
        import pandas as pd

        from ..diagnostics import compute_horizon_decay
        from ..registry.reads import read_oof

        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            if baseline is None and metric is None:
                return self._auto_session.horizon_decay_df.copy()
            eff_metric = metric or self._config.backtest.decision_metric
            return compute_horizon_decay(
                self._auto_session.oof_df, metric=eff_metric, baseline=baseline
            )

        if (
            self._auto_session is None
            and (self._oof_df is not None or self._data is not None)
            and (run_id is None or run_id == self.run_id)
        ):
            _, loc_oof, _ = self._resolve_track_k_frames(limit=limit)
            eff_metric = metric or self._config.backtest.decision_metric
            return compute_horizon_decay(
                loc_oof if loc_oof is not None else pd.DataFrame(),
                metric=eff_metric,
                baseline=baseline,
            )

        rid = run_id or self.run_id
        oof_rows = read_oof(rid, limit=limit, settings=self._settings)
        oof_df = pd.DataFrame.from_records(oof_rows) if oof_rows else pd.DataFrame()
        eff_metric = metric or self._config.backtest.decision_metric
        return compute_horizon_decay(oof_df, metric=eff_metric, baseline=baseline)

    def plot_horizon_decay(
        self,
        run_id: str | None = None,
        *,
        metric: str | None = None,
        baseline: str | None = None,
        limit: int = 20000,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot lead-time accuracy decay by horizon step ($h = 1 \\dots H$) for ``run_id``."""
        from ..diagnostics import plot_horizon_decay

        rid = run_id or self.run_id
        df = self.horizon_decay_df(rid, metric=metric, baseline=baseline, limit=limit)
        return plot_horizon_decay(df, ax=ax, title=title or f"{rid} — Horizon Accuracy Decay")

    def bias_report_df(
        self,
        run_id: str | None = None,
        *,
        threshold_pct: float = 0.05,
        tracking_signal_limit: float = 4.0,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Audit every ``(ts_id, model_type)`` cell for directional bias and Trigg Tracking Signal
        on ``run_id``.
        """
        import pandas as pd

        from ..diagnostics import compute_bias_report
        from ..registry.reads import read_oof

        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            return compute_bias_report(
                self._auto_session.oof_df,
                threshold_pct=threshold_pct,
                tracking_signal_limit=tracking_signal_limit,
            )

        if (
            self._auto_session is None
            and (self._oof_df is not None or self._data is not None)
            and (run_id is None or run_id == self.run_id)
        ):
            _, loc_oof, _ = self._resolve_track_k_frames(limit=limit)
            return compute_bias_report(
                loc_oof if loc_oof is not None else pd.DataFrame(),
                threshold_pct=threshold_pct,
                tracking_signal_limit=tracking_signal_limit,
            )

        rid = run_id or self.run_id
        oof_rows = read_oof(rid, limit=limit, settings=self._settings)
        oof_df = pd.DataFrame.from_records(oof_rows) if oof_rows else pd.DataFrame()
        return compute_bias_report(
            oof_df,
            threshold_pct=threshold_pct,
            tracking_signal_limit=tracking_signal_limit,
        )

    def bias_df(
        self,
        run_id: str | None = None,
        *,
        threshold_pct: float = 0.05,
        tracking_signal_limit: float = 4.0,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Alias for :meth:`bias_report_df` matching :meth:`BakeOff.bias_df`."""
        return self.bias_report_df(
            run_id,
            threshold_pct=threshold_pct,
            tracking_signal_limit=tracking_signal_limit,
            limit=limit,
        )

    def rollup_time(
        self,
        freq: str = "W",
        *,
        run_id: str | None = None,
        level: float = 0.80,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Aggregate ``run_id`` future predictions to Weekly (`"W"`), Monthly (`"MS"`/`"M"`), or
        Quarterly (`"QS"`/`"Q"`) buckets with autocorrelation-aware prediction intervals.
        """
        import pandas as pd

        from ..diagnostics import rollup_time
        from ..registry.reads import read_oof, read_predictions

        rid = run_id or self.run_id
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
            return rollup_time(
                pred_df if pred_df is not None else pd.DataFrame(),
                freq=freq,
                oof_df=oof_df if (oof_df is not None and not oof_df.empty) else None,
                level=level,
            )
        pred_rows = read_predictions(rid, limit=limit, settings=self._settings)
        oof_rows = read_oof(rid, limit=limit, settings=self._settings)
        pred_df = pd.DataFrame.from_records(pred_rows) if pred_rows else pd.DataFrame()
        oof_df = pd.DataFrame.from_records(oof_rows) if oof_rows else None
        return rollup_time(pred_df, freq=freq, oof_df=oof_df, level=level)

    def inventory_policy_df(
        self,
        run_id: str | None = None,
        *,
        inventory_df: pd.DataFrame | Mapping[str, Mapping[str, Any]] | None = None,
        model_name: str | None = None,
        model_type: str | None = None,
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
        unit_cost: float | Mapping[str, float] | str = 1.0,
        unit_volume: float | Mapping[str, float] | str = 1.0,
        vendor_moq: float | Mapping[str, float] | None = None,
        uncertainty_source: str = "ar1",
        trajectories_df: pd.DataFrame | None = None,
        copula_paths: pd.DataFrame | None = None,
        copula_type: str = "gaussian",
        n_paths: int = 300,
        seed: int = 42,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Translate ``run_id`` calibrated forecasts into operational inventory & replenishment
        policies (`diagnostics.compute_inventory_policy`).

        Computes continuous-review $(s, S)$ and periodic-review $(R, S)$ **Reorder Points
        (`ROP`)**, **Safety Stock (`SS`)**, **Order-Up-To Levels ($S$)**, **Recommended Order
        Quantities ($Q$)**, and **Expected Holding vs. Stockout Cost** tables using AR(1)
        multi-step forecast error covariance ($\\hat{\\rho}_1$ from ``backtest_oof``) and supplier
        lead-time variability ($\\mu_L, \\sigma_L$). When portfolio constraints (`max_budget`,
        `max_volume`, `max_total_units`, `target_portfolio_fill_rate`, or `vendor_moq`) are
        supplied, delegates to :func:`inventory_optimizer.optimize_inventory_portfolio`.
        """
        import pandas as pd

        from ..diagnostics import compute_inventory_policy
        from ..registry.reads import read_oof, read_predictions

        has_portfolio_constraints = (
            max_budget is not None
            or max_volume is not None
            or max_total_units is not None
            or target_portfolio_fill_rate is not None
            or vendor_moq is not None
            or uncertainty_source == "copula"
            or trajectories_df is not None
            or copula_paths is not None
        )
        if has_portfolio_constraints:
            return self.optimize_inventory_df(
                run_id=run_id,
                inventory_df=inventory_df,
                trajectories_df=trajectories_df,
                copula_paths=copula_paths,
                model_name=model_name,
                model_type=model_type,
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
                limit=limit,
            )

        rid = run_id or self.run_id
        eff_model = model_name or model_type
        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            pred_df = self._auto_session.raw_predictions_df.rename(columns={"forecast_date": "ds"})
            oof_df = self._auto_session.oof_df
            return compute_inventory_policy(
                pred_df,
                oof_df=oof_df,
                inventory_df=inventory_df,
                model_name=eff_model,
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
        if (
            self._auto_session is None
            and (self._predictions_df is not None or self._data is not None)
            and (run_id is None or run_id == self.run_id)
        ):
            loc_pred, loc_oof, _ = self._resolve_track_k_frames(model_type=eff_model, limit=limit)
            return compute_inventory_policy(
                loc_pred,
                oof_df=loc_oof,
                inventory_df=inventory_df,
                model_name=eff_model,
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
        model_filter = [eff_model] if eff_model and eff_model not in ("all", "*") else None
        pred_rows = read_predictions(rid, models=model_filter, limit=limit, settings=self._settings)
        oof_rows = read_oof(rid, models=model_filter, limit=limit, settings=self._settings)
        pred_df = pd.DataFrame.from_records(pred_rows) if pred_rows else pd.DataFrame()
        oof_df = pd.DataFrame.from_records(oof_rows) if oof_rows else None
        return compute_inventory_policy(
            pred_df,
            oof_df=oof_df,
            inventory_df=inventory_df,
            model_name=eff_model,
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
        run_id: str | None = None,
        *,
        inventory_df: pd.DataFrame | Mapping[str, Mapping[str, Any]] | None = None,
        model_name: str | None = None,
        model_type: str | None = None,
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
        unit_cost: float | Mapping[str, float] | str = 1.0,
        unit_volume: float | Mapping[str, float] | str = 1.0,
        vendor_moq: float | Mapping[str, float] | None = None,
        uncertainty_source: str = "ar1",
        trajectories_df: pd.DataFrame | None = None,
        copula_paths: pd.DataFrame | None = None,
        copula_type: str = "gaussian",
        n_paths: int = 300,
        seed: int = 42,
        max_rows: int = 15,
        limit: int = 20000,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot Reorder Points (`ROP`), Safety Stock (`SS`), and Recommended Order Quantities ($Q$)
        for ``run_id``.
        """
        from ..diagnostics import plot_inventory_policy

        rid = run_id or self.run_id
        df = self.inventory_policy_df(
            rid,
            inventory_df=inventory_df,
            model_name=model_name or model_type,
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
            limit=limit,
        )
        return plot_inventory_policy(
            df,
            max_rows=max_rows,
            ax=ax,
            title=title or f"{rid} — Inventory & Replenishment Policy",
        )

    def simulate_scenarios(
        self,
        scenarios: Mapping[str, Mapping[str, Any]],
        *,
        data: pd.DataFrame | None = None,
        models: Sequence[str] | None = None,
        future_covariates_df: pd.DataFrame | None = None,
        price_col: str | None = None,
        unit_cost: float | str | Mapping[str, float] | None = None,
        reconcile: bool = True,
        include_inventory_impact: bool = False,
        lead_time: float = 7.0,
        lead_time_std: float = 0.0,
        service_level: float = 0.95,
        oof_df: pd.DataFrame | None = None,
        inventory_params: Mapping[str, Any] | None = None,
        run_id: str | None = None,
    ) -> pd.DataFrame:
        """Run full-chain counterfactual covariate shocks (`scenarios.simulate_scenarios`) across
        ``data`` (or in-memory `auto_session.data_df`, or BigQuery source series when ``run_id`` is
        provided, or synthetic sample data when ``data`` is omitted) using this config's settings.
        """
        from ..data_gen.samples import sample_data
        from ..scenarios import simulate_scenarios

        panel = data
        fut_df = future_covariates_df
        eff_oof = oof_df
        if (
            panel is None
            and self._auto_session is not None
            and self._auto_session.data_df is not None
        ):
            panel = self._auto_session.data_df
            if fut_df is None:
                fut_df = self._auto_session.future_df
            if eff_oof is None and not self._auto_session.oof_df.empty:
                eff_oof = self._auto_session.oof_df
        if panel is None and self._data is not None:
            panel = self._data
            if eff_oof is None and self._oof_df is not None:
                eff_oof = self._oof_df
        if panel is None and run_id is not None:
            from ..engines.bigquery_names import source_ref
            from ..engines.bigquery_sql import series_filter
            from ..errors import RegistryError
            from ..registry.reads import resolve_settings

            resolved = resolve_settings(self._settings)
            source = source_ref(self._config, resolved.dataset_ref)
            idc, datec = self._config.data.ts_id_col, self._config.data.date_col
            sfilter = series_filter(self._config, source, idc)
            where_clause = f" WHERE {sfilter}" if sfilter else ""
            sql = f"SELECT * FROM `{source}`{where_clause} ORDER BY `{idc}`, `{datec}`"
            try:
                client = bigquery_client(resolved.project_id)
                df = client.query(sql).to_dataframe()
            except Exception as exc:
                raise RegistryError(
                    f"Failed to read source table `{source}` for run_id={run_id!r} during "
                    f"simulate_scenarios: {exc}"
                ) from exc
            if df.empty:
                raise RegistryError(
                    f"Source table `{source}` returned 0 rows for run_id={run_id!r}; pass "
                    "explicit `data=` to simulate offline."
                )
            panel = df
        if panel is None:
            panel = sample_data(
                n_series=min(self._config.data.series_limit or 3, 5),
                freq=self._config.data.freq,
                with_exog=True,
            )
        return simulate_scenarios(
            panel,
            self._config,
            scenarios,
            models=models,
            future_covariates_df=fut_df,
            price_col=price_col,
            unit_cost=unit_cost,
            reconcile=reconcile,
            include_inventory_impact=include_inventory_impact,
            lead_time=lead_time,
            lead_time_std=lead_time_std,
            service_level=service_level,
            oof_df=eff_oof,
            inventory_params=inventory_params,
        )

    def plot_scenarios(
        self,
        sim_df: pd.DataFrame,
        *,
        ts_id: str | None = None,
        model_type: str | None = None,
        show_revenue: bool = False,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot baseline vs. counterfactual scenario trajectories from `simulate_scenarios`."""
        from ..scenarios import plot_scenarios

        return plot_scenarios(
            sim_df,
            ts_id=ts_id,
            model_type=model_type,
            show_revenue=show_revenue,
            ax=ax,
            title=title,
        )
