"""Commercial clearance, contract volume, assortment, prepack, and rebalancing Playground "
"methods."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

from .playground_similarity import PlaygroundSimilarityMixin


class PlaygroundWorkbenchMixin(PlaygroundSimilarityMixin):
    """Shared workbench analytics & commercial optimizers for PlaygroundRun and BakeOff."""

    def plot_trajectories(
        self,
        trajectories_df: pd.DataFrame | None = None,
        *,
        tail_risk: pd.DataFrame | None = None,
        ts_id: str | None = None,
        max_spaghetti_paths: int = 40,
        max_paths_shown: int | None = None,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot joint copula trajectory spaghetti fan and VaR/CVaR tail distribution
        (`copula.plot_trajectories`).
        """
        from ..copula import plot_trajectories as _plot_trajectories

        eff_traj = (
            trajectories_df
            if trajectories_df is not None
            else self.sample_trajectories(n_paths=200)  # type: ignore[attr-defined]
        )
        return _plot_trajectories(
            eff_traj,
            tail_risk=tail_risk,
            ts_id=ts_id or self._wb_default_ts_id(),
            max_spaghetti_paths=(
                max_paths_shown if max_paths_shown is not None else max_spaghetti_paths
            ),
            ax=ax,
            title=title,
        )

    def plot_inventory_frontier(
        self,
        opt_result_or_df: Any = None,
        *,
        budgets: list[float] | None = None,
        n_points: int = 8,
        max_rows: int = 15,
        ax: Any = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Plot working-capital vs. expected fill-rate / cost Pareto frontier and SKU order bars
        (`inventory_optimizer.plot_inventory_frontier`).
        """
        from ..inventory_optimizer import plot_inventory_frontier as _plot_inventory_frontier

        target = (
            opt_result_or_df
            if opt_result_or_df is not None
            else self.optimize_inventory_df(**kwargs)  # type: ignore[attr-defined]
        )
        return _plot_inventory_frontier(
            target,
            budgets=budgets,
            n_points=n_points,
            max_rows=max_rows,
            ax=ax,
            title=title,
        )

    def plot_optimal_scenario(
        self,
        opt_result_or_df: Any = None,
        *,
        ts_id: str | None = None,
        ax: Any = None,
        title: str | None = None,
        **_kwargs: Any,
    ) -> Any:
        """Plot optimal price/promo schedule vs. baseline gross margin / revenue / units
        (`scenario_optimizer.plot_optimal_scenario`).
        """
        from ..scenario_optimizer import plot_optimal_scenario as _plot_optimal_scenario

        target = (
            opt_result_or_df if opt_result_or_df is not None else self.optimize_scenario()  # type: ignore[attr-defined]
        )
        return _plot_optimal_scenario(
            target,
            ts_id=ts_id or self._wb_default_ts_id(),
            ax=ax,
            title=title,
        )

    def _resolve_clearance_inputs(
        self,
        *,
        forecasts_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        model_type: str | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
        """Resolve `(predictions_df, oof_df, history_df)` across `Forecaster`, `BakeOff`, and
        `PlaygroundRun`.
        """
        if hasattr(self, "_resolve_track_k_frames"):
            preds, eff_oof, hist = self._resolve_track_k_frames(
                forecasts_df=forecasts_df,
                data=data,
                oof_df=oof_df,
                run_id=run_id,
                model_type=model_type,
            )
            panel = (
                hist
                if hist is not None
                else self._resolve_similarity_panel(data=data, run_id=run_id)
            )
            return (preds if not preds.empty else panel), eff_oof, panel

        panel = data
        if panel is None:
            panel = getattr(self, "panel_df", None)
        if panel is None:
            panel = getattr(self, "series", None)

        preds = forecasts_df
        eff_oof = oof_df
        if preds is None and hasattr(self, "predictions"):
            raw_preds = getattr(self, "predictions", None)
            if raw_preds is not None and not raw_preds.empty:
                preds = raw_preds.copy()
                champ_fn = getattr(self, "_champion_model", None)
                eff_m = champ_fn(model_type) if callable(champ_fn) else model_type
                if eff_m is not None and "model_type" in preds.columns:
                    sub = preds[preds["model_type"].astype(str) == str(eff_m)]
                    if not sub.empty:
                        preds = sub.copy()
            if eff_oof is None:
                eff_oof = getattr(self, "oof", None)
        elif preds is None and hasattr(self, "result"):
            res_cell = getattr(self, "result", None)
            if res_cell is not None and not res_cell.predictions.empty:
                preds = res_cell.predictions.assign(
                    ts_id=res_cell.ts_id, model_type=res_cell.model_type
                )
                if eff_oof is None and res_cell.oof is not None and not res_cell.oof.empty:
                    eff_oof = res_cell.oof.assign(
                        ts_id=res_cell.ts_id, model_type=res_cell.model_type
                    )

        if panel is None:
            panel = self._resolve_similarity_panel(data=data, run_id=run_id)
        return (preds if preds is not None and not preds.empty else panel), eff_oof, panel

    def _default_clearance_covariate_and_hierarchy_cols(
        self,
        kwargs: dict[str, Any],
    ) -> None:
        """Populate default `covariate_cols` and `hierarchy_cols` from `self._config` when unset."""
        if "covariate_cols" not in kwargs:
            covs = list(
                dict.fromkeys(
                    [
                        *getattr(self._config.features, "future_covariates", ()),
                        *getattr(self._config.features, "past_covariates", ()),
                    ]
                )
            )
            if covs:
                kwargs["covariate_cols"] = covs
        if (
            "hierarchy_cols" not in kwargs
            and getattr(self._config, "hierarchy", None) is not None
            and getattr(self._config.hierarchy, "enabled", False)
            and getattr(self._config.hierarchy, "levels", None)
        ):
            kwargs["hierarchy_cols"] = list(self._config.hierarchy.levels)

    def optimize_clearance(
        self,
        *,
        forecasts_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        model_type: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Solve the lifecycle markdown, perishable expiry, and shelf-space reclamation MILP
        (`clearance_optimizer.optimize_clearance`).
        """
        from ..clearance_optimizer import optimize_clearance as _optimize_clearance

        preds, eff_oof, hist = self._resolve_clearance_inputs(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
        )
        self._default_clearance_covariate_and_hierarchy_cols(kwargs)
        return _optimize_clearance(
            preds,
            history_df=kwargs.pop("history_df", hist),
            oof_df=eff_oof,
            model_type=model_type,
            ts_id_col=self._config.data.ts_id_col,
            date_col=self._config.data.date_col,
            target_col=self._config.data.target_col,
            horizon=self._config.data.horizon,
            freq=self._config.data.freq,
            **kwargs,
        )

    def optimize_clearance_df(
        self,
        *,
        summary: bool = False,
        forecasts_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        model_type: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Solve the lifecycle markdown, perishable expiry, and shelf-space reclamation MILP and
        return a tidy schedule or per-SKU summary DataFrame
        (`clearance_optimizer.optimize_clearance_df`).
        """
        res = self.optimize_clearance(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
            **kwargs,
        )
        out = res.summary_df.copy() if summary else res.schedule_df.copy()
        out.attrs["clearance_result"] = res
        out.attrs["status"] = res.status
        out.attrs["is_feasible"] = res.is_feasible
        out.attrs["relaxation_hint"] = res.relaxation_hint
        out.attrs["hierarchy_rollup_df"] = res.hierarchy_rollup_df
        return out

    def plot_clearance_schedule(
        self,
        result_or_df: Any = None,
        *,
        ts_id: str | None = None,
        ax: Any = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Plot the optimal markdown discount ladder, inventory depletion trajectory, and SKU
        profit summary (`clearance_optimizer.plot_clearance_schedule`).
        """
        from ..clearance_optimizer import plot_clearance_schedule as _plot_clearance_schedule

        target = result_or_df if result_or_df is not None else self.optimize_clearance(**kwargs)
        return _plot_clearance_schedule(
            target,
            ts_id=ts_id or self._wb_default_ts_id(),
            ax=ax,
            title=title,
        )

    def optimize_contract_volume(
        self,
        *,
        forecasts_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        model_type: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Solve multi-SKU vendor contract volume, tiered rebate, and Take-or-Pay optimization
        (`clearance_optimizer.optimize_contract_volume`).
        """
        from ..clearance_optimizer import optimize_contract_volume as _optimize_contract_volume

        preds, eff_oof, hist = self._resolve_clearance_inputs(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
        )
        self._default_clearance_covariate_and_hierarchy_cols(kwargs)
        return _optimize_contract_volume(
            preds,
            history_df=kwargs.pop("history_df", hist),
            oof_df=eff_oof,
            model_type=model_type,
            ts_id_col=self._config.data.ts_id_col,
            date_col=self._config.data.date_col,
            target_col=self._config.data.target_col,
            horizon=self._config.data.horizon,
            freq=self._config.data.freq,
            **kwargs,
        )

    def optimize_contract_volume_df(
        self,
        *,
        summary: bool = False,
        forecasts_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        model_type: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Solve multi-SKU vendor contract volume, tiered rebate, and Take-or-Pay optimization and
        return a tidy schedule or per-SKU summary DataFrame
        (`clearance_optimizer.optimize_contract_volume_df`).
        """
        res = self.optimize_contract_volume(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
            **kwargs,
        )
        out = res.summary_df.copy() if summary else res.schedule_df.copy()
        out.attrs["contract_result"] = res
        out.attrs["status"] = res.status
        out.attrs["is_feasible"] = res.is_feasible
        out.attrs["relaxation_hint"] = res.relaxation_hint
        out.attrs["hierarchy_rollup_df"] = res.hierarchy_rollup_df
        return out

    def optimize_assortment(
        self,
        *,
        forecasts_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        model_type: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Solve the assortment rationalization & delisting demand-transference MILP
        (`clearance_optimizer.optimize_assortment`).
        """
        from ..clearance_optimizer import optimize_assortment as _optimize_assortment

        preds, eff_oof, hist = self._resolve_clearance_inputs(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
        )
        self._default_clearance_covariate_and_hierarchy_cols(kwargs)
        return _optimize_assortment(
            preds,
            history_df=kwargs.pop("history_df", hist),
            oof_df=eff_oof,
            model_type=model_type,
            ts_id_col=self._config.data.ts_id_col,
            date_col=self._config.data.date_col,
            target_col=self._config.data.target_col,
            horizon=self._config.data.horizon,
            freq=self._config.data.freq,
            **kwargs,
        )

    def optimize_assortment_df(
        self,
        *,
        transference: bool = False,
        forecasts_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        model_type: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Solve the assortment rationalization & delisting demand-transference MILP and return a
        tidy SKU decision or pairwise transference DataFrame
        (`clearance_optimizer.optimize_assortment_df`).
        """
        res = self.optimize_assortment(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
            **kwargs,
        )
        out = res.transference_df.copy() if transference else res.assortment_df.copy()
        out.attrs["assortment_result"] = res
        out.attrs["status"] = res.status
        out.attrs["is_feasible"] = res.is_feasible
        out.attrs["relaxation_hint"] = res.relaxation_hint
        out.attrs["hierarchy_rollup_df"] = res.hierarchy_rollup_df
        return out

    def optimize_prepacks(
        self,
        *,
        forecasts_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        model_type: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Solve the Simplex Size-Curve & Integer Pre-Pack Allocation MILP
        (`inventory_optimizer.optimize_prepacks`).
        """
        from ..inventory_optimizer import optimize_prepacks as _optimize_prepacks

        preds, eff_oof, hist = self._resolve_clearance_inputs(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
        )
        return _optimize_prepacks(
            preds,
            history_df=kwargs.pop("history_df", hist),
            oof_df=eff_oof,
            model_type=model_type,
            ts_id_col=self._config.data.ts_id_col,
            **kwargs,
        )

    def optimize_prepacks_df(
        self,
        *,
        summary: bool = False,
        forecasts_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        model_type: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Solve the Simplex Size-Curve & Integer Pre-Pack Allocation MILP and return a tidy
        allocation or pack-order DataFrame (`inventory_optimizer.optimize_prepacks_df`).
        """
        res = self.optimize_prepacks(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
            **kwargs,
        )
        out = res.pack_orders_df.copy() if summary else res.allocation_df.copy()
        out.attrs["prepack_result"] = res
        out.attrs["status"] = res.status
        out.attrs["is_feasible"] = res.is_feasible
        out.attrs["relaxation_hint"] = res.relaxation_hint
        out.attrs["size_curves_df"] = res.size_curves_df
        return out

    def optimize_rebalancing(
        self,
        *,
        forecasts_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        model_type: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Solve the Hitchcock–Koopmans Lateral Store-to-Store / Depot Inventory Rebalancing LP
        (`inventory_optimizer.optimize_rebalancing`).
        """
        from ..inventory_optimizer import optimize_rebalancing as _optimize_rebalancing

        preds, eff_oof, _hist = self._resolve_clearance_inputs(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
        )
        return _optimize_rebalancing(
            preds,
            oof_df=eff_oof,
            model_type=model_type,
            ts_id_col=self._config.data.ts_id_col,
            **kwargs,
        )

    def optimize_rebalancing_df(
        self,
        *,
        summary: bool = False,
        forecasts_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        model_type: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Solve the Hitchcock–Koopmans Lateral Store-to-Store / Depot Inventory Rebalancing LP and
        return a tidy lane transfer or node summary DataFrame
        (`inventory_optimizer.optimize_rebalancing_df`).
        """
        res = self.optimize_rebalancing(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
            **kwargs,
        )
        out = res.node_summary_df.copy() if summary else res.transfers_df.copy()
        out.attrs["rebalancing_result"] = res
        out.attrs["status"] = res.status
        out.attrs["is_feasible"] = res.is_feasible
        out.attrs["relaxation_hint"] = res.relaxation_hint
        return out

    def sop_summary_df(
        self,
        run_id: str | None = None,
        *,
        limit: int = 25,
    ) -> pd.DataFrame:
        """Return an offline Executive S&OP Scorecard DataFrame mirroring `v_executive_sop_summary`
        for this `PlaygroundRun` or `BakeOff`.
        """
        from ..bq_agent.offline import build_offline_sop_summary_df

        _ = limit
        return build_offline_sop_summary_df(self, run_id=run_id, default_n_series=1)

    def ask(
        self,
        question: str,
        *,
        conversation_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Answer a natural-language forecasting question over this offline `PlaygroundRun` or
        `BakeOff` (`bq_agent.offline.ask_offline`).
        """
        from ..bq_agent.offline import ask_offline

        return ask_offline(self, question, conversation_id=conversation_id)
