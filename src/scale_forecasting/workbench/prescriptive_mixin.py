"""Temporal reconciliation, goal-seek, monotonicity, promo elasticity, and cold-start methods."""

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


class WorkbenchPrescriptiveMixin:
    """Reconciliation, Goal-Seek, elasticity, and cold-start methods for Forecaster."""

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
        def _effective_config_for_run(self, run_id: str) -> RunConfig: ...
        def _resolve_similarity_panel(
            self, data: pd.DataFrame | None = None, run_id: str | None = None
        ) -> pd.DataFrame: ...

    def _resolve_track_k_frames(
        self,
        *,
        forecasts_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        model_type: str | None = None,
        limit: int = 20000,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
        """Resolve `(predictions_df, oof_df, history_df)` from session, local data, or BQ."""
        import pandas as pd

        hist_df = data if data is not None else self._data
        eff_oof = oof_df
        preds_df = forecasts_df

        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            if hist_df is None:
                hist_df = self._auto_session.data_df
            if eff_oof is None and not self._auto_session.oof_df.empty:
                eff_oof = self._auto_session.oof_df
            if preds_df is None and not self._auto_session.raw_predictions_df.empty:
                preds_df = self._auto_session.raw_predictions_df.copy()

        if (
            preds_df is None
            and self._predictions_df is not None
            and (run_id is None or run_id == self.run_id)
        ):
            preds_df = self._predictions_df.copy()
            if "segment" in preds_df.columns:
                preds_df = preds_df[preds_df["segment"] == "forecast"].copy()
            if eff_oof is None and self._oof_df is not None:
                eff_oof = self._oof_df.copy()

        if preds_df is None and hist_df is not None and run_id is None:
            from ..engines.spark_io import run_group

            models_to_run = (
                [model_type] if model_type is not None else (list(self._config.models) or ["theta"])
            )
            run_cfg = self._config
            id_col = run_cfg.data.ts_id_col
            if not hist_df.empty and id_col in hist_df.columns:
                max_len = int(hist_df.groupby(id_col).size().max())
                bt = run_cfg.backtest
                needed = bt.min_train + bt.horizon + max(0, bt.n_folds - 1) * bt.step + bt.gap
                if max_len < needed and max_len >= 6:
                    eff_h = min(bt.horizon, max(1, max_len // 3))
                    eff_n_folds = max(1, bt.n_folds)
                    eff_step = min(bt.step, eff_h)
                    eff_min_train = min(
                        bt.min_train,
                        max(2, max_len - eff_h - (eff_n_folds - 1) * eff_step - bt.gap),
                    )
                    run_cfg = run_cfg.model_copy(
                        update={
                            "backtest": bt.model_copy(
                                update={
                                    "enabled": True,
                                    "horizon": eff_h,
                                    "step": eff_step,
                                    "min_train": eff_min_train,
                                }
                            )
                        }
                    )
            cells, _ = run_group(hist_df, run_cfg, models=models_to_run)
            ok_cells = [c for c in cells if c.status == "ok" and not c.predictions.empty]
            if ok_cells:
                preds_df = pd.concat(
                    [
                        c.predictions.assign(ts_id=c.ts_id, model_type=c.model_type)
                        for c in ok_cells
                    ],
                    ignore_index=True,
                )
            oof_cells = [
                c for c in cells if c.status == "ok" and c.oof is not None and not c.oof.empty
            ]
            if eff_oof is None and oof_cells:
                eff_oof = pd.concat(
                    [
                        c.oof.assign(ts_id=c.ts_id, model_type=c.model_type)
                        for c in oof_cells
                        if c.oof is not None
                    ],
                    ignore_index=True,
                )
            if data is None and model_type is None:
                if preds_df is not None and self._predictions_df is None:
                    self._predictions_df = preds_df.copy()
                if eff_oof is not None and self._oof_df is None:
                    self._oof_df = eff_oof.copy()

        if preds_df is None:
            from ..registry.reads import read_oof, read_predictions

            rid = run_id or self.run_id
            model_filter = [model_type] if model_type and model_type not in ("all", "*") else None
            pred_rows = read_predictions(
                rid, models=model_filter, limit=limit, settings=self._settings
            )
            preds_df = pd.DataFrame.from_records(pred_rows) if pred_rows else pd.DataFrame()
            if eff_oof is None:
                oof_rows = read_oof(rid, models=model_filter, limit=limit, settings=self._settings)
                eff_oof = pd.DataFrame.from_records(oof_rows) if oof_rows else None
            if hist_df is None:
                try:
                    from ..engines.bigquery_names import source_ref
                    from ..engines.bigquery_sql import series_filter
                    from ..registry.reads import resolve_settings

                    resolved = resolve_settings(self._settings)
                    source = source_ref(self._config, resolved.dataset_ref)
                    idc, datec = self._config.data.ts_id_col, self._config.data.date_col
                    sfilter = series_filter(self._config, source, idc)
                    where_clause = f" WHERE {sfilter}" if sfilter else ""
                    sql = f"SELECT * FROM `{source}`{where_clause} ORDER BY `{idc}`, `{datec}`"
                    client = bigquery_client(resolved.project_id)
                    df_src = client.query(sql).to_dataframe()
                    if not df_src.empty:
                        hist_df = df_src
                except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
                    _log.warning(
                        "Failed to read source history `%s` in _resolve_track_k_frames: %s",
                        self._config.data.source_table,
                        _sup_exc,
                    )

        if preds_df is not None and "segment" in preds_df.columns:
            fc_mask = preds_df["segment"] == "forecast"
            if fc_mask.any():
                preds_df = preds_df[fc_mask].copy()

        return (
            preds_df if preds_df is not None else pd.DataFrame(),
            eff_oof,
            hist_df,
        )

    def temporal_reconcile_df(
        self,
        *,
        data: pd.DataFrame | None = None,
        forecasts_df: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        method: str | None = None,
        model_type: str | None = None,
        aggregations: Sequence[int] | None = None,
        temporal_aggregations: Sequence[int] | None = None,
        cross_sectional: bool | None = None,
        spatial_temporal_weight: float | str | None = None,
        return_aggregations: bool = False,
        limit: int = 20000,
    ) -> Any:
        """Reconcile forecasts across temporal aggregations (`THieF`) or simultaneously across
        cross-sectional and temporal hierarchies (`cross_temporal_mint`).
        """
        from ..reconciliation import build_hierarchy
        from ..temporal_reconciliation import (
            reconcile_cross_temporal,
            reconcile_temporal_forecasts,
        )

        preds_df, eff_oof, hist_df = self._resolve_track_k_frames(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
            limit=limit,
        )
        if forecasts_df is None and not preds_df.empty and "model_type" in preds_df.columns:
            target_models = (
                {model_type}
                if model_type is not None and model_type not in ("all", "*")
                else set(self._config.models)
            )
            if target_models and any(
                m in target_models for m in preds_df["model_type"].astype(str).unique()
            ):
                preds_df = preds_df[preds_df["model_type"].astype(str).isin(target_models)].copy()
                if eff_oof is not None and not eff_oof.empty and "model_type" in eff_oof.columns:
                    eff_oof = eff_oof[eff_oof["model_type"].astype(str).isin(target_models)].copy()
        eff_aggs = (
            temporal_aggregations
            if temporal_aggregations is not None
            else (
                aggregations
                if aggregations is not None
                else self._config.hierarchy.temporal_aggregations
            )
        )
        eff_method = method or (
            self._config.hierarchy.reconciliation_methods[0]
            if self._config.hierarchy.reconciliation_methods
            else "mint_shrink"
        )
        has_hier = bool(
            self._config.hierarchy.levels or self._config.hierarchy.similarity_hierarchy
        )
        use_cross_sectional = (
            cross_sectional
            if cross_sectional is not None
            else bool(
                self._config.hierarchy.cross_temporal
                or eff_method == "cross_temporal_mint"
                or (
                    self._config.hierarchy.enabled
                    and has_hier
                    and hist_df is not None
                    and not hist_df.empty
                )
            )
        )
        if use_cross_sectional and has_hier and hist_df is not None and not hist_df.empty:
            needed = {c for lvl in self._config.hierarchy.levels for c in lvl}
            if needed.issubset(hist_df.columns) or self._config.hierarchy.similarity_hierarchy:
                panel_df, hier_spec = build_hierarchy(hist_df, self._config)
                return reconcile_cross_temporal(
                    preds_df,
                    hier_spec,
                    history_df=panel_df,
                    oof_df=eff_oof,
                    cfg=self._config,
                    freq=self._config.data.freq,
                    temporal_aggregations=eff_aggs,
                    method=eff_method,
                    middle_level=self._config.hierarchy.middle_level,
                    spatial_temporal_weight=spatial_temporal_weight,  # type: ignore[arg-type]
                    return_aggregations=return_aggregations,
                    ts_id_col=self._config.data.ts_id_col,
                    target_col=self._config.data.target_col,
                )

        return reconcile_temporal_forecasts(
            preds_df,
            history_df=hist_df,
            oof_df=eff_oof,
            cfg=self._config,
            freq=self._config.data.freq,
            horizon=self._config.data.horizon,
            temporal_aggregations=eff_aggs,
            method=eff_method if eff_method != "cross_temporal_mint" else "mint_shrink",
            model_type=model_type,
            return_aggregations=return_aggregations,
            ts_id_col=self._config.data.ts_id_col,
            target_col=self._config.data.target_col,
        )

    temporal_reconcile = temporal_reconcile_df

    def sample_coherent_paths(
        self,
        *,
        data: pd.DataFrame | None = None,
        forecasts_df: pd.DataFrame | None = None,
        predictions_df: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        spec: Any = None,
        hier_spec: Any = None,
        model_type: str | None = None,
        n_paths: int = 200,
        seed: int = 42,
        method: str | None = None,
        nonneg: bool = False,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Draw ``n_paths`` coherent probabilistic trajectory scenarios satisfying cross-sectional
        and/or temporal aggregation constraints (`temporal_reconciliation.sample_coherent_paths`).
        """
        from ..reconciliation import build_hierarchy
        from ..temporal_reconciliation import sample_coherent_paths as _sample_coherent_paths

        eff_fc = forecasts_df if forecasts_df is not None else predictions_df
        preds_df, eff_oof, hist_df = self._resolve_track_k_frames(
            forecasts_df=eff_fc,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
            limit=limit,
        )
        eff_spec = spec if spec is not None else hier_spec
        if (
            eff_spec is None
            and (self._config.hierarchy.levels or self._config.hierarchy.similarity_hierarchy)
            and hist_df is not None
            and not hist_df.empty
        ):
            needed = {c for lvl in self._config.hierarchy.levels for c in lvl}
            if needed.issubset(hist_df.columns) or self._config.hierarchy.similarity_hierarchy:
                hist_df, eff_spec = build_hierarchy(hist_df, self._config)
        eff_method = method or (
            self._config.hierarchy.reconciliation_methods[0]
            if self._config.hierarchy.reconciliation_methods
            else "mint_shrink"
        )
        return _sample_coherent_paths(
            preds_df,
            eff_spec,
            history_df=hist_df,
            oof_df=eff_oof,
            cfg=self._config,
            n_paths=n_paths,
            seed=seed,
            method=eff_method,
            nonneg=nonneg,
        )

    def allocate_target(
        self,
        target_total: Any = None,
        _second_arg: Any = None,
        *,
        target: Any = None,
        targets: Any = None,
        target_sum: Any = None,
        horizon_total: float | None = None,
        forecasts_df: pd.DataFrame | None = None,
        predictions_df: pd.DataFrame | None = None,
        data: pd.DataFrame | None = None,
        history_df: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        node_id: str | None = None,
        target_node: str = "__total__",
        period: Sequence[Any] | str | None = None,
        target_dates: Sequence[Any] | str | None = None,
        target_mode: str = "auto",
        target_metric: str = "auto",
        locked_nodes: Sequence[str] | Mapping[str, float] | None = None,
        locks: Sequence[str] | Mapping[str, float] | None = None,
        lower_bounds: Mapping[str, float] | Sequence[float] | Any = None,
        upper_bounds: Mapping[str, float] | Sequence[float] | Any = None,
        bounds: Any = None,
        floor: float | None = 0.0,
        cap: float | None = None,
        ceiling: float | None = None,
        nonneg: bool = True,
        method: str = "mint_shrink",
        weights: Any = None,
        smoothness_weight: float = 0.0,
        hier_spec: Any = None,
        spec: Any = None,
        model_type: str | None = None,
        scenario: str | None = None,
        price_col: str | Mapping[str, float] | float | None = None,
        prices: Mapping[str, float] | float | pd.DataFrame | None = None,
        unit_cost: float | Mapping[str, float] | str | None = None,
        include_inventory_impact: bool = False,
        lead_time: float = 7.0,
        lead_time_std: float = 0.0,
        service_level: float | None = 0.95,
        inventory_params: Mapping[str, Any] | None = None,
        return_result: bool = False,
        limit: int = 20000,
    ) -> Any:
        """Optimally disaggregate a top-down or regional target across leaf series and dates via
        constrained Minimum-Trace Quadratic Programming (`goal_seek.allocate_target`).
        """
        import pandas as pd

        from ..goal_seek import allocate_target as _allocate_target

        eff_forecasts = forecasts_df if forecasts_df is not None else predictions_df
        eff_target = target_total
        if (
            isinstance(target_total, pd.DataFrame)
            and ("yhat" in target_total.columns or "scenario_yhat" in target_total.columns)
            and eff_forecasts is None
        ):
            eff_forecasts = target_total
            eff_target = _second_arg

        preds_df, eff_oof, hist_df = self._resolve_track_k_frames(
            forecasts_df=eff_forecasts,
            data=data if data is not None else history_df,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
            limit=limit,
        )
        return _allocate_target(
            preds_df,
            target_total=eff_target,
            target=target,
            targets=targets,
            target_sum=target_sum,
            horizon_total=horizon_total,
            node_id=node_id,
            target_node=target_node,
            period=period,
            target_dates=target_dates,
            target_mode=target_mode,  # type: ignore[arg-type]
            target_metric=target_metric,  # type: ignore[arg-type]
            locked_nodes=locked_nodes,
            locks=locks,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            bounds=bounds,
            floor=floor if floor is not None else self._config.output.floor,
            cap=cap
            if cap is not None
            else (ceiling if ceiling is not None else self._config.output.cap),
            nonneg=nonneg,
            method=method,
            weights=weights,
            smoothness_weight=smoothness_weight,
            hier_spec=hier_spec,
            spec=spec,
            cfg=self._config,
            history_df=hist_df,
            oof_df=eff_oof,
            price_col=price_col,
            prices=prices,
            unit_cost=unit_cost,
            include_inventory_impact=include_inventory_impact,
            lead_time=lead_time,
            lead_time_std=lead_time_std,
            service_level=service_level,
            inventory_params=inventory_params,
            model_type=model_type,
            scenario=scenario,
            date_col=self._config.data.date_col,
            ts_id_col=self._config.data.ts_id_col,
            target_col=self._config.data.target_col,
            return_result=return_result,
        )

    def audit_monotonicity_df(
        self,
        sim_df: pd.DataFrame,
        *,
        constraints: Mapping[str, int] | None = None,
        scenarios: Mapping[str, Mapping[str, Any]] | None = None,
        tol: float = 1e-6,
    ) -> pd.DataFrame:
        """Audit counterfactual ``simulate_scenarios`` predictions for directional monotonicity
        compliance (`monotonicity.audit_scenario_monotonicity`).
        """
        from ..monotonicity import audit_scenario_monotonicity

        eff_constraints = (
            constraints
            if constraints is not None
            else dict(self._config.features.monotonic_constraints)
        )
        return audit_scenario_monotonicity(
            sim_df,
            constraints=eff_constraints,
            scenarios=scenarios,
            tol=tol,
        )

    audit_scenario_monotonicity = audit_monotonicity_df

    def promo_elasticity_df(
        self,
        data: pd.DataFrame | None = None,
        *,
        promo_col: str | None = None,
        price_col: str | None = None,
        confounders: Sequence[str] | None = None,
        summary: bool = False,
        use_similarity_priors: bool = True,
        similarity_pooling: bool | None = None,
        similarity_weight: float | None = None,
        similarity_matrix: pd.DataFrame | Any = None,
        similarity_method: str | None = None,
        adstock_decay: float | str = 0.0,
        include_halo: bool = True,
        run_id: str | None = None,
    ) -> pd.DataFrame:
        """Compute cross-fitted Double-ML promo & price elasticity decomposition
        (`elasticity.compute_promo_elasticity_decomposition`).
        """
        from ..data_gen.samples import sample_data
        from ..elasticity import compute_promo_elasticity_decomposition, summarize_promo_elasticity

        panel = data
        if panel is None and self._data is not None:
            panel = self._data
        if (
            panel is None
            and self._auto_session is not None
            and self._auto_session.data_df is not None
        ):
            panel = self._auto_session.data_df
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
                    f"promo_elasticity_df: {exc}"
                ) from exc
            if df.empty:
                raise RegistryError(
                    f"Source table `{source}` returned 0 rows for run_id={run_id!r}; pass "
                    "explicit `data=` to run offline."
                )
            panel = df
        if panel is None:
            panel = sample_data(
                n_series=min(self._config.data.series_limit or 3, 5),
                freq=self._config.data.freq,
                with_exog=True,
            )
        eff_use_sim = (
            bool(similarity_pooling)
            and (similarity_weight is None or float(similarity_weight) > 0.0)
            if similarity_pooling is not None
            else (
                bool(use_similarity_priors)
                and (similarity_weight is None or float(similarity_weight) > 0.0)
            )
        )
        eff_sim_method = similarity_method or self._config.features.similarity_method
        decomp = compute_promo_elasticity_decomposition(
            panel,
            ts_id_col=self._config.data.ts_id_col,
            date_col=self._config.data.date_col,
            target_col=self._config.data.target_col,
            promo_col=promo_col,
            price_col=price_col,
            confounders=confounders,
            freq=self._config.data.freq,
            holidays=self._config.features.holidays,
            use_similarity_priors=eff_use_sim,
            similarity_matrix=similarity_matrix,
            similarity_method=eff_sim_method,
            adstock_decay=adstock_decay,
            include_halo=include_halo,
        )
        return summarize_promo_elasticity(decomp) if summary else decomp

    promo_elasticity = promo_elasticity_df

    def plot_promo_elasticity(
        self,
        data: pd.DataFrame | None = None,
        *,
        ts_id: str | None = None,
        promo_col: str | None = None,
        price_col: str | None = None,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot organic baseline vs. promotional lift and post-promo dip."""
        from ..elasticity import PROMO_ELASTICITY_COLUMNS, plot_promo_elasticity

        if data is not None and set(PROMO_ELASTICITY_COLUMNS).issubset(data.columns):
            decomp = data
        else:
            decomp = self.promo_elasticity_df(
                data, promo_col=promo_col, price_col=price_col, summary=False
            )
        return plot_promo_elasticity(decomp, ts_id=ts_id, ax=ax, title=title)

    def cold_start_transfer_df(
        self,
        data: pd.DataFrame | None = None,
        *,
        forecasts_df: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        run_id: str | None = None,
        min_obs: int | None = None,
        min_history_points: int = 14,
        method: str | None = None,
        matching: str | None = None,
        cold_start_matching: str | None = None,
        similarity_method: str | None = None,
        text_cols: Sequence[str] | str | None = None,
        attribute_cols: Sequence[str] | None = None,
        hierarchy_cols: Sequence[str] | None = None,
        top_k_donors: int = 3,
        model_type: str | None = None,
        limit: int = 20000,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Synthesize cold-start / NPI trajectories via analog donor matching & seasonal shape
        transfer (`cold_start.cold_start_transfer_df`).
        """
        from ..cold_start import cold_start_transfer_df as _cold_start_transfer_df

        preds_df, eff_oof, hist_df = self._resolve_track_k_frames(
            forecasts_df=forecasts_df,
            data=data,
            oof_df=oof_df,
            run_id=run_id,
            model_type=model_type,
            limit=limit,
        )
        panel = hist_df if hist_df is not None else data
        if panel is None or panel.empty:
            from ..data_gen.samples import sample_data

            panel = sample_data(
                n_series=min(self._config.data.series_limit or 3, 5),
                freq=self._config.data.freq,
                with_exog=True,
            )
        eff_matching = cold_start_matching if cold_start_matching is not None else matching
        eff_hier_cols = (
            list(hierarchy_cols)
            if hierarchy_cols is not None
            else [c for lvl in self._config.hierarchy.levels for c in lvl]
        )
        return _cold_start_transfer_df(
            panel,
            cfg=self._config,
            forecasts_df=preds_df if not preds_df.empty else None,
            oof_df=eff_oof,
            min_obs=min_obs if min_obs is not None else min_history_points,
            method=method,  # type: ignore[arg-type]
            matching=eff_matching,  # type: ignore[arg-type]
            similarity_method=similarity_method,  # type: ignore[arg-type]
            text_cols=text_cols,
            attribute_cols=attribute_cols,
            static_covariates=self._config.features.static_covariates,
            hierarchy_cols=eff_hier_cols,
            top_k_donors=top_k_donors,
            ts_id_col=self._config.data.ts_id_col,
            date_col=self._config.data.date_col,
            target_col=self._config.data.target_col,
            horizon=self._config.data.horizon,
            freq=self._config.data.freq,
            **kwargs,
        )
