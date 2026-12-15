"""Forecaster leaderboard, OOF, predictions, plotting, calibration, attributions, and ensemble "
"reads."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..errors import get_logger
from .frames import build_best_params_frame
from .registry_client import Registry

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from ..config import RunConfig
    from ..settings import Settings

_log = get_logger(__name__)


class ForecasterResultsMixin:
    """Result reader, plotting, attribution, and cross-run ensembling methods for Forecaster."""

    if TYPE_CHECKING:
        _config: RunConfig
        _settings: Settings | None
        _auto_session: Any
        _data: pd.DataFrame | None
        _oof_df: pd.DataFrame | None
        _predictions_df: pd.DataFrame | None

        @property
        def config(self) -> RunConfig: ...
        @property
        def run_id(self) -> str: ...
        def _effective_config_for_run(self, run_id: str) -> RunConfig: ...
        def _resolve_track_k_frames(
            self, **kwargs: Any
        ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]: ...
        def review_run(self, run_id: str | None = None) -> Any: ...
        def jobs(self, run_id: str | None = None) -> Any: ...

    def leaderboard_df(
        self, run_id: str | None = None, *, all_metrics: bool = False
    ) -> pd.DataFrame:
        """Return a ranked leaderboard ``DataFrame`` for ``run_id`` (default: this config's id).

        Delegates to `review_run` and `review.build_leaderboard_frame`. Pass ``all_metrics=True``
        to include ``mean_<metric>`` and ``p50_<metric>`` for all 21 evaluation metrics.
        """
        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            return self._auto_session.leaderboard_df.copy()

        if (
            self._auto_session is None
            and (self._oof_df is not None or self._data is not None)
            and (run_id is None or run_id == self.run_id)
        ):
            import numpy as np
            import pandas as pd

            from ..errors import ConfigError, ModelError
            from ..models import get_model

            _, loc_oof, _ = self._resolve_track_k_frames()
            if loc_oof is not None and not loc_oof.empty and "model_type" in loc_oof.columns:
                rows: list[dict[str, Any]] = []
                for mtype, grp in loc_oof.groupby("model_type", sort=False):
                    mtype_str = str(mtype)
                    if mtype_str.startswith("ensemble_"):
                        fam_name = "ensemble"
                    else:
                        try:
                            fam_name = get_model(mtype_str).family
                        except (ConfigError, ModelError):
                            fam_name = "unknown"
                    yt = pd.to_numeric(grp["y_true"], errors="coerce").to_numpy(dtype=np.float64)
                    yh = pd.to_numeric(grp["yhat"], errors="coerce").to_numpy(dtype=np.float64)
                    mask = np.isfinite(yt) & np.isfinite(yh)
                    denom = float(np.sum(np.abs(yt[mask]))) if np.any(mask) else 0.0
                    wape = (
                        float(np.sum(np.abs(yt[mask] - yh[mask])) / denom) if denom > 1e-12 else 0.0
                    )
                    mae = float(np.mean(np.abs(yt[mask] - yh[mask]))) if np.any(mask) else 0.0
                    n_cells = int(grp["ts_id"].nunique()) if "ts_id" in grp.columns else 1
                    rows.append(
                        {
                            "rank": 0,
                            "model_type": mtype_str,
                            "family": fam_name,
                            "n_cells": n_cells,
                            "mean_wape": wape,
                            "mean_mae": mae,
                            "wape": wape,
                            "mae": mae,
                        }
                    )
                lb = (
                    pd.DataFrame(rows)
                    .sort_values("mean_wape", kind="mergesort")
                    .reset_index(drop=True)
                )
                if not lb.empty:
                    lb["rank"] = np.arange(1, len(lb) + 1, dtype=int)
                return lb

        from ..review import build_leaderboard_frame

        return build_leaderboard_frame(self.review_run(run_id), all_metrics=all_metrics)

    def leaderboard(self, run_id: str | None = None, *, all_metrics: bool = False) -> pd.DataFrame:
        """Alias for :meth:`leaderboard_df` matching :meth:`RunResult.leaderboard`."""
        return self.leaderboard_df(run_id, all_metrics=all_metrics)

    def oof_df(
        self,
        run_id: str | None = None,
        *,
        ts_ids: Sequence[str] | None = None,
        models: Sequence[str] | None = None,
        limit: int = 50000,
    ) -> pd.DataFrame:
        """Return a ``DataFrame`` of out-of-fold (OOF) backtest predictions for ``run_id``."""
        import pandas as pd

        from ..registry.reads import read_oof

        if (
            self._oof_df is None
            and self._auto_session is None
            and self._data is not None
            and (run_id is None or run_id == self.run_id)
        ):
            self._resolve_track_k_frames(limit=limit)

        if self._oof_df is not None and (run_id is None or run_id == self.run_id):
            df = self._oof_df.copy()
            if ts_ids is not None:
                df = df[df["ts_id"].isin(list(ts_ids))]
            if models is not None:
                df = df[df["model_type"].isin(list(models))]
            return df.reset_index(drop=True)

        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            df = self._auto_session.oof_df.copy()
            if ts_ids is not None:
                df = df[df["ts_id"].isin(list(ts_ids))]
            if models is not None:
                df = df[df["model_type"].isin(list(models))]
            return df.reset_index(drop=True)

        rid = run_id or self.run_id
        rows = read_oof(
            rid,
            ts_ids=list(ts_ids) if ts_ids is not None else None,
            models=list(models) if models is not None else None,
            limit=limit,
            settings=self._settings,
        )
        return pd.DataFrame.from_records(rows) if rows else pd.DataFrame()

    def predictions_df(
        self,
        run_id: str | None = None,
        *,
        ts_id: str | None = None,
        ts_ids: Sequence[str] | None = None,
        models: Sequence[str] | None = None,
        include_history: bool = True,
        include_oof: bool = True,
        history_tail: int = 120,
        series_limit: int | None = None,
        limit: int = 10000,
    ) -> pd.DataFrame:
        """Return a tidy ``DataFrame`` of forecasts (plus optional OOF and historical actuals) for
        ``run_id``.

        Columns: ``ts_id``, ``segment`` (``"history"`` / ``"oof"`` / ``"forecast"``),
        ``model_type``, ``ds``, ``y_true``, ``yhat``, ``yhat_lower``, ``yhat_upper``, ``fold_id``.
        """
        from ..registry.reads import read_oof, read_predictions, read_series_history
        from ..review import build_predictions_frame

        if (
            self._predictions_df is None
            and self._auto_session is None
            and self._data is not None
            and (run_id is None or run_id == self.run_id)
        ):
            self._resolve_track_k_frames(limit=limit)

        if self._predictions_df is not None and (run_id is None or run_id == self.run_id):
            df = self._predictions_df.copy()
            if ts_id is not None:
                df = df[df["ts_id"] == ts_id]
            elif ts_ids is not None:
                df = df[df["ts_id"].isin(list(ts_ids))]
            if models is not None and "model_type" in df.columns:
                df = df[df["model_type"].isin(list(models))]
            return df.reset_index(drop=True)

        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            df = self._auto_session.predictions_df.copy()
            if ts_id is not None:
                df = df[df["ts_id"] == ts_id]
            elif ts_ids is not None:
                df = df[df["ts_id"].isin(list(ts_ids))]
            if models is not None:
                df = df[(df["segment"] == "history") | (df["model_type"].isin(list(models)))]
            return df.reset_index(drop=True)

        rid = run_id or self.run_id
        ts_list = [ts_id] if ts_id is not None else (list(ts_ids) if ts_ids is not None else None)
        model_list = list(models) if models is not None else None
        pred_rows = read_predictions(
            rid, ts_ids=ts_list, models=model_list, limit=limit, settings=self._settings
        )
        resolved_ts = ts_list or (
            list(dict.fromkeys(str(r["ts_id"]) for r in pred_rows)) if pred_rows else None
        )
        if series_limit is not None and resolved_ts is not None:
            resolved_ts = resolved_ts[: max(1, series_limit)]
            pred_rows = [r for r in pred_rows if str(r["ts_id"]) in set(resolved_ts)]
        oof_rows = (
            read_oof(
                rid, ts_ids=resolved_ts, models=model_list, limit=limit, settings=self._settings
            )
            if include_oof
            else None
        )
        hist_rows = (
            read_series_history(
                rid, ts_ids=resolved_ts, history_tail=history_tail, settings=self._settings
            )
            if include_history
            else None
        )
        return build_predictions_frame(pred_rows, oof_rows=oof_rows, history_rows=hist_rows)

    def plot_forecasts(
        self,
        run_id: str | None = None,
        *,
        ts_id: str | None = None,
        ts_ids: Sequence[str] | None = None,
        models: Sequence[str] | None = None,
        max_series: int = 3,
        history_tail: int = 120,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot historical actuals, backtest OOF trajectories, and future forecasts with 80%
        prediction intervals for up to ``max_series`` series on ``run_id``.
        """
        from ..registry.reads import read_predictions
        from ..review import plot_forecasts_frame

        rid = run_id or self.run_id
        effective_ts_ids = [ts_id] if ts_id is not None else ts_ids
        chosen_ts = list(effective_ts_ids)[: max(1, max_series)] if effective_ts_ids else None
        is_local = (run_id is None or run_id == self.run_id) and (
            self._predictions_df is not None
            or self._data is not None
            or (self._auto_session is not None and self._auto_session.where == "local")
        )
        if chosen_ts is None:
            if is_local:
                local_frame = self.predictions_df(
                    rid,
                    models=models,
                    include_history=True,
                    include_oof=True,
                    history_tail=history_tail,
                )
                if not local_frame.empty and "ts_id" in local_frame.columns:
                    chosen_ts = (
                        local_frame["ts_id"]
                        .astype(str)
                        .drop_duplicates()
                        .tolist()[: max(1, max_series)]
                    )
                else:
                    chosen_ts = []
                frame = (
                    local_frame[local_frame["ts_id"].astype(str).isin(chosen_ts)]
                    if chosen_ts and "ts_id" in local_frame.columns
                    else local_frame
                )
                return plot_forecasts_frame(
                    frame,
                    ts_ids=chosen_ts,
                    models=models,
                    max_series=max_series,
                    history_tail=history_tail,
                    ax=ax,
                    title=title or rid,
                )
            sample_preds = read_predictions(
                rid,
                models=list(models) if models else None,
                limit=max(500, max_series * 100),
                settings=self._settings,
            )
            chosen_ts = list(dict.fromkeys(str(r["ts_id"]) for r in sample_preds))[
                : max(1, max_series)
            ]
        frame = self.predictions_df(
            rid,
            ts_ids=chosen_ts,
            models=models,
            include_history=True,
            include_oof=True,
            history_tail=history_tail,
        )
        return plot_forecasts_frame(
            frame,
            ts_ids=chosen_ts,
            models=models,
            max_series=max_series,
            history_tail=history_tail,
            ax=ax,
            title=title or rid,
        )

    def plot_series(
        self,
        ts_id: str | None = None,
        *,
        run_id: str | None = None,
        models: Sequence[str] | None = None,
        history_tail: int = 120,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Convenience wrapper around :meth:`plot_forecasts` for a single ``ts_id``."""
        return self.plot_forecasts(
            run_id,
            ts_id=ts_id,
            models=models,
            max_series=1,
            history_tail=history_tail,
            ax=ax,
            title=title,
        )

    def hierarchy_df(self, run_id: str | None = None, *, limit: int = 20000) -> pd.DataFrame:
        """Summarize hierarchical predictions by level (``total``, ``aggregate``, ``bottom``) and
        verify additive coherence ($\\max_t |\\hat{y}_{\\text{total},t} - \\sum_b \\hat{y}_{b,t}|$)
        for ``run_id``.
        """
        from ..registry.reads import read_predictions
        from ..review import build_hierarchy_frame

        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            return build_hierarchy_frame(self._auto_session.raw_predictions_df.to_dict("records"))

        rid = run_id or self.run_id
        rows = read_predictions(rid, limit=limit, settings=self._settings)
        return build_hierarchy_frame(rows)

    def plot_hierarchy(
        self,
        run_id: str | None = None,
        *,
        model_type: str | None = None,
        limit: int = 20000,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot the top-level (``__total__``) forecast against the sum of bottom-level leaf
        forecasts for ``run_id`` to visually verify hierarchical coherence.
        """
        from ..registry.reads import read_predictions
        from ..review import plot_hierarchy_frame

        rid = run_id or self.run_id
        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            return plot_hierarchy_frame(
                self._auto_session.raw_predictions_df.to_dict("records"),
                model_type=model_type,
                ax=ax,
                title=title or rid,
            )
        rows = read_predictions(rid, limit=limit, settings=self._settings)
        return plot_hierarchy_frame(rows, model_type=model_type, ax=ax, title=title or rid)

    def best_params_df(self, run_id: str | None = None, *, limit: int = 5000) -> pd.DataFrame:
        """Return a ``DataFrame`` unpacking ``forecast_metadata.best_params`` for ``run_id``.

        Includes both Optuna HPO winning hyperparameters (for base models) and learned ensemble
        stacking weights (``nnls`` / ``ridge`` / ``xgb`` for ``ensemble_*`` rows).
        """
        from ..registry.reads import read_best_params

        rid = run_id or self.run_id
        return build_best_params_frame(read_best_params(rid, limit=limit, settings=self._settings))

    def jobs_df(self, run_id: str | None = None) -> pd.DataFrame:
        """Return a tidy ``DataFrame`` of per-family job execution traces from ``v_run_jobs`` for
        ``run_id`` (default: this config's id), including direct Google Cloud Console URLs.
        """
        from dataclasses import asdict

        import pandas as pd

        cols = [
            "family",
            "job_key",
            "system_job_id",
            "runtime",
            "status",
            "attempt",
            "hardware",
            "gpu_type",
            "spark_mode",
            "runtime_seconds",
            "console_url",
        ]
        traces = self.jobs(run_id)
        if not traces:
            return pd.DataFrame(columns=cols)
        ds_ref = self._resolved_dataset_ref()
        eff_proj = ds_ref.split(".", 1)[0] if ds_ref and "." in ds_ref else None
        eff_reg = self._settings.region if self._settings is not None else None
        records: list[dict[str, Any]] = []
        for trace in traces:
            rec = asdict(trace)
            rec["console_url"] = trace.console_url(project_id=eff_proj, region=eff_reg)
            records.append(rec)
        return pd.DataFrame.from_records(records, columns=cols)

    def console_urls(self, run_id: str | None = None, *, region: str | None = None) -> Any:
        """Return clickable Google Cloud Console & BigQuery Studio Agent deep links for this run."""
        return self.registry().console_urls(run_id=run_id or self.run_id, region=region)

    def cohorts_df(self, run_id: str | None = None) -> pd.DataFrame:
        """Return a ``DataFrame`` of backtest cohort coverage, achieved fold histograms, refit
        modes, ``staleness_gap``, and holdout-fold ``pooled_wape`` for ``run_id``.
        """
        from ..review import build_cohorts_frame

        return build_cohorts_frame(self.review_run(run_id))

    def calibration(self, run_id: str | None = None) -> Any:
        """Return the `review.CalibrationReport` for ``run_id`` (point-forecast arm selection and
        per-step prediction-interval coverage).
        """
        from ..review import calibration_report

        return calibration_report(run_id or self.run_id, settings=self._settings)

    def calibration_df(
        self,
        run_id: str | None = None,
        *,
        by: str | None = None,
    ) -> Any:
        """Return ``(arms_df, coverage_df)`` ``DataFrame``s from `calibration` for ``run_id`` (or a
        single ``DataFrame`` when ``by='horizon'`` or ``by='arms'``).
        """
        from ..review import build_calibration_frames

        arms_df, cov_df = build_calibration_frames(self.calibration(run_id))
        if by == "horizon":
            return cov_df
        if by == "arms":
            return arms_df
        return arms_df, cov_df

    def plot_calibration(
        self,
        run_id: str | None = None,
        *,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot empirical interval coverage and mean interval width by horizon step ($h = 1 \\dots
        H$) against the nominal coverage target for ``run_id``.
        """
        from ..review import plot_calibration

        return plot_calibration(self.calibration(run_id), ax=ax, title=title)

    def ensemble_weights_df(self, run_id: str | None = None, *, limit: int = 5000) -> pd.DataFrame:
        """Return a long-form ``DataFrame`` of learned ensemble stacking weights (`nnls`, `ridge`,
        `xgb`) unpacked from ``forecast_metadata.best_params`` for ``run_id``.
        """
        from ..registry.reads import read_best_params
        from ..review import build_ensemble_weights_frame

        rid = run_id or self.run_id
        return build_ensemble_weights_frame(
            read_best_params(rid, limit=limit, settings=self._settings)
        )

    def plot_ensemble_weights(
        self,
        run_id: str | None = None,
        *,
        limit: int = 5000,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot normalized base-model weights across learned ensemble strategies (`nnls`, `ridge`,
        `xgb`) as a horizontal stacked bar chart for ``run_id``.
        """
        from ..review import plot_ensemble_weights

        rid = run_id or self.run_id
        return plot_ensemble_weights(
            self.ensemble_weights_df(rid, limit=limit),
            ax=ax,
            title=title or f"{rid} — Learned Ensemble Weights",
        )

    def explain_forecast(
        self,
        run_id: str | None = None,
        *,
        ts_id: str | None = None,
        model_type: str | None = None,
        seasonal_period: int = 7,
        history_tail: int = 120,
    ) -> pd.DataFrame:
        """Decompose a series' historical trajectory, OOF backtest, and future forecast into
        structural trend, level shift, seasonal cycle, exogenous covariate attribution, and OOF
        residuals / interval width for ``run_id``.
        """
        import pandas as pd

        from ..registry.reads import read_series_covariates
        from ..review import explain_forecast_frame

        rid = run_id or self.run_id
        pred_df = self.predictions_df(
            rid,
            ts_id=ts_id,
            models=[model_type] if model_type is not None else None,
            include_history=True,
            include_oof=True,
            history_tail=history_tail,
            series_limit=1 if ts_id is None else None,
        )
        if pred_df.empty:
            return explain_forecast_frame(pred_df)
        chosen_ts = ts_id or str(pred_df["ts_id"].iloc[0])
        cov_rows = read_series_covariates(
            rid, ts_id=chosen_ts, history_tail=history_tail, settings=self._settings
        )
        cov_df = pd.DataFrame.from_records(cov_rows) if cov_rows else None
        return explain_forecast_frame(
            pred_df,
            ts_id=chosen_ts,
            model_type=model_type,
            seasonal_period=seasonal_period,
            covariate_df=cov_df,
        )

    def plot_forecast_explanation(
        self,
        run_id: str | None = None,
        *,
        ts_id: str | None = None,
        model_type: str | None = None,
        seasonal_period: int = 7,
        history_tail: int = 120,
        title: str | None = None,
    ) -> Any:
        """Render a 4-panel forecast explainability & decomposition chart for one series and model
        on ``run_id``.
        """
        from ..review import plot_forecast_explanation

        df = self.explain_forecast(
            run_id,
            ts_id=ts_id,
            model_type=model_type,
            seasonal_period=seasonal_period,
            history_tail=history_tail,
        )
        return plot_forecast_explanation(df, history_tail=history_tail, title=title)

    def attributions_df(
        self,
        run_id: str | None = None,
        *,
        ts_id: str | list[str] | None = None,
        models: str | list[str] | None = None,
        model_type: str | None = None,
        level: str = "global",
        limit: int = 5000,
    ) -> pd.DataFrame:
        """Return a tidy ``DataFrame`` of Tier 1 (``level="global"``) or Tier 2 (``level="local"``)
        feature attributions for ``run_id``.

        - ``level="global"`` reads ``forecast_metadata.fit_diagnostics["feature_attributions"]``
          and returns ``["ts_id", "model_type", "compute_engine", "feature", "importance"]``.
        - ``level="local"`` reads per-horizon-step ``forecast_predictions.explanations`` and
          returns ``["ts_id", "model_type", "compute_engine", "forecast_date", "yhat",
          "baseline_score", "feature", "attribution"]``.
        """
        from ..registry.reads import read_feature_attributions
        from ..review import build_attributions_frame

        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            return self._auto_session.attributions_df.copy()

        rid = run_id or self.run_id
        ts_list = [ts_id] if isinstance(ts_id, str) else (list(ts_id) if ts_id else None)
        eff_models = models if models is not None else model_type
        model_list = (
            [eff_models]
            if isinstance(eff_models, str)
            else (list(eff_models) if eff_models else None)
        )
        rows = read_feature_attributions(
            rid,
            ts_ids=ts_list,
            models=model_list,
            level=level,
            limit=limit,
            settings=self._settings,
        )
        return build_attributions_frame(rows, level=level)

    def plot_attributions(
        self,
        run_id: str | None = None,
        *,
        ts_id: str | None = None,
        model_type: str | None = None,
        level: str = "global",
        top_k: int = 12,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot Tier 1 global driver importance or Tier 2 per-horizon-step local feature
        attributions for ``run_id``.
        """
        from ..review import plot_attributions

        df = self.attributions_df(
            run_id,
            ts_id=ts_id,
            models=[model_type] if model_type else None,
            level=level,
        )
        return plot_attributions(
            df,
            ts_id=ts_id,
            model_type=model_type,
            top_k=top_k,
            ax=ax,
            title=title,
        )

    def reensemble(
        self,
        strategies: list[str] | None = None,
        *,
        run_id: str | None = None,
    ) -> str:
        """Execute post-hoc re-ensembling on an already-completed run without re-fitting base
        models; return the resulting ``ensemble_id``.

        Delegates to `ensemble_run.run_ensembles` with ``strategies`` overriding the config's
        ``ensemble.strategies`` block. New strategies land under a distinct ``ensemble_id`` and
        appear alongside existing ensembles on ``v_model_leaderboard``.
        """
        from ..ensemble_run import override_ensemble as _override_ensemble
        from ..ensemble_run import run_ensembles
        from ..registry.ids import make_ensemble_id
        from ..registry.tables import resolve_settings

        cfg = _override_ensemble(self._config, strategies)
        if not cfg.ensemble.enabled:
            cfg = _override_ensemble(
                self._config, list(cfg.ensemble.strategies) or ["mean", "median", "inverse_error"]
            )
        rid = run_id or self.run_id
        resolved = resolve_settings(self._settings)
        run_ensembles(cfg, rid, settings=resolved)
        return make_ensemble_id(cfg.ensemble)

    def ensemble_runs(
        self,
        source_run_ids: Sequence[str],
        strategies: list[str] | None = None,
        *,
        target_run_id: str | None = None,
    ) -> str:
        """Blend base models across multiple completed runs into a consolidated cross-run ensemble;
        return ``target_run_id``.

        Convenience forwarder to `Registry.ensemble_runs` (`ensemble_run.ensemble_cross_runs`). If
        ``source_run_ids`` contains a single run id distinct from ``self.run_id``, ``self.run_id``
        is automatically prepended so ``forecaster_b.ensemble_runs([run_a_id])`` combines ``run_b``
        with ``run_a``.
        """
        ids = list(source_run_ids)
        if len(ids) == 1 and ids[0] != self.run_id:
            ids = [self.run_id, ids[0]]
        return self.registry().ensemble_runs(
            ids, strategies=strategies, target_run_id=target_run_id
        )

    def _resolved_dataset_ref(self) -> str | None:
        """``project.dataset`` from the injected/resolved `Settings`, or ``None`` if
        unresolvable (missing ``SF_*`` env) — keeps `review` graceful offline.

        The **registry** dataset: what a `RunResult` points at is the results + views, not the
        source panel."""
        settings = self._settings
        if settings is None:
            from ..errors import ConfigError
            from ..settings import Settings

            try:
                settings = Settings.resolve()
            except ConfigError:
                return None
        return settings.registry_dataset_ref

    def registry(self) -> Registry:
        """A `Registry` handle for the registry this config's runs land in.

        The lifecycle verbs (`Registry.doctor`, `Registry.drop_run`, …) are keyed on the *registry*,
        not on a config, so they live on their own object — but reaching them from the `Forecaster`
        you already have is the common case (`f.registry().drop_run(f.run_id)`).
        """
        return Registry(settings=self._settings)
