"""Anomalies, change-points, exceptions, HTML report export, S&OP, and BQ Agent chat methods."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..registry.tables import bigquery_client

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from ..config import RunConfig
    from ..settings import Settings

from ..errors import get_logger

_log = get_logger(__name__)


class WorkbenchReportingMixin:
    """Monitoring, reporting, S&OP, and conversational agent methods for Forecaster."""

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
        def autofocus_ledger_df(self) -> pd.DataFrame: ...
        def registry(self) -> Any: ...
        def fva_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def horizon_decay_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def bias_report_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def inventory_policy_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def realized_accuracy_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def score_realized(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def revision_stability_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def promo_elasticity_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def scenarios_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def goal_seek_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def aci_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def tail_risk_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def cold_start_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def similarity_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def similarity_clusters_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def recommend_substitutes_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def emerging_trends_df(self, *args: Any, **kwargs: Any) -> pd.DataFrame: ...
        def _resolve_track_k_frames(
            self, **kwargs: Any
        ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]: ...
        def _effective_config_for_run(self, run_id: str) -> RunConfig: ...

    def detect_anomalies_df(
        self,
        run_id: str | None = None,
        *,
        model_name: str | None = None,
        anomaly_prob_threshold: float = 0.95,
        cutoff_back_steps: int | None = None,
        anomalies_only: bool = False,
        actuals_df: pd.DataFrame | None = None,
        engine: str = "auto",
        limit: int = 50000,
    ) -> pd.DataFrame:
        """Detect time-series anomalies across any of the 37 models, 8 ensembles, or past runs.

        Supports four complementary execution paths controlled by ``model_name`` and ``engine``:

        1. **In-database BigQuery ML (`engine="auto"` or `"bqml"` with `arima_plus` / `timesfm`):**
           Runs `ML.DETECT_ANOMALIES(MODEL ...)` for `arima_plus` / `arima_plus@xreg` or serverless
           `AI.DETECT_ANOMALIES` (`TimesFM`) directly in BigQuery. If inspecting an older past
           ``run_id`` whose BQML model object was already dropped and ``engine="auto"``,
           automatically falls back to the stored ``backtest_oof`` intervals.
        2. **Universal Model / Ensemble OOF (`model_name="<any model>"`, `"ensemble_*"`, `"all"`,
           or `engine="oof"`):** Scores stored ``backtest_oof`` out-of-fold predictions and
           calibrated prediction intervals for **any** statistical, ML, deep-learning, Vertex AI
           AutoML, BigQuery ML, or ensemble model on current or past runs via
           :func:`diagnostics.compute_anomalies` — zero re-fitting required.
        3. **Forward Forecast Realized Actuals (`actuals_df=...`):** Joins published
           ``forecast_predictions`` intervals against newly arrived ``actuals_df`` to flag live
           post-cutoff anomalies.
        4. **Model-Free STL + Robust MAD (`model_name="stl"` or `engine="stl"`):** Decomposes raw
           historical series when no backtest OOF intervals are available.

        Returns a tidy ``DataFrame`` with columns ``["ts_id", "model_type", "ds", "y", "yhat",
        "lower_bound", "upper_bound", "anomaly_probability", "is_anomaly"]``.
        """
        import pandas as pd

        from ..diagnostics import compute_anomalies
        from ..registry.reads import (
            read_oof,
            read_predictions,
            read_series_history,
            resolve_settings,
        )

        rid = run_id or self.run_id
        eff_cfg = self._effective_config_for_run(rid)
        eff_qs = eff_cfg.output.effective_quantiles
        if len(eff_qs) >= 2:
            raw_conf = round(float(max(eff_qs) - min(eff_qs)), 6)
            conf_level = min(0.999, max(0.01, raw_conf))
        else:
            conf_level = 0.80
        freq = str(eff_cfg.data.freq)

        # Mode 3: Forward predictions scored against newly arrived actuals_df.
        if actuals_df is not None:
            model_filter = [model_name] if model_name and model_name not in ("all", "stl") else None
            pred_rows = read_predictions(
                rid, models=model_filter, limit=limit, settings=self._settings
            )
            oof_rows = read_oof(rid, models=model_filter, limit=limit, settings=self._settings)
            pred_df = pd.DataFrame.from_records(pred_rows) if pred_rows else pd.DataFrame()
            oof_df = pd.DataFrame.from_records(oof_rows) if oof_rows else None
            return compute_anomalies(
                predictions_df=pred_df,
                actuals_df=actuals_df,
                oof_df=oof_df,
                model_name=model_name,
                anomaly_prob_threshold=anomaly_prob_threshold,
                confidence_level=conf_level,
                anomalies_only=anomalies_only,
                freq=freq,
            )

        # Mode 4: Explicit model-free STL decomposition over historical series.
        if engine == "stl" or model_name == "stl":
            hist_rows = read_series_history(
                rid, history_tail=cutoff_back_steps or 1000, settings=self._settings
            )
            hist_df = pd.DataFrame.from_records(hist_rows) if hist_rows else pd.DataFrame()
            return compute_anomalies(
                series_df=hist_df,
                model_name="stl",
                anomaly_prob_threshold=anomaly_prob_threshold,
                confidence_level=conf_level,
                anomalies_only=anomalies_only,
                freq=freq,
            )

        # Resolve default model_name when omitted.
        eff_model = model_name
        if eff_model is None:
            if engine == "bqml":
                native_candidates = [
                    m
                    for m in eff_cfg.models
                    if m.split("@", 1)[0] in ("arima_plus", "arima_plus_xreg", "timesfm")
                ]
                eff_model = native_candidates[0] if native_candidates else "arima_plus"
            elif (
                engine == "auto"
                and len(eff_cfg.models) == 1
                and eff_cfg.models[0].split("@", 1)[0]
                in ("arima_plus", "arima_plus_xreg", "timesfm")
                and not eff_cfg.ensemble.enabled
            ):
                eff_model = eff_cfg.models[0]

        base_requested = eff_model.split("@", 1)[0] if eff_model else ""
        if base_requested == "arima_plus_xreg":
            eff_model = "arima_plus@xreg"
            base_requested = "arima_plus"

        # Mode 1: Native BigQuery ML.DETECT_ANOMALIES / AI.DETECT_ANOMALIES when requested.
        if (
            engine in ("auto", "bqml")
            and eff_model is not None
            and base_requested in ("arima_plus", "timesfm")
        ):
            from google.cloud import bigquery

            from ..engines.bigquery_sql import build_detect_anomalies_query

            resolved = resolve_settings(self._settings)
            sql = build_detect_anomalies_query(
                eff_cfg,
                model_name=eff_model,
                dataset=resolved.dataset_ref,
                registry_dataset=resolved.registry_dataset_ref,
                anomaly_prob_threshold=anomaly_prob_threshold,
                cutoff_back_steps=cutoff_back_steps,
                run_id=rid,
            )
            client = bigquery_client(resolved.project_id)
            try:
                df = client.query(
                    sql, job_config=bigquery.QueryJobConfig(use_query_cache=False)
                ).to_dataframe()
                if not df.empty:
                    if "model_type" not in df.columns:
                        df.insert(1, "model_type", eff_model)
                    if (
                        "yhat" not in df.columns
                        and "lower_bound" in df.columns
                        and "upper_bound" in df.columns
                    ):
                        df.insert(
                            4,
                            "yhat",
                            0.5
                            * (
                                pd.to_numeric(df["lower_bound"], errors="coerce")
                                + pd.to_numeric(df["upper_bound"], errors="coerce")
                            ),
                        )
                    ordered = [
                        c
                        for c in (
                            "ts_id",
                            "model_type",
                            "ds",
                            "y",
                            "yhat",
                            "lower_bound",
                            "upper_bound",
                            "anomaly_probability",
                            "is_anomaly",
                        )
                        if c in df.columns
                    ]
                    df = df[ordered + [c for c in df.columns if c not in ordered]]
                if anomalies_only and not df.empty and "is_anomaly" in df.columns:
                    return df.loc[df["is_anomaly"] == True].reset_index(drop=True)  # noqa: E712 - nullable boolean series
                return df
            except Exception:
                if engine == "bqml":
                    raise
                # Under engine="auto", if a past run's BQML model artifact was dropped, fall
                # through to stored backtest_oof below.

        # Mode 2: Universal backtest_oof residual & interval scoring across any model / ensemble.
        model_filter = [eff_model] if eff_model and eff_model != "all" else None
        oof_rows = read_oof(rid, models=model_filter, limit=limit, settings=self._settings)
        if oof_rows:
            oof_df = pd.DataFrame.from_records(oof_rows)
            if cutoff_back_steps is not None and cutoff_back_steps > 0:
                oof_df = (
                    oof_df.sort_values(["ts_id", "model_type", "forecast_date"])
                    .groupby(["ts_id", "model_type"], as_index=False)
                    .tail(int(cutoff_back_steps))
                )
            return compute_anomalies(
                oof_df=oof_df,
                model_name=eff_model,
                anomaly_prob_threshold=anomaly_prob_threshold,
                confidence_level=conf_level,
                anomalies_only=anomalies_only,
                freq=freq,
            )

        # Fallback when a run had backtest.enabled=False: use STL over historical series.
        hist_rows = read_series_history(
            rid, history_tail=cutoff_back_steps or 1000, settings=self._settings
        )
        hist_df = pd.DataFrame.from_records(hist_rows) if hist_rows else pd.DataFrame()
        return compute_anomalies(
            series_df=hist_df,
            model_name=eff_model or "stl",
            anomaly_prob_threshold=anomaly_prob_threshold,
            confidence_level=conf_level,
            anomalies_only=anomalies_only,
            freq=freq,
        )

    def detect_change_points_df(
        self,
        run_id: str | None = None,
        *,
        model_name: str | None = None,
        exclude_gap_edges: bool = True,
        min_gap_steps: int = 1,
        sigma_threshold: float = 3.0,
        engine: str = "auto",
        limit: int = 50000,
    ) -> pd.DataFrame:
        """Detect structural regime change points across raw series or any model's residuals on
        current or past runs.

        * **Raw series mode (`model_name=None` or `"raw"`):** Runs BigQuery's native
          `ML.DETECT_CHANGE_POINTS` with gap-edge artifact filtering when ``engine in ("auto",
          "bqml")``, or pure-Python binary segmentation (:func:`diagnostics.compute_change_points`)
          when ``engine="oof"``.
        * **Model-residual mode (`model_name="<model>"`, `"ensemble_*"`, or `"all"`):** Reads
          stored ``backtest_oof`` trajectories for ``run_id`` and segments the model's residuals
          $e_t = y_t - \\hat{y}_t$ via :func:`diagnostics.compute_change_points` to pinpoint
          structural regime shifts that the model failed to anticipate (distinguishing unmodeled
          structural breaks from seasonal or promotional jumps the model already explained).

        Returns a tidy ``DataFrame`` with columns ``["ts_id", "model_type", "begin_date",
        "end_date", "window_count", "window_avg", "window_min", "window_max", "window_stddev",
        "gap_edge_missing_steps", "is_gap_edge", "status"]``.
        """
        import pandas as pd

        from ..diagnostics import compute_change_points
        from ..registry.reads import read_oof, read_series_history, resolve_settings

        rid = run_id or self.run_id
        eff_cfg = self._effective_config_for_run(rid)
        freq = str(eff_cfg.data.freq)

        # Model-residual mode: segment backtest_oof residuals for any model or ensemble.
        if model_name is not None and model_name != "raw":
            eff_model = "arima_plus@xreg" if model_name == "arima_plus_xreg" else model_name
            model_filter = [eff_model] if eff_model != "all" else None
            oof_rows = read_oof(rid, models=model_filter, limit=limit, settings=self._settings)
            oof_df = pd.DataFrame.from_records(oof_rows) if oof_rows else pd.DataFrame()
            return compute_change_points(
                oof_df=oof_df,
                model_name=eff_model,
                exclude_gap_edges=exclude_gap_edges,
                min_gap_steps=min_gap_steps,
                freq=freq,
                sigma_threshold=sigma_threshold,
            )

        # Raw series mode: BigQuery ML.DETECT_CHANGE_POINTS when engine in ("auto", "bqml").
        if engine in ("auto", "bqml"):
            from google.cloud import bigquery

            from ..engines.bigquery_sql import build_detect_change_points_query

            resolved = resolve_settings(self._settings)
            sql = build_detect_change_points_query(
                eff_cfg,
                dataset=resolved.dataset_ref,
                exclude_gap_edges=exclude_gap_edges,
                min_gap_steps=min_gap_steps,
            )
            client = bigquery_client(resolved.project_id)
            try:
                df = client.query(
                    sql, job_config=bigquery.QueryJobConfig(use_query_cache=False)
                ).to_dataframe()
                if "model_type" not in df.columns:
                    df.insert(1 if "ts_id" in df.columns else 0, "model_type", "raw")
                return df
            except Exception:
                if engine == "bqml":
                    raise

        # Offline / fallback raw series change-point segmentation from stored history.
        hist_rows = read_series_history(rid, history_tail=2000, settings=self._settings)
        hist_df = pd.DataFrame.from_records(hist_rows) if hist_rows else pd.DataFrame()
        return compute_change_points(
            series_df=hist_df,
            model_name="raw",
            exclude_gap_edges=exclude_gap_edges,
            min_gap_steps=min_gap_steps,
            freq=freq,
            sigma_threshold=sigma_threshold,
        )

    def exceptions_df(
        self,
        run_id: str | None = None,
        *,
        actuals_df: pd.DataFrame | None = None,
        prior_run_ids: Sequence[str] | None = None,
        top_n: int = 50,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """Build the Top-N operational exception triage queue for ``run_id``."""
        import pandas as pd

        from ..diagnostics import compute_exceptions_queue
        from ..registry.reads import read_oof, read_predictions

        rid = run_id or self.run_id
        if (
            self._auto_session is not None
            and self._auto_session.where == "local"
            and (run_id is None or run_id == self.run_id)
        ):
            return compute_exceptions_queue(
                oof_df=self._auto_session.oof_df,
                predictions_df=self._auto_session.raw_predictions_df.rename(
                    columns={"forecast_date": "ds"}
                ),
                floor=self._config.output.floor,
                cap=self._config.output.cap,
                metric=self._config.backtest.decision_metric,
                top_n=top_n,
            )
        if (
            self._auto_session is None
            and (
                self._predictions_df is not None
                or self._oof_df is not None
                or self._data is not None
            )
            and (run_id is None or run_id == self.run_id)
        ):
            loc_pred, loc_oof, _ = self._resolve_track_k_frames(limit=limit)
            return compute_exceptions_queue(
                oof_df=loc_oof,
                predictions_df=loc_pred.rename(columns={"forecast_date": "ds"}),
                floor=self._config.output.floor,
                cap=self._config.output.cap,
                metric=self._config.backtest.decision_metric,
                top_n=top_n,
            )
        pred_rows = read_predictions(rid, limit=limit, settings=self._settings)
        oof_rows = read_oof(rid, limit=limit, settings=self._settings)
        pred_df = pd.DataFrame.from_records(pred_rows) if pred_rows else pd.DataFrame()
        oof_df = pd.DataFrame.from_records(oof_rows) if oof_rows else pd.DataFrame()

        real_df = (
            self.score_realized(actuals_df, run_id=rid, limit=limit)
            if actuals_df is not None and not actuals_df.empty
            else None
        )
        stab_df = (
            self.revision_stability_df([*prior_run_ids, rid], limit=limit)
            if prior_run_ids
            else None
        )
        return compute_exceptions_queue(
            oof_df=oof_df,
            predictions_df=pred_df,
            realized_df=real_df,
            stability_df=stab_df,
            floor=self._config.output.floor,
            cap=self._config.output.cap,
            metric=self._config.backtest.decision_metric,
            top_n=top_n,
        )

    def export_report(
        self,
        out_path: str | Any,
        *,
        run_id: str | None = None,
        title: str | None = None,
        predictions_df: pd.DataFrame | None = None,
        oof_df: pd.DataFrame | None = None,
        leaderboard_df: pd.DataFrame | None = None,
        promo_elasticity_df: pd.DataFrame | None = None,
        scenarios_df: pd.DataFrame | None = None,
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
        """Export a self-contained `.html` report for ``run_id``."""
        import pandas as pd

        from ..report.exporter import export_report

        rid = run_id or self.run_id

        def _safe_df(fn: Any) -> pd.DataFrame:
            try:
                return fn(rid)
            except Exception as _exc:  # noqa: BLE001 - allow offline report export without SF_* env vars
                _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
                return pd.DataFrame()

        eff_preds = (
            predictions_df
            if predictions_df is not None
            else (
                self._predictions_df
                if self._predictions_df is not None
                else _safe_df(self.predictions_df)
            )
        )
        eff_oof = oof_df if oof_df is not None else self._oof_df
        eff_sim = similarity_df
        if eff_sim is None:
            try:
                eff_sim = self.similarity_df(run_id=rid)
            except Exception as _exc:  # noqa: BLE001 - offline report fallback
                _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
                eff_sim = pd.DataFrame()
        eff_sim_clusters = similarity_clusters_df
        if eff_sim_clusters is None:
            try:
                eff_sim_clusters = self.similarity_clusters_df(run_id=rid)
            except Exception as _exc:  # noqa: BLE001 - offline report fallback
                _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
                eff_sim_clusters = pd.DataFrame()
        eff_subs = substitutes_df
        eff_trends = emerging_trends_df
        if eff_trends is None:
            try:
                eff_trends = self.emerging_trends_df(run_id=rid)
            except Exception as _exc:  # noqa: BLE001 - offline report fallback
                _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
                eff_trends = pd.DataFrame()
        payload_dict: dict[str, Any] = {
            "run_id": rid,
            "leaderboard_df": (
                leaderboard_df if leaderboard_df is not None else _safe_df(self.leaderboard_df)
            ),
            "fva_df": _safe_df(self.fva_df),
            "horizon_decay_df": _safe_df(self.horizon_decay_df),
            "bias_df": _safe_df(self.bias_report_df),
            "exceptions_df": _safe_df(self.exceptions_df),
            "inventory_policy_df": _safe_df(self.inventory_policy_df),
            "predictions_df": eff_preds,
            "oof_df": eff_oof,
            "promo_elasticity_df": promo_elasticity_df,
            "scenarios_df": scenarios_df,
            "goal_seek_df": goal_seek_df,
            "aci_df": aci_df,
            "tail_risk_df": tail_risk_df,
            "cold_start_df": cold_start_df,
            "inventory_opt_df": inventory_opt_df,
            "scenario_opt_df": scenario_opt_df,
            "similarity_df": eff_sim,
            "similarity_clusters_df": eff_sim_clusters,
            "substitutes_df": eff_subs,
            "emerging_trends_df": eff_trends,
        }
        if self._auto_session is not None:
            payload_dict["autofocus_ledger_df"] = self.autofocus_ledger_df()
            payload_dict["blueprint_rationale_df"] = self._auto_session.blueprint.rationale_df
            payload_dict["history_df"] = self._auto_session.data_df
        elif self._data is not None:
            payload_dict["history_df"] = self._data
        return export_report(
            payload_dict,
            out_path,
            title=title,
            metric=self._config.backtest.decision_metric,
            promo_elasticity_df=promo_elasticity_df,
            scenarios_df=scenarios_df,
            goal_seek_df=goal_seek_df,
            aci_df=aci_df,
            tail_risk_df=tail_risk_df,
            cold_start_df=cold_start_df,
            inventory_opt_df=inventory_opt_df,
            scenario_opt_df=scenario_opt_df,
            similarity_df=eff_sim,
            similarity_clusters_df=eff_sim_clusters,
            substitutes_df=eff_subs,
            emerging_trends_df=eff_trends,
            write_json=write_json,
            include_json_sidecar=include_json_sidecar,
        )

    def sop_summary_df(
        self,
        run_id: str | None = None,
        *,
        limit: int = 25,
    ) -> pd.DataFrame:
        """Return the Executive S&OP Rollup (`v_executive_sop_summary` in BigQuery or computed
        offline for local in-memory `Forecaster` sessions).
        """
        import pandas as pd

        is_local = (run_id is None or run_id == self.run_id) and (
            (self._auto_session is not None and self._auto_session.where == "local")
            or (
                self._auto_session is None
                and (
                    self._predictions_df is not None
                    or self._oof_df is not None
                    or self._data is not None
                )
            )
        )
        if is_local:
            from ..bq_agent.offline import build_offline_sop_summary_df

            return build_offline_sop_summary_df(self, run_id=self.run_id, default_n_series=0)

        from ..registry.reads import read_executive_sop_summary

        rows = read_executive_sop_summary(
            run_id=run_id or self.run_id,
            limit=limit,
            settings=self._settings,
        )
        return pd.DataFrame.from_records(rows) if rows else pd.DataFrame()

    def probe_bq_agent(
        self,
        *,
        agent_id: str | None = None,
        location: str = "global",
    ) -> Any:
        """Check whether BigQuery Conversational Analytics & **Knowledge Catalog** APIs are
        enabled and authorized for this forecaster's registry without raising
        (`bq_agent.probe.probe_bq_agent_access`).
        """
        from ..bq_agent.probe import probe_bq_agent_access

        return probe_bq_agent_access(
            agent_id=agent_id,
            location=location,
            settings=self._settings,
        )

    def ensure_bq_agent(self, **kwargs: Any) -> Any:
        """Idempotently provision or update the stateful BigQuery Conversational Analytics
        `DataAgent` and **Knowledge Catalog** glossary/scans for this forecaster's registry
        (`bq_agent.client.ensure_registry_agent`).
        """
        from ..bq_agent.client import ensure_registry_agent

        return ensure_registry_agent(settings=self._settings, **kwargs)

    def ask(
        self,
        question: str,
        *,
        run_id: str | None = None,
        conversation_id: str | None = None,
        stateful: bool = True,
        agent_id: str | None = None,
        auto_ensure_agent: bool = True,
        offline: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        """Ask a natural-language question against this forecaster's results.

        Routes automatically to the offline deterministic router (`bq_agent.offline.ask_offline`)
        when called on an in-memory local `Forecaster` session (or when ``offline=True``), and to
        the stateful BigQuery Conversational Analytics `DataAgent` (`bq_agent.client.ask_registry`)
        scoped to ``run_id or self.run_id`` for BigQuery-backed runs.
        """
        use_offline = offline is True or (
            offline is None
            and run_id is None
            and (
                (self._auto_session is not None and self._auto_session.where == "local")
                or (
                    self._auto_session is None
                    and (
                        self._predictions_df is not None
                        or self._oof_df is not None
                        or self._data is not None
                    )
                )
            )
        )
        if use_offline:
            from ..bq_agent.offline import ask_offline

            return ask_offline(self, question, conversation_id=conversation_id)

        from ..bq_agent.client import ask_registry

        return ask_registry(
            question,
            run_id=run_id or self.run_id,
            conversation_id=conversation_id,
            stateful=stateful,
            auto_ensure_agent=auto_ensure_agent,
            agent_id=agent_id,
            settings=self._settings,
            **kwargs,
        )

    def chat(
        self,
        *,
        run_id: str | None = None,
        conversation_id: str | None = None,
        stateful: bool = True,
        agent_id: str | None = None,
        auto_ensure_agent: bool = True,
        offline: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        """Open a stateful multi-turn :class:`~scale_forecasting.bq_agent.BQChatSession` over this
        forecaster's results (routing automatically between local offline sessions and BigQuery
        `DataAgent`).
        """
        from ..bq_agent.client import BQChatSession

        use_offline = offline is True or (
            offline is None
            and run_id is None
            and (
                (self._auto_session is not None and self._auto_session.where == "local")
                or (
                    self._auto_session is None
                    and (
                        self._predictions_df is not None
                        or self._oof_df is not None
                        or self._data is not None
                    )
                )
            )
        )
        return BQChatSession(
            run_id=run_id or self.run_id,
            conversation_id=conversation_id,
            stateful=stateful,
            auto_ensure_agent=auto_ensure_agent,
            agent_id=agent_id,
            settings=self._settings,
            offline_target=self if use_offline else None,
            **kwargs,
        )
