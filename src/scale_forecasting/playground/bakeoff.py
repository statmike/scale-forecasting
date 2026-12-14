"""Multi-model offline BakeOff runner, run_model, and summary helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from ..config import RunConfig
from ..data_gen.samples import sample_data
from ..validation import validate_panel
from ..workbench import PlaygroundWorkbenchMixin
from ..worker import run_cell
from .bakeoff_prescriptive import BakeOffPrescriptiveMixin
from .catalog import build_config
from .catalog import resolve_pg_panel as _resolve_pg_panel
from .single_run import PlaygroundRun


@dataclass(frozen=True)
class BakeOff(BakeOffPrescriptiveMixin, PlaygroundWorkbenchMixin):
    """A local multi-model bake-off on one series: the leaderboard + everything to plot it.

    ``leaderboard`` is one row per model — base models *and* the ensemble pseudo-models —
    ranked by the decision metric. ``predictions`` is the long-format future forecast for
    every model (base + ensemble) so the notebook can overlay them. ``series`` is the history
    they were fit on; ``config`` is the frozen `RunConfig` that drove the whole thing; ``oof``
    holds the combined base + ensemble out-of-fold rows for FVA, horizon-decay, and bias audits.
    """

    leaderboard: pd.DataFrame
    predictions: pd.DataFrame
    series: pd.DataFrame
    config: RunConfig
    oof: pd.DataFrame | None = None
    panel_df: pd.DataFrame | None = None

    @property
    def _config(self) -> RunConfig:  # type: ignore[override]
        return self.config

    def _wb_default_ts_id(self) -> str | None:
        ts_col = self.config.data.ts_id_col
        if ts_col in self.series.columns and not self.series.empty:
            return str(self.series[ts_col].iloc[0])
        return None

    def _resolve_similarity_panel(
        self,
        data: pd.DataFrame | None = None,
        run_id: str | None = None,
    ) -> pd.DataFrame:
        _ = run_id
        return _resolve_pg_panel(self.series, self.panel_df, data)

    def fva_df(
        self,
        *,
        baseline: str | None = None,
        metric: str | None = None,
    ) -> pd.DataFrame:
        """Compute Forecast Value Added (FVA) and Diebold–Mariano p-values across models."""
        from ..diagnostics import compute_fva

        eff_metric = metric or self.config.backtest.decision_metric
        return compute_fva(
            self.oof if self.oof is not None else pd.DataFrame(),
            baseline=baseline,
            metric=eff_metric,
            series_df=self.series,
        )

    def horizon_decay_df(
        self,
        *,
        metric: str | None = None,
        baseline: str | None = None,
    ) -> pd.DataFrame:
        """Compute lead-time accuracy decay by horizon step across all bake-off models."""
        from ..diagnostics import compute_horizon_decay

        eff_metric = metric or self.config.backtest.decision_metric
        return compute_horizon_decay(
            self.oof if self.oof is not None else pd.DataFrame(),
            metric=eff_metric,
            baseline=baseline,
        )

    def bias_report_df(self) -> pd.DataFrame:
        """Audit each bake-off model for directional bias and Trigg Tracking Signal."""
        from ..diagnostics import compute_bias_report

        return compute_bias_report(self.oof if self.oof is not None else pd.DataFrame())

    def bias_df(self) -> pd.DataFrame:
        """Alias for :meth:`bias_report_df` matching ``Forecaster.bias_df()``."""
        return self.bias_report_df()

    def rollup_time(self, freq: str = "W", *, level: float = 0.80) -> pd.DataFrame:
        """Aggregate bake-off future predictions to coarser calendar periods with AR(1) bounds."""
        from ..diagnostics import rollup_time

        return rollup_time(self.predictions, freq=freq, oof_df=self.oof, level=level)

    def inventory_policy_df(
        self,
        *,
        inventory_df: pd.DataFrame | dict[str, dict[str, Any]] | None = None,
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
        """Translate bake-off forecasts across all models into operational inventory policies."""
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
                model_name=model_name or model_type,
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

        return compute_inventory_policy(
            self.predictions,
            oof_df=self.oof,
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
        )

    def plot_inventory_policy(
        self,
        *,
        inventory_df: pd.DataFrame | dict[str, dict[str, Any]] | None = None,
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
        unit_cost: float | dict[str, float] | str = 1.0,
        unit_volume: float | dict[str, float] | str = 1.0,
        vendor_moq: float | dict[str, float] | None = None,
        uncertainty_source: str = "ar1",
        trajectories_df: pd.DataFrame | None = None,
        copula_paths: pd.DataFrame | None = None,
        copula_type: str = "gaussian",
        n_paths: int = 300,
        seed: int = 42,
        max_rows: int = 15,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot Reorder Points (`ROP`), Safety Stock (`SS`), and Order Quantities across models."""
        from ..diagnostics import plot_inventory_policy

        df = self.inventory_policy_df(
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
        )
        return plot_inventory_policy(df, max_rows=max_rows, ax=ax, title=title)

    def simulate_scenarios(
        self,
        scenarios: dict[str, dict[str, Any]],
        *,
        models: list[str] | None = None,
        price_col: str | None = None,
        unit_cost: float | str | dict[str, float] | None = None,
        reconcile: bool = True,
        include_inventory_impact: bool = False,
        lead_time: float = 7.0,
        lead_time_std: float = 0.0,
        service_level: float = 0.95,
        inventory_params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Run counterfactual covariate scenarios across this bake-off's series and models."""
        from ..scenarios import simulate_scenarios

        return simulate_scenarios(
            self.series,
            self.config,
            scenarios,
            models=models,
            price_col=price_col,
            unit_cost=unit_cost,
            reconcile=reconcile,
            include_inventory_impact=include_inventory_impact,
            lead_time=lead_time,
            lead_time_std=lead_time_std,
            service_level=service_level,
            oof_df=self.oof,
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
        similarity_df: pd.DataFrame | None = None,
        similarity_method: str = "hybrid",
        pooling_strength: float = 0.5,
    ) -> pd.DataFrame:
        """Compute cross-fitted Double-ML promo & price elasticity decomposition on this bake-off's
        series.
        """
        from ..elasticity import compute_promo_elasticity_decomposition, summarize_promo_elasticity

        _ = pooling_strength
        eff_use_sim = (
            bool(similarity_pooling)
            and (similarity_weight is None or float(similarity_weight) > 0.0)
            if similarity_pooling is not None
            else (
                bool(use_similarity_priors)
                and (similarity_weight is None or float(similarity_weight) > 0.0)
            )
        )
        panel_src = self.panel_df if (eff_use_sim and self.panel_df is not None) else self.series
        decomp = compute_promo_elasticity_decomposition(
            panel_src,
            ts_id_col=self.config.data.ts_id_col,
            date_col=self.config.data.date_col,
            target_col=self.config.data.target_col,
            promo_col=promo_col,
            price_col=price_col,
            confounders=confounders,
            freq=self.config.data.freq,
            holidays=self.config.features.holidays,
            use_similarity_priors=eff_use_sim,
            similarity_matrix=(
                similarity_matrix if similarity_matrix is not None else similarity_df
            ),
            similarity_method=similarity_method,
        )
        return summarize_promo_elasticity(decomp) if summary else decomp

    promo_elasticity = promo_elasticity_df

    def plot_promo_elasticity(
        self,
        *,
        ts_id: str | None = None,
        promo_col: str | None = None,
        price_col: str | None = None,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot organic baseline vs. promotional lift and post-promo dip for this bake-off."""
        from ..elasticity import plot_promo_elasticity

        decomp = self.promo_elasticity_df(promo_col=promo_col, price_col=price_col, summary=False)
        return plot_promo_elasticity(decomp, ts_id=ts_id, ax=ax, title=title)

    def exceptions_df(self, *, top_n: int = 50) -> pd.DataFrame:
        """Build the Top-N exception triage queue across all models in this bake-off."""
        from ..diagnostics import compute_exceptions_queue

        return compute_exceptions_queue(
            oof_df=self.oof,
            predictions_df=self.predictions,
            floor=self.config.output.floor,
            cap=self.config.output.cap,
            metric=self.config.backtest.decision_metric,
            top_n=top_n,
        )


def bakeoff(
    data: pd.DataFrame | None = None,
    *,
    ts_id: str | None = None,
    models: list[str] | None = None,
    freq: str = "D",
    horizon: int = 28,
    n_folds: int = 3,
    calculated: str = "inverse_error",
    learned: str = "nnls",
    with_exog: bool = False,
    future_covariates: list[str] | None = None,
    past_covariates: list[str] | None = None,
    static_covariates: list[str] | None = None,
    include_univariate_baselines: bool = False,
    ablation_modes: list[str] | None = None,
    ablation_models: list[str] | None = None,
    variant_policy: str = "best_per_base_model",
    model_params: dict[str, dict[str, Any]] | None = None,
    floor: float | None = None,
    cap: float | None = None,
    integer_rounding: str = "none",
    quantiles: list[float] | None = None,
    decision_metric: str = "wape",
) -> BakeOff:
    """Run several models head-to-head on one series and add two ensembles — via the framework.

    The playground's showcase of the *whole* pipeline offline: it runs every model in
    ``models`` on one series with backtesting on (`worker.run_cell`, the same cell a
    100k run executes), then builds **one calculated** and **one learned** ensemble by calling
    the *exact* framework functions the real ensemble stage uses — no reimplementation:

    - **calculated** (default ``inverse_error``): `ensembler.combine_calculated` blends
      the base future forecasts, weighting by ``1/decision_metric`` from the backtest.
    - **learned** (default ``nnls``): `ensembler.fit_learned` trains the meta-learner on
      the base backtest OOF, then `ensemble_run._apply_weights` applies the weights.
    - **scoring**: `ensembler.combine_oof` + `metrics.compute_metrics` /
      `worker.rollup_metrics` score every ensemble on the OOF window — the identical
      path `ensemble_run.run_ensembles` uses, minus the BigQuery I/O.

    Because it drives real framework code, the leaderboard here is what a scaled run would
    produce for the same series. ``models`` defaults to a fast, reliable subset; pass your own
    (see `available_models`) to compare any Python models. Returns a `BakeOff`.
    """
    from ..backtest import training_window
    from ..ensemble_run import apply_weights as _apply_weights
    from ..ensembler import (
        calibrate_ensemble_predictions,
        combine_calculated,
        combine_oof,
        ensemble_oof_bounds,
        fit_learned,
    )
    from ..features import variant_diagnostics_for
    from ..metrics import METRIC_NAMES, compute_metrics
    from ..seasonality import seasonal_period
    from ..worker import is_panel_model, rollup_metrics, run_panel

    if models is None:
        # Fast, dependency-light defaults so the bake-off runs anywhere the repo imports.
        models = ["theta", "holtwinters", "stl_bagging", "xgboost"]
    if data is None:
        data = sample_data(
            n_series=3,
            freq=freq,
            with_exog=with_exog or bool(future_covariates),
        )

    # One config for the whole bake-off: all base models, backtest on (ensembles need OOF), and
    # both an ensemble strategy from each family. Built + validated exactly like a file config.
    exog = ["price_index"] if with_exog else []
    features_cfg: dict[str, Any] = {"exog": exog}
    if future_covariates:
        features_cfg["future_covariates"] = list(future_covariates)
    if past_covariates:
        features_cfg["past_covariates"] = list(past_covariates)
    if static_covariates:
        features_cfg["static_covariates"] = list(static_covariates)
    if include_univariate_baselines:
        features_cfg["include_univariate_baselines"] = True
    if ablation_modes:
        features_cfg["ablation_modes"] = list(ablation_modes)
    if ablation_models:
        features_cfg["ablation_models"] = list(ablation_models)
    output_cfg: dict[str, Any] = {"integer_rounding": integer_rounding}
    if floor is not None:
        output_cfg["floor"] = floor
    if cap is not None:
        output_cfg["cap"] = cap
    if quantiles:
        output_cfg["quantiles"] = list(quantiles)
    raw: dict[str, Any] = {
        "run_name": "playground-bakeoff",
        "data": {"source_table": "playground", "freq": freq, "horizon": horizon},
        "models": models,
        "features": features_cfg,
        "backtest": {
            "enabled": True,
            "n_folds": n_folds,
            "horizon": horizon,
            "step": horizon,
            "decision_metric": decision_metric,
        },
        "output": output_cfg,
        "ensemble": {
            "enabled": True,
            "strategies": [calculated, learned],
            "variant_policy": variant_policy,
        },
    }
    if model_params:
        raw["model_params"] = dict(model_params)
    cfg = RunConfig.model_validate(raw)
    validate_panel(data, cfg)

    ts_col = cfg.data.ts_id_col
    chosen = ts_id if ts_id is not None else str(data[ts_col].iloc[0])
    series = data[data[ts_col] == chosen].reset_index(drop=True)
    if series.empty:
        available = ", ".join(sorted(data[ts_col].unique().astype(str))[:10])
        raise ValueError(f"ts_id '{chosen}' not in data; available: {available}")

    decision = cfg.backtest.decision_metric

    # --- run every base model through the real worker cell -----------------------------------
    base_rows: list[dict[str, Any]] = []  # leaderboard rows
    pred_parts: list[pd.DataFrame] = []  # long-format future forecasts (for the overlay plot)
    base_pred_long: list[pd.DataFrame] = []  # feeds the calculated/learned blends
    oof_long: list[pd.DataFrame] = []  # feeds combine_oof / fit_learned
    metric_long: list[dict[str, Any]] = []  # feeds inverse_error weighting

    for model in cfg.models:
        if is_panel_model(model, cfg):
            panel_results = run_panel(data, model, cfg)
            if not panel_results:
                vdiag = variant_diagnostics_for(model, cfg)
                empty_row: dict[str, Any] = {
                    "model": model,
                    "base_model": vdiag["base_model"],
                    "scope_capability": vdiag["scope_capability"],
                    "training_mode": vdiag["training_mode"],
                    "cov_profile": vdiag["cov_profile"],
                    "is_univariate": vdiag["is_univariate"],
                    "covariates_used": vdiag["covariates_used"],
                    "model_spec_hash": vdiag["model_spec_hash"],
                    "kind": "base",
                    "status": "error",
                }
                empty_row.update({m: float("nan") for m in METRIC_NAMES})
                base_rows.append(empty_row)
                continue
            result = next((r for r in panel_results if r.ts_id == chosen), panel_results[0])
        else:
            result = run_cell(series, model, cfg)
        status = result.status
        vdiag = variant_diagnostics_for(model, cfg)
        row: dict[str, Any] = {
            "model": model,
            "base_model": vdiag["base_model"],
            "scope_capability": vdiag["scope_capability"],
            "training_mode": vdiag["training_mode"],
            "cov_profile": vdiag["cov_profile"],
            "is_univariate": vdiag["is_univariate"],
            "covariates_used": vdiag["covariates_used"],
            "model_spec_hash": vdiag["model_spec_hash"],
            "kind": "base",
            "status": status,
        }
        row.update({m: result.metrics.get(m, float("nan")) for m in METRIC_NAMES})
        base_rows.append(row)
        if status != "ok":
            continue  # an errored model still shows on the board, but can't feed the ensembles

        pred = result.predictions.rename(columns={"ds": "forecast_date"}).assign(
            ts_id=chosen, model_type=model
        )
        pred_parts.append(pred.assign(model=model, kind="base"))
        base_pred_long.append(
            pred[["ts_id", "model_type", "forecast_date", "yhat", "yhat_lower", "yhat_upper"]]
        )
        metric_long.append(
            {"ts_id": chosen, "model_type": model, decision: result.metrics.get(decision)}
        )
        if result.oof is not None and not result.oof.empty:
            oof_long.append(
                result.oof.rename(columns={"ds": "forecast_date"}).assign(
                    ts_id=chosen, model_type=model
                )
            )

    base_df = pd.concat(base_pred_long, ignore_index=True) if base_pred_long else pd.DataFrame()
    oof_df = pd.concat(oof_long, ignore_index=True) if oof_long else pd.DataFrame()
    metric_df = pd.DataFrame(metric_long)

    # --- ensembles: calculated + learned, both via the framework's pure functions ------------
    ens_pred_rows: list[dict[str, Any]] = list(combine_calculated(base_df, cfg, metric_df, oof_df))
    learned_weights, _artifacts, _basis = fit_learned(oof_df, cfg)
    for strategy, wmap in learned_weights.items():
        ens_pred_rows.extend(_apply_weights(base_df, wmap, cfg.run_name, strategy))

    ens_oof = combine_oof(oof_df, cfg, learned_weights) if not oof_df.empty else pd.DataFrame()
    ens_pred_rows = calibrate_ensemble_predictions(ens_pred_rows, ens_oof, cfg)

    for r in ens_pred_rows:
        pred_parts.append(
            pd.DataFrame(
                [
                    {
                        "forecast_date": r["forecast_date"],
                        "yhat": r["yhat"],
                        "yhat_lower": r.get("yhat_lower"),
                        "yhat_upper": r.get("yhat_upper"),
                        "ts_id": chosen,
                        "model_type": r["model_type"],
                        "model": r["model_type"],
                        "kind": "ensemble",
                    }
                ]
            )
        )

    # --- score the ensembles on the OOF window (identical to ensemble_run) --------------------
    hist = series.sort_values(cfg.data.date_col)
    hist_ds = pd.to_datetime(hist[cfg.data.date_col]).to_numpy()
    hist_y = hist[cfg.data.target_col].to_numpy()
    for model_type, g in ens_oof.groupby("model_type"):
        fold_panels: list[dict[str, float]] = []
        for _fold, fg in g.sort_values("forecast_date").groupby("fold_id"):
            lo, hi = ensemble_oof_bounds(g, _fold, cfg)
            fold_panels.append(
                compute_metrics(
                    fg["y_true"].to_numpy(),
                    fg["yhat"].to_numpy(),
                    lower=lo,
                    upper=hi,
                    y_train=training_window(
                        hist_ds,
                        hist_y,
                        fg["cutoff_date"].min() if "cutoff_date" in fg.columns else None,
                        cfg,
                    ),
                    seasonal_period=seasonal_period(cfg.data.freq),
                )
            )
        panel = rollup_metrics(fold_panels)
        row = {
            "model": str(model_type),
            "base_model": str(model_type),
            "scope_capability": "ensemble",
            "training_mode": "ensemble",
            "cov_profile": "ensemble",
            "is_univariate": None,
            "covariates_used": None,
            "model_spec_hash": None,
            "kind": "ensemble",
            "status": "ok",
        }
        row.update({m: panel.get(m, float("nan")) for m in METRIC_NAMES})
        base_rows.append(row)

    from ..metrics import loss_of

    lb_raw = pd.DataFrame(base_rows)
    if not lb_raw.empty and decision in lb_raw.columns:
        rank_keys = [
            loss_of(decision, float(v)) if pd.notna(v) else float("inf") for v in lb_raw[decision]
        ]
        leaderboard = (
            lb_raw.assign(_rank_loss=rank_keys)
            .sort_values("_rank_loss", kind="mergesort")
            .drop(columns=["_rank_loss"])
            .reset_index(drop=True)
        )
    else:
        leaderboard = lb_raw.reset_index(drop=True)
    predictions = pd.concat(pred_parts, ignore_index=True) if pred_parts else pd.DataFrame()
    all_oof_parts = [p for p in (oof_df, ens_oof) if not p.empty]
    all_oof = pd.concat(all_oof_parts, ignore_index=True) if all_oof_parts else pd.DataFrame()
    return BakeOff(
        leaderboard=leaderboard,
        predictions=predictions,
        series=series,
        config=cfg,
        oof=all_oof,
        panel_df=data,
    )


def run_model(
    model: str,
    data: pd.DataFrame | None = None,
    *,
    ts_id: str | None = None,
    freq: str = "D",
    horizon: int = 28,
    backtest: bool = False,
    with_exog: bool = False,
    future_covariates: list[str] | None = None,
    floor: float | None = None,
    cap: float | None = None,
    integer_rounding: str = "none",
    quantiles: list[float] | None = None,
) -> PlaygroundRun:
    """Run one model on one series and return the result (validates first).

    ``data`` defaults to a fresh `sample_data` panel (matching ``freq``/``with_exog``).
    The whole panel is validated up front (`validation.validate_panel`) so a shape
    problem fails fast with a clear message — the same guard a real run uses. Then a single
    series (``ts_id``, or the first one) is handed to `worker.run_cell`, exactly as an
    engine would. ``run_cell`` never raises: a model failure comes back as an error cell.
    """
    if data is None:
        data = sample_data(
            n_series=3,
            freq=freq,
            with_exog=with_exog or bool(future_covariates),
        )

    cfg = build_config(
        model,
        freq=freq,
        horizon=horizon,
        backtest=backtest,
        with_exog=with_exog,
        future_covariates=future_covariates,
        floor=floor,
        cap=cap,
        integer_rounding=integer_rounding,
        quantiles=quantiles,
    )
    validate_panel(data, cfg)

    ts_col = cfg.data.ts_id_col
    chosen = ts_id if ts_id is not None else str(data[ts_col].iloc[0])
    series = data[data[ts_col] == chosen].reset_index(drop=True)
    if series.empty:
        available = ", ".join(sorted(data[ts_col].unique().astype(str))[:10])
        raise ValueError(f"ts_id '{chosen}' not in data; available: {available}")

    result = run_cell(series, model, cfg)
    return PlaygroundRun(result=result, series=series, backtest=backtest, panel_df=data)


def summarize(run: PlaygroundRun) -> str:
    """A compact human-readable summary of a run — for the CLI and notebook printout."""
    r = run.result
    lines = [
        f"model      : {r.model_type}",
        f"series     : {r.ts_id}  ({len(run.series)} obs)",
        f"engine     : {r.compute_engine}",
        f"status     : {r.status}",
    ]
    if r.status == "error":
        lines.append(f"error      : {r.error}")
        return "\n".join(lines)

    lines.append(f"forecast   : {len(r.predictions)} steps")
    if not r.predictions.empty:
        first, last = r.predictions["ds"].iloc[0], r.predictions["ds"].iloc[-1]
        lines.append(f"horizon    : {first.date()} → {last.date()}")
    if run.backtest:
        panel = ", ".join(
            f"{k}={v:.3f}"
            for k, v in r.metrics.items()
            if v == v  # skip NaN
        )
        lines.append(f"metrics    : {panel or '(none)'}")
    else:
        lines.append("metrics    : (backtest off — run with backtest=True to score)")
    return "\n".join(lines)
