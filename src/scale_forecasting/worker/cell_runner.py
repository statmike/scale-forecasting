"""Single-cell execution unit (``run_cell``) shared across all compute engines."""

from __future__ import annotations

import time
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any

import pandas as pd

from ..backtest import FitTally, backtest_cell
from ..calibration import (
    apply_calibration,
    apply_output_constraints,
    apply_quantile_and_cost_rules,
    calibrate_from_oof,
    compare_arms,
    has_output_constraints,
    resolve_arm,
)
from ..config_literals import corrected_arm_for
from ..config_schema import RunConfig
from ..errors import ConfigError, get_logger
from ..features import (
    build_features,
    build_future_features,
    clean_model_params,
    compute_demand_profile,
    effective_config_for_model,
    extract_static_covariates,
    fit_transform_lambda,
    regularize_series_grid,
    resolve_model_variant,
    select_models_for_series,
    should_stamp_variant_diagnostics,
    variant_diagnostics_for,
)
from ..hardware import visible_device
from ..metrics import METRIC_NAMES
from ..models import base_model_name, get_model
from ..models.base_model import ModelContext
from ..registry.ids import make_model_hash, make_run_id
from ..seasonality import seasonal_period
from .cell_context import (
    backtest_outcome as _backtest_outcome,
)
from .cell_context import (
    collect_diagnostics as _collect_diagnostics,
)
from .cell_context import (
    collect_explanations as _collect_explanations,
)
from .cell_context import (
    compute_engine as _compute_engine,
)
from .cell_context import (
    intraop_threads as _intraop_threads,
)
from .cell_context import (
    model_context as _model_context,
)
from .cell_context import (
    peak_gpu_bytes as _peak_gpu_bytes,
)
from .cell_context import (
    process_rss_bytes as _process_rss_bytes,
)
from .cell_context import (
    require_device as _require_device,
)
from .cell_context import (
    worker_id as _worker_id,
)
from .cell_types import (
    CellResult,
    classify_error,
    hpo_scoring_basis,
    rollup_metrics,
)
from .cell_types import (
    empty_predictions as _empty_predictions,
)
from .cell_types import (
    target_from_series as _target,
)
from .cell_types import (
    ts_id_from_series as _ts_id,
)

if TYPE_CHECKING:
    pass

_log = get_logger(__name__)


def _resolve_params(
    series: pd.DataFrame,
    model_name: str,
    cfg: RunConfig,
    ctx: ModelContext,
    params: dict[str, Any] | None,
    tally: FitTally | None = None,
) -> dict[str, Any]:
    """Resolve the hyperparameters this cell builds its model with (see `run_cell`).

    Three sources, layered in a fixed order: the model's own defaults (whatever it reads out of an
    absent key), then ``cfg.model_params[model_name]`` — what the config author wrote — then
    anything HPO tuned, which wins. Pre-resolved ``params`` are the fleetwide driver pre-pass;
    per-series HPO tunes on *this* series when enabled at that granularity; with HPO off there is
    nothing above the authored layer.

    **HPO beats an authored value on the keys it searches.** Pinning ``epochs`` while a model's
    search space also searches ``epochs`` means the trial's value is used and the pin is ignored,
    because a study that scored one value and shipped another would publish a metric that does not
    belong to the fitted model. Keys the search space does not name are unaffected — that is the
    common case, and it is how an authored ``n_lags`` survives a tuned ``learning_rate``.

    Kept tiny and separate so the resolution policy is one readable place and the HPO import stays
    lazy (Optuna loads only when a run actually tunes).

    ``tally`` counts the fits a per-series search burns. It is a *different* tally from the one the
    cell's own fits go into: a search costs ``n_trials × folds`` fits that produce no shipped
    forecast, and adding them to ``n_fits`` would make ``fit_seconds / n_fits`` mean nothing. The
    fleetwide branch passes nothing — that pre-pass ran on the driver before this cell existed.
    """
    base = base_model_name(model_name)
    if "@" in model_name or model_name in cfg.model_params or base in cfg.model_params:
        authored: dict[str, Any] = dict(resolve_model_variant(cfg, model_name).clean_params)
    else:
        authored = {}
    variant_pins: dict[str, Any] = (
        dict(clean_model_params(cfg.model_params[model_name]))
        if "@" in model_name and model_name in cfg.model_params
        else {}
    )
    if params is not None:
        return {**authored, **params, **variant_pins}
    if cfg.hpo.enabled and cfg.hpo.granularity == "per_series":
        from ..hpo import tune_model

        return {**authored, **tune_model(model_name, [series], cfg, ctx, tally), **variant_pins}
    return authored


def run_cell(
    series: pd.DataFrame | str,
    model_name: str | pd.DataFrame,
    cfg: RunConfig | str,
    params: dict[str, Any] | RunConfig | None = None,
    _extra_params: dict[str, Any] | None = None,
    *,
    future_df: pd.DataFrame | None = None,
    cold_start_donor_pool: Any | None = None,
    _peak_gpu_fn: Any = None,
    _visible_device_fn: Any = None,
    _backtest_cell_fn: Any = None,
    _build_future_features_fn: Any = None,
) -> CellResult:
    """Fit + (optional backtest) + predict ONE ``(ts_id, model)`` cell.

    Pure-ish and deterministic: reads nothing global, writes nothing (no BQ), returns a
    `CellResult` carrying plain data. A failing cell returns ``status="error"`` and
    never raises, so one bad series can't sink a batch.

    ``params`` are the hyperparameters this cell's model is built with. Resolution order:

    * ``params`` given (not None) → use them. This is the **fleetwide** path: the driver tuned the
      model once on a sample (`resolve_fleetwide`) and threads the
      winning params here — never through ``cfg`` (the config is the run_id identity key).
    * else if ``cfg.hpo.enabled`` and ``granularity == "per_series"`` → tune on *this* series now.
    * else → ``{}`` (the default: today's untuned behavior).

    The resolved params drive **both** the backtest folds and the final fit, so
    ``best_params = model.get_params()`` reflects what actually ran.
    """
    explicit_ts_id: str | None = None
    if isinstance(series, str) and isinstance(model_name, pd.DataFrame):
        explicit_ts_id = series
        series = model_name
        model_name = str(cfg)
        if not (isinstance(params, RunConfig)):
            raise TypeError("Expected isinstance(params, RunConfig)")
        cfg = params
        params = _extra_params
    if not (isinstance(series, pd.DataFrame)):
        raise TypeError("Expected isinstance(series, pd.DataFrame)")
    if not (isinstance(model_name, str)):
        raise TypeError("Expected isinstance(model_name, str)")
    if not isinstance(cfg, RunConfig):
        raise ConfigError(f"run_cell expected RunConfig, got {type(cfg).__name__}")
    if not (params is None or isinstance(params, dict)):
        raise RuntimeError("Invariant failed: params is None or isinstance(params, dict)")
    if explicit_ts_id is not None:
        if not series.empty and cfg.data.ts_id_col not in series.columns:
            series = series.assign(**{cfg.data.ts_id_col: explicit_ts_id})
        elif series.empty and cfg.data.ts_id_col not in series.columns:
            series = series.copy()
            series[cfg.data.ts_id_col] = pd.Series(dtype=object)
        series.attrs["ts_id"] = explicit_ts_id
    ts_id = explicit_ts_id if explicit_ts_id is not None else _ts_id(series, cfg)
    run_id = make_run_id(cfg)
    model_hash = make_model_hash(run_id, ts_id, model_name, cfg)
    # Wall-clock lane + worker identity for the trace, captured for every return path (ok or error).
    cell_started_at = datetime.now(UTC)
    worker_id = _worker_id()
    # What this worker can see, memoized per process. Read up here so an error cell carries it too:
    # a cell that failed *because* the accelerator was missing is the row most worth the evidence.
    available, device_name = visible_device()
    # Two tallies, one question each: what the published forecast cost, and what a per-series
    # search cost on top of it. Created up here so the error path below can report them — a cell
    # that died after forty fits burned forty fits, and that is the row worth finding.
    fits, hpo_fits = FitTally(), FitTally()

    def _error(exc: BaseException, engine: str) -> CellResult:
        return CellResult(
            run_id=run_id,
            ts_id=ts_id,
            model_type=model_name,
            compute_engine=engine,
            model_hash=model_hash,
            status="error",
            error=repr(exc),
            # Classified here rather than by a reader after the fact, because this is the only
            # place the exception object still exists: `error` is a string by the time it leaves
            # the worker, and the type is the strongest signal the table has.
            error_class=classify_error(exc),
            predictions=_empty_predictions(),
            oof=None,
            metrics={name: float("nan") for name in METRIC_NAMES},
            worker_id=worker_id,
            cell_started_at=cell_started_at,
            cell_ended_at=datetime.now(UTC),
            device_available=available,
            device_name=device_name,
            n_fits=fits.n_fits,
            train_rows_total=fits.train_rows,
            n_hpo_fits=hpo_fits.n_fits,
        )

    try:
        model_cls = get_model(model_name)
    except Exception as e:  # noqa: BLE001 - unknown model name → error cell, engine unknown
        _log.debug("Handled fallback exception in %s: %s", __name__, e)
        return _error(e, cfg.python_runtime)

    engine = _compute_engine(model_cls, cfg)
    # Harvest: record what this fit costs so a later run can be sized from it. Three cheap probes
    # around work the run was doing anyway — no sample, no pre-pass. Neither RSS nor the CUDA
    # high-water is reset first: the absolute peak is the number that sizes a slot (see
    # `CellResult.process_rss_bytes`), and resetting would also perturb whatever else shares this
    # worker. `intraop_threads` is captured before the fit because that is when it is in force.
    measuring = cfg.compute.profile.records_measurements
    intraop_threads = _intraop_threads() if measuring else None
    cpu_started = time.process_time()
    started = time.perf_counter()
    donor_pool = (
        cold_start_donor_pool
        if cold_start_donor_pool is not None
        else series.attrs.get("cold_start_donor_pool")
    )
    raw_input_series = series
    try:
        try:
            series = regularize_series_grid(series, cfg)
        except Exception:
            eff_pre = effective_config_for_model(cfg, model_cls, model_name)
            if not eff_pre.features.cold_start_transfer:
                raise
            series = raw_input_series.copy()
        fit_model_name = model_name
        if cfg.features.regime_routing and not series.empty:
            compat = select_models_for_series(series, cfg)
            if compat and model_name not in compat:
                fit_model_name = compat[0]
            if fit_model_name != model_name:
                params = None
                model_cls = get_model(fit_model_name)
        model_cfg = effective_config_for_model(cfg, model_cls, fit_model_name)
        raw_target_series = (
            _target(series, model_cfg)
            if (not series.empty and model_cfg.data.target_col in series.columns)
            else pd.Series([], dtype=float)
        )
        n_valid_obs = int(raw_target_series.notna().sum())
        is_cold_start_cell = bool(
            model_cfg.features.cold_start_transfer
            and n_valid_obs < model_cfg.features.cold_start_min_obs
        )
        demand_prof = compute_demand_profile(
            raw_target_series.dropna().to_numpy(dtype=float),
            min_cold_start_obs=model_cfg.features.cold_start_min_obs,
        )

        oof: pd.DataFrame | None = None
        metrics = {name: float("nan") for name in METRIC_NAMES}
        backtest_status: str | None = None
        n_folds_achieved: int | None = None
        backtest_note: str | None = None
        backtest_refit: str | None = None
        staleness_gap: float | None = None
        achieved_step: int | None = None
        achieved_min_train: int | None = None
        first_val_date: date | None = None
        last_val_date: date | None = None
        eff_qs = cfg.output.effective_quantiles
        metric = cfg.backtest.decision_metric
        corrected = corrected_arm_for(metric)
        arm = corrected if cfg.output.point_forecast is None else str(cfg.output.point_forecast)
        if arm == "auto":
            arm = corrected
        arm_decision = "configured"
        interval_calibration = "in-sample"
        arm_comparison: dict[str, Any] = {}
        artifact_bytes: bytes | None = None
        explanations: list[dict[str, Any] | None] | None = None
        best_params_out: dict[str, Any] = {}
        dev_used: str | None = "cpu"
        diag: dict[str, Any] = {}
        future_exog: pd.DataFrame | None = None
        predictions: pd.DataFrame | None = None

        if n_valid_obs >= 2 or not is_cold_start_cell:
            try:
                lam = fit_transform_lambda(
                    raw_target_series,
                    model_cfg.features.transform,
                    simplex_sum=model_cfg.features.simplex_sum,
                )
                static_covs = extract_static_covariates(series, model_cfg) or None
                ctx = _model_context(
                    model_cfg,
                    transform_lambda=lam,
                    family=model_cls.family,
                    static_covariates=static_covs,
                )
                _require_device(
                    ctx.device,
                    model_cls.family,
                    engine,
                    peak_gpu_fn=_peak_gpu_fn,
                    visible_device_fn=_visible_device_fn,
                )
                resolved = _resolve_params(
                    raw_input_series, fit_model_name, model_cfg, ctx, params, hpo_fits
                )

                if model_cfg.backtest.enabled:
                    try:
                        bt_fn = (
                            _backtest_cell_fn if _backtest_cell_fn is not None else backtest_cell
                        )
                        oof, fold_metrics, bt = bt_fn(
                            raw_input_series,
                            lambda: model_cls(resolved, ctx),
                            model_cfg,
                            lam,
                            fits,
                            model_cls.lags_covariates_internally,
                        )
                        metrics = rollup_metrics(fold_metrics)
                        n_folds_achieved = len(fold_metrics)
                        backtest_status, backtest_note = _backtest_outcome(
                            n_folds_achieved, model_cfg, series
                        )
                        backtest_refit, staleness_gap = bt.refit_mode, bt.staleness_gap
                        achieved_step, achieved_min_train = bt.achieved_step, bt.achieved_min_train
                        first_val_date, last_val_date = bt.first_val_date, bt.last_val_date
                        if n_folds_achieved == 0:
                            oof = None
                    except Exception as e:  # noqa: BLE001 - scoring is not the forecast; degrade
                        _log.warning(
                            "backtest failed for %s/%s (forecast unaffected): %r",
                            ts_id,
                            model_name,
                            e,
                        )
                        oof = None
                        metrics = {name: float("nan") for name in METRIC_NAMES}
                        backtest_status, n_folds_achieved, backtest_note = "failed", 0, repr(e)
                        backtest_refit, staleness_gap = None, None
                        achieved_step, achieved_min_train = None, None
                        first_val_date, last_val_date = None, None

                y, X = build_features(series, model_cfg, lam, model_cls.lags_covariates_internally)
                model = model_cls(resolved, ctx)
                model.fit(y, X)
                fits.record(len(y))
                fut_fn = (
                    _build_future_features_fn
                    if _build_future_features_fn is not None
                    else build_future_features
                )
                future_exog = fut_fn(y, X, model_cfg, future_covariates_df=future_df)
                predictions = model.predict(model_cfg.data.horizon, future_exog, quantiles=eff_qs)
                explanations = _collect_explanations(
                    model, model_cfg.data.horizon, future_exog, ts_id, model_name
                )
                y_train_arr = raw_target_series.dropna().to_numpy(dtype=float)
                seas_p = seasonal_period(model_cfg.data.freq)
                arm, arm_decision = resolve_arm(
                    cfg.output.point_forecast,
                    oof,
                    metric,
                    corrected,
                    y_train=y_train_arr,
                    seasonal_period=seas_p,
                )
                cal = (
                    calibrate_from_oof(
                        oof,
                        eff_qs,
                        method=model_cfg.output.calibration_method,
                        aci_gamma=model_cfg.output.aci_gamma,
                    )
                    if oof is not None
                    else None
                )
                predictions, interval_calibration = apply_calibration(predictions, cal, arm)
                arm_comparison = (
                    compare_arms(
                        oof,
                        metric,
                        corrected,
                        y_train=y_train_arr,
                        seasonal_period=seas_p,
                    )
                    if oof is not None
                    else {}
                )
                if cfg.compute.persist_models:
                    try:
                        artifact_bytes = model.serialize()
                    except Exception as e:  # noqa: BLE001
                        _log.warning("serialize failed for %s/%s: %r", ts_id, model_name, e)
                best_params_out = model.get_params()
                dev_used = model.device_used()
                diag = _collect_diagnostics(model, ts_id, model_name)
            except Exception:
                if not is_cold_start_cell:
                    raise
                predictions = None
        else:
            ctx = _model_context(model_cfg, family=model_cls.family)

        if is_cold_start_cell:
            from ..cold_start import forecast_cold_start_series

            hier_cols_cs = (
                [c for lvl in model_cfg.hierarchy.levels for c in lvl]
                if model_cfg.hierarchy.enabled
                else []
            )
            cs_res = forecast_cold_start_series(
                raw_input_series if series.empty else series,
                donor_pool,
                horizon=model_cfg.data.horizon,
                freq=model_cfg.data.freq,
                method=model_cfg.features.cold_start_method,
                matching=model_cfg.features.cold_start_matching,
                similarity_method=model_cfg.features.similarity_method,
                min_obs=model_cfg.features.cold_start_min_obs,
                ts_id_col=model_cfg.data.ts_id_col,
                date_col=model_cfg.data.date_col,
                target_col=model_cfg.data.target_col,
                static_covariates=model_cfg.features.static_covariates,
                hierarchy_cols=hier_cols_cs,
                quantiles=eff_qs,
                base_predictions=predictions,
            )
            predictions = cs_res.predictions
            interval_calibration = "cold-start-pooled"
            cs_diag = dict(cs_res.diagnostics)
            cs_diag.setdefault("is_cold_start", True)
            diag["cold_start"] = cs_diag
            diag["cold_start_transfer"] = cs_diag
            if model_cfg.features.cold_start_method == "arps_decline" and cs_res.lifecycle_params:
                diag["arps_decline"] = dict(cs_res.lifecycle_params)
        elif model_cfg.features.cold_start_method == "arps_decline" and n_valid_obs >= 2:
            from ..cold_start import fit_arps_decline

            _, arps_p = fit_arps_decline(
                raw_target_series.dropna().to_numpy(dtype=float),
                model_cfg.data.horizon,
            )
            diag["arps_decline"] = arps_p

        if raw_input_series.attrs.get("supersession_info"):
            diag["supersession"] = dict(raw_input_series.attrs["supersession_info"])

        if not (predictions is not None):
            raise RuntimeError("Invariant failed: predictions is not None")
        predictions, arm_override = apply_quantile_and_cost_rules(predictions, cfg.output)
        if arm_override is not None:
            arm = arm_override
            arm_decision = "configured"
        if has_output_constraints(cfg.output):
            predictions = apply_output_constraints(
                predictions,
                cfg.output,
                bounds_df=(future_df, future_exog, series),
                date_col=cfg.data.date_col,
            )

        if should_stamp_variant_diagnostics(model_name, cfg):
            diag.update(variant_diagnostics_for(model_name, cfg, model_cls=model_cls))
        if cfg.features.regime_routing:
            diag["demand_profile"] = demand_prof
            if fit_model_name != model_name:
                diag["regime_routing"] = {
                    "demand_class": demand_prof["demand_class"],
                    "routed_to": fit_model_name,
                }

        fit_seconds = time.perf_counter() - started
        cpu_seconds = time.process_time() - cpu_started
        return CellResult(
            run_id=run_id,
            ts_id=ts_id,
            model_type=model_name,
            compute_engine=engine,
            model_hash=model_hash,
            status="ok",
            error=None,
            predictions=predictions,
            oof=oof,
            metrics=metrics,
            best_params=best_params_out,
            fit_seconds=fit_seconds,
            worker_id=worker_id,
            cell_started_at=cell_started_at,
            cell_ended_at=datetime.now(UTC),
            artifact_bytes=artifact_bytes,
            cpu_seconds=cpu_seconds if measuring else None,
            process_rss_bytes=_process_rss_bytes() if measuring else None,
            peak_gpu_bytes=(_peak_gpu_fn() if _peak_gpu_fn is not None else _peak_gpu_bytes()),
            intraop_threads=intraop_threads,
            n_obs=len(series) if measuring else None,
            device_requested=ctx.device,
            device_available=available,
            device_used=dev_used,
            device_name=device_name,
            backtest_status=backtest_status,
            n_folds_achieved=n_folds_achieved,
            backtest_note=backtest_note,
            backtest_refit=backtest_refit,
            staleness_gap=staleness_gap,
            achieved_step=achieved_step,
            achieved_min_train=achieved_min_train,
            first_val_date=first_val_date,
            last_val_date=last_val_date,
            interval_source="native" if model_cls.supports_native_intervals else "residual",
            point_forecast_source=arm,
            point_forecast_decision=arm_decision,
            interval_calibration=interval_calibration,
            point_forecast_margin=arm_comparison.get("margin"),
            hpo_scoring=hpo_scoring_basis(len(series), cfg, params),
            diagnostics=diag,
            demand_profile=demand_prof,
            explanations=explanations,
            n_fits=fits.n_fits,
            train_rows_total=fits.train_rows,
            n_hpo_fits=hpo_fits.n_fits,
        )
    except Exception as e:  # noqa: BLE001 - any failure → error cell, batch survives
        _log.debug("Handled fallback exception in %s: %s", __name__, e)
        return _error(e, engine)


resolve_params = _resolve_params
