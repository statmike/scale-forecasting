"""Analytical SQL view top-level and column descriptions."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

VIEW_DESCRIPTIONS: Mapping[str, str] = MappingProxyType(
    {
        "v_run_summary": (
            "Curated one-row-per-run summary deduplicating run_registry to the latest header and "
            "rolling up the active launch job time ledger (n_jobs, longest_job_seconds, "
            "jobs_seconds, "
            "jobs_span_seconds, overhead_seconds, overhead_fraction) plus Dataproc/sizing "
            "telemetry."
        ),
        "v_run_jobs": (
            "Curated per-(run_id, family) execution trace keeping only the latest attempt per "
            "family "
            "and unpacking provision_seconds, execute_seconds, device_verdict (ENGAGED_UTILISED vs "
            "IDLE_WASTE), probe_handle, and regional capacity failover history."
        ),
        "v_model_leaderboard": (
            "Deduplicated per-(run_id, model_type, ensemble_id) model summary over full-fit "
            "metadata "
            "(fold_id IS NULL): cell counts, missing-artifact error rate, median fit seconds, "
            "series-averaged mean_wape and mean_mae, mean_staleness_gap, and training/covariate "
            "tags."
        ),
        "v_backtest_coverage": (
            "Achieved backtest fold coverage cohort table per (run_id, model_type, ensemble_id, "
            "backtest_status, n_folds_achieved, backtest_refit) showing series counts and panel "
            "share."
        ),
        "v_model_leaderboard_comparable": (
            "Apples-to-apples model leaderboard restricted to the newest holdout fold in "
            "backtest_oof "
            "and computed via panel-pooled error: pooled_wape = SUM(|y_true - yhat|) / "
            "SUM(|y_true|) "
            "and pooled_mae = AVG(|y_true - yhat|). Preferred view for ranking models and "
            "ensembles."
        ),
        "v_fva_waterfall": (
            "Forecast Value Added (FVA) waterfall per (run_id, model_type, ensemble_id) on the "
            "comparable holdout fold. Classifies each model into pipeline stages "
            "(1_baseline_naive -> "
            "2_statistical -> 3_univariate_ml_dl -> 4_covariate_ml_dl -> 5_ensemble -> "
            "6_reconciled) "
            "and measures absolute WAPE reduction and relative % FVA lift vs. the run's naive "
            "baseline."
        ),
        "v_horizon_decay": (
            "Lead-time accuracy decay curve per (run_id, model_type, ensemble_id, horizon_step) "
            "computed from deduplicated backtest_oof: pooled_wape, pooled_mae, signed_bias, "
            "empirical_coverage, and mean_interval_width at each step h = 1..H ahead."
        ),
        "v_bias_and_exceptions": (
            "Planner exception triage queue per (run_id, ts_id, model_type, "
            "ensemble_id). Computes Trigg's tracking_signal (cumulative "
            "signed error / MAD), series WAPE, MASE, staleness_gap, and SBC "
            "demand regime, flagging CHRONIC_OVER_FORECAST, "
            "CHRONIC_UNDER_FORECAST, WORSE_THAN_NAIVE, STALE_REFIT_DRIFT, "
            "and CELL_FIT_ERROR."
        ),
        "v_anomalies": (
            "Historical out-of-fold demand anomalies and interval breaches per (run_id, ts_id, "
            "model_type, ensemble_id, forecast_date) where |residual_zscore| >= 2.5 or y_true "
            "falls "
            "outside calibrated [yhat_lower, yhat_upper] bounds."
        ),
        "v_feature_attributions": (
            "Unified exogenous covariate and lag driver attributions per (run_id, ts_id, "
            "model_type, "
            "attribution_scope, feature_name), unpacking both global model importances "
            "(fit_diagnostics.feature_attributions) and horizon-averaged signed SHAP attributions "
            "(forecast_predictions.explanations.attributions)."
        ),
        "v_executive_sop_summary": (
            "One-row-per-run Executive S&OP Scorecard combining panel scale, winning model from "
            "v_model_leaderboard_comparable, FVA % lift over naive baseline, forward horizon total "
            "forecasted volume and uncertainty band width, planner exception rate, and GPU audit "
            "count."
        ),
    }
)

VIEW_COLUMN_DESCRIPTIONS: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "v_run_summary": MappingProxyType(
            {
                "run_id": "Deterministic run identifier (1 deduplicated row per run).",
                "created_at": "UTC timestamp of the latest header write for this run.",
                "status": (
                    "Current run lifecycle status (COMPLETED, PARTIAL, FAILED, RUNNING, STAGED, "
                    "CANCELLED)."
                ),
                "python_runtime": "Python runtime version of the orchestrator.",
                "n_series": "Number of distinct time series in the run.",
                "n_models": "Number of configured base models/variants.",
                "backtest_on": "Whether walk-forward backtesting was enabled.",
                "runtime_seconds": "Total orchestrator wall-clock seconds.",
                "n_jobs": "Number of non-repair family jobs executed in this launch.",
                "longest_job_seconds": (
                    "Critical-path duration (seconds) of the slowest family job."
                ),
                "jobs_seconds": "Sum of wall-clock seconds across all parallel family jobs.",
                "jobs_span_seconds": "Elapsed seconds from earliest job start to latest job end.",
                "overhead_seconds": (
                    "Non-critical-path orchestration/ensemble/native overhead "
                    "(jobs_span_seconds - longest_job_seconds >= 0)."
                ),
                "overhead_fraction": "Share of total job span spent outside the single longest "
                "family "
                "job.",
                "executor_instances": (
                    "Dataproc Serverless initial executor count when stamped on header; NULL "
                    "otherwise."
                ),
                "executor_cores": "Cores per Spark executor when applicable.",
                "max_executors": "Maximum autoscaling Spark executors when applicable.",
                "executor_memory": "Memory per Spark executor when applicable.",
                "executor_memory_overhead": "Off-heap memory overhead per Spark executor when "
                "applicable.",
                "dcu_milli_seconds": "Dataproc Serverless Data Compute Unit (DCU) milli-seconds "
                "consumed.",
                "runtime_version": "Cloud runtime image/platform version.",
                "sizing": (
                    "Per-family auto-sizing audit JSON ($.<family> machine_type, "
                    "workers, memory rationale)."
                ),
                "capacity": "Shared cluster regional capacity failover ledger JSON.",
            }
        ),
        "v_run_jobs": MappingProxyType(
            {
                "run_id": "Parent run identifier.",
                "family": (
                    "Model family or ensemble stage (1 deduplicated row per current attempt)."
                ),
                "job_id": "Deterministic job identifier for the current attempt.",
                "attempt": "Current (highest) attempt number for (run_id, family).",
                "runtime": (
                    "Resolved cloud compute runtime (spark, ray, vertex, gce, gke, "
                    "vertex_automl, bigquery)."
                ),
                "spark_mode": "Spark deployment mode when runtime='spark'.",
                "hardware": "Hardware tier (cpu or gpu).",
                "gpu_type": "GPU model (T4, L4, A100, A100_80GB) when hardware='gpu'.",
                "system_job_id": "Cloud platform native job/instance identifier.",
                "status": "Current job status.",
                "created_at": "UTC timestamp when the job trace row was written.",
                "started_at": "UTC timestamp when job submission started.",
                "ended_at": "UTC timestamp when job execution finished.",
                "runtime_seconds": "Total wall-clock seconds for this job.",
                "provision_seconds": (
                    "Cloud VM/container startup and provisioning wait seconds before code "
                    "execution "
                    "began."
                ),
                "execute_seconds": (
                    "Active model training/scoring execution seconds once compute provisioned."
                ),
                "failure_reason": "Failure classification token and message when status='FAILED'.",
                "device_verdict": (
                    "GPU utilization audit verdict (e.g. ENGAGED_UTILISED vs "
                    "IDLE_WASTE); NULL for CPU jobs."
                ),
                "device_use": "Detailed accelerator usage counts and peak GPU memory JSON.",
                "probe_handle": (
                    "Cloud coordinates JSON used by live runtime probes and cancellation."
                ),
                "capacity": "Per-job regional/zonal capacity failover attempt ledger JSON.",
            }
        ),
        "v_model_leaderboard": MappingProxyType(
            {
                "run_id": "Run identifier.",
                "model_type": "Model, variant, ensemble, or reconciled model name.",
                "ensemble_id": (
                    "Ensemble configuration hash for ensemble_* rows; NULL for base models."
                ),
                "base_model": "Underlying plugin name stripped of @variant suffixes.",
                "scope_capability": (
                    "Model training scope capability (local_only, global_only, multi_scope)."
                ),
                "training_mode": "Executed training scope (local, global, hybrid).",
                "cov_profile": (
                    "Active covariate profile tag (univariate, cov_all, cov_drop_*, etc.)."
                ),
                "is_univariate": "True when the model ran without exogenous covariates.",
                "covariates_used": (
                    "Comma-separated list of exogenous covariate columns consumed by the model."
                ),
                "model_spec_hash": (
                    "Cross-run reusable specification hash for snapshot-verified cell borrowing."
                ),
                "borrowed_from_run_id": (
                    "Source run_id when cells were borrowed via reuse_prior_runs; NULL when fit "
                    "fresh."
                ),
                "n_borrowed": "Count of series cells borrowed from a prior run.",
                "compute_engine": "Compute engine that produced the model's cells.",
                "n_cells": "Number of deduplicated series cells landed for this model.",
                "n_no_artifact": "Count of cells with NULL model_artifact.",
                "no_artifact_rate": "Fraction of cells without a persisted GCS artifact.",
                "median_fit_seconds": "Median per-series fit duration in seconds.",
                "mean_wape": (
                    "Unweighted mean of per-series WAPEs (for volume-weighted panel "
                    "WAPE use v_model_leaderboard_comparable.pooled_wape)."
                ),
                "mean_mae": "Mean of per-series MAEs across scored cells.",
                "mean_staleness_gap": "Mean accuracy degradation under frozen refit vs. per-fold "
                "refit.",
                "refit_modes": "Distinct backtest refit modes observed across the model's cohort.",
            }
        ),
        "v_backtest_coverage": MappingProxyType(
            {
                "run_id": "Run identifier.",
                "model_type": "Model, variant, or ensemble identifier.",
                "ensemble_id": "Ensemble configuration hash; NULL for base models.",
                "backtest_status": "Cohort fold status: full, reduced, unscored, or failed.",
                "n_folds_achieved": "Exact number of walk-forward folds achieved by series in this "
                "cohort.",
                "backtest_refit": (
                    "Refit discipline executed for this cohort (per_fold, recondition, "
                    "unsupported)."
                ),
                "n_series": "Count of distinct series belonging to this coverage cohort.",
                "mean_staleness_gap": "Mean frozen-vs-refit staleness gap for this cohort.",
                "series_share": (
                    "Fraction of the model's total series panel represented by this "
                    "cohort (sums to 1.0 per model)."
                ),
            }
        ),
        "v_model_leaderboard_comparable": MappingProxyType(
            {
                "run_id": "Run identifier.",
                "model_type": (
                    "Model, variant, ensemble (ensemble_*), or reconciled model identifier."
                ),
                "ensemble_id": "Ensemble configuration hash; NULL for base models.",
                "holdout_fold_id": (
                    "Fold ID of the newest holdout fold evaluated across all models in the run."
                ),
                "n_series": (
                    "Number of distinct series evaluated on the holdout fold (equal "
                    "n_series confirms apples-to-apples comparison)."
                ),
                "n_points": "Total (ts_id, forecast_date) evaluation points pooled on the holdout "
                "fold.",
                "pooled_wape": (
                    "Volume-weighted panel WAPE on the holdout fold: SUM(|y_true - "
                    "yhat|) / SUM(|y_true|) (lower is better)."
                ),
                "pooled_mae": (
                    "Pooled Mean Absolute Error AVG(|y_true - yhat|) on the holdout fold (lower is "
                    "better)."
                ),
                "first_forecast_date": "Start date of the holdout fold evaluation window.",
                "last_forecast_date": "End date of the holdout fold evaluation window.",
                "refit_modes": "Distinct backtest refit modes across the model's cells.",
            }
        ),
        # --- 6 New Diagnostic Analytical SQL Views ---
        "v_fva_waterfall": MappingProxyType(
            {
                "run_id": "Run identifier.",
                "stage_order": (
                    "Integer pipeline complexity order: 1=Baseline Naive, "
                    "2=Statistical, 3=Univariate ML/DL, 4=Covariate ML/DL/AutoML, "
                    "5=Ensemble, 6=Reconciled."
                ),
                "stage_name": (
                    "Human-readable FVA pipeline stage label corresponding to stage_order."
                ),
                "model_type": "Model, variant, ensemble, or reconciled model name.",
                "ensemble_id": "Ensemble configuration hash; NULL for base models.",
                "n_series": "Number of series scored on the holdout fold.",
                "n_points": "Number of OOF observations pooled on the holdout fold.",
                "pooled_wape": "Model's volume-weighted holdout-fold WAPE.",
                "pooled_mae": "Model's holdout-fold pooled MAE.",
                "baseline_model": (
                    "Reference naive baseline model in this run (best naive* model, "
                    "or highest-WAPE univariate baseline if no naive model ran)."
                ),
                "baseline_wape": "Holdout-fold pooled_wape of baseline_model.",
                "fva_wape_delta": (
                    "Absolute WAPE reduction vs. baseline (baseline_wape - "
                    "pooled_wape; positive means this model beat the baseline)."
                ),
                "fva_relative_lift_pct": (
                    "Percentage relative error reduction vs. baseline: 100 * "
                    "(baseline_wape - pooled_wape) / baseline_wape."
                ),
            }
        ),
        "v_horizon_decay": MappingProxyType(
            {
                "run_id": "Run identifier.",
                "model_type": "Model, variant, ensemble, or reconciled model identifier.",
                "ensemble_id": "Ensemble configuration hash; NULL for base models.",
                "horizon_step": (
                    "1-based forecast lead-time step ahead from fold cutoff_date (1 "
                    "= 1 step ahead, H = max horizon)."
                ),
                "n_series": "Distinct series evaluated at this horizon_step.",
                "n_points": "Total OOF observations pooled at this horizon_step across folds.",
                "pooled_wape": "Volume-weighted WAPE at this exact lead-time step ahead.",
                "pooled_mae": "Mean Absolute Error at this exact lead-time step ahead.",
                "signed_bias": (
                    "Mean signed error AVG(yhat - y_true) at this step (+ = "
                    "over-forecast, - = under-forecast)."
                ),
                "empirical_coverage": (
                    "Fraction of actuals inside [yhat_lower, yhat_upper] at this horizon step."
                ),
                "mean_interval_width": (
                    "Mean width (yhat_upper - yhat_lower) of the prediction interval at this "
                    "horizon "
                    "step."
                ),
            }
        ),
        "v_bias_and_exceptions": MappingProxyType(
            {
                "run_id": "Run identifier.",
                "ts_id": "Time-series identifier.",
                "model_type": "Model, variant, ensemble, or reconciled model identifier.",
                "ensemble_id": "Ensemble configuration hash; NULL for base models.",
                "sbc_class": (
                    "Syntetos-Boylan demand regime from fit_diagnostics (smooth, "
                    "erratic, intermittent, lumpy, or cold_start)."
                ),
                "cell_status": "Cell fit status from forecast_metadata ('ok' or 'error').",
                "n_oof_points": "Number of out-of-fold validation points scored for this series "
                "and "
                "model.",
                "mean_actual": (
                    "Mean historical actual y_true across the backtest evaluation window."
                ),
                "mean_forecast": "Mean out-of-fold forecast yhat across the backtest evaluation "
                "window.",
                "signed_bias": "Mean signed error AVG(yhat - y_true); positive indicates "
                "over-forecasting.",
                "mad": "Mean Absolute Deviation AVG(|y_true - yhat|) in target units.",
                "wape": "Series-level Weighted Absolute Percentage Error.",
                "mase": "Series-level Mean Absolute Scaled Error (< 1.0 beats naive).",
                "staleness_gap": "Accuracy loss when freezing parameters vs. refitting per fold.",
                "tracking_signal": (
                    "Trigg's cumulative signed error divided by MAD: SUM(yhat - "
                    "y_true) / AVG(|y_true - yhat|). |tracking_signal| > 4.0 flags "
                    "systematic bias."
                ),
                "is_exception": (
                    "True when the series requires planner review (cell error, "
                    "|tracking_signal| > 4.0, MASE > 1.0, or staleness_gap > 0.05)."
                ),
                "exception_reason": (
                    "Primary actionable triage code: CELL_FIT_ERROR, "
                    "CHRONIC_OVER_FORECAST, CHRONIC_UNDER_FORECAST, "
                    "WORSE_THAN_NAIVE, STALE_REFIT_DRIFT, or OK."
                ),
            }
        ),
        "v_anomalies": MappingProxyType(
            {
                "run_id": "Run identifier.",
                "ts_id": "Time-series identifier.",
                "model_type": "Model, variant, or ensemble used as the expected baseline.",
                "ensemble_id": "Ensemble configuration hash; NULL for base models.",
                "forecast_date": "Historical date where the anomalous actual occurred.",
                "fold_id": "Backtest fold index containing forecast_date.",
                "y_true": "Observed actual value on forecast_date.",
                "yhat": "Model expected out-of-fold point forecast on forecast_date.",
                "yhat_lower": "Lower calibrated prediction bound on forecast_date.",
                "yhat_upper": "Upper calibrated prediction bound on forecast_date.",
                "residual": (
                    "Signed surprise (y_true - yhat); positive = unexpected spike, "
                    "negative = unexpected drop."
                ),
                "residual_zscore": (
                    "Standardized residual z-score relative to this (run_id, ts_id, "
                    "model_type) series' OOF residual stddev."
                ),
                "outside_interval": "True when y_true fell outside [yhat_lower, yhat_upper].",
                "anomaly_type": (
                    "Direction of anomaly: POSITIVE_SPIKE (y_true > yhat) or NEGATIVE_DIP (y_true "
                    "< "
                    "yhat)."
                ),
            }
        ),
        "v_feature_attributions": MappingProxyType(
            {
                "run_id": "Run identifier.",
                "ts_id": "Time-series identifier.",
                "model_type": "Explainability-capable model or reconciled/variant identifier.",
                "attribution_scope": (
                    "Granularity source: 'global_fit' (from "
                    "forecast_metadata.fit_diagnostics.feature_attributions) or "
                    "'horizon_local' (averaged from forecast_predictions.explanations)."
                ),
                "feature_name": (
                    "Covariate, calendar feature, lag, or similarity feature name "
                    "(e.g. price_index, promo_flag, temperature, lag_7)."
                ),
                "mean_attribution": (
                    "Mean attribution score (signed impact in target units for "
                    "horizon_local; non-negative importance weight for global_fit)."
                ),
                "mean_abs_attribution": (
                    "Mean absolute attribution magnitude |attribution| for ranking "
                    "top drivers regardless of sign."
                ),
                "n_horizon_steps": (
                    "Number of forward forecast_date steps aggregated for "
                    "horizon_local; NULL for global_fit."
                ),
            }
        ),
        "v_executive_sop_summary": MappingProxyType(
            {
                "run_id": "Run identifier (1 executive S&OP scorecard row per run).",
                "created_at": "UTC timestamp of the run.",
                "status": "Run lifecycle status.",
                "source_table": (
                    "Input source table read by this run (JSON_VALUE(raw_config, "
                    "'$.data.source_table'))."
                ),
                "n_series": "Total time series forecasted in the run.",
                "n_models": "Number of candidate models evaluated.",
                "runtime_seconds": "End-to-end run wall-clock duration in seconds.",
                "champion_model": (
                    "Lowest-pooled_wape winning model or ensemble on the comparable holdout fold."
                ),
                "champion_pooled_wape": "Holdout-fold pooled WAPE of champion_model.",
                "champion_pooled_mae": "Holdout-fold pooled MAE of champion_model.",
                "baseline_wape": "Holdout-fold pooled WAPE of the run's naive baseline model.",
                "fva_relative_lift_pct": (
                    "Percentage relative WAPE reduction achieved by champion_model over the naive "
                    "baseline."
                ),
                "horizon_start_date": "First forward forecast_date generated by champion_model.",
                "horizon_end_date": "Last forward forecast_date generated by champion_model.",
                "total_forecast_units": (
                    "Sum of forward yhat across all series and horizon dates for champion_model."
                ),
                "mean_interval_width": (
                    "Mean forward uncertainty band width (yhat_upper - yhat_lower) for "
                    "champion_model."
                ),
                "n_exception_series": (
                    "Count of series flagged with is_exception = TRUE for champion_model."
                ),
                "exception_rate": (
                    "Fraction of scored series requiring planner exception review for "
                    "champion_model."
                ),
                "n_gpu_waste_jobs": (
                    "Count of GPU family jobs in v_run_jobs where device_verdict != "
                    "'ENGAGED_UTILISED' (0 = clean FinOps)."
                ),
            }
        ),
    }
)
