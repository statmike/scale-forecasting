"""AutoML model cell orchestration, fold execution, calibration, and engine run() entrypoint."""

from __future__ import annotations

import os
import time
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ...backtest import (
    OOF_COLUMNS,
    make_folds,
    resolve_geometry,
)
from ...calibration import (
    apply_calibration,
    apply_output_constraints,
    apply_quantile_and_cost_rules,
    calibrate_from_oof,
    compare_arms,
    has_output_constraints,
    resolve_arm,
)
from ...config import corrected_arm_for
from ...features import (
    effective_config_for_model,
    should_stamp_variant_diagnostics,
    variant_diagnostics_for,
)
from ...metrics import METRIC_NAMES, compute_metrics
from ...models import get_model
from ...models.base_model import DEFAULT_QUANTILES, PREDICTION_COLUMNS
from ...registry.ids import make_model_hash, make_run_id, vertex_automl_job_id
from ...registry.tables import bigquery_client
from ...seasonality import seasonal_period
from ...worker import (
    CellResult,
    rollup_metrics,
)
from ...worker import (
    backtest_outcome as _backtest_outcome,
)
from ...worker import (
    worker_id as _worker_id,
)
from .planner import prepare_inference_panel, prepare_training_panel

if TYPE_CHECKING:
    from ...config import RunConfig
    from ...settings import Settings

from .executor import execute_automl_fit_and_predict as _execute_automl_fit_and_predict
from .planner import (
    future_dates as _future_dates,
)
from .planner import (
    plan_automl_model,
    resolve_prior_tuning_artifact_uri,
)


def execute_automl_model_cells(
    panel_df: pd.DataFrame,
    model_type: str,
    cfg: RunConfig,
    *,
    run_id: str,
    settings: Settings,
    future_df: pd.DataFrame | None = None,
    bq_client: Any = None,
    fit_and_predict_fn: Any = None,
    job_id: str | None = None,
) -> tuple[list[CellResult], dict[str, Any]]:
    """Execute backtest folds (if enabled) and final forward forecast for one ``automl`` model.

    Returns ``(cell_results, model_telemetry)`` where ``cell_results`` has one `CellResult` per
    series in ``panel_df`` with populated metrics, calibrated predictions, ``explanations``,
    ``diagnostics["feature_attributions"]``, and ``best_params``.
    """
    t0 = time.perf_counter()
    cell_started_at = datetime.now(UTC)
    worker_id = _worker_id()
    dispatch = fit_and_predict_fn or _execute_automl_fit_and_predict
    eff_cfg = effective_config_for_model(cfg, get_model(model_type), model_type)
    ts_id_col = cfg.data.ts_id_col
    date_col = cfg.data.date_col
    target_col = cfg.data.target_col
    base_prefix = vertex_automl_job_id(job_id) if job_id else f"sf-{run_id[-8:]}"
    short_model = model_type.removeprefix("vertex_").replace("@", "-").replace("_", "-")
    m_period = seasonal_period(cfg.data.freq)

    df = panel_df.copy()
    df[ts_id_col] = df[ts_id_col].astype(str)
    df[date_col] = pd.to_datetime(df[date_col]).dt.tz_localize(None)
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce").astype(float)
    df = df.sort_values([ts_id_col, date_col], kind="mergesort").reset_index(drop=True)

    series_groups: dict[str, pd.DataFrame] = {
        str(tid): grp.reset_index(drop=True) for tid, grp in df.groupby(ts_id_col, sort=False)
    }
    future_groups: dict[str, pd.DataFrame] = {}
    if future_df is not None and not future_df.empty and ts_id_col in future_df.columns:
        fdf = future_df.copy()
        fdf[ts_id_col] = fdf[ts_id_col].astype(str)
        fdf[date_col] = pd.to_datetime(fdf[date_col]).dt.tz_localize(None)
        for tid, fgrp in fdf.groupby(ts_id_col, sort=False):
            future_groups[str(tid)] = fgrp.sort_values(date_col, kind="mergesort").reset_index(
                drop=True
            )
    uids = sorted(series_groups.keys())

    authored = dict(cfg.model_params.get(model_type, {}))
    prior_tuning_uri: str | None = None
    if not authored.get("stage_1_tuning_result_artifact_uri") and authored.get(
        "reuse_tuning_from_run_id"
    ):
        prior_tuning_uri = resolve_prior_tuning_artifact_uri(
            str(authored["reuse_tuning_from_run_id"]),
            model_type,
            settings=settings,
            bq_client=bq_client,
        )

    artifact_root = settings.artifact_root
    default_sa = (
        getattr(settings, "compute_service_account", None)
        or os.environ.get("SF_COMPUTE_SA")
        or None
    )
    default_subnet = (
        getattr(settings, "subnetwork_uri", None) or os.environ.get("SF_SUBNETWORK_URI") or None
    )
    plan = plan_automl_model(
        cfg,
        model_type,
        df,
        run_id=run_id,
        horizon=cfg.data.horizon,
        artifact_root=artifact_root,
        service_account=default_sa,
        subnetwork_uri=default_subnet,
        prior_tuning_uri=prior_tuning_uri,
        root_subdir="full",
    )

    oof_by_uid: dict[str, pd.DataFrame | None] = dict.fromkeys(uids, None)
    metrics_by_uid: dict[str, dict[str, float]] = {
        uid: {name: float("nan") for name in METRIC_NAMES} for uid in uids
    }
    bt_status_by_uid: dict[str, str | None] = dict.fromkeys(uids, None)
    bt_note_by_uid: dict[str, str | None] = dict.fromkeys(uids, None)
    n_folds_by_uid: dict[str, int | None] = dict.fromkeys(uids, None)
    bt_refit_by_uid: dict[str, str | None] = dict.fromkeys(uids, None)
    ach_step_by_uid: dict[str, int | None] = dict.fromkeys(uids, None)
    ach_min_by_uid: dict[str, int | None] = dict.fromkeys(uids, None)
    first_val_by_uid: dict[str, date | None] = dict.fromkeys(uids, None)
    last_val_by_uid: dict[str, date | None] = dict.fromkeys(uids, None)
    n_fits = 0
    train_rows_total = 0

    # 1. Backtest folds (when cfg.backtest.enabled)
    if cfg.backtest.enabled:
        folds_by_uid = {uid: make_folds(len(series_groups[uid]), cfg) for uid in uids}
        max_folds = max((len(fl) for fl in folds_by_uid.values()), default=0)
        oof_chunks_by_uid: dict[str, list[pd.DataFrame]] = {u: [] for u in uids}
        fmetrics_by_uid: dict[str, list[dict[str, float]]] = {u: [] for u in uids}
        bt_horizon = cfg.backtest.gap + cfg.backtest.horizon

        for fold_idx in range(max_folds):
            train_end_map: dict[str, pd.Timestamp] = {}
            fold_lookup: dict[str, Any] = {}
            for uid in uids:
                folds = folds_by_uid[uid]
                if fold_idx < len(folds):
                    f = folds[fold_idx]
                    sub = series_groups[uid]
                    train_slice = sub.iloc[: f.train_end]
                    train_end_map[uid] = pd.Timestamp(train_slice[date_col].iloc[-1])
                    fold_lookup[uid] = f
                    train_rows_total += len(train_slice)

            if not train_end_map:
                continue

            active_df = df[df[ts_id_col].isin(train_end_map)].copy()
            fold_plan = plan_automl_model(
                cfg,
                model_type,
                active_df,
                run_id=run_id,
                horizon=bt_horizon,
                artifact_root=artifact_root,
                service_account=default_sa,
                subnetwork_uri=default_subnet,
                prior_tuning_uri=prior_tuning_uri,
                root_subdir=f"fold_{fold_idx + 1}",
            )
            fold_train = prepare_training_panel(
                active_df, eff_cfg, horizon=bt_horizon, train_end_by_series=train_end_map
            )
            fold_infer = prepare_inference_panel(
                active_df,
                eff_cfg,
                context_window=fold_plan.context_window,
                horizon=bt_horizon,
                origin_by_series=train_end_map,
            )
            fold_preds, _, _, fold_artifacts = dispatch(
                fold_plan,
                fold_train,
                fold_infer,
                eff_cfg,
                settings=settings,
                job_prefix=f"{base_prefix}-{short_model}-f{fold_idx + 1}",
                bq_client=bq_client,
            )
            n_fits += 1
            if prior_tuning_uri is None and fold_artifacts.get(
                "stage_1_tuning_result_artifact_uri"
            ):
                prior_tuning_uri = str(fold_artifacts["stage_1_tuning_result_artifact_uri"])

            for uid, f in fold_lookup.items():
                pred_df = fold_preds.get(uid)
                if pred_df is None or pred_df.empty:
                    continue
                sub = series_groups[uid]
                train_slice = sub.iloc[: f.train_end]
                val_slice = sub.iloc[f.val_start : f.val_end]
                val_dates = pd.to_datetime(val_slice[date_col]).dt.tz_localize(None)
                merged = pd.merge(
                    val_slice[[date_col, target_col]].assign(ds=val_dates),
                    pred_df,
                    on="ds",
                    how="inner",
                )
                if merged.empty:
                    continue
                y_train_raw = train_slice[target_col].to_numpy(dtype=float)
                y_val = merged[target_col].to_numpy(dtype=float)
                yhat_raw = merged["yhat_raw"].to_numpy(dtype=float)
                yhat_adjusted = merged["yhat"].to_numpy(dtype=float)
                yhat = yhat_raw if cfg.output.point_forecast == "raw" else yhat_adjusted
                lower = merged["yhat_lower"].to_numpy(dtype=float)
                upper = merged["yhat_upper"].to_numpy(dtype=float)
                cutoff = pd.Timestamp(train_end_map[uid])
                fold_oof = pd.DataFrame(
                    {
                        "ds": pd.to_datetime(merged["ds"]).to_numpy(),
                        "fold_id": f.fold_id,
                        "y_true": y_val,
                        "yhat": yhat,
                        "yhat_raw": yhat_raw,
                        "yhat_adjusted": yhat_adjusted,
                        "yhat_lower": lower,
                        "yhat_upper": upper,
                        "cutoff_date": cutoff,
                        "horizon_step": np.arange(1, len(y_val) + 1),
                        "yhat_stale": np.full(len(y_val), np.nan),
                    },
                    columns=list(OOF_COLUMNS),
                )
                if has_output_constraints(cfg.output):
                    fold_oof = apply_output_constraints(
                        fold_oof, cfg.output, bounds_df=val_slice, date_col=date_col
                    )
                    yhat = fold_oof["yhat"].to_numpy(dtype=float)
                    lower = fold_oof["yhat_lower"].to_numpy(dtype=float)
                    upper = fold_oof["yhat_upper"].to_numpy(dtype=float)
                fmetrics_by_uid[uid].append(
                    compute_metrics(
                        y_val,
                        yhat,
                        y_train=y_train_raw,
                        lower=lower,
                        upper=upper,
                        seasonal_period=m_period,
                    )
                )
                oof_chunks_by_uid[uid].append(fold_oof)

        for uid in uids:
            sub = series_groups[uid]
            flist = folds_by_uid[uid]
            n_ach = len(fmetrics_by_uid[uid])
            n_folds_by_uid[uid] = n_ach
            metrics_by_uid[uid] = rollup_metrics(fmetrics_by_uid[uid])
            bt_status_by_uid[uid], bt_note_by_uid[uid] = _backtest_outcome(n_ach, cfg, sub)
            if n_ach > 0:
                oof_by_uid[uid] = pd.concat(oof_chunks_by_uid[uid], ignore_index=True)
                bt_refit_by_uid[uid] = "per_fold"
                geom = resolve_geometry(len(sub), cfg)
                ach_step_by_uid[uid] = geom.step
                ach_min_by_uid[uid] = geom.min_train
                first_val_by_uid[uid] = pd.Timestamp(sub[date_col].iloc[flist[0].val_start]).date()
                last_val_by_uid[uid] = pd.Timestamp(
                    sub[date_col].iloc[flist[-1].val_end - 1]
                ).date()

    # 2. Final full-history fit + forward forecast
    if prior_tuning_uri and not plan.stage_1_tuning_result_artifact_uri:
        plan = plan_automl_model(
            cfg,
            model_type,
            df,
            run_id=run_id,
            horizon=cfg.data.horizon,
            artifact_root=artifact_root,
            service_account=default_sa,
            subnetwork_uri=default_subnet,
            prior_tuning_uri=prior_tuning_uri,
            root_subdir="full",
        )

    final_train = prepare_training_panel(df, eff_cfg, horizon=cfg.data.horizon)
    train_rows_total += len(final_train)
    final_infer = prepare_inference_panel(
        df,
        eff_cfg,
        context_window=plan.context_window,
        horizon=cfg.data.horizon,
        future_df=future_df,
    )
    preds_by_s, exps_by_s, global_attrs_by_s, artifacts_info = dispatch(
        plan,
        final_train,
        final_infer,
        eff_cfg,
        settings=settings,
        job_prefix=f"{base_prefix}-{short_model}-final",
        bq_client=bq_client,
    )
    n_fits += 1

    elapsed = max(0.0, time.perf_counter() - t0)
    per_series_fit_s = elapsed / max(1, len(uids))
    ended_at = datetime.now(UTC)

    best_params: dict[str, Any] = {
        "training_mode": "global",
        "automl_mode": plan.automl_mode,
        "context_window": plan.context_window,
        "optimization_objective": plan.optimization_objective,
        "train_budget_milli_node_hours": plan.train_budget_milli_node_hours,
    }
    if artifacts_info.get("stage_1_tuning_result_artifact_uri"):
        best_params["stage_1_tuning_result_artifact_uri"] = artifacts_info[
            "stage_1_tuning_result_artifact_uri"
        ]
    if artifacts_info.get("vertex_model_resource_name"):
        best_params["vertex_model_resource_name"] = artifacts_info["vertex_model_resource_name"]

    model_artifact_uri = (
        artifacts_info.get("stage_1_tuning_result_artifact_uri")
        or artifacts_info.get("vertex_model_resource_name")
        or plan.root_dir
    )

    metric = cfg.backtest.decision_metric
    corrected = corrected_arm_for(metric)

    eff_qs = cfg.output.effective_quantiles or DEFAULT_QUANTILES
    results: list[CellResult] = []
    for idx, uid in enumerate(uids):
        s_df = series_groups[uid]
        raw_pred_opt = preds_by_s.get(uid)
        series_missing = raw_pred_opt is None or raw_pred_opt.empty
        if raw_pred_opt is None or raw_pred_opt.empty:
            fut_dates = _future_dates(
                pd.Timestamp(s_df[date_col].iloc[-1]), cfg.data.horizon, cfg.data.freq
            )
            raw_pred: pd.DataFrame = pd.DataFrame(
                {
                    "ds": fut_dates,
                    "yhat": np.nan,
                    "yhat_raw": np.nan,
                    "yhat_lower": np.nan,
                    "yhat_upper": np.nan,
                    "quantiles": pd.array(["{}"] * len(fut_dates), dtype="string"),
                },
                columns=list(PREDICTION_COLUMNS),
            )
        else:
            raw_pred = raw_pred_opt

        oof = oof_by_uid[uid]
        uid_y_train = (
            pd.to_numeric(s_df[target_col], errors="coerce").dropna().to_numpy(dtype=float)
            if target_col in s_df.columns
            else None
        )
        uid_seas_p = seasonal_period(cfg.data.freq)
        arm, arm_decision = resolve_arm(
            cfg.output.point_forecast,
            oof,
            metric,
            corrected,
            y_train=uid_y_train,
            seasonal_period=uid_seas_p,
        )
        cal = (
            calibrate_from_oof(
                oof,
                eff_qs,
                method=cfg.output.calibration_method,
                aci_gamma=cfg.output.aci_gamma,
            )
            if oof is not None
            else None
        )
        calibrated, interval_calibration = apply_calibration(raw_pred, cal, arm)
        if not series_missing:
            calibrated, arm_override = apply_quantile_and_cost_rules(calibrated, cfg.output)
            if arm_override is not None:
                arm = arm_override
                arm_decision = "configured"
            if has_output_constraints(cfg.output):
                calibrated = apply_output_constraints(
                    calibrated,
                    cfg.output,
                    bounds_df=(future_groups.get(uid), s_df),
                    date_col=date_col,
                )
        cell_status = "error" if series_missing else "ok"
        cell_error = (
            f"Vertex AutoML BatchPredictionJob returned no predictions for series {uid!r}"
            if series_missing
            else None
        )
        cell_error_class = "engine" if series_missing else None
        arm_comparison = (
            compare_arms(
                oof,
                metric,
                corrected,
                y_train=uid_y_train,
                seasonal_period=uid_seas_p,
            )
            if oof is not None
            else {}
        )

        diag: dict[str, Any] = {
            "automl_mode": plan.automl_mode,
            "pipeline_root": plan.root_dir,
        }
        if uid in global_attrs_by_s:
            diag["feature_attributions"] = global_attrs_by_s[uid]
        if artifacts_info.get("evaluation_metrics_uri"):
            diag["evaluation_metrics_uri"] = artifacts_info["evaluation_metrics_uri"]
        if should_stamp_variant_diagnostics(model_type, cfg):
            diag.update(variant_diagnostics_for(model_type, cfg))

        results.append(
            CellResult(
                run_id=run_id,
                ts_id=uid,
                model_type=model_type,
                compute_engine="vertex_automl",
                model_hash=make_model_hash(run_id, uid, model_type, cfg),
                status=cell_status,
                error=cell_error,
                error_class=cell_error_class,
                predictions=calibrated,
                oof=oof,
                metrics=metrics_by_uid[uid],
                best_params=best_params,
                fit_seconds=per_series_fit_s,
                worker_id=worker_id,
                cell_started_at=cell_started_at,
                cell_ended_at=ended_at,
                model_artifact_uri=str(model_artifact_uri) if model_artifact_uri else None,
                backtest_status=bt_status_by_uid[uid],
                n_folds_achieved=n_folds_by_uid[uid],
                backtest_note=bt_note_by_uid[uid],
                backtest_refit=bt_refit_by_uid[uid],
                staleness_gap=None,
                achieved_step=ach_step_by_uid[uid],
                achieved_min_train=ach_min_by_uid[uid],
                first_val_date=first_val_by_uid[uid],
                last_val_date=last_val_by_uid[uid],
                interval_source="native",
                point_forecast_source=arm,
                point_forecast_decision=arm_decision,
                interval_calibration=interval_calibration,
                point_forecast_margin=arm_comparison.get("margin"),
                diagnostics=diag,
                explanations=exps_by_s.get(uid),
                n_fits=n_fits if idx == 0 else 0,
                train_rows_total=train_rows_total if idx == 0 else 0,
                n_hpo_fits=0,
            )
        )

    telemetry = {
        "model_type": model_type,
        "automl_mode": plan.automl_mode,
        "root_dir": plan.root_dir,
        "context_window": plan.context_window,
        "horizon": plan.horizon,
        "train_budget_milli_node_hours": plan.train_budget_milli_node_hours,
        **artifacts_info,
    }
    return results, telemetry


def run(
    cfg: RunConfig,
    *,
    models: list[str] | None = None,
    manage_header: bool = True,
    settings: Settings | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Run all selected ``automl`` models on Vertex AI and write results to BigQuery."""
    from ...registry.cells import write_cells
    from ...registry.lifecycle import run_header
    from ...settings import Settings as _Settings
    from ..ray_engine import assert_source_supports_folds as _assert_source_supports_folds
    from ..ray_engine import read_source_series as _read_source_series

    settings = settings or _Settings.resolve()
    run_id = make_run_id(cfg)
    executed_models = [
        m for m in (models if models is not None else cfg.models) if get_model(m).family == "automl"
    ]
    if not executed_models:
        return {"run_id": run_id, "n_succeeded": 0, "n_failed": 0, "models": {}}

    with run_header(cfg, run_id, settings=settings, manage=manage_header) as hdr:
        panel_df = _read_source_series(cfg, settings)
        _assert_source_supports_folds(panel_df, cfg)

        future_df: pd.DataFrame | None = None
        fut_table = getattr(cfg.data, "future_covariates_table", None)
        if fut_table:
            bq_client = bigquery_client(settings.project_id)
            fut_tbl = fut_table if "." in fut_table else settings.table_ref(fut_table)
            future_df = bq_client.query(f"SELECT * FROM `{fut_tbl}`").to_dataframe()

        all_cells: list[CellResult] = []
        model_telemetry: dict[str, Any] = {}
        for model_type in executed_models:
            cells, telem = execute_automl_model_cells(
                panel_df,
                model_type,
                cfg,
                run_id=run_id,
                settings=settings,
                future_df=future_df,
                job_id=job_id,
            )
            write_cells(cells, settings=settings)
            all_cells.extend(cells)
            model_telemetry[model_type] = telem

        n_ok = sum(1 for c in all_cells if c.status == "ok")
        n_fail = len(all_cells) - n_ok
        status = "COMPLETED" if n_fail == 0 else ("PARTIAL" if n_ok > 0 else "FAILED")
        n_series = int(panel_df[cfg.data.ts_id_col].nunique()) if not panel_df.empty else 0
        hdr.finalize(status=status, n_series=n_series)

    return {
        "run_id": run_id,
        "n_succeeded": n_ok,
        "n_failed": n_fail,
        "models": model_telemetry,
    }
