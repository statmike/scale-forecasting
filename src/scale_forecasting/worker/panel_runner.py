"""Global, hybrid, and similarity-clustered panel execution (``run_panel``)."""

from __future__ import annotations

import time
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..backtest import resolve_geometry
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
from ..errors import get_logger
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
    should_stamp_variant_diagnostics,
    variant_diagnostics_for,
)
from ..features.target_hygiene import clean_training_target, fill_target_series
from ..hardware import visible_device
from ..metrics import METRIC_NAMES
from ..models import base_model_name, get_model
from ..models.base_model import BaseModel
from ..registry.ids import make_model_hash, make_run_id
from ..seasonality import seasonal_period
from .cell_context import (
    backtest_outcome as _backtest_outcome,
)
from .cell_context import (
    collect_diagnostics as _collect_diagnostics,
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

if TYPE_CHECKING:
    from ..config_schema import RunConfig

_log = get_logger(__name__)


def is_panel_model(model_name: str, cfg: RunConfig, params: dict[str, Any] | None = None) -> bool:
    """Whether ``model_name`` is configured for panel training (`global`, `hybrid`, or
    `similarity_global`)."""
    base_name = base_model_name(model_name)
    authored: dict[str, Any] = {}
    if base_name in cfg.model_params:
        authored.update(cfg.model_params[base_name])
    if model_name in cfg.model_params:
        authored.update(cfg.model_params[model_name])
    if params is not None:
        authored.update(params)
    if "training_mode" in authored:
        return str(authored["training_mode"]) in ("global", "hybrid", "similarity_global")
    if "@" in model_name:
        return resolve_model_variant(cfg, model_name).training_mode in (
            "global",
            "hybrid",
            "similarity_global",
        )
    return False


def run_panel(
    panel: pd.DataFrame,
    model_name: str,
    cfg: RunConfig,
    params: dict[str, Any] | None = None,
    *,
    future_df: pd.DataFrame | None = None,
    _peak_gpu_fn: Any = None,
    _visible_device_fn: Any = None,
) -> list[CellResult]:
    """Fit + (optional panel backtest) + predict ONE global/hybrid/similarity_global model across
    a panel.

    Returns one `CellResult` per distinct ``ts_id`` in ``panel``, preserving the exact per-series
    schema and lineage contract (`forecasts`, `backtest_oof`, `forecast_metadata`) as `run_cell`.
    Never raises out of `run_panel` — an unhandled failure produces `status="error"` cells.
    """
    from ..backtest import OOF_COLUMNS, make_folds
    from ..metrics import compute_metrics

    id_col = cfg.data.ts_id_col
    date_col = cfg.data.date_col
    target_col = cfg.data.target_col
    run_id = make_run_id(cfg)
    cell_started_at = datetime.now(UTC)
    worker_id = _worker_id()
    available, device_name = visible_device()
    supersession_chains: dict[str, Any] = {}
    if cfg.features.supersession_map and not panel.empty and id_col in panel.columns:
        from ..cold_start import apply_supersession_map

        panel = apply_supersession_map(
            panel,
            cfg.features.supersession_map,
            ts_id_col=id_col,
            date_col=date_col,
            target_col=target_col,
        )
        supersession_chains = dict(panel.attrs.get("supersession_chains") or {})
    raw_grid_frames: dict[str, pd.DataFrame] = {}
    series_frames: dict[str, pd.DataFrame] = {}
    for raw_uid, sub in panel.groupby(id_col, sort=True):
        raw_sub = (
            regularize_series_grid(sub, cfg, fill_target=False)
            .sort_values(date_col)
            .reset_index(drop=True)
        )
        raw_sub.attrs = {}
        raw_grid_frames[str(raw_uid)] = raw_sub
        filled_sub = raw_sub.copy()
        if target_col in filled_sub.columns:
            filled_sub[target_col] = fill_target_series(
                filled_sub[target_col], cfg.data.grid_policy
            )
        series_frames[str(raw_uid)] = filled_sub
    future_frames: dict[str, pd.DataFrame] = {}
    if future_df is not None and not future_df.empty and id_col in future_df.columns:
        for raw_uid, f_sub in future_df.groupby(id_col, sort=False):
            future_frames[str(raw_uid)] = f_sub.sort_values(date_col).reset_index(drop=True)
    uids = sorted(series_frames.keys())
    if not uids:
        return []

    def _panel_errors(exc: BaseException, engine: str, n_fits: int = 0) -> list[CellResult]:
        ended = datetime.now(UTC)
        return [
            CellResult(
                run_id=run_id,
                ts_id=uid,
                model_type=model_name,
                compute_engine=engine,
                model_hash=make_model_hash(run_id, uid, model_name, cfg),
                status="error",
                error=repr(exc),
                error_class=classify_error(exc),
                predictions=_empty_predictions(),
                oof=None,
                metrics={name: float("nan") for name in METRIC_NAMES},
                worker_id=worker_id,
                cell_started_at=cell_started_at,
                cell_ended_at=ended,
                device_available=available,
                device_name=device_name,
                n_fits=n_fits,
                train_rows_total=0,
                n_hpo_fits=0,
            )
            for uid in uids
        ]

    try:
        model_cls = get_model(model_name)
    except Exception as e:  # noqa: BLE001
        _log.debug("Handled fallback exception in %s: %s", __name__, e)
        return _panel_errors(e, cfg.python_runtime)

    engine = _compute_engine(model_cls, cfg)
    measuring = cfg.compute.profile.records_measurements
    intraop_threads = _intraop_threads() if measuring else None
    cpu_started = time.process_time()
    started = time.perf_counter()
    n_fits = 0
    train_rows_total = 0

    try:
        model_cfg = effective_config_for_model(cfg, model_cls, model_name)
        ctx = _model_context(model_cfg, family=model_cls.family)
        _require_device(ctx.device, model_cls.family, engine)
        variant_spec = resolve_model_variant(cfg, model_name, model_cls=model_cls)
        authored: dict[str, Any] = dict(variant_spec.clean_params)
        clean_override = clean_model_params(params) if params is not None else {}
        resolved = {**authored, **clean_override} if params is not None else authored

        is_similarity_global = variant_spec.training_mode == "similarity_global"
        if is_similarity_global:
            resolved["training_mode"] = "global"

        cluster_info_by_uid: dict[str, dict[str, Any]] = {}
        clusters_uids: dict[str, list[str]] = {"__all__": list(uids)}
        if is_similarity_global or model_cfg.features.similarity_cluster_feature:
            from ..similarity import cluster_by_similarity_df

            reg_panel = pd.concat([series_frames[u] for u in uids], ignore_index=True)
            clusters_df = cluster_by_similarity_df(
                reg_panel,
                cfg=model_cfg,
                n_clusters=model_cfg.features.similarity_n_clusters,
                method=model_cfg.features.similarity_method,
                min_cluster_size=2,
                ts_id_col=id_col,
                date_col=date_col,
                target_col=target_col,
            )
            if is_similarity_global:
                clusters_uids = {}
            for _, crow in clusters_df.iterrows():
                u = str(crow["ts_id"])
                cid = str(crow["similarity_cluster_id"])
                c_int = int(crow.get("cluster_int_id", 0))
                sim_med = float(crow.get("similarity_to_medoid", 1.0))
                cluster_info_by_uid[u] = {
                    "similarity_cluster_id": cid,
                    "cluster_id": cid,
                    "cluster_int_id": c_int,
                    "cluster_medoid_ts_id": str(crow.get("cluster_medoid_ts_id", u)),
                    "similarity_to_medoid": sim_med,
                    "cluster_silhouette": float(crow.get("cluster_silhouette", 0.0)),
                    "cluster_size": int(crow.get("cluster_size", 1)),
                    "cluster_archetype": str(crow.get("cluster_archetype", "smooth_regular")),
                    "method": model_cfg.features.similarity_method,
                }
                if is_similarity_global and u in series_frames:
                    clusters_uids.setdefault(cid, []).append(u)
                if model_cfg.features.similarity_cluster_feature and u in series_frames:
                    sub_u = series_frames[u].copy()
                    sub_u["similarity_cluster_id"] = c_int
                    sub_u["similarity_to_medoid"] = sim_med
                    series_frames[u] = sub_u
            if is_similarity_global:
                for u in uids:
                    if u not in cluster_info_by_uid:
                        clusters_uids.setdefault("cluster_0", []).append(u)
                n_clust_total = len(clusters_uids)
                for u_info in cluster_info_by_uid.values():
                    u_info["n_clusters"] = n_clust_total

        lams: dict[str, float | None] = {
            uid: fit_transform_lambda(
                _target(series_frames[uid], model_cfg),
                model_cfg.features.transform,
                simplex_sum=model_cfg.features.simplex_sum,
            )
            for uid in uids
        }
        static_map: dict[str, dict[str, Any]] = {}
        for uid in uids:
            sc = extract_static_covariates(series_frames[uid], model_cfg)
            if sc:
                static_map[uid] = sc

        # Optional panel-wide backtest across folds.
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

        eff_qs = cfg.output.effective_quantiles

        if model_cfg.backtest.enabled:
            try:
                folds_by_uid = {
                    uid: make_folds(len(raw_grid_frames[uid]), model_cfg) for uid in uids
                }
                folds_by_uid_id = {u: {f.fold_id: f for f in fl} for u, fl in folds_by_uid.items()}
                all_fold_ids = sorted({fid for fmap in folds_by_uid_id.values() for fid in fmap})
                oof_chunks_by_uid: dict[str, list[pd.DataFrame]] = {u: [] for u in uids}
                fmetrics_by_uid: dict[str, list[dict[str, float]]] = {u: [] for u in uids}
                m_period = seasonal_period(model_cfg.data.freq)
                gap = model_cfg.backtest.gap
                bt_h = model_cfg.backtest.horizon

                for fold_id in all_fold_ids:
                    active_uids = [u for u in uids if fold_id in folds_by_uid_id[u]]
                    if not active_uids:
                        continue

                    fold_train_slices: dict[str, pd.DataFrame] = {}
                    for uid in active_uids:
                        fold = folds_by_uid_id[uid][fold_id]
                        train_slice = (
                            raw_grid_frames[uid].iloc[fold.train_start : fold.train_end].copy()
                        )
                        if target_col in train_slice.columns:
                            train_slice[target_col] = fill_target_series(
                                train_slice[target_col], model_cfg.data.grid_policy
                            )
                        fold_train_slices[uid] = train_slice

                    fold_cluster_int: dict[str, int] = {}
                    fold_sim_med: dict[str, float] = {}
                    fold_clusters_uids: dict[str, list[str]] = {"__all__": list(active_uids)}
                    if is_similarity_global or model_cfg.features.similarity_cluster_feature:
                        from ..similarity import cluster_by_similarity_df

                        fold_panel = pd.concat(
                            [fold_train_slices[u] for u in active_uids], ignore_index=True
                        )
                        fold_clusters = cluster_by_similarity_df(
                            fold_panel,
                            cfg=model_cfg,
                            n_clusters=model_cfg.features.similarity_n_clusters,
                            method=model_cfg.features.similarity_method,
                            min_cluster_size=2,
                            ts_id_col=id_col,
                            date_col=date_col,
                            target_col=target_col,
                        )
                        if is_similarity_global:
                            fold_clusters_uids = {}
                        assigned_fold_uids: set[str] = set()
                        for _, frow in fold_clusters.iterrows():
                            fu = str(frow["ts_id"])
                            cid = str(frow["similarity_cluster_id"])
                            fold_cluster_int[fu] = int(frow.get("cluster_int_id", 0))
                            fold_sim_med[fu] = float(frow.get("similarity_to_medoid", 1.0))
                            if is_similarity_global and fu in fold_train_slices:
                                fold_clusters_uids.setdefault(cid, []).append(fu)
                                assigned_fold_uids.add(fu)
                        if is_similarity_global:
                            for fu in active_uids:
                                if fu not in assigned_fold_uids:
                                    fold_clusters_uids.setdefault("cluster_0", []).append(fu)

                    fold_series_map: dict[str, tuple[pd.Series, pd.DataFrame | None]] = {}
                    fold_futr_map: dict[str, pd.DataFrame | None] = {}
                    fold_lams: dict[str, float | None] = {}
                    for uid in active_uids:
                        fold = folds_by_uid_id[uid][fold_id]
                        sub_raw = raw_grid_frames[uid]
                        train_slice = fold_train_slices[uid]
                        if model_cfg.features.similarity_cluster_feature:
                            train_slice = train_slice.copy()
                            train_slice["similarity_cluster_id"] = fold_cluster_int.get(uid, 0)
                            train_slice["similarity_to_medoid"] = fold_sim_med.get(uid, 1.0)
                        val_future = sub_raw.iloc[fold.train_end : fold.val_end]
                        if model_cfg.features.past_covariates:
                            val_future = val_future.drop(
                                columns=[
                                    c
                                    for c in model_cfg.features.past_covariates
                                    if c in val_future.columns
                                ]
                            )
                        train_target = _target(train_slice, model_cfg)
                        if (
                            model_cfg.features.censored_col
                            or model_cfg.features.outlier_policy != "none"
                        ):
                            train_target, _ = clean_training_target(
                                train_target, train_slice, model_cfg
                            )
                        fold_lam = fit_transform_lambda(
                            train_target,
                            model_cfg.features.transform,
                            simplex_sum=model_cfg.features.simplex_sum,
                        )
                        y_tr, X_tr = build_features(
                            train_slice,
                            model_cfg,
                            fold_lam,
                            model_cls.lags_covariates_internally,
                        )
                        fold_series_map[uid] = (y_tr, X_tr)
                        fold_futr_map[uid] = build_future_features(
                            y_tr,
                            X_tr,
                            model_cfg,
                            horizon=gap + bt_h,
                            future_covariates_df=val_future,
                        )
                        fold_lams[uid] = fold_lam
                        train_rows_total += len(y_tr)

                    preds_map: dict[str, pd.DataFrame] = {}
                    for _cid, c_uids in sorted(fold_clusters_uids.items()):
                        c_active = [u for u in c_uids if u in fold_series_map]
                        if not c_active:
                            continue
                        fold_model = model_cls(resolved, ctx)
                        c_static = (
                            {u: static_map[u] for u in c_active if u in static_map}
                            if static_map
                            else None
                        )
                        fold_model.fit_panel(
                            {u: fold_series_map[u] for u in c_active},
                            static_map=c_static if c_static else None,
                        )
                        n_fits += 1
                        c_preds = fold_model.predict_panel(
                            gap + bt_h,
                            {u: fold_futr_map[u] for u in c_active},
                            quantiles=eff_qs,
                            transform_lambdas={u: fold_lams[u] for u in c_active},
                        )
                        preds_map.update(c_preds)

                    for uid in active_uids:
                        fold = folds_by_uid_id[uid][fold_id]
                        train_slice = fold_train_slices[uid]
                        val_slice = raw_grid_frames[uid].iloc[fold.val_start : fold.val_end]
                        pred = preds_map[uid].iloc[gap:].reset_index(drop=True)
                        y_train_raw = train_slice[target_col].to_numpy(dtype=float)
                        y_val = val_slice[target_col].to_numpy(dtype=float)
                        yhat_raw = pred["yhat_raw"].to_numpy(dtype=float)
                        yhat_adjusted = pred["yhat"].to_numpy(dtype=float)
                        yhat = (
                            yhat_raw if model_cfg.output.point_forecast == "raw" else yhat_adjusted
                        )
                        lower = pred["yhat_lower"].to_numpy(dtype=float)
                        upper = pred["yhat_upper"].to_numpy(dtype=float)
                        cutoff = pd.Timestamp(train_slice[date_col].iloc[-1])
                        fold_oof = pd.DataFrame(
                            {
                                "ds": pd.to_datetime(val_slice[date_col]).to_numpy(),
                                "fold_id": fold.fold_id,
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
                        if has_output_constraints(model_cfg.output):
                            fold_oof = apply_output_constraints(
                                fold_oof,
                                model_cfg.output,
                                bounds_df=val_slice,
                                date_col=model_cfg.data.date_col,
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
                    sub = series_frames[uid]
                    flist = folds_by_uid[uid]
                    n_ach = len(fmetrics_by_uid[uid])
                    n_folds_by_uid[uid] = n_ach
                    metrics_by_uid[uid] = rollup_metrics(fmetrics_by_uid[uid])
                    bt_status_by_uid[uid], bt_note_by_uid[uid] = _backtest_outcome(
                        n_ach, model_cfg, sub
                    )
                    if n_ach > 0:
                        oof_by_uid[uid] = pd.concat(oof_chunks_by_uid[uid], ignore_index=True)
                        bt_refit_by_uid[uid] = "per_fold"
                        geom = resolve_geometry(len(sub), model_cfg)
                        ach_step_by_uid[uid] = geom.step
                        ach_min_by_uid[uid] = geom.min_train
                        first_val_by_uid[uid] = pd.Timestamp(
                            sub[date_col].iloc[flist[0].val_start]
                        ).date()
                        last_val_by_uid[uid] = pd.Timestamp(
                            sub[date_col].iloc[flist[-1].val_end - 1]
                        ).date()
            except Exception as e:  # noqa: BLE001
                _log.warning("panel backtest failed for %s: %r", model_name, e)
                for uid in uids:
                    bt_status_by_uid[uid] = "failed"
                    n_folds_by_uid[uid] = 0
                    bt_note_by_uid[uid] = repr(e)

        # Final fit across the full panel (or per similarity cluster).
        full_series_map: dict[str, tuple[pd.Series, pd.DataFrame | None]] = {}
        full_futr_map: dict[str, pd.DataFrame | None] = {}
        for uid in uids:
            sub = series_frames[uid]
            y_full, X_full = build_features(
                sub, model_cfg, lams[uid], model_cls.lags_covariates_internally
            )
            full_series_map[uid] = (y_full, X_full)
            full_futr_map[uid] = build_future_features(
                y_full,
                X_full,
                model_cfg,
                future_covariates_df=future_frames.get(uid),
            )
            train_rows_total += len(y_full)

        raw_preds_map: dict[str, pd.DataFrame] = {}
        models_by_uid: dict[str, BaseModel] = {}
        first_model: BaseModel | None = None
        for _cid, c_uids in sorted(clusters_uids.items()):
            c_active = [u for u in c_uids if u in full_series_map]
            if not c_active:
                continue
            c_model = model_cls(resolved, ctx)
            c_static = (
                {u: static_map[u] for u in c_active if u in static_map} if static_map else None
            )
            c_model.fit_panel(
                {u: full_series_map[u] for u in c_active},
                static_map=c_static if c_static else None,
            )
            n_fits += 1
            c_preds = c_model.predict_panel(
                model_cfg.data.horizon,
                {u: full_futr_map[u] for u in c_active},
                quantiles=eff_qs,
                transform_lambdas={u: lams[u] for u in c_active},
            )
            raw_preds_map.update(c_preds)
            for u in c_active:
                models_by_uid[u] = c_model
            if first_model is None:
                first_model = c_model

        if not (first_model is not None):
            raise RuntimeError("Invariant failed: first_model is not None")
        model = first_model
        total_fit_seconds = time.perf_counter() - started
        total_cpu_seconds = time.process_time() - cpu_started
        per_series_fit_s = total_fit_seconds / max(1, len(uids))
        per_series_cpu_s = total_cpu_seconds / max(1, len(uids))
        rss_bytes = _process_rss_bytes() if measuring else None
        peak_gpu = _peak_gpu_bytes()
        dev_used = model.device_used()
        best_params = model.get_params()

        metric = cfg.backtest.decision_metric
        corrected = corrected_arm_for(metric)
        ended_at = datetime.now(UTC)

        donor_pool_panel = panel.attrs.get("cold_start_donor_pool")
        if donor_pool_panel is None and model_cfg.features.cold_start_transfer:
            from ..cold_start import build_cold_start_donor_pool

            donor_pool_panel = build_cold_start_donor_pool(panel, model_cfg)

        results: list[CellResult] = []
        serialized_model_ids: set[int] = set()
        for idx, uid in enumerate(uids):
            uid_model = models_by_uid.get(uid, model)
            oof = oof_by_uid[uid]
            uid_y_train = _target(series_frames[uid], model_cfg).dropna().to_numpy(dtype=float)
            uid_seas_p = seasonal_period(model_cfg.data.freq)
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
                    method=model_cfg.output.calibration_method,
                    aci_gamma=model_cfg.output.aci_gamma,
                )
                if oof is not None
                else None
            )
            predictions, interval_calibration = apply_calibration(raw_preds_map[uid], cal, arm)
            uid_diag = _collect_diagnostics(uid_model, uid, model_name)
            if uid in cluster_info_by_uid:
                c_info = dict(cluster_info_by_uid[uid])
                uid_diag["similarity_clusters"] = c_info
                uid_diag["similarity_cluster_id"] = c_info["similarity_cluster_id"]
                uid_diag["similarity_to_medoid"] = c_info["similarity_to_medoid"]
            if uid in supersession_chains:
                uid_diag["supersession"] = dict(supersession_chains[uid])
            if (
                model_cfg.features.cold_start_transfer
                and len(series_frames[uid]) < model_cfg.features.cold_start_min_obs
            ):
                from ..cold_start import forecast_cold_start_series

                hier_cols_cs = (
                    [c for lvl in model_cfg.hierarchy.levels for c in lvl]
                    if model_cfg.hierarchy.enabled
                    else []
                )
                cs_res = forecast_cold_start_series(
                    series_frames[uid],
                    donor_pool_panel,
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
                cs_diag_panel = dict(cs_res.diagnostics)
                cs_diag_panel.setdefault("is_cold_start", True)
                uid_diag["cold_start"] = cs_diag_panel
                uid_diag["cold_start_transfer"] = cs_diag_panel
            predictions, arm_override = apply_quantile_and_cost_rules(predictions, cfg.output)
            if arm_override is not None:
                arm = arm_override
                arm_decision = "configured"
            if has_output_constraints(cfg.output):
                fut_df = full_futr_map.get(uid)
                predictions = apply_output_constraints(
                    predictions,
                    cfg.output,
                    bounds_df=(future_frames.get(uid), fut_df, series_frames[uid]),
                    date_col=cfg.data.date_col,
                )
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

            artifact_bytes: bytes | None = None
            model_obj_id = id(uid_model)
            if cfg.compute.persist_models and model_obj_id not in serialized_model_ids:
                serialized_model_ids.add(model_obj_id)
                try:
                    artifact_bytes = uid_model.serialize()
                except Exception as e:  # noqa: BLE001
                    _log.warning("serialize failed for %s/%s: %r", uid, model_name, e)

            uid_demand_prof = compute_demand_profile(
                _target(series_frames[uid], model_cfg).to_numpy(dtype=float),
                min_cold_start_obs=model_cfg.features.cold_start_min_obs,
            )
            if should_stamp_variant_diagnostics(model_name, cfg):
                uid_diag.update(variant_diagnostics_for(model_name, cfg, model_cls=model_cls))
            if cfg.features.regime_routing:
                uid_diag["demand_profile"] = uid_demand_prof

            results.append(
                CellResult(
                    run_id=run_id,
                    ts_id=uid,
                    model_type=model_name,
                    compute_engine=engine,
                    model_hash=make_model_hash(run_id, uid, model_name, cfg),
                    status="ok",
                    error=None,
                    predictions=predictions,
                    oof=oof,
                    metrics=metrics_by_uid[uid],
                    best_params=uid_model.get_params() if is_similarity_global else best_params,
                    fit_seconds=per_series_fit_s,
                    worker_id=worker_id,
                    cell_started_at=cell_started_at,
                    cell_ended_at=ended_at,
                    artifact_bytes=artifact_bytes,
                    cpu_seconds=per_series_cpu_s if measuring else None,
                    process_rss_bytes=rss_bytes,
                    peak_gpu_bytes=peak_gpu,
                    intraop_threads=intraop_threads,
                    n_obs=len(series_frames[uid]) if measuring else None,
                    device_requested=ctx.device,
                    device_available=available,
                    device_used=dev_used,
                    device_name=device_name,
                    backtest_status=bt_status_by_uid[uid],
                    n_folds_achieved=n_folds_by_uid[uid],
                    backtest_note=bt_note_by_uid[uid],
                    backtest_refit=bt_refit_by_uid[uid],
                    staleness_gap=None,
                    achieved_step=ach_step_by_uid[uid],
                    achieved_min_train=ach_min_by_uid[uid],
                    first_val_date=first_val_by_uid[uid],
                    last_val_date=last_val_by_uid[uid],
                    interval_source="native" if model_cls.supports_native_intervals else "residual",
                    point_forecast_source=arm,
                    point_forecast_decision=arm_decision,
                    interval_calibration=interval_calibration,
                    point_forecast_margin=arm_comparison.get("margin"),
                    hpo_scoring=hpo_scoring_basis(len(series_frames[uid]), cfg, params),
                    diagnostics=uid_diag,
                    demand_profile=uid_demand_prof,
                    n_fits=n_fits if idx == 0 else 0,
                    train_rows_total=train_rows_total if idx == 0 else 0,
                    n_hpo_fits=0,
                )
            )
        if (
            model_cfg.features.transform in ("clr", "ilr")
            or model_cfg.features.simplex_sum is not None
        ):
            from ..simplex import close_simplex_cells

            results = close_simplex_cells(results, model_cfg, history_df=panel)
        return results
    except Exception as e:  # noqa: BLE001
        _log.debug("Handled fallback exception in %s: %s", __name__, e)
        return _panel_errors(e, engine, n_fits=n_fits)
