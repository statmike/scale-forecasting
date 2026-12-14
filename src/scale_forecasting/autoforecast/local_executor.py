"""In-memory local panel execution engine for Glass-Box Auto-Forecaster passes."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..config_schema import RunConfig
from ..errors import get_logger
from ..registry.ids import make_model_spec_hash
from ..seasonality import seasonal_period
from .pass_diagnostics import summarize_pass_diagnostics as _summarize_pass_diagnostics

if TYPE_CHECKING:
    from ..worker.cell_types import CellResult

_log = get_logger(__name__)


def _apply_learned_weights(
    base_df: pd.DataFrame,
    wmap: dict[str, float],
    run_id: str,
    strategy: str,
) -> list[dict[str, Any]]:
    """Blend base predictions by learned weights into ``ensemble_<strategy>`` rows (pure)."""
    model_type = f"ensemble_{strategy}"
    rows: list[dict[str, Any]] = []
    if base_df.empty:
        return rows
    models = [m for m in wmap if m in set(base_df["model_type"].unique())]
    if not models:
        return rows
    weights = np.array([wmap[m] for m in models], dtype=float)

    def _blend(value_col: str, target_index: Any = None) -> Any:
        if value_col not in base_df.columns:
            empty_idx = target_index if target_index is not None else pd.MultiIndex.from_tuples([])
            return empty_idx, np.full(len(empty_idx), np.nan, dtype=float)
        wide = base_df.pivot_table(
            index=["ts_id", "forecast_date"],
            columns="model_type",
            values=value_col,
            dropna=False,
        )
        if target_index is not None:
            wide = wide.reindex(index=target_index, columns=models)
        else:
            wide = wide.reindex(columns=models)
        vals = wide.to_numpy(dtype=float)
        present = ~np.isnan(vals)
        wrow = present * weights
        denom = wrow.sum(axis=1)
        num = np.nansum(np.where(present, vals, 0.0) * weights, axis=1)
        blended = np.where(denom > 0.0, num / np.where(denom > 0.0, denom, 1.0), np.nan)
        return wide.index, blended

    index, yhat = _blend("yhat")
    _, lower = _blend("yhat_lower", index)
    _, upper = _blend("yhat_upper", index)
    for (ts_id, forecast_date), yh, lo, up in zip(index, yhat, lower, upper, strict=True):
        if np.isnan(yh):
            continue
        rows.append(
            {
                "run_id": run_id,
                "ts_id": ts_id,
                "model_type": model_type,
                "compute_engine": "ensemble",
                "forecast_date": forecast_date,
                "yhat": float(yh),
                "yhat_lower": None if np.isnan(lo) else float(lo),
                "yhat_upper": None if np.isnan(up) else float(up),
                "quantiles": None,
            }
        )
    return rows


def _execute_local_panel_pass(
    panel_df: pd.DataFrame,
    cfg: RunConfig,
    *,
    cell_cache: dict[tuple[str, str], CellResult],
    future_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Execute ``cfg`` across ``panel_df`` in-memory, reusing cached ``(ts_id, hash)`` cells."""
    from ..backtest import training_window
    from ..diagnostics import (
        compute_bias_report,
        compute_fva,
        compute_horizon_decay,
    )
    from ..ensembler import (
        calibrate_ensemble_predictions,
        combine_calculated,
        combine_oof,
        ensemble_oof_bounds,
        fit_learned,
    )
    from ..features import expand_model_variants, variant_diagnostics_for
    from ..metrics import METRIC_NAMES, compute_metrics
    from ..reconciliation import (
        build_hierarchy,
        reconcile_cells,
        reconcile_forecasts,
        reconcile_oof,
    )
    from ..review import build_attributions_frame, build_predictions_frame
    from ..simplex import close_simplex_predictions, should_close_simplex
    from ..worker import is_panel_model, rollup_metrics, run_cell, run_panel

    ts_col = cfg.data.ts_id_col
    date_col = cfg.data.date_col
    target_col = cfg.data.target_col
    decision = cfg.backtest.decision_metric

    # Separate historical rows from any future covariate rows appended to panel_df
    y_num = pd.to_numeric(panel_df[target_col], errors="coerce")
    hist_only_df = panel_df[y_num.notna()].copy()
    if cfg.features.supersession_map and not hist_only_df.empty:
        from ..cold_start import apply_supersession_map

        hist_only_df = apply_supersession_map(
            hist_only_df,
            cfg.features.supersession_map,
            ts_id_col=ts_col,
            date_col=date_col,
            target_col=target_col,
        )

    effective_models, effective_params = expand_model_variants(cfg)
    exec_cfg = (
        cfg.model_copy(update={"models": effective_models, "model_params": effective_params})
        if (effective_models != list(cfg.models) or effective_params != cfg.model_params)
        else cfg
    )
    if (
        exec_cfg.features.similarity_cluster_feature
        or any("@similarity_global" in m for m in exec_cfg.models)
    ) and not hist_only_df.empty:
        from ..features import add_similarity_features

        hist_only_df = add_similarity_features(hist_only_df, exec_cfg)

    hier_spec = None
    work_hist = hist_only_df
    fut_rows = (
        future_df.copy()
        if future_df is not None and not future_df.empty
        else panel_df[y_num.isna()].copy()
    )
    work_fut = fut_rows
    if exec_cfg.hierarchy.enabled and (
        exec_cfg.hierarchy.levels or exec_cfg.hierarchy.similarity_hierarchy
    ):
        try:
            work_hist, hier_spec = build_hierarchy(hist_only_df, exec_cfg)
            if not fut_rows.empty:
                fut_filled = fut_rows.copy()
                attr_cols = [
                    c
                    for lvl in exec_cfg.hierarchy.levels
                    for c in lvl
                    if c in work_hist.columns and c not in fut_filled.columns
                ]
                if (
                    "__sim_cluster_id__" in work_hist.columns
                    and "__sim_cluster_id__" not in fut_filled.columns
                ):
                    attr_cols.append("__sim_cluster_id__")
                if attr_cols:
                    meta_map = work_hist[[ts_col, *dict.fromkeys(attr_cols)]].drop_duplicates(
                        subset=[ts_col]
                    )
                    fut_filled = fut_filled.merge(meta_map, on=ts_col, how="left")
                fut_filled[target_col] = 0.0
                work_fut, _ = build_hierarchy(fut_filled, exec_cfg)

        except Exception as exc:  # noqa: BLE001 - best-effort stage
            _log.warning("Local pass stage skipped after error: %r", exc)
    hist_groups = {
        str(ts_id): grp.sort_values(date_col).reset_index(drop=True)
        for ts_id, grp in work_hist.groupby(ts_col, sort=True)
    }
    fut_groups: dict[str, pd.DataFrame] = (
        {
            str(ts_id): grp.sort_values(date_col).reset_index(drop=True)
            for ts_id, grp in work_fut.groupby(ts_col, sort=False)
        }
        if not work_fut.empty and ts_col in work_fut.columns
        else {}
    )

    borrowed_models_set: set[str] = set()
    executed_models_set: set[str] = set()

    results_by_model_ts: dict[tuple[str, str], CellResult] = {}

    for m in exec_cfg.models:
        spec_hash = make_model_spec_hash(m, exec_cfg)
        all_cached = all((ts_id, spec_hash) in cell_cache for ts_id in hist_groups)
        if all_cached:
            borrowed_models_set.add(m)
            for ts_id in hist_groups:
                cached_res = cell_cache[(ts_id, spec_hash)]
                results_by_model_ts[(m, ts_id)] = cached_res
            continue

        executed_models_set.add(m)
        if is_panel_model(m, exec_cfg):
            panel_results = run_panel(
                work_hist,
                m,
                exec_cfg,
                future_df=work_fut if not work_fut.empty else None,
            )
            for res in panel_results:
                cell_cache[(str(res.ts_id), spec_hash)] = res
                results_by_model_ts[(m, str(res.ts_id))] = res
        else:
            for ts_id, s_df in hist_groups.items():
                key = (ts_id, spec_hash)
                if key not in cell_cache:
                    cell_cache[key] = run_cell(s_df, m, exec_cfg, future_df=fut_groups.get(ts_id))
                results_by_model_ts[(m, ts_id)] = cell_cache[key]

    unreconciled_metrics_by_model_ts: dict[tuple[str, str], dict[str, float]] = {}
    max_temp_coherence_residual = 0.0
    learned_alpha_float: float | None = None
    if hier_spec is not None:
        has_ct_cfg = bool(
            exec_cfg.hierarchy.reconcile_temporal
            or exec_cfg.hierarchy.cross_temporal
            or "cross_temporal_mint" in exec_cfg.hierarchy.reconciliation_methods
        )
        non_ct_methods = [
            m for m in exec_cfg.hierarchy.reconciliation_methods if m != "cross_temporal_mint"
        ]
        primary_method: Any = (
            non_ct_methods[0] if non_ct_methods else ("wls_struct" if has_ct_cfg else "bottom_up")
        )
        for (m_u, ts_u), res_u in results_by_model_ts.items():
            if res_u.status == "ok":
                unreconciled_metrics_by_model_ts[(m_u, ts_u)] = dict(res_u.metrics)
        try:
            primary_hier_cfg = exec_cfg.model_copy(
                update={
                    "hierarchy": exec_cfg.hierarchy.model_copy(
                        update={
                            "reconciliation_methods": [primary_method],
                            "reconcile_temporal": False,
                            "cross_temporal": False,
                        }
                    )
                }
            )
            models_to_reconcile: list[CellResult] = []
            for m_u in exec_cfg.models:
                s_hash = f"{make_model_spec_hash(m_u, exec_cfg)}:rec:{primary_method}"
                if all((ts_id, s_hash) in cell_cache for ts_id in hist_groups):
                    for ts_id in hist_groups:
                        r_cached = cell_cache[(ts_id, s_hash)]
                        results_by_model_ts[(r_cached.model_type, ts_id)] = r_cached
                else:
                    for ts_id in hist_groups:
                        c_u = results_by_model_ts.get((m_u, ts_id))
                        if c_u is not None:
                            models_to_reconcile.append(c_u)
            if models_to_reconcile:
                rec_cells = reconcile_cells(
                    models_to_reconcile,
                    primary_hier_cfg,
                    hier_spec,
                    history_df=work_hist,
                )
                for r_cell in rec_cells:
                    base_m = r_cell.model_type[: -len(f"_{primary_method}")]
                    s_hash = f"{make_model_spec_hash(base_m, exec_cfg)}:rec:{primary_method}"
                    cell_cache[(str(r_cell.ts_id), s_hash)] = r_cell
                    results_by_model_ts[(r_cell.model_type, str(r_cell.ts_id))] = r_cell
            if has_ct_cfg:
                ct_method = "cross_temporal_mint"
                ct_hier_cfg = exec_cfg.model_copy(
                    update={
                        "hierarchy": exec_cfg.hierarchy.model_copy(
                            update={
                                "reconciliation_methods": [ct_method],
                                "reconcile_temporal": True,
                                "cross_temporal": True,
                            }
                        )
                    }
                )
                ct_to_reconcile: list[CellResult] = []
                for m_u in exec_cfg.models:
                    s_hash = f"{make_model_spec_hash(m_u, exec_cfg)}:rec:{ct_method}"
                    if all((ts_id, s_hash) in cell_cache for ts_id in hist_groups):
                        for ts_id in hist_groups:
                            r_cached = cell_cache[(ts_id, s_hash)]
                            results_by_model_ts[(r_cached.model_type, ts_id)] = r_cached
                            ct_diag = r_cached.predictions.attrs.get(
                                "cross_temporal_diagnostics", {}
                            )
                            if isinstance(ct_diag, Mapping):
                                if "spatial_weight_alpha" in ct_diag:
                                    learned_alpha_float = float(ct_diag["spatial_weight_alpha"])
                                max_temp_coherence_residual = max(
                                    max_temp_coherence_residual,
                                    float(
                                        ct_diag.get(
                                            "final_temp_discrepancy",
                                            ct_diag.get("temporal_discrepancy", 0.0),
                                        )
                                    ),
                                )
                    else:
                        for ts_id in hist_groups:
                            c_u = results_by_model_ts.get((m_u, ts_id))
                            if c_u is not None:
                                ct_to_reconcile.append(c_u)
                if ct_to_reconcile:
                    ct_cells = reconcile_cells(
                        ct_to_reconcile,
                        ct_hier_cfg,
                        hier_spec,
                        history_df=work_hist,
                    )
                    for r_cell in ct_cells:
                        base_m = r_cell.model_type[: -len(f"_{ct_method}")]
                        s_hash = f"{make_model_spec_hash(base_m, exec_cfg)}:rec:{ct_method}"
                        cell_cache[(str(r_cell.ts_id), s_hash)] = r_cell
                        results_by_model_ts[(r_cell.model_type, str(r_cell.ts_id))] = r_cell
                        ct_diag = r_cell.predictions.attrs.get("cross_temporal_diagnostics", {})
                        if isinstance(ct_diag, Mapping):
                            if "spatial_weight_alpha" in ct_diag:
                                learned_alpha_float = float(ct_diag["spatial_weight_alpha"])
                            max_temp_coherence_residual = max(
                                max_temp_coherence_residual,
                                float(
                                    ct_diag.get(
                                        "final_temp_discrepancy",
                                        ct_diag.get("temporal_discrepancy", 0.0),
                                    )
                                ),
                            )
        except Exception as exc:  # noqa: BLE001 - best-effort stage
            _log.warning("Local pass stage skipped after error: %r", exc)
    if hier_spec is None and exec_cfg.hierarchy.reconcile_temporal:
        for (m_u, ts_u), res_u in results_by_model_ts.items():
            if res_u.status == "ok":
                unreconciled_metrics_by_model_ts[(m_u, ts_u)] = dict(res_u.metrics)
        try:
            from ..temporal_reconciliation import verify_temporal_coherence

            t_method = str(
                exec_cfg.hierarchy.reconciliation_methods[0]
                if exec_cfg.hierarchy.reconciliation_methods
                else "wls_struct"
            )
            t_to_reconcile: list[CellResult] = []
            for m_u in exec_cfg.models:
                s_hash = f"{make_model_spec_hash(m_u, exec_cfg)}:trec:{t_method}"
                if all((ts_id, s_hash) in cell_cache for ts_id in hist_groups):
                    for ts_id in hist_groups:
                        r_cached = cell_cache[(ts_id, s_hash)]
                        results_by_model_ts[(r_cached.model_type, ts_id)] = r_cached
                else:
                    for ts_id in hist_groups:
                        c_u = results_by_model_ts.get((m_u, ts_id))
                        if c_u is not None:
                            t_to_reconcile.append(c_u)
            if t_to_reconcile:
                t_cells = reconcile_cells(
                    t_to_reconcile,
                    exec_cfg,
                    None,
                    history_df=work_hist,
                )
                s_period_t = seasonal_period(exec_cfg.data.freq)
                for r_cell in t_cells:
                    raw_m = str(r_cell.model_type)
                    orig_m = (
                        raw_m[: -len(f"_{t_method}")] if raw_m.endswith(f"_{t_method}") else raw_m
                    )
                    t_name = f"{orig_m}_temporal"
                    agg_by_k = r_cell.predictions.attrs.get("aggregated_by_k")
                    t_spec_attr = r_cell.predictions.attrs.get("temporal_spec")
                    if isinstance(agg_by_k, Mapping) and not r_cell.predictions.empty:
                        c_disc = verify_temporal_coherence(
                            r_cell.predictions["yhat"].to_numpy(dtype=float),
                            agg_by_k,
                            spec=t_spec_attr,
                            raise_on_error=False,
                        )
                        max_temp_coherence_residual = max(
                            max_temp_coherence_residual, float(c_disc)
                        )
                    t_metrics = dict(r_cell.metrics)
                    h_series = hist_groups.get(str(r_cell.ts_id))
                    if (
                        r_cell.oof is not None
                        and not r_cell.oof.empty
                        and h_series is not None
                        and not h_series.empty
                    ):
                        hist_ds = pd.to_datetime(h_series[date_col]).to_numpy()
                        hist_y = pd.to_numeric(h_series[target_col], errors="coerce").to_numpy(
                            dtype=np.float64
                        )
                        fold_panels_t: list[dict[str, float]] = []
                        for _fid, fg in r_cell.oof.sort_values("ds").groupby("fold_id"):
                            lo_t = (
                                fg["yhat_lower"].to_numpy(dtype=np.float64)
                                if "yhat_lower" in fg.columns and fg["yhat_lower"].notna().all()
                                else None
                            )
                            hi_t = (
                                fg["yhat_upper"].to_numpy(dtype=np.float64)
                                if "yhat_upper" in fg.columns and fg["yhat_upper"].notna().all()
                                else None
                            )
                            fold_panels_t.append(
                                compute_metrics(
                                    fg["y_true"].to_numpy(dtype=np.float64),
                                    fg["yhat"].to_numpy(dtype=np.float64),
                                    lower=lo_t,
                                    upper=hi_t,
                                    y_train=training_window(
                                        hist_ds,
                                        hist_y,
                                        fg["cutoff_date"].min()
                                        if "cutoff_date" in fg.columns
                                        else None,
                                        exec_cfg,
                                    ),
                                    seasonal_period=s_period_t,
                                )
                            )
                        if fold_panels_t:
                            t_metrics = rollup_metrics(fold_panels_t)
                    r_tagged = replace(r_cell, model_type=t_name, metrics=t_metrics)
                    s_hash = f"{make_model_spec_hash(orig_m, exec_cfg)}:trec:{t_method}"
                    cell_cache[(str(r_cell.ts_id), s_hash)] = r_tagged
                    results_by_model_ts[(t_name, str(r_cell.ts_id))] = r_tagged

        except Exception as exc:  # noqa: BLE001 - best-effort stage
            _log.warning("Local pass stage skipped after error: %r", exc)
    # Assemble base predictions, OOF, metrics, and attributions across all series
    base_pred_parts: list[pd.DataFrame] = []
    oof_parts: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    attr_rows: list[dict[str, Any]] = []

    for (m, ts_id), res in results_by_model_ts.items():
        if res.status != "ok":
            continue
        pred = res.predictions.rename(columns={"ds": "forecast_date"}).assign(
            ts_id=ts_id, model_type=m
        )
        base_pred_parts.append(
            pred[["ts_id", "model_type", "forecast_date", "yhat", "yhat_lower", "yhat_upper"]]
        )
        m_row: dict[str, Any] = {"ts_id": ts_id, "model_type": m, "kind": "base"}
        m_row.update({k: res.metrics.get(k, float("nan")) for k in METRIC_NAMES})
        metric_rows.append(m_row)

        if res.oof is not None and not res.oof.empty:
            oof_parts.append(
                res.oof.rename(columns={"ds": "forecast_date"}).assign(ts_id=ts_id, model_type=m)
            )
        if res.diagnostics and isinstance(res.diagnostics, dict):
            f_attr = res.diagnostics.get("feature_attributions")
            if isinstance(f_attr, dict) and f_attr:
                attr_rows.append(
                    {
                        "ts_id": ts_id,
                        "model_type": m,
                        "compute_engine": res.compute_engine,
                        "fit_diagnostics": json.dumps({"feature_attributions": f_attr}),
                    }
                )

    base_pred_df = (
        pd.concat(base_pred_parts, ignore_index=True) if base_pred_parts else pd.DataFrame()
    )
    oof_df = pd.concat(oof_parts, ignore_index=True) if oof_parts else pd.DataFrame()
    metric_df = pd.DataFrame(metric_rows)

    # Build ensembles across the panel if enabled
    ens_pred_df = pd.DataFrame()
    ens_oof_df = pd.DataFrame()
    avail_pred_models = (
        set(base_pred_df["model_type"].astype(str).unique()) if not base_pred_df.empty else set()
    )
    avail_oof_models = (
        set(oof_df["model_type"].astype(str).unique()) if not oof_df.empty else avail_pred_models
    )
    avail_ens_models = [
        m
        for m in exec_cfg.models
        if m in avail_pred_models and (oof_df.empty or m in avail_oof_models)
    ]
    if exec_cfg.ensemble.enabled and not base_pred_df.empty and len(avail_ens_models) >= 2:
        ens_cfg = (
            exec_cfg.model_copy(update={"models": avail_ens_models})
            if avail_ens_models != list(exec_cfg.models)
            else exec_cfg
        )
        ens_pred_rows: list[dict[str, Any]] = list(
            combine_calculated(base_pred_df, ens_cfg, metric_df, oof_df)
        )
        learned_weights: dict[str, dict[str, float]] = {}
        if not oof_df.empty and any(
            s in ("nnls", "ridge", "xgb") for s in ens_cfg.ensemble.strategies
        ):
            try:
                learned_weights, _, _ = fit_learned(oof_df, ens_cfg)
            except Exception as exc:  # noqa: BLE001 - best-effort stage
                _log.warning("Local pass stage skipped after error: %r", exc)
            for strategy, wmap in learned_weights.items():
                ens_pred_rows.extend(
                    _apply_learned_weights(base_pred_df, wmap, ens_cfg.run_name, strategy)
                )

        if not oof_df.empty:
            try:
                ens_oof_df = combine_oof(oof_df, ens_cfg, learned_weights)
            except Exception as exc:  # noqa: BLE001 - best-effort stage
                _log.warning("Local pass stage skipped after error: %r", exc)
        if ens_pred_rows:
            ens_pred_rows = calibrate_ensemble_predictions(ens_pred_rows, ens_oof_df, ens_cfg)
            ens_pred_df = pd.DataFrame(ens_pred_rows)

        # When hierarchy is enabled, reconcile ensemble predictions & OOF in-place so winning
        # ensembles preserve exact cross-level additive coherence and non-negativity.
        if hier_spec is not None and not ens_pred_df.empty:
            primary_method = (
                exec_cfg.hierarchy.reconciliation_methods[0]
                if exec_cfg.hierarchy.reconciliation_methods
                else "bottom_up"
            )
            try:
                ens_pred_df = reconcile_forecasts(
                    ens_pred_df,
                    hier_spec,
                    primary_method,
                    history_df=work_hist,
                    oof_df=ens_oof_df,
                    date_col="forecast_date",
                    ts_id_col="ts_id",
                    target_col=target_col,
                    stamp_method=False,
                )
                if not ens_oof_df.empty:
                    ens_oof_df = reconcile_oof(
                        ens_oof_df,
                        hier_spec,
                        primary_method,
                        cfg=exec_cfg,
                        history_df=work_hist,
                        ts_id_col="ts_id",
                        target_col=target_col,
                        stamp_method=False,
                    )

            except Exception as exc:  # noqa: BLE001 - best-effort stage
                _log.warning("Local pass stage skipped after error: %r", exc)
        # Score ensemble OOF per series
        if not ens_oof_df.empty:
            s_period = seasonal_period(exec_cfg.data.freq)
            for (m_type, ens_ts_id), grp in ens_oof_df.groupby(["model_type", "ts_id"]):
                h_series = hist_groups.get(str(ens_ts_id))
                if h_series is None or h_series.empty:
                    continue
                hist_ds = pd.to_datetime(h_series[date_col]).to_numpy()
                hist_y = pd.to_numeric(h_series[target_col], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                fold_panels: list[dict[str, float]] = []
                for fold_id, fg in grp.sort_values("forecast_date").groupby("fold_id"):
                    lo, hi = ensemble_oof_bounds(grp, fold_id, exec_cfg)
                    fold_panels.append(
                        compute_metrics(
                            fg["y_true"].to_numpy(dtype=np.float64),
                            fg["yhat"].to_numpy(dtype=np.float64),
                            lower=lo,
                            upper=hi,
                            y_train=training_window(
                                hist_ds,
                                hist_y,
                                fg["cutoff_date"].min() if "cutoff_date" in fg.columns else None,
                                exec_cfg,
                            ),
                            seasonal_period=s_period,
                        )
                    )
                panel_scores = rollup_metrics(fold_panels)
                e_row: dict[str, Any] = {
                    "ts_id": str(ens_ts_id),
                    "model_type": str(m_type),
                    "kind": "ensemble",
                }
                e_row.update({k: panel_scores.get(k, float("nan")) for k in METRIC_NAMES})
                metric_rows.append(e_row)

    all_preds_raw = (
        pd.concat([base_pred_df, ens_pred_df], ignore_index=True)
        if not ens_pred_df.empty
        else base_pred_df.copy()
    )

    all_oof = (
        pd.concat([oof_df, ens_oof_df], ignore_index=True)
        if not ens_oof_df.empty
        else oof_df.copy()
    )

    if should_close_simplex(exec_cfg):
        target_sum = float(exec_cfg.features.simplex_sum or 1.0)
        if not all_preds_raw.empty:
            all_preds_raw = close_simplex_predictions(
                all_preds_raw,
                target_sum=target_sum,
                date_col="forecast_date",
                ts_id_col="ts_id",
            )
        if not all_oof.empty:
            all_oof = close_simplex_predictions(
                all_oof,
                target_sum=target_sum,
                date_col="forecast_date",
                ts_id_col="ts_id",
            )

    # Build aggregated leaderboard across series
    full_metric_df = pd.DataFrame(metric_rows)
    lb_rows: list[dict[str, Any]] = []
    if not full_metric_df.empty:
        for m_type, grp in full_metric_df.groupby("model_type", sort=False):
            m_str = str(m_type)
            is_ens = m_str.startswith("ensemble_")
            if is_ens:
                vdiag = {
                    "base_model": m_str,
                    "scope_capability": "ensemble",
                    "training_mode": "ensemble",
                    "cov_profile": "ensemble",
                }
            else:
                try:
                    vdiag = variant_diagnostics_for(m_str, exec_cfg)
                except Exception as _exc:  # noqa: BLE001 - reconciled or custom pseudo-models
                    _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
                    vdiag = {
                        "base_model": m_str.split("@", 1)[0],
                        "scope_capability": "reconciled",
                        "training_mode": "reconciled",
                        "cov_profile": "reconciled",
                    }
            row_lb: dict[str, Any] = {
                "model_type": m_str,
                "base_model": vdiag["base_model"],
                "kind": "ensemble" if is_ens else "base",
                "n_cells": len(grp),
            }
            for k in METRIC_NAMES:
                val_k = float(grp[k].mean()) if k in grp else float("nan")
                row_lb[k] = val_k
                row_lb[f"mean_{k}"] = val_k
            row_lb["mean_wis"] = row_lb.get("mean_interval_score", float("nan"))
            row_lb["mean_pinball_loss"] = row_lb.get("mean_pinball", float("nan"))
            lb_rows.append(row_lb)

    sort_col = f"mean_{decision}" if lb_rows and f"mean_{decision}" in lb_rows[0] else decision
    leaderboard_df = (
        pd.DataFrame(lb_rows).sort_values(sort_col, na_position="last").reset_index(drop=True)
        if lb_rows
        else pd.DataFrame()
    )

    oof_for_diag = (
        all_oof.rename(columns={"forecast_date": "ds"}) if not all_oof.empty else pd.DataFrame()
    )
    hist_for_diag = hist_only_df.rename(columns={ts_col: "ts_id", date_col: "ds", target_col: "y"})

    fva_df = compute_fva(oof_for_diag, metric=decision, series_df=hist_for_diag)
    horizon_decay_df = compute_horizon_decay(oof_for_diag, metric=decision)
    bias_df = compute_bias_report(oof_for_diag)
    attributions_df = build_attributions_frame(attr_rows, level="global")

    pred_records: list[dict[str, Any]] = (
        [{str(k): v for k, v in r.items()} for r in all_preds_raw.to_dict(orient="records")]
        if not all_preds_raw.empty
        else []
    )
    oof_records: list[dict[str, Any]] = (
        [{str(k): v for k, v in r.items()} for r in all_oof.to_dict(orient="records")]
        if not all_oof.empty
        else []
    )
    hist_records: list[dict[str, Any]] = [
        {str(k): v for k, v in r.items()}
        for r in hist_only_df[[ts_col, date_col, target_col]]
        .rename(columns={ts_col: "ts_id", date_col: "ds", target_col: "y"})
        .to_dict(orient="records")
    ]
    predictions_frame = build_predictions_frame(
        pred_records,
        oof_rows=oof_records,
        history_rows=hist_records,
    )

    hierarchy_summary_df = pd.DataFrame()
    reconciliation_lift_pct = 0.0
    rec_mode = "none"
    max_spatial_coh = float("nan")
    has_ct_flag = bool(
        hier_spec is not None
        and (
            exec_cfg.hierarchy.reconcile_temporal
            or exec_cfg.hierarchy.cross_temporal
            or "cross_temporal_mint" in exec_cfg.hierarchy.reconciliation_methods
        )
    )
    learned_alpha: float = (
        float(learned_alpha_float)
        if learned_alpha_float is not None
        else (
            float(exec_cfg.hierarchy.spatial_temporal_weight)
            if isinstance(exec_cfg.hierarchy.spatial_temporal_weight, (int, float))
            and not isinstance(exec_cfg.hierarchy.spatial_temporal_weight, bool)
            else (
                0.0
                if (hier_spec is None and exec_cfg.hierarchy.reconcile_temporal)
                else (0.5 if has_ct_flag else 1.0)
            )
        )
    )
    ct_beats_spatial = False
    if hier_spec is not None and not full_metric_df.empty:
        from ..reconciliation import verify_coherence

        leaf_ids = set(hist_only_df[ts_col].astype(str).unique())
        all_node_ids = set(work_hist[ts_col].astype(str).unique())
        root_ids = {
            nid
            for nid in all_node_ids
            if nid in ("TOTAL", "__total__", "root") or nid.startswith("TOTAL")
        }
        if not root_ids:
            root_ids = {
                nid for nid in (all_node_ids - leaf_ids) if "/" not in nid and "|" not in nid
            }
        mid_ids = (all_node_ids - leaf_ids) - root_ids

        has_ct = has_ct_flag
        rec_mode = "cross_temporal" if has_ct else "spatial_only"
        primary_rec_method = (
            "cross_temporal_mint"
            if (has_ct and "cross_temporal_mint" in exec_cfg.hierarchy.reconciliation_methods)
            else (
                exec_cfg.hierarchy.reconciliation_methods[0]
                if exec_cfg.hierarchy.reconciliation_methods
                else "mint_nonneg"
            )
        )
        if not all_preds_raw.empty:
            rec_suffixes = tuple(
                f"_{m}"
                for m in (
                    *exec_cfg.hierarchy.reconciliation_methods,
                    "wls_struct",
                    "cross_temporal_mint",
                )
            )
            rec_preds_sub = all_preds_raw[
                all_preds_raw["model_type"].astype(str).str.endswith(rec_suffixes)
            ]
            if not rec_preds_sub.empty:
                try:
                    max_spatial_coh = float(
                        verify_coherence(
                            rec_preds_sub,
                            hier_spec,
                            date_col="forecast_date",
                            ts_id_col="ts_id",
                            atol=float("inf"),
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - best-effort stage
                    _log.warning("Local pass stage skipped after error: %r", exc)
        neg_leaf_count = int(
            (all_preds_raw[all_preds_raw["ts_id"].astype(str).isin(leaf_ids)]["yhat"] < -1e-9).sum()
            if not all_preds_raw.empty
            else 0
        )

        if has_ct and decision in full_metric_df.columns:
            m_means = full_metric_df.groupby("model_type")[decision].mean().dropna()
            ct_scores = [
                float(v)
                for k, v in m_means.items()
                if str(k).endswith("_cross_temporal_mint") and math.isfinite(float(v))
            ]
            sp_methods = [
                rm
                for rm in (*exec_cfg.hierarchy.reconciliation_methods, "wls_struct")
                if rm != "cross_temporal_mint"
            ]
            sp_scores = [
                float(v)
                for k, v in m_means.items()
                if not str(k).endswith("_cross_temporal_mint")
                and any(str(k).endswith(f"_{rm}") for rm in sp_methods)
                and math.isfinite(float(v))
            ]
            if ct_scores and sp_scores:
                ct_beats_spatial = min(ct_scores) <= min(sp_scores)
            elif ct_scores:
                ct_beats_spatial = True
            if ct_beats_spatial:
                primary_rec_method = "cross_temporal_mint"

        # Compute unreconciled vs reconciled scores per hierarchy level
        unrec_rows: list[dict[str, Any]] = []
        for (m_u, ts_u), m_dict in unreconciled_metrics_by_model_ts.items():
            if decision in m_dict and math.isfinite(float(m_dict[decision])):
                unrec_rows.append(
                    {"model_type": m_u, "ts_id": str(ts_u), "score": float(m_dict[decision])}
                )
        unrec_df = pd.DataFrame(unrec_rows)

        level_buckets = [
            ("Level 0: Root (Total)", root_ids),
            ("Level 1: Intermediate", mid_ids),
            ("Level 2: Leaf Series", leaf_ids),
            ("All Hierarchy Nodes", all_node_ids),
        ]
        h_rows: list[dict[str, Any]] = []
        for lvl_name, node_set in level_buckets:
            if not node_set:
                continue
            rec_sub = full_metric_df[full_metric_df["ts_id"].astype(str).isin(node_set)]
            if rec_sub.empty or decision not in rec_sub.columns:
                continue
            rec_by_m = rec_sub.groupby("model_type")[decision].mean().dropna()
            if rec_by_m.empty:
                continue
            rec_best = float(rec_by_m.min())

            unrec_best = rec_best
            if not unrec_df.empty:
                u_sub = unrec_df[unrec_df["ts_id"].isin(node_set)]
                if not u_sub.empty:
                    u_by_m = u_sub.groupby("model_type")["score"].mean().dropna()
                    if not u_by_m.empty:
                        unrec_best = float(u_by_m.min())
            lift_pct = (
                round(100.0 * (unrec_best - rec_best) / max(1e-9, unrec_best), 2)
                if math.isfinite(unrec_best) and unrec_best > 1e-9
                else 0.0
            )
            h_rows.append(
                {
                    "hierarchy_level": lvl_name,
                    "n_nodes": len(node_set),
                    "reconciliation_method": primary_rec_method,
                    "reconciliation_mode": rec_mode,
                    "decision_metric": decision,
                    "unreconciled_score": round(unrec_best, 4),
                    "reconciled_score": round(rec_best, 4),
                    "reconciliation_lift_pct": lift_pct,
                    "max_coherence_residual": round(max_spatial_coh, 8),
                    "temporal_coherence_residual": round(max_temp_coherence_residual, 8),
                    "negative_leaf_count": neg_leaf_count
                    if "Leaf" in lvl_name or "All" in lvl_name
                    else 0,
                }
            )
            if lvl_name == "All Hierarchy Nodes":
                reconciliation_lift_pct = lift_pct
        hierarchy_summary_df = pd.DataFrame(h_rows)
    elif exec_cfg.hierarchy.reconcile_temporal and not full_metric_df.empty:
        rec_mode = "temporal_only"
        t_method_name = str(
            exec_cfg.hierarchy.reconciliation_methods[0]
            if exec_cfg.hierarchy.reconciliation_methods
            else "wls_struct"
        )
        all_node_ids = set(work_hist[ts_col].astype(str).unique())
        neg_leaf_count = int(
            (all_preds_raw["yhat"] < -1e-9).sum() if not all_preds_raw.empty else 0
        )
        rec_by_m = (
            full_metric_df.groupby("model_type")[decision].mean().dropna()
            if decision in full_metric_df.columns
            else pd.Series(dtype=float)
        )
        rec_best = float(rec_by_m.min()) if not rec_by_m.empty else 0.0
        unrec_best = rec_best
        unrec_rows_t: list[dict[str, Any]] = []
        for (m_u, ts_u), m_dict in unreconciled_metrics_by_model_ts.items():
            if decision in m_dict and math.isfinite(float(m_dict[decision])):
                unrec_rows_t.append(
                    {"model_type": m_u, "ts_id": str(ts_u), "score": float(m_dict[decision])}
                )
        if unrec_rows_t:
            u_by_m_t = pd.DataFrame(unrec_rows_t).groupby("model_type")["score"].mean().dropna()
            if not u_by_m_t.empty:
                unrec_best = float(u_by_m_t.min())
        reconciliation_lift_pct = (
            round(100.0 * (unrec_best - rec_best) / max(1e-9, unrec_best), 2)
            if math.isfinite(unrec_best) and unrec_best > 1e-9
            else 0.0
        )
        hierarchy_summary_df = pd.DataFrame(
            [
                {
                    "hierarchy_level": "All Hierarchy Nodes",
                    "n_nodes": len(all_node_ids),
                    "reconciliation_method": t_method_name,
                    "reconciliation_mode": rec_mode,
                    "decision_metric": decision,
                    "unreconciled_score": round(unrec_best, 4),
                    "reconciled_score": round(rec_best, 4),
                    "reconciliation_lift_pct": reconciliation_lift_pct,
                    "max_coherence_residual": round(max_temp_coherence_residual, 8),
                    "temporal_coherence_residual": round(max_temp_coherence_residual, 8),
                    "negative_leaf_count": neg_leaf_count,
                }
            ]
        )

    diag_summary = _summarize_pass_diagnostics(
        cfg=exec_cfg,
        leaderboard_df=leaderboard_df,
        fva_df=fva_df,
        horizon_decay_df=horizon_decay_df,
        bias_df=bias_df,
        attributions_df=attributions_df,
        oof_df=oof_for_diag,
        hist_df=hist_for_diag,
        reconciliation_lift_pct=reconciliation_lift_pct,
    )
    diag_summary["reconciliation_mode"] = rec_mode
    diag_summary["spatial_coherence_residual"] = round(max_spatial_coh, 8)
    diag_summary["temporal_coherence_residual"] = round(max_temp_coherence_residual, 8)
    diag_summary["spatial_weight_alpha"] = learned_alpha
    diag_summary["cross_temporal_beats_spatial"] = ct_beats_spatial

    return {
        "effective_config": exec_cfg,
        "borrowed_models": tuple(sorted(borrowed_models_set)),
        "executed_models": tuple(sorted(executed_models_set)),
        "leaderboard_df": leaderboard_df,
        "predictions_df": predictions_frame,
        "raw_predictions_df": all_preds_raw,
        "oof_df": oof_for_diag,
        "fva_df": fva_df,
        "horizon_decay_df": horizon_decay_df,
        "bias_df": bias_df,
        "attributions_df": attributions_df,
        "hierarchy_summary_df": hierarchy_summary_df,
        "hierarchy_spec": hier_spec,
        "diagnostics_summary": diag_summary,
    }


apply_learned_weights = _apply_learned_weights
execute_local_panel_pass = _execute_local_panel_pass
