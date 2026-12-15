"""Top-level reconciliation routers: ``reconcile_forecasts``, ``reconcile_oof``, "
"``reconcile_cells``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from ..backtest import holdout_fold_id
from ..config_literals import ReconciliationMethod
from .hierarchy import HierarchySpec, ensure_hierarchy_nodes_present
from .spatial import (
    mint_whitener,
    project_slice,
    reconcile_matrix,
    verify_coherence,
)

if TYPE_CHECKING:
    from ..config_schema import RunConfig
    from ..worker.cell_types import CellResult


def reconcile_forecasts(
    predictions_df: pd.DataFrame,
    spec: HierarchySpec,
    method: ReconciliationMethod,
    *,
    cfg: RunConfig | None = None,
    history_df: pd.DataFrame | None = None,
    oof_df: pd.DataFrame | None = None,
    middle_level: Sequence[str] | None = None,
    spatial_temporal_weight: float | Literal["auto"] | None = None,
    date_col: str = "forecast_date",
    ts_id_col: str = "ts_id",
    target_col: str = "y",
    stamp_method: bool = True,
) -> pd.DataFrame:
    """Reconcile base forecasts across ``spec`` using ``method`` (pure).

    Applies ``y_tilde = S @ G @ y_hat`` at every forecast date (and per ``model_type`` when the
    column is present). When ``stamp_method=True`` (default), stamps ``model_type`` as
    ``f"{base_model}_{method}"`` so reconciled forecasts can sit alongside base forecasts in the
    registry and leaderboard.
    """
    if predictions_df.empty:
        return predictions_df.copy()

    dcol = date_col if date_col in predictions_df.columns else "ds"
    predictions_df = ensure_hierarchy_nodes_present(
        predictions_df,
        spec,
        ts_id_col=ts_id_col,
        date_col=dcol,
        target_col="yhat",
    )
    if oof_df is not None and not oof_df.empty:
        oof_dcol = "forecast_date" if "forecast_date" in oof_df.columns else "ds"
        oof_df = ensure_hierarchy_nodes_present(
            oof_df,
            spec,
            ts_id_col=ts_id_col,
            date_col=oof_dcol,
            target_col="yhat",
        )
    if method == "cross_temporal_mint":
        from .cross_temporal import reconcile_cross_temporal

        ct_res = reconcile_cross_temporal(
            predictions_df,
            spec,
            history_df=history_df,
            oof_df=oof_df,
            cfg=cfg,
            method="cross_temporal_mint",
            middle_level=middle_level,
            spatial_temporal_weight=spatial_temporal_weight,
            stamp_method=stamp_method,
            return_aggregations=False,
            date_col=dcol,
            ts_id_col=ts_id_col,
            target_col=target_col,
        )
        if not (isinstance(ct_res, pd.DataFrame)):
            raise TypeError("Expected isinstance(ct_res, pd.DataFrame)")
        return ct_res

    has_model_col = "model_type" in predictions_df.columns
    group_models = (
        predictions_df["model_type"].drop_duplicates().tolist() if has_model_col else [None]
    )

    reconciled_parts: list[pd.DataFrame] = []
    for model_name in group_models:
        model_preds = (
            predictions_df[predictions_df["model_type"] == model_name]
            if model_name is not None
            else predictions_df
        )
        model_oof = (
            oof_df[oof_df["model_type"] == model_name]
            if (
                oof_df is not None
                and not oof_df.empty
                and "model_type" in oof_df.columns
                and model_name is not None
            )
            else oof_df
        )
        g_mat = reconcile_matrix(
            spec,
            method,
            history_df=history_df,
            residuals_df=model_oof,
            middle_level=middle_level,
            date_col="ds" if (history_df is not None and "ds" in history_df.columns) else dcol,
            ts_id_col=ts_id_col,
            target_col=target_col,
        )
        p_mat = spec.summing_matrix @ g_mat
        nonneg_lhs, w_inv_sqrt = (
            mint_whitener(spec, model_oof, ts_id_col=ts_id_col)
            if method == "mint_nonneg"
            else (None, None)
        )

        for _dt, slice_df in model_preds.groupby(dcol, sort=True):
            rec_slice = project_slice(
                slice_df,
                spec,
                p_mat,
                ts_id_col=ts_id_col,
                nonneg_lhs=nonneg_lhs,
                w_inv_sqrt=w_inv_sqrt,
            )
            if stamp_method and model_name is not None:
                rec_slice["model_type"] = f"{model_name}_{method}"
            reconciled_parts.append(rec_slice)

    out_df = (
        pd.concat(reconciled_parts, ignore_index=True)
        if reconciled_parts
        else predictions_df.copy()
    )
    final_cs_disc = (
        float(
            verify_coherence(
                out_df,
                spec,
                date_col=dcol,
                ts_id_col=ts_id_col,
                atol=float("inf"),
            )
        )
        if not out_df.empty
        else 0.0
    )
    out_df.attrs["cross_temporal_diagnostics"] = {
        "mode": "spatial_only",
        "spatial_weight_alpha": 1.0,
        "cs_first_discrepancy": 0.0,
        "temp_first_discrepancy": 0.0,
        "final_cs_discrepancy": final_cs_disc,
        "final_temp_discrepancy": 0.0,
    }
    return out_df


reconcile_run = reconcile_forecasts


def reconcile_oof(
    oof_df: pd.DataFrame,
    spec: HierarchySpec,
    method: ReconciliationMethod,
    *,
    cfg: RunConfig | None = None,
    history_df: pd.DataFrame | None = None,
    middle_level: Sequence[str] | None = None,
    spatial_temporal_weight: float | Literal["auto"] | None = None,
    ts_id_col: str = "ts_id",
    target_col: str = "y",
    stamp_method: bool = True,
) -> pd.DataFrame:
    """Reconcile backtest OOF predictions across ``spec`` using ``method`` (pure).

    When ``cfg`` is provided and more than one backtest fold exists, estimates residual-covariance
    weights (`wls_var`, `mint_shrink`, `mint_nonneg`) strictly from inner folds
    (`fold_id != holdout_fold_id(cfg)`) so the holdout fold is never leaked into the reconciliation
    matrix ``G``.
    """
    if oof_df.empty:
        return oof_df.copy()

    dcol = "forecast_date" if "forecast_date" in oof_df.columns else "ds"
    oof_df = ensure_hierarchy_nodes_present(
        oof_df,
        spec,
        ts_id_col=ts_id_col,
        date_col=dcol,
        target_col="yhat",
    )
    fold_col = "cutoff_date" if "cutoff_date" in oof_df.columns else "fold_id"
    has_model_col = "model_type" in oof_df.columns
    models = oof_df["model_type"].drop_duplicates().tolist() if has_model_col else [None]

    parts: list[pd.DataFrame] = []
    for model_name in models:
        m_oof = oof_df[oof_df["model_type"] == model_name] if model_name is not None else oof_df
        fit_oof = m_oof
        if cfg is not None and "fold_id" in m_oof.columns:
            holdout = holdout_fold_id(cfg)
            inner = m_oof[m_oof["fold_id"] != holdout]
            if not inner.empty:
                fit_oof = inner

        has_explicit_ct = (
            cfg is not None and "cross_temporal_mint" in cfg.hierarchy.reconciliation_methods
        )
        if method == "cross_temporal_mint" or (
            cfg is not None
            and not has_explicit_ct
            and (cfg.hierarchy.cross_temporal or cfg.hierarchy.reconcile_temporal)
        ):
            from .cross_temporal import reconcile_cross_temporal

            eff_st_weight = (
                spatial_temporal_weight
                if spatial_temporal_weight is not None
                else (cfg.hierarchy.spatial_temporal_weight if cfg is not None else None)
            )
            if fold_col in m_oof.columns:
                for _fkey, fold_slice in m_oof.groupby(fold_col, sort=True):
                    ct_fold = reconcile_cross_temporal(
                        fold_slice,
                        spec,
                        history_df=history_df,
                        oof_df=fit_oof,
                        cfg=cfg,
                        method=method,
                        middle_level=middle_level,
                        spatial_temporal_weight=eff_st_weight,
                        stamp_method=stamp_method,
                        return_aggregations=False,
                        date_col=dcol,
                        ts_id_col=ts_id_col,
                        target_col=target_col,
                    )
                    if not (isinstance(ct_fold, pd.DataFrame)):
                        raise TypeError("Expected isinstance(ct_fold, pd.DataFrame)")
                    parts.append(ct_fold)
            else:
                ct_all = reconcile_cross_temporal(
                    m_oof,
                    spec,
                    history_df=history_df,
                    oof_df=fit_oof,
                    cfg=cfg,
                    method=method,
                    middle_level=middle_level,
                    spatial_temporal_weight=eff_st_weight,
                    stamp_method=stamp_method,
                    return_aggregations=False,
                    date_col=dcol,
                    ts_id_col=ts_id_col,
                    target_col=target_col,
                )
                if not (isinstance(ct_all, pd.DataFrame)):
                    raise TypeError("Expected isinstance(ct_all, pd.DataFrame)")
                parts.append(ct_all)
            continue

        hist_date_col = (
            cfg.data.date_col
            if cfg is not None
            and history_df is not None
            and cfg.data.date_col in history_df.columns
            else (
                dcol
                if history_df is not None and dcol in history_df.columns
                else ("ds" if history_df is not None and "ds" in history_df.columns else dcol)
            )
        )
        g_mat = reconcile_matrix(
            spec,
            method,
            history_df=history_df,
            residuals_df=fit_oof,
            middle_level=middle_level,
            date_col=hist_date_col,
            ts_id_col=ts_id_col,
            target_col=target_col,
        )
        p_mat = spec.summing_matrix @ g_mat
        nonneg_lhs, w_inv_sqrt = (
            mint_whitener(spec, fit_oof, ts_id_col=ts_id_col)
            if method == "mint_nonneg"
            else (None, None)
        )

        group_keys = [fold_col, dcol] if fold_col in m_oof.columns else [dcol]
        for _key, slice_df in m_oof.groupby(group_keys, sort=True):
            rec_slice = project_slice(
                slice_df,
                spec,
                p_mat,
                ts_id_col=ts_id_col,
                nonneg_lhs=nonneg_lhs,
                w_inv_sqrt=w_inv_sqrt,
            )
            if stamp_method and model_name is not None:
                rec_slice["model_type"] = f"{model_name}_{method}"
            parts.append(rec_slice)

    return pd.concat(parts, ignore_index=True) if parts else oof_df.copy()


def reconcile_cells(
    results: Sequence[CellResult],
    cfg: RunConfig,
    spec: HierarchySpec | None = None,
    *,
    history_df: pd.DataFrame | None = None,
) -> list[CellResult]:
    """Reconcile a full hierarchy's ``CellResult``s across ``cfg.hierarchy.reconciliation_methods``.

    Takes the base ``CellResult``s for all ``n_nodes`` series in ``spec`` and returns new
    ``CellResult``s for every ``(base_model, reconciliation_method)`` pair, with ``model_type``
    stamped as ``f"{base_model}_{method}"``, coherent ``predictions`` and ``oof`` frames, and
    freshly computed backtest ``metrics`` (`metrics.compute_metrics`).
    """
    from ..metrics import compute_metrics
    from ..registry.ids import make_model_hash
    from ..seasonality import seasonal_period

    if not results or not (cfg.hierarchy.enabled or cfg.hierarchy.reconcile_temporal):
        return []

    id_col = cfg.data.ts_id_col
    date_col = cfg.data.date_col
    target_col = cfg.data.target_col
    period = seasonal_period(cfg.data.freq)

    # Index history per ts_id for MASE/RMSSE/MSIS scaling when scoring reconciled OOF.
    y_train_by_id: dict[str, np.ndarray] = {}
    hist_by_id: dict[str, pd.DataFrame] = {}
    if history_df is not None and not history_df.empty:
        for tid, grp in history_df.groupby(id_col, sort=False):
            sorted_grp = grp.sort_values(date_col)
            y_train_by_id[str(tid)] = sorted_grp[target_col].to_numpy(dtype=float)
            hist_by_id[str(tid)] = sorted_grp

    by_model: dict[str, dict[str, CellResult]] = {}
    for res in results:
        if res.status == "ok":
            by_model.setdefault(res.model_type, {})[res.ts_id] = res

    reconciled_results: list[CellResult] = []
    if spec is None:
        # Mode 2: Pure temporal reconciliation across flat panel series (predictions + OOF folds).
        if not cfg.hierarchy.reconcile_temporal:
            return []
        from .temporal import reconcile_series_temporal

        t_methods: list[str] = [
            m for m in cfg.hierarchy.reconciliation_methods if m != "cross_temporal_mint"
        ] or ["mint_shrink"]
        for base_model, cell_map in by_model.items():
            for method in t_methods:
                rec_model_name = f"{base_model}_{method}"
                for nid, base_cell in cell_map.items():
                    hist_s = hist_by_id.get(nid)
                    base_pred_src = base_cell.predictions.attrs.get(
                        "unreconciled_predictions", base_cell.predictions
                    )
                    pred_dcol = (
                        "ds"
                        if "ds" in base_pred_src.columns
                        else (
                            "forecast_date"
                            if "forecast_date" in base_pred_src.columns
                            else date_col
                        )
                    )
                    rec_pred, _ = reconcile_series_temporal(
                        hist_s,
                        base_pred_src,
                        cfg,
                        method=method,
                        oof_df=base_cell.oof,
                        date_col=pred_dcol,
                        target_col=target_col,
                    )
                    rec_oof = base_cell.oof
                    node_metrics = dict(base_cell.metrics)
                    if base_cell.oof is not None and not base_cell.oof.empty:
                        oof_dcol = (
                            "ds"
                            if "ds" in base_cell.oof.columns
                            else (
                                "forecast_date"
                                if "forecast_date" in base_cell.oof.columns
                                else date_col
                            )
                        )
                        fold_col = (
                            "fold_id"
                            if "fold_id" in base_cell.oof.columns
                            else ("cutoff_date" if "cutoff_date" in base_cell.oof.columns else None)
                        )
                        fit_oof = base_cell.oof
                        if "fold_id" in base_cell.oof.columns:
                            holdout = holdout_fold_id(cfg)
                            inner = base_cell.oof[base_cell.oof["fold_id"] != holdout]
                            if not inner.empty:
                                fit_oof = inner
                        fold_groups = (
                            base_cell.oof.groupby(fold_col, sort=True)
                            if fold_col is not None
                            else [(0, base_cell.oof)]
                        )
                        rec_oof_parts: list[pd.DataFrame] = []
                        for _fkey, fold_slice in fold_groups:
                            fold_hist = hist_s
                            if (
                                hist_s is not None
                                and not hist_s.empty
                                and "cutoff_date" in fold_slice.columns
                                and date_col in hist_s.columns
                            ):
                                cutoff_val = fold_slice["cutoff_date"].iloc[0]
                                sub_h = hist_s[
                                    pd.to_datetime(hist_s[date_col]) <= pd.Timestamp(cutoff_val)
                                ]
                                if not sub_h.empty:
                                    fold_hist = sub_h
                            rec_fold, _ = reconcile_series_temporal(
                                fold_hist,
                                fold_slice,
                                cfg,
                                horizon=len(fold_slice),
                                method=method,
                                oof_df=fit_oof,
                                date_col=oof_dcol,
                                target_col=target_col,
                            )
                            rec_oof_parts.append(rec_fold)
                        rec_oof = (
                            pd.concat(rec_oof_parts, ignore_index=True)
                            if rec_oof_parts
                            else base_cell.oof.copy()
                        )
                        if {"y_true", "yhat"}.issubset(rec_oof.columns):
                            lower = (
                                rec_oof["yhat_lower"].to_numpy(dtype=float)
                                if "yhat_lower" in rec_oof.columns
                                else None
                            )
                            upper = (
                                rec_oof["yhat_upper"].to_numpy(dtype=float)
                                if "yhat_upper" in rec_oof.columns
                                else None
                            )
                            node_metrics = compute_metrics(
                                rec_oof["y_true"].to_numpy(dtype=float),
                                rec_oof["yhat"].to_numpy(dtype=float),
                                lower=lower,
                                upper=upper,
                                y_train=y_train_by_id.get(nid),
                                seasonal_period=period,
                            )
                    reconciled_results.append(
                        replace(
                            base_cell,
                            model_type=rec_model_name,
                            model_hash=make_model_hash(base_cell.run_id, nid, rec_model_name, cfg),
                            predictions=rec_pred,
                            oof=rec_oof,
                            metrics=node_metrics,
                        )
                    )
        return reconciled_results

    has_explicit_ct = "cross_temporal_mint" in cfg.hierarchy.reconciliation_methods
    use_cross_temporal_fallback = bool(
        not has_explicit_ct and (cfg.hierarchy.cross_temporal or cfg.hierarchy.reconcile_temporal)
    )
    for base_model, cell_map in by_model.items():
        if set(spec.node_ids) - set(cell_map):
            continue

        pred_frames: list[pd.DataFrame] = []
        oof_frames: list[pd.DataFrame] = []
        for nid in spec.node_ids:
            cell = cell_map[nid]
            pf = cell.predictions.copy()
            pf[id_col] = nid
            pf["model_type"] = base_model
            pred_frames.append(pf)
            if cell.oof is not None and not cell.oof.empty:
                of = cell.oof.copy()
                of[id_col] = nid
                of["model_type"] = base_model
                oof_frames.append(of)

        all_preds = pd.concat(pred_frames, ignore_index=True)
        all_oof = pd.concat(oof_frames, ignore_index=True) if oof_frames else pd.DataFrame()

        pred_dcol_h = (
            "ds"
            if "ds" in all_preds.columns
            else ("forecast_date" if "forecast_date" in all_preds.columns else date_col)
        )
        for method in cfg.hierarchy.reconciliation_methods:
            if method == "cross_temporal_mint" or use_cross_temporal_fallback:
                from .cross_temporal import reconcile_cross_temporal

                ct_preds = reconcile_cross_temporal(
                    all_preds,
                    spec,
                    history_df=history_df,
                    oof_df=all_oof if not all_oof.empty else None,
                    cfg=cfg,
                    method=method,
                    middle_level=cfg.hierarchy.middle_level,
                    spatial_temporal_weight=cfg.hierarchy.spatial_temporal_weight,
                    stamp_method=True,
                    return_aggregations=False,
                    date_col=pred_dcol_h,
                    ts_id_col=id_col,
                    target_col=target_col,
                )
                if not (isinstance(ct_preds, pd.DataFrame)):
                    raise TypeError("Expected isinstance(ct_preds, pd.DataFrame)")
                rec_preds = ct_preds
                rec_oof = (
                    reconcile_oof(
                        all_oof,
                        spec,
                        "cross_temporal_mint" if method == "cross_temporal_mint" else method,
                        cfg=cfg,
                        history_df=history_df,
                        middle_level=cfg.hierarchy.middle_level,
                        spatial_temporal_weight=cfg.hierarchy.spatial_temporal_weight,
                        ts_id_col=id_col,
                        target_col=target_col,
                        stamp_method=True,
                    )
                    if not all_oof.empty
                    else pd.DataFrame()
                )
            else:
                rec_preds = reconcile_forecasts(
                    all_preds,
                    spec,
                    method,
                    cfg=cfg,
                    history_df=history_df,
                    oof_df=all_oof if not all_oof.empty else None,
                    middle_level=cfg.hierarchy.middle_level,
                    date_col=pred_dcol_h,
                    ts_id_col=id_col,
                    target_col=target_col,
                    stamp_method=True,
                )
                rec_oof = (
                    reconcile_oof(
                        all_oof,
                        spec,
                        method,
                        cfg=cfg,
                        history_df=history_df,
                        middle_level=cfg.hierarchy.middle_level,
                        ts_id_col=id_col,
                        target_col=target_col,
                        stamp_method=True,
                    )
                    if not all_oof.empty
                    else pd.DataFrame()
                )

            rec_model_name = f"{base_model}_{method}"
            ct_diag = rec_preds.attrs.get("cross_temporal_diagnostics")
            preds_by_id: dict[str, pd.DataFrame] = {}
            for tid, grp in rec_preds.groupby(id_col, sort=False):
                sub_p = grp.drop(columns=[id_col, "model_type"], errors="ignore").reset_index(
                    drop=True
                )
                if isinstance(ct_diag, Mapping):
                    sub_p.attrs["cross_temporal_diagnostics"] = dict(ct_diag)
                preds_by_id[str(tid)] = sub_p
            oof_by_id = (
                {
                    str(tid): grp.drop(columns=[id_col, "model_type"], errors="ignore").reset_index(
                        drop=True
                    )
                    for tid, grp in rec_oof.groupby(id_col, sort=False)
                }
                if not rec_oof.empty
                else {}
            )

            for nid in spec.node_ids:
                base_cell = cell_map[nid]
                node_oof = oof_by_id.get(nid)
                if (
                    node_oof is not None
                    and not node_oof.empty
                    and {"y_true", "yhat"}.issubset(node_oof.columns)
                ):
                    lower = (
                        node_oof["yhat_lower"].to_numpy(dtype=float)
                        if "yhat_lower" in node_oof.columns
                        else None
                    )
                    upper = (
                        node_oof["yhat_upper"].to_numpy(dtype=float)
                        if "yhat_upper" in node_oof.columns
                        else None
                    )
                    node_metrics = compute_metrics(
                        node_oof["y_true"].to_numpy(dtype=float),
                        node_oof["yhat"].to_numpy(dtype=float),
                        lower=lower,
                        upper=upper,
                        y_train=y_train_by_id.get(nid),
                        seasonal_period=period,
                    )
                else:
                    node_metrics = dict(base_cell.metrics)

                reconciled_results.append(
                    replace(
                        base_cell,
                        model_type=rec_model_name,
                        model_hash=make_model_hash(base_cell.run_id, nid, rec_model_name, cfg),
                        predictions=preds_by_id[nid],
                        oof=node_oof if node_oof is not None else base_cell.oof,
                        metrics=node_metrics,
                    )
                )

    return reconciled_results
