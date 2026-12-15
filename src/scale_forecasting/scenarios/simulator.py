"""End-to-end what-if scenario simulator across local, panel, ensemble, and reconciled models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from ..backtest import backtest_cell
from ..calibration import (
    Calibration,
    apply_calibration,
    apply_output_constraints,
    apply_quantile_and_cost_rules,
    calibrate_from_oof,
    has_output_constraints,
    resolve_arm,
)
from ..config import LEARNED_STRATEGIES, RunConfig, corrected_arm_for
from ..errors import get_logger
from ..features import (
    build_features,
    build_future_features,
    extract_static_covariates,
    fit_transform_lambda,
    regularize_series_grid,
    resolve_model_variant,
)
from ..models import base_model_name, get_model
from ..models.base_model import ModelContext
from ..worker import is_panel_model
from .shocks import (
    apply_learned_ensemble_rows as _apply_learned_ensemble_rows,
)
from .shocks import (
    apply_scenario_shocks,
)
from .shocks import (
    build_baseline_future_frame as _build_baseline_future_frame,
)
from .shocks import (
    clamp_monotonic_trajectories as _clamp_monotonic_trajectories,
)
from .shocks import (
    infer_price_col as _infer_price_col,
)
from .shocks import (
    resolve_unit_cost_array as _resolve_unit_cost_array,
)

_log = get_logger(__name__)


def simulate_scenarios(
    data: pd.DataFrame,
    cfg: RunConfig | Mapping[str, Any],
    scenarios: Mapping[str, Mapping[str, Any]],
    *,
    models: Sequence[str] | None = None,
    future_covariates_df: pd.DataFrame | None = None,
    price_col: str | None = None,
    unit_cost: float | Mapping[str, float] | str | None = None,
    reconcile: bool = True,
    include_inventory_impact: bool = False,
    lead_time: float = 7.0,
    lead_time_std: float = 0.0,
    service_level: float | None = 0.95,
    oof_df: pd.DataFrame | None = None,
    inventory_params: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Run full-chain counterfactual scenarios across base models, ensembles, hierarchy, margin,
    and inventory policy (pure, offline).

    1. **Base Model Shocks:** Fits each candidate model once per series (applying `@<tag>` variant
       resolution and `monotonic_constraints` sign guardrails) and evaluates `"baseline"` plus each
       named scenario in ``scenarios``.
    2. **Ensemble Propagation:** When ``cfg.ensemble.enabled`` is True and at least 2 base models
       are evaluated, propagates each scenario through ``combine_calculated`` and ``fit_learned``.
    3. **Hierarchy Reconciliation:** When ``reconcile=True`` and ``cfg.hierarchy.enabled`` is True,
       projects every scenario across the hierarchy summing matrix ``S`` via ``reconcile_forecasts``
       so additive coherence (`verify_coherence < 1e-6`) holds across all nodes.
    4. **Revenue & Gross-Margin Delta:** Computes revenue deltas (`price * yhat`) and—when
       ``unit_cost`` is supplied—gross-margin deltas (`(price - unit_cost) * yhat`).
    5. **Inventory Policy Shift:** When ``include_inventory_impact=True`` (or ``inventory_params``
       is supplied), computes baseline vs. scenario Reorder Points (`ROP`), Safety Stock (`SS`), and
       Recommended Order Quantities (`Q`).
    """
    from ..errors import ConfigError

    if isinstance(cfg, Mapping):
        cfg = RunConfig.model_validate(cfg)
    if data is None or not isinstance(data, pd.DataFrame) or data.empty:
        raise ConfigError("simulate_scenarios requires a non-empty DataFrame.")
    if not scenarios:
        raise ConfigError("simulate_scenarios requires at least one named scenario.")

    shock_cols = sorted({str(k) for shocks in scenarios.values() for k in shocks})
    known_covs = list(dict.fromkeys([*cfg.features.known_future_covariates, *shock_cols]))
    if price_col and price_col not in known_covs:
        known_covs.append(price_col)

    work_cfg = cfg
    if set(known_covs) != set(cfg.features.known_future_covariates):
        work_cfg = cfg.model_copy(
            update={"features": cfg.features.model_copy(update={"future_covariates": known_covs})}
        )

    d = work_cfg.data
    raw_panel = data.copy()
    if d.ts_id_col not in raw_panel.columns:
        raw_panel[d.ts_id_col] = "series_0"
    if d.target_col not in raw_panel.columns or d.date_col not in raw_panel.columns:
        raise ConfigError(
            f"simulate_scenarios data is missing required columns "
            f"{[c for c in (d.date_col, d.target_col) if c not in raw_panel.columns]}"
        )

    # Separate historical rows from any trailing future rows embedded in `data`
    y_num = pd.to_numeric(raw_panel[d.target_col], errors="coerce")
    if y_num.isna().any() and y_num.notna().any():
        embedded_fut = raw_panel[y_num.isna()].copy()
        panel = raw_panel[y_num.notna()].copy()
        if future_covariates_df is None or future_covariates_df.empty:
            future_covariates_df = embedded_fut
    else:
        panel = raw_panel

    raw_leaf_panel = panel
    raw_leaf_future = future_covariates_df

    eff_price_col = _infer_price_col(
        price_col,
        known_covs,
        scenarios,
        panel_cols=list(panel.columns),
    )
    if eff_price_col and eff_price_col not in known_covs:
        known_covs.append(eff_price_col)
        work_cfg = work_cfg.model_copy(
            update={
                "features": work_cfg.features.model_copy(update={"future_covariates": known_covs})
            }
        )

    candidate_models = list(models) if models is not None else list(work_cfg.models)
    requested_ensembles = [m for m in candidate_models if str(m).startswith("ensemble_")]
    base_candidates = [m for m in candidate_models if not str(m).startswith("ensemble_")]
    if not base_candidates:
        base_candidates = list(work_cfg.models)

    py_models: list[str] = []
    for m in base_candidates:
        try:
            m_cls = get_model(base_model_name(m))
            if m_cls.runtime == "python" and m_cls.is_available():
                py_models.append(m)
        except Exception as _exc:  # noqa: BLE001 - skip unknown or unavailable non-python models
            _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
            continue
    if not py_models:
        py_models = ["naive_seasonal"]

    all_covs = list(dict.fromkeys([*work_cfg.features.all_covariates, *known_covs]))
    for c in all_covs:
        if c not in panel.columns:
            panel[c] = 1.0 if c == eff_price_col else 0.0

    # Stage 3 preparation: if hierarchy is enabled and reconcile=True, build full hierarchy panel
    hier_spec = None
    if reconcile and work_cfg.hierarchy.enabled and work_cfg.hierarchy.levels:
        from ..reconciliation import TOTAL_NODE_ID, build_hierarchy

        req_h_cols = {col for lvl in work_cfg.hierarchy.levels for col in lvl}
        if req_h_cols.issubset(panel.columns):
            panel, hier_spec = build_hierarchy(panel, work_cfg)
            # Also aggregate future_covariates_df across hierarchy nodes if supplied for leaves only
            if (
                future_covariates_df is not None
                and not future_covariates_df.empty
                and d.ts_id_col in future_covariates_df.columns
            ):
                fut_ids = set(future_covariates_df[d.ts_id_col].astype(str).unique())
                if TOTAL_NODE_ID not in fut_ids:
                    f_dt_col = (
                        d.date_col
                        if d.date_col in future_covariates_df.columns
                        else ("ds" if "ds" in future_covariates_df.columns else None)
                    )
                    if f_dt_col is not None:
                        num_f_cols = [
                            c
                            for c in all_covs
                            if c in future_covariates_df.columns
                            and pd.api.types.is_numeric_dtype(future_covariates_df[c])
                        ]
                        if num_f_cols:
                            s_mat = hier_spec.summing_matrix
                            b_ids = list(hier_spec.bottom_ids)
                            agg_fut_parts: list[pd.DataFrame] = [future_covariates_df]
                            for idx_n, nid in enumerate(
                                hier_spec.node_ids[: hier_spec.n_aggregated]
                            ):
                                member_b = [
                                    b_ids[j] for j in range(len(b_ids)) if s_mat[idx_n, j] > 0.0
                                ]
                                sub_f = future_covariates_df[
                                    future_covariates_df[d.ts_id_col].astype(str).isin(member_b)
                                ]
                                if not sub_f.empty:
                                    agg_f = (
                                        sub_f.groupby(f_dt_col, as_index=False)[num_f_cols]
                                        .mean()
                                        .assign(**{d.ts_id_col: nid})
                                    )
                                    agg_fut_parts.append(agg_f)
                            future_covariates_df = pd.concat(agg_fut_parts, ignore_index=True)

    all_scenarios: dict[str, Mapping[str, Any]] = {"baseline": {}, **dict(scenarios)}
    target_qs = work_cfg.output.effective_quantiles
    fallback_arm = corrected_arm_for(work_cfg.backtest.decision_metric)
    horizon = d.horizon

    # Collect per-(scenario, ts_id, model_type, ds) raw predictions + prices + unit costs
    raw_scen_rows: list[dict[str, Any]] = []
    price_lookup: dict[tuple[str, str, pd.Timestamp], float] = {}
    cost_lookup: dict[tuple[str, int], float] = {}
    collected_oof: list[pd.DataFrame] = []

    s_clean_by_tid: dict[str, pd.DataFrame] = {}
    lam_by_tid: dict[str, float | None] = {}
    base_fut_by_tid: dict[str, pd.DataFrame] = {}
    static_map: dict[str, dict[str, Any]] = {}

    for raw_tid, s_group in panel.groupby(d.ts_id_col, sort=True):
        tid = str(raw_tid)
        s_clean = regularize_series_grid(s_group, work_cfg)
        raw_target = s_clean[d.target_col].astype(float)
        lam = fit_transform_lambda(raw_target, work_cfg.features.transform)
        base_fut = _build_baseline_future_frame(
            s_clean, work_cfg, known_covs, future_covariates_df, tid
        )
        s_clean_by_tid[tid] = s_clean
        lam_by_tid[tid] = lam
        base_fut_by_tid[tid] = base_fut
        try:
            sc = extract_static_covariates(s_clean, work_cfg)
            if sc:
                static_map[tid] = sc
        except Exception as exc:  # noqa: BLE001 - static covariates optional
            import logging

            logging.getLogger(__name__).debug(
                "Optional scenario static covariates skipped for %s: %s", tid, exc
            )

        hist_for_cost = s_clean
        fut_for_cost = base_fut
        if isinstance(unit_cost, str):
            if unit_cost not in hist_for_cost.columns and unit_cost in raw_leaf_panel.columns:
                raw_h_sub = raw_leaf_panel[
                    raw_leaf_panel[d.ts_id_col].astype(str) == tid
                ].sort_values(d.date_col)
                if not raw_h_sub.empty:
                    hist_for_cost = raw_h_sub
            if (
                unit_cost not in fut_for_cost.columns
                and raw_leaf_future is not None
                and not raw_leaf_future.empty
                and unit_cost in raw_leaf_future.columns
            ):
                raw_f_sub = (
                    raw_leaf_future[raw_leaf_future[d.ts_id_col].astype(str) == tid]
                    if d.ts_id_col in raw_leaf_future.columns
                    else raw_leaf_future
                )
                if not raw_f_sub.empty:
                    fut_for_cost = raw_f_sub

        uc_arr = _resolve_unit_cost_array(
            unit_cost,
            ts_id=tid,
            fut_df=fut_for_cost,
            hist_df=hist_for_cost,
            horizon=horizon,
        )
        if uc_arr is not None:
            for step_i, uc_v in enumerate(uc_arr, start=1):
                cost_lookup[(tid, step_i)] = float(uc_v)

        for scen_name, shocks in all_scenarios.items():
            fut_cov_df = apply_scenario_shocks(base_fut, shocks, date_col=d.date_col)
            if eff_price_col and eff_price_col in fut_cov_df.columns:
                p_vals = pd.to_numeric(fut_cov_df[eff_price_col], errors="coerce").to_numpy(
                    dtype=float
                )
                dt_vals = pd.to_datetime(fut_cov_df[d.date_col]).tolist()
                for dt_v, pv in zip(dt_vals, p_vals, strict=False):
                    price_lookup[(scen_name, tid, pd.Timestamp(dt_v))] = float(pv)
            elif unit_cost is not None:
                dt_vals = pd.to_datetime(fut_cov_df[d.date_col]).tolist()
                for dt_v in dt_vals:
                    price_lookup[(scen_name, tid, pd.Timestamp(dt_v))] = 1.0

    uids = sorted(s_clean_by_tid.keys())
    panel_py_models: list[str] = []
    local_py_models: list[str] = []
    model_mono_map: dict[str, dict[str, int]] = {}
    model_native_mono: dict[str, bool] = {}

    for mname in py_models:
        m_cls = get_model(base_model_name(mname))
        spec = resolve_model_variant(work_cfg, mname, model_cls=m_cls)
        model_mono_map[mname] = dict(spec.effective_cfg.features.monotonic_constraints)
        model_native_mono[mname] = bool(m_cls.supports_monotonic_constraints)
        if is_panel_model(mname, work_cfg) and (m_cls.supports_global or m_cls.supports_hybrid):
            panel_py_models.append(mname)
        else:
            local_py_models.append(mname)

    # Execute @global / @hybrid panel models once across all series via fit_panel / predict_panel
    for mname in tuple(panel_py_models):
        m_cls = get_model(base_model_name(mname))
        spec = resolve_model_variant(work_cfg, mname, model_cls=m_cls)
        model_cfg = spec.effective_cfg
        m_params: dict[str, Any] = dict(spec.clean_params)
        panel_ctx = ModelContext(
            freq=d.freq,
            horizon=model_cfg.max_horizon,
            transform=model_cfg.features.transform,
            past_covariates=tuple(model_cfg.features.past_covariates),
            monotonic_constraints=dict(model_cfg.features.monotonic_constraints),
        )
        try:
            full_series_map: dict[str, tuple[pd.Series, pd.DataFrame | None]] = {}
            for tid in uids:
                full_series_map[tid] = build_features(
                    s_clean_by_tid[tid],
                    model_cfg,
                    lam_by_tid[tid],
                    m_cls.lags_covariates_internally,
                )
            est = m_cls(m_params, panel_ctx)
            est.fit_panel(full_series_map, static_map=static_map if static_map else None)

            cal_by_tid: dict[str, Calibration | None] = dict.fromkeys(uids, None)
            arm_by_tid: dict[str, str] = {}
            for tid in uids:
                cell_oof: pd.DataFrame | None = None
                if (
                    oof_df is not None
                    and not oof_df.empty
                    and {"ts_id", "model_type"}.issubset(oof_df.columns)
                ):
                    sub_oof = oof_df[
                        (oof_df["ts_id"].astype(str) == tid) & (oof_df["model_type"] == mname)
                    ]
                    if not sub_oof.empty:
                        cell_oof = sub_oof.copy()
                        if "ds" not in cell_oof.columns and "forecast_date" in cell_oof.columns:
                            cell_oof["ds"] = pd.to_datetime(cell_oof["forecast_date"])
                        cal_by_tid[tid] = calibrate_from_oof(cell_oof, target_qs)
                        oof_tagged = cell_oof.copy()
                        oof_tagged["ts_id"] = tid
                        oof_tagged["model_type"] = mname
                        if "forecast_date" not in oof_tagged.columns and "ds" in oof_tagged.columns:
                            oof_tagged["forecast_date"] = pd.to_datetime(oof_tagged["ds"])
                        collected_oof.append(oof_tagged)
                arm_val, _ = resolve_arm(
                    model_cfg.output.point_forecast,
                    cell_oof,
                    model_cfg.backtest.decision_metric,
                    fallback_arm,
                )
                arm_by_tid[tid] = arm_val

            for scen_name, shocks in all_scenarios.items():
                scen_futr_map: dict[str, pd.DataFrame | None] = {}
                fut_cov_by_tid: dict[str, pd.DataFrame] = {}
                for tid in uids:
                    fut_cov_df = apply_scenario_shocks(
                        base_fut_by_tid[tid], shocks, date_col=d.date_col
                    )
                    fut_cov_by_tid[tid] = fut_cov_df
                    y_hist_t, X_hist_t = full_series_map[tid]
                    scen_futr_map[tid] = build_future_features(
                        y_hist_t,
                        X_hist_t,
                        model_cfg,
                        horizon=horizon,
                        future_covariates_df=fut_cov_df,
                    )
                preds_map = est.predict_panel(
                    horizon,
                    scen_futr_map,
                    quantiles=target_qs,
                    transform_lambdas=lam_by_tid,
                )
                for tid in uids:
                    raw_pred = preds_map[tid]
                    cal_pred, _ = apply_calibration(raw_pred, cal_by_tid[tid], arm_by_tid[tid])
                    cal_pred, _ = apply_quantile_and_cost_rules(cal_pred, model_cfg.output)
                    if has_output_constraints(model_cfg.output):
                        cal_pred = apply_output_constraints(
                            cal_pred, model_cfg.output, bounds_df=fut_cov_by_tid[tid]
                        )
                    yh = pd.to_numeric(cal_pred["yhat"], errors="coerce").to_numpy(dtype=float)
                    yl = pd.to_numeric(cal_pred["yhat_lower"], errors="coerce").to_numpy(
                        dtype=float
                    )
                    yu = pd.to_numeric(cal_pred["yhat_upper"], errors="coerce").to_numpy(
                        dtype=float
                    )
                    ds_vals = pd.to_datetime(cal_pred["ds"]).tolist()
                    for idx in range(len(cal_pred)):
                        raw_scen_rows.append(
                            {
                                "scenario": scen_name,
                                "ts_id": tid,
                                "model_type": mname,
                                "ds": pd.Timestamp(ds_vals[idx]),
                                "horizon_step": idx + 1,
                                "yhat": float(yh[idx]),
                                "yhat_lower": float(yl[idx]),
                                "yhat_upper": float(yu[idx]),
                            }
                        )
        except Exception as _exc:  # noqa: BLE001 - fall back to per-series execution if panel fit fails
            _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
            local_py_models.append(mname)

    for tid in uids:
        s_clean = s_clean_by_tid[tid]
        lam = lam_by_tid[tid]
        base_fut = base_fut_by_tid[tid]

        for mname in local_py_models:
            m_cls = get_model(base_model_name(mname))
            spec = resolve_model_variant(work_cfg, mname, model_cls=m_cls)
            model_cfg = spec.effective_cfg
            m_params = dict(spec.clean_params)
            ctx = ModelContext(
                freq=d.freq,
                horizon=model_cfg.max_horizon,
                transform=model_cfg.features.transform,
                transform_lambda=lam,
                monotonic_constraints=dict(model_cfg.features.monotonic_constraints),
            )
            y_hist, X_hist = build_features(
                s_clean, model_cfg, lam, m_cls.lags_covariates_internally
            )
            est = m_cls(m_params, ctx)
            est.fit(y_hist, X_hist)

            cal: Calibration | None = None
            cell_oof = None
            if (
                oof_df is not None
                and not oof_df.empty
                and {"ts_id", "model_type"}.issubset(oof_df.columns)
            ):
                sub_oof = oof_df[
                    (oof_df["ts_id"].astype(str) == tid) & (oof_df["model_type"] == mname)
                ]
                if not sub_oof.empty:
                    cell_oof = sub_oof.copy()
                    if "ds" not in cell_oof.columns and "forecast_date" in cell_oof.columns:
                        cell_oof["ds"] = pd.to_datetime(cell_oof["forecast_date"])
            if cell_oof is None and model_cfg.backtest.enabled:
                bt_cfg_for_cell = model_cfg
                needed_obs = (
                    model_cfg.backtest.min_train
                    + max(0, model_cfg.backtest.n_folds - 1) * model_cfg.backtest.step
                    + model_cfg.backtest.horizon
                )
                if len(s_clean) < needed_obs and len(s_clean) > model_cfg.backtest.horizon + 14:
                    adapted_min_train = max(
                        14,
                        len(s_clean)
                        - max(0, model_cfg.backtest.n_folds - 1) * model_cfg.backtest.step
                        - model_cfg.backtest.horizon,
                    )
                    bt_cfg_for_cell = model_cfg.model_copy(
                        update={
                            "backtest": model_cfg.backtest.model_copy(
                                update={"min_train": adapted_min_train}
                            )
                        }
                    )
                oof_raw, _, _ = backtest_cell(
                    s_clean,
                    partial(m_cls, m_params, ctx),
                    bt_cfg_for_cell,
                    lam,
                    None,
                    m_cls.lags_covariates_internally,
                )
                cell_oof = oof_raw if not oof_raw.empty else None
            if cell_oof is not None and not cell_oof.empty:
                cal = calibrate_from_oof(cell_oof, target_qs)
                oof_tagged = cell_oof.copy()
                oof_tagged["ts_id"] = tid
                oof_tagged["model_type"] = mname
                if "forecast_date" not in oof_tagged.columns and "ds" in oof_tagged.columns:
                    oof_tagged["forecast_date"] = pd.to_datetime(oof_tagged["ds"])
                collected_oof.append(oof_tagged)

            arm, _ = resolve_arm(
                model_cfg.output.point_forecast,
                cell_oof,
                model_cfg.backtest.decision_metric,
                fallback_arm,
            )

            for scen_name, shocks in all_scenarios.items():
                fut_cov_df = apply_scenario_shocks(base_fut, shocks, date_col=d.date_col)
                X_fut = build_future_features(
                    y_hist,
                    X_hist,
                    model_cfg,
                    horizon=horizon,
                    future_covariates_df=fut_cov_df,
                )
                raw_pred = est.predict(horizon, X_fut, quantiles=target_qs)
                cal_pred, _ = apply_calibration(raw_pred, cal, arm)
                cal_pred, _ = apply_quantile_and_cost_rules(cal_pred, model_cfg.output)
                if has_output_constraints(model_cfg.output):
                    cal_pred = apply_output_constraints(
                        cal_pred, model_cfg.output, bounds_df=fut_cov_df
                    )
                yh = pd.to_numeric(cal_pred["yhat"], errors="coerce").to_numpy(dtype=float)
                yl = pd.to_numeric(cal_pred["yhat_lower"], errors="coerce").to_numpy(dtype=float)
                yu = pd.to_numeric(cal_pred["yhat_upper"], errors="coerce").to_numpy(dtype=float)
                ds_vals = pd.to_datetime(cal_pred["ds"]).tolist()
                for idx in range(len(cal_pred)):
                    raw_scen_rows.append(
                        {
                            "scenario": scen_name,
                            "ts_id": tid,
                            "model_type": mname,
                            "ds": pd.Timestamp(ds_vals[idx]),
                            "horizon_step": idx + 1,
                            "yhat": float(yh[idx]),
                            "yhat_lower": float(yl[idx]),
                            "yhat_upper": float(yu[idx]),
                        }
                    )

    combined_oof_df = (
        pd.concat(collected_oof, ignore_index=True)
        if collected_oof
        else (oof_df.copy() if oof_df is not None else pd.DataFrame())
    )

    scen_pred_df = pd.DataFrame.from_records(raw_scen_rows)
    if scen_pred_df.empty:
        return scen_pred_df

    # Stage 2: Winning Ensemble Propagation
    run_ensembles = (
        work_cfg.ensemble.enabled
        and len(py_models) >= 2
        and (models is None or bool(requested_ensembles))
    ) or bool(requested_ensembles)
    if run_ensembles and len(py_models) >= 2:
        from ..ensembler import combine_calculated, fit_learned

        ens_cfg = work_cfg.model_copy(update={"models": list(py_models)})
        if requested_ensembles:
            req_strats = [m.removeprefix("ensemble_") for m in requested_ensembles]
            valid_strats = [s for s in req_strats if s in ens_cfg.ensemble.strategies] or req_strats
            ens_cfg = ens_cfg.model_copy(
                update={
                    "ensemble": ens_cfg.ensemble.model_copy(
                        update={"enabled": True, "strategies": valid_strats}
                    )
                }
            )

        learned_weights: dict[str, dict[str, float]] = {}
        if (
            any(s in LEARNED_STRATEGIES for s in ens_cfg.ensemble.strategies)
            and not combined_oof_df.empty
            and ens_cfg.backtest.enabled
        ):
            try:
                learned_weights, _, _ = fit_learned(combined_oof_df, ens_cfg)
            except Exception as _exc:  # noqa: BLE001 - fallback to calculated strategies if OOF incomplete
                _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
                learned_weights = {}

        ens_rows: list[dict[str, Any]] = []
        for scen_key, s_grp in scen_pred_df.groupby("scenario", sort=False):
            base_for_ens = s_grp.rename(columns={"ds": "forecast_date"})[
                ["ts_id", "model_type", "forecast_date", "yhat", "yhat_lower", "yhat_upper"]
            ].copy()
            calc_rows = combine_calculated(
                base_for_ens,
                ens_cfg,
                oof_df=combined_oof_df if not combined_oof_df.empty else None,
            )
            for strategy, wmap in learned_weights.items():
                calc_rows.extend(_apply_learned_ensemble_rows(base_for_ens, wmap, strategy))

            step_map = (
                s_grp.drop_duplicates(subset=["ts_id", "ds"])
                .set_index(["ts_id", "ds"])["horizon_step"]
                .to_dict()
            )
            for er in calc_rows:
                if requested_ensembles and er["model_type"] not in requested_ensembles:
                    continue
                dt_ts = pd.Timestamp(er["forecast_date"])
                h_step = int(step_map.get((str(er["ts_id"]), dt_ts), 1))
                ens_rows.append(
                    {
                        "scenario": str(scen_key),
                        "ts_id": str(er["ts_id"]),
                        "model_type": str(er["model_type"]),
                        "ds": dt_ts,
                        "horizon_step": h_step,
                        "yhat": float(er["yhat"]),
                        "yhat_lower": float(
                            er["yhat"] if er.get("yhat_lower") is None else er["yhat_lower"]
                        ),
                        "yhat_upper": float(
                            er["yhat"] if er.get("yhat_upper") is None else er["yhat_upper"]
                        ),
                    }
                )
        if ens_rows:
            scen_pred_df = pd.concat(
                [scen_pred_df, pd.DataFrame.from_records(ens_rows)], ignore_index=True
            )

    scen_pred_df = _clamp_monotonic_trajectories(
        scen_pred_df,
        scenarios,
        model_mono_map,
        model_native_mono,
    )

    # Stage 3: Hierarchy Reconciliation across every scenario and model
    if hier_spec is not None:
        from ..reconciliation import reconcile_forecasts

        primary_method = (
            work_cfg.hierarchy.reconciliation_methods[0]
            if work_cfg.hierarchy.reconciliation_methods
            else "mint_nonneg"
        )
        hist_for_rec = panel.rename(columns={d.ts_id_col: "ts_id", d.date_col: "ds"})
        rec_parts: list[pd.DataFrame] = []
        for scen_key, s_grp in scen_pred_df.groupby("scenario", sort=False):
            rec_s = reconcile_forecasts(
                s_grp,
                hier_spec,
                primary_method,
                history_df=hist_for_rec,
                oof_df=combined_oof_df if not combined_oof_df.empty else None,
                middle_level=work_cfg.hierarchy.middle_level,
                date_col="ds",
                ts_id_col="ts_id",
                target_col=d.target_col,
                stamp_method=False,
            )
            rec_s["scenario"] = str(scen_key)
            rec_parts.append(rec_s)
        if rec_parts:
            scen_pred_df = pd.concat(rec_parts, ignore_index=True)

    # Stage 4: Baseline comparison, Revenue, Implied Elasticity & Gross-Margin Delta
    base_slice = scen_pred_df[scen_pred_df["scenario"] == "baseline"]
    base_yhat_map = (
        base_slice.drop_duplicates(subset=["ts_id", "model_type", "ds"])
        .set_index(["ts_id", "model_type", "ds"])["yhat"]
        .to_dict()
    )

    has_price_or_cost = bool(price_lookup) or (unit_cost is not None)
    has_unit_cost = unit_cost is not None

    final_rows: list[dict[str, Any]] = []
    for r in scen_pred_df.to_dict(orient="records"):
        scen_s = str(r["scenario"])
        tid_s = str(r["ts_id"])
        mtype_s = str(r["model_type"])
        dt_ts = pd.Timestamp(r["ds"])
        h_step = int(r["horizon_step"])
        s_yh = float(r["yhat"])
        b_yh = float(base_yhat_map.get((tid_s, mtype_s, dt_ts), s_yh))
        d_yh = s_yh - b_yh
        d_pct = (d_yh / abs(b_yh)) if abs(b_yh) > 1e-12 else 0.0

        rec: dict[str, Any] = {
            "scenario": scen_s,
            "ts_id": tid_s,
            "model_type": mtype_s,
            "ds": dt_ts,
            "horizon_step": h_step,
            "yhat": s_yh,
            "yhat_lower": float(r["yhat_lower"]),
            "yhat_upper": float(r["yhat_upper"]),
            "baseline_yhat": b_yh,
            "delta_yhat": d_yh,
            "delta_pct": d_pct,
        }
        if has_price_or_cost:
            bp = float(price_lookup.get(("baseline", tid_s, dt_ts), 1.0))
            sp = float(price_lookup.get((scen_s, tid_s, dt_ts), bp))
            brev = bp * b_yh
            srev = sp * s_yh
            rev_delta = srev - brev
            rev_pct = (rev_delta / abs(brev)) if abs(brev) > 1e-12 else 0.0
            p_pct = ((sp - bp) / abs(bp)) if abs(bp) > 1e-12 else 0.0
            elasticity = (d_pct / p_pct) if abs(p_pct) > 1e-9 else float("nan")
            rec.update(
                {
                    "baseline_price": bp,
                    "price": sp,
                    "baseline_revenue": brev,
                    "scenario_revenue": srev,
                    "revenue_delta": rev_delta,
                    "revenue_delta_pct": rev_pct,
                    "implied_elasticity": elasticity,
                }
            )
            if has_unit_cost:
                uc = float(cost_lookup.get((tid_s, h_step), 0.0))
                bgm = (bp - uc) * b_yh
                sgm = (sp - uc) * s_yh
                gm_delta = sgm - bgm
                gm_pct = (gm_delta / abs(bgm)) if abs(bgm) > 1e-12 else 0.0
                rec.update(
                    {
                        "unit_cost": uc,
                        "baseline_gross_margin": bgm,
                        "scenario_gross_margin": sgm,
                        "gross_margin_delta": gm_delta,
                        "gross_margin_delta_pct": gm_pct,
                    }
                )
        final_rows.append(rec)

    if hier_spec is not None and has_price_or_cost and hier_spec.n_aggregated > 0:
        b_ids = list(hier_spec.bottom_ids)
        agg_ids = list(hier_spec.node_ids[: hier_spec.n_aggregated])
        s_agg = np.asarray(hier_spec.summing_matrix[: hier_spec.n_aggregated, :], dtype=float)

        rows_by_slice: dict[tuple[str, str, pd.Timestamp], dict[str, dict[str, Any]]] = {}
        for rec in final_rows:
            key = (str(rec["scenario"]), str(rec["model_type"]), pd.Timestamp(rec["ds"]))
            rows_by_slice.setdefault(key, {})[str(rec["ts_id"])] = rec

        for tid_map in rows_by_slice.values():
            if not all(bid in tid_map for bid in b_ids):
                continue
            leaf_brev = np.array(
                [float(tid_map[bid]["baseline_revenue"]) for bid in b_ids], dtype=float
            )
            leaf_srev = np.array(
                [float(tid_map[bid]["scenario_revenue"]) for bid in b_ids], dtype=float
            )
            agg_brev = s_agg @ leaf_brev
            agg_srev = s_agg @ leaf_srev

            if has_unit_cost:
                leaf_bgm = np.array(
                    [float(tid_map[bid]["baseline_gross_margin"]) for bid in b_ids], dtype=float
                )
                leaf_sgm = np.array(
                    [float(tid_map[bid]["scenario_gross_margin"]) for bid in b_ids], dtype=float
                )
                agg_bgm = s_agg @ leaf_bgm
                agg_sgm = s_agg @ leaf_sgm
            else:
                agg_bgm = np.zeros(len(agg_ids), dtype=float)
                agg_sgm = np.zeros(len(agg_ids), dtype=float)

            for idx_a, aid in enumerate(agg_ids):
                if aid not in tid_map:
                    continue
                arec = tid_map[aid]
                b_yh_a = float(arec["baseline_yhat"])
                s_yh_a = float(arec["yhat"])
                d_pct_a = float(arec["delta_pct"])
                brev_a = float(agg_brev[idx_a])
                srev_a = float(agg_srev[idx_a])
                rev_delta_a = srev_a - brev_a
                rev_pct_a = (rev_delta_a / abs(brev_a)) if abs(brev_a) > 1e-12 else 0.0
                bp_a = (brev_a / b_yh_a) if abs(b_yh_a) > 1e-12 else float(arec["baseline_price"])
                sp_a = (srev_a / s_yh_a) if abs(s_yh_a) > 1e-12 else float(arec["price"])
                p_pct_a = ((sp_a - bp_a) / abs(bp_a)) if abs(bp_a) > 1e-12 else 0.0
                elast_a = (d_pct_a / p_pct_a) if abs(p_pct_a) > 1e-9 else float("nan")
                arec.update(
                    {
                        "baseline_price": bp_a,
                        "price": sp_a,
                        "baseline_revenue": brev_a,
                        "scenario_revenue": srev_a,
                        "revenue_delta": rev_delta_a,
                        "revenue_delta_pct": rev_pct_a,
                        "implied_elasticity": elast_a,
                    }
                )
                if has_unit_cost:
                    bgm_a = float(agg_bgm[idx_a])
                    sgm_a = float(agg_sgm[idx_a])
                    gm_delta_a = sgm_a - bgm_a
                    gm_pct_a = (gm_delta_a / abs(bgm_a)) if abs(bgm_a) > 1e-12 else 0.0
                    uc_a = (
                        ((srev_a - sgm_a) / s_yh_a)
                        if abs(s_yh_a) > 1e-12
                        else (
                            ((brev_a - bgm_a) / b_yh_a)
                            if abs(b_yh_a) > 1e-12
                            else float(arec["unit_cost"])
                        )
                    )
                    arec.update(
                        {
                            "unit_cost": uc_a,
                            "baseline_gross_margin": bgm_a,
                            "scenario_gross_margin": sgm_a,
                            "gross_margin_delta": gm_delta_a,
                            "gross_margin_delta_pct": gm_pct_a,
                        }
                    )

    out_df = pd.DataFrame.from_records(final_rows)

    # Stage 5: Operational Inventory Policy Shift
    if (include_inventory_impact or inventory_params is not None) and not out_df.empty:
        from ..diagnostics import compute_inventory_policy

        inv_kw: dict[str, Any] = {
            "lead_time": float(lead_time),
            "lead_time_std": float(lead_time_std),
            "service_level": service_level,
        }
        if inventory_params:
            inv_kw.update(dict(inventory_params))

        inv_by_scen: dict[tuple[str, str, str], dict[str, float]] = {}
        for scen_key, s_grp in out_df.groupby("scenario", sort=False):
            pol_df = compute_inventory_policy(
                s_grp,
                oof_df=combined_oof_df if not combined_oof_df.empty else None,
                **inv_kw,
            )
            for pr in pol_df.to_dict(orient="records"):
                inv_by_scen[(str(scen_key), str(pr["ts_id"]), str(pr["model_type"]))] = {
                    "rop": float(pr["reorder_point"]),
                    "ss": float(pr["safety_stock"]),
                    "q": float(pr["recommended_order_qty"]),
                }

        b_rop_col: list[float] = []
        s_rop_col: list[float] = []
        d_rop_col: list[float] = []
        b_ss_col: list[float] = []
        s_ss_col: list[float] = []
        d_ss_col: list[float] = []
        b_q_col: list[float] = []
        s_q_col: list[float] = []
        d_q_col: list[float] = []

        for r in out_df.to_dict(orient="records"):
            scen_key = str(r["scenario"])
            ti = str(r["ts_id"])
            mt = str(r["model_type"])
            base_inv = inv_by_scen.get(("baseline", ti, mt), {"rop": 0.0, "ss": 0.0, "q": 0.0})
            scen_inv = inv_by_scen.get((scen_key, ti, mt), base_inv)
            b_rop, s_rop = base_inv["rop"], scen_inv["rop"]
            b_ss, s_ss = base_inv["ss"], scen_inv["ss"]
            b_q, s_q = base_inv["q"], scen_inv["q"]
            b_rop_col.append(b_rop)
            s_rop_col.append(s_rop)
            d_rop_col.append(s_rop - b_rop)
            b_ss_col.append(b_ss)
            s_ss_col.append(s_ss)
            d_ss_col.append(s_ss - b_ss)
            b_q_col.append(b_q)
            s_q_col.append(s_q)
            d_q_col.append(s_q - b_q)

        out_df["baseline_reorder_point"] = b_rop_col
        out_df["scenario_reorder_point"] = s_rop_col
        out_df["delta_reorder_point"] = d_rop_col
        out_df["reorder_point_delta"] = d_rop_col
        out_df["baseline_safety_stock"] = b_ss_col
        out_df["scenario_safety_stock"] = s_ss_col
        out_df["delta_safety_stock"] = d_ss_col
        out_df["safety_stock_delta"] = d_ss_col
        out_df["baseline_order_qty"] = b_q_col
        out_df["scenario_order_qty"] = s_q_col
        out_df["delta_order_qty"] = d_q_col
        out_df["recommended_order_qty_delta"] = d_q_col

    return out_df
