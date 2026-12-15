"""Target frame extraction and RFC 8259 JSON scalar sanitization for HTML reports."""

from __future__ import annotations

import json
import logging
import math
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@runtime_checkable
class ReportableTarget(Protocol):
    """Typed protocol for workbench objects exposing report frames."""

    def leaderboard_df(self) -> pd.DataFrame: ...


def _clean_json_val(val: Any) -> Any:
    """Convert numpy/pandas scalars and NaNs into JSON-safe Python primitives."""
    if val is None:
        return None
    if isinstance(val, dict):
        return {str(k): _clean_json_val(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_clean_json_val(item) for item in val]
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return round(f, 6) if math.isfinite(f) else None
    if isinstance(val, (pd.Timestamp, np.datetime64)) or type(val).__name__ in (
        "NaTType",
        "NAType",
    ):
        if pd.isna(val):
            return None
        return str(pd.Timestamp(val).strftime("%Y-%m-%d %H:%M:%S")).removesuffix(" 00:00:00")
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError) as exc:
        logger.debug("Non-scalar value in _clean_json_val: %s", exc)
    return str(val)


def _df_to_records(df: pd.DataFrame | None, max_rows: int = 200) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    sub = df.head(max_rows)
    out: list[dict[str, Any]] = []
    for row in sub.to_dict(orient="records"):
        out.append({str(k): _clean_json_val(v) for k, v in row.items()})
    return out


def _build_explorer_series_map(
    predictions_df: pd.DataFrame | None,
    history_df: pd.DataFrame | None,
    *,
    max_series: int = 25,
    max_history_points: int = 90,
) -> dict[str, Any]:
    """Assemble a compact JSON dictionary of historical + forecast trajectories for the explorer."""
    if predictions_df is None or predictions_df.empty:
        return {"series": {}, "ts_ids": [], "models": []}

    pred = predictions_df.copy()
    if "segment" in pred.columns and (pred["segment"] == "forecast").any():
        pred = pred[pred["segment"] == "forecast"].copy()
    p_date = "forecast_date" if "forecast_date" in pred.columns else "ds"
    p_yhat = "yhat" if "yhat" in pred.columns else "forecast"
    p_lo = (
        "yhat_lower"
        if "yhat_lower" in pred.columns
        else ("lower_bound" if "lower_bound" in pred.columns else None)
    )
    p_hi = (
        "yhat_upper"
        if "yhat_upper" in pred.columns
        else ("upper_bound" if "upper_bound" in pred.columns else None)
    )
    if "ts_id" not in pred.columns:
        pred["ts_id"] = "series_0"
    if "model_type" not in pred.columns:
        pred["model_type"] = "model"

    ts_ids = list(dict.fromkeys(pred["ts_id"].astype(str)))[:max_series]
    models = list(dict.fromkeys(pred["model_type"].astype(str)))

    hist_map: dict[str, list[dict[str, Any]]] = {}
    if history_df is not None and not history_df.empty:
        h_df = history_df.copy()
        h_ts = "ts_id" if "ts_id" in h_df.columns else None
        h_date = "ds" if "ds" in h_df.columns else ("date" if "date" in h_df.columns else None)
        h_y = "y" if "y" in h_df.columns else ("y_true" if "y_true" in h_df.columns else None)
        ts_id_set = frozenset(ts_ids)
        if h_date and h_y:
            if h_ts is None:
                h_df["ts_id"] = ts_ids[0] if ts_ids else "series_0"
                h_ts = "ts_id"
            for tid, grp in h_df.groupby(h_ts, sort=False):
                tid_s = str(tid)
                if tid_s not in ts_id_set:
                    continue
                tail = grp.sort_values(h_date).tail(max_history_points)
                hist_map[tid_s] = [
                    {
                        "ds": _clean_json_val(r[h_date]),
                        "y": _clean_json_val(r[h_y]),
                    }
                    for r in tail.to_dict(orient="records")
                ]

    series_payload: dict[str, Any] = {}
    pred_sub = pred[pred["ts_id"].astype(str).isin(ts_ids)]
    for (tid_p, mtype_p), grp in pred_sub.groupby(["ts_id", "model_type"], sort=False):
        tid_s, m_s = str(tid_p), str(mtype_p)
        ordered = grp.sort_values(p_date)
        f_rows: list[dict[str, Any]] = []
        for r in ordered.to_dict(orient="records"):
            q_val = r.get("quantiles")
            if isinstance(q_val, str) and q_val.startswith("{"):
                try:
                    q_parsed = json.loads(q_val)
                except Exception as _exc:  # noqa: BLE001 - malformed JSON falls back to empty dict
                    logger.debug("Handled fallback exception in %s: %s", __name__, _exc)
                    q_parsed = {}
            elif isinstance(q_val, dict):
                q_parsed = {str(k): _clean_json_val(v) for k, v in q_val.items()}
            else:
                q_parsed = {}
            f_rows.append(
                {
                    "ds": _clean_json_val(r.get(p_date)),
                    "yhat": _clean_json_val(r.get(p_yhat)),
                    "lower": _clean_json_val(r.get(p_lo)) if p_lo else None,
                    "upper": _clean_json_val(r.get(p_hi)) if p_hi else None,
                    "quantiles": q_parsed,
                }
            )
        series_payload.setdefault(tid_s, {"history": hist_map.get(tid_s, []), "models": {}})[
            "models"
        ][m_s] = f_rows

    return {"series": series_payload, "ts_ids": ts_ids, "models": models}


def _try_optional_method(target: Any, method_name: str, out: dict[str, Any], key: str) -> None:
    """Invoke an optional zero-arg DataFrame method on ``target``, logging failures."""
    fn = getattr(target, method_name, None)
    if callable(fn):
        try:
            out[key] = fn()
        except Exception as exc:  # noqa: BLE001 - optional workbench enrichment
            logger.debug("Optional report frame %s() skipped: %s", method_name, exc)


def _extract_target_frames(
    target: Any,
    *,
    run_id: str,
    metric: str | None,
) -> dict[str, Any]:
    """Extract standard report frames from a BakeOff, PlaygroundRun, Forecaster, or dict."""
    eff_run_id = run_id
    eff_metric = metric or "wape"
    out: dict[str, Any] = {}
    if target is None:
        return {"run_id": eff_run_id, "metric": eff_metric}

    # 0. Pre-built payload dict (already contains "kpis" and "explorer")
    if isinstance(target, dict) and "kpis" in target and "explorer" in target:
        return {"_prebuilt_payload": target}

    # 1. BakeOff duck-typing
    if hasattr(target, "leaderboard") and hasattr(target, "predictions") and hasattr(target, "oof"):
        out["leaderboard_df"] = target.leaderboard
        out["predictions_df"] = target.predictions
        out["oof_df"] = target.oof
        panel_df = getattr(target, "panel_df", None)
        out["history_df"] = panel_df if panel_df is not None else getattr(target, "series", None)
        if hasattr(target, "inventory_policy_df"):
            out["inventory_policy_df"] = target.inventory_policy_df()
        _try_optional_method(target, "similarity_df", out, "similarity_df")
        _try_optional_method(target, "similarity_clusters_df", out, "similarity_clusters_df")
        _try_optional_method(target, "emerging_trends_df", out, "emerging_trends_df")
        if hasattr(target, "config"):
            eff_run_id = getattr(target.config, "run_name", eff_run_id)
            if metric is None:
                eff_metric = target.config.backtest.decision_metric
    # 2. PlaygroundRun duck-typing
    elif hasattr(target, "result") and hasattr(target, "series"):
        res = target.result
        eff_run_id = getattr(res, "run_id", eff_run_id)
        out["predictions_df"] = res.predictions.assign(ts_id=res.ts_id, model_type=res.model_type)
        if res.oof is not None and not res.oof.empty:
            out["oof_df"] = res.oof.assign(ts_id=res.ts_id, model_type=res.model_type)
        panel_df = getattr(target, "panel_df", None)
        out["history_df"] = panel_df if panel_df is not None else target.series
        if hasattr(target, "inventory_policy_df"):
            out["inventory_policy_df"] = target.inventory_policy_df()
        _try_optional_method(target, "similarity_df", out, "similarity_df")
        _try_optional_method(target, "similarity_clusters_df", out, "similarity_clusters_df")
        _try_optional_method(target, "emerging_trends_df", out, "emerging_trends_df")
    # 3. AutoForecastSession duck-typing
    elif hasattr(target, "leaderboard_df") and isinstance(
        getattr(target, "leaderboard_df", None), pd.DataFrame
    ):
        eff_run_id = getattr(target, "run_id", eff_run_id)
        out["leaderboard_df"] = target.leaderboard_df
        out["oof_df"] = getattr(target, "oof_df", None)
        out["predictions_df"] = getattr(target, "predictions_df", None)
        out["history_df"] = getattr(target, "data_df", None)
        out["fva_df"] = getattr(target, "fva_df", None)
        out["horizon_decay_df"] = getattr(target, "horizon_decay_df", None)
        out["bias_df"] = getattr(target, "bias_df", None)
        if hasattr(target, "autofocus_ledger_df") and callable(target.autofocus_ledger_df):
            out["autofocus_ledger_df"] = target.autofocus_ledger_df()
        if getattr(target, "blueprint", None) is not None:
            out["blueprint_rationale_df"] = target.blueprint.rationale_df
    # 4. Forecaster duck-typing
    elif hasattr(target, "leaderboard_df") and hasattr(target, "fva_df"):
        eff_run_id = getattr(target, "run_id", eff_run_id)

        def _try_df(fn: Any, *args: Any, **kwargs: Any) -> pd.DataFrame | None:
            try:
                res_df = fn(*args, **kwargs)
                return res_df if isinstance(res_df, pd.DataFrame) else None
            except Exception as _exc:  # noqa: BLE001 - offline report fallback when registry env vars unset
                logger.debug("Handled fallback exception in %s: %s", __name__, _exc)
                return None

        out["leaderboard_df"] = _try_df(target.leaderboard_df, eff_run_id)
        out["fva_df"] = _try_df(target.fva_df, eff_run_id, metric=metric)
        out["horizon_decay_df"] = _try_df(target.horizon_decay_df, eff_run_id, metric=metric)
        out["bias_df"] = _try_df(target.bias_report_df, eff_run_id)
        out["predictions_df"] = _try_df(target.predictions_df, eff_run_id)
        if hasattr(target, "oof_df"):
            out["oof_df"] = _try_df(target.oof_df, eff_run_id)
        if hasattr(target, "exceptions_df"):
            out["exceptions_df"] = _try_df(target.exceptions_df, eff_run_id)
        if hasattr(target, "inventory_policy_df"):
            out["inventory_policy_df"] = _try_df(target.inventory_policy_df, eff_run_id)
        if hasattr(target, "aci_df"):
            out["aci_df"] = _try_df(target.aci_df)
        if hasattr(target, "tail_risk_df"):
            out["tail_risk_df"] = _try_df(target.tail_risk_df)
        if hasattr(target, "cold_start_transfer_df"):
            out["cold_start_df"] = _try_df(target.cold_start_transfer_df)
        if hasattr(target, "similarity_df"):
            out["similarity_df"] = _try_df(target.similarity_df)
        if hasattr(target, "similarity_clusters_df"):
            out["similarity_clusters_df"] = _try_df(target.similarity_clusters_df)
        if hasattr(target, "emerging_trends_df"):
            out["emerging_trends_df"] = _try_df(target.emerging_trends_df)
        if hasattr(target, "autofocus_ledger_df"):
            out["autofocus_ledger_df"] = _try_df(target.autofocus_ledger_df)
        if getattr(target, "blueprint", None) is not None:
            out["blueprint_rationale_df"] = target.blueprint.rationale_df
        if getattr(target, "_data", None) is not None:
            out["history_df"] = getattr(target, "_data", None)
    # 5. Mapping of DataFrames
    elif isinstance(target, dict):
        eff_run_id = str(target.get("run_id", eff_run_id))
        for k in (
            "leaderboard_df",
            "oof_df",
            "predictions_df",
            "history_df",
            "fva_df",
            "horizon_decay_df",
            "bias_df",
            "exceptions_df",
            "inventory_policy_df",
            "autofocus_ledger_df",
            "blueprint_rationale_df",
            "promo_elasticity_df",
            "scenarios_df",
            "goal_seek_df",
            "aci_df",
            "tail_risk_df",
            "cold_start_df",
            "inventory_opt_df",
            "scenario_opt_df",
            "similarity_df",
            "similarity_clusters_df",
            "substitutes_df",
            "emerging_trends_df",
        ):
            if target.get(k) is not None:
                out[k] = target.get(k)

    out["run_id"] = eff_run_id
    out["metric"] = eff_metric
    return out


clean_json_val = _clean_json_val
df_to_records = _df_to_records
build_explorer_series_map = _build_explorer_series_map
extract_target_frames = _extract_target_frames
