"""Multi-run OOF/prediction extraction, alignment, and compatibility verification."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..errors import ConfigError, get_logger
from ..settings import Settings
from .ratchet_metrics import series_wape as _series_wape

_log = get_logger(__name__)


def _normalize_ts_col(series: pd.Series) -> pd.Series:
    """Normalize a date/timestamp column to tz-naive ``datetime64[ns]``."""
    dt = pd.to_datetime(series, errors="coerce", utc=True)
    return dt.dt.tz_localize(None)


def _extract_run_artifacts(
    run_obj: Any,
    *,
    idx: int = 0,
    project_id: str | None = None,
    dataset_id: str = "scale_forecasting",
    region: str = "us-central1",
) -> dict[str, Any]:
    """Hydrate ``(run_id, oof_df, predictions_df, forecaster)`` from a run object, dict, or ID."""
    from ..registry.reads import read_oof, read_predictions
    from ..settings import Settings

    eff_ds = dataset_id or os.environ.get("SF_DATASET_ID") or "scale_forecasting"
    eff_reg = region or os.environ.get("SF_REGION") or "us-central1"

    def _resolve_default_settings(*, require_project: bool) -> Settings:
        eff_proj: str | None = (
            project_id or os.environ.get("SF_PROJECT_ID") or os.environ.get("GOOGLE_CLOUD_PROJECT")
        )
        if not eff_proj:
            try:
                import google.auth

                _, adc_project = google.auth.default()
                if isinstance(adc_project, str) and adc_project.strip():
                    eff_proj = adc_project.strip()
            except Exception as _exc:  # noqa: BLE001 - ADC may be unavailable or gcp extra uninstalled
                _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
                eff_proj = None
        if not eff_proj:
            if require_project:
                raise ConfigError(
                    f"Cannot load BigQuery run_id {run_obj!r} without a GCP project ID. "
                    "Set SF_PROJECT_ID or pass project_id=... explicitly."
                )
            eff_proj = "your-gcp-project-id"
        env_proj = os.environ.get("SF_PROJECT_ID")
        same_proj = bool(env_proj and eff_proj == env_proj)
        return Settings(
            project_id=eff_proj,
            connection=(
                (os.environ.get("SF_CONNECTION") if same_proj else None)
                or f"{eff_proj}.{eff_reg}.biglake"
            ),
            warehouse_uri=(
                (os.environ.get("SF_WAREHOUSE_URI") if same_proj else None)
                or f"gs://{eff_proj}/warehouse"
            ),
            dataset_id=eff_ds,
            region=eff_reg,
        )

    if isinstance(run_obj, str):
        default_settings = _resolve_default_settings(require_project=True)
        rid = run_obj.strip()
        f_obj: Any = None
        try:
            from ..config_schema import RunConfig
            from ..registry.reads import read_run_config

            raw_cfg = read_run_config(rid, settings=default_settings)
            if raw_cfg is not None:
                f_obj = {"run_id": rid, "config": RunConfig.model_validate(raw_cfg)}
        except Exception as exc:  # noqa: BLE001 - header may be absent when reading raw OOF/predictions
            _log.debug("Could not load RunConfig header for %s: %r", rid, exc)
            f_obj = None
        oof_rows = read_oof(rid, limit=None, settings=default_settings)
        pred_rows = read_predictions(rid, limit=None, settings=default_settings)
        oof_raw = pd.DataFrame(oof_rows) if oof_rows else pd.DataFrame()
        pred_raw = pd.DataFrame(pred_rows) if pred_rows else pd.DataFrame()
        return _standardize_extracted_frames(rid, oof_raw, pred_raw, f_obj, idx=idx)

    if isinstance(run_obj, Mapping):
        rid = str(run_obj.get("run_id") or f"run_{idx + 1}")
        oof_raw = (
            run_obj["oof_df"].copy()
            if isinstance(run_obj.get("oof_df"), pd.DataFrame)
            else pd.DataFrame(run_obj.get("oof_df") or [])
        )
        pred_source = (
            run_obj.get("raw_predictions_df")
            if run_obj.get("raw_predictions_df") is not None
            else run_obj.get("predictions_df")
        )
        pred_raw = (
            pred_source.copy()
            if isinstance(pred_source, pd.DataFrame)
            else pd.DataFrame(pred_source or [])
        )
        return _standardize_extracted_frames(
            rid, oof_raw, pred_raw, run_obj.get("forecaster"), idx=idx
        )

    rid = str(getattr(run_obj, "run_id", None) or f"run_{idx + 1}")
    session = getattr(run_obj, "_auto_session", None) or getattr(run_obj, "auto_session", None)
    if (
        session is not None
        and isinstance(getattr(session, "oof_df", None), pd.DataFrame)
        and not session.oof_df.empty
    ):
        oof_raw = session.oof_df.copy()
        pred_raw = (
            session.raw_predictions_df.copy()
            if isinstance(getattr(session, "raw_predictions_df", None), pd.DataFrame)
            else pd.DataFrame()
        )
        return _standardize_extracted_frames(rid, oof_raw, pred_raw, run_obj, idx=idx)

    oof_attr = getattr(run_obj, "_oof_df", None)
    if oof_attr is None:
        oof_attr = getattr(run_obj, "oof_df", None)
    oof_raw = pd.DataFrame()
    if isinstance(oof_attr, pd.DataFrame):
        oof_raw = oof_attr.copy()
    elif callable(oof_attr):
        res_oof = oof_attr()
        if isinstance(res_oof, pd.DataFrame):
            oof_raw = res_oof.copy()

    pred_attr = getattr(run_obj, "_predictions_df", None)
    if pred_attr is None:
        pred_attr = getattr(run_obj, "_raw_predictions_df", None)
    if pred_attr is None:
        pred_attr = getattr(run_obj, "raw_predictions_df", None)
    pred_raw = pd.DataFrame()
    if isinstance(pred_attr, pd.DataFrame):
        pred_raw = pred_attr.copy()
    elif callable(pred_attr):
        res_p = pred_attr()
        if isinstance(res_p, pd.DataFrame):
            pred_raw = res_p.copy()

    if pred_raw.empty and hasattr(run_obj, "predictions_df"):
        p_attr = run_obj.predictions_df
        if isinstance(p_attr, pd.DataFrame):
            pred_raw = p_attr.copy()
        elif (
            callable(p_attr)
            and getattr(run_obj, "_settings", None) is None
            and not hasattr(run_obj, "_config")
        ):
            # Custom test mock with callable .predictions_df()
            res_p = p_attr()
            if isinstance(res_p, pd.DataFrame):
                pred_raw = res_p.copy()

    run_settings = getattr(run_obj, "_settings", None)
    if oof_raw.empty:
        if run_settings is None:
            run_settings = _resolve_default_settings(require_project=False)
        oof_rows = read_oof(rid, limit=50000, settings=run_settings)
        oof_raw = pd.DataFrame(oof_rows) if oof_rows else pd.DataFrame()
    if pred_raw.empty and (
        hasattr(run_obj, "_config") or getattr(run_obj, "_oof_df", None) is None
    ):
        try:
            if run_settings is None:
                run_settings = _resolve_default_settings(require_project=False)
            pred_rows = read_predictions(rid, limit=50000, settings=run_settings)
            pred_raw = pd.DataFrame(pred_rows) if pred_rows else pd.DataFrame()
        except Exception as _exc:  # noqa: BLE001 - offline mock without BigQuery registry
            _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
            pred_raw = pd.DataFrame()

    return _standardize_extracted_frames(rid, oof_raw, pred_raw, run_obj, idx=idx)


def _standardize_extracted_frames(
    run_id: str,
    oof_raw: pd.DataFrame,
    pred_raw: pd.DataFrame,
    forecaster_obj: Any,
    *,
    idx: int = 0,
) -> dict[str, Any]:
    """Normalize OOF and forward prediction frames into canonical columns."""
    oof = oof_raw.copy()
    preds = pred_raw.copy()

    if oof.empty and not preds.empty and "segment" in preds.columns:
        oof = preds[preds["segment"] == "oof"].copy()
    if not preds.empty and "segment" in preds.columns:
        preds = preds[preds["segment"] == "forecast"].copy()

    if oof.empty:
        raise ConfigError(
            f"verify_oof_pool_compatibility failed: run '{run_id}' has no "
            "out-of-fold (oof_df) rows."
        )

    if "ds" not in oof.columns and "forecast_date" in oof.columns:
        oof["ds"] = oof["forecast_date"]
    required_oof = {"ts_id", "model_type", "ds", "y_true", "yhat"}
    missing_oof = required_oof - set(oof.columns)
    if missing_oof:
        raise ConfigError(
            f"verify_oof_pool_compatibility failed: run '{run_id}' oof_df is missing "
            f"required columns {sorted(missing_oof)}."
        )

    oof["ts_id"] = oof["ts_id"].astype(str)
    oof["model_type"] = oof["model_type"].astype(str)
    oof["ds"] = _normalize_ts_col(oof["ds"])
    oof["y_true"] = pd.to_numeric(oof["y_true"], errors="coerce").astype(float)
    oof["yhat"] = pd.to_numeric(oof["yhat"], errors="coerce").astype(float)
    oof = (
        oof.dropna(subset=["ds", "y_true", "yhat"])
        .sort_values(["ts_id", "model_type", "ds"])
        .reset_index(drop=True)
    )

    if not preds.empty:
        if "forecast_date" not in preds.columns and "ds" in preds.columns:
            preds["forecast_date"] = preds["ds"]
        if {"ts_id", "model_type", "forecast_date", "yhat"}.issubset(set(preds.columns)):
            preds["ts_id"] = preds["ts_id"].astype(str)
            preds["model_type"] = preds["model_type"].astype(str)
            preds["forecast_date"] = _normalize_ts_col(preds["forecast_date"])
            preds["yhat"] = pd.to_numeric(preds["yhat"], errors="coerce").astype(float)
            if "yhat_lower" in preds.columns:
                preds["yhat_lower"] = pd.to_numeric(preds["yhat_lower"], errors="coerce").astype(
                    float
                )
            if "yhat_upper" in preds.columns:
                preds["yhat_upper"] = pd.to_numeric(preds["yhat_upper"], errors="coerce").astype(
                    float
                )
            preds = (
                preds.dropna(subset=["forecast_date", "yhat"])
                .sort_values(["ts_id", "model_type", "forecast_date"])
                .reset_index(drop=True)
            )
        else:
            preds = pd.DataFrame()

    short_id = run_id.rsplit("-", 1)[-1][:8] if "-" in run_id else run_id[:8]
    if not short_id:
        short_id = f"run{idx + 1}"

    return {
        "run_id": run_id,
        "short_id": short_id,
        "oof_df": oof,
        "predictions_df": preds,
        "forecaster": forecaster_obj,
    }


def verify_oof_pool_compatibility(
    runs: Sequence[Any],
    *,
    project_id: str | None = None,
    dataset_id: str = "scale_forecasting",
    region: str = "us-central1",
    horizon: int | None = None,
) -> dict[str, Any]:
    """Verify OOF & horizon alignment across ``runs``, disambiguate colliding models, and split.

    Verifies how borrowing interacts with ``backtest``, ``hpo``, and ``ensemble``:
    - Requires non-empty overlapping ``(ts_id, ds)`` out-of-fold rows across all runs (and
      overlapping ``(ts_id, forecast_date)`` horizon grids when forward predictions are present),
      raising :class:`~scale_forecasting.errors.ConfigError` when disjoint.
    - When multiple runs contain the same ``model_type``, compares their aligned OOF ``yhat``
      trajectories: identical trajectories (same ``model_spec_hash``) are deduplicated, whereas
      distinct trajectories (different HPO winner, ``model_params``, or ensemble pool) are
      disambiguated as ``<model_type>@<run_short_id>``.
    - Splits the pooled ``oof_df`` temporally per series into ``inner_oof_df`` (for candidate
      synthesis and Gates 1 & 2) and ``lockdown_oof_df`` (withheld for Gate 3).
    """
    if not runs:
        raise ConfigError("verify_oof_pool_compatibility requires at least one run.")

    extracted = [
        _extract_run_artifacts(
            r,
            idx=i,
            project_id=project_id,
            dataset_id=dataset_id,
            region=region,
        )
        for i, r in enumerate(runs)
    ]

    # Ensure unique short_ids when multiple runs are pooled
    seen_shorts: set[str] = set()
    for i, item in enumerate(extracted):
        s_id = str(item["short_id"])
        if s_id in seen_shorts:
            s_id = f"{s_id}_{i + 1}"
            item["short_id"] = s_id
        seen_shorts.add(s_id)

    # 1. Verify overlapping (ts_id, ds) OOF keys across all runs
    series_sets = [set(item["oof_df"]["ts_id"].unique()) for item in extracted]
    common_series = sorted(set.intersection(*series_sets)) if series_sets else []
    if not common_series:
        raise ConfigError(
            "verify_oof_pool_compatibility failed: pooled runs share zero overlapping ts_id series."
        )

    oof_key_sets = [
        set(zip(item["oof_df"]["ts_id"], item["oof_df"]["ds"], strict=False)) for item in extracted
    ]
    common_oof_keys = set.intersection(*oof_key_sets) if oof_key_sets else set()
    if not common_oof_keys:
        raise ConfigError(
            "verify_oof_pool_compatibility failed: pooled runs share zero overlapping "
            "(ts_id, ds) out-of-fold timestamps."
        )

    # 2. Verify overlapping (ts_id, forecast_date) forward prediction keys when present
    non_empty_preds = [
        item["predictions_df"] for item in extracted if not item["predictions_df"].empty
    ]
    common_pred_keys: set[tuple[Any, Any]] | None = None
    if len(non_empty_preds) >= 2:
        pred_key_sets = [
            set(zip(p["ts_id"], p["forecast_date"], strict=False)) for p in non_empty_preds
        ]
        common_pred_keys = set.intersection(*pred_key_sets)
        if not common_pred_keys:
            raise ConfigError(
                "verify_oof_pool_compatibility failed: pooled runs share zero overlapping "
                "(ts_id, forecast_date) forward forecast horizon rows."
            )

    # 3. Filter each run to the common grid and disambiguate vs. deduplicate models across runs
    model_run_counts: dict[str, int] = {}
    for item in extracted:
        for m in item["oof_df"]["model_type"].unique():
            model_run_counts[str(m)] = model_run_counts.get(str(m), 0) + 1

    accepted_oof_by_model: dict[str, np.ndarray] = {}
    accepted_short_by_model: dict[str, str] = {}
    first_occurrence_frames: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    deduplicated_models: list[str] = []
    disambiguated_models: list[str] = []

    pooled_oof_parts: list[pd.DataFrame] = []
    pooled_pred_parts: list[pd.DataFrame] = []

    for item in extracted:
        s_id = str(item["short_id"])
        oof_i = item["oof_df"].copy()
        oof_keys = list(zip(oof_i["ts_id"], oof_i["ds"], strict=False))
        oof_i = oof_i[[k in common_oof_keys for k in oof_keys]].copy()

        pred_i = item["predictions_df"].copy()
        if not pred_i.empty and common_pred_keys is not None:
            p_keys = list(zip(pred_i["ts_id"], pred_i["forecast_date"], strict=False))
            pred_i = pred_i[[k in common_pred_keys for k in p_keys]].copy()

        for m_name, grp_m in oof_i.groupby("model_type", sort=False):
            m_str = str(m_name)
            grp_sorted = grp_m.sort_values(["ts_id", "ds"]).reset_index(drop=True)
            yhat_vec = grp_sorted["yhat"].to_numpy(dtype=float)
            pred_m = (
                pred_i[pred_i["model_type"] == m_str].copy() if not pred_i.empty else pd.DataFrame()
            )

            if model_run_counts.get(m_str, 1) == 1:
                pooled_oof_parts.append(grp_sorted)
                if not pred_m.empty:
                    pooled_pred_parts.append(pred_m)
                continue

            if m_str not in accepted_oof_by_model:
                accepted_oof_by_model[m_str] = yhat_vec
                accepted_short_by_model[m_str] = s_id
                first_occurrence_frames[m_str] = (grp_sorted, pred_m)
                pooled_oof_parts.append(grp_sorted)
                if not pred_m.empty:
                    pooled_pred_parts.append(pred_m)
                continue

            prev_vec = accepted_oof_by_model[m_str]
            if len(prev_vec) == len(yhat_vec) and np.allclose(
                prev_vec, yhat_vec, atol=1e-6, equal_nan=True
            ):
                if m_str not in deduplicated_models:
                    deduplicated_models.append(m_str)
                continue

            # Disambiguate both the first occurrence (if not yet renamed) and this occurrence
            prev_short = accepted_short_by_model[m_str]
            first_oof, first_pred = first_occurrence_frames[m_str]
            first_new_name = f"{m_str}@{prev_short}"
            first_oof["model_type"] = first_new_name
            if not first_pred.empty:
                first_pred["model_type"] = first_new_name
            if first_new_name not in disambiguated_models:
                disambiguated_models.append(first_new_name)

            curr_new_name = f"{m_str}@{s_id}"
            grp_sorted = grp_sorted.copy()
            grp_sorted["model_type"] = curr_new_name
            pooled_oof_parts.append(grp_sorted)
            if not pred_m.empty:
                pred_m = pred_m.copy()
                pred_m["model_type"] = curr_new_name
                pooled_pred_parts.append(pred_m)
            if curr_new_name not in disambiguated_models:
                disambiguated_models.append(curr_new_name)

    pooled_oof_df = pd.concat(pooled_oof_parts, ignore_index=True)
    pooled_predictions_df = (
        pd.concat(pooled_pred_parts, ignore_index=True) if pooled_pred_parts else pd.DataFrame()
    )

    # 4. Split pooled_oof_df temporally per series into Inner Evolution OOF & Lockdown OOF
    inner_parts: list[pd.DataFrame] = []
    lock_parts: list[pd.DataFrame] = []
    inner_ts_count = 0
    lock_ts_count = 0

    for tid, grp_s in pooled_oof_df.groupby("ts_id", sort=True):
        unique_ds = sorted(grp_s["ds"].unique())
        n_ds = len(unique_ds)
        if n_ds >= 3:
            default_lock = max(1, n_ds // 3)
            n_lock = min(
                default_lock,
                int(horizon) if horizon is not None else default_lock,
                n_ds - 2,
            )
            n_lock = max(1, n_lock)
            in_dates = set(unique_ds[:-n_lock])
            lk_dates = set(unique_ds[-n_lock:])
        elif n_ds == 2:
            in_dates = {unique_ds[0]}
            lk_dates = {unique_ds[1]}
        else:
            raise ConfigError(
                f"verify_oof_pool_compatibility requires >= 2 distinct OOF timestamps per series "
                f"to split inner CV and Held-Out Lockdown cleanly (series {tid!r} has {n_ds})."
            )

        inner_ts_count = max(inner_ts_count, len(in_dates))
        lock_ts_count = max(lock_ts_count, len(lk_dates))
        inner_parts.append(grp_s[grp_s["ds"].isin(in_dates)])
        lock_parts.append(grp_s[grp_s["ds"].isin(lk_dates)])

    inner_oof_df = pd.concat(inner_parts, ignore_index=True)
    lockdown_oof_df = pd.concat(lock_parts, ignore_index=True)

    # 5. Evaluate every model and built-in ensemble_* row to identify reigning_champion_model
    models_pooled = sorted(pooled_oof_df["model_type"].astype(str).unique())
    model_inner_scores: dict[str, float] = {}
    for m_name, grp_m in inner_oof_df.groupby("model_type", sort=False):
        s_losses = [
            _series_wape(
                grp_s["y_true"].to_numpy(dtype=float),
                grp_s["yhat"].to_numpy(dtype=float),
            )
            for _, grp_s in grp_m.groupby("ts_id", sort=True)
        ]
        if s_losses:
            model_inner_scores[str(m_name)] = float(np.mean(s_losses))

    reigning_champ = (
        min(model_inner_scores, key=lambda k: model_inner_scores[k])
        if model_inner_scores
        else (models_pooled[0] if models_pooled else "ensemble_mean")
    )

    source_run_ids = [str(item["run_id"]) for item in extracted]
    pool_diagnostics: dict[str, Any] = {
        "mode": "post_run_pool",
        "source_run_ids": source_run_ids,
        "models_pooled": models_pooled,
        "deduplicated_models": sorted(deduplicated_models),
        "disambiguated_models": sorted(disambiguated_models),
        "reigning_champion_model": reigning_champ,
        "reigning_champion_inner_score": round(
            float(model_inner_scores.get(reigning_champ, float("nan"))), 6
        ),
        "common_series_count": len(common_series),
        "inner_oof_timestamps": inner_ts_count,
        "lockdown_oof_timestamps": lock_ts_count,
        "borrow_interactions": {
            "backtest": "requires identical (ts_id, ds) evaluation timestamps across pooled runs",
            "hpo": (
                "models with identical OOF trajectories are deduplicated; "
                "models with distinct HPO/config fits are disambiguated as <model>@<run_short_id>"
            ),
            "ensemble": "never borrowed passively; re-synthesized across all pooled models",
        },
    }

    return {
        "source_run_ids": source_run_ids,
        "pooled_oof_df": pooled_oof_df,
        "inner_oof_df": inner_oof_df,
        "lockdown_oof_df": lockdown_oof_df,
        "pooled_predictions_df": pooled_predictions_df,
        "reigning_champion_model": reigning_champ,
        "model_inner_scores": model_inner_scores,
        "pool_diagnostics": pool_diagnostics,
        "primary_forecaster": extracted[0].get("forecaster"),
    }


extract_run_artifacts = _extract_run_artifacts
