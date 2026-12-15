"""Empirical calibration of duration priors from registry DataFrames or BigQuery."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..models import base_model_name

if TYPE_CHECKING:
    from ..settings import Settings

from .duration_pricing import DurationCalibration
from .duration_priors import (
    DEFAULT_MODE_BY_RUNTIME as _DEFAULT_MODE_BY_RUNTIME,
)
from .duration_priors import (
    EMPIRICAL_MODEL_FIT_PRIORS,
    EMPIRICAL_PROVISIONING_PRIORS,
)

_PROVISIONING_PRIOR_STRENGTH: float = 10.0
_MODEL_FIT_PRIOR_STRENGTH: float = 20.0


def _shrink_pair_toward_prior(
    emp_pair: tuple[float, float],
    prior_pair: tuple[float, float] | None,
    n_obs: int,
    prior_strength: float,
) -> tuple[float, float]:
    """Smooth Empirical-Bayes shrinkage blending empirical percentiles with shipped priors."""
    if prior_pair is None or n_obs <= 0:
        return emp_pair
    weight = float(n_obs) / (float(n_obs) + float(prior_strength))
    p50 = weight * emp_pair[0] + (1.0 - weight) * prior_pair[0]
    p90 = weight * emp_pair[1] + (1.0 - weight) * prior_pair[1]
    return (p50, max(p50, p90))


def calibrate_duration_from_frames(
    jobs_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    *,
    source_dataset: str = "custom_registry",
    project_id: str | None = None,
) -> DurationCalibration:
    """Fit empirical provisioning and per-model fit priors from registry DataFrames (pure).

    Starts from the shipped :data:`EMPIRICAL_PROVISIONING_PRIORS` and
    :data:`EMPIRICAL_MODEL_FIT_PRIORS` and updates any `(runtime, mode, hardware)` or `base_model`
    with completed observations in ``jobs_df`` / ``metadata_df``.
    """
    eff_source = f"{project_id}.{source_dataset}" if project_id else source_dataset
    prov: dict[tuple[str, str, str], tuple[float, float]] = dict(EMPIRICAL_PROVISIONING_PRIORS)
    models = dict(EMPIRICAL_MODEL_FIT_PRIORS)

    n_runs = 0
    if not jobs_df.empty and "runtime" in jobs_df.columns:
        n_runs = int(jobs_df["run_id"].nunique()) if "run_id" in jobs_df.columns else len(jobs_df)
        completed = (
            jobs_df[jobs_df["status"].isin(["COMPLETED", "SUCCEEDED"])]
            if "status" in jobs_df.columns
            else jobs_df
        )
        rt_col = completed["runtime"].fillna("spark").astype(str)
        hw_col = (
            completed["hardware"].fillna("cpu").astype(str)
            if "hardware" in completed.columns
            else pd.Series("cpu", index=completed.index, dtype=str)
        )
        mode_raw = (
            completed["mode"].tolist() if "mode" in completed.columns else [None] * len(completed)
        )
        spark_raw = (
            completed["spark_mode"].tolist()
            if "spark_mode" in completed.columns
            else [None] * len(completed)
        )
        resolved_modes: list[str] = []
        for rt_val, m_raw, sm_raw in zip(rt_col.tolist(), mode_raw, spark_raw, strict=True):
            m_str = str(m_raw).strip() if pd.notna(m_raw) and str(m_raw).strip() else ""
            if not m_str and pd.notna(sm_raw) and str(sm_raw).strip():
                m_str = str(sm_raw).strip()
            resolved_modes.append(m_str or _DEFAULT_MODE_BY_RUNTIME.get(rt_val, "job"))
        mode_col = pd.Series(resolved_modes, index=completed.index, dtype=str)

        for (rt, mode_val, hw), grp in completed.groupby([rt_col, mode_col, hw_col]):
            if "provision_seconds" in grp.columns:
                vals = pd.to_numeric(grp["provision_seconds"], errors="coerce").dropna()
                vals = vals[np.isfinite(vals) & (vals > 0)]
            else:
                vals = pd.Series(dtype=float)
            if vals.empty and "runtime_seconds" in grp.columns:
                rt_vals = pd.to_numeric(grp["runtime_seconds"], errors="coerce").dropna()
                vals = rt_vals[np.isfinite(rt_vals) & (rt_vals > 0)] * 0.25
            if len(vals) >= 1:
                emp_pair = (
                    float(np.percentile(vals, 50)),
                    float(np.percentile(vals, 90)),
                )
                prov_key = (str(rt), str(mode_val), str(hw))
                prov[prov_key] = _shrink_pair_toward_prior(
                    emp_pair,
                    prov.get(prov_key),
                    len(vals),
                    _PROVISIONING_PRIOR_STRENGTH,
                )

    n_cells = 0
    if (
        not metadata_df.empty
        and "model_type" in metadata_df.columns
        and "fit_seconds" in metadata_df.columns
    ):
        valid = metadata_df.copy()
        valid["fit_seconds"] = pd.to_numeric(valid["fit_seconds"], errors="coerce")
        valid = valid[np.isfinite(valid["fit_seconds"]) & (valid["fit_seconds"] > 0)]
        n_cells = len(valid)
        if not valid.empty:
            valid["base_model"] = valid["model_type"].astype(str).map(base_model_name)
            for bname, grp in valid.groupby("base_model"):
                if str(bname).startswith("ensemble_") or len(grp) < 1:
                    continue
                fit_vals = grp["fit_seconds"].to_numpy(dtype=np.float64)
                divisors = np.full(len(fit_vals), np.nan, dtype=np.float64)
                if "n_fits" in grp.columns:
                    n_fits_arr = pd.to_numeric(grp["n_fits"], errors="coerce").to_numpy(
                        dtype=np.float64
                    )
                    divisors = np.where(
                        np.isfinite(n_fits_arr) & (n_fits_arr >= 1.0), n_fits_arr, divisors
                    )
                for fold_col in ("n_folds_achieved", "n_folds"):
                    if fold_col in grp.columns:
                        f_arr = pd.to_numeric(grp[fold_col], errors="coerce").to_numpy(
                            dtype=np.float64
                        )
                        fold_fits = f_arr + 1.0
                        divisors = np.where(
                            np.isfinite(divisors),
                            divisors,
                            np.where(
                                np.isfinite(fold_fits) & (fold_fits >= 1.0), fold_fits, np.nan
                            ),
                        )
                divisors = np.where(np.isfinite(divisors) & (divisors >= 1.0), divisors, 1.0)
                unit_vals = fit_vals / divisors
                emp_p50 = max(0.005, float(np.percentile(unit_vals, 50)))
                emp_p90 = max(0.010, float(np.percentile(unit_vals, 90)))
                bname_str = str(bname)
                shrunk_p50, shrunk_p90 = _shrink_pair_toward_prior(
                    (emp_p50, emp_p90),
                    models.get(bname_str),
                    len(unit_vals),
                    _MODEL_FIT_PRIOR_STRENGTH,
                )
                models[bname_str] = (max(0.005, shrunk_p50), max(0.010, shrunk_p90))

    return DurationCalibration(
        provisioning_priors=prov,
        model_fit_priors=models,
        n_runs_analyzed=n_runs,
        n_cells_analyzed=n_cells,
        source_dataset=eff_source,
    )


def calibrate_duration_from_registry(
    *,
    settings: Settings | None = None,
    limit_runs: int = 500,
) -> DurationCalibration:
    """Query ``v_run_jobs`` and ``forecast_metadata`` in BigQuery to calibrate duration priors."""
    from google.cloud import bigquery

    from ..errors import RegistryError, require_extra
    from ..registry.tables import bigquery_client
    from ..settings import Settings

    require_extra("gcp", purpose="Calibrating duration model from BigQuery registry")
    if limit_runs <= 0:
        raise ValueError(f"limit_runs must be positive, got {limit_runs}")
    eff_settings = settings or Settings.resolve()
    client = bigquery_client(eff_settings.project_id, location=eff_settings.region)
    ds_ref = eff_settings.registry_dataset_ref

    jobs_sql = f"""
    SELECT
      run_id,
      runtime,
      IFNULL(hardware, 'cpu') AS hardware,
      spark_mode,
      status,
      provision_seconds,
      runtime_seconds
    FROM `{ds_ref}.v_run_jobs`
    WHERE status IN ('COMPLETED', 'SUCCEEDED')
    ORDER BY created_at DESC
    LIMIT @job_limit
    """
    meta_sql = f"""
    SELECT
      model_type,
      fit_seconds,
      n_fits
    FROM `{ds_ref}.forecast_metadata`
    WHERE fit_seconds IS NOT NULL AND fit_seconds > 0 AND fold_id IS NULL AND ensemble_id IS NULL
    ORDER BY created_at DESC
    LIMIT 100000
    """
    jobs_cfg = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("job_limit", "INT64", int(limit_runs) * 5)]
    )
    try:
        jobs_df = client.query(jobs_sql, job_config=jobs_cfg).to_dataframe()
        meta_df = client.query(meta_sql).to_dataframe()
    except Exception as exc:  # re-raised with registry context
        raise RegistryError(f"calibrate_duration_from_registry failed on {ds_ref}: {exc}") from exc
    return calibrate_duration_from_frames(
        jobs_df,
        meta_df,
        source_dataset=ds_ref,
    )
