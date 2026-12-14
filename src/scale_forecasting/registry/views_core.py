"""Core operational and leaderboard analytical BigQuery SQL view bodies."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

CORE_VIEW_BODIES: Mapping[str, str] = MappingProxyType(
    {
        "v_run_summary": """\
CREATE OR REPLACE VIEW `{d}.v_run_summary` AS
WITH header AS (
  SELECT *
  FROM `{d}.run_registry`
  QUALIFY ROW_NUMBER() OVER (PARTITION BY run_id ORDER BY created_at DESC NULLS LAST) = 1
),
current_jobs AS (
  SELECT run_id, family, created_at, started_at, ended_at
  FROM `{d}.run_jobs`
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY run_id, family ORDER BY attempt DESC, created_at DESC
  ) = 1
),
launch_jobs AS (
  SELECT
    j.run_id,
    j.started_at,
    j.ended_at,
    TIMESTAMP_DIFF(j.ended_at, j.started_at, MILLISECOND) / 1000 AS job_seconds
  FROM current_jobs AS j
  JOIN header AS h USING (run_id)
  WHERE j.created_at >= TIMESTAMP_SUB(h.created_at, INTERVAL 60 SECOND)
    AND NOT ENDS_WITH(j.family, '{repair_suffix}')
),
ledger AS (
  SELECT
    run_id,
    COUNT(*) AS n_jobs,
    MAX(job_seconds) AS longest_job_seconds,
    SUM(job_seconds) AS jobs_seconds,
    IF(
      COUNTIF(ended_at IS NULL) = 0,
      TIMESTAMP_DIFF(MAX(ended_at), MIN(started_at), MILLISECOND) / 1000,
      NULL
    ) AS jobs_span_seconds
  FROM launch_jobs
  GROUP BY run_id
)
SELECT
  h.run_id,
  h.created_at,
  h.status,
  h.python_runtime,
  h.n_series,
  h.n_models,
  h.backtest_on,
  h.runtime_seconds,
  l.n_jobs,
  l.longest_job_seconds,
  l.jobs_seconds,
  l.jobs_span_seconds,
  l.jobs_span_seconds - l.longest_job_seconds AS overhead_seconds,
  SAFE_DIVIDE(l.jobs_span_seconds - l.longest_job_seconds, l.jobs_span_seconds)
    AS overhead_fraction,
  CAST(JSON_VALUE(h.job_telemetry, '$.executor_instances') AS INT64) AS executor_instances,
  CAST(JSON_VALUE(h.job_telemetry, '$.executor_cores') AS INT64) AS executor_cores,
  CAST(JSON_VALUE(h.job_telemetry, '$.max_executors') AS INT64) AS max_executors,
  JSON_VALUE(h.job_telemetry, '$.executor_memory') AS executor_memory,
  JSON_VALUE(h.job_telemetry, '$.executor_memory_overhead') AS executor_memory_overhead,
  CAST(JSON_VALUE(h.job_telemetry, '$.dcu_milli_seconds') AS INT64) AS dcu_milli_seconds,
  JSON_VALUE(h.job_telemetry, '$.runtime_version') AS runtime_version,
  JSON_QUERY(h.job_telemetry, '$.sizing') AS sizing,
  JSON_QUERY(h.job_telemetry, '$.capacity') AS capacity
FROM header AS h
LEFT JOIN ledger AS l USING (run_id)""",
        "v_run_jobs": """\
CREATE OR REPLACE VIEW `{d}.v_run_jobs` AS
SELECT
  run_id,
  family,
  job_id,
  attempt,
  runtime,
  spark_mode,
  hardware,
  gpu_type,
  system_job_id,
  status,
  created_at,
  started_at,
  ended_at,
  runtime_seconds,
  CAST(JSON_VALUE(job_telemetry, '$.platform.provision_s') AS FLOAT64) AS provision_seconds,
  CAST(JSON_VALUE(job_telemetry, '$.platform.execute_s') AS FLOAT64) AS execute_seconds,
  failure_reason,
  JSON_VALUE(job_telemetry, '$.device_use.verdict') AS device_verdict,
  JSON_QUERY(job_telemetry, '$.device_use') AS device_use,
  JSON_QUERY(job_telemetry, '$.probe_handle') AS probe_handle,
  JSON_QUERY(job_telemetry, '$.capacity') AS capacity
FROM `{d}.run_jobs`
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY run_id, family ORDER BY attempt DESC, created_at DESC
) = 1""",
        "v_model_leaderboard": """\
CREATE OR REPLACE VIEW `{d}.v_model_leaderboard` AS
WITH deduped AS (
  SELECT *
  FROM `{d}.forecast_metadata`
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY run_id, ts_id, model_type, fold_id, ensemble_id
    ORDER BY created_at DESC NULLS LAST
  ) = 1
),
full_fit AS (
  SELECT *
  FROM deduped
  WHERE fold_id IS NULL
),
agg AS (
  SELECT
    run_id,
    model_type,
    ensemble_id,
    ANY_VALUE(
      IF(
        fit_diagnostics IS NOT NULL AND TO_JSON_STRING(fit_diagnostics) != '{}',
        fit_diagnostics,
        NULL
      )
    ) AS sample_diag,
    COUNTIF(JSON_VALUE(fit_diagnostics, '$.borrowed_from_run_id') IS NOT NULL) AS n_borrowed,
    ANY_VALUE(compute_engine) AS compute_engine,
    COUNT(*) AS n_cells,
    COUNTIF(model_artifact IS NULL) AS n_no_artifact,
    SAFE_DIVIDE(COUNTIF(model_artifact IS NULL), COUNT(*)) AS no_artifact_rate,
    APPROX_QUANTILES(fit_seconds, 2)[OFFSET(1)] AS median_fit_seconds,
    AVG(wape) AS mean_wape,
    AVG(mae) AS mean_mae,
    AVG(staleness_gap) AS mean_staleness_gap,
    STRING_AGG(DISTINCT backtest_refit ORDER BY backtest_refit) AS refit_modes
  FROM full_fit
  GROUP BY run_id, model_type, ensemble_id
)
SELECT
  run_id,
  model_type,
  ensemble_id,
  COALESCE(
    JSON_VALUE(sample_diag, '$.base_model'),
    SPLIT(model_type, '@')[SAFE_OFFSET(0)]
  ) AS base_model,
  JSON_VALUE(sample_diag, '$.scope_capability') AS scope_capability,
  JSON_VALUE(sample_diag, '$.training_mode') AS training_mode,
  JSON_VALUE(sample_diag, '$.cov_profile') AS cov_profile,
  CAST(JSON_VALUE(sample_diag, '$.is_univariate') AS BOOL) AS is_univariate,
  ARRAY_TO_STRING(JSON_VALUE_ARRAY(sample_diag, '$.covariates_used'), ',')
    AS covariates_used,
  JSON_VALUE(sample_diag, '$.model_spec_hash') AS model_spec_hash,
  JSON_VALUE(sample_diag, '$.borrowed_from_run_id') AS borrowed_from_run_id,
  n_borrowed,
  compute_engine,
  n_cells,
  n_no_artifact,
  no_artifact_rate,
  median_fit_seconds,
  mean_wape,
  mean_mae,
  mean_staleness_gap,
  refit_modes
FROM agg""",
        "v_backtest_coverage": """\
CREATE OR REPLACE VIEW `{d}.v_backtest_coverage` AS
WITH deduped AS (
  SELECT *
  FROM `{d}.forecast_metadata`
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY run_id, ts_id, model_type, fold_id, ensemble_id
    ORDER BY created_at DESC NULLS LAST
  ) = 1
)
SELECT
  run_id,
  model_type,
  ensemble_id,
  backtest_status,
  n_folds_achieved,
  backtest_refit,
  COUNT(*) AS n_series,
  AVG(staleness_gap) AS mean_staleness_gap,
  SAFE_DIVIDE(
    COUNT(*),
    SUM(COUNT(*)) OVER (PARTITION BY run_id, model_type, ensemble_id)
  ) AS series_share
FROM deduped
WHERE fold_id IS NULL
GROUP BY run_id, model_type, ensemble_id, backtest_status, n_folds_achieved, backtest_refit""",
        "v_model_leaderboard_comparable": """\
CREATE OR REPLACE VIEW `{d}.v_model_leaderboard_comparable` AS
WITH deduped AS (
  SELECT *
  FROM `{d}.backtest_oof`
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY run_id, ts_id, model_type, fold_id, forecast_date, ensemble_id
    ORDER BY created_at DESC NULLS LAST
  ) = 1
),
holdout AS (
  SELECT *
  FROM deduped
  WHERE y_true IS NOT NULL AND yhat IS NOT NULL
  QUALIFY fold_id = MAX(fold_id) OVER (PARTITION BY run_id)
),
refit AS (
  WITH meta_deduped AS (
    SELECT run_id, ts_id, model_type, fold_id, ensemble_id, backtest_refit
    FROM `{d}.forecast_metadata`
    WHERE fold_id IS NULL
    QUALIFY ROW_NUMBER() OVER (
      PARTITION BY run_id, ts_id, model_type, fold_id, ensemble_id
      ORDER BY created_at DESC NULLS LAST
    ) = 1
  )
  SELECT
    run_id,
    model_type,
    ensemble_id,
    STRING_AGG(DISTINCT backtest_refit ORDER BY backtest_refit) AS refit_modes
  FROM meta_deduped
  GROUP BY run_id, model_type, ensemble_id
)
SELECT
  h.run_id,
  h.model_type,
  h.ensemble_id,
  ANY_VALUE(h.fold_id) AS holdout_fold_id,
  COUNT(DISTINCT h.ts_id) AS n_series,
  COUNT(*) AS n_points,
  SAFE_DIVIDE(SUM(ABS(h.y_true - h.yhat)), SUM(ABS(h.y_true))) AS pooled_wape,
  AVG(ABS(h.y_true - h.yhat)) AS pooled_mae,
  MIN(h.forecast_date) AS first_forecast_date,
  MAX(h.forecast_date) AS last_forecast_date,
  ANY_VALUE(r.refit_modes) AS refit_modes
FROM holdout AS h
LEFT JOIN refit AS r
  ON h.run_id = r.run_id
  AND h.model_type = r.model_type
  AND COALESCE(h.ensemble_id, '') = COALESCE(r.ensemble_id, '')
WHERE h.y_true IS NOT NULL AND h.yhat IS NOT NULL
GROUP BY h.run_id, h.model_type, h.ensemble_id""",
    }
)
