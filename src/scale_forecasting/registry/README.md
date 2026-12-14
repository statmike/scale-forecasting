# BigQuery Run Registry (`src/scale_forecasting/registry/`)

This subpackage owns the **data and metadata layer** of `scale-forecasting`: the five native BigQuery registry tables, the four source panel tables (`source_series_iceberg`, `source_series_native`, `source_series_covariates_iceberg`, and `source_series_covariates_native`), the eleven self-documenting analytical SQL views, the high-throughput Storage Write API writer, the deterministic `run_id` hash calculator, and the eight-verb operator maintenance surface (`Registry` / `python -m scale_forecasting.registry.ops`).

```mermaid
erDiagram
    run_registry ||--o{ run_jobs : "1 run plans N family jobs"
    run_registry ||--o{ forecast_metadata : "1 row per (series_id, model)"
    run_registry ||--o{ forecast_predictions : "horizon steps per (series_id, model)"
    run_registry ||--o{ backtest_oof : "OOF steps per (series_id, model, fold)"

    run_registry {
        STRING run_id PK
        STRING status "STAGED | RUNNING | COMPLETED | PARTIAL | FAILED | CANCELLED"
        JSON raw_config "Verbatim RunConfig"
        JSON run_telemetry "Timing, snapshot_epoch_ms, sizing"
        TIMESTAMP started_at
        TIMESTAMP finished_at
    }
    run_jobs {
        STRING run_id FK
        STRING job_id PK
        STRING family "statistical | ml | deep_learning | automl | native | ensemble"
        STRING runtime "spark | ray | vertex | gce | gke | vertex_automl | bigquery"
        STRING hardware "cpu | gpu"
        STRING status "EMITTED | RUNNING | COMPLETED | PARTIAL | FAILED | CANCELLED"
        JSON job_telemetry "Platform handle, cluster, cell tallies"
    }
    forecast_metadata {
        STRING run_id FK
        STRING series_id PK
        STRING model PK
        STRING status "ok | error"
        FLOAT64 wape "Plus all 20 other panel metrics"
        JSON best_params "Fitted/tuned parameters & calibration"
        JSON fit_diagnostics "Two-tier feature_attributions & diagnostics"
        STRING model_artifact "GCS object_ref / Stage-1 tuning artifact URI"
    }
    forecast_predictions {
        STRING run_id FK
        STRING series_id PK
        STRING model PK
        DATE ds PK
        FLOAT64 yhat
        FLOAT64 yhat_lower
        FLOAT64 yhat_upper
        JSON explanations "Per-horizon-step baseline & feature attributions"
    }
    backtest_oof {
        STRING run_id FK
        STRING series_id PK
        STRING model PK
        INT64 fold PK
        DATE ds PK
        FLOAT64 y_true
        FLOAT64 yhat
    }
```

---

## Modules in This Subpackage

### 1. Schema, Views & Identity
- **[`metadata.py`](./metadata.py):** Canonical registry of table, view, and column `OPTIONS(description='...')` metadata across all 4 source tables, 5 registry tables, and 11 analytical SQL views, exposing `column_description`, `object_description`, `metric_description`, `sql_escape_description`, and `sync_existing_descriptions` for zero-downtime upgrade backfill.
- **[`ddl.py`](./ddl.py):** Pure SQL DDL generator for the four source tables (`source_series_iceberg`, `source_series_native`, `source_series_covariates_iceberg`, `source_series_covariates_native`) and five registry tables (`run_registry`, `run_jobs`, `forecast_metadata`, `forecast_predictions`, `backtest_oof`) with inline `OPTIONS(description=...)`, plus idempotent `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` migrations derived from `METRIC_NAMES` and `explanations JSON`.
- **[`views.py`](./views.py):** Pure SQL definitions for the eleven self-documenting analytical SQL views created over the registry:
  - `v_run_summary`: One row per run — the header's scaling knobs and `runtime_seconds`, a time ledger rolled up from the run's current `run_jobs` rows (`n_jobs`, `longest_job_seconds`, `jobs_seconds`, `jobs_span_seconds`, `overhead_seconds = span − longest`, `overhead_fraction`), and the Dataproc Serverless executor/DCU scalars plus raw `sizing` / `capacity` unpacked from the header's `job_telemetry`.
  - `v_run_jobs`: Deduplicated per-family job execution trace — the current attempt per `(run_id, family)` with runtime, hardware, platform job id, `started_at` / `ended_at` bracket, the platform's own `provision_seconds` / `execute_seconds` split of it (Dataproc Serverless and Vertex `CustomJob` families), `failure_reason`, and the `device_verdict` / `capacity` unpacked from the job's telemetry.
  - `v_model_leaderboard`: Per-run model roll-up over final rows (`fold_id IS NULL`) — `n_cells`, `no_artifact_rate`, `median_fit_seconds`, `mean_wape` / `mean_mae`, `mean_staleness_gap`, `refit_modes` — one row per `(run_id, model_type, ensemble_id)`.
  - `v_model_leaderboard_comparable`: The same ranking held to one question — restricted to the holdout fold of `backtest_oof` and pooled (`SUM(|y_true − yhat|) / SUM(|y_true|)` as `pooled_wape`, plus `pooled_mae`) so the number is one WAPE of the whole panel, with `n_series` / `n_points` carried as the evidence the rows are comparable.
  - `v_backtest_coverage`: The achieved-fold histogram per model — one row per `(run_id, model_type, ensemble_id, backtest_status, n_folds_achieved, backtest_refit)` with `n_series` and `series_share`.
  - `v_fva_waterfall`: Ordered 6-stage Forecast Value Added (`FVA`) progression (`1_baseline_naive` $\rightarrow$ `2_statistical` $\rightarrow$ `3_univariate_ml_dl` $\rightarrow$ `4_covariate_ml_dl` $\rightarrow$ `5_ensemble` $\rightarrow$ `6_reconciled`) with `fva_wape_delta` and `fva_relative_lift_pct`.
  - `v_horizon_decay`: Step-by-step accuracy (`pooled_wape`, `pooled_mae`), `signed_bias`, `empirical_coverage`, and `mean_interval_width` by `horizon_step` ($h = 1 \dots H$).
  - `v_bias_and_exceptions`: Series-level Trigg `tracking_signal`, `sbc_class`, `is_exception`, and operational `exception_reason` flags (`OK`, `CHRONIC_OVER_FORECAST`, `CHRONIC_UNDER_FORECAST`, `WORSE_THAN_NAIVE`, `STALE_REFIT_DRIFT`, `CELL_FIT_ERROR`).
  - `v_anomalies`: Out-of-fold (`backtest_oof`) residual outliers (`|residual_zscore| >= 2.5`) and prediction-interval breaches (`outside_interval = TRUE`) labeled `POSITIVE_SPIKE` or `NEGATIVE_DIP`.
  - `v_feature_attributions`: Unified `UNNEST` view over Tier 1 (`fit_diagnostics.feature_attributions`) and Tier 2 (`forecast_predictions.explanations`) feature attributions (`mean_attribution`, `mean_abs_attribution`).
  - `v_executive_sop_summary`: Single-row-per-run S&OP executive scorecard combining champion accuracy, `fva_relative_lift_pct`, `total_forecast_units`, `n_exception_series`, and `n_gpu_waste_jobs`.
- **[`tables.py`](./tables.py):** Idempotent `ensure_tables(settings)` and `sync_existing_descriptions(settings)` helpers that create missing tables, apply additive column migrations, backfill missing or outdated table/column descriptions onto pre-existing registries, and refresh all eleven analytical SQL views.
- **[`ids.py`](./ids.py):** Computes deterministic `<slug>-<12hex>` `run_id`s (`make_run_id`) from canonicalized `RunConfig` JSON, maintaining historical `run_id` stability via `_REMOVED_DEFAULTS` and `_DEFAULT_ELIDED`.

### 2. High-Throughput Writing & Lifecycle
- **[`write_api.py`](./write_api.py):** Streams rows to BigQuery using the **BigQuery Storage Write API** (`append_rows` over dynamically generated Protobuf descriptors), supporting native `JSON` columns (`raw_config`, `run_telemetry`, `job_telemetry`, `best_params`, `quantiles`, `explanations`) without load-job quota limits.
- **[`rows.py`](./rows.py) & [`params.py`](./params.py):** Pure row assemblers (`assemble_metadata_row`, `assemble_prediction_rows`, `assemble_oof_rows`, `assemble_run_row`, `assemble_job_row`) and JSON-safe parameter serializers.
- **[`cells.py`](./cells.py) & [`harvest.py`](./harvest.py):** Coordinates streaming batches of `CellResult` objects into `forecast_metadata`, `forecast_predictions`, and `backtest_oof`, and tallies cell completion outcomes (`JobHarvest`).
- **[`header.py`](./header.py), [`jobs.py`](./jobs.py) & [`lifecycle.py`](./lifecycle.py):** Context managers (`run_header`, `job_trace`) and append-only status transitions for `run_registry` and `run_jobs`.
- **[`artifacts.py`](./artifacts.py):** Uploads pickled fitted models and ensemble artifacts to GCS (`gs://<warehouse>/artifacts/<project>/<registry_dataset>/<run_id>/...`) and builds BigQuery `ObjectRef` structs.

### 3. Queries & Operator Maintenance
- **[`reads.py`](./reads.py):** Read queries backing the SDK, ensembler, and run reviewer (`run_exists`, `read_run_config`, `read_progress`, `read_metric_aggregates`, `read_cell_metrics`, `read_feature_attributions`, `fetch_oof_and_forecasts`, `fetch_completed_cells`).
- **[`ops.py`](./ops.py):** Implements the 8 operator maintenance verbs (exposed via `python -m scale_forecasting.registry.ops <verb>` and the `Registry` SDK class in [`sdk.py`](../sdk/__init__.py)):
  - `init`: Ensure all registry tables and analyst views exist.
  - `doctor`: Read-only health check reporting table row counts, runs stuck at `RUNNING`, and orphaned GCS/BQML artifacts.
  - `close-runs`: Roll terminal `run_jobs` rows up against the run's planned DAG to close abandoned `RUNNING`/`STAGED` headers (`preview=True` by default).
  - `drop-run`: Delete a run's GCS artifacts, BQML `sf_model_*` objects, and rows across all five registry tables (`preview=True` by default).
  - `sweep-orphans`: Reclaim GCS artifact prefixes and BQML models whose `run_id` has no header in `run_registry`.
  - `reap-clusters`: Delete leaked Vertex AI Ray clusters whose owning `run_id` is already terminal in `run_registry`.
  - `snapshot`: Copy a run's rows across all five registry tables into a backup dataset.
  - `export`: Export a run's forecasts and metadata to Parquet on GCS.

---

## Reference Links

- **Column-by-column schema & view reference:** [`docs/output_schemas.md`](../../../docs/output_schemas.md)
- **Why append-only Storage Write API + dedupe-on-read:** [`docs/writing_results.md`](../../../docs/writing_results.md)
- **Operator runbook (`Registry` & CLI):** [`docs/operations.md`](../../../docs/operations.md)
