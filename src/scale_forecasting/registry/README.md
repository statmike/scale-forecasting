# BigQuery Run Registry (`src/scale_forecasting/registry/`)

This subpackage owns the persistent BigQuery and Cloud Storage (GCS) data layer for `scale-forecasting`. It defines **4 source panel tables**, **5 native registry tables**, **11 self-documenting analytical SQL views**, high-throughput Storage Write API streaming, deterministic `run_id` hashing, and an 8-verb operator maintenance CLI (`python -m scale_forecasting.registry.ops`).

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

## The 11 Analytical SQL Views (`views.py`)

Every view below is generated with full BigQuery `OPTIONS(description=...)` metadata so analysts and BigQuery `DataAgent` can query runs directly in SQL:

| View | Purpose |
| :--- | :--- |
| `v_run_summary` | One row per run with scaling knobs, wall-time ledger, Dataproc Serverless Data Compute Unit (DCU) counts, and unpacked sizing telemetry. |
| `v_run_jobs` | Deduplicated latest attempt per `(run_id, family)` across all **7 runtimes**, including provision vs. execute timing and GPU `device_verdict`. |
| `v_model_leaderboard` | Per-run model roll-up (`fold_id IS NULL`) summarizing `n_cells`, `median_fit_seconds`, `mean_wape`, `mean_mae`, and staleness gap. |
| `v_model_leaderboard_comparable` | Holdout-fold pooled Weighted Absolute Percentage Error (WAPE) and MAE ensuring apples-to-apples comparisons across models. |
| `v_backtest_coverage` | Achieved-fold histogram per model (`backtest_status`, `n_folds_achieved`, `series_share`) auditing short-series coverage. |
| `v_fva_waterfall` | Six-stage Forecast Value Added (FVA) progression (`baseline` $\rightarrow$ `statistical` $\rightarrow$ `ml/dl` $\rightarrow$ `covariates` $\rightarrow$ `ensemble` $\rightarrow$ `reconciled`) with relative lift. |
| `v_horizon_decay` | Step-by-step pooled WAPE, MAE, signed bias, empirical coverage, and interval width across forecast steps $h = 1 \dots H$. |
| `v_bias_and_exceptions` | Series-level Trigg tracking signal, Syntetos–Boylan–Croston (SBC) class, and exception reason flags (`CHRONIC_OVER_FORECAST`, `WORSE_THAN_NAIVE`, etc.). |
| `v_anomalies` | Out-of-Fold (OOF) residual outliers (`|residual_zscore| >= 2.5`) and prediction-interval breaches labeled `POSITIVE_SPIKE` or `NEGATIVE_DIP`. |
| `v_feature_attributions` | Unified `UNNEST` view combining Tier-1 `fit_diagnostics.feature_attributions` and Tier-2 `forecast_predictions.explanations`. |
| `v_executive_sop_summary` | Single-row-per-run Sales and Operations Planning (S&OP) scorecard uniting champion accuracy, FVA lift, total units, exceptions, and GPU waste counts. |

---

## Modules in This Subpackage

### 1. Schema, Metadata, Views & Identity

These 12 modules define BigQuery Data Definition Language (DDL), table/view descriptions, canonical status sets, and deterministic hashes:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting registry tables, writers, readers, identity helpers, and maintenance ops. |
| [`ddl.py`](./ddl.py) | Generates `CREATE TABLE` DDL for all **4 source tables** and **5 registry tables** plus additive `METRIC_NAMES` migrations. |
| [`metadata.py`](./metadata.py) | Orchestrates table, view, and column `OPTIONS(description=...)` lookup and zero-downtime description backfill. |
| [`descriptions_tables.py`](./descriptions_tables.py) | Canonical descriptions for all 4 source tables, 5 registry tables, and **21 metrics**. |
| [`descriptions_views.py`](./descriptions_views.py) | Canonical object and column descriptions for all **11 analytical SQL views**. |
| [`views.py`](./views.py) | Public registry and renderer combining core and diagnostic SQL views (`VIEW_NAMES`). |
| [`views_core.py`](./views_core.py) | SQL view bodies for `v_run_summary`, `v_run_jobs`, `v_model_leaderboard`, `v_model_leaderboard_comparable`, and `v_backtest_coverage`. |
| [`views_diagnostics.py`](./views_diagnostics.py) | SQL view bodies for `v_fva_waterfall`, `v_horizon_decay`, `v_bias_and_exceptions`, `v_anomalies`, `v_feature_attributions`, and `v_executive_sop_summary`. |
| [`tables.py`](./tables.py) | Idempotent `ensure_tables()` and `sync_existing_descriptions()` reconciling tables, columns, descriptions, and views. |
| [`ids.py`](./ids.py) | Computes deterministic `<slug>-<12hex>` `run_id`s (`make_run_id`) with backward-compatible default elision. |
| [`spec_hash.py`](./spec_hash.py) | Layer-0 deterministic `model_spec_hash` digest enabling safe cross-run model borrowing. |
| [`statuses.py`](./statuses.py) & [`time_parse.py`](./time_parse.py) | Layer-0 canonical run/job status sets and shared UTC timestamp parsing helpers. |

### 2. High-Throughput Write Path & Lineage

These 9 modules stream cell batches without load-job quota limits, track run/job lifecycles, and store model artifacts:

| File | Role |
| :--- | :--- |
| [`write_api.py`](./write_api.py) | BigQuery Storage Write API client streaming dynamic Protobuf rows (including native `JSON` columns) with chunked retry. |
| [`rows.py`](./rows.py) & [`params.py`](./params.py) | Pure `CellResult`-to-row assemblers and BigQuery parameterized query type binders. |
| [`cells.py`](./cells.py) & [`harvest.py`](./harvest.py) | Bulk writers for `forecast_metadata`, `forecast_predictions`, and `backtest_oof`, plus empirical compute-harvest readers (`JobHarvest`). |
| [`header.py`](./header.py), [`jobs.py`](./jobs.py) & [`lifecycle.py`](./lifecycle.py) | Append-only `run_registry` and `run_jobs` writers and context managers (`run_header`, `job_trace`). |
| [`artifacts.py`](./artifacts.py) & [`borrowing.py`](./borrowing.py) | Uploads model artifacts to GCS (`ObjectRef`) and implements zero-second cross-run cell borrowing via `model_spec_hash`. |

### 3. Read Path & Operator Maintenance

These 12 modules back the Python SDK, run review, and the 8 operator verbs (`init`, `doctor`, `close-runs`, `drop-run`, `sweep-orphans`, `reap-clusters`, `snapshot`, `export`):

| File | Role |
| :--- | :--- |
| [`reads.py`](./reads.py) | Backward-compatible facade combining all BigQuery registry read modules below. |
| [`run_reads.py`](./run_reads.py) & [`metric_reads.py`](./metric_reads.py) | Readers for run headers, configs, recent runs, progress, leaderboards, metric aggregates, and tuned parameters. |
| [`series_reads.py`](./series_reads.py) & [`diagnostic_view_reads.py`](./diagnostic_view_reads.py) | Readers for predictions, OOF folds, source covariates, attributions, and the 6 analytical/S&OP views. |
| [`ops.py`](./ops.py) & [`ops_cli.py`](./ops_cli.py) | Operator maintenance facade and CLI entrypoint (`python -m scale_forecasting.registry.ops <verb>`). |
| [`doctor.py`](./doctor.py) & [`close_runs.py`](./close_runs.py) | Registry initialization (`init`), read-only health audit (`doctor`), and preview-first Directed Acyclic Graph (DAG) header roll-up (`close-runs`). |
| [`drop_run.py`](./drop_run.py), [`orphans.py`](./orphans.py) & [`backup.py`](./backup.py) | Scoped teardown (`drop-run`), orphaned GCS/BigQuery ML cleanup (`sweep-orphans`), BigQuery `CLONE` snapshots (`snapshot`), and Parquet export (`export`). |

---

## Reference Links

- **Column-by-column schema & view reference:** [`docs/output_schemas.md`](../../../docs/output_schemas.md)
- **Why append-only Storage Write API + dedupe-on-read:** [`docs/writing_results.md`](../../../docs/writing_results.md)
- **Operator runbook (`Registry` & CLI):** [`docs/operations.md`](../../../docs/operations.md)
