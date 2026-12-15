# Output schemas — the registry tables

Every forecast run writes into the same **5 BigQuery registry tables** and exposes its results through **11 analytical SQL views**. Every table, view, and column carries a structured BigQuery `OPTIONS(description='...')` from [`src/scale_forecasting/registry/metadata.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/registry/metadata.py), and `Registry().init()` automatically backfills descriptions onto older registries.

This guide explains what each table stores, how the tiers join together, and which view answers each operational or Sales and Operations Planning (S&OP) question — whether you query in SQL, visualize in Looker, or chat with the stateful BigQuery Registry `DataAgent` (`Registry.ask()`).

Two storage choices hold across every table:

- **Always native BigQuery:** The five registry tables are always native (never Apache Iceberg), so `raw_config`, `job_telemetry`, `quantiles`, `best_params`, `fit_diagnostics`, and `explanations` use BigQuery's native `JSON` type and reseeds stay a clean `WRITE_TRUNCATE`. (Only the *source* table ships in both Iceberg and native formats — see [configuration_reference.md](./configuration_reference.md).)
- **Streamed via the Storage Write API:** Workers stream batches directly through the BigQuery **Storage Write API** instead of making per-row calls to a tracking server, so throughput scales with compute rather than Queries Per Second (QPS). Writes are **append-only**, and all 11 views **deduplicate on read** so retries or `--force` re-runs never corrupt a table.

Every schema below comes from one source of truth: [`src/scale_forecasting/registry/ddl.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/registry/ddl.py) for tables and [`src/scale_forecasting/registry/views.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/registry/views.py) for views. `registry.tables.ensure_tables` and `ensure_views` execute that exact Data Definition Language (DDL).

## How the tiers link

The diagram below shows how the 5 registry tables feed the 11 analytical SQL views and the opt-in Knowledge Catalog and `DataAgent` layer.

```mermaid
flowchart TD
    subgraph Tables["1. 5 Native Registry Tables + Inline Metadata"]
        RR["1. run_registry<br/>1 row per run_id<br/>raw_config · snapshot_millis"]
        RJ["2. run_jobs<br/>1 row per (run_id, family)<br/>sizing · GPU device_verdict"]
        FM["3. forecast_metadata<br/>1 row per (ts_id, model)<br/>21 metric cols · diagnostics"]
        FP["4. forecast_predictions<br/>Horizon rows<br/>yhat · quantiles · drivers"]
        BO["5. backtest_oof<br/>Holdout fold rows<br/>y_true · yhat · step"]
        RR -->|"run_id"| RJ & FM
        FM -->|"cell key"| FP & BO
    end

    subgraph Views["2. 11 Always-On Views ($0 Storage)"]
        V5["5 Core Operational &amp; Leaderboard Views<br/>v_run_summary · v_run_jobs<br/>v_model_leaderboard · comparable<br/>v_backtest_coverage"]
        V6["6 Diagnostic &amp; Executive S&amp;OP Views<br/>v_fva_waterfall · v_horizon_decay<br/>v_bias_and_exceptions · v_anomalies<br/>v_feature_attributions · v_executive_sop_summary"]
    end

    subgraph Semantic["3. Opt-In Knowledge Catalog &amp; DataAgent"]
        KC["Knowledge Catalog Governance<br/>44 Glossary Terms · DataProfile Scans<br/>32 Golden SQL · Strict Allowlist"]
        DA["Stateful BigQuery DataAgent<br/>sf-registry-{dataset}<br/>Studio · ask() · CLI · MCP"]
        KC --> DA
    end

    RJ & FM --> V5
    FP & BO --> V6
    V5 & V6 -->|"Optional ensure_bq_agent()"| KC

    classDef data fill:#E8F0FE,stroke:#4285F4,stroke-width:2px,color:#174EA6
    classDef semantic fill:#F3E8FD,stroke:#9334E6,stroke-width:2px,color:#5B1799
    class RR,RJ,FM,FP,BO,V5,V6 data
    class KC,DA semantic
```

Everything joins on **`run_id`** (the config digest — see
[configuration_reference.md](./configuration_reference.md)); the per-series tiers additionally share
`ts_id` and `model_type`.

---

## `run_registry` — one row per run

The configuration *is* the experiment record. `run_registry` stores the validated `RunConfig` verbatim alongside run status and high-level telemetry, partitioned by `DATE(created_at)` and clustered by `run_id`. The table below lists every column.

| Column | Type | Collects |
|--------|------|----------|
| `run_id` | `STRING` | The run identity — a digest of the full config (`make_run_id`). Same config → same id (idempotent). |
| `created_at` | `TIMESTAMP` | When the header row was written. |
| `snapshot_millis` | `INT64` | The input-data snapshot every job in the run pins its source read to — one epoch-millis instant off the BigQuery clock (`registry.header.resolve_snapshot_millis`), so a Spark batch, a Ray job and the native models all read the identical source state. NULL on a run that read unpinned. |
| `user_id` | `STRING` | Who/what launched the run (identity of the writer). |
| `git_sha` | `STRING` | The code revision that produced the run (lineage). |
| `python_runtime` | `STRING` | `spark`, `ray`, `vertex`, `gce`, `gke`, or `vertex_automl` — the run-level default runtime for the Python/AutoML model families (a family can override it). |
| `bq_models` | `ARRAY<STRING>` | Which BigQuery-native models ran in parallel (e.g. `arima_plus`). |
| `backtest_on` | `BOOL` | Whether backtesting was enabled for the run. |
| `decision_metric` | `STRING` | The metric folds were judged on (when backtesting). |
| `ensemble_strategies` | `ARRAY<STRING>` | Which consensus strategies ran (e.g. `median`, `nnls`). |
| `raw_config` | `JSON` | **The entire validated config, verbatim** — the experiment record. |
| `status` | `STRING` | `RUNNING` → `COMPLETED` / `FAILED`. A run that was *staged* rather than launched opens at `STAGED` instead — its artifacts are up and its job ids are handed out, but no compute exists yet ([why](./troubleshooting.md#a-submit-is-refused--the-job-id-is-already-taken)). |
| `n_series` | `INT64` | Series count actually run. |
| `n_models` | `INT64` | Model count actually run. |
| `runtime_seconds` | `FLOAT64` | The header owner's wall-clock. Under `main.run` (CLI, SDK, Batch container) that is the whole run from header write to finalize — provisioning, every family, the ensemble; under Composer it is the slowest job's wall (`airflow_tasks.finalize_run`); an engine driven directly in owner mode records its own wall. Compare runs through `v_run_summary`'s job ledger, which means the same thing on every path. |
| `job_telemetry` | `JSON` | Run-level overlay: `sizing.<family>` (the whole sizing decision per family job), `capacity` (the shared-cluster attempt ledgers), and the platform echo of whichever family jobs stamped one, merged by key with the last to finish winning — a Dataproc Serverless batch's executor shape, `dcu_milli_seconds`, `runtime_version` and `total_wall_s`; a Ray job's pool sizes and elastic bounds. Unpacked by `v_run_summary`. |

## `run_jobs` — one row per family job

Every run resolves into one parallel job per active model family (`statistical`, `ml`, `deep_learning`, `automl`, `native`) plus the downstream `ensemble` node under one shared `run_id`. `run_jobs` records what each job ran on and how it finished so a run's Directed Acyclic Graph (DAG) is directly queryable in SQL.

A `--force` re-run appends a higher `attempt` row under the same `(run_id, family)`. The table is partitioned by `DATE(created_at)` and clustered by `run_id, family`; its columns are listed below.

| Column | Type | Collects |
|--------|------|----------|
| `job_id` | `STRING` | The canonical per-family job key (`make_job_key`) — `sf-<run_id>-<family>-a<attempt>`. |
| `run_id` | `STRING` | Joins to `run_registry`. |
| `family` | `STRING` | The model family this job ran (`statistical` / `ml` / `deep_learning` / `automl` / `native`, or `ensemble`). |
| `attempt` | `INT64` | Attempt number — a `--force` re-run bumps it so re-runs are distinctly keyed under one `run_id`. |
| `runtime` | `STRING` | The resolved runtime for this family (`spark` / `ray` / `vertex` / `gce` / `gke` / `vertex_automl` / `bigquery`). |
| `spark_mode` | `STRING` | The resolved Spark launch mode when `runtime=spark` (else NULL). |
| `hardware` | `STRING` | The resolved hardware profile for this family (else NULL). |
| `gpu_type` | `STRING` | The GPU type when the family ran on GPUs (e.g. Ray deep-learning), else NULL. |
| `system_job_id` | `STRING` | The platform's own job id (`dataproc_job_id` / `ray_submission_id` / `vertex_custom_job_id` / `gce_instance_name` / `gke_job_name` / `vertex_pipeline_job_id` / `bigquery_job_id`) — jump straight to the platform console. |
| `status` | `STRING` | `RUNNING` → `COMPLETED` / `FAILED` for this job. Two pre-launch statuses can come first: `AWAITING_CAPACITY` while a family walks regions looking for machines, and `EMITTED` for a job id a staged command handed out but this process never launched ([why](./troubleshooting.md#a-submit-is-refused--the-job-id-is-already-taken)). |
| `created_at` | `TIMESTAMP` | When the job row was written. |
| `started_at`, `ended_at` | `TIMESTAMP` | The job's wall-clock bracket: `started_at` is stamped when the launcher writes the row and starts the job, `ended_at` by `lifecycle.run_job` at exit. Every term of `v_run_summary`'s time ledger is measured on this bracket. |
| `runtime_seconds` | `FLOAT64` | The launcher's wall around this job, submit → terminal, cluster stand-up included (`lifecycle.run_job`'s monotonic clock). It differs from the bracket only by the row-write latency. |
| `failure_reason` | `STRING` | Why a `FAILED` row failed, as a token: `CAPACITY_EXHAUSTED` when a family ran out of regions to try ([capacity](./quota_and_scale.md)), `JOB_ID_TAKEN` when the platform already held the job id, `LAUNCHER_EXCEPTION` for anything else that raised — with its type and message under `job_telemetry.$.failure`. NULL on a job that ended well. |
| `job_telemetry` | `JSON` | Per-job overlay: the family's own `capacity` region walk, the platform handle (`vertex_custom_job` / `gce_instance` / `gke_job`), `platform` (`provision_s` / `execute_s` / `total_wall_s` — the platform's own provision→execute split of the job, from one probe read once it is terminal; Dataproc Serverless and Vertex `CustomJob` families today), `cells`, `settle`, `retry`, `cancel`, `failure`, and — for a GPU family — `device_use`, the verdict on whether the accelerator did anything ([below](#was-the-accelerator-you-paid-for-actually-used)). The platform's Data Compute Unit (DCU) and cluster-shape figures are *not* here; they land on the header. Unpacked by `v_run_jobs`. |

## `forecast_metadata` — one row per (run, series, model) cell

`forecast_metadata` holds the metrics tier: every accuracy score, timing probe, calibration decision, and model artifact pointer for each `(ts_id, model_type)` cell. It is partitioned by `DATE(created_at)` and clustered by `run_id, model_type`; the table below lists every column.

| Column | Type | Collects |
|--------|------|----------|
| `run_id` | `STRING` | Joins to `run_registry`. |
| `ts_id` | `STRING` | The series. |
| `model_type` | `STRING` | The model (e.g. `theta`, `arima_plus`, `vertex_tide`). |
| `compute_engine` | `STRING` | Where the cell ran (`spark` / `ray` / `vertex` / `gce` / `gke` / `vertex_automl` / `bigquery`). |
| `model_hash` | `STRING` | Content hash of the fitted model (lineage / cache key). |
| `ensemble_id` | `STRING` | NULL for base models; the `EnsembleConfig` digest for ensemble pseudo-models (so two ensemble configs under one `run_id` stay distinct). |
| `fold_id` | `INT64` | NULL for the final (full-fit) row; set for a backtest fold's metrics. |
| `mae`, `rmse`, `mse`, `mape`, `smape`, `wape`, `mase`, `rmsse`, `bias`, `coverage`, `pinball`, `mase_seasonal`, `maape`, `interval_score`, `interval_width`, `ope`, `rmsle`, `msse`, `msis`, `r2`, `cv` | `FLOAT64` | The metric panel — every metric, every run, so choosing a different `decision_metric` never means re-running. Populated only when a backtest produced out-of-fold predictions to score; otherwise NULL. Definitions in [metrics_reference.md](./metrics_reference.md) and [configuration_reference.md](./configuration_reference.md#decision_metric). **These twenty-one are what ships, not the schema's limit:** the column list is generated from the metric registry, so a deployment that adds a metric file gets its column here and the `ADD COLUMN IF NOT EXISTS` to back-fill it — see [adding_a_metric.md](./adding_a_metric.md). |
| `fit_seconds` | `FLOAT64` | Wall-clock to fit this cell (per-cell fit time — surfaces the straggler cells). |
| `best_params` | `JSON` | Winning hyperparameters when Hyperparameter Optimization (HPO) ran (else NULL). |
| `model_artifact` | `STRING` | Cloud Storage ObjectRef to the persisted model (`persist_models=true`), else NULL. `no_artifact_rate=1.0` in the leaderboard = no cell produced an artifact. |
| `created_at` | `TIMESTAMP` | When the row was written. |
| `worker_id` | `STRING` | `hostname:pid` of the worker that ran the cell — the trace's lane. |
| `cell_started_at`, `cell_ended_at` | `TIMESTAMP` | The cell's wall-clock bracket (Gantt/waterfall). |
| `cpu_seconds` | `FLOAT64` | CPU time the fit consumed, summed across threads. With `fit_seconds` this gives `effective_cores` — how much parallelism the library actually used. |
| `process_rss_bytes` | `INT64` | The worker process's **absolute** Resident Set Size (RSS) memory high-water while the cell ran — not the cell's increment. This is the number that sizes an executor slot. |
| `peak_gpu_bytes` | `INT64` | Peak device bytes allocated, never zero. **NULL is ambiguous on its own** — it covers no tensor library, a CPU-only build, no device, and `measure="off"` alike. Read it beside `device_used`, which says which. |
| `intraop_threads` | `INT64` | The native-thread cap in force (`OMP_NUM_THREADS`). Without it `cpu_seconds / fit_seconds` is uninterpretable — under a cap the ratio just reports the cap back. |
| `n_obs` | `INT64` | Rows fed to the fit — the data signature a later run matches against. |
| `device_requested` | `STRING` | What the cell was *told* to use: `auto` / `cpu` / `gpu`. Set from the job's provisioned hardware and the family's `hardware`, not from config intent. |
| `device_available` | `STRING` | What the worker could actually *see*: `cuda` / `cpu` / `unknown`. `unknown` means no tensor library was importable, so nobody asked — a different fact from "there is no card". |
| `device_used` | `STRING` | Where the fitted weights actually *landed*, read off a parameter tensor: `cuda` / `cpu`. NULL means the model has no GPU device concept (non-PyTorch CPU models). |
| `device_name` | `STRING` | The visible device, e.g. `Tesla T4`. NULL when none is. |
| `cell_status` | `STRING` | How the *cell* went: `ok` or `error`. |
| `error_class` | `STRING` | Which kind of failure it was, from a fixed vocabulary you can `GROUP BY` (see below). NULL on an `ok` cell. |
| `error_detail` | `STRING` | The exception itself, as text, truncated at 2,000 characters. NULL on an `ok` cell. |
| `interval_source` | `STRING` | Where the prediction interval came from **as the model produced it**: `native` (the model computed its own) or `residual` (built from the spread of its in-sample residuals). NULL on ensemble rows, which do not carry an interval. |
| `point_forecast_source` | `STRING` | Which arm the shipped `yhat` is: `raw` (the model's own number) or `median` / `mean` (that number plus the corresponding residual shift). |
| `point_forecast_decision` | `STRING` | *How* that arm was picked, which the column above cannot say on its own: `configured` (the config named it), `auto-corrected` / `auto-raw` (`output.point_forecast: "auto"`, and the cell's held-out folds went that way), `auto-few-folds` / `auto-no-backtest` (selection was asked for but there was not enough held out to decide, so the fleetwide arm applied), or `engine-native` (BigQuery-native rows, where only one arm exists). |
| `interval_calibration` | `STRING` | What happened to the band *after* the model produced it: `oof-per-step` (re-estimated per horizon step from out-of-fold residuals), `oof-flat` (one pooled out-of-fold band, too few residuals to resolve per step), `in-sample` (no backtest ran; the model's own band shipped unchanged), or `native` (BigQuery-native rows). |
| `point_forecast_margin` | `FLOAT64` | How much the corrected arm beat the raw one by on this cell, as a fraction of the raw arm's loss in the run's `decision_metric`. Positive means the correction helped. NULL when there was no backtest to grade it on. |
| `backtest_status` | `STRING` | How the *scoring* went, which is not how the cell went: `full` / `reduced` / `unscored` / `failed`. `reduced` covers any geometry other than the one the config asked for, not just a shorter fold list. NULL means backtesting was never asked for. |
| `n_folds_achieved` | `INT64` | Folds actually scored (`0` on `unscored`/`failed`). |
| `backtest_note` | `STRING` | Why the backtest was not `full` — the shortfall arithmetic, or the `short_series` policy and what it traded away, or the exception. NULL when it was. |
| `n_fits` | `INT64` | Fits behind the **published forecast**: the backtest arms plus the final full-history fit. Measured, not derived — see [What the cell paid for](#what-the-cell-paid-for-in-fits) for why `n_folds_achieved + 1` is wrong on four of six refit paths. |
| `train_rows_total` | `INT64` | Training observations those fits saw, summed. Not `n_fits × n_obs`: a fold trains on a prefix. |
| `n_hpo_fits` | `INT64` | Fits a **per-series** hyperparameter search burned. None of them ship a forecast, so they are counted apart; total paid for is `n_fits + n_hpo_fits`. `0` under a fleetwide search, which runs on the driver and belongs to no row. |
| `fit_diagnostics` | `JSON` | Whatever the fitting library said about this fit — plus the orthogonal model taxonomy and lineage keys (`base_model`, `variant_tag`, `scope_capability`, `training_mode`, `cov_profile`, `is_univariate`, `covariates_used`, `model_spec_hash`, and `borrowed_from_run_id` when borrowed via `compute.reuse_prior_runs`), **Tier 1 (`feature_attributions`)** normalized global/series-level feature importance (`{"feature_attributions": {"promo_flag": 0.41, ...}}`) populated by `ml` models (`xgboost`, `lightgbm`, `catboost`, `random_forest`, `regression_lags`) and `automl` models (`vertex_l2l`, `vertex_tide`, `vertex_tft`, `vertex_seq2seq`), and `stage_1_tuning_result_artifact_uri` / `vertex_model_resource_name` on `vertex_automl`. |

### Why a cell failed, in a word you can group by

At enterprise scale, individual cells fail for different reasons, and raw `error_detail` strings vary by library so grouping by message text only counts phrasing. `error_class` maps every failure to a fixed vocabulary so `GROUP BY error_class` produces an actionable triage report. The table below lists each token and its owner.

| `error_class` | What it means | Whose problem it is |
| :--- | :--- | :--- |
| `OOM` | The worker ran Out of Memory (OOM). | Sizing — a bigger slot or fewer cells per slot. |
| `CAPACITY` | The platform had no room: quota, stockout, or a preflight refusal. | Capacity — retry elsewhere or later. |
| `TRANSIENT_INFRA` | A 5xx, a reset connection, or a deadline. | Nobody's — the same cell will likely succeed on a retry. |
| `SHORT_HISTORY` | The series did not have enough observations. | **Ours.** A series short enough to defeat a model should be detected before the fit, not during it. |
| `CONFIG_REPAIRABLE` | The config asked for something that does not exist, e.g. an unregistered model name. | The config — fixable without touching data or code. |
| `BAD_DATA` | Duplicate timestamps, a gap, a NaN, or a value off the declared frequency. | The source table. |
| `MODEL_ERROR` | The fit itself failed: non-convergence or a singular matrix. | The model/series pairing. |
| `UNKNOWN` | Nothing in the table matched. | Read `error_detail`. |

`UNKNOWN` is intentional rather than a gap. Guessing the wrong category sends you toward the wrong fix, whereas an explicit `UNKNOWN` points you straight to `error_detail`. When a recurring failure keeps landing in `UNKNOWN`, that is the signal to add a dedicated class.

Classification runs inside the worker at the moment an exception is caught, while the Python exception type is still available. Because the vocabulary lives in `worker.ERROR_CLASSES`, every Python runtime — Spark, Ray, Vertex AI, Compute Engine (GCE), and Google Kubernetes Engine (GKE) — classifies identical failures with the exact same token.

Native (BigQuery) and ensemble rows carry `cell_status = 'ok'` with both error columns NULL. A row
only exists on those paths because the model was built and forecast — a native failure takes the
whole job down and writes nothing — so there is never a native error row to describe. They are
filled rather than left NULL so that `WHERE cell_status = 'ok'` does not quietly skip every native
and ensemble model in the run.

### Where the prediction interval came from

Every model in the suite emits `yhat_lower` / `yhat_upper`, but they do not all mean the same thing,
and the two columns look identical either way. Some models compute an interval as part of their own
arithmetic — Theta, SARIMAX, Prophet, UCM, STL-bagging, NeuralProphet, and the BigQuery-native
models all do. The rest have no notion of uncertainty at all, so `BaseModel.residual_intervals`
manufactures a band for them from the spread of their in-sample residuals.

A residual band is a reasonable fallback and a poor measurement. It is fitted on data the model has
already seen, so it is optimistic; and it is one constant width applied to the whole horizon, so it
cannot widen as the forecast gets further from what the model knows. Comparing its `coverage` or
`interval_score` against a model that computed its own interval is not a like-for-like comparison,
and until this column existed there was nothing in the row to tell you which kind you were looking
at. `WHERE interval_source = 'native'` makes that comparison honest.

BigQuery-native rows say `native` because `ML.FORECAST` returns real bounds. Ensemble rows leave it
NULL: combining base-model point forecasts produces no interval, so there is no provenance to
record.

### What happened to the band afterwards

`interval_source` describes what the *model* handed over. `interval_calibration` describes what the
system did with it, and the two are independent — when a backtest ran, the band that ships is
re-estimated from out-of-fold residuals regardless of which kind the model started with.

That re-estimation is the fix for both weaknesses above at once. The residuals come from held-out
folds rather than from data the model has already seen, so the band is no longer optimistic by
construction; and they are bucketed by `horizon_step`, so the band is allowed to widen with distance
instead of being one width for the whole horizon.

Measured across ten models × 24 series with leave-one-fold-out scoring, uncalibrated in-sample bands reached only **0.601** coverage against a nominal `0.80`, whereas Out-of-Fold (OOF) recalibrated bands reached **0.790**. Even more important, per-model spread tightened from `0.053–0.837` down to `0.755–0.821`, making `coverage` comparable across every model family on the leaderboard. The table below explains each `interval_calibration` value.

| `interval_calibration` | What you are looking at |
| :--- | :--- |
| `oof-per-step` | Re-estimated per horizon step from out-of-fold residuals. The band widens with distance because the measured error does. |
| `oof-flat` | Out-of-fold, but too few residuals to resolve per step, so one pooled band covers the horizon. Honest about being flat rather than dressed up as per-step. |
| `in-sample` | No backtest ran, so the model's own band shipped untouched — whatever `interval_source` says it was. |
| `native` | A BigQuery-native row. `ML.FORECAST` computes its own bounds and nothing downstream rewrites them. |

Per-step estimation needs enough residuals per step to be worth the name; below that floor the
window over neighbouring steps widens until it has them, and if it swallows the whole horizon the
row says `oof-flat` rather than claiming a resolution it does not have.

### Which number `yhat` is

Every model emits one number per future date, and something has to decide what that number is. Three
columns record the decision rather than leaving it implicit:

- **`yhat_raw`** — the model's own output, untouched.
- **`yhat_adjusted`** — that output plus a residual shift, either the median (minimises absolute
  error) or the mean (minimises squared error, and drives `bias` to zero by construction).
- **`yhat`** — whichever of the two the run shipped, chosen by `output.point_forecast` — either once
  for the whole run, or per series and model when that is set to `auto`.

Both arms are always written, so the choice is never destructive: a run that shipped the corrected
arm can still be scored on the raw one months later without re-fitting anything.
`forecast_metadata.point_forecast_source` says which arm `yhat` is,
`point_forecast_decision` says how that arm was picked, and `point_forecast_margin` says
what the choice was worth on that cell. The margin is always measured corrected-minus-raw whichever
arm shipped, so averaging it over cells that chose differently still means something. `sf.calibration_report(run_id)` rolls both up per model
alongside the coverage panel — the win rate matters more than the average margin, because a
correction that helps half the series a lot and hurts the other half a lot is a different
proposition from one that helps everything a little.

On BigQuery-native rows all three columns hold the same number: `ML.FORECAST` returns one forecast,
there is no second arm, and writing it three times keeps `y_true - yhat_raw` a valid residual on
every engine so a cross-engine query needs no special case.

#### A series too short to score still has a forecast

Backtesting scores a model; it does not produce the forecast. Those two steps are decoupled so a
series shorter than `min_train + horizon + (n_folds−1)·step` never loses its forecast.

The fold grid adapts to what the series supports — by default the oldest folds are dropped,
survivors keeping their original `fold_id` — and the cell fits and forecasts either way. What the
grid does when a series is short is `backtest.short_series`'s to decide; the outcome is recorded rather
than inferred, because through the metric columns alone these are indistinguishable:

| Situation | Metrics | `backtest_status` |
|-----------|---------|-------------------|
| Backtesting switched off | all NULL | NULL |
| Scored on exactly the grid the config asked for | populated | `full` |
| Scored on an adjusted grid — fewer folds, a narrowed `step`, or a shrunken `min_train` | populated | `reduced` |
| Too short to score at all, or the policy declined to score it | all NULL | `unscored` |
| Scoring raised | all NULL | `failed` |

`reduced` is the broad one: it means "not the geometry the config asked for", whichever way the
geometry moved. Under `short_series: "overlap"` or `"shrink_train"` that produces a pair which is
otherwise impossible — `reduced` with `n_folds_achieved` equal to the requested `n_folds` — and
that pair is precisely the signal that the full fold count was bought with fold independence or
with training history rather than with folds. `backtest_note` says which.

`n_folds_achieved` makes a leaderboard readable across a ragged panel: two series with the same Weighted Absolute Percentage Error (WAPE) are not comparable if one was scored on five folds and the other on one.

Base-model rows fill these whichever engine wrote them — a Python cell and a BigQuery-native cell
answer the same question the same way. **Ensemble rows are the exception**: they leave all three
NULL even when the ensemble was scored, because an ensemble is scored on the base models' folds
rather than on folds of its own. That gets its own column, `ensemble_scoring`, described next.

### Was this number earned on a fold the fit had already seen?

Two columns answer that, and they exist because a metric column cannot answer it by itself. An
in-sample number and an honest one look identical once they are sitting side by side under
`wape`.

The rule the run enforces is straightforward: **the newest fold (`n_folds - 1`) is never used to fit anything.** Stacker weights, `inverse_error` weights, and Hyperparameter Optimization (HPO) trials all learn exclusively on older *inner* folds and are judged on the newest holdout fold. Scoring itself still covers every fold; only fitting is restricted. The table below shows where this provenance is recorded.

| Column | On which rows | Values |
| :--- | :--- | :--- |
| `ensemble_scoring` | `ensemble_*` rows | `holdout`, `in_sample`, or NULL for `mean`/`median`, which fit nothing |
| `hpo_scoring` | base-model rows whose params came from a search | `holdout`, `in_sample`, or NULL when no search ran |

`in_sample` is not an error. There are two ordinary ways the split fails to exist: the run asked
for `n_folds: 1`, or a short series in a ragged panel achieved only the newest fold. In both cases
the fit falls back to using everything — refusing would cost the run a whole ensemble over a fold
count — and the column records that it did. That is the entire point: the fallback is *said*, not
inferred.

The run header carries the same claim once for the whole run, on
`run_registry.job_telemetry.$.scoring`: `hpo` is `off`, `holdout`, or `in_sample` from the run's
fold geometry, and `ensemble` is the **weakest** answer across the strategies that fitted anything
(one `in_sample` strategy makes the run's ensemble metrics partly in-sample, and a header that
reported the best case would be exactly the reassurance these columns exist to withhold).

### Was the accelerator you paid for actually used?

Four columns record device placement and utilisation so you never have to guess whether a GPU job
actually used its card. `device_requested` is the intent,
`device_available` is the environment, and `device_used` is the receipt — the three disagree exactly
when something is wrong.

Each family job also gets a one-line verdict on `run_jobs.job_telemetry.device_use`, drawn from these columns on the driver once the job's cells finish writing. The table below lists each verdict.

| Verdict | Means |
| :--- | :--- |
| `MISSING_DEVICE` | The family asked for a device and no cell reports having run on one. The run is correct and the accelerator was billed for nothing. |
| `ENGAGED_IDLE` | Cells ran on the device and barely touched it. A cost finding, not a fault — **this is the expected verdict today** (NeuralProphet peaks at 50–78 KB on a 17 GB T4 unless `n_lags > 0`). |
| `ENGAGED_UTILISED` | Cells ran on the device and used at least 1% of it. |
| absent | The family never asked for a device, so there was nothing to judge. |

The verdict warns and never fails a job. It is filed with the counts it was drawn from
(`cells`, `cells_on_device`, `cells_no_device`, `max_peak_gpu_bytes`, `device_name`) so it can be
re-checked later rather than taken on trust.

Two places read it back. `v_run_jobs.device_verdict` is the word as a column, so a fleet-wide "which
jobs wasted their card" is one `WHERE` clause; and `review.monitor_run` carries it on each
`FamilyProgress`, so `plot_progress` prints `gpu used` / `gpu idle` / `no gpu` at the end of that
family's bar.

### What the cell paid for, in fits

"How many fits did this cell cost?" splits into two separate questions: fits that produced a published forecast versus fits spent exploring hyperparameters. The three columns below keep those totals distinct.

| Column | Counts |
| :--- | :--- |
| `n_fits` | Every `.fit()` behind the **published forecast** — the backtest arms plus the final full-history fit. |
| `train_rows_total` | The training observations those fits saw, summed. |
| `n_hpo_fits` | What a **per-series** hyperparameter search burned. Those fits ship nothing. |

Total paid for is `n_fits + n_hpo_fits`. They are kept apart so that `fit_seconds / n_fits` stays a
cost-per-shipped-fit — a search that runs inside the cell is already inside `fit_seconds`, and
folding its fits into `n_fits` would make the ratio mean nothing. A *fleetwide* search contributes
nothing to either column: it runs once on the driver before any cell exists, so its cost belongs to
the run rather than to any one row.

**`n_fits` is measured rather than derived, which is why it catches refit savings accurately.** Plan-time estimates (`Workload.n_fits`) assume one fresh fit per fold, whereas only two of the six refit paths behave that way. The table below compares actual fits against the plan estimate across schemes.

| Scheme | Three folds cost | The estimate says |
| :--- | :--- | :--- |
| `expanding` / `sliding` | 3 fits + 1 final | 4 — agrees |
| …with `control_arm: true` | 4 + 1 | 4 — one low |
| `expanding_stale` | 1 + 1 | 4 — two high |
| `expanding_frozen` (model can recondition) | 2 + 1 | 4 — one high |
| `expanding_frozen` (model cannot) | 4 + 1 | 4 — one low |

So the difference between the plan and the column is not an error in either: it is what the scheme
cost or saved, and a run that records both can be asked that question directly. Note that
`n_folds_achieved + 1` is only equal to `n_fits` on the first row of that table; using it on a
frozen scheme overstates the fit count.

An error cell reports these too, with `0` meaning the cell died before fitting anything. A cell that
burned forty fits and then failed is an expensive failure, and without the column it looks exactly
like a cheap one.

### What the model said about its own fit & Two-Tier Explainability

`fit_diagnostics` is a nullable JSON bag, beside `best_params`, holding whatever the fitting library
reports about *this* fit: **Tier 1 (`feature_attributions`)** normalized global/series-level driver importance (`{"feature_attributions": {feature_name: float}}` populated by `xgboost`, `lightgbm`, `catboost`, `random_forest`, `regression_lags`, and all 4 `vertex_*` AutoML models), plus `stage_1_tuning_result_artifact_uri` and `vertex_model_resource_name` on `vertex_automl`.

It is deliberately kept out of the metric panel. Every scored metric is a framework-computed function of `(y_true, yhat, y_train, bounds)` that stays comparable across all 37 models. By contrast, library diagnostics such as Akaike Information Criterion (AIC) differ in definition and scale across libraries, so placing them in a leaderboard column would create false comparability.

The seam is `BaseModel.diagnostics()` (and `BaseModel.feature_attributions()`), which defaults to `{}`. Two guards apply at the worker boundary rather
than being left to model authors: a key named after a metric is dropped (with a warning naming it),
and so is a value `json.dumps` cannot carry — the Storage Write API rejects a whole append on one
bad row, which in a Spark or Ray worker kills the task and cascades to the run.

### Columns that exist but are not filled yet

`SELECT *` on this table also returns
`achieved_step`, `achieved_min_train`, `first_val_date`, and `last_val_date`. **They are all NULL
today.** They are
declared ahead of the code that writes them because adding a column to a deployed table is a
migration every deployment has to run, and doing that once is better than doing it five times.
Don't build a reader on them yet — `NULL` here means "not recorded", not "no".

### Sizing a future run from a past one

The last five columns are the **compute harvest**. Every cell records what it cost, on the
hardware it really ran on, so a completed `run_id` doubles as a measured cost model: point
`profiling.cost.harvest_profile` at those rows and it aggregates them into the same `ComputeProfile` the
deliberate pre-pass produces, which the fleet translators then size from. Nothing extra is stored
and nothing extra is versioned — the profile is a query over a run.

Harvest is on by default (`compute.profile.measure`, see
[configuration_reference.md](./configuration_reference.md)); it costs three cheap probes per fit.
All five read NULL when it is off — which is also how rows written before these columns existed read
back, so both mean "no evidence" rather than "zero". A cell that errored never reached the probes,
so its `cpu_seconds` is NULL and the harvest reader skips it on that alone; `cell_status = 'error'`
is the readable version of the same fact, and the two must not be allowed to disagree — an error
row counted into a cost model would size slots off fits that never happened.

Consumption is on by default too: `compute.profile.source = "auto"` makes the next run look for the
newest harvest matching its data signature and size itself from it, stamping the `run_id` it chose
into the staged config so the choice is on the record. Set `source` to a specific `run_id` to pin
one, or to `"none"` to ignore the harvest entirely.

## `forecast_predictions` — the forecast values

`forecast_predictions` holds the horizon output: one row per `(run_id, ts_id, model_type, forecast_date)`. It is partitioned by `forecast_date` and clustered by `run_id, ts_id`; the table below lists every column.

| Column | Type | Collects |
|--------|------|----------|
| `run_id` | `STRING` | Joins to `run_registry`. |
| `ts_id` | `STRING` | The series. |
| `model_type` | `STRING` | The model that produced this point (base model name or `ensemble_<strategy>`). |
| `compute_engine` | `STRING` | Where it ran (`spark` / `ray` / `vertex` / `gce` / `gke` / `vertex_automl` / `bigquery`). |
| `ensemble_id` | `STRING` | NULL for base models; the ensemble digest for ensemble rows. |
| `forecast_date` | `DATE` | The future date this point forecasts (partition key). |
| `yhat` | `FLOAT64` | The point forecast that shipped — whichever arm `output.point_forecast` selected. |
| `yhat_raw` | `FLOAT64` | The model's own output, before any residual correction. |
| `yhat_adjusted` | `FLOAT64` | The corrected arm: `yhat_raw` plus the residual shift. Equal to `yhat_raw` on BigQuery-native rows, which have only one arm. |
| `yhat_lower` | `FLOAT64` | Lower prediction-interval bound. |
| `yhat_upper` | `FLOAT64` | Upper prediction-interval bound. |
| `quantiles` | `JSON` | Full quantile forecast when a model emits one (e.g. `{"0.1": ..., "0.9": ...}`), else NULL. |
| `explanations` | `JSON` | **Tier 2 per-horizon-step local feature attributions** (`{"baseline_score": float, "attributions": {feature_name: float}}`) populated by Vertex AI AutoML models (`vertex_l2l`, `vertex_tide`, `vertex_tft`, `vertex_seq2seq` when `generate_explanation=true`) and Python ML models (`xgboost`, `lightgbm`, `catboost` via native C++ TreeSHAP; `regression_lags` via exact linear attribution; `random_forest` via importance-weighted deviation), else NULL. Read and plotted via `Forecaster.attributions_df()` and `Forecaster.plot_attributions()`. |
| `created_at` | `TIMESTAMP` | **Declared, not yet written — NULL today.** Reserved for telling two generations of rows apart under one `run_id`; see the note under `forecast_metadata`. |

## `backtest_oof` — out-of-fold predictions (learned ensembling)

`backtest_oof` stores held-out actuals beside each model's Out-of-Fold (OOF) prediction per backtest fold — the exact evidence learned ensembles such as Non-Negative Least Squares (NNLS), Ridge, and XGBoost train on. It is written whenever `backtest.enabled = true`, partitioned by `forecast_date`, and clustered by `run_id, ts_id`. The table below lists every column.

| Column | Type | Collects |
|--------|------|----------|
| `run_id` | `STRING` | Joins to `run_registry`. |
| `ts_id` | `STRING` | The series. |
| `model_type` | `STRING` | The base model whose OOF prediction this is. |
| `fold_id` | `INT64` | Which backtest fold. |
| `forecast_date` | `DATE` | The held-out date. |
| `y_true` | `FLOAT64` | The actual value (held out of training that fold). |
| `yhat` | `FLOAT64` | The base model's prediction for it, on the arm the run shipped. |
| `yhat_raw` | `FLOAT64` | The model's own output for that date, uncorrected. This is the column the calibration reads: `y_true - yhat_raw` is the residual that both the point-forecast shift and the per-step band are estimated from. |
| `yhat_adjusted` | `FLOAT64` | The corrected arm for that date. |
| `yhat_lower` | `FLOAT64` | Lower bound of the prediction interval for that held-out date. |
| `yhat_upper` | `FLOAT64` | Upper bound of the same interval. |
| `cutoff_date` | `DATE` | The last date the model was allowed to see when it made this prediction — the fold's origin, and the column that identifies a fold across engines. |
| `horizon_step` | `INT64` | How far ahead of `cutoff_date` this row is, counting from 1. |
| `created_at` | `TIMESTAMP` | **Declared, not yet written — NULL today.** The write timestamp; same reasoning as the note under `forecast_metadata`. |
| `ensemble_id` | `STRING` | NULL on a base model's row; the `EnsembleConfig` digest on a blended row. Two ensemble configs scored under one `run_id` stay distinct instead of overwriting each other. |

### Ensembles land here too

An ensemble is a model like any other, so it writes its blended out-of-fold predictions back into
this same table — one row per `(ts_id, fold_id, forecast_date)` under `model_type =
'ensemble_<strategy>'`, with `ensemble_id` set. Only the blended columns are filled: `y_true`,
`yhat`, `cutoff_date` and `horizon_step` carry through from the base rows the blend was computed
from, and `yhat_raw` / `yhat_adjusted` / the two bounds stay NULL, because a weighted combination of
corrected predictions has no separate "uncorrected arm" to report.

The reason this matters is comparability. `v_model_leaderboard_comparable` pools error over rows of
*this* table, so writing blended OOF rows here puts base models and ensembles on one fold, one
pooling rule, and one column.

Two consequences worth knowing. The reads that feed the ensembler filter to the run's base models
(`model_type IN (…)`), so a re-ensemble or a microbatch drain never blends a previous consensus back
into the next one. And every per-horizon query — anything grouping by `horizon_step` — now sees
ensembles alongside the models they were built from.

### Error by how far ahead you asked

`horizon_step` exists so that "how fast does this model decay?" is a `GROUP BY`, not a second run.
A model that is excellent one day out and useless four weeks out has the *same* `wape` in the
leaderboard as one that is mediocre throughout, because the leaderboard averages the whole horizon.
Grouping the OOF rows by `horizon_step` separates them.

It is also the column the interval calibration is built on. A band estimated once for the whole
horizon is the **same width at every step** — as wide one day out as twenty-eight days out. Real
uncertainty grows with distance, so such a band is too wide early and too narrow late, and the late
under-coverage is invisible in a single averaged `coverage` number. Bucketing the out-of-fold
residuals by `horizon_step` is what lets the shipped band widen with distance instead; a run whose
`interval_calibration` says `oof-per-step` has had that done to it. Where it says `in-sample` or
`oof-flat`, the flat-band weakness is still there, and grouping by `horizon_step` shows it
immediately.

### Which fold is this, really

`fold_id` is an ordinal within one series' own backtest plan, and the two engines number from
different anchors. The Python engines count folds back from **each series' own last observation**;
the BigQuery-native path counts back from **one global `MAX(ds)`** across the whole panel. On a
panel where every series ends on the same date those agree exactly. On a ragged panel they do not,
and the disagreement is silent — the same `fold_id` names a different training window on each
engine, so a join on the ordinal pairs nothing and an ensemble quietly blends fewer models than it
claims to.

`cutoff_date` is the fix and the reason both engines now write it: two rows describe comparable
forecasts when the models saw the same history and predicted the same date, which is what the
cutoff says and the ordinal does not. The ensemble joins on `(ts_id, cutoff_date, forecast_date)`.
`fold_id` is still written — it is the ordinal a reader recognises, and it is what
`n_folds_achieved` counts — it is simply not what anything joins on.

---

## The read surface — eleven views

In daily use you rarely query the five raw tables directly. Eleven `CREATE OR REPLACE VIEW` definitions — `5` core operational views and `6` diagnostic and executive Sales and Operations Planning (S&OP) views — form the curated read surface, and every view applies `QUALIFY ROW_NUMBER() = 1` dedupe-on-read. See [running_and_reviewing.md](./running_and_reviewing.md) for the full operator query loop.

### `v_run_summary` — how did each run go, and how efficiently?

`v_run_summary` returns one row per run with scaling metadata (`n_series`, `n_models`, `python_runtime`), the header's `runtime_seconds`, and a **time ledger rolled up from `run_jobs`**. The table below explains each time-ledger column.

| Column | Meaning |
| :--- | :--- |
| `n_jobs` | Job rows in the ledger — one per family that launched, plus `ensemble` when it ran. |
| `longest_job_seconds` | The critical-path job: the widest `started_at → ended_at` bracket. |
| `jobs_seconds` | Every job's bracket added up. Families run in parallel, so this exceeds the run's own wall whenever the Directed Acyclic Graph (DAG) overlapped — the "compute-seconds" view of the run. |
| `jobs_span_seconds` | First job start to last job end — the run's job window. |
| `overhead_seconds` | `jobs_span_seconds − longest_job_seconds`: the wall inside the job window that the slowest family did not account for — the barrier ensemble after the join, the native BigQuery job, family start skew, and under Cloud Composer the scheduler's gaps between tasks. |
| `overhead_fraction` | `overhead_seconds / jobs_span_seconds`. |

Deriving this ledger from `run_jobs` gives identical semantics across every launch surface (whereas `run_registry.runtime_seconds` reflects the launcher's wall under `main.run` vs. the slowest job under Cloud Composer). Three rules keep the math exact:

1. Every term uses the job rows' `started_at` and `ended_at` timestamps so `jobs_span_seconds` always encloses `longest_job_seconds` (`overhead_seconds >= 0`).
2. Only the latest `attempt` per family written after the run header counts, so resuming a run hours later never inflates its ledger with idle time between launches.
3. Repair rows (`family` ending in `_repair`) are excluded so follow-up repairs never stretch the original run's span.

Beside the ledger sit Dataproc Serverless scalars unpacked from `job_telemetry` (`executor_instances`, `executor_cores`, `max_executors`, `executor_memory`, `executor_memory_overhead`, `dcu_milli_seconds`, `runtime_version`) plus the raw `sizing` and `capacity` JSON payloads. The executor columns show what the platform was **told**, while `sizing` records **why** the sizer picked that shape. The per-family runtime and hardware breakdown lives in `v_run_jobs`.

Each family job of a run writes its own `sizing` entry, so the column holds one object per family:

```sql
SELECT
  JSON_VALUE(sizing, '$.deep_learning.plans[0].slot.memory_bytes')  AS dl_slot_memory,
  JSON_VALUE(sizing, '$.deep_learning.profile.provenance.run_id')   AS sized_off_run,
  JSON_VALUE(sizing, '$.statistical.translation.executor_cores')    AS stat_cores
FROM `PROJECT.DATASET.v_run_summary`
WHERE run_id = 'RUN_ID';
```

Three parts per entry: `plans` (the fleet the arithmetic asked for — one per fleet, so a Ray job
records its CPU **and** GPU pools), `translation` (what that became in platform settings, and the
ideals it snapped from — `null` on Ray, which sets task options rather than properties), and
`profile` (the measurements it was sized off, with the provenance naming whose run they came from —
`null` when the run sized from declared config alone). Absent for a run submitted before this
existed, or one that left the platform's own defaults standing.

### `v_run_jobs` — what jobs ran, on what runtime/hardware, and how did each fare?

`v_run_jobs` returns one row per `(run_id, family)` representing the run's executed Directed Acyclic Graph (DAG). Each row exposes the deterministic `job_id`, `attempt`, resolved `runtime` / `spark_mode` / `hardware` / `gpu_type`, platform `system_job_id`, `status`, `started_at` / `ended_at`, `runtime_seconds`, and `failure_reason`.

For Dataproc Serverless and Vertex AI `CustomJob` families, `provision_seconds` and `execute_seconds` split total wall time into capacity startup versus actual model fitting. A long `provision_seconds` beside a short `execute_seconds` is a clear signal to move runtime, region, or machine shape.

The view also unpacks `platform`, `probe_handle`, `capacity` (any region-fallback walk), `device_verdict`, and `device_use` from `job_telemetry`. Filtering `WHERE device_verdict != 'ENGAGED_UTILISED'` immediately surfaces GPU jobs that paid for an idle card ([above](#was-the-accelerator-you-paid-for-actually-used)). Data Compute Unit (DCU) and cluster-shape totals live on `v_run_summary` instead. When a `--force` re-run adds a higher `attempt`, `v_run_jobs` keeps only the latest attempt per `(run_id, family)`.

### `v_model_leaderboard` — which model won, per run?

One row per `(run_id, model_type, ensemble_id)`: `base_model`, `scope_capability`, `training_mode`,
`cov_profile`, `is_univariate`, `covariates_used`, `model_spec_hash`, `borrowed_from_run_id`,
`n_borrowed`, `n_cells`, `n_no_artifact` / `no_artifact_rate` (a model failing every cell shows as
`no_artifact_rate = 1.0`), `median_fit_seconds`, and `mean_wape` / `mean_mae` (plus every registered
metric) where a backtest populated them. The entry point for "is this model or `<base_model>@<tag>`
variant worth keeping" before ensembling, and for auditing which models were borrowed from a prior
snapshot-verified run (`n_borrowed > 0`). Reads only the final rows (`fold_id IS NULL`), so per-fold
metrics don't double-count.

### `v_backtest_coverage` — how much of the panel did each model get scored on?

The question the leaderboard cannot answer, and the one that decides whether its ranking means
anything. A ragged panel does not give every series the same number of folds: `backtest.make_folds`
drops the oldest folds a short series cannot afford. So one model's `mean_wape` might be an average
over ten folds of two thousand series while its neighbour's is an average over one fold of two
hundred — two different questions, printed in the same column.

One row per `(run_id, model_type, ensemble_id, backtest_status, n_folds_achieved)`, with `n_series`
and `series_share` (that cohort's fraction of the model's panel). `backtest_status` is `full`,
`reduced`, `unscored` or `failed`, or NULL where the run never asked for a backtest at all. The
shape is long rather than one wide row per model because the achieved-fold histogram has no fixed
width, and because a wide shape would need a self-join that breaks on the NULL `ensemble_id` every
base model carries.

Read it beside the leaderboard. A model whose panel is mostly `reduced` won on an easier question.

### `v_model_leaderboard_comparable` — which model won, holding the question fixed?

The same ranking as `v_model_leaderboard`, rebuilt so the numbers are comparable across models
rather than merely present. Two differences, and both are the point.

First, it is restricted to the **holdout fold** — the newest one, `MAX(fold_id) OVER (PARTITION BY
run_id)`. Every series that achieved any fold at all achieved that one, because `make_folds` keeps a
survivor's original `fold_id` and drops from the oldest end. The fold is derived from the rows
rather than read from the config on purpose: a view has no config to read.

Second, error is **pooled rather than averaged**: `SUM(|y_true − yhat|) / SUM(|y_true|)` across every series at once. That computes one panel-wide Weighted Absolute Percentage Error (WAPE) instead of averaging per-series WAPEs where a single near-zero series can distort the mean.

Columns: `base_model`, `scope_capability`, `training_mode`, `cov_profile`, `is_univariate`,
`covariates_used`, `model_spec_hash`, `borrowed_from_run_id`, `n_borrowed`, `holdout_fold_id`,
`n_series`, `n_points`, `pooled_wape`, `pooled_mae`, and the `first_forecast_date` /
`last_forecast_date` bounding the window that was scored. Carry `n_series` into any comparison you
draw — equal `n_series` across the rows is the evidence that the models answered the same question,
and unequal `n_series` is itself a finding.

It reads `backtest_oof` rather than `forecast_metadata` because that is the only table holding
per-fold truth; `forecast_metadata` stores one rolled-up row per cell and cannot be restricted to a
fold after the fact. Ensembles appear here beside the base models, because they write their blended
out-of-fold rows into that same table.

### `v_fva_waterfall` — did model complexity earn its keep over naive?

`v_fva_waterfall` returns one row per `(run_id, stage_order, model_type, ensemble_id)` across six ordered Forecast Value Added (FVA) stages:

- `1_baseline_naive` (`naive_*`)
- `2_statistical` (`theta`, `auto_theta`, `holtwinters`, `autoets`, `auto_arima`, `sarimax`, `tbats`, `auto_ces`, `stl_bagging`, `ucm`, `kalman`, `prophet`, `croston`, `fft`, `arima_plus`)
- `3_univariate_ml_dl` (univariate tree, PyTorch, and foundation runs)
- `4_covariate_ml_dl` (covariate-driven `ml`, `deep_learning`, and `vertex_automl` runs)
- `5_ensemble` (`ensemble_*` without reconciliation)
- `6_reconciled` (`*_(bottom_up|top_down|middle_out|ols|wls_struct|wls_var|mint_shrink|mint_nonneg|thief|cross_temporal_mint)` coherent forecasts)

Columns: `run_id`, `stage_order`, `stage_name`, `model_type`, `ensemble_id`, `n_series`, `n_points`, `pooled_wape`, `pooled_mae`, `baseline_model`, `baseline_wape`, `fva_wape_delta`, and `fva_relative_lift_pct` (`100 * (baseline_wape - pooled_wape) / baseline_wape`). Positive `fva_relative_lift_pct` proves the stage beat the run's baseline; negative values flag complexity that hurt holdout accuracy.

### `v_horizon_decay` — how fast do accuracy and interval coverage degrade by lead time?

`v_horizon_decay` returns one row per `(run_id, model_type, ensemble_id, horizon_step)` over deduplicated `backtest_oof` rows. It exposes `n_series`, `n_points`, `pooled_wape`, `pooled_mae`, `signed_bias`, `empirical_coverage` (fraction of actuals inside `[yhat_lower, yhat_upper]`), and `mean_interval_width` so you can compare Day-1 operational accuracy against Week-2 or Week-4 planning horizons without re-running models.

### `v_bias_and_exceptions` — which series need human planner attention right now?

`v_bias_and_exceptions` returns one row per `(run_id, ts_id, model_type, ensemble_id)` to form a series-level planner triage queue. It includes Syntetos–Boylan Classification (`sbc_class`), `cell_status`, `n_oof_points`, `mean_actual`, `mean_forecast`, `signed_bias`, Mean Absolute Deviation (`mad`), Weighted Absolute Percentage Error (`wape`), Mean Absolute Scaled Error (`mase`), `staleness_gap`, Trigg's `tracking_signal` (`SUM(yhat - y_true) / MAD`, flagging persistent drift when `|tracking_signal| > 4.0`), `is_exception`, and `exception_reason` (`CELL_FIT_ERROR`, `CHRONIC_OVER_FORECAST`, `CHRONIC_UNDER_FORECAST`, `WORSE_THAN_NAIVE`, `STALE_REFIT_DRIFT`, or `OK`).

### `v_anomalies` — which historical dates were extreme demand spikes or stockout dips?

`v_anomalies` returns one row per anomalous `(run_id, ts_id, model_type, ensemble_id, forecast_date, fold_id)` in `backtest_oof` where `|residual_zscore| >= 2.5` or `outside_interval = TRUE`. Columns include `y_true`, `yhat`, `yhat_lower`, `yhat_upper`, `residual`, `residual_zscore`, `outside_interval`, and `anomaly_type` (`POSITIVE_SPIKE` or `NEGATIVE_DIP`).

### `v_feature_attributions` — which covariates drove the forecast?

`v_feature_attributions` unifies **Tier 1** global/series driver weights (`forecast_metadata.fit_diagnostics.feature_attributions`, `attribution_scope = 'global_fit'`, `n_horizon_steps = NULL`) and **Tier 2** per-horizon-step local contributions (`forecast_predictions.explanations.attributions`, `attribution_scope = 'horizon_local'`). Each row reports `run_id`, `ts_id`, `model_type`, `attribution_scope`, `feature_name`, `mean_attribution`, `mean_abs_attribution`, and `n_horizon_steps`.

### `v_executive_sop_summary` — one-row executive S&OP scorecard per run

`v_executive_sop_summary` joins all five registry tables into a single executive Sales and Operations Planning (S&OP) row per `run_id`, also accessible in Python through `Registry.sop_summary_df()` and `Forecaster.sop_summary_df()`. Columns include `run_id`, `created_at`, `status`, `source_table`, `n_series`, `n_models`, `runtime_seconds`, `champion_model`, `champion_pooled_wape`, `champion_pooled_mae`, `baseline_wape`, `fva_relative_lift_pct`, `horizon_start_date`, `horizon_end_date`, `total_forecast_units`, `mean_interval_width`, `n_exception_series`, `exception_rate`, and `n_gpu_waste_jobs`.

---

See also: [configuration_reference.md](./configuration_reference.md) (the run *is* the config that
lands in `raw_config`) · [running_and_reviewing.md](./running_and_reviewing.md) (submit, watch, and
review through these views) · [`registry/ddl.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/registry/ddl.py) /
[`registry/views.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/registry/views.py) (the source of truth).
