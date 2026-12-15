# System Validation Smoke Configurations (`configs/smokes/`)

This directory holds **42 numbered smoke configurations** (`01` through `42`) that prove individual axes of the platform on Google Cloud. Each file is a compact, self-contained [`RunConfig`](../../src/scale_forecasting/config.py) targeting a specific compute runtime, hardware fallback, storage format, Directed Acyclic Graph (DAG) orchestration mode, model catalog, backtesting scheme, Hyperparameter Optimization (HPO) mode, covariate tier, or hierarchical reconciliation method.

Every configuration here is verified offline by two automated unit-test tripwires in [`tests/unit/`](../../tests/README.md):
1. **[`test_validation_ledger.py`](../../tests/unit/test_validation_ledger.py)** confirms that every file in `configs/smokes/` has a live row in [`docs/validation.md`](../../docs/validation.md) matching current architecture axes.
2. **[`test_config_coverage.py`](../../tests/unit/test_config_coverage.py)** checks these configurations against every enumerable field on `RunConfig` so no reachable option goes untested.

```mermaid
flowchart TD
    suite["configs/smokes/ (01–42)<br/>42 targeted validation configs"]

    subgraph rt["Runtimes & Hardware (01–10, 16–20, 38–42)"]
        s_spark["Dataproc Spark (01, 03–06, 16)<br/>Serverless & cluster CPU/GPU"]
        s_ray["Ray & BigQuery (02, 07–10, 41)<br/>Vertex/GKE Ray · BQ native · mixed"]
        s_direct["Direct & AutoML (17–20, 38–40, 42)<br/>Vertex · GCE · GKE · AutoML · guards"]
        s_spark --> s_ray --> s_direct
    end

    subgraph dag_sg["Ensembling & DAGs (11–15)"]
        s_ens["Barrier & Microbatch (11–12)<br/>In-run & incremental ensembling"]
        s_store["Storage & Composer (13–15)<br/>Native BQ · 4-family DAG · Airflow"]
        s_ens --> s_store
    end

    subgraph model_sg["Models, Backtesting & Hierarchy (21–37)"]
        s_cat["Catalog & Backtests (21–25, 33–34)<br/>Full catalog · global DL · 4 schemes"]
        s_hpo["HPO & Features (26–31)<br/>Optuna · Fourier · Box-Cox · exog"]
        s_cov["Covariates & Hierarchy (32, 35–37)<br/>3-tier covariates · reconciliation"]
        s_cat --> s_hpo --> s_cov
    end

    suite --> s_spark & s_ens & s_cat
```

---

## Running a Smoke Configuration

Run any smoke file directly through `scale_forecasting.main`, or execute it via [`tests/smokes/smoke_harness.py`](../../tests/smokes/smoke_harness.py) to verify BigQuery registry rows, job statuses, and resource teardown automatically:

```bash
# Preview the execution plan and deterministic run_id offline
uv run python -m scale_forecasting.main --config configs/smokes/14_full_dag.json --dry-run

# Run a single smoke configuration through the end-to-end verification harness
uv run python -m tests.smokes.smoke_harness configs/smokes/01_serverless_cpu.json --force --no-rerun

# Run the Cloud Composer / Airflow end-to-end smoke
uv run python -m tests.smokes.airflow_smoke --config configs/smokes/15_airflow_multi_engine.json
```

---

## Complete Index of Smoke Configurations

### 1. Compute Runtimes & Hardware Routing (`01`–`10`, `16`–`20`, `38`–`42`)

These 20 configurations verify all 7 compute runtimes — Dataproc Spark, Ray, Vertex AI `CustomJob`, Compute Engine (GCE) Single-VM, Google Kubernetes Engine (GKE), Vertex AI AutoML, and BigQuery — plus hardware guards and fallback routing:

| # | File | Series | Surface & Focus |
| :--- | :--- | ---: | :--- |
| `01` | [`01_serverless_cpu.json`](./01_serverless_cpu.json) | 100 | Dataproc Serverless CPU across `statistical` (`theta`, `holtwinters`) and `ml` (`xgboost`) families. |
| `02` | [`02_bq_native.json`](./02_bq_native.json) | 100 | BigQuery SQL-native engine (`arima_plus` and `timesfm`) over BigLake Apache Iceberg. |
| `03` | [`03_serverless_gpu.json`](./03_serverless_gpu.json) | 100 | Dataproc Serverless with L4 GPU executors running `neuralprophet`. |
| `04` | [`04_cluster_cpu.json`](./04_cluster_cpu.json) | 100 | Ephemeral Dataproc GCE CPU cluster (`spark_mode: "cluster"`) with automatic creation and teardown. |
| `05` | [`05_cluster_reuse.json`](./05_cluster_reuse.json) | 100 | Shared ephemeral Dataproc GCE cluster reused across both `statistical` and `ml` families. |
| `06` | [`06_cluster_gpu.json`](./06_cluster_gpu.json) | 100 | Ephemeral Dataproc GCE GPU cluster (`n1-standard-8` + T4) with NVIDIA driver initialization. |
| `07` | [`07_ray_cpu.json`](./07_ray_cpu.json) | 100 | Autoscaling Ray on Vertex AI CPU cluster across `statistical` and `ml` families. |
| `08` | [`08_ray_gpu.json`](./08_ray_gpu.json) | 100 | Ray on Vertex AI with T4 GPU workers and automatic fractional GPU calibration (`gpu_fraction: "auto"`). |
| `09` | [`09_shared_ray.json`](./09_shared_ray.json) | 100 | Shared Ray on Vertex AI cluster hosting three families (`statistical`, `ml`, `deep_learning`) across CPU and GPU pools. |
| `10` | [`10_mixed_runtimes.json`](./10_mixed_runtimes.json) | 100 | Three-runtime fan-out in one run: Spark (`statistical`, `ml`) $\parallel$ Ray GPU (`deep_learning`) $\parallel$ BigQuery (`native`). |
| `16` | [`16_cluster_split_hardware.json`](./16_cluster_split_hardware.json) | 100 | Concurrent ephemeral Dataproc GCE clusters with split hardware: CPU cluster for `statistical` $\parallel$ GPU cluster for `deep_learning`. |
| `17` | [`17_gpu_absent_serverless.json`](./17_gpu_absent_serverless.json) | 6 | Per-family `hardware: "gpu"` (`L4`) on Dataproc Serverless when top-level `compute.use_gpu` is omitted. |
| `18` | [`18_gpu_absent_cluster.json`](./18_gpu_absent_cluster.json) | 6 | Per-family `hardware: "gpu"` (`T4`) on Dataproc GCE Cluster when top-level `compute.use_gpu` is omitted. |
| `19` | [`19_gpu_absent_ray.json`](./19_gpu_absent_ray.json) | 6 | Per-family `hardware: "gpu"` (`T4`) on Ray on Vertex AI when top-level `compute.use_gpu` is omitted. |
| `20` | [`20_gpu_intent_cpu_family.json`](./20_gpu_intent_cpu_family.json) | 100 | Explicit per-family `hardware: "cpu"` override on `deep_learning` when top-level `use_gpu: true` is set. |
| `38` | [`38_vertex_custom_job.json`](./38_vertex_custom_job.json) | 20 | Serverless Vertex AI `CustomJob` (`python_runtime: "vertex"`) across `statistical`, `ml`, and `deep_learning` families plus `ensemble`. |
| `39` | [`39_gce_single_vm.json`](./39_gce_single_vm.json) | 20 | Direct GCE Single-VM (`python_runtime: "gce"`) across `statistical`, `ml`, and `deep_learning` families plus `ensemble` with triple-redundant VM teardown. |
| `40` | [`40_gke_indexed_job.json`](./40_gke_indexed_job.json) | 20 | GKE Indexed Job (`gke_mode: "job"`, 2-pod `statistical` sharding) across `statistical`, `ml`, and `deep_learning` with hierarchical reconciliation and `ensemble`. |
| `41` | [`41_gke_ray.json`](./41_gke_ray.json) | 20 | Ray on GKE (`gke_mode: "ray"` / `ray_mode: "gke"`) across `statistical`, `ml`, and `deep_learning` families plus `ensemble`. |
| `42` | [`42_vertex_automl_tabular_workflow.json`](./42_vertex_automl_tabular_workflow.json) | 20 | Vertex AI AutoML Tabular Workflow (`vertex_tide`) $\parallel$ `xgboost` on `vertex` $\parallel$ `arima_plus` with 3-tier covariates, explainability, and `ensemble`. |

### 2. Ensembling, Storage Formats & Orchestration (`11`–`15`)

These five configurations validate barrier vs. microbatch ensembling, native vs. Iceberg BigQuery tables, full multi-family DAG execution, and Cloud Composer 3 orchestration:

| # | File | Series | Surface & Focus |
| :--- | :--- | ---: | :--- |
| `11` | [`11_ensemble_barrier.json`](./11_ensemble_barrier.json) | 100 | Multi-engine run (`theta`, `holtwinters`, `arima_plus`, `timesfm`) with `trigger: "barrier"` ensembling (`mean`, `inverse_error`, `nnls`). |
| `12` | [`12_ensemble_microbatch.json`](./12_ensemble_microbatch.json) | 100 | Incremental `trigger: "microbatch"` ensembling that re-blends as each model family finishes. |
| `13` | [`13_native_format.json`](./13_native_format.json) | 100 | Reads from native BigQuery (`source_series_native`) instead of Apache Iceberg across Spark and BigQuery ML. |
| `14` | [`14_full_dag.json`](./14_full_dag.json) | 100 | Full 4-family DAG (`statistical`, `ml`, `deep_learning`, `native`) with `microbatch` ensembling across Spark, Ray GPU, and BigQuery. |
| `15` | [`15_airflow_multi_engine.json`](./15_airflow_multi_engine.json) | 200 | End-to-end Cloud Composer 3 (Airflow) DAG execution across Spark, Ray GPU, BigQuery, and `microbatch` ensembling. |

### 3. Model Catalogue, Backtesting, HPO, Tiered Covariates & Hierarchical Reconciliation (`21`–`37`)

These 17 configurations validate the expanded statistical, ML, and deep learning catalogs, rolling-origin backtesting schemes, Optuna HPO, feature engineering, 3-tier covariates, and Forecasting: Principles and Practice, 3rd ed. (FPP3) hierarchical reconciliation:

| # | File | Series | Surface & Focus |
| :--- | :--- | ---: | :--- |
| `21` | [`21_full_catalogue.json`](./21_full_catalogue.json) | 50 | Exercises core models and six ensemble strategies (`mean`, `median`, `inverse_error`, `nnls`, `ridge`, `xgb`) in a single run. |
| `22` | [`22_backtest_sliding_overlap.json`](./22_backtest_sliding_overlap.json) | 20 | Tests `backtest.scheme: "sliding"` with a fixed `window`, embargo `gap`, and `short_series: "overlap"`. |
| `23` | [`23_backtest_frozen_shrink.json`](./23_backtest_frozen_shrink.json) | 20 | Tests `backtest.scheme: "expanding_frozen"` (structure fixed on fold 0, parameters refit) and `short_series: "shrink_train"`. |
| `24` | [`24_backtest_stale.json`](./24_backtest_stale.json) | 20 | Tests `backtest.scheme: "expanding_stale"` (fit once on fold 0, score later folds without refitting) and `short_series: "drop_folds"`. |
| `25` | [`25_backtest_skip.json`](./25_backtest_skip.json) | 20 | Tests `backtest.short_series: "skip"` so short series bypass backtest scoring while still producing horizon forecasts. |
| `26` | [`26_hpo_fleetwide.json`](./26_hpo_fleetwide.json) | 50 | Optuna HPO with `granularity: "fleetwide"` tuning one shared parameter set per model on a stratified series sample. |
| `27` | [`27_hpo_per_series.json`](./27_hpo_per_series.json) | 50 | Optuna HPO with `granularity: "per_series"` running an independent Optuna study inside every `(series, model)` cell. |
| `28` | [`28_features_off.json`](./28_features_off.json) | 50 | Control baseline for feature engineering across six feature-consuming models (`prophet`, `sarimax`, `ucm`, `regression_lags`, `lightgbm`, `xgboost`). |
| `29` | [`29_features_on.json`](./29_features_on.json) | 50 | Enables `fourier: true`, `level_shift: true`, `exog: ["is_holiday"]`, and lagged holidays against the `28` baseline. |
| `30` | [`30_features_boxcox.json`](./30_features_boxcox.json) | 50 | Tests `features.transform: "boxcox"` against the `28` baseline, verifying per-cell positivity checks (`CONFIG_REPAIRABLE` on non-positive series). |
| `31` | [`31_features_exog.json`](./31_features_exog.json) | 50 | Tests unlagged exogenous covariates (`features.exog: ["is_holiday"]`) across six covariate-aware models. |
| `32` | [`32_covariates_three_tier.json`](./32_covariates_three_tier.json) | 50 | Three-tier covariates (`static_covariates`, `future_covariates`, `past_covariates`) across statistical (`prophet`, `sarimax`, `ucm`) and ML (`regression_lags`, `random_forest`, `lightgbm`, `xgboost`, `catboost`) models. |
| `33` | [`33_expanded_stats_ml.json`](./33_expanded_stats_ml.json) | 25 | Expanded statistical and ML catalog (`auto_arima`, `auto_ces`, `auto_theta`, `tbats`, `fft`, `kalman`, `random_forest`, `catboost`) on Dataproc Serverless plus `ensemble`. |
| `34` | [`34_global_hybrid_dl.json`](./34_global_hybrid_dl.json) | 20 | Deep learning `global`, `hybrid`, and `local` training modes (`tide`, `tft`, `tsmixer`, `patchtst`, `neuralprophet`) with 3-tier covariates. |
| `35` | [`35_hierarchy_reconciliation.json`](./35_hierarchy_reconciliation.json) | 40 | FPP3 hierarchical and grouped forecast reconciliation across seven spatial methods (`bottom_up`, `top_down`, `middle_out`, `ols`, `wls_struct`, `wls_var`, `mint_shrink`). |
| `36` | [`36_covariate_fallback_multi_runtime.json`](./36_covariate_fallback_multi_runtime.json) | 24 | Mixed covariate support (`on_unsupported_covariates: "fallback"`) across eight models in four families plus `ensemble`. |
| `37` | [`37_hierarchy_covariates_ensemble.json`](./37_hierarchy_covariates_ensemble.json) | 24 | Joint 3-tier covariates, hierarchical reconciliation (`bottom_up`, `wls_struct`, `mint_shrink`), and stacked ensembling (`mean`, `inverse_error`, `nnls`). |

---

## Reference Links

- **Smoke harness runbook:** [`docs/smoke_testing.md`](../../docs/smoke_testing.md)
- **System validation ledger:** [`docs/validation.md`](../../docs/validation.md)
- **Offline smoke config tests:** [`tests/smokes/test_smoke_configs.py`](../../tests/smokes/test_smoke_configs.py)
