# Run Configurations (`configs/`)

This directory holds **21 demo and benchmark configurations** plus one regional infrastructure fallback policy ([`compute_fallback.json`](./compute_fallback.json)). In `scale-forecasting`, a single JSON file is the complete experiment record: it declares the source table, target models, per-family compute runtimes, backtesting and calibration rules, and ensemble blending strategies.

When loaded through [`RunConfig`](../src/scale_forecasting/config.py), the platform hashes semantic inputs into a deterministic `<slug>-<12hex>` `run_id`, builds a parallel per-family Directed Acyclic Graph (DAG), and stores the verbatim JSON in `run_registry.raw_config`.

```mermaid
flowchart TD
    json["1. JSON Config File<br/>(configs/*.json)"]
    cfg["2. RunConfig Validation<br/>(Pydantic schema & cross-field rules)"]
    id["3. Deterministic run_id<br/>({run_name}-{12-char digest})"]
    dag["4. Family Execution DAG<br/>(plan_dag)"]

    subgraph jobs["5. Parallel Per-Family Jobs"]
        cpu_fam["statistical & ml families<br/>(Spark · Ray · Vertex · GCE · GKE)"]
        dl_fam["deep_learning & automl<br/>(Ray · Vertex · GCE · GKE · AutoML)"]
        nat_fam["native family<br/>(BigQuery SQL)"]
    end

    ens["6. Ensemble Node<br/>(barrier or microbatch)"]

    json --> cfg --> id --> dag
    dag --> cpu_fam & dl_fam & nat_fam
    cpu_fam & dl_fam & nat_fam --> ens
```

---

## Quick Usage

### From the CLI

Preview the planned DAG and `run_id` offline, check live quotas, or execute a configuration directly from the terminal:

```bash
# 1. Preview the resolved execution DAG, run_id, and per-family launch commands (offline, no spend)
uv run python -m scale_forecasting.main --config configs/per_family_runtimes_demo.json --dry-run

# 2. Run a preflight feasibility check against the live source table and regional quotas
uv run python -m scale_forecasting.main --config configs/explode_100k.json --feasibility

# 3. Execute the run end-to-end
uv run python -m scale_forecasting.main --config configs/mixed_demo.json
```

### From Python (`Forecaster` SDK)

Load any JSON configuration through `Forecaster.from_file()` to dry-run, execute, and review results in Python:

```python
import scale_forecasting as sf

# 1. Load from file
fc = sf.Forecaster.from_file("configs/ensemble_demo.json")

# 2. Inspect the planned execution DAG and deterministic run_id
dry_run = fc.dry_run()
print(f"Planned Run ID : {dry_run.run_id}")
print(
    f"Total Fits     : {dry_run.fanout.n_series} series × {len(dry_run.python_models) + len(dry_run.bq_models)} models"
)

# 3. Launch and wait for completion
result = fc.run()

# 4. Inspect leaderboard, metric distributions, and ensemble lift
review = sf.review_run(result.run_id)
sf.plot_leaderboard(review)
```

---

## Recommended Recipes (Where Do I Start?)

Start with these six curated configurations to evaluate `scale-forecasting` from a quick hybrid run up to 100,000-series benchmarks:

| Recipe | Config File | Scale | Runtimes | What It Proves |
| :--- | :--- | :--- | :--- | :--- |
| **0. Forecaster Showcase** | [`configs/forecaster_showcase.json`](./forecaster_showcase.json) | 25 series | Spark + BigQuery ML + `DataAgent` | End-to-end practitioner walkthrough across six models with `inverse_error` and Non-Negative Least Squares (`nnls`) ensembles, prior-run cell borrowing, and automatic BigQuery `DataAgent` sync. |
| **1. Quickstart Evaluation** | [`configs/ensemble_demo.json`](./ensemble_demo.json) | 10 series | Spark $\parallel$ BigQuery ML | Fast multi-engine run pairing Spark Python models, BigQuery SQL models, and stacked ensembling in under two minutes. |
| **2. Multi-Family Hybrid** | [`configs/per_family_runtimes_demo.json`](./per_family_runtimes_demo.json) | 50 series | Spark + Ray GPU + BigQuery | Routes statistical models to Spark, deep learning to Ray GPU, and native models to BigQuery SQL under one `run_id`. |
| **3. High-Throughput 100k Benchmark** | [`configs/explode_100k.json`](./explode_100k.json) | 100,000 series | Dataproc Spark Serverless | Enterprise benchmark across 100,000 series and four models (400,000 cells) with dynamic executor autoscaling. |
| **4. Cloud Engine Parity Benchmark** | [`configs/ray_100k.json`](./ray_100k.json) | 100,000 series | Ray on Vertex AI | Full 100,000-series Ray counterpart to `explode_100k.json` for wall-clock throughput and numerical parity comparisons. |
| **5. Fractional GPU Deep Learning** | [`configs/ray_gpu_demo.json`](./ray_gpu_demo.json) | 6 series | Ray on Vertex AI (T4 GPU) | Proves fractional GPU packing (`gpu_fraction: "auto"`) for `NeuralProphet` without reserving a full GPU per series. |

### 1. Interactive & Demo Configs

These 12 compact configurations back the [interactive notebooks](../notebooks/README.md) and quickstart guides to illustrate individual runtimes, Compute Engine (GCE) and Google Kubernetes Engine (GKE) jobs, and repair flows:

| File | Series | Models | Runtimes Exercised | Purpose |
| :--- | ---: | :--- | :--- | :--- |
| [`forecaster_showcase.json`](./forecaster_showcase.json) | 25 | `naive_seasonal`, `holtwinters`, `theta`, `lightgbm`, `arima_plus`, `timesfm` | Spark + BigQuery + Ensemble + `DataAgent` | Curated hybrid showcase backing [`docs/showcase.md`](../docs/showcase.md) with three future covariates, 2-fold backtesting, stacked ensembles, cell borrowing, and `DataAgent` refresh. |
| [`explode_demo.json`](./explode_demo.json) | 10 | `theta`, `holtwinters`, `sarimax`, `xgboost` | Spark Serverless (CPU) | Fast Spark cross-join fan-out demo with model artifact persistence (`persist_models: true`). |
| [`bq_native_demo.json`](./bq_native_demo.json) | 100 | `arima_plus`, `timesfm` | BigQuery SQL | Pure SQL-native forecasting with zero Python compute provisioning. |
| [`mixed_demo.json`](./mixed_demo.json) | 10 | `theta`, `arima_plus`, `timesfm` | Spark $\parallel$ BigQuery | Minimal multi-engine run pairing a Python model with BigQuery native models. |
| [`ensemble_demo.json`](./ensemble_demo.json) | 10 | `theta`, `arima_plus`, `timesfm` | Spark $\parallel$ BigQuery + Ensemble | Multi-engine run combining calculated (`mean`, `median`, `inverse_error`) and learned (`nnls`) ensembles. |
| [`ray_cpu_demo.json`](./ray_cpu_demo.json) | 6 | `theta`, `holtwinters`, `arima_plus`, `timesfm` | Ray CPU $\parallel$ BigQuery | Quick Ray-on-Vertex CPU run alongside BigQuery native models. |
| [`ray_gpu_demo.json`](./ray_gpu_demo.json) | 6 | `neuralprophet`, `theta`, `arima_plus`, `timesfm` | Ray GPU + CPU $\parallel$ BigQuery | Demonstrates fractional GPU packing (`gpu_fraction: "auto"`) for `neuralprophet` on Vertex AI T4 accelerators. |
| [`gke_demo.json`](./gke_demo.json) | 6 | `theta`, `holtwinters`, `arima_plus`, `timesfm` | GKE Indexed Job $\parallel$ BigQuery | Quick GKE (`gke_mode: "job"`) CPU run paired with BigQuery native models. |
| [`per_family_runtimes_demo.json`](./per_family_runtimes_demo.json) | 50 | `theta`, `holtwinters`, `xgboost`, `neuralprophet`, `arima_plus` | Spark CPU + Ray GPU + BigQuery | Routes `statistical` and `ml` to Spark Serverless, `deep_learning` to Ray GPU, and `native` to BigQuery in one run. |
| [`per_family_runtimes_cpu_demo.json`](./per_family_runtimes_cpu_demo.json) | 50 | `theta`, `holtwinters`, `xgboost`, `neuralprophet`, `arima_plus` | Spark CPU + Ray CPU + BigQuery | Quota-free CPU twin of `per_family_runtimes_demo.json` running `neuralprophet` on Ray CPU workers. |
| [`repair_demo.json`](./repair_demo.json) | 3,000 | `theta`, `holtwinters`, `xgboost` | Spark Serverless (CPU) | Medium-scale multi-family run used to demonstrate run inspection, cancellation, and cell-level repair (`--retry`). |
| [`repair_retry_demo.json`](./repair_retry_demo.json) | 300 | `theta`, `holtwinters`, `xgboost` | Spark Serverless (CPU) | Compact 300-series target for testing automated `--with-retry` and `Forecaster.retry()` recovery workflows. |

### 2. Scale Benchmarks (10k – 100k Series)

These five fleet-scale configurations drive throughput benchmarks reviewed in [`notebooks/10_registry_operations_and_scale.ipynb`](../notebooks/10_registry_operations_and_scale.ipynb) and [`docs/quota_and_scale.md`](../docs/quota_and_scale.md):

| File | Series | Models | Runtimes Exercised | Purpose |
| :--- | ---: | :--- | :--- | :--- |
| [`ray_autoscale_demo.json`](./ray_autoscale_demo.json) | 10,000 | `theta`, `holtwinters`, `sarimax` | Ray CPU (1–8 nodes) | 10,000-series statistical benchmark on an autoscaling Ray-on-Vertex cluster with multi-region fallback. |
| [`all_families_10k.json`](./all_families_10k.json) | 10,000 | `theta`, `holtwinters`, `sarimax`, `xgboost`, `neuralprophet`, `arima_plus`, `timesfm` | Ray (CPU + T4 GPU) $\parallel$ BigQuery | Four model families at 10,000-series scale with automatic fractional GPU calibration and calculated plus learned ensembles. |
| [`all_families_10k_full.json`](./all_families_10k_full.json) | 10,000 | `theta`, `holtwinters`, `sarimax`, `xgboost`, `neuralprophet`, `arima_plus`, `timesfm` | Ray (CPU + T4 GPU) $\parallel$ BigQuery | Full-featured 10,000-series benchmark adding US holidays, `log1p` transform, model persistence, and `xgb` stacking. |
| [`explode_100k.json`](./explode_100k.json) | 100,000 | `theta`, `holtwinters`, `sarimax`, `xgboost` | Spark Serverless (CPU) | Full 100,000-series benchmark across `statistical` and `ml` families on Dataproc Serverless (`max_executors: 20`). |
| [`ray_100k.json`](./ray_100k.json) | 100,000 | `theta`, `holtwinters`, `sarimax`, `xgboost` | Ray CPU (1–20 nodes) | Full 100,000-series Ray counterpart to `explode_100k.json` for cross-engine accuracy and throughput comparison. |

### 3. Controlled CPU vs. GPU A/B Comparisons

These four paired configurations hold data, random seeds, and hyperparameters constant while varying only the hardware target (`cpu` vs. `gpu`):

| File Pair | Series | Surface | Purpose |
| :--- | ---: | :--- | :--- |
| [`neuralprophet_ab_cpu.json`](./neuralprophet_ab_cpu.json) & [`neuralprophet_ab_gpu.json`](./neuralprophet_ab_gpu.json) | 10,000 | Ray on Vertex AI | Compares `neuralprophet` throughput, cost, and accuracy on 12 CPU workers vs. 12 T4 GPU workers (`gpu_fraction: 0.125`). |
| [`neuralprophet_ab_cluster_cpu.json`](./neuralprophet_ab_cluster_cpu.json) & [`neuralprophet_ab_cluster_gpu.json`](./neuralprophet_ab_cluster_gpu.json) | 3,000 | Dataproc GCE Cluster | Compares `neuralprophet` on an ephemeral 4-worker CPU Dataproc cluster vs. a 4-worker T4 GPU Dataproc cluster. |

### 4. Infrastructure Fallback Policy (`compute_fallback.json`)

- **[`compute_fallback.json`](./compute_fallback.json)** is not a `RunConfig` file; it is the ordered regional, zone, and accelerator fallback table consumed by [`compute_fallback.py`](../src/scale_forecasting/compute_fallback.py) when you pass `--compute-fallback configs/compute_fallback.json` during a primary-region stockout or quota limit.

---

## Smoke Configuration Suite (`configs/smokes/`)

The **[`configs/smokes/`](./smokes/README.md)** subdirectory contains **42 numbered smoke configurations** (`01` through `42`) exercising all 7 runtimes (`spark`, `ray`, `vertex`, `gce`, `gke`, `vertex_automl`, and `bigquery`), hardware modes, backtest schemes, Hyperparameter Optimization (HPO) modes, feature transforms, covariate tiers, hierarchical reconciliation methods, and ensemble strategies. See **[`configs/smokes/README.md`](./smokes/README.md)** for the full index.

---

## Reference Links

- **Every configuration field, type, and default:** [`docs/configuration_reference.md`](../docs/configuration_reference.md)
- **Pydantic schema source:** [`src/scale_forecasting/config.py`](../src/scale_forecasting/config.py)
- **Live validation results for every shipped config:** [`docs/validation.md`](../docs/validation.md)
