# Interactive Notebooks (`notebooks/`)

This directory holds **13 hands-on Jupyter notebooks** (`00` through `12`) that walk through `scale-forecasting` end to end. The curriculum progresses from offline local prototyping across all **37 models** and **21 metrics** to distributed cloud execution across all **7 runtimes** — BigQuery ML, Compute Engine (GCE), Vertex AI, Google Kubernetes Engine (GKE), Dataproc Spark, Ray, and Vertex AI AutoML — plus covariates, similarity, 9-method hierarchical reconciliation, prescriptive optimization, and conversational BigQuery analytics.

```mermaid
flowchart TD
    subgraph Part1["1. Local Sandbox & Extensibility (Zero Cloud Setup)"]
        NB00["00_model_playground.ipynb<br/>37 Models · 21 Metrics · Workbench<br/>Similarity · Causal · Optimization"]
        NB11["11_auto_forecaster_and_autofocus.ipynb<br/>Glass-Box Auto-Forecaster · 4 Tiers<br/>autofocus · evolve · 20 DGPs"]
        NB09["09_custom_models_and_metrics.ipynb<br/>1-File BaseModel & BaseMetric<br/>Zero-Rebuild Dynamic Shipping"]
    end

    subgraph Part2["2. Cloud Runtimes & Distributed Engines"]
        NB01["01_bigquery_native_sql.ipynb<br/>BigQuery ML: ARIMA_PLUS,<br/>XREG & TimesFM 2.5/3.0"]
        NB02["02_vertex_and_gce_vms.ipynb<br/>GCE Single-VM, Vertex AI &<br/>GKE Indexed Jobs (CPU/GPU)"]
        NB03["03_spark_serverless_and_connect.ipynb<br/>Dataproc Serverless, Cluster<br/>& Spark Connect"]
        NB04["04_ray_on_vertex_gpu.ipynb<br/>Ray on Vertex AI & GKE<br/>Fractional GPU Packing"]
        NB01 --> NB03
        NB02 --> NB04
    end

    subgraph Part3["3. Covariates, Hierarchy, HPO & Ensembles"]
        NB05["05_covariates_and_global_models.ipynb<br/>3-Tier Covariates · @monotone<br/>DML Elasticity · Similarity"]
        NB06["06_hierarchical_reconciliation.ipynb<br/>Spatial, THieF & Simplex Rollups<br/>Goal-Seek QP · Pre-Packs"]
        NB07["07_hpo_backtesting_and_ensembles.ipynb<br/>Optuna HPO · In-Run, Post-Run<br/>& Cross-Run Ensembling"]
    end

    subgraph Part4["4. Master Multi-Family DAG & Registry Ops"]
        NB08["08_multi_engine_master_workflow.ipynb<br/>Multi-Family DAG · Stacked Ensembles<br/>ACI · Copula VaR/CVaR · MILP"]
        NB10["10_registry_operations_and_scale.ipynb<br/>Registry Doctor · 11 Views · Composer<br/>Knowledge Catalog & DataAgent"]
        NB12["12_conversational_analytics_and_knowledge_catalog.ipynb<br/>INFORMATION_SCHEMA · 44 Glossary Terms<br/>32 Golden Queries · DataAgent & MCP"]
    end

    Part1 --> Part2 --> Part3 --> Part4
```

---

## Thirteen Focused & Combination Workflow Notebooks

Every cloud workflow notebook (`01`–`08`) follows the same 5-act practitioner arc so you build one repeatable habit across runtimes:
1. **Setup & Architecture Context:** Environment bootstrap, `Settings.resolve()`, and visual architecture map.
2. **Configure & Explain Plan:** Author a `RunConfig` and preview the execution Directed Acyclic Graph (DAG) via `forecaster.explain()`.
3. **Launch & Monitor Live:** Run asynchronously with live progress bars and infrastructure probes via `forecaster.run_live()`.
4. **Retrieve & Review Results:** Inspect leaderboards, metric distributions, cohort health, job telemetry, and feature attributions.
5. **Deep Dive & Prescriptive Action:** Apply forecast decomposition, interval calibration, post-run or cross-run ensembling, causal guardrails, hierarchical reconciliation, uncertainty quantification, or Mixed-Integer Linear Program (MILP) decision solvers.

### 1. Foundations, Local Prototyping & Extensibility (Zero Cloud Setup)

Start here to explore the full offline library — models, metrics, synthetic Data-Generating Process (DGP) benchmarks, automated config compilation, and custom plugins — without Google Cloud credentials:

| Notebook | Target Environment | What You Will Learn |
| :--- | :--- | :--- |
| [`00_model_playground.ipynb`](./00_model_playground.ipynb) | Local Python (Offline) | Explore all **37 models** and **21 metrics** offline with rolling-origin backtesting and feature attributions. Walk through Forecast Value Added (FVA), Double Machine Learning (DML) elasticity, 9-method reconciliation, 7-lens similarity, Adaptive Conformal Inference (ACI), copula tail risk, retail MILP solvers, and offline Sales and Operations Planning Q&A. |
| [`09_custom_models_and_metrics.ipynb`](./09_custom_models_and_metrics.ipynb) | Local Python (Offline) | Author a 1-file `BaseModel` subclass (`@register`) and custom `BaseMetric`, verify both inside `run_model()` and `bakeoff()`, and inspect automatic BigQuery schema migration (`render_migrations`) and zero-rebuild `src.zip` delivery. |
| [`11_auto_forecaster_and_autofocus.ipynb`](./11_auto_forecaster_and_autofocus.ipynb) | Local Python (Offline) | Benchmark across the **20-panel Synthetic DGP Bank**, compile Glass-Box configs across four exposure tiers via `Forecaster.build_config()`, predict wall-clock cost across all **7 runtimes**, run closed-loop `Forecaster.auto(autofocus=True)` with white-noise early stopping, and run evolutionary super-ensembling (`Forecaster.evolve()`) with future-leakage verification. |

---

### 2. Cloud Runtimes & Distributed Engines

Use these four notebooks to compare execution mechanics, latency, and direct engine embedding across every Google Cloud compute surface:

| Notebook | Target Environment | What You Will Learn |
| :--- | :--- | :--- |
| [`01_bigquery_native_sql.ipynb`](./01_bigquery_native_sql.ipynb) | Serverless BigQuery ML | Run `arima_plus`, `arima_plus_xreg` (with `ML.EXPLAIN_FORECAST`), and `timesfm` (`TimesFM 2.5` univariate vs. `TimesFM 3.0` multivariate) directly in BigQuery SQL with zero cluster provisioning, then evaluate Covariate FVA, anomaly/change-point detection, and $(s, S)$ inventory policies. |
| [`02_vertex_and_gce_vms.ipynb`](./02_vertex_and_gce_vms.ipynb) | GCE Single-VM, Vertex AI & GKE Indexed Jobs | Compare all three direct container runtimes backed by `vertex_engine.py`: ephemeral GCE Single-VM with triple-redundant teardown, multi-worker Vertex AI `CustomJob`, and GKE Indexed Jobs (`gke_mode="job"`) with per-model GPU pod expansion and Two-Tier Feature Attributions. |
| [`03_spark_serverless_and_connect.ipynb`](./03_spark_serverless_and_connect.ipynb) | Dataproc Spark (`serverless` / `cluster` / `connect`) | Run Arrow-backed `groupBy(bucket).applyInPandas` fan-out on Dataproc Serverless alongside BigQuery SQL, compare Dataproc Standard Clusters and interactive Spark Connect (`DataprocSparkSession`), and embed `spark_io.run_group()` directly. |
| [`04_ray_on_vertex_gpu.ipynb`](./04_ray_on_vertex_gpu.ipynb) | Ray on Vertex AI & Ray on GKE (CPU & GPU) | Provision autoscaling Ray clusters on Vertex AI or GKE (`ray_mode="gke"`), pack PyTorch deep learning tasks fractionally onto GPUs (`gpu_fraction=0.25`), compare `local`, `global`, and `hybrid` training regimes, and embed `ray_io.chunk_cells()`. |

---

### 3. Advanced Modeling — Covariates, Hierarchy, HPO & Cross-Run Ensembles

These three notebooks cover multi-tier exogenous features, causal constraints, time-series similarity, coherent reconciliation, Hyperparameter Optimization (HPO), and cross-run stacking:

| Notebook | Target Environment | What You Will Learn |
| :--- | :--- | :--- |
| [`05_covariates_and_global_models.ipynb`](./05_covariates_and_global_models.ipynb) | Vertex AI / Spark + Exog Table | Wire all 3 covariate tiers (`static`, `future`, `past`) into global deep learning and tree models with TreeSHAP attributions. Enforce `@monotone` sign guardrails, measure DML price/promo elasticity, run moving-holiday windows and margin/inventory scenarios, and apply 7-lens similarity (`@similarity_global`, substitutes, emerging trends, and similarity-synthesized hierarchies). |
| [`06_hierarchical_reconciliation.ipynb`](./06_hierarchical_reconciliation.ipynb) | Vertex AI / GCE / Spark + Hierarchy | Reconcile `region` $\rightarrow$ `category` $\rightarrow$ `ts_id` trees via `bottom_up`, `wls_struct`, `mint_shrink`, and simultaneous `cross_temporal_mint` (THieF), forecast compositional market shares with `@transform_ilr`/`@transform_clr`, allocate top-down targets via constrained Goal-Seek Quadratic Program (QP), and optimize pre-packs, assortments, and store rebalancing. |
| [`07_hpo_backtesting_and_ensembles.ipynb`](./07_hpo_backtesting_and_ensembles.ipynb) | BigQuery + Vertex AI | Tune models with Optuna HPO (`forecaster.best_params_df()`), audit backtest cohort coverage, run in-run ensembles, add stacked strategies post-run via `reensemble()`, combine base models across separate runs with `ensemble_runs()` or `Forecaster.evolve()`, and plot learned stacking weights. |

---

### 4. Master Multi-Family Workflow, Registry Operations & Conversational Analytics

These three notebooks combine all model families into one production DAG, exercise Day-2 BigQuery registry operations, and connect Knowledge Catalog with stateful conversational analytics:

| Notebook | Target Environment | What You Will Learn |
| :--- | :--- | :--- |
| [`08_multi_engine_master_workflow.ipynb`](./08_multi_engine_master_workflow.ipynb) | Spark $\parallel$ Vertex / GKE / AutoML $\parallel$ BigQuery | Dispatch active model families (`statistical`, `ml`, `deep_learning` including `[models-foundation]` `chronos_bolt`, and `native`) concurrently across their optimal runtimes into a stacked ensemble, then run online ACI, copula Value at Risk (VaR) / Conditional Value at Risk (CVaR), portfolio inventory, and retail clearance, contract, assortment, pre-pack, and rebalancing solvers. |
| [`10_registry_operations_and_scale.ipynb`](./10_registry_operations_and_scale.ipynb) | BigQuery Registry, Ops & `DataAgent` | Run zero-SQL registry health audits (`reg.doctor()`, `reg.sop_summary_df()`), reattach to historical runs, preview Day-2 repair verbs (`retry`, `settle`, `cancel`), test all **5 launch pathways** including Cloud Composer 3, review 100,000-series benchmarks in [Quota & Scale](../quota_and_scale.md), and run check-and-run Knowledge Catalog + `DataAgent` Q&A. |
| [`12_conversational_analytics_and_knowledge_catalog.ipynb`](./12_conversational_analytics_and_knowledge_catalog.ipynb) | BigQuery Views, Knowledge Catalog & `DataAgent` | Audit `INFORMATION_SCHEMA` metadata coverage across all **16** canonical registry tables and views, query the **11 analytical SQL views**, sync the **44-term Knowledge Catalog Business Glossary** and **32 Golden SQL queries**, run 4-turn stateful `DataAgent` conversations, and verify Model Context Protocol (MCP) `ask_forecast_registry` parity. |

---

## How to Run the Notebooks

### Option 1: 1-Click in Google Cloud Colab Enterprise (Recommended)

When you deploy via Terraform (`create_colab_runtimes = true`, enabled by default), the **`sf-main`** Python 3.11 runtime template comes pre-configured with all required `SF_*` environment variables (`SF_PROJECT_ID`, `SF_DATASET_ID`, `SF_CONNECTION`, `SF_WAREHOUSE_URI`, `SF_CODE_BUCKET`, `SF_CONTAINER_IMAGE`, `SF_COMPUTE_SA`, `SF_SUBNETWORK_URI`).

1. Open any notebook and click the **Run in Colab Enterprise** badge at the top.
2. Select the **`sf-main`** runtime template.
3. Click **Run all** — the bootstrap cell installs locked dependencies from `uv.lock` automatically.

---

### Option 2: Local Jupyter / VS Code

1. Install the pinned environment and register the Jupyter kernel:
   ```bash
   uv sync --all-extras
   uv run python -m ipykernel install --user --name scale-forecasting
   ```
2. Export your deployment's environment variables (not required for offline notebooks `00`, `09`, or `11`):
   ```bash
   eval "$(cd terraform/main && terraform output -raw sf_env_exports)"
   ```
3. Open any notebook in your IDE and select the `scale-forecasting` kernel.

---

## Automated Verification

All **13 notebooks** are verified end to end using the headless acceptance runner:

```bash
uv run python -m scale_forecasting.notebook_acceptance --tier all
```

For technical details on all **7 cloud compute runtimes** and 4-tier scaling, see [`docs/runtimes_reference.md`](../runtimes_reference.md). For Colab Enterprise runtime templates and interpreter settings, see [`docs/notebook_runtimes.md`](../notebook_runtimes.md).
