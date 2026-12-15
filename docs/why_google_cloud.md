# Why Google Cloud for forecasting at any scale

Forecasting teams often hit a wall when moving from a laptop prototype to production: data has to be exported out of the warehouse, separate teams manage separate clusters, and idle GPU nodes quietly burn budget. `scale-forecasting` is built natively on Google Cloud's serverless data and AI stack so you can scale from 10 series on a laptop to 100,000+ series in production without changing code, duplicating data, or paying for idle clusters.

```mermaid
flowchart TD
    subgraph BQ_IN["1 · Data stays in BigQuery"]
        SRC["Source tables (Native or BigLake Iceberg)<br/>Storage Read API + per-worker pushdown"]
    end
    subgraph ROUTE["2 · Seven runtimes, one contract"]
        CFG["Declarative RunConfig (JSON)<br/>Deterministic 12-hex run_id"]
        DAG["Per-family DAG router<br/>Parallel jobs · zero-idle teardown"]
        CFG --> DAG
    end
    subgraph COMP["3 · Ephemeral per-family compute"]
        direction TB
        C_CPU["Python CPU & Distributed<br/>Dataproc Serverless Spark<br/>Compute Engine VM (self-deleting)"]
        C_GPU["Python & GPU Fleets<br/>Vertex AI CustomJob · GKE Indexed Job<br/>Ray on Vertex AI or GKE"]
        C_MGD["Managed Google AI & SQL<br/>Vertex AI AutoML & Workflows<br/>BigQuery ML (ARIMA_PLUS · TimesFM)"]
    end
    subgraph BQ_OUT["4 · Unified BigQuery Registry & Agent"]
        REG["Storage Write API -> 5 tables & 11 views<br/>Knowledge Catalog Glossary & DataAgent"]
    end

    BQ_IN --> ROUTE
    DAG --> C_CPU & C_GPU & C_MGD --> REG
```

---

## Six architectural pillars

These six design pillars explain how the architecture keeps data unified, compute ephemeral, and model comparisons auditable:

| Pillar | What it means for your team | Where it is proven in the repository |
| :--- | :--- | :--- |
| **1. Data stays in BigQuery** | Workers stream series from BigQuery (native tables or BigLake Iceberg on Cloud Storage) over the Storage Read API with per-worker `[start_id, end_id]` pushdown, and stream forecasts, out-of-fold (OOF) rows, and attributions straight back. No staging exports or duplicate warehouses. | [`reading_source_data.md`](./reading_source_data.md) · [`writing_results.md`](./writing_results.md) · [`output_schemas.md`](./output_schemas.md) |
| **2. Compute runs only while needed** | The family Directed Acyclic Graph (DAG) router dispatches one independent job per active family in parallel (`statistical`, `ml`, `deep_learning`, `automl`, `native`). Fast CPU jobs tear down immediately while GPU jobs finish, and single-VM Compute Engine (GCE) jobs self-delete via three redundant safeguards. | [`architecture.md`](./architecture.md) · [`runtimes_reference.md`](./runtimes_reference.md) · [`validation.md`](./validation.md) |
| **3. Seven runtimes, one declarative contract** | The same `RunConfig` JSON runs across Dataproc Serverless Spark, Ray on Vertex AI or Google Kubernetes Engine (GKE), Vertex AI CustomJob, Compute Engine single VM, GKE Indexed Job, Vertex AI AutoML / Tabular Workflows, and BigQuery ML. Switching engines is a single config field (`compute.runtime`), never a code rewrite. | [`choosing_a_runtime.md`](./choosing_a_runtime.md) · [`configuration_reference.md`](./configuration_reference.md) · [`smoke_testing.md`](./smoke_testing.md) |
| **4. Managed Google AI and open-source models on one leaderboard** | Benchmark BigQuery ML (`ARIMA_PLUS`, `AI.FORECAST` / `timesfm`) and Vertex AI AutoML (`vertex_l2l`, `vertex_tide`, `vertex_tft`, `vertex_seq2seq`) alongside 31 open-source statistical, tree, PyTorch deep-learning, and foundation models (`chronos_bolt`, `chronos2`, `timesfm_torch`) on identical backtest folds and 21 metrics. | [`models_reference.md`](./models_reference.md) · [`metrics_reference.md`](./metrics_reference.md) · [`backtesting.md`](./backtesting.md) |
| **5. Governed by construction** | Every run gets a content-addressed `run_id` (`<slug>-<12hex>`), full execution lineage (`git_sha`, `container_digest`, `snapshot_millis`, `$.sizing_executed`), 5 registry tables, 11 analytical SQL views (including Sales and Operations Planning (S&OP) scorecards), **Knowledge Catalog** glossary governance, a stateful BigQuery `DataAgent`, and surgical cell repair (`retry_run`). | [`running_and_reviewing.md`](./running_and_reviewing.md) · [`operations.md`](./operations.md) · [`validation.md`](./validation.md) |
| **6. Transparent, controllable cost model** | Every cost figure is labeled as an estimate, names the billed Google Cloud services, and discloses any optional standing charges (such as Cloud Composer 3 or standing GKE clusters) alongside the variable that turns them off. Dynamic 3-tier quota preflight catches regional limits before launch. | [`cost_estimates.md`](./cost_estimates.md) · [`quota_and_scale.md`](./quota_and_scale.md) · [`deploying_on_gcp.md`](./deploying_on_gcp.md) |

---

## How each Google Cloud service is used

The table below maps each Google Cloud service to its exact responsibility and idle footprint at rest:

| Google Cloud Service | Role in `scale-forecasting` | Idle Footprint |
| :--- | :--- | :--- |
| **BigQuery & BigQuery Storage API** | Source time-series tables (`source_series_native`, `source_series_iceberg`), 5 self-documenting registry tables (`run_registry`, `run_jobs`, `forecast_metadata`, `forecast_predictions`, `backtest_oof`), and 11 analytical SQL views. | Storage only (per GB-month); zero compute when no queries run. |
| **Knowledge Catalog & BigQuery Conversational Analytics** | Business Glossary (`44` forecasting terms with `<= 8` definition links per table/view), `DataProfile` scans (`catalogPublishingEnabled = true`), and stateful BigQuery `DataAgent` (`sf-registry-<dataset>`) with `32` Golden SQL queries over strictly scoped registry and source tables. | Zero standing compute; billed only on active scan runs or conversational queries. |
| **BigQuery ML** | In-warehouse SQL forecasting via `ML.FORECAST` (`ARIMA_PLUS` with optional `XREG`) and zero-shot foundation model inference via `AI.FORECAST` (`TimesFM 2.0`). | Zero when no query is running. |
| **Dataproc Serverless for Spark** | Autoscaling Spark batches for horizontal CPU statistical and tree fan-out without managing a standing cluster (`runtime = "spark"`). | Zero when no batch is running. |
| **Vertex AI Training (`CustomJob` & Ray)** | Serverless multi-worker CPU/GPU containers (`runtime = "vertex"`) and ephemeral Ray clusters on Vertex AI (`runtime = "ray"`, `ray_mode = "vertex"`). | Zero when jobs complete and clusters tear down (`reap-clusters` safety net included). |
| **Vertex AI Pipelines & AutoML** | Managed Tabular Workflows for Forecasting (`automl_mode = "tabular_workflow"`) and Python SDK AutoML jobs (`automl_mode = "training_job"`) for `vertex_l2l`, `vertex_tide`, `vertex_tft`, and `vertex_seq2seq`. | Zero when pipeline and batch prediction jobs finish. |
| **Compute Engine (GCE)** | Single-VM container execution (`runtime = "gce"`) with triple-redundant self-deletion (`maxRunDuration`, guest `trap` REST self-delete, and launcher `finally`). | Zero after the VM self-deletes at run completion. |
| **Google Kubernetes Engine (GKE)** | Indexed Jobs (`gke_mode = "job"`) and KubeRay clusters (`gke_mode = "ray"`), either on an ephemeral per-run cluster or a standing cluster whose CPU/GPU node pools autoscale to `0` at rest. | Ephemeral cluster: zero after teardown. Standing cluster (`create_gke = true`): GKE cluster management fee applies while provisioned; node pools scale to `0`. |
| **Cloud Storage & Artifact Registry** | Iceberg Parquet warehouse, serialized model artifacts, runtime code staging, and the shared `linux/amd64` container image. | Pennies per GB-month stored. |
| **Cloud Composer 3 (Optional)** | Managed Apache Airflow environment (`create_composer = false` by default) for scheduled production Directed Acyclic Graphs (DAGs) emitted via `--emit-airflow`. | **Continuous billing** while provisioned (plus its Cloud Storage bucket, which persists if the environment is deleted until removed manually). |

---

## Where next

- **[Choosing a runtime](./choosing_a_runtime.md)** — match your workload and team constraints to the right execution engine.
- **[Cost estimates & controls](./cost_estimates.md)** — review service-by-service billing drivers, order-of-magnitude run bands, and always-on disclosures.
- **[Getting started](./getting_started.md)** — install the package, run a zero-cloud forecast locally, and deploy to your Google Cloud project.
- **[Forecaster showcase](./showcase.md)** — walk through the 25-minute live practitioner showcase (`configs/forecaster_showcase.json`) with pre-recorded cloud and `DataAgent` outputs.
- **[Validation ledger](./validation.md)** — inspect the 42 live smoke configurations, 21 demo configurations, and 100k-series scale proofs.
