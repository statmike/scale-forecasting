# Choosing a runtime

Every Google Cloud runtime in `scale-forecasting` runs the same declarative [`RunConfig`](./configuration_reference.md). They all apply the same rolling-origin backtests, score the same 21 evaluation metrics, and write into the same five BigQuery registry tables and 11 analytical SQL views.

This guide helps you pick the runtime — or mix of runtimes — that fits your team, model families, and operational constraints. Pricing and budget guardrails live separately in **[Cost estimates & controls](./cost_estimates.md)** and are not used as ranking criteria here.

---

## 1. Decision flow

Start with your team's operating model and the model families you plan to run. The flowchart below routes you to the matching runtime or mode.

```mermaid
flowchart TD
    START["What are you running,<br/>and how does your team operate?"]
    START --> Q_SQL{"SQL-only team or<br/>zero Python infra?"}
    Q_SQL -->|"Yes"| R_BQ["BigQuery ML<br/>(arima_plus · timesfm)"]
    Q_SQL -->|"No"| Q_AUTO{"Managed neural search<br/>with no model code?"}

    Q_AUTO -->|"Yes"| R_AUTO["Vertex AI AutoML<br/>(runtime = 'vertex_automl')"]
    Q_AUTO -->|"No"| Q_K8S{"Kubernetes / GKE<br/>or interactive cluster?"}

    Q_K8S -->|"GKE"| R_GKE["Google Kubernetes Engine<br/>(runtime = 'gke' · job or ray)"]
    Q_K8S -->|"Interactive"| R_CONN["Spark Connect or Ray Client<br/>(spark_mode = 'connect' / ray_mode)"]
    Q_K8S -->|"Batch / Serverless"| Q_SCALE{"GPU pool, single VM,<br/>or CPU fan-out?"}

    Q_SCALE -->|"GPU"| R_GPU["Vertex AI CustomJob (GPU)<br/>or Ray on Vertex AI (GPU)"]
    Q_SCALE -->|"Single VM"| R_GCE["Compute Engine Single VM<br/>(runtime = 'gce' · self-deleting)"]
    Q_SCALE -->|"CPU Fan-Out"| R_CPU["Dataproc Serverless ('spark')<br/>or Vertex CustomJob ('vertex')"]
```

---

## 2. Runtime fit matrix

The table below compares all 7 runtimes by execution mode, supported model families, GPU and sharding support, and what remains after a run finishes.

| Runtime (`compute.runtime`) | Modes | Model Families Supported | GPU Support | Multi-Node / Multi-Worker Sharding | Interactive Session Mode | What Remains After Run Completion |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`bigquery`** *(automatic for `native`)* | In-warehouse SQL (`ML.FORECAST`, `AI.FORECAST`) | `native` (`arima_plus`, `timesfm`) | Managed by BigQuery (`AI.FORECAST`) | Managed inside BigQuery slots | BigQuery Studio / SQL client | Fitted BigQuery ML model object for `arima_plus`; zero compute |
| **`spark`** | `serverless` *(default)* · `cluster` · `connect` | `statistical`, `ml`, `deep_learning` *(CPU)* | No (CPU-only on Dataproc Serverless) | Yes — Spark DataFrame partitioning across executors | Yes (`spark_mode = "connect"`) | `serverless`: zero compute. `cluster`: ephemeral cluster deleted unless pointing to a user-managed cluster |
| **`vertex`** | Serverless `CustomJob` (`workers = 1..N`) | `statistical`, `ml`, `deep_learning` | Yes (`T4`, `L4`, `A100`, `A100_80GB`) | Yes — per-worker BigQuery Storage Read API `[start_id, end_id]` ranges + Longest Processing Time (LPT) ordering | No (batch job submission) | Zero compute |
| **`gce`** | Single virtual machine on Container-Optimized OS (COS) (`workers = 1`) | `statistical`, `ml`, `deep_learning` | Yes (`T4`, `L4`, `A100`, `A100_80GB`) | Single virtual machine multi-core / multi-GPU only (`workers` must be `1`) | SSH via Identity-Aware Proxy (IAP) during execution if needed | Zero compute (3-way self-deletion: `maxRunDuration`, guest `trap`, launcher `finally`) |
| **`ray`** | `ray_mode = "vertex"` *(default)* · `ray_mode = "gke"` | `statistical`, `ml`, `deep_learning` | Yes (`T4`, `L4`, `A100`, `A100_80GB`) | Yes — distributed Ray tasks across cluster CPU/GPU actors | Yes (Ray Client / Job submission API) | Zero compute when ephemeral cluster tears down (`reap-clusters` cleans up interrupted runs) |
| **`gke`** | `gke_mode = "job"` *(Indexed Job)* · `gke_mode = "ray"` *(KubeRay)* | `statistical`, `ml`, `deep_learning` | Yes (`T4`, `L4`, `A100`, `A100_80GB`) | Yes — Indexed Job pod index sharding (`job`) or Ray tasks (`ray`) | Yes (in `ray` mode) | Ephemeral cluster: zero compute. Standing cluster (`create_gke = true`): cluster control plane remains while node pools scale to `0` |
| **`vertex_automl`** *(automatic for `automl`)* | `automl_mode = "tabular_workflow"` *(default)* · `automl_mode = "training_job"` | `automl` (`vertex_l2l`, `vertex_seq2seq`, `vertex_tft`, `vertex_tide`) | Managed inside Vertex AI Pipelines / Training | Managed Dataflow + Vertex AI distributed training & batch prediction | No (managed pipeline / job) | Trained model artifact in Vertex AI Model Registry + staging table cleanup |

---

## 3. Where each runtime has a clear structural advantage

Each runtime exists because it solves a distinct operational need. Pick the one that matches your team's existing cloud patterns:

- **BigQuery ML (`native` family):** Keeps data inside BigQuery with no container infrastructure to manage. Use it when analysts work primarily in SQL, or when you want a zero-shot foundation baseline (`timesfm`) and a seasonal baseline (`arima_plus`) alongside Python models.
- **Dataproc Serverless Spark (`runtime = "spark"`):** Built for wide horizontal CPU fan-out across tens of thousands of series for `statistical` and `ml` models, with no cluster or node pool to pre-allocate.
- **Vertex AI CustomJob (`runtime = "vertex"`):** Runs the same container image on CPU or GPU (`T4`, `L4`, `A100`, `A100_80GB`) with zero cluster management. When `workers > 1`, each worker reads its own contiguous `ts_id` slice straight from the BigQuery Storage Read API (`build_worker_series_range`), avoiding driver-side shuffle bottlenecks.
- **Compute Engine (GCE) Single VM (`runtime = "gce"`):** Launches one Container-Optimized OS (COS) virtual machine using standard Compute Engine quota, backed by triple-redundant self-deletion. Choose it for single-machine simplicity, fast startup, or GPU capacity where Compute Engine quota is easier to obtain than managed training quota.
- **Ray on Vertex AI (`runtime = "ray"`, `ray_mode = "vertex"`):** Schedules fine-grained tasks across heterogeneous CPU and GPU worker pools, with shared cluster object memory and interactive job submission from notebooks.
- **Google Kubernetes Engine (GKE) (`runtime = "gke"`):** Fits organizations already standardized on Kubernetes networking, Workload Identity, and cluster governance. It supports lightweight Kubernetes Indexed Jobs (`gke_mode = "job"`) as well as KubeRay (`gke_mode = "ray"`).
- **Vertex AI AutoML & Tabular Workflows (`runtime = "vertex_automl"`):** Provides managed feature engineering, neural architecture search (`vertex_l2l`, `vertex_seq2seq`, `vertex_tft`, `vertex_tide`), and batch prediction on Vertex AI Pipelines (`tabular_workflow`) or the Vertex AI Python SDK (`training_job`).

---

## 4. Mixing runtimes in a single `RunConfig`

You rarely need to force every model family onto one runtime. The Directed Acyclic Graph (DAG) router ([`dag.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/dag.py)) launches one independent job per active model family in parallel.

Set a default `python_runtime` (or `compute.runtime`) for most families, then override individual families under `compute.families.<family>`:

```json
{
  "run_name": "per_family_routing_example",
  "python_runtime": "spark",
  "data": {
    "source_table": "source_series_iceberg",
    "horizon": 14,
    "series_limit": 100
  },
  "models": ["timesfm", "auto_arima", "theta", "lightgbm", "tide"],
  "compute": {
    "families": {
      "ml": {
        "runtime": "vertex",
        "machine_type": "n2-standard-8",
        "workers": 2
      },
      "deep_learning": {
        "runtime": "gce",
        "machine_type": "g2-standard-8",
        "hardware": "gpu",
        "gpu_type": "L4",
        "accelerator_count": 1
      }
    }
  },
  "backtest": {
    "enabled": true,
    "n_folds": 2,
    "horizon": 14,
    "step": 7
  }
}
```

In this configuration, four independent jobs run in parallel:

1. **`native` (`timesfm`)** runs inside BigQuery ML.
2. **`statistical` (`auto_arima`, `theta`)** fans out on Dataproc Serverless Spark (`python_runtime = "spark"`).
3. **`ml` (`lightgbm`)** shards across 2 serverless Vertex AI `CustomJob` CPU workers (`runtime = "vertex"`).
4. **`deep_learning` (`tide`)** trains on an `L4` GPU on a self-deleting Compute Engine (GCE) virtual machine (`runtime = "gce"`).

All four families start together, and each family releases its compute the moment its models finish.

---

## Where next

- **[Runtimes & scaling reference](./runtimes_reference.md)** — deep dive into 3-tier dynamic resource sizing, worker barriers, Longest Processing Time (LPT) chunk scheduling, and per-engine architecture.
- **[Cost estimates & controls](./cost_estimates.md)** — see which Google Cloud services each runtime bills and which optional components carry ongoing charges.
- **[Validation ledger](./validation.md)** — inspect live execution proofs across all 7 runtimes (`configs/smokes/01`–`42`).
