# Compute runtimes & scaling reference

`scale-forecasting` decouples **what** you forecast (`models`, `features`, `backtest`, `hpo`, `hierarchy`, `ensemble`) from **where** it executes (`python_runtime`, `compute`, and `compute.families.<family>`). That lets the same declarative [`RunConfig`](./configuration_reference.md) run unchanged across **7 cloud compute runtimes** and **5 execution engines** — uniformly for the whole run or mixed per model family under one content-addressed `run_id`.

---

## 1. Unified 7-Runtime & Execution Mode Taxonomy

Every runtime declaration maps onto one of five underlying execution kernels. The diagram below traces how `RunConfig` routes Python, AutoML, and SQL families to their kernels and converges on the shared BigQuery registry.

```mermaid
flowchart TD
    RC["1. Declarative RunConfig<br/>python_runtime · compute ·<br/>compute.families.*"]

    subgraph Py["2a. Python Execution Engines"]
        direction TB
        C_VTX["gce · vertex · gke (job)<br/>-> vertex_engine.py<br/>(LPT ThreadPool + BQ Read Shards)"]
        C_RAY["ray (vertex / gke) · gke (ray)<br/>-> ray_engine.py<br/>(Fractional CPU/GPU Ray Tasks)"]
        C_SPK["spark (serverless / cluster / connect)<br/>-> spark_engine.py<br/>(applyInPandas Executor Partitions)"]
        C_VTX ~~~ C_RAY ~~~ C_SPK
    end

    subgraph Mgd["2b. Managed AutoML &amp; SQL Engines"]
        direction TB
        C_AML["vertex_automl<br/>(tabular_workflow / training_job)<br/>-> automl_engine.py"]
        C_BQ["bigquery (automatic for native)<br/>-> bigquery_engine.py<br/>(ML.FORECAST · AI.FORECAST)"]
        C_AML ~~~ C_BQ
    end

    REG["3. Shared BigQuery Registry<br/>5 Registry Tables · 11 Analytical SQL Views"]

    RC --> Py
    RC --> Mgd
    Py --> REG
    Mgd --> REG
```

The table below compares all 7 runtimes by mode selector, underlying Google Cloud service, execution kernel, scaling unit, hardware options, startup latency, and best-fit workload.

| Runtime (`runtime`) | Mode Selector | Underlying GCP Service | Execution Kernel | Scaling & Sharding Unit | Supported Hardware & GPUs | Provisioning Latency | Best-Fit Workload |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`bigquery`** | *(automatic for `native` family)* | BigQuery ML (`ARIMA_PLUS`) & BigQuery AI (`AI.FORECAST` TimesFM) | [`bigquery_engine.py`](./api/engines_bigquery_engine.md) | BigQuery serverless SQL slots | Serverless (managed by BigQuery) | **~0 s** | Zero-infrastructure SQL baselines (`arima_plus`, `timesfm`) and post-run SQL ensembling (`compute.ensemble.mode = "bigquery"`). |
| **`vertex_automl`** | `automl_mode = "tabular_workflow"` *(default)* \| `"training_job"` | Vertex AI Pipelines (`google-cloud-pipeline-components`) & AutoML Forecasting | [`automl_engine.py`](./api/engines_automl_engine.md) | Managed Kubeflow Pipelines (KFP) v2 Stage-1 Hyperparameter Optimization (HPO) + Stage-2 Ensemble + `BatchPredictionJob` | CPU shapes (`n1-standard-*`, `c2-standard-*`) or GPU (`T4`, `L4`, `A100`) | **~60–90 s** *(pipeline start)* | Global cross-series AutoML (`vertex_l2l`, `vertex_tide`, `vertex_tft`, `vertex_seq2seq`) with reusable Stage-1 HPO artifacts (`reuse_tuning_from_run_id`) and native baseline-anchored feature attributions. |
| **`gce`** | *(none — always Single-VM)* | Compute Engine (GCE) Container-Optimized OS (COS) VM | [`vertex_engine.py`](./api/engines_vertex_engine.md) | Single VM (`workers = 1`) + intra-VM Longest Processing Time (LPT) `ThreadPoolExecutor` | Any CPU shape (`e2`, `n2`, `c2`) or GPU (`T4`, `L4`, `A100`, `A100_80GB`) | **~35–50 s** | Fast, low-latency single-VM CPU or GPU runs without cluster or CustomJob queue overhead; enforces triple-redundant zero-orphan VM self-deletion. |
| **`vertex`** | *(none — always CustomJob)* | Vertex AI Training CustomJob (`workerPoolSpecs`) | [`vertex_engine.py`](./api/engines_vertex_engine.md) | `workers = 1..N` VMs (`replica_count`) + intra-VM LPT `ThreadPoolExecutor` | Any CPU shape (`e2`, `n2`, `c2`) or GPU (`T4`, `L4`, `A100`, `A100_80GB`) | **~60–120 s** | Managed serverless multi-VM sharding (`workers > 1`) and dedicated per-model GPU VMs without managing clusters. |
| **`gke`** | `gke_mode = "job"` *(default)* | Google Kubernetes Engine (GKE) (`batch/v1` Indexed Job + Node Pool Autoscaler) | [`vertex_engine.py`](./api/engines_vertex_engine.md) | `workers = 1..N` pods (`JOB_COMPLETION_INDEX`) + intra-pod LPT `ThreadPoolExecutor` | Any CPU shape or GPU (`T4`, `L4`, `A100`, `A100_80GB`) via per-family node pools | **~5–15 s** *(warm pool)* / **~60–90 s** *(new node)* | Unified cluster runner for all Python families: fit-for-purpose CPU/GPU node pools per family, fast pod startup, and **independent per-pod GPU exit + node scale-down**. |
| **`gke`** | `gke_mode = "ray"` | Google Kubernetes Engine (GKE) (Ephemeral Head/Worker Ray Service + Pods) | [`ray_io.py`](./api/engines_ray_io.md) | Autoscaling Ray worker pods (`min_workers`..`max_workers`) + fractional `@ray.remote` tasks | Any CPU shape or GPU (`T4`, `L4`, `A100`, `A100_80GB`) | **~15–30 s** *(warm pool)* / **~60–90 s** *(new node)* | Fine-grained fractional GPU/CPU Ray task scheduling on a GKE cluster without Vertex AI `PersistentResource` provisioning wait times. |
| **`ray`** | `ray_mode = "vertex"` *(default)* \| `"gke"` | Vertex AI Ray (`PersistentResource`) or Ray on GKE (`ray_mode = "gke"`) | [`ray_io.py`](./api/engines_ray_io.md) | Autoscaling Ray worker nodes/pods (`min_workers`..`max_workers`) + fractional `@ray.remote` tasks | CPU shapes or GPU (`T4`, `L4`, `A100`, `A100_80GB`) | **~20 s** *(warm cluster)* / **~5–8 min** *(ephemeral Vertex Ray)* | Large mixed-model panels and fractional GPU sharing (`num_gpus < 1.0`) across thousands of series cells. |
| **`spark`** | `spark_mode = "serverless"` *(default)* \| `"cluster"` \| `"connect"` | Dataproc Serverless Batches, Dataproc GCE Cluster, or Spark Connect | [`spark_io.py`](./api/engines_spark_io.md) | Spark executors (`min_workers`..`max_workers`) + `groupby(ts_id).applyInPandas` | CPU shapes (`serverless`/`cluster`) or GPU (`L4` on `serverless`; `T4`/`L4`/`A100` on `cluster`) | **~45–75 s** *(Serverless)* / **~5 s** *(Connect)* | Massive horizontal per-series fan-out (10,000–1,000,000+ series) for `statistical` and `ml` families. |

> [!TIP]
> **Two Equivalent Ways to Select Ray on GKE**
> Whether you organize around infrastructure (`runtime = "gke"`) or compute framework (`runtime = "ray"`), `scale-forecasting` normalizes both declarations to the exact same execution path and content-addressed `run_id`:
> - `{"python_runtime": "gke", "compute": {"gke_mode": "ray"}}`
> - `{"python_runtime": "ray", "compute": {"ray_mode": "gke"}}`

---

## 2. Four-Level Concurrency & Zero-Idle Scaling Architecture

To keep wall-clock time short without paying for idle cloud nodes, `scale-forecasting` coordinates parallelism across **four hierarchical tiers** — from coarse Directed Acyclic Graph (DAG) family isolation down to per-slot native CPU threads.

```mermaid
flowchart TD
    subgraph T1["Tier 1: Parallel Family DAG Jobs (dag.py)"]
        J_CPU["statistical &amp; ml Jobs<br/>(Independent CPU Pools)"]
        J_DL["deep_learning Job<br/>(GPU or CPU Pool)"]
        J_MGD["automl &amp; native Jobs<br/>(Vertex AutoML · BigQuery SQL)"]
    end

    subgraph T2["Tier 2: Multi-Pod / Multi-VM Sharding"]
        P_LOCAL["Local Models (statistical / ml)<br/>Contiguous BQ Read Shards<br/>ts_id IN [start_id, end_id]"]
        P_DL["Deep Learning / Global (1 -> K)<br/>1 Dedicated Pod/VM per Model<br/>Independent GKE Scale-Down"]
    end

    subgraph T3["Tier 3: Intra-Node Slot Pool &amp; LPT"]
        S_POOL["Profile-Driven Slot Concurrency<br/>slots = min(cores, memory, device)<br/>Longest-Processing-Time-First (LPT)"]
    end

    subgraph T4["Tier 4: Thread Pinning, Backtest &amp; HPO Discipline"]
        I_THREADS["Strict Thread Pinning<br/>OMP / MKL / OPENBLAS / PyTorch<br/>pinned to slot.cores"]
        I_BTHPO["Backtest &amp; HPO Discipline<br/>Sequential folds (1x RAM)<br/>Fleetwide HPO read pushdown"]
    end

    T1 --> T2 --> T3 --> T4
```

### Tier 1: Family-Level Parallel DAG Dispatch & Fit-for-Purpose Hardware (`dag.py`)

`plan_dag(cfg)` groups `cfg.models` by model family (`statistical`, `ml`, `deep_learning`, `automl`, `native`) and launches **one independent job per active family in parallel**:

- **Zero Cross-Family Waiting:** Fast CPU families (`statistical`, `ml`) finish and tear down their VMs, pods, or executors immediately — never idling while `deep_learning` GPU models run multi-epoch training.
- **Per-Family Hardware & Runtime Routing (`compute.families.<family>`):** Each family resolves its own `runtime`, `hardware` (`"cpu"` vs `"gpu"`), `gpu_type`, `machine_type`, and `workers` / `min_workers` / `max_workers`.
- **Single-Cluster Shared GKE Mode:** When multiple families target `runtime = "gke"`, `shared_clusters.py` creates one shared Google Kubernetes Engine (GKE) cluster (`sf-gke-<hash>`) before parallel dispatch, attaches dedicated per-family node pools (`np-statistical`, `np-ml`, `np-deep-learning`), and deletes the cluster in a `try ... finally` block once every family finishes.

### Tier 2: Pod/VM Distribution, Pushdown Sharding & Graceful Per-Model GPU Scale-Down

Inside each family job, work spreads across `workers` (pods on `gke` Indexed Jobs, VMs on `vertex` CustomJob, or tasks/executors on `ray` and `spark`):

- **BigQuery Storage Read Pushdown Sharding (Local Models):** On `vertex` and `gke` (`gke_mode = "job"`), `build_worker_series_range` reads distinct `ts_id` boundaries and pushes `ts_id >= start_id AND ts_id <= end_id` directly into the BigQuery Storage Read API `row_restriction`. Each worker streams only its contiguous $1/N$ slice, cutting network traffic and per-worker RAM by $N\times$.
- **Automatic Per-Model GPU Pod/VM Expansion (`effective_worker_count`):** When `deep_learning` (or a global panel set) includes $K > 1$ models (such as `["tide", "tsmixer", "tft"]`) and `workers` stays at `1`, `effective_worker_count` automatically expands `workers` to $K$. Each worker rank trains **one model** on the full panel with dedicated GPU memory.
- **Graceful Per-Node Scale-Down on GKE (`_should_use_worker_barrier`):** On orchestrator-launched GKE Indexed Jobs (`manage_header = False`), pods exit immediately after writing predictions to BigQuery rather than blocking on a rank-0 barrier. If `tide` finishes at minute 2 while `tft` needs 9 minutes, Pod 0 exits `0` right away so the GKE Cluster Autoscaler can release its GPU node while slower models finish.

### Tier 3: Intra-Node Slot Concurrency & Longest-Processing-Time-First (`LPT`) Scheduling

Within each pod or VM, `plan_vertex_pool` sizes the concurrent worker pool from measured telemetry (`forecast_metadata` via `profile.py`) or cold-start heuristics:

- **Tri-Resource Slot Sizing (`resources/planner.py`):** Computes `slots_per_unit = min(cores_fit, memory_fit, device_fit)` after subtracting OS and container headroom, bounding `ThreadPoolExecutor(max_workers=slots_per_unit)`.
- **Longest Processing Time (LPT) Tail-Latency Elimination (`order_chunks_lpt`):** Series chunks sort in descending order of row count (`len(df)`) before dispatch so the longest histories start first and short series pack into the tail instead of leaving a lone straggler thread running at the end.

### Tier 4: Intra-Op Thread Pinning, Backtesting & HPO Resource Discipline

Two slot-level guardrails prevent nested thread oversubscription and memory spikes:

- **Deterministic Native Thread Pinning (`intraop_env_vars`):** Before fitting cells, each worker pins `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `LIGHTGBM_NUM_THREADS`, `XGBOOST_NTHREAD`, and PyTorch `torch.set_num_threads` to `slot.cores` (`1` for local per-series slots; `schedulable_cores` for global panel fits). That guarantees `slots_per_unit × slot.cores <= vCPUs` with zero CPU thrashing.
- **Bounded Backtesting Memory (`backtest.py`):** Cross-validation folds (`backtest.n_folds`) execute sequentially inside a cell's slot, reusing precomputed feature matrices and streaming Out-of-Fold (`backtest_oof`) rows in bounded batches so peak RAM stays at $1\times$ a single fold regardless of `n_folds`.
- **Sample-Pushdown & Single-Threaded Hyperparameter Optimization (HPO) (`hpo.py`):**
  - Under `hpo.strategy = "fleetwide"` (default when HPO is enabled), `tune_fleetwide_params` pushes `row_restriction` to the BigQuery Storage Read API so only the `hpo.sample_size` tuning subset travels over the network, then broadcasts the winning `params_by_model` dictionary to all workers.
  - Inside each tuning trial (`fleetwide` or `per_series`), Optuna runs with `n_jobs = 1` per slot while parallelism happens across series slots, avoiding nested `ThreadPool × Optuna` contention.

---

## 3. Compute Configuration Parameters (`compute` & `compute.families.<family>`)

Every parameter in the table below can be set at the top level (`cfg.compute.<field>`) as a run-wide default or overridden per family under `cfg.compute.families.<family>.<field>` (`statistical`, `ml`, `deep_learning`, `automl`).

| Field | Type & Allowed Values | Default | Applies To | Description |
| :--- | :--- | :--- | :--- | :--- |
| `python_runtime` *(top-level)* / `runtime` *(family)* | `"spark"` \| `"ray"` \| `"vertex"` \| `"gce"` \| `"gke"` \| `"vertex_automl"` | `"spark"` (`"vertex_automl"` for `automl`) | All Python & AutoML families | Selects the cloud execution platform for Python/AutoML models. (`native` models always execute on `"bigquery"`). |
| `automl_mode` | `"tabular_workflow"` \| `"training_job"` | `"tabular_workflow"` | `runtime = "vertex_automl"` (`automl` family) | Selects KFP v2 Tabular Workflow for Forecasting (`"tabular_workflow"`, default) or managed `AutoMLForecastingTrainingJob` (`"training_job"`). |
| `gke_mode` | `"job"` \| `"ray"` | `"job"` | `runtime = "gke"` | Selects Kubernetes Indexed Job pods (`"job"`, running `vertex_engine.py`) or ephemeral Ray-on-GKE head/worker pods (`"ray"`, running `ray_engine.py`). |
| `gke_cluster_name` | `str` \| `null` | `null` | `runtime = "gke"` or `ray_mode = "gke"` | Name of an existing GKE Standard cluster to reuse (creating only a job-scoped node pool if needed). When `null`, an ephemeral cluster (`sf-gke-<hash>`) is auto-created and deleted after the run. |
| `ray_mode` | `"vertex"` \| `"gke"` | `"vertex"` | `runtime = "ray"` | Selects Vertex AI Managed Ray (`"vertex"`) or Ray on GKE (`"gke"`). |
| `ray_cluster_name` | `str` \| `null` | `null` | `runtime = "ray"` | Existing Vertex AI Ray `PersistentResource` ID (when `ray_mode = "vertex"`) or GKE cluster name fallback (when `ray_mode = "gke"`). |
| `spark_mode` | `"serverless"` \| `"cluster"` \| `"connect"` | `"serverless"` | `runtime = "spark"` | Selects Dataproc Serverless Batches (`"serverless"`), Dataproc on GCE Cluster (`"cluster"`), or interactive Spark Connect (`"connect"`). |
| `spark_cluster_name` | `str` \| `null` | `null` | `runtime = "spark"` (`spark_mode = "cluster"`) | Existing Dataproc GCE cluster name; when `null`, an ephemeral cluster is provisioned per run/family. |
| `hardware` *(family)* / `use_gpu` *(top-level)* | `"cpu"` \| `"gpu"` (`bool` for `use_gpu`) | `"cpu"` (`False`) | `deep_learning` & `automl` families | Enables GPU acceleration for `deep_learning` and `automl` models (`statistical` and `ml` are enforced CPU-only). |
| `gpu_type` | `"T4"` \| `"L4"` \| `"A100"` \| `"A100_80GB"` | `"T4"` (`"L4"` on Spark Serverless) | `deep_learning` / `automl` when `hardware = "gpu"` | Selects the NVIDIA GPU accelerator family. Validated against `machine_type` and `accelerator_count` in [`resources/catalog.py`](./api/resources.md). |
| `accelerator_count` | `int` (`1`, `2`, `4`, `8`, `16`) | `1` | `deep_learning` / `automl` when `hardware = "gpu"` | Number of GPUs attached per VM or pod. Auto-selects the matching `n1-standard-*`, `g2-standard-*`, or `a2-*` machine shape when `machine_type = "auto"`. |
| `machine_type` | `"auto"` or GCE machine type (`"e2-standard-4"`, `"g2-standard-8"`, …) | `"auto"` | `gce`, `vertex`, `gke`, `ray`, `spark` (`cluster`), `vertex_automl` | VM or GKE node pool machine shape. `"auto"` resolves to `e2-standard-4` on CPU or the canonical GPU host for `(gpu_type, accelerator_count)`. |
| `workers` | `int >= 1` | `1` | `vertex`, `gke` (`gke_mode = "job"`), `gce` (must be `1`), or fixed-size `ray`/`spark` | Number of parallel VMs (`vertex`) or Indexed Job pods (`gke`). Auto-expands `1 -> len(models)` when multiple `deep_learning` / global models run in one `vertex` or `gke` job. |
| `min_workers` / `max_workers` | `int >= 1` \| `null` | `null` | `spark`, `ray`, `gke` (`gke_mode = "ray"`) | Autoscaling worker bounds for Dataproc Serverless/Cluster executors or Ray worker nodes/pods. |

---

## 4. Per-Runtime Guide & Executable `RunConfig` Examples

### 4.1. Google Kubernetes Engine (`runtime = "gke"`)

Google Kubernetes Engine (GKE) is the most flexible runtime in `scale-forecasting`. A single cluster can run every Python model family on fit-for-purpose CPU and GPU node pools using either **Kubernetes Indexed Jobs (`gke_mode = "job"`)** or **Ray on GKE (`gke_mode = "ray"`)**.

#### All-in-One Multi-Family GKE Run (Per-Family Node Pools + Per-Model GPU Scale-Down)

When `python_runtime = "gke"` spans multiple families, `scale-forecasting` creates (or reuses) one cluster with dedicated CPU pools for `statistical` and `ml` plus an autoscaling GPU pool for `deep_learning`. It automatically expands `deep_learning` from `workers = 1` to `2` pods (one for `tide`, one for `tsmixer`) and lets each GPU node scale down the moment its pod finishes:

```json
{
  "run_name": "gke-multi-family-production",
  "data": {
    "source_table": "source_series",
    "horizon": 14
  },
  "python_runtime": "gke",
  "models": ["autoets", "mstl", "lightgbm", "tide", "tsmixer", "arima_plus"],
  "compute": {
    "gke_mode": "job",
    "machine_type": "auto",
    "workers": 2,
    "families": {
      "statistical": {
        "runtime": "gke",
        "gke_mode": "job",
        "machine_type": "e2-standard-4",
        "workers": 2
      },
      "ml": {
        "runtime": "gke",
        "gke_mode": "job",
        "machine_type": "n2-standard-8",
        "workers": 2
      },
      "deep_learning": {
        "runtime": "gke",
        "gke_mode": "job",
        "hardware": "gpu",
        "gpu_type": "L4",
        "machine_type": "g2-standard-8",
        "workers": 1
      }
    }
  },
  "backtest": {
    "enabled": true,
    "n_folds": 2,
    "horizon": 14,
    "step": 14
  },
  "ensemble": {
    "enabled": true,
    "strategies": ["mean", "inverse_error", "ridge"]
  }
}
```

#### Ray on GKE (`gke_mode = "ray"` or `ray_mode = "gke"`)
Deploys an ephemeral Ray Head + Deployment of Ray Workers inside your GKE cluster, runs `ray_engine.py` over the Kubernetes service DNS (`<head-svc>:10001`), and deletes the Kubernetes manifests in a `finally` block:

```json
{
  "run_name": "gke-ray-distributed",
  "data": {
    "source_table": "source_series",
    "horizon": 14
  },
  "python_runtime": "gke",
  "models": ["theta", "lightgbm"],
  "compute": {
    "gke_mode": "ray",
    "machine_type": "e2-standard-4",
    "min_workers": 1,
    "max_workers": 4
  }
}
```

### 4.2. Vertex AI CustomJob (`runtime = "vertex"`)
Submits serverless `CustomJob` specifications (`workerPoolSpecs`) directly to Vertex AI Training. Ideal when you want multi-VM series sharding (`workers > 1`) or dedicated per-model GPU VMs without managing a GKE or Dataproc cluster:

```json
{
  "run_name": "vertex-customjob-sharded",
  "data": {
    "source_table": "source_series",
    "horizon": 14
  },
  "python_runtime": "vertex",
  "models": ["autoets", "lightgbm", "tide"],
  "compute": {
    "machine_type": "auto",
    "workers": 2,
    "families": {
      "deep_learning": {
        "runtime": "vertex",
        "hardware": "gpu",
        "gpu_type": "L4",
        "machine_type": "g2-standard-8",
        "workers": 1
      }
    }
  }
}
```

### 4.3. Compute Engine Single-VM (`runtime = "gce"`)
Boots a single Container-Optimized OS (COS) VM (`workers = 1`) with ~35–50s startup and triple-redundant zero-orphan cleanup (`scheduling.maxRunDuration` + `instanceTerminationAction="DELETE"`, guest `trap cleanup EXIT` REST self-delete + `shutdown -h now`, and launcher `finally` deletion):

```json
{
  "run_name": "gce-single-vm-fast",
  "data": {
    "source_table": "source_series",
    "horizon": 14
  },
  "python_runtime": "gce",
  "models": ["naive", "theta", "lightgbm"],
  "compute": {
    "machine_type": "e2-standard-4",
    "workers": 1
  }
}
```

### 4.4. Apache Spark on Dataproc (`runtime = "spark"`)
Distributes per-series cells across Spark executors via `groupby(ts_id).applyInPandas` using Dataproc Serverless (`spark_mode = "serverless"`), a GCE Dataproc cluster (`spark_mode = "cluster"`), or interactive Spark Connect (`spark_mode = "connect"`):

```json
{
  "run_name": "spark-serverless-scale",
  "data": {
    "source_table": "source_series",
    "horizon": 14
  },
  "python_runtime": "spark",
  "models": ["autoets", "mstl", "lightgbm"],
  "compute": {
    "min_workers": 2,
    "max_workers": 16,
    "families": {
      "statistical": {
        "runtime": "spark",
        "spark_mode": "serverless"
      }
    }
  }
}
```

### 4.5. Ray (`runtime = "ray"`, `ray_mode = "vertex" | "gke"`)
Schedules per-cell `@ray.remote` tasks with profile-driven fractional CPU/GPU allocations (`num_cpus`, `num_gpus`) on either Vertex AI Managed Ray (`ray_mode = "vertex"`) or Ray on GKE (`ray_mode = "gke"`):

```json
{
  "run_name": "ray-fractional-gpu",
  "data": {
    "source_table": "source_series",
    "horizon": 14
  },
  "python_runtime": "ray",
  "models": ["autoets", "tide"],
  "compute": {
    "ray_mode": "vertex",
    "use_gpu": true,
    "gpu_type": "L4",
    "min_workers": 1,
    "max_workers": 4
  }
}
```

### 4.6. BigQuery Native SQL (`native` family & SQL Ensembling)
Models in the `native` family (`arima_plus`, `timesfm`) always execute directly inside BigQuery via `bigquery_engine.py` with zero VM or container provisioning, and can be freely combined with any Python or AutoML runtime in the same `RunConfig`:

```json
{
  "run_name": "bigquery-native-sql",
  "data": {
    "source_table": "source_series_native",
    "horizon": 14
  },
  "models": ["arima_plus", "timesfm"]
}
```

### 4.7. Gemini Enterprise / Vertex AI AutoML (`runtime = "vertex_automl"`, `automl_mode = "tabular_workflow" | "training_job"`)

Models in the `automl` family (`vertex_l2l`, `vertex_tide`, `vertex_tft`, `vertex_seq2seq`) execute on `runtime = "vertex_automl"` via [`automl_engine.py`](./api/engines_automl_engine.md):

- **`automl_mode = "tabular_workflow"` *(default)*:** Compiles and submits a transparent Kubeflow Pipelines (KFP) v2 Directed Acyclic Graph (DAG) (`google-cloud-pipeline-components`) to Vertex AI Pipelines under `{artifact_root}/{run_id}/tabular_workflow/{model_type}`. It records `stage_1_tuning_result_artifact_uri` (`forecast_metadata.model_artifact`) and `vertex_model_resource_name` (`forecast_metadata.best_params`) in BigQuery so later runs can warm-start (`reuse_tuning_from_run_id`), and runs `BatchPredictionJob(generate_explanation=True)` to populate both Tier-1 and Tier-2 feature attributions.
- **`automl_mode = "training_job"`:** Uses the classic managed `aiplatform.AutoMLForecastingTrainingJob` API for single-call AutoML training and batch prediction.

```json
{
  "run_name": "vertex-automl-tabular-workflow",
  "python_runtime": "vertex",
  "data": {
    "source_table": "source_series_covariates_native",
    "series_limit": 20,
    "horizon": 14
  },
  "models": ["vertex_tide", "xgboost", "arima_plus"],
  "model_params": {
    "vertex_tide": {
      "train_budget_milli_node_hours": 1000,
      "stage_1_num_parallel_trials": 4,
      "stage_2_num_selected_trials": 2,
      "optimization_objective": "minimize-wape-mae"
    }
  },
  "compute": {
    "automl_mode": "tabular_workflow",
    "families": {
      "automl": {
        "runtime": "vertex_automl",
        "automl_mode": "tabular_workflow",
        "hardware": "cpu"
      },
      "ml": {
        "runtime": "vertex",
        "machine_type": "e2-standard-4",
        "workers": 1
      }
    }
  },
  "features": {
    "holidays": ["US"],
    "static_covariates": ["region", "category"],
    "future_covariates": ["promo_flag", "price_index"],
    "past_covariates": ["temperature"],
    "on_unsupported_covariates": "fallback"
  },
  "backtest": {
    "enabled": true,
    "scheme": "expanding",
    "n_folds": 1,
    "horizon": 14,
    "step": 14,
    "decision_metric": "wape"
  },
  "ensemble": {
    "enabled": true,
    "strategies": ["mean", "inverse_error", "nnls"]
  }
}
```

---

## 5. Inspecting & Verifying Runtime Plans with the SDK & CLI

Before launching cloud compute, you can inspect the exact per-family runtime, machine shape, resolved worker count (including automatic `1 -> K` GPU pod/VM expansion), and staged `gcloud` / `python -m` commands offline:

```bash
# Offline dry-run & launch plan
python -m scale_forecasting.main --config configs/gke_demo.json --dry-run

# Quota and regional capacity preflight across all configured runtimes
python -m scale_forecasting.quota --config configs/gke_demo.json
```

Or interactively in Python / notebooks via [`Forecaster.explain()`](./using_the_sdk.md):

```python
from scale_forecasting import Forecaster

f = Forecaster.from_file("configs/gke_demo.json")
display(f.explain())
```
