# Cost estimates & controls

Forecasting at scale touches multiple Google Cloud billing meters, so surprises usually come from forgetting an always-on cluster rather than from the forecast jobs themselves. By default, `scale-forecasting` provisions **zero idle compute** — resources spin up per model family and tear down as soon as each family completes.

Every cost figure in this repository is an **order-of-magnitude estimate** observed during live validation runs in `us-central1`. Actual pricing varies by region, pricing tier, and commitment discounts — check the [Google Cloud Pricing Calculator](https://cloud.google.com/products/calculator) for current rates in your target region.

The diagram below separates at-rest storage and optional always-on services from ephemeral per-run compute.

```mermaid
flowchart TD
    subgraph IDLE["1. At rest (between runs)"]
        I1["Default Terraform deploy<br/>BigQuery + Cloud Storage only<br/>(estimated pennies/month)"]
        I2["Optional always-on toggles<br/>create_composer = true (~$300-$400/mo)<br/>create_gke = true (GKE management fee)"]
    end
    subgraph RUN["2. During a forecast run (ephemeral)"]
        R1["Per-family compute<br/>Dataproc DCU · Vertex/GCE/GKE<br/>vCPU &amp; GPU hours · BigQuery bytes"]
        R2["Automatic teardown -> Zero idle compute<br/>Serverless exit · 3-way GCE self-delete<br/>Ray cluster teardown"]
    end
    I1 & I2 --> R1 --> R2
```

---

## 1. How to read cost statements in this repository

Every cost mention across docs and notebooks follows three conventions so you can separate variable run spend from standing overhead:

1. **Labeled as an estimate:** Every figure is shown as an approximate range (`` `~$X–$Y USD` ``) rather than a fixed quote.
2. **Services named explicitly:** Every estimate identifies the Google Cloud meters billed — such as Dataproc Serverless Data Compute Unit (DCU) hours, Vertex AI vCPU/GPU-hours, BigQuery bytes processed, Cloud Build minutes, or Cloud Storage GB-months.
3. **Ongoing charges disclosed up front:** Any optional resource that continues billing between runs is paired with the exact Terraform toggle or command that turns it off.

---

## 2. Services billed per runtime

The table below lists which Google Cloud services each runtime bills, what drives cost most, and whether compute drops to zero when a run ends.

| Runtime (`compute.runtime`) | Google Cloud Services Billed | Primary Cost Driver | Zero Compute Cost When Idle? |
| :--- | :--- | :--- | :--- |
| **Local / Playground** (`python -m scale_forecasting.playground`) | None (runs entirely on your local CPU) | None (`$0` Google Cloud spend) | **Yes** |
| **`bigquery`** (`native` family: `arima_plus`, `timesfm`) | BigQuery (query bytes processed or BigQuery Editions slot-hours) + BigQuery ML model storage | Bytes scanned / slot-seconds during `CREATE MODEL`, `ML.FORECAST`, and `AI.FORECAST` | **Yes** (only standard BigQuery table/model storage remains) |
| **`spark`** (`serverless` default) | Dataproc Serverless for Spark (Data Compute Unit (DCU) hours + shuffle storage) + BigQuery Storage Read/Write API | Executor vCPU/RAM duration (`dcu_milli_seconds` in `run_registry.job_telemetry` / `v_run_summary`) | **Yes** (`spark_mode = "serverless"`); if using `spark_mode = "cluster"` or `"connect"` against a user-managed cluster, delete the cluster when finished |
| **`vertex`** (Vertex AI `CustomJob`) | Vertex AI Training (vCPU-hours, RAM GB-hours, and optional GPU-hours) + BigQuery Storage Read/Write API | Worker machine shape × `workers` × wall-clock minutes | **Yes** |
| **`gce`** (Compute Engine (GCE) single VM) | Compute Engine (vCPU-hours, RAM GB-hours, boot disk, and optional GPU-hours) + BigQuery Storage Read/Write API | Single VM machine shape × wall-clock minutes | **Yes** — enforces triple-redundant self-deletion (`scheduling.maxRunDuration`, guest Container-Optimized OS (COS) `trap` REST self-delete, and launcher `finally`) |
| **`ray`** (`ray_mode = "vertex"` or `"gke"`) | Vertex AI `PersistentResource` (or Google Kubernetes Engine (GKE) node pools) vCPU/GPU-hours + BigQuery Storage Read/Write API | Head + worker node shapes × cluster lifetime (including `~5–10 min` cluster provisioning) | **Yes** when launched per run (ephemeral cluster is deleted in `finally`; run `python -m scale_forecasting.registry.ops reap-clusters` if a driver was force-killed) |
| **`gke`** (`gke_mode = "job"` or `"ray"`) | Google Kubernetes Engine (GKE) (cluster management fee + Autopilot pod resources or Standard node pool Compute Engine vCPU/GPU-hours) | Node pool vCPU/GPU-hours during job execution + GKE cluster management fee | **Ephemeral per-run cluster:** Yes. **Standing cluster (`create_gke = true`):** Node pools scale to `0` at rest, but the GKE cluster management fee (`~$0.10/hr` beyond the free tier) applies while the cluster exists |
| **`vertex_automl`** (`tabular_workflow` or `training_job`) | Vertex AI Pipelines, Dataflow (`feature_transform_engine`), Vertex AI AutoML Training (`train_budget_milli_node_hours`), Vertex AI Batch Prediction, BigQuery staging | `train_budget_milli_node_hours` (minimum `1,000` milli-node-hours = `1` node-hour) + Dataflow transform + Batch Prediction | **Yes** after the pipeline and batch prediction complete |

---

## 3. Always-on and ongoing costs (and how to turn them off)

With default Terraform settings (`create_composer = false`, `create_gke = false`), a deployed environment has **no standing compute**. The table below lists every optional resource that bills continuously while active and how to remove it.

| Resource | Default State | Estimated Ongoing Cost While Active | How to Turn It Off & Clean Up |
| :--- | :--- | :--- | :--- |
| **Cloud Composer 3 Environment** (`create_composer`) | **Off** (`false`) | Estimated `~$300–$400/month` continuous billing while active (minimum environment footprint + Cloud SQL / worker compute). | Set `create_composer = false` in `terraform/main/terraform.tfvars` and run `terraform apply`. **Leftover bucket note:** deleting Cloud Composer does **not** remove its managed Cloud Storage bucket (`<region>-<env-name>-<hash>-bucket`), so remove it explicitly with `gcloud storage rm -r gs://<composer-bucket>`. |
| **Standing Google Kubernetes Engine (GKE) Cluster** (`create_gke`) | **Off** (`false`) | CPU and GPU node pools scale to `0` nodes at rest (`$0` node compute when idle), while GKE charges a cluster management fee (`~$0.10/hr`, or `~$73/month` beyond the billing account's GKE free tier). | Set `create_gke = false` in `terraform/main/terraform.tfvars` and run `terraform apply` (or leave `create_gke = false` so `gke_submit` creates and destroys an ephemeral cluster per run). |
| **Persistent Runner VM** (`sf-runner` in `operations.md` §4) | **Not created** unless you run `gcloud compute instances create sf-runner` for multi-hour detached runs | Estimated `~$0.10–$0.15/hr` (`e2-standard-4` + `50 GB` disk) while the VM exists. | Delete immediately after your multi-hour run finishes: `gcloud compute instances delete sf-runner --project "$PROJECT" --zone "$ZONE" --quiet`. |
| **Orphaned Vertex Ray Clusters** (if a launcher was `SIGKILL`ed mid-run) | Cleaned up automatically on normal exit | Head + worker vCPU/GPU-hours until deleted (Vertex AI `PersistentResource` has no automatic idle timeout). | Preview and delete any orphaned Ray clusters with `uv run python -m scale_forecasting.registry.ops reap-clusters --yes`. |
| **BigQuery Tables, Cloud Storage & Artifact Registry** | **On** (holds the 100k synthetic seed, container image, and run registry) | Estimated pennies to a few dollars per month (`~1.5 GB` BigQuery storage + `~2 GB` Cloud Storage + `~4 GB` container image in Artifact Registry). | Prune old runs with `python -m scale_forecasting.registry.ops drop-run <RUN_ID> --yes` and `sweep-orphans --yes`, or tear down the main deployment (`terraform/main`) with `terraform destroy`. |

---

## 4. Order-of-magnitude run bands

The table below gives observed `us-central1` wall-clock and estimated spend bands for common workloads recorded in the **[Validation ledger](./validation.md)**.

| Workload | Typical Configuration | Services Billed | Wall-Clock Time | Estimated Cost Band (USD) |
| :--- | :--- | :--- | :--- | :--- |
| **Local Playground** (`3–10` series, offline) | `python -m scale_forecasting.playground` or [`notebooks/00_model_playground.ipynb`](./notebooks/00_model_playground.ipynb) | None (local CPU) | `~5–20 sec` | **`$0.00`** (no cloud project required) |
| **One-Time Terraform Bootstrap & 100k Seed** | `terraform apply` (`build_image = true`, `run_seed = true` at 100,000 series) | Cloud Build (`linux/amd64` image build), Dataproc Serverless Spark (`~8.5 min` seed batch), BigQuery Storage Write API, Cloud Storage | `~12–15 min` | **Estimated `~$0.25–$1.00`** (one-time; content-addressed so repeat applies do not rebuild or reseed) |
| **100-Series Smoke Run** (single CPU/SQL/GPU family) | `configs/smokes/01_serverless_cpu.json`–`41_gke_ray.json` (`series_limit = 50..100`) | Selected runtime (`spark`, `vertex`, `gce`, `ray`, `gke`, or `bigquery`) + BigQuery read/write | `~1–8 min` | **Estimated `~$0.05–$0.50`** per smoke run (excluding AutoML, below) |
| **Vertex AI AutoML / Tabular Workflow Run** | `configs/smokes/42_vertex_automl_tabular_workflow.json` (`train_budget_milli_node_hours = 1000`) | Vertex AI Pipelines, Dataflow, Vertex AI AutoML Training (1 node-hour minimum), Vertex AI Batch Prediction, BigQuery | `~45–90 min` | **Estimated `~$3–$22`** per run (dominated by Vertex AI AutoML training and batch prediction node-hours) |
| **10,000-Series Multi-Family Benchmark** | [`configs/all_families_10k_full.json`](https://github.com/statmike/scale-forecasting/blob/main/configs/all_families_10k_full.json) (`statistical` + `ml` + `deep_learning` + `native`, 2 backtest folds) | Dataproc Serverless / Ray / Vertex AI CPU & GPU worker-hours + BigQuery Storage API | `~20–60 min` | **Estimated `~$2–$10`** (scales with active deep-learning models and backtest folds) |
| **100,000-Series Full-Scale Production Run** | [`configs/explode_100k.json`](https://github.com/statmike/scale-forecasting/blob/main/configs/explode_100k.json) / [`configs/ray_100k.json`](https://github.com/statmike/scale-forecasting/blob/main/configs/ray_100k.json) | Dataproc Serverless Data Compute Unit (DCU) hours, Vertex AI / GKE / Ray multi-worker CPU & GPU hours, BigQuery Storage Read/Write API | `~25–90 min` | **Estimated `~$5–$35`** (varies with active model families, backtest windows, and GPU selection) |

---

## 5. Built-in cost controls

Five automated safeguards keep runs from over-provisioning or leaving orphaned cloud compute behind:

1. **Monthly Cloud Billing Budget (`terraform/main/modules/budget`):** Created during `terraform apply` with 50 %, 90 %, and 100 % email alert thresholds. (Google Cloud budgets send alerts; they do not hard-cap API spend.)
2. **Per-Family Zero-Idle Directed Acyclic Graph (DAG) Teardown (`dag.py`):** Each model family (`statistical`, `ml`, `deep_learning`, `automl`, `native`) runs as its own job and releases compute immediately when it finishes.
3. **3-Tier Dynamic Sizing & Live Quota Preflight (`resources/sizing.py`, `probes/`):** Matches `machine_type` and `workers` to the actual series count and live regional quota so a 100-series smoke test never allocates a 32-worker cluster.
4. **Triple-Redundant Compute Engine (GCE) Self-Deletion (`engines/vertex_engine.py`):** Every single-VM run configures `scheduling.maxRunDuration` + `instanceTerminationAction = "DELETE"`, a guest Container-Optimized OS (COS) `trap cleanup EXIT` self-delete hook, and a launcher `try ... finally` delete call.
5. **Deterministic Content-Addressed `run_id` & Resume (`--resume`):** Resuming a run reuses completed model families instead of paying to recompute them.

---

## 6. Pre-run duration & cost estimation

Before launching any cloud job, [`predict_run_duration`](./api/profiling.md) estimates critical-path wall-clock time (`p50`/`p90`) and approximate `us-central1` on-demand USD (`not a quote`) straight from your `RunConfig`.

The estimator accounts for Compute Engine (GCE) machine family and vCPU/GiB size (`e2`, `n1`, `n2d`, `n2`, `c2`), GPU accelerator type (`T4`, `L4`, `A100`, `A100_80GB`) × `accelerator_count`, managed-service surcharges and cluster head nodes, Vertex AI AutoML `train_budget_milli_node_hours` (including warm-start tuning discounts), and BigQuery on-demand scan bytes (`$6.25/TiB` plus BigQuery ML model/inference floor).

- **Offline preview (zero Google Cloud calls):** `--dry-run` (CLI), `forecaster.dry_run().duration_estimate` (SDK), and `validate_and_dry_run` (Model Context Protocol (MCP)) report the estimate immediately using `data.series_limit` (or an explicit `assumed 100 series` note when unbounded).
- **Live-panel & BigQuery dry-run calibration:** `--feasibility` (CLI) and `forecaster.feasibility()` (SDK) measure the actual series count and median history length from `data.source_table`, run a zero-cost BigQuery `dry_run=True` byte check when `native` SQL models are configured, and print the per-family breakdown.

To inspect the per-family table programmatically or calibrate timing priors from your own completed BigQuery runs, use the Python SDK:

```python
import scale_forecasting as sf

forecaster = sf.Forecaster.from_file("configs/ensemble_demo.json")
est = forecaster.predict_duration(n_series=10_000, median_n_obs=730)
print(est.summary())
print(est.to_dataframe())   # machine_type, gpu_type, total_p50_s, estimated_usd, pricing_basis

# Optional: fit timing priors against your own completed runs in BigQuery
cal = sf.Registry().calibrate_duration_model()
print(forecaster.predict_duration(n_series=10_000, calibration=cal).summary())
```

---

## Where next

- **[Choosing a runtime](./choosing_a_runtime.md)** — compare all 7 runtimes by workload fit, sharding, and operational model.
- **[Quota, sizing & scale proof](./quota_and_scale.md)** — inspect the 3-tier sizing formulas and 100k-series telemetry.
- **[Operations runbook](./operations.md)** — manage the registry, prune old runs (`drop-run`, `sweep-orphans`), and reap interrupted clusters (`reap-clusters`).
