# Notebook runtimes — Python versions, locally and on Colab

The 13 notebooks in `notebooks/` are first-class run drivers. Three (`00`, `09`, and `11`) run fully offline on your local machine, while the other ten orchestrate BigQuery, Dataproc, Vertex AI, Compute Engine (GCE), Google Kubernetes Engine (GKE), and Ray workloads over Application Default Credentials (ADC).

This guide maps which Python version and dependency extras each notebook needs — both locally and on Colab Enterprise — and explains how Terraform's preconfigured `sf-main` runtime template works.

## The one load-bearing fact: the project targets Python 3.11 everywhere

`.python-version` pins the workspace interpreter to **3.11.15**. Python **3.11** is the single tested, supported version across every cloud surface: the local `uv` kernel, the shared runtime image, every cluster, and the Colab Enterprise template.

The Python *package* itself supports Python 3.11 and 3.12 (`requires-python = ">=3.11,<3.13"`) for local and client-side use, while the cloud compute surfaces enforce the stricter 3.11 contract. See [version_matrix.md](./version_matrix.md) for the full breakdown of why 3.11 keeps Spark Connect and Vertex AI Ray in parity. The two notebooks that cross a live client↔cluster boundary (`03_spark_serverless_and_connect` and `04_ray_on_vertex_gpu`) are where that pin matters most.

The diagram below shows the three ways to execute all 13 notebooks on Python 3.11.

```mermaid
flowchart TD
    subgraph Surfaces["1. Three Ways to Run the Notebooks (Python 3.11)"]
        S1["One-Click Colab Enterprise<br/>sf-main Template<br/>(SF_* Env Baked In)"]
        S2["Headless Acceptance Harness<br/>notebook_acceptance<br/>(smoke / batch / full)"]
        S3["Local Kernel<br/>uv sync + ADC<br/>+ SF_* Env"]
    end

    NB["2. 13 Notebooks<br/>00_model_playground ..<br/>12_conversational_analytics_and_knowledge_catalog"]

    Cloud["3. Orchestrate &amp; Query Google Cloud<br/>BigQuery · GCE · Vertex AI · GKE<br/>Vertex AI AutoML · Dataproc Spark · Vertex Ray"]

    S1 & S2 & S3 --> NB --> Cloud
```

## Running locally

Ten of the 13 notebooks authenticate via Application Default Credentials (ADC) and read your `SF_*` environment variables. The three offline notebooks — `00_model_playground`, `09_custom_models_and_metrics`, and `11_auto_forecaster_and_autofocus` — run entirely on in-memory sample data with zero cloud calls.

To set up a local kernel that can run both offline and cloud notebooks, authenticate ADC, sync the development environment, and register the kernel with Jupyter:

```bash
gcloud auth application-default login          # ADC — required for cloud notebooks (01..08, 10, 12)
uv sync                                        # core + dev group ([gcp] clients, ipykernel, matplotlib)
uv run python -m ipykernel install --user --name scale-forecasting --display-name "scale-forecasting (uv)"
```

Select the **scale-forecasting (uv)** kernel when you open a notebook. Full kernel troubleshooting lives in [running_and_reviewing.md](./running_and_reviewing.md#notebooks-and-kernels).

### The `SF_*` identity (read by `Settings.resolve()`)

The five `SF_*` environment variables (and how to populate them from `terraform output`) are documented once in [running_and_reviewing.md](./running_and_reviewing.md#prerequisites). Every cloud notebook reads that same identity through `Settings.resolve()`, so you can either export the variables before launching Jupyter or set them in a top cell.

On Colab Enterprise, the Terraform-managed template bakes those variables directly into the runtime environment, so no setup cell is required (see [One-click open + run](#one-click-open--run-no-environment-cell) below).

## Per-notebook mapping

Every notebook runs on the single `sf-main` (Python 3.11) template. The table below lists each notebook's cloud compute target, Python pin, focus area, and locked bootstrap extras.

| Notebook | Cloud compute | Python | Notes | Extras the bootstrap locks | Colab template |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `00_model_playground` | none (fully local) | 3.11 | pure local sandbox across 37 models (5 families), 21 metrics, covariates, two-tier explainability & Forecasting: Principles and Practice (FPP3) reconciliation | none (core only) | `sf-main` |
| `01_bigquery_native_sql` | BigQuery | 3.11 | pure SQL (`arima_plus`, `timesfm`) + ensembling | `[gcp]` | `sf-main` |
| `02_vertex_and_gce_vms` | Compute Engine (GCE) Single-VM, Vertex AI `CustomJob` & Google Kubernetes Engine (GKE) Jobs | 3.11 | compares `gce` single-VM, `vertex` multi-worker sharding, and `gke` Indexed Jobs + feature attributions | `[gcp]` | `sf-main` |
| `03_spark_serverless_and_connect` | Dataproc Spark (`serverless` / `cluster` / `connect`) | 3.11 | Serverless Spark batch $\parallel$ BigQuery + interactive Spark Connect on runtime **2.3** | `[gcp]` + `[spark]` | `sf-main` |
| `04_ray_on_vertex_gpu` | Ray on Vertex AI & GKE (CPU & GPU) | 3.11 | client↔cluster Ray parity (2.47) + fractional GPU (`gpu_fraction=0.25`) | `[gcp]` (Ray client from the runtime, see below) | `sf-main` |
| `05_covariates_and_global_models` | Vertex AI / Spark + BigQuery | 3.11 | 3-tier covariates (`static`, `future`, `past`) + global cross-series ML + TreeSHAP feature attributions | `[gcp]` | `sf-main` |
| `06_hierarchical_reconciliation` | Vertex AI / Spark + BigQuery | 3.11 | multi-level hierarchy rollups + `bottom_up`, `wls_struct`, `mint_shrink` | `[gcp]` | `sf-main` |
| `07_hpo_backtesting_and_ensembles` | BigQuery + Vertex AI | 3.11 | Optuna Hyperparameter Optimization (HPO) + in-run, post-run (`reensemble`), and cross-run (`ensemble_runs`) ensembling | `[gcp]` | `sf-main` |
| `08_multi_engine_master_workflow` | Spark $\parallel$ Vertex / GKE / AutoML $\parallel$ BigQuery | 3.11 | multi-family parallel Directed Acyclic Graph (DAG) + `run_live()` monitoring + full diagnostic & explainability review | `[gcp]` | `sf-main` |
| `09_custom_models_and_metrics` | none (fully local) | 3.11 | author custom 1-file `BaseModel` & `BaseMetric` plugins offline | none (core only) | `sf-main` |
| `10_registry_operations_and_scale` | BigQuery (read-only + ops) | 3.11 | `Registry.doctor()`, live probes, Cloud Composer DAG emitter & cross-platform run review | `[gcp]` | `sf-main` |
| `11_auto_forecaster_and_autofocus` | none (fully local) | 3.11 | offline Glass-Box Auto-Forecaster, multi-branch autofocus, synthetic benchmarks & practitioner assessment | `[notebook]`, `[models-stats]`, `[models-trees]` | `sf-main` |
| `12_conversational_analytics_and_knowledge_catalog` | BigQuery (DataAgent + Knowledge Catalog) | 3.11 | Knowledge Catalog business glossary, DataProfile scans & stateful BigQuery Conversational Analytics `DataAgent` (`Registry.ask`) | `[gcp]` | `sf-main` |

Most notebooks only *orchestrate* remote compute — they submit jobs to Dataproc, Ray, Vertex AI, Compute Engine, or BigQuery, where remote Python executes the models. The two notebooks that cross a live client↔cluster serialization boundary rely directly on the 3.11 pin:

- **`04_ray_on_vertex_gpu`:** The Ray client package must match the cluster's `2.47` line so the `JobSubmissionClient` handshake succeeds instead of hanging with HTTP `524`. On Python 3.11, the `sf-main` runtime provides that matching client line.
- **`03_spark_serverless_and_connect`:** Interactive Spark Connect runs on **Dataproc runtime 2.3** (whose workers run Python **3.11**). Matching the `sf-main` kernel minor version avoids `PYTHON_VERSION_MISMATCH` during `applyInPandas` fan-out, and `03`'s bootstrap installs `[spark]` so `dataproc-spark-connect` is available.

Every cloud notebook's bootstrap cell locks the `[gcp]` extra from `uv.lock`, ensuring the BigQuery, Cloud Storage, Dataproc, and Vertex AI clients match tested versions rather than whatever ships in the base image. The offline notebooks omit `[gcp]` completely (`00` and `09` install core only; `11` adds `[notebook]`, `[models-stats]`, and `[models-trees]`). For `04`, the bootstrap leaves Ray to the `sf-main` runtime so the client stays aligned with the cluster's `2.47` line. See [runtime_dependencies.md](./runtime_dependencies.md#dependency-extras) for the full extras breakdown.

### How interactive Spark Connect ships code, dependencies, and identity

Unlike batch jobs, `applyInPandas` in `03_spark_serverless_and_connect` pickles a Python closure on the notebook kernel and runs it on remote Spark executors. Those executors need three things: third-party modeling packages, the `scale_forecasting` source tree, and a Service Account (SA) with Dataproc worker permissions.

Notebook `03` wires all three explicitly on the Spark `Session`:

1. It attaches `SF_CONTAINER_IMAGE` as the session's custom container so every executor has the locked dependencies.
2. It calls `spark.addArtifacts(zip, pyfile=True)` with the exact same `scale_forecasting.zip` built by `scale_forecasting.code_delivery`, so interactive Connect and Serverless batch execute byte-identical source code.
3. It runs the session as the compute Service Account (`SF_COMPUTE_SA`), which holds `roles/dataproc.worker` (`dataprocrm.nodes.mintOAuthToken`).

Remote batch runs need none of this notebook wiring because the batch launcher already attaches the container image and compute Service Account automatically.

## On Colab Enterprise

Terraform creates **one runtime template** (`sf-main`), which is a blueprint for the virtual machine backing a Colab Enterprise session. Templates cost nothing at rest and active runtimes idle-shutdown automatically, so Terraform enables `create_colab_templates = true` by default.

The table below summarizes the default template configuration.

| Template | Python | Extra | Use it for |
| :--- | :--- | :--- | :--- |
| `sf-main` | **3.11** | `.[ray,spark]` | **all 13** notebooks (`00`–`12`) |

After `terraform apply`, read the resource name from `terraform -chdir=terraform/main output -raw colab_main_runtime_template_id`.

### One-click open + run (no environment cell)

Every notebook header includes a **Run in Colab Enterprise** badge:

1. Click the badge to import the notebook straight into Colab Enterprise.
2. Create or attach a runtime from the `sf-main` template.
3. Click **Run all**.

No manual `SF_*` setup cell is needed on Colab Enterprise. Terraform bakes `SF_PROJECT_ID`, `SF_CONNECTION`, `SF_WAREHOUSE_URI`, `SF_DATASET_ID`, `SF_REGION`, and the batch/Ray infrastructure variables into the template's `software_config.env`. A freshly started runtime resolves `Settings.resolve()` immediately — the exact same identity used by headless acceptance runs below.

### Headless acceptance (verify every notebook runs green)

`scale_forecasting.notebook_acceptance` executes notebooks headlessly on the `sf-main` template via the Vertex AI `NotebookExecutionJob` API in Service Account (SA) mode (requiring no browser consent). It downloads each executed notebook from Cloud Storage and verifies that zero cells raised an error.

Because headless runs use the same environment-baked template as interactive sessions, a green acceptance run proves that the human one-click path works as well. Tiers escalate cost cumulatively (each tier includes every cheaper tier), as shown in the table below.

| Tier | Adds | Gate |
| :--- | :--- | :--- |
| `smoke` (default) | `00`, `01`, `09`, `10`, `11`, `12` (BigQuery-only & local) | `@gcp` (`SF_PROJECT_ID` + Application Default Credentials (ADC)) |
| `batch` | `02`, `03`, `05`, `06`, `07`, `08` (Vertex AI / Compute Engine / Dataproc batch) | `SF_ENABLE_NB_BATCH` |
| `full` | `04_ray_on_vertex_gpu` (live Ray GPU cluster) | `SF_ENABLE_NB_FULL` |

Run the acceptance suite through pytest or directly through the CLI:

```bash
# pytest wrapper (reads template ID and runner Service Account from `terraform output`):
uv run --active pytest -m gcp tests/integration/test_notebook_acceptance.py            # smoke
SF_ENABLE_NB_BATCH=1 uv run --active pytest -m gcp tests/integration/test_notebook_acceptance.py
SF_ENABLE_NB_FULL=1  uv run --active pytest -m gcp tests/integration/test_notebook_acceptance.py

# or the CLI directly:
uv run --active python -m scale_forecasting.notebook_acceptance --tier smoke \
  --project "$(terraform -chdir=terraform/main output -raw project_id)" \
  --main-template  "$(terraform -chdir=terraform/main output -raw colab_main_runtime_template_id)" \
  --service-account "$(terraform -chdir=terraform/main output -raw runner_sa)" \
  --gcs-output "gs://$(terraform -chdir=terraform/main output -raw code_bucket)"
```

**Locked package installation:** By default, each notebook's bootstrap cell exports frozen requirements from `uv.lock` using `uv` (installed on demand if absent), installs those exact versions, and editable-installs `scale-forecasting` with `--no-deps`. That keeps the notebook kernel byte-identical to the runtime container and Dataproc packed virtual environment.

If you prefer faster cold starts over lazy bootstrap installation, set `install_via_post_startup = true` on the Terraform Colab module to run the same `uv` lockfile install at runtime-creation time. This flag stays off by default because Google marks the post-startup-script field deprecated and some organizations block it.

**Networking:** Templates attach the project Virtual Private Cloud (VPC) by default (`colab_attach_network = true`) because the greenfield Terraform stack builds a custom VPC with no `default` network. Attached runtimes reach the internet without external IPs through Cloud Network Address Translation (NAT) and Private Google Access from `modules/network`, staying compliant with `compute.vmExternalIpAccess = DENY` organization policies. Set `colab_attach_network = false` only in brownfield projects that have a usable `default` network and permit external IPs.

### Maintenance note — the py311 pin

The Google Terraform provider cannot yet set a Colab template's Python version directly (see [hashicorp/terraform-provider-google#25217](https://github.com/hashicorp/terraform-provider-google/issues/25217)), so the Terraform module pins `sf-main` to `py311` through a tolerant REST `PATCH`.

Leaving the template on Colab's floating `Latest` channel would silently advance the kernel to Python 3.12+, breaking Ray `2.47` client↔cluster parity and `03_spark_serverless_and_connect` (whose Dataproc 2.3 workers run 3.11). When a Colab Python release approaches **end-of-availability**, Colab auto-upgrades pinned templates to `Latest` — bump `colab_main_release_name` and re-apply before that date. Track supported releases in the [Colab Enterprise runtime docs](https://cloud.google.com/colab/docs/runtimes).

---

See also: [running_and_reviewing.md](./running_and_reviewing.md) (the operator loop + kernel setup) · [configuration_reference.md](./configuration_reference.md) (every config field) · [deploying_on_gcp.md](./deploying_on_gcp.md) (the Terraform stack).
