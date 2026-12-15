# Deploying on GCP — a reviewer's guide to the Terraform

Before running `terraform apply` in an enterprise Google Cloud project, security and platform teams want to know exactly what gets created and why every Identity and Access Management (IAM) grant exists. This guide is the architecture companion to [Getting started](./getting_started.md#4-connect-to-or-deploy-your-google-cloud-project) so you can inspect every module, permission, and brownfield override before touching a project.

Every Terraform module header also explains its own resources inline. If this summary and a module comment ever diverge, treat the comment next to the resource as authoritative.

- **Terraform root:** [`terraform/`](https://github.com/statmike/scale-forecasting/tree/main/terraform); step-by-step commands live in [`terraform/README.md`](https://github.com/statmike/scale-forecasting/blob/main/terraform/README.md).
- **Ownership boundary:** Terraform owns the *containers* (project, BigQuery dataset, Cloud Storage buckets, BigLake connection, network, Service Accounts (SAs), and IAM roles). The Python application owns the *tables* — the 4 source tables, 5 registry tables, and 11 analytical SQL views are defined once in `src/scale_forecasting/registry/ddl.py` and `views.py` and created via `registry.tables.ensure_tables()`, avoiding Data Definition Language (DDL) drift between HashiCorp Configuration Language (HCL) and Python.

---

## The shape: two stages

Terraform separates project bootstrap from the main infrastructure stack so state stays remote and shareable. The diagram below shows the two stages in order.

```mermaid
flowchart TD
    subgraph Stage1["Stage 1 · terraform/bootstrap/ (Local State, Once)"]
        B1["GCP Project (optional) +<br/>Billing Link"]
        B2["Cloud Storage State Bucket<br/>({project_id}-tfstate)"]
        B1 --> B2
    end
    subgraph Stage2["Stage 2 · terraform/main/ (Remote State)"]
        M_API["1. apis<br/>(Enable Google Cloud APIs)"]
        M_CORE["2. Foundation Modules<br/>iam · storage · bigquery · budget<br/>network · container"]
        M_DATA["3. Data &amp; Verification<br/>seed (100k series) · smoke"]
        M_WORK["4. Interactive &amp; Scheduled<br/>colab (sf-main) · composer<br/>gke (optional)"]
        M_API --> M_CORE --> M_DATA --> M_WORK
    end
    Stage1 --> Stage2
```

**Why two stages?** Terraform needs a durable Cloud Storage bucket for shared state, yet a bucket cannot hold the state describing its own creation. Stage 1 (**bootstrap**) runs once with local state to create the project (optional) and the state bucket; Stage 2 (**main**) stores its state inside that bucket and provisions everything else.

Bootstrap costs nothing at rest (an empty versioned bucket is free) and never mutates your local `gcloud` or Application Default Credentials (ADC) default project.

---

## What one `terraform apply` builds

`terraform/main/main.tf` declares modules in dependency order, starting with `apis` because downstream services fail until their Google Cloud APIs are enabled. The table below summarizes every module.

| Module | Creates | Notes |
| :--- | :--- | :--- |
| `apis` | Enables the ~21 Google Cloud APIs the platform uses | `disable_on_destroy = false` so a teardown never disables APIs shared by other workloads |
| `iam` | Two Service Accounts (SAs), least-privilege roles, and three custom IAM roles | See [Permissions](#permissions-why-each-is-granted-and-who-uses-it) for the rationale behind every grant |
| `storage` | Three Cloud Storage buckets: `warehouse`, `artifacts`, `code` | Separate buckets rather than folder prefixes — see [Storage](#storage-three-buckets-on-purpose) |
| `bigquery` | The dataset + the BigLake (Cloud Resource) connection | Tables are created by Python (`ensure_tables`), not Terraform; the connection backs the Apache Iceberg source variant |
| `budget` | Monthly billing budget with 50/90/100 % alert thresholds | Budgets send email alerts; they do not hard-cap API spend |
| `container` | Artifact Registry Docker repo **and the Cloud Build run that fills it** | Builds and pushes the shared runtime image on apply (`build_image`, content-addressed on `docker/`) — see [The runtime image](#the-runtime-image) |
| `network` | Virtual Private Cloud (VPC) + subnet + firewall + Private Services Access (PSA) peering + Cloud Network Address Translation (NAT) + Private Service Connect Interface (PSC-I) attachment | Serverless compute needs Private Google Access; Ray needs the private path — see [Networking](#networking-what-each-piece-is-for) |
| `composer` | *(gated, off by default)* Cloud Composer 3 (Airflow) environment | The primary at-rest cost (`~$300–$400/month` when enabled); controlled by `create_composer` |
| `gke` | *(gated, off by default)* Standing Google Kubernetes Engine (GKE) cluster with scale-to-zero CPU & GPU node pools | Off by default (`create_gke = false`); `gke_submit` can also provision an ephemeral GKE cluster per job |
| `seed` | *(on by default)* Dataproc Serverless batch that generates the example dataset | Runs once on first apply and waits for completion — see [The example dataset](#the-example-dataset) |

The core infrastructure — buckets, empty dataset, Service Accounts, connection, and networking — costs nothing at rest. Only two one-time build steps run by default on the first apply: the **runtime-image build** and the **example-data seed**.

### The runtime image

`build_image` defaults to **true**, so the first `terraform apply` doesn't just create the empty
Artifact Registry repo — it **fills it**. The `container` module runs `gcloud builds submit` against
the repo's own [`docker/cloudbuild.yaml`](https://github.com/statmike/scale-forecasting/blob/main/docker/cloudbuild.yaml), building the shared Spark/Ray
runtime image from [`docker/Dockerfile`](https://github.com/statmike/scale-forecasting/blob/main/docker/Dockerfile) and pushing it to the repo. This
matters because *everything downstream pulls that image* — the seed batch below, and every forecast
engine. Without it, a fresh deploy with `run_seed = true` would fail: the seed batch would try to
pull an image that doesn't exist yet. One apply now does the whole chain: repo → image → seed.

- **It's content-addressed on `docker/`.** The build is triggered by an md5 of the `Dockerfile` and
  `requirements.txt` (the two files that define the image), so it runs on the **first** apply and
  re-runs **only** when those change. A source-code edit does **not** rebuild it — application code
  ships to jobs at runtime via `python_file_uris` (see the seed module), never baked into the image.
- **Cost/mechanics.** A Cloud Build run is a few minutes and cents of build time. The image is
  `linux/amd64` (Dataproc Serverless requires amd64; Cloud Build's default workers are amd64, so a
  plain `docker build` produces the right architecture — no emulation).
- **Requirements.** The machine running Terraform needs the `gcloud` CLI (Terraform shells out to it).
  If `enable_apis = false`, an admin must have already enabled `cloudbuild.googleapis.com`.
- **Escape hatch.** Set `build_image = false` if you build and push the image yourself (CI or an
  air-gapped registry) — then push it to the tag the seed/engines consume (`seed_image_tag`, default
  `latest`) before running any compute. The equivalent manual command is documented in the `container`
  module header and `docker/cloudbuild.yaml`.

### The example dataset

`run_seed` defaults to **true**, so a fresh deploy comes with data to forecast against immediately —
the "solution-in-a-box" promise. On the **first** `terraform apply` the `seed` module submits a
Dataproc Serverless Spark batch that:

- generates **100,000 deterministic synthetic time series** (`seed_num_series`, default `100000`;
  reproducible from `seed_master_seed`), and
- writes them to **both** source tables — `source_series_iceberg` (managed Apache Iceberg on GCS) and
  `source_series_native` (native BigQuery) — from a **single generated panel** (Spark `.cache()`s the
  DataFrame and writes it twice), so the series are **byte-identical across formats**. That's the
  point: you can benchmark Iceberg vs native storage on the *same* data.

Two things worth knowing about cost and re-runs:

- **`terraform apply` blocks** until the batch finishes (`~8.5 min` of compute at 100k series, estimated `~$0.15`; the Terraform provider wait extends to 60 minutes to absorb provisioning).
- **The batch is content-addressed** — its id embeds the series count, run label, and an md5 of the
  seed source. Terraform won't re-run an existing batch, so the seed runs **once** and does *not*
  re-spend on later applies unless you change `seed_num_series`, `seed_run_label`, or the seed code.
  Reseeds are deliberate, never per-apply.
- **Re-seeding soon after a `direct` seed?** The Iceberg variant clears with `DELETE WHERE TRUE`,
  which is blocked by the Storage Write API's ~90-min streaming buffer right after a `direct` write —
  so an immediate re-seed should use `seed_write_method = "indirect"` (no buffer) or wait it out. The
  native variant is unaffected (it clears with `TRUNCATE`).

To skip the example data entirely (you'll point runs at your own source table), set
`run_seed = false`. To smoke-test cost/runtime first, set `seed_num_series = 100` (cents, ~2 min),
review, then rerun at `100000`. Select one format with `seed_variant = "iceberg"` or `"native"`
(default `"both"`).

> The **same generator** produces the local playground's sample panel — see the
> [local quickstart](./getting_started.md#2-fit-your-first-forecast-locally-no-cloud-no-credentials). `playground.sample_data()` calls the identical
> `generate_panel()` with the same master seed, just 3 series in-memory instead of 100k written to
> BigQuery. So what you explore locally is a small slice of the same deterministic dataset the cloud
> seed materializes (same code path locally and at scale).

---

## Greenfield vs brownfield

The same Terraform configuration supports both fresh sandbox projects and locked-down enterprise projects through a small set of `create_*` toggles (all defaulting to the greenfield quickstart):

- **Greenfield:** A fresh project you fully control. Leave every toggle at its default and Terraform builds the entire environment.
- **Brownfield:** A managed enterprise project where platform administrators already own the project, Virtual Private Cloud (VPC), Service Accounts (SAs), or enabled APIs. Flip off what admins manage and pass the existing resource IDs via variables.

The table below lists every Bring Your Own (BYO) override toggle and what to supply when disabled.

| Variable | Default | Turn off / change when… | What you must supply instead |
| :--- | :--- | :--- | :--- |
| `enable_apis` | `true` | An admin already enabled the APIs | Nothing — ensure required APIs are enabled |
| `enable_bq_agent` | `true` | Your org restricts Conversational Analytics APIs | Flip **off** to skip Knowledge Catalog + BigQuery Conversational Analytics APIs and `DataAgent` Identity and Access Management (IAM) grants |
| `create_service_accounts` | `true` | You bring your own Service Accounts | `runner_sa_email` + `compute_sa_email` (with grants managed by your admin) |
| `create_network` | `true` | Your org already manages a VPC | `subnetwork_uri` — a subnet with **Private Google Access** + an **internal-ingress** firewall rule |
| `create_composer` | `false` | You want scheduled Directed Acyclic Graph (DAG) runs | Flip **on** (starts the estimated `~$300–$400/mo` continuous Composer 3 meter); flip off to stop it, and delete the Composer-created `<region>-<env>-*-bucket` in Cloud Storage if you no longer need its DAGs/logs |
| `create_gke` | `false` | You want a standing Google Kubernetes Engine (GKE) cluster (`SF_GKE_CLUSTER`) | Flip **on** (node pools scale to `0` at rest; GKE cluster management fee applies while enabled — see [Cost estimates & controls](./cost_estimates.md)) |
| `build_image` | `true` | You build/push the runtime image yourself (Continuous Integration (CI) / air-gapped) | Push your image to `seed_image_tag` before running compute |
| `run_seed` | `true` | You bring your own source table (skip the example data) | Flip **off** and point runs at your own `source_series_*` table |
| `create_project` *(bootstrap)* | `true` | Your org pre-creates projects | An existing `project_id` |

Every module follows the exact same BYO pattern: `create = false` skips resource creation and passes your existing resource cleanly through to module outputs.

**One brownfield gotcha:** When bringing your own VPC, the target subnet *must* enable Private Google Access and an internal-ingress firewall rule. Dataproc Serverless executors communicate across arbitrary internal ports and reach BigQuery, Cloud Storage, and Artifact Registry without external IPs — missing either rule causes failures at batch submission rather than during `terraform apply`.

---

## GCP services, and how each is used

The `apis` module enables exactly these, grouped by what they're for:

**Data + lineage + conversational analytics**
- **BigQuery** (`bigquery.googleapis.com`, `bigquerystorage.googleapis.com`) — the run registry (five native tables: `run_registry`, `run_jobs`, `forecast_metadata`, `forecast_predictions`, `backtest_oof` + eleven curated analytical views),
  the BigQuery-native models (`ARIMA_PLUS`, `TimesFM`, SQL-only), and the example
  input tables. This is the system's spine: every run's config, metrics, forecasts, feature attributions, and artifact
  links land here, stamped with table, view, and column descriptions at creation.
- **Knowledge Catalog & BigQuery Conversational Analytics** (`dataplex.googleapis.com`, `geminidataanalytics.googleapis.com`, `cloudaicompanion.googleapis.com`; controlled by `enable_bq_agent = true`) — backs `scale_forecasting.bq_agent` (`Registry().ensure_bq_agent()`, `Forecaster.ask()`, `output.ensure_bq_agent`): syncs the 44-term Forecasting Business Glossary and DataProfile scans into Knowledge Catalog and registers a stateful BigQuery `DataAgent` scoped strictly to the registry's tables/views and discovered source tables. Free at rest.
- **BigLake / Cloud Resource connection** (`bigqueryconnection.googleapis.com`) — the managed-Iceberg
  source variant (`source_series_iceberg`) reads/writes its GCS files *through* this connection's
  Google-managed service agent, not through the caller. The registry tables are native and need no
  connection; the connection exists only for the Iceberg input format.
- **Cloud Storage** (`storage.googleapis.com`) — three buckets (below).

**Compute runtimes (one runtime per family job)**
- **Dataproc Serverless & Clusters** (`dataproc.googleapis.com`) — the Spark engine (`serverless`, `cluster`, `connect`) and the seed batch.
- **Vertex AI** (`aiplatform.googleapis.com`) — Ray on Vertex (`PersistentResource`), serverless Vertex AI `CustomJob` (`runtime="vertex"`), and Vertex AI AutoML & Tabular Workflows (`runtime="vertex_automl"`, `PipelineJob`, `AutoMLForecastingTrainingJob`, `BatchPredictionJob`).
- **Dataflow & Pipelines** (`dataflow.googleapis.com`, `pipelines.googleapis.com`) — used by Vertex AI Tabular Workflows for Forecasting (`feature_transform_engine` Dataflow step inside the managed Kubeflow Pipeline).
- **Google Kubernetes Engine** (`container.googleapis.com`) — GKE Indexed Jobs (`gke_mode="job"`) and Ray on GKE (`gke_mode="ray"` / `ray_mode="gke"`).
- **Compute Engine** (`compute.googleapis.com`) — both the single-VM container runtime (`runtime="gce"`) and the networking substrate (VPC, subnet, firewall, Cloud NAT, and PSC-I network attachment).
- **Service Networking** (`servicenetworking.googleapis.com`) — Private Services Access peering, the
  private path Vertex Managed Ray needs to reach the cluster over internal IPs.

**Image supply chain**
- **Artifact Registry** (`artifactregistry.googleapis.com`) — holds the one shared Spark/Ray/Vertex/GCE/GKE runtime
  image, so the *same* code + deps run across all container runtimes.
- **Cloud Build** (`cloudbuild.googleapis.com`) — builds that image from `docker/Dockerfile` on the
  first apply (`build_image`, on by default).

**Orchestration + governance**
- **Composer** (`composer.googleapis.com`) — Composer 3 (Airflow), gated off by default; schedules
  and fans out the pipeline when you turn it on.
- **Cloud Billing + Budgets** (`cloudbilling.googleapis.com`, `billingbudgets.googleapis.com`) — link
  the project to billing and create the budget/alerts.
- **IAM + Resource Manager + Service Usage** (`iam`, `cloudresourcemanager`, `serviceusage`) — service
  accounts, project-level role bindings, and API enablement itself.

### Storage: three buckets on purpose

`warehouse`, `artifacts`, and `code` are separate buckets rather than prefixes inside one bucket because Cloud Storage applies Identity and Access Management (IAM), versioning, lifecycle, and `force_destroy` policies at the bucket level:

- **`warehouse`:** The BigLake connection's service agent receives object access scoped to *this bucket only*. Combining all three into one bucket would expose deployed code and model artifacts to that grant.
- **`artifacts`:** Holds persisted fitted models tied to `forecast_metadata` lineage, so it never enables `force_destroy` or aggressive Time to Live (TTL) expiration.
- **`code`:** Holds derivable deploy zips (the source of truth is Git), so it allows `force_destroy` and is the only bucket with a noncurrent-version lifecycle rule (pruning archived versions beyond the 3 most recent after 30 days).

All three buckets enforce **uniform bucket-level access** (no legacy Access Control Lists (ACLs)) and **`public_access_prevention = enforced`** so anonymous access stays hard-blocked regardless of organization policy. Cloud Storage bills by bytes and operations rather than bucket count, so separating policies costs nothing.

### Networking: what each piece is for

The `network` module creates six focused resources so both Dataproc Serverless and Vertex AI Ray work cleanly without external IPs:

- **Virtual Private Cloud (VPC) + custom subnet** with **Private Google Access:** Fresh projects here have no `default` network, and serverless compute needs private reachability to Google APIs.
- **Internal-ingress firewall** (subnet Classless Inter-Domain Routing (CIDR) range only): Lets Dataproc Serverless driver and executors talk across arbitrary internal ports.
- **Private Services Access (PSA) peering:** Vertex AI Managed Ray runs clusters in a Google tenant project and peers them into your VPC; without PSA, the dashboard endpoint is unreachable off-cluster.
- **PSA-range ingress firewall:** Permits the Ray Jobs submission handshake sourced from the reserved peering range rather than the subnet CIDR.
- **Cloud Network Address Translation (NAT):** Gives VPC-attached clients outbound-only internet access with no external IP (compliant with `compute.vmExternalIpAccess = DENY` org policies) so runtimes can reach package indexes when needed.
- **Private Service Connect Interface (PSC-I) network attachment:** Vertex AI's private path into your VPC (`ACCEPT_AUTOMATIC` auto-accepts the Vertex tenant project so the service agent only needs consume permissions).

Dataproc Serverless requires only the subnet and Private Google Access; PSA, PSC-I, and Cloud NAT support the Ray private path.

---

## Permissions: why each is granted, and who uses it

Every Identity and Access Management (IAM) binding follows **least privilege**. Wherever a predefined role would over-grant, Terraform defines a **custom role** with only the exact permissions required, and every path uses Application Default Credentials (ADC) or impersonation — **never** static Service Account (SA) JSON keys.

### The two service accounts

The deployment separates job orchestration from worker execution using two dedicated Service Accounts, summarized below.

| SA | Who runs as it | What it does |
| :--- | :--- | :--- |
| `scale-forecasting-runner` | The orchestrator (you locally, Colab Enterprise, or Cloud Composer) | Reads/writes BigQuery, submits Dataproc, Ray, Vertex `CustomJob`, Compute Engine (GCE), Google Kubernetes Engine (GKE), and Vertex AI AutoML jobs, and manages ephemeral clusters/VMs |
| `scale-forecasting-compute` | Attached to Dataproc, Ray, Vertex `CustomJob`, GCE, GKE, and Vertex AI AutoML **workers** | Reads BigQuery data, writes Cloud Storage artifacts, and runs worker compute |

`scale-forecasting-runner` holds `roles/iam.serviceAccountUser` on `scale-forecasting-compute` so it can attach the compute SA to launched worker jobs without keys.

### Runner SA roles

The table below lists every project-level role bound to `scale-forecasting-runner`.

| Role | Why | Custom? |
|------|-----|---------|
| `roles/bigquery.dataEditor` | Write registry rows + create the registry tables | predefined |
| `roles/bigquery.jobUser` | Run queries / load jobs | predefined |
| **`sfConnectionDelegate`** | Get + use + **delegate** the BigLake connection (delegate is what lets it create managed-Iceberg tables *through* the connection's agent) | **custom** |
| `roles/storage.objectAdmin` | Read/write the warehouse + artifacts + code buckets | predefined |
| `roles/dataproc.editor` | Submit Dataproc Serverless batches and manage ephemeral Dataproc clusters | predefined |
| `roles/aiplatform.user` | Submit Ray-on-Vertex jobs, Vertex AI `CustomJob`s, and Vertex AI AutoML `PipelineJob` / `BatchPredictionJob`s | predefined |
| `roles/dataflow.developer` | Allow Vertex AI Tabular Workflows (`automl_mode="tabular_workflow"`) to launch Dataflow feature-transform jobs | predefined |
| `roles/compute.instanceAdmin.v1` | Create and delete ephemeral single-VM Compute Engine (`runtime="gce"`) instances and read regional Compute Engine quotas (`compute.regions.get`) | predefined |
| `roles/serviceusage.serviceUsageConsumer` | Read live Service Usage consumer quota limits (`serviceusage.quotas.get`) across `compute`, `aiplatform`, and `dataproc` for dynamic 6-runtime preflight before job launch | predefined |
| `roles/container.admin` | Create/delete ephemeral GKE clusters and submit Kubernetes `Job`/`Deployment` manifests (`runtime="gke"`) | predefined |
| **`sfRayClusterManager`** | Create + delete + get + list the Ray cluster it runs on | **custom** |
| `roles/dataplex.catalogEditor` + `roles/dataplex.dataScanEditor` | Sync the Knowledge Catalog Forecasting Business Glossary, EntryLinks, and DataProfile scans (`enable_bq_agent = true`) | predefined |
| `roles/geminidataanalytics.dataAgentOwner` + `roles/geminidataanalytics.queryDataUser` + `roles/cloudaicompanion.user` | Register/update stateful BigQuery Conversational Analytics `DataAgent`s and execute multi-turn natural-language registry queries (`enable_bq_agent = true`) | predefined |
| `roles/composer.worker` | Allow Cloud Composer 3 environment workers to run as `scale-forecasting-runner` when `create_composer = true` | predefined |

### Compute SA roles

The table below lists every role bound to `scale-forecasting-compute`, which runs inside worker containers and VMs.

| Role | Why | Custom? |
|------|-----|---------|
| `roles/bigquery.dataEditor` | Read `source_series`, write results | predefined |
| `roles/bigquery.jobUser` | Run queries | predefined |
| `roles/bigquery.readSessionUser` | Storage Read API — Spark, Ray, Vertex, GCE, and GKE workers read the input panel | predefined |
| **`sfConnectionDelegate`** | Get + use + delegate the BigLake connection | **custom** |
| `roles/storage.objectAdmin` | Read/write model artifacts and staging markers | predefined |
| `roles/dataproc.worker` | Batch runtime SA: logs, metrics, staging | predefined |
| `roles/aiplatform.user` | Execute Vertex AI Pipeline components (`tabular_workflow`) and `BatchPredictionJob` steps | predefined |
| `roles/dataflow.developer` + `roles/dataflow.worker` | Launch and execute Dataflow workers inside Vertex AI Tabular Workflows (`feature_transform_engine`) | predefined |
| `roles/compute.instanceAdmin.v1` | Allow Compute Engine (GCE) single-VM (`runtime="gce"`) guest Container-Optimized OS (COS) `trap cleanup EXIT` REST API self-delete on completion | predefined |
| `roles/artifactregistry.reader` | Pull the shared runtime image | predefined |
| `roles/container.defaultNodeServiceAccount` | GKE worker node telemetry and system logging/monitoring | predefined |

### Why three custom roles instead of predefined ones

Each custom role exists because the one permission we actually need ships *only* inside a much broader
predefined role that would over-grant:

- **`sfConnectionDelegate`** — creating managed-Iceberg tables through the connection needs
  `bigquery.connections.delegate`. Among predefined roles that permission ships **only** in
  `connectionAdmin`, which also carries `setIamPolicy` + delete. We take the three exact permissions
  (`connections.get` / `.use` / `.delegate`) instead.
- **`sfRayClusterManager`** — headless Ray must create and delete its own cluster (a Vertex
  `PersistentResource`). `create`/`delete` on persistent resources ship **only** in
  `aiplatform.admin` (440+ permissions). We take the four exact permissions instead.
- **`sfNetworkAttachmentConsumer`** — consuming a PSC-I attachment needs
  `compute.networkAttachments.get`/`.use`/`.update`/`.list`. `networkAdmin` would cover them but
  grants project-wide network admin to a service agent. We take the four exact permissions instead.

### Grants to Google-managed service agents (not the two SAs)

A few grants go to Google's own service agents, because these managed services reach back into your
project *as themselves*:

- **The BigLake connection's service agent** gets `storage.objectUser` **and**
  `storage.legacyBucketReader` on the warehouse bucket. It needs *both* because the Storage Write API
  streaming path checks object access **and** `storage.buckets.get`, and no single predefined role
  carries both without over-granting (only `storage.admin` does). With object access alone,
  `append_rows` fails 403 on `storage.buckets.get`.
- **The Vertex AI service agent** gets `roles/compute.networkUser` **plus** the custom
  `sfNetworkAttachmentConsumer` role, so the managed Vertex tenant can reach back through the PSC-I
  attachment into your VPC. This is the single-project topology, where Google's docs prescribe the
  broader `compute.networkAdmin`; this deployment takes the *leaner* `networkUser` (for the
  `compute.subnetworks.use` that interface-IP allocation needs) plus the four exact attachment verbs
  in the custom role. A further trim to a subnet-scoped custom role is possible but not applied here
  (over-tightening the interface-IP grant silently 403s cluster creation).
- **The Cloud Build SA** (the project's Compute Engine default SA) gets `cloudbuild.builds.builder` +
  `artifactregistry.writer`, scoped to exactly the build-and-push path, so `gcloud builds submit` can
  build the runtime image and push it to Artifact Registry.

In brownfield mode (`create_service_accounts = false`) the `iam` module grants **nothing** — your
admin owns all of the above, and you simply hand in the two SA emails.

### Human users (running jobs + notebooks)

The Terraform grants roles to the two **service accounts**, not to people — so a **human** who will
submit runs or drive the notebooks needs their own grants on top. The design keeps this small: the
data-plane power lives on the SAs, and a human mostly needs permission to **act as** the right SA and
to **read results**. There are two personas, and a workshop presenter is usually both.

**Notebook user (Colab Enterprise).** The deployed runtime templates **execute as the runner SA**
(`colab` module `service_account = runner_email`), which already holds every BigQuery / Storage /
Dataproc / Ray role. So a notebook user needs almost nothing on the data itself — only the right to
launch a runtime that runs as that SA:

| Role | Granted on | Why |
|------|-----------|-----|
| `roles/aiplatform.user` | project | Create + use Colab Enterprise runtimes from the `sf-main` template. |
| `roles/iam.serviceAccountUser` | the **runner** SA | Launch a runtime that runs **as** the runner SA (which carries the data roles). Without it, runtime creation is denied. |
| `roles/bigquery.dataViewer` + `roles/bigquery.jobUser` | project | *Optional* — only to browse the registry tables/views yourself in **BigQuery Studio**. The notebooks read as the runner SA, so this is for the human's own console poking. |

**CLI submitter (populating the run history — the workshop's Act 1).** Running
`python -m scale_forecasting.submit` / `ray_submit` from **Cloud Shell** (or locally) under your own
identity, you submit jobs that
**run as the compute SA** — so you need job-submission roles **plus** the right to act as that SA, and
write access to the code bucket the submitter stages the package zip into:

| Role | Granted on | Why |
|------|-----------|-----|
| `roles/dataproc.editor` | project | Submit Dataproc Serverless batches (`submit.py`, the Spark explode engine). |
| `roles/aiplatform.user` | project | Submit Ray-on-Vertex jobs (`ray_submit.py`). |
| **`sfRayClusterManager`** | project | Create + delete the autoscaling Ray cluster `ray_cluster` stands up (the same custom role the runner uses). Ray only. |
| `roles/iam.serviceAccountUser` | the **compute** SA | The batch/cluster runs **as** the compute SA; submitting a job that impersonates it requires this. |
| `roles/storage.objectAdmin` | the **code** bucket | The submitter stages the code zip + launcher to `gs://<project>-code/` before submitting. Bucket-scoped, not project-wide. |
| `roles/bigquery.jobUser` + `roles/bigquery.dataViewer` | project | Resolve the config and review results (`v_run_summary` / `v_model_leaderboard`) after the run lands. |

> **Why direct grants and not impersonation here.** The runner SA already holds the full submission
> role set, so an alternative is to grant the human `roles/iam.serviceAccountTokenCreator` on the
> runner and `login --impersonate-service-account=<runner>` — inheriting everything with no direct
> data grants. We document the **direct** grants above because they're explicit and easy to reason
> about on stage; the impersonation path is a valid, keyless alternative if your org prefers it.

All of the above are grants to a **human principal** (`user:you@example.com` or a `group:`), e.g.:

```bash
PROJECT=<your project_id>
RUNNER=scale-forecasting-runner@$PROJECT.iam.gserviceaccount.com
COMPUTE=scale-forecasting-compute@$PROJECT.iam.gserviceaccount.com
USER=user:presenter@example.com     # or group:workshop-attendees@example.com

# Notebook user (Colab Enterprise):
gcloud projects add-iam-policy-binding $PROJECT --member=$USER --role=roles/aiplatform.user
gcloud iam service-accounts add-iam-policy-binding $RUNNER --member=$USER --role=roles/iam.serviceAccountUser
gcloud projects add-iam-policy-binding $PROJECT --member=$USER --role=roles/bigquery.dataViewer
gcloud projects add-iam-policy-binding $PROJECT --member=$USER --role=roles/bigquery.jobUser

# CLI submitter (Act 1) — additionally:
gcloud projects add-iam-policy-binding $PROJECT --member=$USER --role=roles/dataproc.editor
gcloud iam service-accounts add-iam-policy-binding $COMPUTE --member=$USER --role=roles/iam.serviceAccountUser
gcloud projects add-iam-policy-binding $PROJECT --member=$USER --role=roles/aiplatform.user
gcloud projects add-iam-policy-binding $PROJECT --member=$USER --role=projects/$PROJECT/roles/sfRayClusterManager
gcloud storage buckets add-iam-policy-binding gs://$PROJECT-code --member=$USER --role=roles/storage.objectAdmin
```

For a workshop, grant a **group** once and add attendees to it — one binding, not one per person.

---

## What you get back (outputs)

After `terraform apply`, `terraform output` gives you the values the application config and the seed
job consume — the dataset id, the BigLake connection ref, the warehouse URI, the three bucket names,
the two SA emails, the runtime-image repo path, and (for the Ray private path) the subnet URI,
network id, and PSC-I attachment id. These feed the run config and the `SF_*` environment the writers
resolve; see the notebooks and `terraform/README.md` for the exact wiring.

---

## Before you run it

- Read [`terraform/README.md`](https://github.com/statmike/scale-forecasting/blob/main/terraform/README.md) for the exact command sequence (bootstrap →
  main) and the cost note.
- **`gcloud` CLI required** on the machine running Terraform (unless `build_image = false`) — the main
  stage shells out to `gcloud builds submit` to build the runtime image.
- **Three levers cost money.** `build_image` is **on by default** — the first apply runs a one-time Cloud Build (a few minutes, cents) to build and push the runtime image, rebuilding only when `docker/` dependencies change. `run_seed` is **on by default** — the first apply runs the example-data seed batch once (estimated `~$0.15` / `~8.5 min` at 100k series; set `seed_num_series = 100` to smoke-test first, or `run_seed = false` to skip). `create_composer` is **off by default** — the primary ongoing at-rest cost.
- Run `terraform plan` and read it. Nothing is created until `apply`, and the plan is the honest
  preview of exactly what this document describes.
- **Check your quota against the scale you actually want.** Terraform creates nothing that needs an
  unusual allowance, so the apply will succeed on a stock project — but the *runs* are bounded by
  regional `CPUS` and `NVIDIA_T4_GPUS`, and a default project caps out at roughly 20 worker nodes
  and 4 GPUs. That is comfortable to ~10,000 series and slow past ~100,000.
  [Quota and scale](quota_and_scale.md) has the measured numbers and the exact metrics to request;
  quota approvals take days, so file before you need them, not after.
