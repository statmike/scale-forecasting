# Terraform — Deploy `scale-forecasting` into a Google Cloud Project (`terraform/`)

This directory holds the two-stage Terraform deployment that stands up `scale-forecasting` from scratch. **Stage 1 (`bootstrap`)** creates the Google Cloud project and the Cloud Storage (GCS) bucket holding Terraform's remote state; **Stage 2 (`main`)** provisions the APIs, networking, buckets, BigQuery dataset, runtime container image, 100,000-series seed dataset, and verification smoke forecast.

```mermaid
flowchart TD
    subgraph s1["Stage 1: terraform/bootstrap"]
        proj["Google Cloud Project<br/>& Billing Link"]
        tfstate[("GCS State Bucket<br/>{project_id}-tfstate")]
        proj --> tfstate
    end

    subgraph s2["Stage 2: terraform/main"]
        found["Foundation<br/>apis · iam · network · budget"]
        data["Storage & Data<br/>storage · bigquery"]
        build["Runtime Build<br/>container (Cloud Build + venv)"]
        work["Validation & Interfaces<br/>seed (100k) · smoke · colab · composer · gke"]
        found --> data & build
        data & build --> work
    end

    tfstate -->|"remote backend state"| found
```

> **Cost:** The infrastructure is effectively free at rest — empty buckets, an empty dataset,
> service accounts, and network plumbing. Three optional actions incur spend:
> - **The runtime-image build** (`build_image = true`, **on by default**) runs Cloud Build once on
>   the first apply to build and push the shared Spark/Ray image (a few minutes, cents of Cloud Build
>   time). It is content-addressed on `docker/` and rebuilds only when `Dockerfile` or
>   `requirements.txt` changes — never on a source-code edit. Set `build_image = false` if you build
>   the image yourself.
> - **The example-data seed** (`run_seed = true`, **on by default**) runs a one-time Dataproc
>   Serverless batch on the first apply (~8.5 min, ~$0.15 measured at the 100k default) to materialize
>   the shipped dataset. It is content-addressed, so it does **not** re-run on later applies unless you
>   change the series count, label, or seed code. Set `run_seed = false` to skip it, or
>   `seed_num_series = 100` to smoke-test cost first.
> - **Cloud Composer 3** (~$300–400/mo) is **off by default** (`create_composer = false`) and only starts
>   when enabled. See [`main/modules/composer/main.tf`](./main/modules/composer/main.tf) for
>   the start/run/stop lifecycle.

## Prerequisites

### Tools

- The `gcloud` CLI (pre-installed in [Cloud Shell](https://cloud.google.com/shell), the recommended
  place to run this) and `terraform >= 1.5`.
- **Terraform is no longer pre-installed in Cloud Shell** (Google removed the bundled CLI after
  HashiCorp's BSL license change). Install it into your Cloud Shell **home directory** so it persists
  across sessions (Cloud Shell's home is durable; `/usr/*` resets). Step 0a below does this; the APT
  route from HashiCorp's docs also works but is wiped when the session VM recycles.
- The `main` stage shells out to `gcloud builds submit` to build the runtime image (unless
  `build_image = false`), so `gcloud` must be authenticated for both the CLI and
  Application Default Credentials (ADC); the runbook below authenticates both.

> **Cloud Shell disk (~5 GB home).** Terraform's cached providers plus a `uv` venv can exhaust it, and
> a full home makes Terraform exit with a **`Bus error`** (a disk symptom, not a Terraform bug). If you
> hit it, reclaim space with `uv cache clean` and `rm -rf ~/.terraform.d/plugin-cache`. Terraform needs no
> Python, so skip `uv sync` during deployment. Full disk-hygiene guidance (and re-apply / reset / rerun
> paths) lives in [`docs/operations.md`](../docs/operations.md).

### Identifiers you need up front

Collect these three identifiers before editing `terraform.tfvars`:

| You need | Get it with |
| :--- | :--- |
| **Billing account ID** (`XXXXXX-XXXXXX-XXXXXX`) | `gcloud billing accounts list` |
| **Org ID** *(or a folder ID)* | `gcloud organizations list` (org) / `gcloud resource-manager folders list --organization=<ORG_ID>` (folder) |
| A **globally unique project ID** to create | You choose (e.g., `my-scale-forecasting`) |

### Permissions **you** (the operator) must hold

These are the Identity and Access Management (IAM) roles the *human running Terraform* needs — distinct from the two workload Service Accounts (SAs) created by the deployment (documented in [`docs/deploying_on_gcp.md`](../docs/deploying_on_gcp.md#permissions-why-each-is-granted-and-who-uses-it)).

**At the org (or folder) level** — required by **bootstrap** to create the project and link billing:

| Role | Why |
| :--- | :--- |
| `roles/resourcemanager.projectCreator` | Create the new project (`google_project`). Grant on the org or parent folder. |
| `roles/billing.user` | Link the project to your billing account. Grant on the **billing account** (`gcloud billing accounts add-iam-policy-binding`), not the org. |

> Skipping bootstrap? If your org **pre-creates projects** (`create_project = false`), you don't need
> `projectCreator` — but you still need `billing.user` on the billing account unless an admin has
> already linked billing, plus `roles/storage.admin` on the pre-made project to create the state bucket.

**At the project level** — required by **main**, which enables APIs, creates SAs and role bindings,
buckets, network, dataset, and Cloud Build jobs. The simplest grant is **`roles/owner`** on
the project `bootstrap` just created. If your org forbids `owner`, the equivalent least-privilege set is:
`roles/serviceusage.serviceUsageAdmin`, `roles/iam.serviceAccountAdmin`,
`roles/resourcemanager.projectIamAdmin`, `roles/iam.roleAdmin` (three custom roles),
`roles/storage.admin`, `roles/bigquery.admin`, `roles/compute.networkAdmin`,
`roles/dataproc.admin`, `roles/aiplatform.admin`, `roles/cloudbuild.builds.editor`,
`roles/artifactregistry.admin`, `roles/dataplex.admin` (Knowledge Catalog),
`roles/geminidataanalytics.admin` (BigQuery Conversational Analytics), and `roles/billingbudgets.budgetsEditor`.

---

## Zero-to-deployed from Cloud Shell (copy-paste runbook)

This prescriptive path takes you from an empty Cloud Shell to a deployed, seeded platform.
[Open Cloud Shell](https://console.cloud.google.com/?cloudshell=true) (the terminal icon at the top right of
the Cloud Console), then run these blocks **in order**. Cloud Shell already carries your identity and
has `gcloud` pre-installed.

### 0a. Install Terraform, auth, clone (and confirm your roles)

Install Terraform into your persistent Cloud Shell home directory, authenticate ADC (which the Terraform provider reads), and clone the repository. Before continuing, verify you hold the operator roles from
[Permissions](#permissions-you-the-operator-must-hold) above — `projectCreator` on the org/folder and
`billing.user` on the billing account.

```bash
# Install a recent Terraform into ~/bin (durable in Cloud Shell; survives session recycles):
TF_VERSION=1.9.8
mkdir -p ~/bin && cd ~/bin
curl -fsSL -o terraform.zip "https://releases.hashicorp.com/terraform/${TF_VERSION}/terraform_${TF_VERSION}_linux_amd64.zip"
unzip -o terraform.zip && rm terraform.zip
grep -qxF 'export PATH="$HOME/bin:$PATH"' ~/.bashrc || echo 'export PATH="$HOME/bin:$PATH"' >> ~/.bashrc
export PATH="$HOME/bin:$PATH"
terraform version          # confirm it's on PATH

# ADC for the Terraform provider (Cloud Shell has your gcloud identity, but the provider reads ADC):
gcloud auth application-default login

# Clone the repo:
cd ~
git clone https://github.com/statmike/scale-forecasting.git
cd scale-forecasting
```

### 0b. Discover IDs + enable the Cloud Billing API on your active project

```bash
gcloud billing accounts list          # copy the ACCOUNT_ID (XXXXXX-XXXXXX-XXXXXX)
gcloud organizations list             # copy your ORG_ID  (a number)

# Bootstrap's billing-account permission check routes through your ADC quota project (the project
# gcloud is currently set to). That project needs the Cloud Billing API enabled, or the project-create
# step fails with "Cloud Billing API has not been used in project <X> ... SERVICE_DISABLED":
gcloud config get-value project                              # <-- your active/quota project
gcloud services enable cloudbilling.googleapis.com          # enable it there (wait ~1-2 min to propagate)
```

### 1a. Bootstrap — prepare the vars (edit before you apply)

```bash
cd terraform/bootstrap
cp terraform.tfvars.example terraform.tfvars
```

Now **edit `terraform.tfvars`** — set `project_id` (globally unique), `billing_account`, and `org_id`
(or `folder_id`) from the IDs copied in step 0b. In Cloud Shell, open the built-in editor:

```bash
cloudshell edit terraform.tfvars
```

### 1b. Bootstrap — create the project + the Terraform state bucket (run once)

```bash
terraform init
terraform apply          # review the plan, type `yes`. Creates the project + <project_id>-tfstate bucket.
```

### 2a. Main — prepare the vars (edit before you apply)

```bash
cd ../main
cp terraform.tfvars.example terraform.tfvars
```

Now **edit `terraform.tfvars`** — set `project_id` and `billing_account` to the **same** values used
in `bootstrap`:

```bash
cloudshell edit terraform.tfvars     # Cloud Shell; on a plain VM use: nano terraform.tfvars
```

> **Re-running later from a fresh checkout** (a new machine, a recycled Cloud Shell disk, or a Compute
> Engine (GCE) VM)? Because `terraform.tfvars` is git-ignored, recreate it with `cp … && edit`
> **before** `terraform plan`, or Terraform will prompt interactively for `project_id` and
> `billing_account`. The Terraform **state** remains safely in `<project_id>-tfstate`, and
> `init -backend-config` below re-attaches so a re-apply only proposes real drift.
>
> **Running Terraform from a GCE VM** (such as a workshop runner authenticated as the *runner* SA)?
> That SA holds only data/compute roles, not Terraform admin permissions — run
> `gcloud auth application-default login` to authenticate **as you**, then
> `gcloud auth application-default revoke` when finished.

### 2b. Main — build everything else

```bash
# Point the provider's quota/consumer project at the NEW project. The provider routes IAM, Service
# Networking, and other API calls through this project; if it still points at your Cloud Shell default,
# main fails with "<API> has not been used in project <that-project> ... SERVICE_DISABLED" on service
# accounts, custom roles, and Private Service Access (PSA) peering. Replace <project_id> with your ID.
#
# Use the env var instead of `gcloud auth application-default set-quota-project`: the env var is
# stateless and always wins, whereas set-quota-project edits an ADC file that Cloud Shell may store
# under a per-session `CLOUDSDK_CONFIG` temp dir. Export it in the SAME shell you apply from:
export GOOGLE_CLOUD_QUOTA_PROJECT=<project_id>

# The Vertex AI service agent is provisioned lazily — on a brand-new project it does NOT exist yet, so
# the network-attachment grants in the iam module fail "Service account service-...@gcp-sa-aiplatform
# ... does not exist." Force-create it up front so the first apply binds cleanly:
gcloud beta services identity create --service=aiplatform.googleapis.com --project=<project_id>

# Point Terraform's state at the bucket bootstrap just made (name is "<project_id>-tfstate"):
terraform init -backend-config="bucket=$(cd ../bootstrap && terraform output -raw state_bucket)"

terraform plan           # read it — nothing is created until apply
terraform apply          # type `yes`. Builds the image (Cloud Build) + seeds 100k series; ~15-20 min total.
```

> **Re-running after a partial apply is safe.** `terraform apply` is idempotent — it keeps what is
> already created and only builds the rest. If a first apply failed on the quota project, API
> propagation, or the Vertex AI service agent, fix the cause and re-run `terraform apply`; completed
> resources and the image build are skipped.
>
> **If you skipped `gcloud beta services identity create` and apply failed on the Vertex agent
> grants** (`google_project_iam_member.vertex_agent_network_user` /
> `vertex_agent_attachment_consumer`), run that command now and re-apply — everything else is already in place.
>
> The first apply **blocks** while Cloud Build builds the runtime image and the Dataproc seed batch
> runs (~8.5 min at 100k). To smoke-test cheaply first, set `seed_num_series = 100` in
> `terraform.tfvars` before `apply`.

### 3. Verify — read the outputs, then wait for the smoke forecast to finish

```bash
terraform output                              # dataset, connection, warehouse, buckets, SA emails
terraform output -raw project_id
terraform output -raw seed_batch_state        # want "SUCCEEDED" — the 100k seed ran inline with apply
```

> **The smoke forecast finishes *after* `apply` returns.** The final step of `apply` submits a small
> end-to-end forecast batch **`--async`**, so "Apply complete!" does **not** mean the forecast is
> finished. Follow it to `SUCCEEDED` to confirm the shipped image and code forecast cleanly against
> the seeded dataset:
>
> ```bash
> # The describe command is handed to you as an output; run it, or poll the state directly:
> terraform output -raw smoke_describe_hint     # prints the full gcloud describe command
> watch -n 30 "gcloud dataproc batches describe $(terraform output -raw smoke_batch_id) \
>   --project $(terraform output -raw project_id) --region us-central1 --format='value(state)'"
> ```
>
> `PENDING`/`RUNNING` → still running (1–2 minutes); `SUCCEEDED` → deployment verified;
> `FAILED` → run the describe hint for the driver log. (Press Ctrl-C to exit `watch`.)

Those outputs feed the run config and the `SF_*` environment resolved by the notebooks. The Colab
Enterprise runtime template (`sf-main`) is created by default and carries that `SF_*` identity in its
environment, so you can open any notebook in Colab Enterprise and click **Run all**. See
[`docs/notebook_runtimes.md`](../docs/notebook_runtimes.md) for the per-notebook template mapping and
headless acceptance harness.

> **Deployed and ready for a demo?** [`docs/workshop.md`](../docs/workshop.md) provides the guided
> sequence from here — including the exact human IAM roles presenters and attendees need
> ([Human users](../docs/deploying_on_gcp.md#human-users-running-jobs--notebooks)).

---

## The commands, condensed

If you already know the flow and only want the shell sequence, run these blocks in order:

```bash
# Stage 1 — bootstrap (once)
cd terraform/bootstrap
cp terraform.tfvars.example terraform.tfvars   # edit: project_id, billing_account, org_id
terraform init
terraform apply                                # creates the project + state bucket
terraform output state_bucket                  # the bucket name for stage 2

# Stage 2 — main
cd ../main
cp terraform.tfvars.example terraform.tfvars   # edit: project_id, billing_account
export GOOGLE_CLOUD_QUOTA_PROJECT=<project_id>  # route provider API calls through the NEW project
gcloud beta services identity create --service=aiplatform.googleapis.com --project=<project_id>
terraform init -backend-config="bucket=<project_id>-tfstate"
terraform plan                                 # review — nothing is created until apply
terraform apply                                # seed runs inline; smoke forecast is submitted async

# Confirm the async smoke forecast landed (apply returns before it finishes):
gcloud dataproc batches describe $(terraform output -raw smoke_batch_id) \
  --project $(terraform output -raw project_id) --region us-central1 --format='value(state)'
```

Outputs (`terraform output`) print the dataset, Iceberg connection reference, warehouse URI, code and
artifact buckets, and the two service-account emails. Confirm `seed_batch_state` reads `SUCCEEDED`
and poll `smoke_batch_id` until `SUCCEEDED`.

## Bring-Your-Own (BYO) Toggles

Defaults create everything for a 5-minute quickstart; flip these variables in `terraform.tfvars` when fitting into a locked-down org or reusing existing resources:

| Variable | Default | Turn off (or on) when… |
| :--- | :--- | :--- |
| `enable_apis` | `true` | An admin already enabled the required APIs. |
| `enable_bq_agent` | `true` | Your org restricts Conversational Analytics or Knowledge Catalog APIs (`dataplex.googleapis.com`, `geminidataanalytics.googleapis.com`, `cloudaicompanion.googleapis.com`) and `DataAgent` IAM bindings. |
| `create_service_accounts` | `true` | You supply existing workload SAs (`runner_sa_email`, `compute_sa_email`). |
| `create_network` | `true` | Your org provides an existing subnet (`subnetwork_uri`) with Private Google Access and internal ingress. |
| `create_composer` | `false` | Turn **on** to provision Cloud Composer 3 for scheduled Directed Acyclic Graph (DAG) runs. |
| `create_gke` | `false` | Turn **on** for a standing Google Kubernetes Engine (GKE) cluster (`SF_GKE_CLUSTER`) with scale-to-zero CPU and GPU node pools. |
| `enable_alphaevolve` | `false` | Turn **on** to enable `discoveryengine.googleapis.com` and grant `roles/discoveryengine.admin` for Gemini Enterprise AlphaEvolve (`backend="alphaevolve"`); `Forecaster.auto()` and `backend="vertex_gemini"` require only `aiplatform.googleapis.com`. |
| `build_image` | `true` | Turn **off** when building and pushing the runtime image yourself in CI or an air-gapped registry. |
| `run_seed` | `true` | Turn **off** to skip the example dataset and bring your own source table. |
| `create_project` (`bootstrap`) | `true` | Your org pre-creates Google Cloud projects. |

## Modules (One Capability Each)

[`terraform/main/modules/`](./main/modules/) mirrors the Python package's one-capability-per-module layout across 12 infrastructure modules:

| Module | Purpose |
| :--- | :--- |
| [`apis`](./main/modules/apis/main.tf) | Enables required Google Cloud APIs — BigQuery, Knowledge Catalog, Conversational Analytics, Dataproc, Vertex AI, Dataflow, Pipelines, GKE, Cloud Build, Artifact Registry, Storage, Compute, Billing Budgets, and opt-in `discoveryengine.googleapis.com`. |
| [`iam`](./main/modules/iam/main.tf) | Creates the two workload SAs (`sf-runner` and `sf-compute`), least-privilege custom roles, Knowledge Catalog and `DataAgent` grants, Google-managed service-agent bindings, and opt-in AlphaEvolve IAM. |
| [`network`](./main/modules/network/main.tf) | Provisions the Virtual Private Cloud (VPC), regional subnet with Private Google Access, Cloud Router and Network Address Translation (NAT), internal firewall rules, Private Service Access (PSA) peering, and Private Service Connect (PSC) attachment for Vertex Ray. |
| [`storage`](./main/modules/storage/main.tf) | Creates `<project>-warehouse` (Iceberg tables and model artifacts) and `<project>-code` (staged configs, package zips, and packed-venv archives). |
| [`bigquery`](./main/modules/bigquery/main.tf) | Creates the `scale_forecasting` BigQuery dataset and the Cloud Resource BigLake connection used by managed Apache Iceberg tables. |
| [`container`](./main/modules/container/main.tf) | Creates the Artifact Registry repository and triggers `docker/cloudbuild.yaml` (and optionally `docker/cloudbuild-gpu-image.yaml`) when dependency inputs change. |
| [`seed`](./main/modules/seed/main.tf) | Submits the content-addressed Dataproc Serverless Spark batch (`seed_entry.py`) populating `source_series_iceberg` and `source_series_native`. |
| [`smoke`](./main/modules/smoke/main.tf) | Submits a non-blocking end-to-end verification forecast (`smoke_entry.py`) running Spark and BigQuery ML in parallel against the freshly seeded data. |
| [`colab`](./main/modules/colab/main.tf) | Creates the Colab Enterprise runtime template (`sf-main`, Python 3.11) pre-populated with all `SF_*` environment variables for one-click notebook execution. |
| [`composer`](./main/modules/composer/main.tf) | Optional (`create_composer = false` by default): provisions a Cloud Composer 3 (Airflow) environment pre-wired with `SF_*` variables and submit-side packages. |
| [`gke`](./main/modules/gke/main.tf) | Optional (`create_gke = false` by default): provisions a standing GKE cluster (`SF_GKE_CLUSTER`) with scale-to-zero (`min_node_count = 0`) CPU and GPU node pools. |
| [`budget`](./main/modules/budget/main.tf) | Creates a Cloud Billing budget alert on the project (`monthly_budget_amount`). |

**Table schemas live in Python, not Terraform.** Source and registry table schemas are authored in [`src/scale_forecasting/registry/ddl.py`](../src/scale_forecasting/registry/ddl.py) and created idempotently by `registry.tables.ensure_tables()` at run time. Terraform provisions the containers (dataset, BigLake connection, buckets, IAM); the Python package owns the table Data Definition Language (DDL).
