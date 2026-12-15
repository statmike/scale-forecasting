# Software architecture — how the system works

This is a code-reading guide for data scientists: how a run flows through the system, how the modules
call each other, how a model file gets discovered and executed, and how each runtime fans the work
out. Every module link points at the file you'd open next; the spine is small enough to read in an
afternoon.

The design bet is **one capability per file** and **one unit of work everywhere**. A single function —
[`worker.run_cell`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/worker/__init__.py) — fits, backtests, and predicts one
`(series, model)` cell, and it runs *identically* on your laptop, inside a Spark task, and inside a
Ray task. Everything else is plumbing that decides *which* cells run where and *where the results go*.

For a progressive, color-coded 9-level diagram tour + 5-persona entry map of the entire platform (starting from the top-level `README.md` map and zooming into every subsystem, the 6-pillar Forecaster Workbench, and code/doc/test tables), see [visual_architecture.md](./visual_architecture.md). For the *what/why* of each config knob see
[configuration_reference.md](./configuration_reference.md); for the *tables* a run writes see
[output_schemas.md](./output_schemas.md). This doc is the *how*.

---

## The one-paragraph mental model

Every run begins with **one JSON config**. [`main.run(cfg)`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/main.py) hashes the semantic fields into a deterministic `run_id`, then compiles the config into an **execution Directed Acyclic Graph (DAG)**: one job per active model family (`statistical`, `ml`, `deep_learning`, `automl`, `native`) plus an optional downstream `ensemble` node.

Each Python family runs on its own resolved runtime — Spark, Ray, Vertex AI `CustomJob`, Compute Engine (GCE), Google Kubernetes Engine (GKE), or Vertex AI AutoML (`vertex_automl`) — while the `native` family runs as SQL in BigQuery. All family jobs launch **in parallel under one run header**, so total wall-clock time is bounded by the slowest family rather than their sum. Every Python runtime calls the exact same `worker.run_cell` function and writes results to BigQuery through the Storage Write API. Once base families land, the `ensemble` node blends them, and 11 analytical SQL views plus an opt-in stateful BigQuery Conversational Analytics Agent (`bq_agent`) read the self-documenting tables back.

```mermaid
flowchart TD
    Cfg["1. One JSON Config (RunConfig)<br/>main.run() opens run_registry header"] --> Plan["2. dag.plan_dag(cfg)<br/>Parallel FamilyJobs by model family"]

    Plan --> PyFam["Python Families (31 models)<br/>statistical · ml · deep_learning<br/>Spark · Ray · Vertex · GCE · GKE"]
    Plan --> AutoML["automl Family (4 models)<br/>Vertex AI AutoML & Workflows"]
    Plan --> Nat["native Family (2 models)<br/>BigQuery ML & AI.FORECAST"]

    PyFam --> Engine["spark_explode / ray / vertex_engine<br/>worker.run_cell() & run_panel_model()<br/>Fit · Backtest · Predict"]
    AutoML --> AutoMLEng["automl_engine<br/>Vertex Pipelines + BatchPredict"]
    Nat --> BQEng["bigquery_engine<br/>BigQuery ML + AI.FORECAST SQL"]

    Engine & AutoMLEng & BQEng --> Write["registry.cells.write_cells()<br/>BigQuery Storage Write API -> 5 Tables"]
    Write --> Ens["ensemble_run()<br/>Blends families (barrier or microbatch)"]
    Ens --> Views[("11 Analytical SQL Views & DataAgent<br/>Leaderboards · FVA · S&OP · Knowledge Catalog")]
```

---

## Layer 1 — entrypoints (who starts a run)

Every run starts through the CLI, Python SDK, notebooks, or emitted Airflow Directed Acyclic Graphs (DAGs), and all of them converge on the same engines. The table below maps each entrypoint and runtime submitter module to its exact job:

| Entrypoint | File | What it is |
| :--- | :--- | :--- |
| `main.run(cfg)` | [`main.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/main.py) | **The spine.** In-process orchestrator — owns the `run_id` and header, plans the DAG, launches every family job in parallel, then runs the ensemble node. |
| `job_launch` | [`job_launch.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/job_launch.py) | **One DAG node, launched.** `launch_family_job`, `launch_native_job`, and `launch_ensemble_job` resolve the attempt, derive the deterministic job key, open the node's `run_jobs` row, and dispatch in contributor mode. Shared by `main.run` and emitted Cloud Composer 3 Airflow tasks. |
| `shared_clusters` | [`shared_clusters.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/shared_clusters.py) | **One cluster for a whole run, not one per family.** Checks whether two or more families share an ephemeral Ray or Dataproc cluster, provisions it once, passes its `(name, region)` to each family, and tears it down once. `airflow_emit` uses the same predicates to emit matching `create_*`/`delete_*` task brackets. |
| `launch_plan` | [`launch_plan.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/launch_plan.py) | **Everything before anything launches.** `plan_run` computes the offline `run_id`, per-runtime model split, cell fan-out, registry exists-vs-new check, and launch commands without touching Google Cloud. `stage_run` uploads artifacts and pins `profile.source: "auto"` to a concrete run without altering the `run_id` digest. |
| `submit` | [`submit.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/submit.py) | Submit-side launcher for a **Spark** family: zips `src/`, stages config to Cloud Storage (GCS), and submits a Dataproc Serverless batch. |
| `batch_infra` | [`batch_infra.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/batch_infra.py) | Resolved Dataproc deployment envelope (`BatchInfra`) — code bucket, container image, service account (SA), subnet, and dependency envelope. Shared by serverless, cluster, command emitter, and fallback code. |
| `batch_telemetry` | [`batch_telemetry.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/batch_telemetry.py) | Reads Dataproc Serverless batch status, extracts wall-clock, Data Compute Unit (DCU), and sizing telemetry, and merges it onto the run header. Used by `submit` and `probes.runtimes`. |
| `dataproc_cluster` | [`dataproc_cluster.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/dataproc_cluster.py) | Manages a Dataproc cluster as a resource — name, masters/workers/GPUs, derived executor sizing, and create/delete lifecycle with regional fallback. Submits no jobs. |
| `cluster_deps` | [`cluster_deps.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/cluster_deps.py) | Delivers the locked Python environment to a Dataproc cluster: resolves the packed `venv` archive URI, renders the init action that unpacks it, and emits matching Spark interpreter properties. |
| `cluster_submit` | [`cluster_submit.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/cluster_submit.py) | Submits a PySpark family job to a Dataproc cluster, polls to terminal state, and wraps ephemeral clusters in create/teardown. |
| `cluster_telemetry` | [`cluster_telemetry.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/cluster_telemetry.py) | Fetches status, cancels jobs, and merges cluster telemetry onto the run header. Used by `cluster_submit` and `probes.runtimes`. |
| `ray_infra` | [`ray_infra.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/ray_infra.py) | Resolved Vertex AI Ray deployment envelope (`RayInfra`) — compute SA, code bucket, network connectivity mode, and Ray/Python version defaults. |
| `ray_cluster` | [`ray_cluster.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/ray_cluster.py) | Manages a Vertex AI Ray cluster as a resource — turns pool plans into SDK specs, walks configured regions for capacity and quota, and handles create, inspect, share, and delete. |
| `ray_jobs` | [`ray_jobs.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/ray_jobs.py) | Ray Jobs client — connects through the managed dashboard proxy, submits drivers, refreshes 60-minute bearer tokens during long GPU runs, and fetches failed log tails. |
| `ray_telemetry` | [`ray_telemetry.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/ray_telemetry.py) | Flattens a Ray run's pool plan and cluster metadata into the header's `job_telemetry` JSON. |
| `ray_submit` | [`ray_submit.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/ray_submit.py) | Submit-side launcher for a **Ray** family: sequences sizing, staging, cluster targeting, job submission, polling, and telemetry stamping via the four modules above. |
| `vertex_submit` | [`vertex_submit.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/vertex_submit.py) | Submit-side launcher for **Vertex AI `CustomJob`** (`runtime="vertex"`): stages `scale_forecasting.zip`, `vertex_entry.py`, and config to Cloud Storage; builds `worker_pool_specs` (1 dedicated VM per model for `deep_learning` / global models, or `workers` VMs for local families); submits with regional fallback; and merges sizing telemetry. |
| `gce_submit` | [`gce_submit.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/gce_submit.py) | Submit-side launcher for **Compute Engine (GCE) Single-VM** (`runtime="gce"`): launches one Container-Optimized OS (COS) VM with triple-redundant self-deletion (`maxRunDuration`, guest `trap` REST self-delete, and client `finally` delete), polls Cloud Storage status markers, and merges telemetry. |
| `gke_submit` | [`gke_submit.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/gke_submit.py) | Submit-side launcher for **Google Kubernetes Engine (GKE)** (`runtime="gke"` or `ray_mode="gke"`): targets a standing or ephemeral GKE cluster, submits a Kubernetes `batch/v1` Indexed Job (`gke_mode="job"`) or Ray-on-GKE workload (`gke_mode="ray"`), polls to completion, and merges telemetry. |
| `automl_submit` | [`automl_submit.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/automl_submit.py) | Submit-side launcher for **Vertex AI AutoML / Tabular Workflows** (`runtime="vertex_automl"`): submits Kubeflow Pipelines (`automl_mode="tabular_workflow"`) or `AutoMLForecastingTrainingJob`s (`training_job`), runs `BatchPredictionJob` with explanations, and writes `CellResult` rows to BigQuery. |
| `playground` | [`playground.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/playground/__init__.py) | Local single-cell and in-memory bake-off path — calls `run_cell` directly on your CPU with no cluster and no registry. |

`main.run` orchestrates the DAG ([`main.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/main.py)):

1. **Plan the DAG** — `dag.plan_dag(cfg)` computes the `run_id` via
   [`registry.ids.make_run_id`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/registry/ids.py) and resolves the config into
   one `FamilyJob` per present family (each with its resolved per-family compute), plus whether the
   ensemble node runs.
2. **Write the header** once — `lifecycle.run_header(..., manage=True)` writes one RUNNING row
   ([`registry/`](https://github.com/statmike/scale-forecasting/tree/main/src/scale_forecasting/registry)) and finalizes it once at the end.
3. **Fan out in parallel** — a `ThreadPoolExecutor` launches each Python family job
   (`job_launch.launch_family_job`) on its own thread while the BigQuery-native family runs inline on the main
   thread (`job_launch.launch_native_job`). Every family job runs `manage_header=False` so **exactly one**
   header row exists per `run_id`, and each opens **its own** `run_jobs` row (contributor mode).
4. **Ensemble node** (if enabled, and only if every family job succeeded) —
   `job_launch.launch_ensemble_job(...)`, the run's final DAG node.
5. **Finalize** — `hdr.finalize(...)` writes the combined terminal status + wall-clock.

Each Python family's runtime dispatch lives in `launch_family_job`
([`job_launch.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/job_launch.py)): it looks up the family's **resolved**
runtime (`job.compute.runtime` — Spark *xor* Ray *xor* Vertex *xor* GCE *xor* GKE *xor* Vertex AutoML, chosen per family) and calls
`get_submitter(runtime).launch(...)` (Layer 1½). An injected Spark session (e.g., notebook 03's Spark
Connect) makes a Spark family run **in-process** against that session instead of a remote batch,
using the identical engine code.

### Layer 1½ — the submitter seam

[`submitters.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/submitters.py) captures "how do I launch a Python family on
its runtime" as a `RuntimeSubmitter` protocol with one implementation per runtime — `SparkSubmitter`
(→ `submit.submit_batch`, a Dataproc batch), `RaySubmitter` (→ `ray_submit.submit_ray` on Vertex AI or `gke_submit.submit_gke` when `ray_mode="gke"`), `VertexSubmitter` (→ `vertex_submit.submit_vertex_job`, a Vertex AI `CustomJob`), `GceSubmitter` (→ `gce_submit.submit_gce_job`, a single-VM Compute Engine instance), `GkeSubmitter` (→ `gke_submit.submit_gke`, a Kubernetes `batch/v1` Indexed Job or Ray-on-GKE workload), and `VertexAutoMLSubmitter` (→ `automl_submit.submit_automl_job`, a Vertex AI Tabular Workflow pipeline or `AutoMLForecastingTrainingJob`). `get_submitter(runtime)` returns the right one, so `launch_family_job` is a single dispatch
line — the family doesn't know how its runtime is provisioned.

---

## Layer 2 — the DAG planner (families → jobs)

[`dag.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/dag.py) is the pure, offline Directed Acyclic Graph (DAG) planner. It touches no Google Cloud APIs and no system clocks, so the same config always compiles to the same DAG:

- `group_models_by_family(cfg)` walks `cfg.models`, asks each model `get_model(name).family`, and
  groups them into `statistical` / `ml` / `deep_learning` / `automl` / `native` (config order preserved within a
  family). This is where the model list becomes a family map.
- `plan_dag(cfg)` turns that map into a `RunDag`: one `FamilyJob` per present family — each Python or AutoML
  family carrying its **resolved** compute (`RunConfig.resolve_family_compute`), `native` carrying
  none (it always runs in BigQuery) — plus the shared `run_id` and the `ensemble_enabled` flag.
- `dag_nodes(run_dag)` resolves the DAG into its **nodes**: one `DagNode` per family job carrying its
  deterministic `job_key` (`registry.ids.make_job_key`, attempt 1) and resolved placement, plus — when
  ensembling is on — a downstream `ensemble` node that `depends_on` every family job. This is the
  offline "given a config, which jobs will run, under what ids, in what order" surface: the same
  `job_key`s the executor later stamps onto each platform job and its `run_jobs` row. The SDK's
  [`Forecaster.dag()`](./using_the_sdk.md) and the plan/stage manifest both expose it.

A model's **runtime** and its **family** are independent: `native` models declare
`runtime="bigquery"` and go to BigQuery; `automl` models default to `runtime="vertex_automl"` (`automl_engine`); every other family runs its declared per-family runtime.
[`router.split_by_runtime`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/router.py) is the small helper that separates
Python/AutoML models from BigQuery-native models (it keys off each model's own `.runtime`), used where a
plain Python-vs-native split is all that's needed.

---

## Layer 2½ — compute sizing (how big a fleet, and why)

Layer 2 decides *which* jobs run. This decides **how big each one is** — and it is the one concern
that cuts across both halves of the stack, because the same arithmetic has to come out as four
different vocabularies: Spark properties on Dataproc Serverless, Spark properties plus a worker count
on a Dataproc cluster, `@ray.remote` resource requests on Vertex Ray / Ray-on-GKE, and VM / Pod worker-pool / thread-pool shapes on Vertex `CustomJob`, Compute Engine (`gce`), and GKE Indexed Jobs (`gke`).

**One model, four translations.**
The [`resources`](https://github.com/statmike/scale-forecasting/tree/main/src/scale_forecasting/resources) package holds one shared model: a `ResourceSlot` (what a single unit of work needs) and a `UnitShape` (what one billable machine provides). Dividing cells by slots yields a fleet size, which four pure translators render into each service's native knobs:

| Service | Translator | What it emits | When it is fixed |
| :--- | :--- | :--- | :--- |
| Dataproc Serverless | `translate_serverless` | `spark.executor.cores` / `memoryOverhead`, the `dynamicAllocation` min/initial/max band, `executorAllocationRatio`, and thread pins snapped to Serverless's legal value tables. | **at submit** |
| Dataproc cluster | `translate_cluster` | One executor per worker minus an ApplicationMaster reserve, `spark.task.cpus` as the density lever, and a derived worker count clamped to a spend ceiling. | **at create** |
| Ray on Vertex & Ray-on-GKE | `ray_io.plan_pool` / `plan_cluster` | Per-pool node counts and per-task `num_cpus` / `num_gpus`. | pool **at create**, task resources **in-run** |
| Vertex `CustomJob`, Compute Engine (GCE) & GKE Indexed Jobs | `vertex_engine.plan_vertex_pool` | `UnitShape` (`n2-standard-8`, `g2-standard-*`, `n1-standard-*`, `a2-*`), `effective_worker_count` (dedicated per-model VMs/Pods for `deep_learning` / global models), `slots_per_unit` (`ThreadPoolExecutor` cap), and `intraop_env_vars`. | worker pool / Indexed Job **at submit**, thread slots **in-run** |

**How measurements feed back into fleet sizing.** Every execution cell automatically records its CPU seconds, process Resident Set Size (RSS) high-water mark, peak GPU bytes, thread cap, and observation count (`n_obs`) into `forecast_metadata`. At submit time, `profiling.source.resolve_profile_source` resolves `compute.profile.source` (`"auto"` by default) through a four-step precedence chain:

1. **Named run (`<run_id>`)**: Harvests actual cell telemetry from a specific prior run in `forecast_metadata`.
2. **Auto-discovered run (`"auto"`)**: Finds the best-matching recent run in `forecast_metadata` ranked by runtime comparability, scale proximity, and recency.
3. **Shipped baseline (`"baseline"`)**: Uses the empirically harvested baseline constants in `profiling/baseline.py`.
4. **Static fallback (`"none"`)**: Uses static model family resource estimates when `compute.profile.mode = "off"`.

**What to reach for when you want explicit bounds.** Setting `compute.profile.mode = "off"` disables the derived overlay and returns to platform defaults. Individual overrides (`max_workers`, `ray_max_nodes`, `max_executors`, `bucket_target_cells`, and per-family `hardware`) always take precedence. Use `max_workers` (or `max_executors`) when your fan-out exceeds your project's regional vCPU quota ceiling. See [`compute.profile`](./configuration_reference.md) for every field and the [System Validation Ledger](./validation.md) for live benchmark records.

---

## Layer 3 — engines (fanning out the cells)

Every engine reads the same source panel, fans out cells its own way, and calls the **same** unit of
work. The Spark and Ray engines even share the *exact same* per-cell driver — `spark_io.run_group` —
and the same writer — `cells.write_cells`. The only genuinely Ray-specific code is GPU/CPU routing,
cluster sizing, and chunking.

### Spark — the CPU workhorse

One on-cluster engine, sharing
[`spark_io.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/engines/spark_io.py):

| Engine | File | Fan-out unit |
|--------|------|-------------|
| `explode` | [`spark_explode.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/engines/spark_explode.py) | One Spark task per **`(series, model)` cell** — series are cross-joined with the model list, then bucketed on `[ts_id, model]`. A slow deep-learning cell occupies its own bucket while the series' fast cells run concurrently. The hero scale path. |

The common Spark shape (see `spark_explode.run`,
[`spark_explode.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/engines/spark_explode.py)):
`read_source_series` → `resolve_fleetwide_hpo` → `cross_join_models` → `add_bucket` →
`groupBy(bucket).applyInPandas(group_runner, …)` → `aggregate_status` → `update_header`. The
`group_runner` closure ([`spark_io.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/engines/spark_io.py)) is what each
Spark task actually executes: it calls `run_group` (which loops `run_cell` over the cells in the
bucket) and then `cells.write_cells` to persist them.

### Ray — the fractional-GPU path

[`ray_engine.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/engines/ray_engine.py) is the structural twin of `spark_explode`, and it **re-exports** `spark_io.run_group` and `aggregate_status` verbatim ([`ray_io.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/engines/ray_io.py)). The cell logic is identical; only the fan-out mechanism differs.

At runtime, `run()` reads the panel to the driver and splits models into a **GPU pool** (the 8 `deep_learning` models: `tide`, `tft`, `tsmixer`, `patchtst`, `neuralprophet`, `chronos_bolt`, `chronos2`, `timesfm_torch`) and a **CPU pool** (all other families). It calibrates `gpu_fraction`, chunks cells, dispatches one `@ray.remote` task per chunk (`num_gpus=fraction` for GPU cells, `num_cpus=1` otherwise), gathers results via `ray.get`, and updates the header. Each worker pool **autoscales** by default between independent `[min, max]` bounds (`ray_io.plan_cluster` and Vertex `AutoscalingSpec`), so the CPU pool scales up for throughput while the GPU pool shrinks when idle. Setting `ray_autoscale=false` restores fixed sizing.

When more than one family resolves to Ray in the same run, the orchestrator provisions **one shared Ray cluster** (`shared_clusters.shared_ray_cluster`) instead of one per family. When `ray_mode="gke"` (or `runtime="gke"` with `gke_mode="ray"`), `gke_submit.py` runs the exact same `ray_engine.py` entrypoint on Google Kubernetes Engine (GKE) via `RAY_GKE_BOOTSTRAP_CODE`.

### Vertex AI CustomJob, Compute Engine (GCE) & GKE Indexed Jobs — the single-VM & worker-pool path

[`vertex_engine.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/engines/vertex_engine.py) executes any Python model family (`statistical`, `ml`, `deep_learning`) inside a serverless **Vertex AI `CustomJob`** (`runtime="vertex"`), a **Compute Engine (GCE) Single-VM** (`runtime="gce"`), or a **Google Kubernetes Engine (GKE) `batch/v1` Indexed Job** (`runtime="gke"`, `gke_mode="job"`). All three runtimes share the same container image (`SF_CONTAINER_IMAGE`), Cloud Storage code-zip delivery (`scale_forecasting.zip`, `vertex_entry.py`, and `config.json`), and `plan_vertex_pool` sizing translator — avoiding Ray head-node (`n1-standard-16`) and Spark driver overhead.

How `vertex_engine` allocates machines and shards work across families:

- **Dedicated Per-Model VMs/Pods for Global & Deep-Learning Models:** On `runtime="vertex"` or `runtime="gke"` (`gke_mode="job"`), `effective_worker_count` expands `requested_workers=1` to `len(models)` for `deep_learning` and global/hybrid families. Each model gets its own dedicated VM or Pod (and dedicated GPU) via `partition_models_for_worker`, eliminating cross-model memory contention.
- **Shared `ThreadPoolExecutor`, LPT Ordering & Storage Read Pushdown for Local Models:** Local per-series models (`statistical`, `ml`) share a VM or Pod via `ThreadPoolExecutor(max_workers=exec_plan.slots_per_unit)` with intra-op threads pinned by `intraop_env_vars`. Cells are dispatched in **Longest Processing Time first (LPT)** order (`model_cost_weights`) to avoid straggler tails. When `workers > 1` and `hierarchy.enabled=False`, each worker rank (`CLUSTER_SPEC` on Vertex or `JOB_COMPLETION_INDEX` on GKE) pushes its contiguous sorted `ts_id` range (`ts_id >= '<min>' AND ts_id <= '<max>'`, plus the fleetwide Hyperparameter Optimization (HPO) sample union when enabled) into BigQuery Storage Read API `row_restriction`. When `hierarchy.enabled=True`, models are sharded across workers so each worker keeps the full series panel for in-memory reconciliation.
- **Cloud Storage Worker-Pool Completion Barrier:** Because Vertex AI `CustomJob` terminates secondary worker pools (`worker_pool_specs[1]`) as soon as rank 0 exits, every worker writes a completion marker to `gs://<code_bucket>/runs/<run_id>/vertex_barriers/<job_id>/rank_<rank>.json`. Rank 0 waits at `_wait_for_worker_pool_barrier` until all ranks finish writing to BigQuery.
- **Triple-Redundant Zero-Orphan Lifecycle (`gce` & ephemeral `gke`):** [`gce_submit.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/gce_submit.py) guards single-VM jobs with three independent cleanup layers: (1) GCE hypervisor hard Time to Live (TTL) (`scheduling.maxRunDuration`, `instanceTerminationAction="DELETE"`, `automaticRestart=False`), (2) guest Container-Optimized OS (COS) `trap cleanup EXIT` writing status to Cloud Storage, calling REST `DELETE` on itself, and running `shutdown -h now`, and (3) client-side `try ... finally` `delete_instance` plus `GceProbe.cancel()`. [`gke_submit.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/gke_submit.py) likewise cleans up completed Kubernetes manifests and tears down ephemeral GKE clusters in `try ... finally`.

### Vertex AI AutoML & Tabular Workflows — the managed global architecture path

[`automl_engine.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/engines/automl_engine.py) and [`automl_submit.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/automl_submit.py) execute the 4 global neural architectures in the `automl` family (`vertex_l2l`, `vertex_tide`, `vertex_tft`, `vertex_seq2seq`) on `runtime="vertex_automl"`. Two managed execution modes are supported:

- **`automl_mode="tabular_workflow"` (default):** Compiles and submits the official Google Cloud Kubeflow Pipeline (`google_cloud_pipeline_components.v1.automl.training_job.<model>_forecasting_pipeline` via `aiplatform.PipelineJob`). Supports explicit hardware selection (`feature_transform_engine_machine_type`, `trainer_machine_type`, `trainer_accelerator_type`, `max_num_trials`) and **Stage-1 Architecture Tuning Warm-Start (`stage_1_tuning_result_artifact_uri`)** so backtest folds or repeat runs skip architecture search and train the winning trial directly.
- **`automl_mode="training_job"`:** Uses the classic managed `aiplatform.AutoMLForecastingTrainingJob` SDK (`optimization_objective`, `budget_milli_node_hours`).

After training, `automl_engine.py` invokes `model.batch_predict(..., generate_explanation=True)` against a BigQuery horizon prediction table. It parses predictions, quantiles, and Shapley/Integrated Gradients explanations into `CellResult` objects and streams them to BigQuery through the exact same `cells.write_cells` Storage Write API path as the Python and SQL engines.

### BigQuery-native — SQL only

[`bigquery_engine.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/engines/bigquery_engine.py) runs `arima_plus` (`ARIMA_PLUS` / `ARIMA_PLUS_XREG`) and `timesfm` (`AI.FORECAST`) entirely inside BigQuery as BigQuery ML SQL with zero Python compute. It writes metrics and predictions through the same Storage Write API path (`write_api._proto_for`, `_encode_rows`, `_append_via_write_api`) and runs in parallel as the `native` family job under the same `run_id`. It honors holidays (`features.holiday_frame`) but not Python target transforms.

The SQL itself is not written there. [`bigquery_sql.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/engines/bigquery_sql.py)
holds every statement builder as a pure string function — snapshot-testable with no BigQuery — and
[`bigquery_names.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/engines/bigquery_names.py) holds the naming rule
for a run's model objects. That last one is split out because it has a consumer outside the engine:
per-run teardown (`registry.ops.drop_run`) finds a run's BQML objects **by name**, since nothing in
the registry records them, so the namer and its inverse matcher must live together and never drift.

### The pure / I-O split

`spark_io.py`, `ray_io.py`, and `vertex_engine.py` are deliberately structured so the *interesting* logic is
offline-testable without a cluster:

- **Pure** (no Spark, no Ray, no GCP): `run_group` (the per-cell loop), `aggregate_status` (COMPLETED
  / PARTIAL / FAILED roll-up), `bucket_target` / `plan_cluster` / `chunk_cells` / `calibrate_gpu_fraction` /
  `resolve_worker_topology` / `partition_cells_for_worker` sizing and sharding math.
- **I-O**: reading the source table, cross-join, bucketing, and the group-runner closure that writes
  cells.

---

## Layer 4 — the unit of work (the heart)

[`worker.run_cell(series, model_name, cfg, params=None)`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/worker/__init__.py) is the
one function every engine calls, and the one to read first. It **never raises** — a failure becomes an
error `CellResult`, so one bad series can't sink a 100k run. Its steps
([`worker.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/worker/__init__.py)):

1. **Identity** — `make_run_id(cfg)` + `make_model_hash(...)` from
   [`registry/ids.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/registry/ids.py).
2. **Look up the model** — `get_model(model_name)` from
   [`models/`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/models/__init__.py) (see Layer 5).
3. **Resolve the transform** — `features.fit_transform_lambda` (fits per-series boxcox λ if asked),
   build a `ModelContext`.
4. **Resolve hyperparameters** — `_resolve_params`, which may call [`hpo.tune_model`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/hpo.py) for per-series Hyperparameter Optimization (HPO).
5. **Backtest** (if `cfg.backtest.enabled`) — `backtest.backtest_cell(...)` lays out the folds and fits a *fresh* model per fold ([`backtest.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/backtest/__init__.py)), scoring each with [`metrics.compute_metrics`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/metrics/__init__.py).
6. **Fit + predict + explain** — `features.build_features` → `model.fit(y, X)` → `model.predict(horizon, …)` → `model.diagnostics()` (including Tier 1 `feature_attributions()`) and `model.explain(horizon, X)` (attaching Tier 2 per-step `explanations` JSON to `preds`).
7. **Persist** (if `cfg.compute.persist_models`) — `model.serialize()` to a Cloud Storage artifact.

It returns a `CellResult` ([`worker.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/worker/__init__.py)) carrying predictions (with optional `explanations`), out-of-fold (OOF) rows, metrics, best parameters, fit diagnostics, and fit time — the raw material the registry writes.

Its pure downstream helpers, each a single-capability file:
[`backtest.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/backtest/__init__.py) (fold layout),
[`features.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/features/__init__.py) (transform + feature matrix),
[`metrics/`](https://github.com/statmike/scale-forecasting/tree/main/src/scale_forecasting/metrics) (the metric panel, one file per
metric, shared by worker, backtest, the ensemble scorer *and* the BigQuery engine).

---

## Layer 5 — the model system (add one file, it appears)

This is the part most data scientists will extend, so it's worth understanding precisely. See
[adding_a_model.md](./adding_a_model.md) for the how-to; this is the mechanism.

**The contract** — every model subclasses `BaseModel`
([`models/base_model.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/models/base_model.py)) and sets a few ClassVars
(`name`, `runtime`, `family`, `supports_exog`, `supports_explainability`, …) and implements two methods:

- `fit(y, X)` — fit on the (transformed) target and optional feature frame.
- `predict(horizon, X, quantiles)` — return the forecast frame with intervals.
- *(optional)* `feature_attributions()` and `explain(horizon, X)` — emit Tier 1 global feature importance (`dict[str, float]`) and Tier 2 per-horizon-step local attributions (`list[dict]`), automatically setting `supports_explainability = True`.
- *(optional)* `search_space(trial)` — declare the Hyperparameter Optimization (HPO) space; `serialize()` — override the default pickle.

**The registry** — a module-level dict `_REGISTRY` and a `register(model_cls)` function
([`base_model.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/models/base_model.py)). Each model file ends by calling
`register(MyModel)`, which stores it by its `name` (rejecting duplicates).

**Discovery** — [`models/__init__.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/models/__init__.py) imports every
model module for its `register()` **side effect**, then exposes `get_model(name)` and `list_models()`.
So dropping a new `models/foo.py` with one import line in `__init__.py` makes `foo` show up everywhere:
`playground --list`, the DAG planner's family grouping, the leaderboard — no other wiring.

**Who reads what** off a model class:

- `dag.group_models_by_family` and `router.split_by_runtime` read `.family` and `.runtime` to decide
  which family job a model lands in and whether that job runs in Python, Vertex AI AutoML, or BigQuery.
- `ray_io.split_gpu_cpu_models` reads `.family` (`deep_learning` → the GPU pool).
- `worker.run_cell` instantiates it and calls `fit`/`predict`/`explain`.

**BigQuery-native and Vertex AI AutoML models are metadata shims.** [`bigquery_native.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/models/bigquery_native.py) registers `arima_plus` (`ARIMA_PLUS` / `ARIMA_PLUS_XREG`) and `timesfm` (`AI.FORECAST`) as `BaseModel` subclasses with `runtime="bigquery"` and `family="native"`. Similarly, [`_vertex_automl_base.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/models/_vertex_automl_base.py) registers `vertex_l2l`, `vertex_tide`, `vertex_tft`, and `vertex_seq2seq` with `runtime="vertex_automl"` and `family="automl"`. In cloud runs, this lets the DAG planner route them to `bigquery_engine` and `automl_engine`. In local offline mode (`worker.run_cell` / `run_panel_model`), `VertexAutoMLBaseModel` also supplies a deterministic seasonal-ridge fallback with linear feature attributions so unit tests and `00_model_playground.ipynb` can exercise all 4 `vertex_*` models without cloud calls.

---

## Layer 6 — the registry (where results land)

[`registry/`](https://github.com/statmike/scale-forecasting/tree/main/src/scale_forecasting/registry) is the persistence boundary — pure row assemblers paired with BigQuery Storage Write API appends. Five native BigQuery tables absorb every run idempotently (append-only writes with deduplication on read):

| Table | Tier | Written by |
| :--- | :--- | :--- |
| `run_registry` | Run header — config and telemetry | `lifecycle.run_header` / `update_header` (once per run) |
| `run_jobs` | Per-family job trace — runtime, hardware, system job ID, status, telemetry | `lifecycle.run_job` (once per family job and ensemble) |
| `forecast_metadata` | Per-cell metrics, artifact links, and `fit_diagnostics` (including Tier 1 `feature_attributions`) | `cells.write_cells` (executor-side) |
| `forecast_predictions` | Forecast values, `quantiles`, and Tier 2 per-step `explanations` | `cells.write_cells` |
| `backtest_oof` | Out-of-fold (OOF) rows for learned ensembling | `cells.write_cells` |

The modules that implement this boundary:

- [`registry/`](https://github.com/statmike/scale-forecasting/tree/main/src/scale_forecasting/registry) — the write path: pure `assemble_*_rows` (`rows.py`), the Storage Write API encoder (`_proto_for`, `_encode_rows`, `_append_via_write_api`), and the header, `run_job`, and `write_cells` lifecycles. **The reusable seam:** `write_cells` runs executor-side inside Spark, Ray, Vertex, Compute Engine (GCE), Google Kubernetes Engine (GKE), AutoML, and BigQuery engines, so write throughput scales with compute rather than a tracking server's Queries Per Second (QPS).
- [`metadata.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/registry/metadata.py) & [`ddl.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/registry/ddl.py) — single source of truth for schema definitions and 100% table, view, and column `OPTIONS(description='...')` metadata, executed by `tables.ensure_tables` (which also backfills descriptions onto older registries via `sync_existing_descriptions`). Terraform owns the *containers*; the application owns the *tables*.
- [`ids.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/registry/ids.py) — `make_run_id(cfg)` (`<run-name-slug>-<12-hex>`) and `make_job_key(run_id, family, attempt)`. Because the digest is deterministic, repeat and multi-family runs converge on the same `run_id` by design.
- [`artifacts.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/registry/artifacts.py) — the Cloud Storage artifact layout `<artifact_root>/<run_id>/<basename>` in both directions: uploading serialized models for lineage, and scanning or deleting orphaned prefixes in `registry/ops.py`.
- [`views.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/registry/views.py) — the 11 analytical SQL views: five core operational views (`v_run_summary`, `v_run_jobs`, `v_model_leaderboard`, `v_model_leaderboard_comparable`, `v_backtest_coverage`) plus six diagnostic and Sales and Operations Planning (S&OP) views (`v_fva_waterfall`, `v_horizon_decay`, `v_bias_and_exceptions`, `v_anomalies`, `v_feature_attributions`, `v_executive_sop_summary`), each with column-level descriptions.
- [`bq_agent/`](https://github.com/statmike/scale-forecasting/tree/main/src/scale_forecasting/bq_agent) — opt-in Knowledge Catalog and stateful BigQuery Conversational Analytics Agent subpackage. It syncs 44 Business Glossary terms and `DataProfile` scans, registers `sf-registry-<dataset>` with 32 Golden SQL queries defaulting to the latest `COMPLETED` run, and exposes multi-turn Q&A via `Registry.ask()`, `Forecaster.ask()`, `python -m scale_forecasting.bq_agent`, and the `ask_forecast_registry` Model Context Protocol (MCP) tool.

---

## Layer 7 — per-job identity (one run, many systems)

A run fans across several platforms — Dataproc, Vertex Ray, Vertex AI CustomJob, Compute Engine (GCE), Google Kubernetes Engine (GKE), Vertex AI AutoML & Tabular Workflows, BigQuery — but every family job keeps one
identity that ties its platform job, its `run_jobs` row, and its offline plan together:

- **The canonical key** — `registry.ids.make_job_key(run_id, family, attempt)` →
  `sf-<run_id>-<family>-a<n>`. This is the one name the DAG plans (`dag_nodes`), the executor stamps,
  and a trace keys on. It lands in `run_jobs.job_id`.
- **The system id** — `job_launch._system_job_id(job_key, runtime)` maps the canonical key to each
  platform's legal charset/length: `dataproc_job_id` (Spark), `ray_submission_id` (Ray),
  `vertex_display_name` (Vertex CustomJob), `gce_instance_name` (GCE Single-VM), `gke_job_id` (GKE Indexed Job & Ray-on-GKE), `automl_job_id` (Vertex AI AutoML / Pipelines), and `bigquery_job_id` (native / ensemble). It lands in `run_jobs.system_job_id`, so you can jump from a
  run's trace straight to the platform console.
- **Attempts** — `jobs.next_job_attempt(run_id, family, force=…)` bumps the attempt so a `--force`
  re-run is a fresh, distinctly-keyed job under the same `run_id`; `v_run_jobs` surfaces the latest
  attempt per family.

The offline `dag_nodes` and the executed `run_jobs`/`v_run_jobs` are two views of the *same* map: what
*will* run (from the config alone) and what *did* run (from BigQuery). The SDK exposes both —
[`Forecaster.dag()`](./using_the_sdk.md) (planned nodes) and `Forecaster.jobs()` (executed
`JobTrace`s).

---

## Layer 8 — the identity seam (same code, everywhere)

The "same code local ↔ cluster" guarantee rests on three small files:

- [`settings.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/settings.py) — `Settings.resolve()` reads the `SF_*` env (`SF_PROJECT_ID`, `SF_CONNECTION`, `SF_WAREHOUSE_URI`, …) into one frozen object. Every engine and the registry resolve identity the same way, whether on your laptop via Application Default Credentials (ADC) or on a cloud worker.
- [`config.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/config.py) — loads, validates (strict, `extra="forbid"`), and
  freezes the `RunConfig`, and resolves each family's compute (`resolve_family_compute`). The
  normalized config is logged verbatim to `run_registry.raw_config`, so the config *is* the experiment
  record.
- [`_infra_args.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/_infra_args.py) — carries the `Settings` across the
  process boundary as `--sf-*` CLI args (Dataproc/Ray reject driver env), then re-exports them to env
  on the cluster *before* `Settings.resolve`. `infra_args_from(settings)` builds them submit-side;
  `export_infra_env(ns)` reads them on-cluster.

On-cluster, the batch/job driver lands in a thin entrypoint —
[`spark_entry.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/spark_entry.py),
[`ray_entry.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/ray_entry.py),
[`vertex_entry.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/vertex_entry.py), or
[`automl_submit.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/automl_submit.py) — which exports the infra env, loads the config
from its GCS URI, and dispatches to the named engine's `run()`. That's the whole boundary: the same
`run()` you can call in a notebook is what the cluster calls.

---

## The full call tree

The diagram below traces the exact module-to-module call spine from user entrypoints down to `worker.run_cell()` and BigQuery persistence:

```mermaid
flowchart TD
    subgraph Entry["1. Entrypoints & DAG Planning"]
        Caller["CLI · Notebook · Airflow · SDK"] --> MainRun["main.run(cfg)<br/>dag.plan_dag() · run_header()"]
        Play["playground.run_model()"]
    end

    subgraph Runtimes["2. Parallel Dispatch (7 Runtimes)"]
        direction TB
        PySubs["Python Submitters (launch_family_job)<br/>SparkSubmitter · RaySubmitter<br/>Vertex · GCE · GKE Submitters"]
        MgdSubs["Managed & SQL Runners<br/>VertexAutoMLSubmitter · bigquery_engine<br/>ensemble.run_ensembles()"]
        MainRun --> PySubs & MgdSubs
    end

    subgraph Worker["3. Shared Unit of Work & Registry"]
        PySubs --> RunGroup["spark_io.run_group()<br/>worker.run_panel_model()"]
        RunGroup & Play --> RunCell["worker.run_cell()<br/>1. build_features · 2. tune_model<br/>3. backtest_cell · 4. fit/predict/explain"]
        RunCell & MgdSubs --> WriteCells["registry.cells.write_cells()<br/>BigQuery Storage Write API"]
    end
```

**The reuse seams to notice:** `spark_io.run_group`, `cells.write_cells`, and `aggregate_status` are
shared **verbatim** by Spark, Ray, Vertex CustomJob, GCE, and GKE (`ray_io` and `vertex_engine` reuse them directly; `automl_engine` and `bigquery_engine` also write through `cells.write_cells`), and the `manage=True` header opened
by `main.run` threads `manage_header=False` into every family job so exactly one header row exists per
`run_id` while each family keeps its own `run_jobs` row. Those facts are what make "same code
everywhere, one job per family, one run" real.

---

## Where to start reading

1. [`config.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/config.py) — the run contract (what a run *is*).
2. [`worker.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/worker/__init__.py) — the unit of work (what actually runs per cell).
3. [`models/base_model.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/models/base_model.py) — the model interface + registry.
4. [`dag.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/dag.py) — how a config becomes a set of parallel family jobs.
5. [`main.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/main.py) — how it's all orchestrated.
6. Then one engine — [`spark_explode.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/engines/spark_explode.py) — to see
   the fan-out, and [`registry/`](https://github.com/statmike/scale-forecasting/tree/main/src/scale_forecasting/registry) to see the write path.

## See also

- [configuration_reference.md](./configuration_reference.md) — every config field and option value.
- [adding_a_model.md](./adding_a_model.md) — add a model in one file (the Layer 5 how-to).
- [adding_a_metric.md](./adding_a_metric.md) — add a metric in one file; the same factory pattern,
  and the table column, its migration and the leaderboard projection come with it.
- [output_schemas.md](./output_schemas.md) — the registry tables' column-by-column layout.
- [running_and_reviewing.md](./running_and_reviewing.md) — submit, watch, and review a run.
- [editing_code_without_rebuilding.md](./editing_code_without_rebuilding.md) — why a code edit ships on
  the next run with no image rebuild (the runtime code-delivery seam).
- [runtime_dependencies.md](./runtime_dependencies.md) — how each service gets its software and stays
  aligned across three layers (substrate, Python runtime, GPU driver).
