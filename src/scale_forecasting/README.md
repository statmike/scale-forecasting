# `scale_forecasting` Package (`src/scale_forecasting/`)

This package implements the entire `scale-forecasting` platform around **one capability per file** and a strict boundary between **pure offline planning/math** and **cloud I/O**. Every execution surface — local Python, Dataproc Spark, Ray, Vertex AI `CustomJob`, Compute Engine (GCE), Google Kubernetes Engine (GKE), Vertex AI AutoML, BigQuery ML, and Cloud Composer — imports this same package and runs the shared per-series unit of work ([`worker.run_cell`](./worker/__init__.py)).

The package root ([`__init__.py`](./__init__.py)) uses a PEP 562 lazy `__getattr__` loader so importing `scale_forecasting` never pulls in heavy optional dependencies (`pyspark`, `ray`, `torch`, `neuralprophet`) until a caller explicitly requests them.

```mermaid
flowchart TD
    subgraph entry["1. Entry Surfaces"]
        sdk["Python SDK & Workbench<br/>sdk/ · workbench/ · review/<br/>playground/ · report/"]
        cli["CLI, Auto & AI Agents<br/>main.py · cli.py · autoforecast/<br/>mcp_server/ · surfaces/ · airflow"]
        direct["Direct Worker & Engines<br/>worker/ · engines/spark_io.py<br/>engines/ray_io.py · vertex_engine.py"]
    end

    subgraph plan["2. Planning, Profiling & Sizing"]
        cfg["Config & Settings<br/>config*.py · settings.py<br/>identity.py · workload.py"]
        prof["Profiling & Validation<br/>profiling/ · validation.py<br/>planning/ · policy/"]
        res["Sizing, Quotas & Hardware<br/>resources/ · quota/ · capacity.py<br/>compute_fallback.py · hardware.py"]
    end

    subgraph submit["3. Cloud Submission & Probes"]
        sub["Launch & Code Delivery<br/>orchestrator.py · dag.py · router.py<br/>job_launch.py · staging.py · code_delivery.py"]
        runtimes["Runtime Submitters<br/>submit.py · cluster_submit.py · ray_submit.py<br/>vertex_submit.py · gce/ · gke/ · automl_submit.py"]
        probes["Probes, Clusters & Repair<br/>probes/ · clusters/ · shared_clusters.py<br/>retry_run.py · retry_policy.py"]
    end

    subgraph core["4. Forecasting & Prescriptive Core"]
        eng["Execution Engines<br/>engines/ (7 runtimes)<br/>ensemble_runner/ · evolve/"]
        science["Features, Backtest & Risk<br/>features/ · backtest/ · similarity/<br/>reconciliation/ · copula/ · diagnostics/"]
        mod["Models, Metrics & Solvers<br/>models/ (37 models) · metrics/ (21 metrics)<br/>inventory/ · commercial/ · goal_seek/"]
    end

    reg[("5. BigQuery Run Registry<br/>registry/ (5 tables · 11 views · DDL)<br/>bq_agent/ (Knowledge Catalog · DataAgent)")]

    sdk & cli --> cfg & prof & res
    cfg & prof & res --> sub & runtimes & probes
    sub & runtimes & probes --> eng
    direct --> science
    eng --> science --> mod
    eng & sub --> reg
```

---

## Subpackages (42 Modular Capabilities)

Each subpackage below owns a focused domain and ships its own `README.md` with an internal dependency diagram and module table.

### Core Modeling, Metrics, Data & Engines

These six subpackages provide the **37 models**, **21 metrics**, distributed execution engines, worker contract, synthetic benchmark generators, and feature/transform pipelines:

| Subpackage | Purpose |
| :--- | :--- |
| **[`models/`](./models/README.md)** | All **37 models** across five families (`statistical`, `ml`, `deep_learning`, `automl`, `native`), the `BaseModel` contract (local, global, hybrid, and two-tier explainability), and shared adapters. |
| **[`metrics/`](./metrics/README.md)** | All **21 metrics** (16 point + 5 prediction-interval metrics), `BaseMetric` contract, shared interval helpers, and the `METRIC_NAMES` schema driver. |
| **[`engines/`](./engines/README.md)** | Execution engines across all **7 runtimes**: Dataproc Spark, Ray on Vertex AI and GKE, Vertex AI `CustomJob`, GCE Single-VM, GKE Indexed Jobs, Vertex AI AutoML, and BigQuery SQL (`bq_sql/`). |
| **[`worker/`](./worker/README.md)** | Shared per-series `run_cell()` and cross-series `run_panel_model()` execution units plus covariate/error sanitization used identically locally and in cloud workers. |
| **[`features/`](./features/README.md)** | Exogenous design-matrix construction, 3-tier covariates, Fourier terms, level shifts, Syntetos–Boylan Classification (SBC) regimes, and composable `@<tag>` variant resolution. |
| **[`data_gen/`](./data_gen/README.md)** | Synthetic multi-archetype time-series panel generator (`generator.py`), quick offline sample loaders (`samples.py`), and distributed Spark seeding (`seed_spark.py`). |

### Backtesting, Ensembling, Reconciliation & Uncertainty

These eight subpackages implement rolling-origin cross-validation, mathematical and BigQuery-backed ensembling, spatial/temporal/simplex coherence, cold-start transfer, similarity, and joint tail risk:

| Subpackage | Purpose |
| :--- | :--- |
| **[`backtest/`](./backtest/README.md)** | Pure offline rolling-origin walk-forward backtest geometry (`expanding`, `sliding`, `expanding_frozen`, `expanding_stale`) and short-series policy runner. |
| **[`ensembler/`](./ensembler/README.md)** | Pure mathematical forecast blending across calculated (`mean`, `median`, `inverse_error`) and learned (`nnls`, `ridge`, `xgb`) stackers. |
| **[`ensemble_runner/`](./ensemble_runner/README.md)** | BigQuery-backed ensemble execution, incremental microbatch draining, post-run re-ensembling, and cross-run ensembling. |
| **[`reconciliation/`](./reconciliation/README.md)** | Spatial hierarchical/grouped reconciliation (`bottom_up`, `top_down`, `middle_out`, `ols`, `wls_struct`, `wls_var`, `mint_shrink`, `mint_nonneg`), Temporal Hierarchies (THieF), and `cross_temporal_mint`. |
| **[`simplex/`](./simplex/README.md)** | Aitchison compositional market-share transforms (`@transform_clr`, `@transform_ilr`), multiplicative zero replacement, and panel coherence validation. |
| **[`cold_start/`](./cold_start/README.md)** | New Product Introduction (NPI) Bass, Weibull, and Arps diffusion curves, Stock Keeping Unit (SKU) supersession stitching, and donor-pool shrinkage transfer. |
| **[`similarity/`](./similarity/README.md)** | Seven-lens multi-modal time-series similarity (`hybrid`, `physics_attractor`, `spectral_phase`, `elastic_dtw`, `minirocket`, `structural_signature`, `foundation_latent`), analog clustering, substitute matching, and emerging-trend detection. |
| **[`copula/`](./copula/README.md)** | Joint cross-series and cross-horizon Gaussian, Student-$t$, and Iman–Conover copula trajectories, proper scoring rules, and Value at Risk (VaR) / Conditional Value at Risk (CVaR) tail risk. |

### Diagnostics, Prescriptive Optimization & Auto-Forecaster

These 12 subpackages power the Forecaster Workbench: econometric evaluation, causal elasticity, scenario simulation, Mixed-Integer Linear Program (MILP) and Quadratic Program (QP) optimization, autonomous model selection, and code evolution:

| Subpackage | Purpose |
| :--- | :--- |
| **[`diagnostics/`](./diagnostics/README.md)** | Forecast Value Added (FVA) significance tests, horizon decay, Trigg bias tracking, anomaly/change-point detection, realized drift, revision stability, and $(s, S)$ inventory policies. |
| **[`elasticity/`](./elasticity/README.md)** | Double Machine Learning (DML) price/promotion elasticity decomposition (baseline, incremental lift, pull-forward dip, cannibalization, and complementary halo). |
| **[`scenarios/`](./scenarios/README.md)** | Five-stage counterfactual what-if simulation chaining demand shocks, gross-margin curves, hierarchical reconciliation, and inventory impact. |
| **[`goal_seek/`](./goal_seek/README.md)** | Constrained Minimum-Trace QP top-down target allocation (`allocate_target`) with locked nodes, capacity bounds, and smoothness penalties. |
| **[`inventory/`](./inventory/README.md)** | Portfolio-constrained multi-SKU replenishment, simplex size-curve integer pre-pack allocation, and lateral store-to-store rebalancing MILPs. |
| **[`commercial/`](./commercial/README.md)** | Retail commercial sparse MILPs for lifecycle markdown/perishable clearance, vendor contract volume/rebate tiers, and assortment delisting transference. |
| **[`scenario_optimization/`](./scenario_optimization/README.md)** | Prescriptive two-stage price and promotional calendar MILP optimizer maximizing margin under cadence and budget constraints. |
| **[`autoforecast/`](./autoforecast/README.md)** | Glass-Box Auto-Forecaster config compiler (`build_config`), bounded closed-loop `autofocus` controller, and 7-question practitioner trust assessment. |
| **[`policy/`](./policy/README.md)** | Panel-to-blueprint decision rules, 4-anchor baseline ladder, exposure-tier model/feature routing, and multi-branch `autofocus` Directed Acyclic Graph (DAG) proposals. |
| **[`benchmark_bank/`](./benchmark_bank/README.md)** | Deterministic 20-panel Synthetic Data-Generating Process (DGP) benchmark generators and 9 real-world public dataset fetchers with atomic caching. |
| **[`evolve/`](./evolve/README.md)** | Opt-in AlphaEvolve and Vertex AI Gemini `# EVOLVE-BLOCK` code evolution harness with Abstract Syntax Tree (AST) sandbox, `+1e6` lookahead probe, and 3-Gate Anti-Overfitting Ratchet. |
| **[`report/`](./report/README.md)** | Self-contained interactive HTML and JSON executive report builder (`export_report`). |

### SDK, Workbench, Review, Registry & AI Agent Surfaces

These eight subpackages expose user-facing Python APIs, live monitoring, BigQuery registry persistence, Knowledge Catalog integration, and Model Context Protocol (MCP) tooling:

| Subpackage | Purpose |
| :--- | :--- |
| **[`sdk/`](./sdk/README.md)** | Top-level `Forecaster` and `Registry` Python SDK classes coordinating planning, execution, monitoring, repair, and conversational queries. |
| **[`workbench/`](./workbench/README.md)** | `WorkbenchMixin` and `PlaygroundWorkbenchMixin` binding diagnostics, elasticity, similarity, Adaptive Conformal Inference (ACI), copula, reconciliation, and optimization methods onto `Forecaster`. |
| **[`playground/`](./playground/README.md)** | Pure-offline single-series and panel bake-off sandbox (`run_model`, `bakeoff`) requiring zero cloud credentials. |
| **[`review/`](./review/README.md)** | Live run progress monitoring, post-run leaderboard and calibration analysis, two-tier feature attributions, and matplotlib visualizations. |
| **[`registry/`](./registry/README.md)** | BigQuery Data Definition Language (DDL), column/object descriptions, deterministic `run_id` hashing, Storage Write API streaming, **11 analytical SQL views**, and operator maintenance verbs. |
| **[`bq_agent/`](./bq_agent/README.md)** | Knowledge Catalog Business Glossary (**44 terms**) and `DataProfile` scans, strict scope discovery, **32 Golden SQL queries**, stateful BigQuery `DataAgent` chat, and offline Q&A router. |
| **[`surfaces/`](./surfaces/README.md)** | Deterministic generator and drift checker for `run_config.schema.json`, `llms.txt`, `llms-full.txt`, skill reference files, `visual_architecture.md` sync, and release notes. |
| **[`mcp_server/`](./mcp_server/README.md)** | Built-in `stdio` JSON-RPC 2.0 MCP server (`python -m scale_forecasting.mcp`) exposing 7 read-only resources and **14 tools** with `--allow-launch` guards. |

### Planning, Profiling, Sizing & Cloud Runtime Lifecycle

These eight subpackages translate panel profiles and live regional quotas into sized cluster, VM, and pod submissions with reconciliation probes:

| Subpackage | Purpose |
| :--- | :--- |
| **[`planning/`](./planning/README.md)** | Offline run planning, panel feasibility analysis, artifact staging helpers, and dry-run plan inspection. |
| **[`profiling/`](./profiling/README.md)** | Empirical per-cell CPU/memory/wall-time measurement, representative series sampling, 7-runtime duration and cost prediction, and cost-weighted bucketing. |
| **[`resources/`](./resources/README.md)** | Machine-type catalog, GPU compatibility validation, and concrete worker/executor sizing across all 7 runtimes. |
| **[`quota/`](./quota/README.md)** | Live regional CPU and GPU quota inspection and pre-launch headroom checks. |
| **[`probes/`](./probes/README.md)** | Live runtime-to-registry status reconciliation, job cancellation, and abandoned-row settling. |
| **[`clusters/`](./clusters/README.md)** | Pure Vertex AI Ray cluster naming, labels, and shared cluster bracket specifications. |
| **[`gce/`](./gce/README.md)** | Direct GCE Single-VM submission with container boot metadata and triple-redundant zero-orphan auto-delete teardown. |
| **[`gke/`](./gke/README.md)** | GKE Indexed Job (`gke_mode="job"`) and KubeRay (`gke_mode="ray"`) manifest builders, submission, and pod monitoring. |

---

## Top-Level Modules by Role

### 1. Configuration, Schemas & Entrypoints

These modules own the `RunConfig` Pydantic contract, CLI parsing, DAG orchestration, and backward-compatible public facades over the subpackages above:

| Module(s) | Purpose |
| :--- | :--- |
| [`__init__.py`](./__init__.py), [`py.typed`](./py.typed) | PEP 562 lazy package root avoiding heavy eager imports, plus PEP 561 marker advertising authoritative type annotations (`mypy` zero-error gate). |
| [`config.py`](./config.py), [`config_literals.py`](./config_literals.py), [`config_blocks.py`](./config_blocks.py), [`config_compute.py`](./config_compute.py), [`config_schema.py`](./config_schema.py), [`config_io.py`](./config_io.py), [`config_resolution.py`](./config_resolution.py) | Layered frozen Pydantic `RunConfig` contract: Layer-0 literals, domain/compute config blocks, root schema validation, JSON/GCS loaders, and `@<tag>` model-variant expansion. |
| [`main.py`](./main.py), [`cli.py`](./cli.py), [`cli_reports.py`](./cli_reports.py), [`orchestrator.py`](./orchestrator.py) | Primary CLI entrypoint (`python -m scale_forecasting.main`), report/DAG formatting helpers, and multi-family parallel run orchestration with cell borrowing. |
| [`airflow_emit.py`](./airflow_emit.py), [`airflow_tasks.py`](./airflow_tasks.py) | Renders any `RunConfig` into a standalone Cloud Composer (Airflow) DAG (`dag_<run_id>.py`) and provides the task callables each node invokes. |
| [`auto.py`](./auto.py), [`auto_policy.py`](./auto_policy.py), [`benchmarks.py`](./benchmarks.py), [`agent_surfaces.py`](./agent_surfaces.py), [`mcp.py`](./mcp.py) | Backward-compatible top-level facades delegating to `autoforecast/`, `policy/`, `benchmark_bank/`, `surfaces/`, and `mcp_server/`. |
| [`clearance_optimizer.py`](./clearance_optimizer.py), [`inventory_optimizer.py`](./inventory_optimizer.py), [`scenario_optimizer.py`](./scenario_optimizer.py), [`ensemble_run.py`](./ensemble_run.py), [`temporal_reconciliation.py`](./temporal_reconciliation.py), [`launch_plan.py`](./launch_plan.py) | Backward-compatible facades over `commercial/`, `inventory/`, `scenario_optimization/`, `ensemble_runner/`, `reconciliation/`, and `planning/`. |

### 2. Core Forecasting & Calibration Primitives

These pure-offline modules provide calibration, transforms, sign constraints, moving-holiday windows, optuna tuning, and shared sparse-MILP helpers:

| Module(s) | Purpose |
| :--- | :--- |
| [`calibration.py`](./calibration.py), [`calibration_primitives.py`](./calibration_primitives.py), [`aci.py`](./aci.py) | Out-of-Fold (OOF) conformal interval calibration, shared calibration math primitives, and online Adaptive Conformal Inference (ACI) with volatility normalization. |
| [`transforms.py`](./transforms.py), [`seasonality.py`](./seasonality.py) | Target transforms (`none`, `log1p`, `boxcox`, `clr`, `ilr`) and pandas frequency-to-seasonal-period / Fourier-harmonic mappings. |
| [`monotonicity.py`](./monotonicity.py), [`holiday_window.py`](./holiday_window.py) | Economic `@monotone` sign-constraint resolution (`lsq_linear` bounded Ridge and tree constraints) and asymmetric pre/post-holiday window ramps. |
| [`hpo.py`](./hpo.py), [`prescriptive_frames.py`](./prescriptive_frames.py) | Optuna Hyperparameter Optimization (HPO) (`fleetwide` or `per_series`) and shared sparse-MILP constraint and frame primitives used across retail optimizers. |

### 3. DAG Planning, Sizing, Quotas & Validation

These modules resolve infrastructure identity, validate source panels, split models into family DAG nodes, and handle capacity fallbacks:

| Module(s) | Purpose |
| :--- | :--- |
| [`settings.py`](./settings.py), [`identity.py`](./identity.py), [`errors.py`](./errors.py) | `SF_*` deployment settings, calling-principal audit identity, typed `ScaleForecastError` hierarchy (`MissingExtraError`, `JobIdTaken`, etc.), extras probing, and shared logging seam. |
| [`dag.py`](./dag.py), [`router.py`](./router.py), [`commands.py`](./commands.py), [`workload.py`](./workload.py) | Splits models into per-family `FamilyJobNode`s, wires shared-cluster and ensemble edges, estimates dry-run cell fan-out, and emits portable launch commands. |
| [`validation.py`](./validation.py), [`hardware.py`](./hardware.py), [`device_audit.py`](./device_audit.py) | Pre-flight input-contract validator, GPU usefulness and provisioned hardware carriers, and runtime CUDA utilization audit verdicts. |
| [`capacity.py`](./capacity.py), [`compute_fallback.py`](./compute_fallback.py) | Structured capacity-exhaustion state tracking and ordered multi-region, zone, and machine-type failover chains. |

### 4. Cloud Submission, Code Delivery & Worker Entrypoints

These modules ship application code at submit time, launch and monitor jobs across all cloud runtimes, manage shared clusters, and drive surgical repairs:

| Module(s) | Purpose |
| :--- | :--- |
| [`code_delivery.py`](./code_delivery.py), [`staging.py`](./staging.py), [`shared_clusters.py`](./shared_clusters.py) | Deterministic `src.zip` packaging for Spark/Vertex/GCE/GKE, Ray `uv` `runtime_env` assembly, Cloud Storage artifact staging, and reference-counted cluster sharing. |
| [`job_launch.py`](./job_launch.py), [`job_wait.py`](./job_wait.py), [`job_outcome.py`](./job_outcome.py), [`submitters.py`](./submitters.py) | Parallel per-family job dispatch, attempt-counter handling, liveness-aware polling, terminal status roll-ups, and the unified runtime-submitter interface. |
| [`submit.py`](./submit.py), [`batch_infra.py`](./batch_infra.py), [`batch_telemetry.py`](./batch_telemetry.py), [`spark_properties.py`](./spark_properties.py) | Dataproc Serverless batch submission, deployment envelope resolution, GPU Spark property assembly, and live telemetry readers. |
| [`dataproc_cluster.py`](./dataproc_cluster.py), [`cluster_submit.py`](./cluster_submit.py), [`cluster_deps.py`](./cluster_deps.py), [`cluster_telemetry.py`](./cluster_telemetry.py) | Ephemeral and named Dataproc GCE cluster lifecycle, packed-venv init action wiring, PySpark submission, and teardown. |
| [`ray_cluster.py`](./ray_cluster.py), [`ray_submit.py`](./ray_submit.py), [`ray_jobs.py`](./ray_jobs.py), [`ray_infra.py`](./ray_infra.py), [`ray_telemetry.py`](./ray_telemetry.py), [`ray_reaper.py`](./ray_reaper.py) | Ray on Vertex AI cluster lifecycle, autoscaling pools, bearer-token-resilient job polling, telemetry flattening, and leaked-cluster reaping. |
| [`vertex_submit.py`](./vertex_submit.py), [`gce_submit.py`](./gce_submit.py), [`gke_submit.py`](./gke_submit.py), [`automl_submit.py`](./automl_submit.py) | Launchers for Vertex AI `CustomJob`, GCE Single-VM (facade over `gce/`), GKE Indexed Job/KubeRay (facade over `gke/`), and Vertex AI AutoML Tabular Workflows. |
| [`retry_run.py`](./retry_run.py), [`retry_policy.py`](./retry_policy.py) | Pure repair classifier and confirmation-gated surgical retry targeting only failed or missing `(series_id, model)` cells. |
| [`_entry.py`](./_entry.py), [`_infra_args.py`](./_infra_args.py), [`spark_entry.py`](./spark_entry.py), [`ray_entry.py`](./ray_entry.py), [`vertex_entry.py`](./vertex_entry.py) | Shared on-cluster worker entrypoints and CLI-to-`SF_*` infrastructure argument mapping for Dataproc, Ray, Vertex AI, GCE, and GKE jobs. |
| [`smoke_run.py`](./smoke_run.py), [`notebook_acceptance.py`](./notebook_acceptance.py) | Post-deploy Terraform smoke entrypoint and headless Colab Enterprise acceptance harness across all 13 notebooks. |
