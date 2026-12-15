# Platform overview

`scale-forecasting` is a declarative, multi-engine time-series forecasting platform for Google Cloud. You describe *what* to forecast in one JSON configuration — the BigQuery source table, horizon, models, evaluation metrics, and ensemble strategies — while keeping your data in BigQuery with zero replication.

From that single file, the platform compiles a parallel per-family Directed Acyclic Graph (DAG) across **7 Google Cloud runtimes** and evaluates **37 models** across **21 evaluation metrics**. It extracts two-tier feature attributions, reconciles spatial and temporal hierarchies, and streams results into 5 self-documenting BigQuery tables, **11 Analytical SQL Views**, **Knowledge Catalog** Business Glossaries, and a stateful **BigQuery Conversational Analytics `DataAgent`**.

```mermaid
flowchart LR
    subgraph PREP["1. Data, Config & Launch"]
        direction TB
        SRC["Your Data (BigQuery or DataFrame)<br/>series · timestamps · covariates · hierarchies"]
        CFG["Create a Config File (JSON)<br/>Hand-crafted OR use Auto-Forecaster"]
        LAUNCH["Launch & Orchestrate<br/>SDK · CLI · Notebooks · Airflow · Batch · MCP"]
        R["Parallel Family DAG Router<br/>Routes active families (1 job or pool per family)<br/>statistical · ml · deep_learning · automl · native"]
        SRC --> CFG --> LAUNCH --> R
    end
    subgraph RUN["2. Zero-Idle Compute on Google Cloud (Chosen per Family)"]
        direction LR
        S["Serverless Spark or Spark Cluster"]
        RY["Ray on Vertex AI or GKE"]
        V["Vertex AI CustomJob"]
        G["Compute Engine Single VM (Self-Deleting)"]
        K["GKE (Indexed Job or Ray · Scale-to-Zero)"]
        A["Vertex AI AutoML & Tabular Workflows"]
        B["BigQuery ML (CREATE MODEL · AI.FORECAST)"]
    end
    subgraph OUT["3. Governed Results & Trust in BigQuery"]
        direction TB
        REG["5 BigQuery Registry Tables<br/>forecasts · backtests · metadata<br/>runs · jobs"]
        VIEWS["11 Analytical SQL Views<br/>Leaderboards · FVA · Exceptions<br/>Anomalies · S&OP Scorecard"]
        USE["Practitioner Trust & Consumption<br/>BigQuery DataAgent · Knowledge Catalog<br/>7-Question Assessment · SDK · Looker"]
        REG --> VIEWS --> USE
    end

    PREP --> RUN --> OUT

    classDef data fill:#E8F0FE,stroke:#4285F4,stroke-width:2px,color:#174EA6
    classDef config fill:#FEF7E0,stroke:#F9AB00,stroke-width:2px,color:#7A5A00
    classDef route fill:#FCE8E6,stroke:#EA4335,stroke-width:2px,color:#A50E0E
    classDef compute fill:#E6F4EA,stroke:#34A853,stroke-width:2px,color:#0D652D
    class SRC,REG,VIEWS,USE data
    class CFG,LAUNCH config
    class R route
    class S,RY,V,G,K,A,B compute
```

New to the project? Start with [Getting started](./getting_started.md) for a 5-minute local forecast and your first cloud run, or open the [Visual system walkthrough](./visual_architecture.md) to zoom into every box of the diagram above across 9 color-coded levels + a 5-persona entry map traced directly to code, guides, notebooks, and tests.

---

## Why `scale-forecasting`?

Traditional forecasting pipelines fracture when teams move from a few dozen series to tens or hundreds of thousands across retail, supply chain, energy, or finance. The table below maps the eight most common bottlenecks to how `scale-forecasting` resolves them:

| Challenge | Traditional approach | The `scale-forecasting` solution | Deep dive |
| :--- | :--- | :--- | :--- |
| **Library fragmentation** | Separate codebases for Statsmodels, StatsForecast, Prophet, PyTorch, foundation models, Vertex AI AutoML, and SQL models. | **Unified model contract:** Every model implements [`BaseModel`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/models/base_model.py). All 37 models (`local`, `global`, and `hybrid`) share identical inputs, outputs, and metrics. | [models_reference.md](./models_reference.md) |
| **Compute scaling limits** | Single-node memory exhaustion and slow sequential loops. | **Per-family distributed execution:** Automatic fan-out across Dataproc Serverless, Vertex AI CustomJob, Compute Engine (GCE), Google Kubernetes Engine (GKE), Ray on Vertex AI or GKE, Vertex AI AutoML, and BigQuery ML. | [runtimes_reference.md](./runtimes_reference.md) |
| **Infrastructure lock-in** | Forced choice between pure Spark, pure Ray, or pure SQL. | **Multi-engine Directed Acyclic Graph (DAG):** Run any mix of the 7 runtimes concurrently under one `run_id`, so wall-clock time is bounded by the slowest family rather than their sum. | [architecture.md](./architecture.md) |
| **Uncertainty calibration** | Gaussian assumptions that misprice skewed real-world demand. | **Conformal residual intervals:** Distribution-free prediction intervals calibrated against rolling out-of-fold (OOF) backtest errors. | [backtesting.md](./backtesting.md) |
| **Hierarchical & temporal incoherence** | Child, parent, and multi-frequency forecasts fail to add up, or market shares drift from 100%. | **3-mode reconciliation & simplex closure:** Reconciles spatial trees, Temporal Hierarchies (`THieF`), and joint `cross_temporal_mint`, alongside `@transform_ilr` / `@transform_clr` simplex closure and top-down Goal-Seek Quadratic Programming (QP). | [hierarchical_forecasting.md](./hierarchical_forecasting.md) · [features_and_covariates.md](./features_and_covariates.md) |
| **Operational opacity** | Disconnected log files and ad-hoc evaluation tables. | **Self-documenting BigQuery registry & `DataAgent`:** Storage Write API streaming, two-tier feature attributions (`attributions_df`), 11 analytical SQL views, Knowledge Catalog Business Glossary, and conversational queries (`Registry.ask()`). | [output_schemas.md](./output_schemas.md) · [agent_and_mcp_guide.md](./agent_and_mcp_guide.md) |
| **Brittle batch failures** | One failing series aborts an entire multi-hour distributed job. | **Surgical cell repair & live probes:** Re-runs only failed `(ts_id, model_type)` cells without recomputing healthy series and reconciles job state automatically. | [operations.md](./operations.md) |
| **Manual tuning vs. black-box AutoML** | Days of hand-tuning JSON or an opaque box that hides why models were picked. | **Glass-box auto-forecaster, `autofocus` & `Forecaster.evolve()`:** Compiles explained configs in deterministic pure Python (evolved offline with AlphaEvolve on Gemini Enterprise), honors user pins, borrows prior models, and supports opt-in `# EVOLVE-BLOCK` evolution under a 3-Gate Anti-Overfitting Ratchet. | [auto_forecaster.md](./auto_forecaster.md) · [alphaevolve_runner.md](./alphaevolve_runner.md) |

---

## Technology stack on Google Cloud

Each layer of the platform maps directly to a managed Google Cloud service so teams avoid building bespoke orchestration or storage plumbing:

| Layer | Google Cloud service | Role in `scale-forecasting` | Reference |
| :--- | :--- | :--- | :--- |
| **Data warehouse & lakehouse** | BigQuery & BigLake Apache Iceberg | Stores source panels (`source_series_native`, `source_series_iceberg`), the 5 self-documenting registry tables, and the 11 analytical SQL views. | [reading_source_data.md](./reading_source_data.md) · [output_schemas.md](./output_schemas.md) |
| **Catalog & conversational analytics** | Knowledge Catalog & BigQuery Conversational Analytics | Syncs a 44-term forecasting Business Glossary, DataProfile scans, 32 Golden SQL queries, and a stateful `DataAgent` (`sf-registry-<dataset>`) scoped strictly to registry tables, 11 views, and discovered source tables. | [agent_and_mcp_guide.md](./agent_and_mcp_guide.md) · [api/bq_agent.md](./api/bq_agent.md) |
| **SQL-native forecasting** | BigQuery ML | Executes `ARIMA_PLUS`, `ARIMA_PLUS_XREG`, and zero-shot foundation models via `AI.FORECAST` (`TimesFM`) directly in SQL. | [runtimes_reference.md](./runtimes_reference.md) |
| **Managed AutoML & pipelines** | Vertex AI AutoML & Tabular Workflows (`vertex_automl`) | Runs managed Tabular Workflow pipelines and AutoML training jobs (`vertex_l2l`, `vertex_tide`, `vertex_tft`, `vertex_seq2seq`) with Stage-1 Hyperparameter Optimization (HPO) reuse and baseline attributions. | [models_reference.md](./models_reference.md) |
| **Serverless & cluster Spark** | Dataproc Serverless & Dataproc on Compute Engine (`spark`) | Runs Arrow-backed `applyInPandas` fan-out across serverless batches, managed clusters, or interactive Spark Connect sessions. | [runtimes_reference.md](./runtimes_reference.md) |
| **Single-VM & worker-pool jobs** | Vertex AI Custom Training (`vertex`) & Compute Engine (`gce`) | Runs serverless single-VM, self-deleting `runtime="gce"`, and multi-VM worker pools on CPU or `T4`/`L4`/`A100` GPUs with Storage Read API row-range pushdown. | [runtimes_reference.md](./runtimes_reference.md) |
| **Kubernetes batch & Ray** | Google Kubernetes Engine (`gke`) & Vertex AI Ray (`ray`) | Runs Kubernetes `batch/v1` Indexed Jobs via `gke_mode="job"` and autoscaling Ray pools on Vertex AI or GKE with fractional GPU packing. | [runtimes_reference.md](./runtimes_reference.md) · [quota_and_scale.md](./quota_and_scale.md) |
| **Notebooks & orchestration** | Colab Enterprise & Cloud Composer 3 | Hosted notebooks pre-wired to the `sf-main` runtime template and optional scheduled Apache Airflow Directed Acyclic Graphs (DAGs) via `--emit-airflow`. | [notebook_runtimes.md](./notebook_runtimes.md) · [deploying_on_gcp.md](./deploying_on_gcp.md) |

---

## How runs work: declarative JSON configurations

Instead of maintaining separate training scripts for each runtime, you define an entire experiment in one JSON file (or Python dictionary validated by `RunConfig`). The semantic fields hash to a deterministic `<slug>-<12hex>` `run_id`, so identical runs deduplicate cleanly across local tests and cloud environments:

```json
{
  "run_name": "hybrid_stacked_ensemble",
  "data": {
    "source_table": "source_series_iceberg",
    "series_limit": 100,
    "horizon": 14
  },
  "models": ["theta", "holtwinters", "xgboost", "arima_plus"],
  "compute": {
    "families": {
      "statistical": {"runtime": "spark"},
      "ml": {"runtime": "spark"}
    }
  },
  "backtest": {
    "enabled": true,
    "scheme": "expanding",
    "n_folds": 3,
    "decision_metric": "wape"
  },
  "ensemble": {
    "enabled": true,
    "strategies": ["mean", "inverse_error", "nnls", "xgb"]
  }
}
```

Each top-level block in `RunConfig` governs one clear concern:

| Section | What it controls |
| :--- | :--- |
| `data` | Source table (native BigQuery or BigLake Iceberg), `series_limit`, series/date/target columns, frequency, and `horizon`. |
| `models` | Model identifiers to fit, grouped automatically into `statistical`, `ml`, `deep_learning`, `automl`, and `native` families. |
| `compute` | Default and per-family `runtime`, mode (`spark_mode`, `gke_mode`, `ray_mode`, `automl_mode`), `machine_type`, `workers`, GPUs, and regional fallback. |
| `backtest` | Cross-validation scheme (`expanding`, `sliding`, `expanding_frozen`, `sliding_frozen`), fold count, `decision_metric`, and conformal or online Adaptive Conformal Inference (ACI) calibration. |
| `features` | Holidays with pre/post `holiday_window` ramps, Fourier seasonality, level shifts, 3-tier covariates, heating/cooling `degree_day_cols`, `@monotone` constraints, `clr`/`ilr` simplex, `supersession_map`, and New Product Introduction (NPI) cold-start transfer (`@arps_decline`, similarity matching). |
| `hpo` | Optuna Hyperparameter Optimization (HPO) trial budget, search spaces, and `fleetwide` vs. `per_series` tuning. |
| `ensemble` | Consensus rules (`mean`, `median`, `inverse_error`, `champion`, `horizon_specialist`), out-of-fold (OOF) similarity smoothing, learned stackers (`nnls`, `ridge`, `xgb`), and `barrier` or `microbatch` mode. |
| `hierarchy` | Aggregation levels (`levels`), latent `similarity_hierarchy` discovery, and coherent reconciliation methods (`reconciliation_methods`). |
| `output` | Registry dataset routing (`registry_dataset`), quantiles, conformal or online ACI intervals (`calibration_method`), physical bounds, Newsvendor costs, and opt-in BigQuery `DataAgent` sync (`ensure_bq_agent`). |

Full field-by-field specification: [Configuration reference](./configuration_reference.md).

---

## Five ways to run

Every launch surface runs the exact same orchestration path (`main.run`), so a workflow tested locally in Python promotes to a scheduled Cloud Composer 3 Directed Acyclic Graph (DAG) without rewriting logic:

```mermaid
flowchart TD
    SRC["Author RunConfig JSON<br/>Hand-crafted OR Auto-Forecaster"] --> CFG["Validated RunConfig<br/>Deterministic {slug}-{12hex} run_id"]

    subgraph LOCAL["Local & Interactive Surfaces"]
        E1["1. Python SDK<br/>Forecaster.run / auto"]
        E2["2. Terminal CLI<br/>main --config / --auto"]
    end

    subgraph CLOUD["Staged, Scheduled & Embedded Surfaces"]
        E3["3. Staged Native CLI<br/>launch_plan.stage_run"]
        E4["4. Cloud Composer 3<br/>--emit-airflow DAG"]
        E5["5. Direct Cluster Embed<br/>Spark / Ray Runners"]
    end

    CFG --> LOCAL
    LOCAL -.->|"Same RunConfig"| CLOUD
```

1. **Python SDK (`Forecaster`):** High-level facade for notebooks and services (`dry_run()`, `feasibility()`, `run()`, `run_live()`, `review_run()`).
2. **Command-line interface (`scale_forecasting.main`):** Direct terminal and CI execution (`python -m scale_forecasting.main --config configs/ensemble_demo.json`).
3. **Staged native commands (`launch_plan.stage_run`):** Stages `src/` and config to Cloud Storage and prints copy-pasteable `gcloud`, `kubectl`, `bq`, and `ray` commands.
4. **Cloud Composer 3 DAG generation (`--emit-airflow`):** Compiles a `RunConfig` into a self-contained Apache Airflow DAG with parallel per-family tasks.
5. **Direct cluster embedding:** Embed `make_group_runner` (PySpark `applyInPandas`) or `make_chunk_runner` (Ray) inside an existing pipeline.

**AI coding agents, BigQuery Studio & MCP clients:** Every execution and review surface above is also exposed through the built-in Model Context Protocol (MCP) server (`python -m scale_forecasting.mcp`, 14 tools including `ask_forecast_registry`, `compute_time_series_similarity`, and `optimize_inventory_clearance`), the stateful BigQuery Conversational Analytics `DataAgent` (`Forecaster.ensure_bq_agent()`, `Registry.ask()`), the portable [`SKILL.md`](https://github.com/statmike/scale-forecasting/blob/main/skills/scale-forecasting/SKILL.md), and the [`RunConfig` JSON Schema](./schemas/run_config.schema.json). See [AI Agents, Portable Skills & Built-in MCP Server](./agent_and_mcp_guide.md).

Details: [Using the SDK](./using_the_sdk.md) and [Running and reviewing](./running_and_reviewing.md).

---

## Per-family DAG and automated resource sizing

When a run starts, `dag.plan_dag` compiles active models into a Directed Acyclic Graph (DAG) with up to five independent family jobs (`statistical`, `ml`, `deep_learning`, `automl`, `native`) and launches them in parallel. Fast CPU families finish and release their machines immediately without waiting for multi-epoch GPU trainers. Once base families complete (or continuously in `microbatch` mode), the downstream `ensemble` node blends their predictions.

Before each family launches, the resource planner ([`scale_forecasting.resources`](./api/resources.md)) pairs empirical per-cell memory and wall-clock profiles (`ComputeProfile`) with your target wall-clock budget to size executors, worker pools, threads, and fractional GPU shares automatically. It stamps the sizing decision (`$.sizing.<family>`) onto the run header so you can inspect it in `v_run_summary`. Run `--dry-run` for an offline fan-out plan, `--feasibility` for live panel-length and fold-coverage checks, or `--quota` to verify regional vCPU and GPU quota ahead of submission.

Deep dives: [Compute runtimes reference](./runtimes_reference.md) and [Quota and scale guide](./quota_and_scale.md).

---

## Models, explainability, reconciliation, and ensembles

### 37 models across 5 families

Every model inherits from [`BaseModel`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/models/base_model.py), lives in its own module under [`src/scale_forecasting/models/`](https://github.com/statmike/scale-forecasting/tree/main/src/scale_forecasting/models), and imports its upstream library lazily inside `fit()`. The table below summarizes the five families, training modes, and supported runtimes:

| Family | Count | Representative models | Training modes | Runtimes |
| :--- | :---: | :--- | :--- | :--- |
| `statistical` | **18** | `theta`, `auto_theta`, `holtwinters`, `autoets`, `auto_arima`, `sarimax`, `tbats`, `auto_ces`, `stl_bagging`, `ucm`, `kalman`, `prophet`, `croston`, `fft`, `naive_*` | `local` | `spark`, `ray`, `vertex`, `gce`, `gke` |
| `ml` | **5** | `lightgbm`, `xgboost`, `catboost`, `random_forest`, `regression_lags` (`ridge_lags` alias) | `local`, `@global`, `@similarity_global`, `@monotone` | `spark`, `ray`, `vertex`, `gce`, `gke` |
| `deep_learning` | **8** | `tide`, `tft`, `tsmixer`, `patchtst`, `neuralprophet`, `chronos_bolt`, `chronos2`, `timesfm_torch` | `local`, `global`, `@similarity_global`, `hybrid` | `spark`, `ray`, `vertex`, `gce`, `gke` |
| `automl` | **4** | `vertex_l2l`, `vertex_tide`, `vertex_tft`, `vertex_seq2seq` | `global` | `vertex_automl` |
| `native` | **2** | `arima_plus`, `timesfm` / `bq_timesfm` (`AI.FORECAST`) | `local` (SQL / zero-shot) | `bigquery` |

### Platform capability tree

- **Feature Engineering, Causal Guardrails, Compositional Simplex, Similarity & Cold-Start Transfer** — [Features, covariates & simplex](./features_and_covariates.md) · [Similarity API](./api/similarity.md)
  - **3-tier covariates, `@monotone` sign guardrails & `holiday_window`:** Combines future (`price`, `promo`), past-only, and static covariates with country holidays, pre/post-holiday ramps (`pre_holiday_days`, `post_holiday_days`), Fourier harmonics, level shifts, and downward price (`-1`) / upward promo (`+1`) monotonicity constraints.
  - **7-lens multi-modal similarity (`similarity.py`) & merchandising intelligence:** Builds symmetric Positive Semi-Definite (PSD) similarity matrices across `"hybrid"`, `"physics_attractor"`, `"spectral_phase"`, `"elastic_dtw"`, `"minirocket"`, `"structural_signature"`, and `"foundation_latent"` lenses with multi-modal metadata (`text_cols`, `attribute_cols`, `hierarchy_cols`). Powers Kuramoto phase/lead-lag discovery ($\tau_{i \to j}^*$), cluster pooling (`<model>@similarity_global`), Stock Keeping Unit (SKU) substitution (`recommend_substitutes_df`), and trend breakouts (`detect_emerging_trends_df`).
  - **Compositional simplex (`@transform_ilr`, `@transform_clr`) & New Product Introduction (NPI) cold-start (`@similarity_cold_start`):** Forecasts brand or channel shares in Aitchison log-ratio space (`simplex_sum`), and synthesizes Day-0 through Day-14 NPI series (`n < min_obs`) via semantic-to-kinematic launch-prefix handoff (`cold_start_matching`) or Bass/Weibull lifecycle diffusion (`cold_start_transfer_df`).
- **3-Mode Hierarchical Reconciliation (`THieF`, Cross-Temporal & `similarity_hierarchy`)** — [Hierarchical & cross-temporal forecasting](./hierarchical_forecasting.md)
  - **Mode 1 — Spatial & latent similarity hierarchies:** Reconciles explicit trees (`hierarchy.levels`) or auto-discovered `similarity_cluster_id` groups on flat panels (`hierarchy.similarity_hierarchy: true`) across all 8 Hyndman FPP3 methods (`mint_nonneg`, `mint_shrink`, `wls_var`, `wls_struct`, `ols`, `bottom_up`, `top_down`, `middle_out`).
  - **Mode 2 — Temporal hierarchies (`THieF`):** Opt-in `hierarchy.reconcile_temporal: true` reconciles flat panels across calendar frequencies (`Daily <-> Weekly <-> Monthly <-> Annual`) on both forward horizons and backtest folds.
  - **Mode 3 — Simultaneous cross-temporal (`cross_temporal_mint`) & coherent paths:** Enforces spatial and temporal coherence simultaneously (`0.000000` discrepancy) with out-of-fold (OOF)-learned `spatial_temporal_weight="auto"` and joint coherent Monte Carlo paths (`sample_coherent_paths`).
- **Smart Ensembling, Explainability & Modular Plugins** — [Models and ensembles reference](./models_reference.md) · [Adding a model](./adding_a_model.md)
  - **8 ensemble strategies & zero-refit re-ensembling:** Blends models with heuristic/winner rules (`mean`, `median`, `inverse_error`, `champion`, `horizon_specialist`) and digital-twin OOF loss smoothing (`ensemble.similarity_smoothing`), or trains OOF stackers (`nnls`, `ridge`, `xgb`) with `top_k` and `parsimony_margin` pruning. Completed runs can be re-blended without refitting (`forecaster.reensemble()`, `forecaster.ensemble_runs()`).
  - **Two-tier explainability:** Captures global driver importance in `forecast_metadata.fit_diagnostics["feature_attributions"]` (Tier 1) and per-step signed attributions in `forecast_predictions.explanations` (Tier 2) across `ml`, `automl`, and `arima_plus` (`ML.EXPLAIN_FORECAST`), plus structural decomposition (`forecaster.explain_forecast()`).
  - **Modular installation & 1-file plugins:** `pip install scale-forecasting` installs the pure offline layer (15 models, all 21 metrics, playground, `--dry-run`); optional extras (`[gcp]`, `[spark]`, `[ray]`, `[notebook]`, `[models]`, `[all]`) add cloud clients and third-party libraries.
- **Glass-Box Auto-Forecaster, Multi-Branch `autofocus` & Opt-In `Forecaster.evolve`** — [Auto-forecaster & `autofocus`](./auto_forecaster.md) · [AlphaEvolve Runtime Harness](./alphaevolve_runner.md)
  - **4 exposure tiers & 7-Question Practitioner Assessment:** Compiles transparent `ConfigBlueprint` configs (`Forecaster.build_config()` / `--init-config`) or runs multi-branch `autofocus=True` tournaments (`Forecaster.auto()`) across `first_light`, `wide_field`, `deep_sky`, and `deep_field`, evolved offline with **AlphaEvolve on Gemini Enterprise** across 20 synthetic Data-Generating Processes (DGPs) and 9 public open-data benchmarks.
  - **Runtime `# EVOLVE-BLOCK` evolution (`Forecaster.evolve`):** Evolves custom `"features"`, `"ensemble"`, `"model"`, `"policy"`, or `"similarity_kernel"` logic via Gemini Enterprise AlphaEvolve (`backend="alphaevolve"`) or Vertex AI Gemini (`backend="vertex_gemini"`) under an Abstract Syntax Tree (AST) sandbox, `+1e6` lookahead probe, and 3-Gate Anti-Overfitting Ratchet.
- **Forecaster Decision Workbench, Online ACI, Copula Risk, Portfolio Inventory & Prescriptive Optimization** — [Forecaster workbench](./forecaster_workbench.md)
  - **Double/Debiased ML promo & price decomposition:** Uses Robinson/Chernozhukov partialing-out (`promo_elasticity_df`) to isolate `baseline_yhat`, `incremental_promo_lift`, `pull_forward_dip`, similarity-prior `cannibalization_effect`, and `net_causal_elasticity`.
  - **Online Adaptive Conformal Inference (ACI) & Joint Copula Tail Risk:** Supports non-exchangeable online coverage updates (`aci.py`, `output.calibration_method = "aci" | "aci_normalized"`) and similarity-regularized Gaussian/Student-$t$ copula trajectory fans (`copula.py`, `sample_trajectories`) with portfolio Value at Risk (VaR) and Conditional Value at Risk (CVaR) (`tail_risk_df`).
  - **What-If scenarios & Mixed-Integer Linear Programming (MILP) commercial solvers:** Propagates price/promo shocks (`simulate_scenarios`), solves monotone clearance markdown ladders (`optimize_clearance_df`), hits supplier rebate tiers or Take-or-Pay commitments (`optimize_contract_volume_df`), rationalizes assortments with demand transference (`optimize_assortment_df`), and optimizes forward price/promo calendars (`optimize_scenario`).
  - **Top-down Goal-Seek Quadratic Programming (QP) & inventory optimizers:** Disaggregates executive targets (`allocate_target`), solves multi-SKU replenishment under working-capital (`max_budget`), warehouse volume (`max_volume`), fill-rate, and Minimum Order Quantity (MOQ) constraints (`optimize_inventory_df`), allocates Aitchison Centered Log-Ratio (CLR) simplex pre-pack bundles (`optimize_prepacks_df`), rebalances store-to-store stock (`optimize_rebalancing_df`), and exports 12-tab HTML reports (`export_report`).

Full catalog: [Models and ensembles reference](./models_reference.md), [Forecaster workbench](./forecaster_workbench.md), and [Runtime dependencies](./runtime_dependencies.md).

---

## 21 evaluation metrics

Every model, reconciled hierarchy node, and ensemble is scored in Python (`metrics.compute_metrics`) across a uniform **21-metric evaluation panel** stored in `forecast_metadata`. The table below splits point accuracy metrics from prediction interval quality metrics:

| Category | Count | Metrics |
| :--- | :---: | :--- |
| **Point forecast accuracy** | **16** | Relative: `wape`, `smape`, `mape`, `maape`, `ope`; scale-dependent: `mae`, `rmse`, `mse`, `rmsle`, `bias`; naive-scaled: `mase`, `mase_seasonal`, `rmsse`, `msse`; fit and dispersion: `r2`, `cv`. |
| **Prediction interval quality** | **5** | Empirical `coverage`, quantile `pinball` loss, Winkler `interval_score`, `interval_width`, and M4 scaled `msis` over the 80% $(q_{0.10}, q_{0.90})$ prediction band. |

Formulas, calibration modes, and custom metrics: [Evaluation metrics reference](./metrics_reference.md) and [Adding a metric](./adding_a_metric.md).

---

## Packaged synthetic data & scale seeding

The deterministic generator ([`scale_forecasting.data_gen`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/data_gen/README.md)) synthesizes five archetypes (`smooth_seasonal`, `intermittent`, `trending`, `promo_spiky`, `noisy`) in either a 5-column univariate mode or a 10-column mode with 3-tier covariates (`region`, `category`, `is_holiday`, `promo_flag`, `price_index`, `temperature`) and a 3-level hierarchy. Because each series is seeded solely by `(master_seed, series_index)`, generating 3 series in memory via `playground.sample_data()` produces the exact same values for those series as seeding 100,000 series across Spark executors into `source_series_native` and `source_series_iceberg`. See [data_gen API](./api/data_gen.md).

---

## BigQuery registry, 11 analytical views, Knowledge Catalog & `DataAgent`

Workers stream Arrow batches through the BigQuery Storage Write API into five self-documenting append-only tables (`run_registry`, `run_jobs`, `forecast_metadata`, `forecast_predictions`, `backtest_oof`). Those tables are exposed automatically through **11 Analytical SQL Views** (`5` core operational + `6` server-side diagnostic & Sales and Operations Planning (S&OP) views):

- `v_model_leaderboard` — per-run model and ensemble ranking across accuracy, fit duration, and error rate.
- `v_model_leaderboard_comparable` — holdout-fold pooled Weighted Absolute Percentage Error (WAPE) and Mean Absolute Error (MAE) (`SUM(|y - yhat|) / SUM(|y|)`) so models are compared on identical series and fold windows.
- `v_backtest_coverage` — achieved fold histogram and backtest status (`full`, `reduced`, `unscored`, `failed`) per model.
- `v_run_summary` — one row per run with scaling knobs, the job-row time ledger (`n_jobs`, `longest_job_seconds`, `jobs_seconds`, `jobs_span_seconds`, `overhead_seconds`, `overhead_fraction`), and sizing/capacity telemetry.
- `v_run_jobs` — deduplicated per-family execution trace with runtime, hardware, platform job ID, wall-clock bracket, and GPU `device_verdict`.
- `v_fva_waterfall` — 6-stage Forecast Value Added (FVA) (`1_naive` -> `6_reconciled`) lift over seasonal naive (`fva_relative_lift_pct`).
- `v_horizon_decay` — per-step `horizon_step` pooled WAPE, MAE, bias, and empirical 80% interval coverage.
- `v_bias_and_exceptions` — planner exception queue with Trigg's `tracking_signal`, Syntetos–Boylan Classification (`sbc_class`), and `is_exception` triage reason.
- `v_anomalies` — historical out-of-fold demand spikes and stockout dips (`|residual_zscore| >= 2.5`).
- `v_feature_attributions` — unnested Tier 1 global (`fit_diagnostics.feature_attributions`) and Tier 2 horizon-local (`explanations`) driver importances.
- `v_executive_sop_summary` — single-row executive S&OP scorecard per run (`champion_model`, `champion_pooled_wape`, `fva_relative_lift_pct`, `total_forecast_units`, `exception_rate`, `n_gpu_waste_jobs`).

Day-2 operations and conversational analytics live in `python -m scale_forecasting.registry.ops`, `python -m scale_forecasting.bq_agent`, and `sf.Registry`. Call `init()` to idempotently create tables, deploy all 11 views, and backfill missing descriptions on pre-existing registries, and use `doctor`, `close-runs`, `retry_run` / `Forecaster.retry()`, `drop-run`, `sweep-orphans`, `reap-clusters`, `snapshot`, and `export` for lifecycle hygiene. Opt into `ensure_bq_agent()` to sync the **Knowledge Catalog** Business Glossary and `DataProfile` scans and register a stateful BigQuery `DataAgent` (`ask()`, `sop_summary_df()`), defaulting to the latest `COMPLETED` run. Schemas and runbooks: [Output schemas](./output_schemas.md), [Operations guide](./operations.md), and [AI Agents & MCP guide](./agent_and_mcp_guide.md).

---

## Persona journeys, notebooks, and deployment

Different roles enter the platform at different layers while sharing the same `RunConfig` contract and BigQuery registry:

```mermaid
flowchart TD
    subgraph DS["Data scientist & forecaster"]
        direction TB
        DS1["Local playground<br/>00_model_playground.ipynb"] --> DS2["Custom plugins<br/>09_custom_models_and_metrics.ipynb"] --> DS3["HPO & ensembles<br/>07_hpo_backtesting_and_ensembles.ipynb"]
    end
    subgraph AR["Cloud & data architect"]
        direction TB
        AR1["Storage format<br/>BigQuery native vs BigLake Iceberg"] --> AR2["Runtime placement<br/>Spark · Ray · Vertex · GCE<br/>GKE · AutoML · BigQuery"] --> AR3["Private networking & IAM<br/>VPC · PSC-I · Service Accounts"]
    end
    subgraph OP["MLOps & platform engineer"]
        direction TB
        OP1["Two-stage Terraform<br/>terraform/README.md"] --> OP2["Scheduled DAGs<br/>Cloud Composer 3 (--emit-airflow)"] --> OP3["Resilience & repair<br/>Regional fallback · probes · retry_run"]
    end
    DS3 & AR3 --> OP1
```

- **13 interactive notebooks across 4 tracks:** Progress from zero-cloud local exploration and glass-box auto-forecasting (`00`, `11`, `09`) to cloud runtimes (`01`–`04`), covariates, hierarchy, Hyperparameter Optimization (HPO), and ensembles (`05`–`07`), and the multi-family master Directed Acyclic Graph (DAG), registry operations, and conversational analytics (`08`, `10`, `12`). Browse the [Notebook tour](./notebooks/README.md) or the guided [Hands-on workshop](./workshop.md).
- **Two-stage Terraform deployment (~15 minutes):** Stage 1 (`terraform/bootstrap`) provisions the remote state bucket. Stage 2 (`terraform/main`) provisions the Virtual Private Cloud (VPC), service accounts, buckets, BigQuery dataset, container image (Cloud Build and Artifact Registry), Colab Enterprise runtime template, and the 100,000-series seed batch on Dataproc Serverless.
- **Estimated deployment and runtime cost:** The one-time image build and 100,000-series seed batch typically cost an estimated **~\$0.25–\$1.00** in Cloud Build, Dataproc Serverless, and BigQuery Storage Write API usage. At rest, buckets, datasets, VPC networks, and service accounts have no compute charge — only standard BigQuery and Cloud Storage rates for stored bytes — and forecast runs bill only while jobs execute.
- **Ongoing cost disclosure:** Cloud Composer 3 (`create_composer = false` by default) and standing Google Kubernetes Engine (GKE) clusters (`create_gke = false` by default) run continuously while provisioned and incur ongoing environment or cluster charges until disabled (deleting a Composer environment also leaves behind its Cloud Storage bucket until removed manually). See [Cost estimates & controls](./cost_estimates.md), [Choosing a runtime](./choosing_a_runtime.md), [Why Google Cloud](./why_google_cloud.md), [FAQ](./faq.md), [Glossary](./glossary.md), and [Deploying on GCP](./deploying_on_gcp.md).
