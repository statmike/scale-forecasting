# scale-forecasting

**Enterprise time-series forecasting on Google Cloud — from 10 series on a laptop to 100,000+ across 7 cloud runtimes, using BigQuery as the single data surface with zero data replication, one JSON configuration, and no idle compute.**

[![PyPI](https://img.shields.io/pypi/v/scale-forecasting?style=for-the-badge&logo=pypi&logoColor=white)](https://pypi.org/project/scale-forecasting/)
[![skills.sh](https://img.shields.io/badge/skills.sh-Agent%20Skill-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://skills.sh/statmike/scale-forecasting)
[![Colab Enterprise](https://img.shields.io/badge/Colab%20Enterprise-Launch%20Playground-4285F4?style=for-the-badge&logo=google-cloud&logoColor=white)](https://console.cloud.google.com/vertex-ai/colab/import/https%3A%2F%2Fraw.githubusercontent.com%2Fstatmike%2Fscale-forecasting%2Fmain%2Fnotebooks%2F00_model_playground.ipynb)
[![Open in Cloud Shell](https://img.shields.io/badge/Cloud%20Shell-Open%20Tutorial-4285F4?style=for-the-badge&logo=google-cloud&logoColor=white)](https://ssh.cloud.google.com/cloudshell/editor?cloudshell_git_repo=https://github.com/statmike/scale-forecasting&cloudshell_tutorial=cloudshell_tutorial.md)
[![Documentation](https://img.shields.io/badge/Docs-Documentation%20Site-0F9D58?style=for-the-badge&logo=materialformkdocs&logoColor=white)](https://statmike.github.io/scale-forecasting/)
[![Getting Started](https://img.shields.io/badge/Start%20Here-Getting%20Started-EA4335?style=for-the-badge&logo=readthedocs&logoColor=white)](https://github.com/statmike/scale-forecasting/blob/main/docs/getting_started.md)
[![AI Agents & MCP](https://img.shields.io/badge/AI%20Agents-Skill%20%26%20MCP%20Server-8E24AA?style=for-the-badge)](https://github.com/statmike/scale-forecasting/blob/main/docs/agent_and_mcp_guide.md)
[![Forecaster Showcase](https://img.shields.io/badge/Showcase-25--Min%20Live%20Demo-FB8C00?style=for-the-badge&logo=google-cloud&logoColor=white)](https://github.com/statmike/scale-forecasting/blob/main/docs/showcase.md)
[![Workshop](https://img.shields.io/badge/Workshop-Hands--On%20Lab-F4B400?style=for-the-badge&logo=google&logoColor=white)](https://github.com/statmike/scale-forecasting/blob/main/docs/workshop.md)
[![Terraform](https://img.shields.io/badge/Terraform-Two--Stage%20Deploy-7B42BC?style=for-the-badge&logo=terraform&logoColor=white)](https://github.com/statmike/scale-forecasting/blob/main/terraform/README.md)
[![License](https://img.shields.io/badge/License-Apache%202.0-4E5D6C?style=for-the-badge)](https://github.com/statmike/scale-forecasting/blob/main/LICENSE)

`37 models` · `5 families` · `21 evaluation metrics` · `7 Google Cloud runtimes` · `11 Analytical SQL Views` · `BigQuery DataAgent` · `validated at 100k series`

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

> **Zoom into every box:** Follow the progressive 9-level color-coded diagram tour — including the 5-persona entry map, 6-pillar Forecaster Workbench, and code/doc/notebook/test traceability tables — in **[Visual System Walkthrough (`docs/visual_architecture.md`)](https://github.com/statmike/scale-forecasting/blob/main/docs/visual_architecture.md)**.

---

## What you just found

Forecasting teams often end up maintaining separate codebases for statistical libraries, gradient-boosted trees, PyTorch models, Vertex AI AutoML, and BigQuery ML. `scale-forecasting` puts all **37 models** under one declarative JSON contract.

You specify *what* to forecast in a single config file: the BigQuery source table, horizon, models, covariates, and evaluation metrics. The platform handles *how*: your data stays in BigQuery with zero replication, while active model families fan out in parallel across whichever of the **7 Google Cloud compute runtimes** you choose (`spark`, `ray`, `vertex`, `gce`, `gke`, `vertex_automl`, `bigquery`). Every model is scored with rolling-origin backtesting and conformal prediction intervals, winners are blended and reconciled across hierarchies, and forecasts stream straight back to BigQuery. When the run finishes, the compute shuts down.

- **Use `scale-forecasting` when** you want to benchmark or operate multiple model families under one schema, one backtest contract, and one BigQuery leaderboard — from 10 series to 100,000+.
- **Use a simpler path when** a single SQL query (`AI.FORECAST` or `ARIMA_PLUS` directly in BigQuery) already answers the question. You can still adopt `scale-forecasting` later to compare that SQL baseline against 35 Python and Vertex AI AutoML models on identical holdout folds.

---

## Three ways to start

### Journey 1 — Try it locally in 5 minutes (no cloud, no credentials)

Install the pure offline package (or clone the repo and run `uv sync`) to fit models, run backtests, and inspect metrics in memory on your machine:

```bash
pip install scale-forecasting
python -m scale_forecasting.playground --list
python -m scale_forecasting.playground --model theta --backtest --horizon 14
```

```python
import scale_forecasting as sf
from scale_forecasting import playground

result = playground.run_one(model="theta", horizon=14, backtest=True)
auto_run = sf.Forecaster.auto(playground.sample_data(n_series=3), tier="first_light", autofocus=True)
plan = sf.Forecaster.from_file("configs/ensemble_demo.json").dry_run()
print(result.metrics["wape"], auto_run.leaderboard_df().iloc[0]["model_type"], plan.run_id)
```

Continue in [`notebooks/00_model_playground.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/00_model_playground.ipynb), [`notebooks/11_auto_forecaster_and_autofocus.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/11_auto_forecaster_and_autofocus.ipynb), [Auto-forecaster & `autofocus` (`docs/auto_forecaster.md`)](https://github.com/statmike/scale-forecasting/blob/main/docs/auto_forecaster.md), or [Getting started (`docs/getting_started.md`)](https://github.com/statmike/scale-forecasting/blob/main/docs/getting_started.md).

### Journey 2 — Deploy to your Google Cloud project in 15 minutes

Provision the BigQuery dataset, Cloud Storage buckets, least-privilege service accounts, Virtual Private Cloud (VPC) networking, container image, Colab Enterprise runtime template, and 100,000-series seed dataset in two Terraform stages:

```bash
cd terraform/bootstrap && terraform init
terraform apply -var="project_id=YOUR_PROJECT_ID" -var="billing_account=YOUR_BILLING_ID"

cd ../main && terraform init
terraform apply -var="project_id=YOUR_PROJECT_ID"
```

> **Estimated cost & ongoing services:** One-time provisioning (Cloud Build image build and Dataproc Serverless 100k seed batch) costs an estimated **~\$0.15–\$0.50**. At rest, datasets, buckets, VPC networking, and service accounts have no compute charge — only standard BigQuery and Cloud Storage rates for stored bytes. Forecast runs bill only while jobs execute. **Always-on disclosure:** Cloud Composer 3 (`create_composer = false` by default) and standing Google Kubernetes Engine (GKE) clusters incur continuous hourly charges while provisioned. See [`docs/deploying_on_gcp.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/deploying_on_gcp.md) and [`terraform/README.md`](https://github.com/statmike/scale-forecasting/blob/main/terraform/README.md).

### Journey 3 — Run 100,000+ series on Google Cloud

Launch any declarative configuration from the CLI, Python SDK, or an emitted Cloud Composer 3 Directed Acyclic Graph (DAG):

```bash
# Run directly from the CLI or stage native gcloud / kubectl / bq / ray commands
python -m scale_forecasting.main --config configs/ensemble_demo.json
python -m scale_forecasting.main --config configs/explode_100k.json --emit-airflow dags/sf_100k.py
```

Review executive Sales and Operations Planning (S&OP) scorecards (`v_executive_sop_summary`), including pooled Weighted Absolute Percentage Error (WAPE) and Forecast Value Added (FVA) lift, or query your BigQuery Registry in plain English with a safe check-and-run readiness probe:

```python
import scale_forecasting as sf

reg = sf.Registry()
sop_df = reg.sop_summary_df(limit=5)  # Pure BigQuery SQL scorecard — always available
if reg.probe_bq_agent().ready:        # Safe check-and-run guard
    chat = reg.chat()                 # Stateful multi-turn DataAgent session
    turn1 = chat("Which model won on the latest completed run and what was its pooled WAPE?")
    turn2 = chat("Show the FVA waterfall stages for that same run.")
```

Full operator loop and 25-minute live walkthrough: [Forecaster showcase (`docs/showcase.md`)](https://github.com/statmike/scale-forecasting/blob/main/docs/showcase.md), [Running and reviewing (`docs/running_and_reviewing.md`)](https://github.com/statmike/scale-forecasting/blob/main/docs/running_and_reviewing.md), and [Platform overview (`docs/overview.md`)](https://github.com/statmike/scale-forecasting/blob/main/docs/overview.md).

---

## AI agents, BigQuery Registry `DataAgent`, portable skills & built-in MCP server

`scale-forecasting` connects out of the box to **BigQuery Studio**, **Google Antigravity (`agy` CLI & IDE)**, **Claude Code**, **Cursor**, **VS Code Copilot**, and **Windsurf**.

- **Governed BigQuery conversational agent:** Register a stateful BigQuery Conversational Analytics `DataAgent` (`Forecaster.ensure_bq_agent()`, `Registry.ask()`, `python -m scale_forecasting.bq_agent`) grounded in **Knowledge Catalog** Business Glossaries (`44` domain terms), DataProfile scans, `32` Golden SQL queries, and `11` self-documenting registry views.
- **Coding-agent skills & Model Context Protocol (MCP) server:** Ships a portable [`SKILL.md`](https://github.com/statmike/scale-forecasting/blob/main/skills/scale-forecasting/SKILL.md) ([`.agents/skills.json`](https://github.com/statmike/scale-forecasting/blob/main/.agents/skills.json)), an Antigravity [`plugin.json`](https://github.com/statmike/scale-forecasting/blob/main/plugin.json) + [`mcp_config.json`](https://github.com/statmike/scale-forecasting/blob/main/mcp_config.json), a built-in MCP server (`python -m scale_forecasting.mcp`, `14` tools including `ask_forecast_registry`, `compute_time_series_similarity`, and `optimize_inventory_clearance`), a Draft 2020-12 [`RunConfig` JSON Schema](https://github.com/statmike/scale-forecasting/blob/main/docs/schemas/run_config.schema.json), and [`llms.txt`](https://github.com/statmike/scale-forecasting/blob/main/docs/llms.txt) / [`llms-full.txt`](https://github.com/statmike/scale-forecasting/blob/main/docs/llms-full.txt) (`make agent-surfaces`).

```bash
# Probe local & BigQuery DataAgent readiness, or provision & chat with your stateful Registry DataAgent:
python -m scale_forecasting.agent_surfaces --probe-env
python -m scale_forecasting.bq_agent --dataset scale_forecasting --probe
python -m scale_forecasting.bq_agent --dataset scale_forecasting --ensure-agent --ask "Which model won on the latest run?"

# Install the portable Agent Skill via skills.sh, launch Antigravity CLI, or register MCP:
npx skills add statmike/scale-forecasting
agy
claude mcp add scale-forecasting -- python3 -m scale_forecasting.mcp
```

Full setup and architectural guide: **[AI Agents, Portable Skills & Built-in MCP Server (`docs/agent_and_mcp_guide.md`)](https://github.com/statmike/scale-forecasting/blob/main/docs/agent_and_mcp_guide.md)**.

---

## One configuration, every engine

Every run starts with a validated [`RunConfig`](https://github.com/statmike/scale-forecasting/blob/main/docs/configuration_reference.md) file (such as [`configs/ensemble_demo.json`](https://github.com/statmike/scale-forecasting/blob/main/configs/ensemble_demo.json)). To move a model family between Dataproc Serverless, Ray, Vertex AI CustomJob, Compute Engine (GCE), or Google Kubernetes Engine (GKE), change one field — `compute.families.<family>.runtime` — and keep everything else untouched:

```json
{
  "run_name": "hybrid_stacked_ensemble",
  "data": {"source_table": "source_series_iceberg", "series_limit": 100, "horizon": 14},
  "models": ["theta", "holtwinters", "xgboost", "arima_plus"],
  "compute": {
    "families": {
      "statistical": {"runtime": "spark"},
      "ml": {"runtime": "spark"}
    }
  },
  "backtest": {"enabled": true, "scheme": "expanding", "n_folds": 3, "decision_metric": "wape"},
  "ensemble": {"enabled": true, "strategies": ["mean", "inverse_error", "nnls", "xgb"]}
}
```

---

## Write a `RunConfig` by hand — or let the Glass-Box Auto-Forecaster compile & refine it

You can always author a [`RunConfig`](https://github.com/statmike/scale-forecasting/blob/main/docs/configuration_reference.md) JSON file directly. When starting on a new dataset, **`Forecaster.build_config()`** and **`Forecaster.auto()`** profile your series (`Forecaster.profile_data()`), compile a standard `RunConfig` across **4 exposure tiers** (`first_light`, `wide_field`, `deep_sky`, `deep_field`), refine it with multi-branch **`autofocus`**, and answer the 7 core questions every forecaster asks (`f.practitioner_assessment_df()`).

The table below contrasts manual tuning and black-box AutoML against the glass-box auto-forecaster:

| What Forecasters Care About | Manual Trial-and-Error | Typical Black-Box AutoML | `scale-forecasting` Glass-Box Auto-Forecaster & `autofocus` |
| :--- | :--- | :--- | :--- |
| **Transparency & ownership** | Full control, but days of hand-tuning configs across families. | Hides why models, features, or folds were chosen. | **100% glass-box:** Prints a plain-English rationale table (`bp.explain()`) and saves a standard `RunConfig` JSON you own (`--init-config`). |
| **User constraints (`[PINNED]`)** | You wire every constraint and fallback manually. | Take-it-or-leave-it automation; hard to lock metrics or families. | **Pin any dial:** Lock `allowed_families`, `models`, `decision_metric`, `n_folds`, `hpo`, `ensemble`, or `max_minutes`; `autofocus` optimizes strictly around your pins. |
| **Scale awareness (`n_series`)** | You size VMs, GPUs, and pools by hand for 10 vs. 100k series. | Assumes a single Python machine or one fixed cluster. | **Co-designs models + 7 runtimes:** Adapts portfolios from `micro` (`<15` series) to `hyperscale` (`25,000+` series) across local and cloud engines. |
| **Iterative learning & reuse** | Each tweak refits every model from scratch. | Runs one fixed pipeline or brute-forces everything upfront. | **Multi-branch `autofocus` + cell borrowing:** Tests isolated transforms, feature pruning, `@monotone` guardrails, cold-start transfer, and reconciliation while borrowing Pass 1 models under a non-degrading **Champion Ratchet**. |
| **"Earn your complexity" proof** | Easy to overfit noisy features without checking simple baselines. | Often crowns heavy models without proving lift over naive rules. | **4-anchor Baseline Ladder & 7-Question Assessment:** Benchmarks against seasonal naive, `theta`, and foundation baselines (`f.baseline_value_df()`). If a simple model wins, it becomes champion. |
| **How the policy was built** | Individual intuition and ad-hoc rules of thumb. | Fixed vendor heuristics or slow runtime LLM calls. | **Evolved offline with AlphaEvolve on Gemini Enterprise (`26.08 -> 74.82` fitness across 20 synthetic Data-Generating Processes (DGPs) + 9 public benchmarks)** into deterministic pure Python (**zero LLM calls at runtime**), plus opt-in `Forecaster.evolve()` across 5 targets under a 3-Gate Anti-Overfitting Ratchet. |

Full guide and interactive notebook: **[Glass-Box Auto-Forecaster & `autofocus` (`docs/auto_forecaster.md`)](https://github.com/statmike/scale-forecasting/blob/main/docs/auto_forecaster.md)**, **[AlphaEvolve Runtime Harness (`docs/alphaevolve_runner.md`)](https://github.com/statmike/scale-forecasting/blob/main/docs/alphaevolve_runner.md)**, and **[`notebooks/11_auto_forecaster_and_autofocus.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/11_auto_forecaster_and_autofocus.ipynb)**.

---

## Why Google Cloud for forecasting at any scale

Six design principles keep data in one place, eliminate idle cluster bills, and let managed Google AI models race open-source libraries on the exact same folds:

| Pillar | What it means for you | Proof in this repository |
| :--- | :--- | :--- |
| **Data stays in BigQuery** | Workers read source tables via the BigQuery Storage Read API with contiguous per-worker `[start_id, end_id]` pushdown and stream results back via the Storage Write API. | [`docs/reading_source_data.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/reading_source_data.md) · [`docs/writing_results.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/writing_results.md) |
| **Compute only while it runs** | Active model families launch in parallel (`dag.py`); fast CPU families tear down immediately while GPU families finish; single-VM Compute Engine (GCE) enforces triple-redundant self-deletion. | [`docs/runtimes_reference.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/runtimes_reference.md) · [`docs/architecture.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/architecture.md) |
| **Seven runtimes, one contract** | Run `spark`, `ray`, `vertex`, `gce`, `gke`, `vertex_automl`, and `bigquery` concurrently under one `run_id` across CPU and NVIDIA `T4`, `L4`, `A100`, and `A100_80GB` GPUs. | [`docs/runtimes_reference.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/runtimes_reference.md) · [`docs/validation.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/validation.md) |
| **Managed and open models on one leaderboard** | Benchmark BigQuery ML (`ARIMA_PLUS`, `AI.FORECAST` / `timesfm` / `bq_timesfm`) and Vertex AI AutoML alongside 31 open-source statistical, tree, deep learning, and foundation models (`chronos_bolt`, `chronos2`, `timesfm_torch`) on identical folds. | [`docs/models_reference.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/models_reference.md) · [`docs/output_schemas.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/output_schemas.md) |
| **Governed by construction** | Content-addressed `run_id`, snapshot-pinned reads, 5 self-documenting registry tables, 11 analytical SQL views, Knowledge Catalog Business Glossary & stateful BigQuery `DataAgent`, surgical cell repair (`retry_run`), and 42 live-validated smoke configs. | [`docs/output_schemas.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/output_schemas.md) · [`docs/operations.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/operations.md) · [`docs/validation.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/validation.md) |
| **Modular install & 1-file extensibility** | `pip install scale-forecasting` has zero Google Cloud dependencies; `[gcp]`, `[spark]`, `[ray]`, `[models]`, and `[all]` are opt-in extras; new models ship in 1 file with no image rebuild. | [`docs/runtime_dependencies.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/runtime_dependencies.md) · [`docs/adding_a_model.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/adding_a_model.md) |

---

## What's inside

The platform groups its **37 built-in models** into five families so each family can target the hardware and runtime that fits it best:

| Family | Models (`37` total) | Runtimes | Highlights |
| :--- | :--- | :--- | :--- |
| **`statistical`** (`18`) | `theta`, `auto_theta`, `holtwinters`, `autoets`, `auto_arima`, `sarimax`, `tbats`, `auto_ces`, `stl_bagging`, `ucm`, `kalman`, `prophet`, `croston`, `fft`, `naive_mean`, `naive_seasonal`, `naive_drift`, `naive_moving_average` | `spark`, `ray`, `vertex`, `gce`, `gke` | Fast local baselines, state-space, intermittent demand, and harmonic decomposition. |
| **`ml`** (`5`) | `lightgbm`, `xgboost`, `catboost`, `random_forest`, `regression_lags` (`ridge_lags` alias) | `spark`, `ray`, `vertex`, `gce`, `gke` | Lag/calendar/exogenous features, `@monotone` sign guardrails, `@similarity_global` cluster pooling, and Tier 1 & Tier 2 TreeSHAP / linear attributions. |
| **`deep_learning`** (`8`) | `tide`, `tft`, `tsmixer`, `patchtst`, `neuralprophet`, `chronos_bolt`, `chronos2`, `timesfm_torch` | `spark`, `ray`, `vertex`, `gce`, `gke` | Trained PyTorch (`[models-dl]`) and open-weight zero-shot foundation (`[models-foundation]`) models across `local`, `global`, `@similarity_global`, and `hybrid` modes on CPU or GPU. |
| **`automl`** (`4`) | `vertex_l2l`, `vertex_tide`, `vertex_tft`, `vertex_seq2seq` | `vertex_automl` | Managed Vertex AI Tabular Workflows & AutoML training jobs with Stage-1 Hyperparameter Optimization (HPO) reuse and baseline attributions. |
| **`native`** (`2`) | `arima_plus` (`ARIMA_PLUS` / `ARIMA_PLUS_XREG`), `timesfm` / `bq_timesfm` (`AI.FORECAST`) | `bigquery` | Pure BigQuery SQL execution with future covariates (`ARIMA_PLUS_XREG`), `ML.EXPLAIN_FORECAST` attributions, and zero cluster provisioning. |

Beyond the 37 models, six capability layers cover the full forecasting lifecycle from feature hygiene to commercial decisions:

- **Features, Causal Guardrails, Simplex, Similarity & Cold-Start Transfer** — [`docs/features_and_covariates.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/features_and_covariates.md)
  - **3-tier covariates, `@monotone` guardrails & weather splines:** Supports future (`price`, `promo`), past-only, and static covariates, holidays with pre/post ramps (`holiday_window`), Fourier harmonics, heating/cooling degree-days (`degree_day_cols`), and downward price (`-1`) / upward promo (`+1`) monotonicity constraints.
  - **7-lens time-series similarity (`similarity.py`) & merchandising intelligence:** Builds Positive Semi-Definite (PSD) similarity matrices across `"hybrid"`, `"physics_attractor"`, `"spectral_phase"`, `"elastic_dtw"`, `"minirocket"`, `"structural_signature"`, and `"foundation_latent"` lenses with multi-modal metadata. Powers cluster-aware pooling (`@similarity_global`), inventory-aware Stock Keeping Unit (SKU) substitution (`recommend_substitutes_df`), and breakout trend detection (`detect_emerging_trends_df`).
  - **Compositional simplex, supersession & New Product Introduction (NPI) cold-start:** Forecasts market shares in Aitchison log-ratio space (`@transform_ilr`, `@transform_clr`), splices predecessor histories (`supersession_map`), and transfers Day-0 through Day-14 NPI demand via similarity handoff (`@similarity_cold_start`), Bass/Weibull diffusion, or Arps hyperbolic decline curves (`@arps_decline`).
- **Backtesting, 21 Metrics, Online Adaptive Conformal Inference (ACI) & Copula Tail Risk** — [`docs/metrics_reference.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/metrics_reference.md)
  - **Walk-forward cross-validation & Optuna Hyperparameter Optimization (HPO):** Expanding, sliding, and frozen-origin backtests with `fleetwide` or `per_series` Bayesian tuning.
  - **21 evaluation metrics:** 16 point metrics (`wape`, `smape`, `mape`, `maape`, `ope`, `mae`, `rmse`, `mse`, `rmsle`, `bias`, `mase`, `mase_seasonal`, `rmsse`, `msse`, `r2`, `cv`) and 5 interval metrics (`coverage`, `pinball`, `interval_score`, `interval_width`, `msis`).
  - **Conformal intervals, Adaptive Conformal Inference (ACI) & copula risk:** Out-of-fold (OOF) split conformal and online ACI calibration (`aci_normalized`), Gaussian/Student-$t$ copula trajectories with portfolio Value at Risk (VaR) and Conditional Value at Risk (CVaR) (`tail_risk_df`), monotone quantiles, physical bounds, and Newsvendor cost targets.
- **3-Mode Hierarchical Reconciliation** — [`docs/hierarchical_forecasting.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/hierarchical_forecasting.md)
  - **Spatial, temporal (`THieF`) & simultaneous cross-temporal coherence:** Reconciles explicit trees or auto-discovered similarity clusters (`similarity_hierarchy`) across all 8 Hyndman FPP3 spatial methods (`mint_nonneg`, `mint_shrink`, `wls_var`, `wls_struct`, `ols`, `bottom_up`, `top_down`, `middle_out`), Temporal Hierarchies (`THieF`, `Daily <-> Weekly <-> Monthly <-> Annual`), and simultaneous `cross_temporal_mint` (`0.000000` discrepancy) with coherent Monte Carlo paths (`sample_coherent_paths`).
- **Smart Ensembling, Explainability & Day-2 Operations** — [`docs/models_reference.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/models_reference.md) · [`docs/operations.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/operations.md)
  - **8 ensemble strategies & two-tier explainability:** Blends via rules (`mean`, `median`, `inverse_error`, `champion`, `horizon_specialist`) with similarity OOF smoothing or learned stackers (`nnls`, `ridge`, `xgb`), alongside global and per-step feature attributions (`attributions_df`, `plot_attributions`) and structural decomposition (`explain_forecast`).
  - **Zero-refit re-ensembling, cell borrowing & surgical repair:** Re-blends completed runs (`reensemble`, `ensemble_runs`), borrows unchanged `(series, model)` cells across runs, and repairs failed cells (`retry_run`).
- **Forecaster Decision Workbench & Prescriptive Solvers** — [`docs/forecaster_workbench.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/forecaster_workbench.md)
  - **Causal promo decomposition & What-If scenarios:** Uses Double/Debiased ML (`promo_elasticity_df`) to separate baseline demand, promo lift, ad-stock carryover, pull-forward dips, substitute cannibalization, and complementary halo lift, feeding a 5-stage scenario simulator (`simulate_scenarios`).
  - **7 LP/MILP/QP commercial solvers & inventory policies:** Solves top-down Goal-Seek Quadratic Programming (QP) (`allocate_target`), multi-SKU portfolio inventory with budget, volume, and Minimum Order Quantity (MOQ) constraints (`optimize_inventory_df`), lifecycle markdown Mixed-Integer Linear Programming (MILP) (`optimize_clearance_df`), vendor contract volume (`optimize_contract_volume_df`), assortment delisting (`optimize_assortment_df`), simplex pre-packs (`optimize_prepacks_df`), lateral store rebalancing (`optimize_rebalancing_df`), and price/promo calendars (`optimize_scenario`), plus $(s, S)$ / $(R, S)$ policies, Forecast Value Added (FVA) audits, Syntetos–Boylan Classification (SBC) routing, and interactive HTML reports (`python -m scale_forecasting.report`).
- **Self-Documenting BigQuery Registry, 11 Analytical SQL Views & `DataAgent`** — [`docs/output_schemas.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/output_schemas.md) · [`docs/agent_and_mcp_guide.md`](https://github.com/statmike/scale-forecasting/blob/main/docs/agent_and_mcp_guide.md)
  - **Always-on registry governance:** All 5 registry tables and 11 analytical SQL views (including `v_executive_sop_summary`, `v_fva_waterfall`, `v_horizon_decay`, `v_bias_and_exceptions`, `v_anomalies`, and `v_feature_attributions`) ship with inline table and column descriptions (`reg.init()`).
  - **Knowledge Catalog & multi-turn Q&A:** Syncs a **44-term Knowledge Catalog Business Glossary** and optional `DataProfile` scans (`reg.ensure_bq_agent()`), enabling stateful natural-language queries in BigQuery Studio, Python (`reg.ask()`, `f.ask()`), CLI (`scale_forecasting.bq_agent`), and MCP (`ask_forecast_registry`).

---

## Learn by doing (13 notebooks across 4 parts)

All notebooks in [`notebooks/`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/README.md) include committed outputs and one-click **Colab Enterprise** launch links:

- **Part 1 — Local sandbox, auto-forecaster & plugins (no cloud setup):** [`00_model_playground.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/00_model_playground.ipynb) · [`11_auto_forecaster_and_autofocus.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/11_auto_forecaster_and_autofocus.ipynb) · [`09_custom_models_and_metrics.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/09_custom_models_and_metrics.ipynb)
- **Part 2 — Cloud runtimes:** [`01_bigquery_native_sql.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/01_bigquery_native_sql.ipynb) · [`02_vertex_and_gce_vms.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/02_vertex_and_gce_vms.ipynb) · [`03_spark_serverless_and_connect.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/03_spark_serverless_and_connect.ipynb) · [`04_ray_on_vertex_gpu.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/04_ray_on_vertex_gpu.ipynb)
- **Part 3 — Covariates, hierarchy, Hyperparameter Optimization (HPO) & ensembles:** [`05_covariates_and_global_models.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/05_covariates_and_global_models.ipynb) · [`06_hierarchical_reconciliation.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/06_hierarchical_reconciliation.ipynb) · [`07_hpo_backtesting_and_ensembles.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/07_hpo_backtesting_and_ensembles.ipynb)
- **Part 4 — Master multi-engine Directed Acyclic Graph (DAG), operations & conversational analytics:** [`08_multi_engine_master_workflow.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/08_multi_engine_master_workflow.ipynb) · [`10_registry_operations_and_scale.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/10_registry_operations_and_scale.ipynb) · [`12_conversational_analytics_and_knowledge_catalog.ipynb`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/12_conversational_analytics_and_knowledge_catalog.ipynb)
- **Team lab:** [Hands-on workshop guide (`docs/workshop.md`)](https://github.com/statmike/scale-forecasting/blob/main/docs/workshop.md)

---

## Where next

- **Start here:** [Getting started](https://github.com/statmike/scale-forecasting/blob/main/docs/getting_started.md) · [Platform overview](https://github.com/statmike/scale-forecasting/blob/main/docs/overview.md) · [Visual system walkthrough](https://github.com/statmike/scale-forecasting/blob/main/docs/visual_architecture.md) · [Auto-forecaster & `autofocus`](https://github.com/statmike/scale-forecasting/blob/main/docs/auto_forecaster.md) · [AlphaEvolve runtime harness](https://github.com/statmike/scale-forecasting/blob/main/docs/alphaevolve_runner.md) · [Forecaster workbench](https://github.com/statmike/scale-forecasting/blob/main/docs/forecaster_workbench.md) · [AI agents, skills & MCP](https://github.com/statmike/scale-forecasting/blob/main/docs/agent_and_mcp_guide.md) · [Choosing a runtime](https://github.com/statmike/scale-forecasting/blob/main/docs/choosing_a_runtime.md) · [Cost estimates & controls](https://github.com/statmike/scale-forecasting/blob/main/docs/cost_estimates.md) · [Why Google Cloud](https://github.com/statmike/scale-forecasting/blob/main/docs/why_google_cloud.md) · [FAQ](https://github.com/statmike/scale-forecasting/blob/main/docs/faq.md) · [Glossary](https://github.com/statmike/scale-forecasting/blob/main/docs/glossary.md) · [Documentation map](https://github.com/statmike/scale-forecasting/blob/main/docs/README.md)
- **Reference:** [Compute runtimes](https://github.com/statmike/scale-forecasting/blob/main/docs/runtimes_reference.md) · [Configuration](https://github.com/statmike/scale-forecasting/blob/main/docs/configuration_reference.md) · [Models & ensembles](https://github.com/statmike/scale-forecasting/blob/main/docs/models_reference.md) · [Hierarchical & cross-temporal forecasting](https://github.com/statmike/scale-forecasting/blob/main/docs/hierarchical_forecasting.md) · [Features, covariates & simplex](https://github.com/statmike/scale-forecasting/blob/main/docs/features_and_covariates.md) · [Evaluation metrics](https://github.com/statmike/scale-forecasting/blob/main/docs/metrics_reference.md) · [Output schemas & views](https://github.com/statmike/scale-forecasting/blob/main/docs/output_schemas.md)
- **Operate & extend:** [Python SDK (`Forecaster`)](https://github.com/statmike/scale-forecasting/blob/main/docs/using_the_sdk.md) · [Running & reviewing](https://github.com/statmike/scale-forecasting/blob/main/docs/running_and_reviewing.md) · [Operations & repair](https://github.com/statmike/scale-forecasting/blob/main/docs/operations.md) · [Quota & 100k scale](https://github.com/statmike/scale-forecasting/blob/main/docs/quota_and_scale.md) · [System validation ledger](https://github.com/statmike/scale-forecasting/blob/main/docs/validation.md) · [API reference](https://statmike.github.io/scale-forecasting/api/)

---

## License

Apache-2.0 — see [`LICENSE`](https://github.com/statmike/scale-forecasting/blob/main/LICENSE).

This is not an officially supported Google product. It is built on Google products and is neither
endorsed nor supported by Google.
