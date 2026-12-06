# Documentation

The one-screen map to `scale-forecasting`. Find your task below and follow the pointer. These guides,
the notebook tour, and the full **API reference** are also published as a searchable site — built from
this repo on every push to `main`: **https://statmike.github.io/scale-forecasting/**.

```mermaid
flowchart TD
    Start["1. Start here<br/>Overview & Getting Started"] --> Deploy["2. Deploy<br/>Terraform & GCP Setup"]
    Deploy --> Operate["3. Operate<br/>Submit, Monitor, Review"]
    Operate --> Demo["4. Demo & SDK<br/>Workshop, Notebooks & Forecaster"]
    Demo --> Ref["5. Reference<br/>Architecture, Config, Backtest, Quota"]
    Ref --> Val["6. System Validation<br/>Live GCP Ledger & Smokes"]
```

## Start here
Understand what the platform does, fit your first forecast locally in 5 minutes, choose a runtime, and review cost controls before launching your first cloud run.
- [overview.md](./overview.md) — **Platform overview**: conceptual tour of the 7 Google Cloud runtimes, 37 models, 21 evaluation metrics, per-family DAG, and 11 analytical SQL views.
- [visual_architecture.md](./visual_architecture.md) — **Visual system walkthrough**: progressive 9-level color-coded diagram tour + 5-persona entry map (from two-stage Terraform & zero-rebuild `src.zip` delivery through `RunConfig` compilation, 5 execution paths, 7 runtimes, worker primitives, `flowchart TD` registry + Knowledge Catalog, the 6-pillar Forecaster Workbench & 7 LP/MILP solvers, and AI agent / MCP surfaces) auto-synced with live code reflection.
- [getting_started.md](./getting_started.md) — **Getting started**: install the offline layer or `[gcp]` extra, run the local playground, validate a `RunConfig` with `dry_run()`, connect to a Google Cloud deployment, and read the leaderboard.
- [agent_and_mcp_guide.md](./agent_and_mcp_guide.md) — **AI agents, portable skills & built-in MCP server**: connect Google Antigravity (`agy` CLI & IDE), Claude Code, Cursor, VS Code Copilot, and Windsurf via `python -m scale_forecasting.mcp`, `SKILL.md`, JSON Schema autocomplete, and `llms.txt`.
- [choosing_a_runtime.md](./choosing_a_runtime.md) — **Choosing a runtime**: decision flowchart, 7-runtime fit matrix, structural advantages, and multi-runtime per-family routing example.
- [cost_estimates.md](./cost_estimates.md) — **Cost estimates & controls**: service-by-service billing drivers, always-on disclosures (Composer 3 & GKE), order-of-magnitude run bands, and built-in cost safeguards.
- [why_google_cloud.md](./why_google_cloud.md) — **Why Google Cloud for forecasting at any scale**: the six architectural pillars and how each Google Cloud service is used.
- [faq.md](./faq.md) — **Frequently asked questions**: install extras, Python 3.11 parity, GPU selection, `run_id` hashing, per-cell repair, and cost teardown.
- [glossary.md](./glossary.md) — **Glossary**: definitions of core forecasting, orchestration, and Google Cloud terms.

## Deploy
Stand the platform up in a Google Cloud project.
- [deploying_on_gcp.md](./deploying_on_gcp.md) — a reviewer's guide to the Terraform: what gets
  created and why.
- [terraform/README.md](https://github.com/statmike/scale-forecasting/blob/main/terraform/README.md) — the two-stage apply runbook.

## Operate
Run forecasts, review results, and keep a deployment healthy.
- [running_and_reviewing.md](./running_and_reviewing.md) — **the run loop**: submit (Spark / Ray / Vertex / GCE / GKE / Vertex AI AutoML /
  BigQuery), watch it land, review the leaderboard and feature attributions, re-ensemble. Home of the `SF_*` identity setup.
- [operations.md](./operations.md) — rework/reset, disk hygiene, and long-running jobs on a
  persistent VM.

## Demo
Show the system end to end.
- [showcase.md](./showcase.md) — **Forecaster showcase**: end-to-end guided tour (`configs/forecaster_showcase.json`) from a 5-second local baseline to hybrid Spark + BigQuery `TimesFM`, governed BigQuery S&OP views, and multi-turn `DataAgent` Q&A (with pre-recorded cloud outputs included).
- [workshop.md](./workshop.md) — the guided walkthrough and notebook tour.

## Reference
How it works and every knob.
- [architecture.md](./architecture.md) — the module-calling-module call tree; start here to read the
  codebase.
- [configuration_reference.md](./configuration_reference.md) — every config field, type, default,
  constraint.
- [models_reference.md](./models_reference.md) — all 37 built-in models, 8 ensemble strategies, 9 reconciliation methods,
  Two-Tier Explainability (`attributions_df`, `plot_attributions`), upstream package provenance, hyperparameter search spaces, and optional dependency extras.
- [metrics_reference.md](./metrics_reference.md) — all 21 evaluation metrics, mathematical
  definitions, direction/calibration flags, and edge-case rules.
- [backtesting.md](./backtesting.md) — the method: how folds are laid out, why the newest fold fits
  nothing, what happens to short series, and what each of the four schemes actually measures.
- [forecaster_workbench.md](./forecaster_workbench.md) — physical bounds, monotone quantiles, Newsvendor targets, SBC demand regimes, FVA, horizon decay, Trigg bias, inventory policy (`ROP`/`SS`), scenarios, and HTML executive reports.
- [auto_forecaster.md](./auto_forecaster.md) — **Glass-Box Auto-Forecaster & Multi-Branch `autofocus`**: Step 0 7-dimension data profiler, 4 exposure tiers, 2 dials (`tier` & `where`), Foundation/`@global` architecture guide, multi-branch `autofocus` tournament DAG, and 7-Question Practitioner Assessment (`f.assess()`).
- [auto_forecaster_benchmarks.md](./auto_forecaster_benchmarks.md) — **Auto-Forecaster Benchmarks**: complete 4-tier $\times$ `autofocus` ledgers across all 20 synthetic ground-truth recipes (`dgp_01`–`dgp_20`), 8 AlphaEvolve evolution stages, and 9 public open-data benchmarks (`M5`, `Favorita`, `M4`, `Monash`, `ETT` — `36` cells).
- [auto_forecaster_cloud_scale.md](./auto_forecaster_cloud_scale.md) — **Auto-Forecaster Cloud Scale**: 70+ live Google Cloud runs (`10` $\rightarrow$ `100,000` series) across all 7 runtimes (`bigquery`, `spark`, `vertex` `L4` GPU & CPU, `gce`, `gke`, `ray`, `vertex_automl`), plus multi-pass cloud cell borrowing (`reuse_prior_runs=True`).
- [quota_and_scale.md](./quota_and_scale.md) — measured node throughput, vCPU and GPU quota planning,
  and `--quota` preflight.
- [reading_source_data.md](./reading_source_data.md) — how each runtime reads the source panel
  (Storage Read API + Arrow, snapshot pinning, the `read_max_streams` parallelism cap).
- [writing_results.md](./writing_results.md) — the single Storage Write API path for both table
  formats, append-only + dedupe-on-read, and why the framework-native sinks are avoided.
- [output_schemas.md](./output_schemas.md) — the output tables and the analyst views over them.
- [adding_a_model.md](./adding_a_model.md) + [model_template.py](https://github.com/statmike/scale-forecasting/blob/main/docs/model_template.py) — add a model
  in one file.
- [adding_a_metric.md](./adding_a_metric.md) + [metric_template.py](https://github.com/statmike/scale-forecasting/blob/main/docs/metric_template.py) — add a
  metric in one file; its table column and migration are generated.
- [editing_code_without_rebuilding.md](./editing_code_without_rebuilding.md) — why a code edit ships
  on the next run with no image rebuild.
- [version_matrix.md](./version_matrix.md) — the Python/Spark/Ray version of every surface, and why
  the whole system is pinned to Python 3.11.
- [runtime_dependencies.md](./runtime_dependencies.md) — package matrix across the shared container,
  packed venv, and Colab templates.
- [notebook_runtimes.md](./notebook_runtimes.md) — which Python version each notebook needs and how
  it behaves locally and on Colab.

## SDK
Use it from Python.
- [using_the_sdk.md](./using_the_sdk.md) — the `Forecaster` easy path, the `Registry` management
  surface, and how to drive Spark/Ray directly while reusing the same model machinery.

## API Reference
Every public module, class, and function — generated directly from the source docstrings, so it
always matches the code.
- [API reference](https://statmike.github.io/scale-forecasting/api/) — browse the generated docs on
  the site. Start at the [overview](https://statmike.github.io/scale-forecasting/api/) (the three
  doors: the `Forecaster` easy path, the `run` orchestration entrypoint, and the direct cell path).

## System Validation
End-to-end platform verification across Dataproc Serverless, Dataproc GCE clusters, Vertex AI Ray,
Vertex AI CustomJob, GCE Single-VM, GKE, Vertex AI AutoML Tabular Workflows, and BigQuery (distinct from forecast backtesting).
- [validation.md](./validation.md) — **System Validation Ledger**: the CI-enforced matrix of
  architecture axes, 42 smoke configs, 21 demonstration configs, 13 notebooks, and 32 capabilities
  proven on live GCP.
- [smoke_testing.md](./smoke_testing.md) — **Smoke Testing Guide**: how to run the 42-smoke suite
  (`smoke_harness.py`) to verify a deployment or infrastructure change.

## Troubleshooting
- [troubleshooting.md](./troubleshooting.md) — known issues, each symptom → cause → fix.
