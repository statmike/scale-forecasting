# Running a forecast and reviewing it

Running a production forecast in `scale-forecasting` follows one repeatable loop: preflight your config offline, launch all active model families in parallel, monitor progress, review accuracy and explanations, and optionally re-ensemble or tidy the registry.

No container image rebuild ever sits in this loop because your `src/` code ships at submit time (see [editing code without rebuilding](./editing_code_without_rebuilding.md)). Every config knob referenced here is documented in the [configuration reference](./configuration_reference.md).

The flowchart below outlines the six stages of a run from preflight through registry management.

```mermaid
flowchart TD
    S1["1. Preflight<br/>--dry-run / --feasibility"] --> S2["2. Submit<br/>main.run / Forecaster.run"]
    S2 --> S3["3. Watch &amp; Probe<br/>monitor_run / --probe"]
    S3 --> S4["4. Review, Explain &amp; Simulate<br/>review_run · attributions_df<br/>promo_elasticity_df · calibration_report"]
    S4 --> S5["5. Re-ensemble (Optional)<br/>ensemble_run"]
    S4 --> S6["6. Manage Registry<br/>registry.ops"]
```

## Prerequisites

You need a deployed environment (see [deploying on GCP](./deploying_on_gcp.md)) — or any project containing the registry tables — plus the `SF_*` environment variables summarized below.

| Variable | Required | Default | Meaning |
| :--- | :--- | :--- | :--- |
| `SF_PROJECT_ID` | yes | — | Google Cloud project ID. |
| `SF_CONNECTION` | yes | — | BigLake connection ref, `project.region.name`. |
| `SF_WAREHOUSE_URI` | yes | — | Cloud Storage warehouse root, `gs://<bucket>/warehouse`. |
| `SF_DATASET_ID` | no | `scale_forecasting` | Dataset holding the **source** panel (and, by default, the registry). |
| `SF_REGISTRY_DATASET_ID` | no | `SF_DATASET_ID` | Dataset holding the **registry** — set it only to split the two. |
| `SF_REGION` | no | `us-central1` | Google Cloud region. |
| `SF_LOG_LEVEL` | no | `INFO` | Log level for every `python -m scale_forecasting.<module>` command. The package attaches only a `NullHandler`, so Airflow or notebook host logging applies when imported as a library. |

`SF_REGISTRY_DATASET_ID` lets you separate disposable experiment registries from your long-lived source panel. Leaving it unset keeps both in one dataset, while setting it also scopes persisted model artifacts under `<warehouse>/artifacts/<project>/<registry-dataset>/<run_id>/` so separate registries clean up independently.

Every value comes straight from `terraform output` in `terraform/main` — export them directly without copy-pasting:

```bash
cd terraform/main
export SF_PROJECT_ID="$(terraform output -raw project_id)"
export SF_CONNECTION="$(terraform output -raw iceberg_connection)"
export SF_WAREHOUSE_URI="$(terraform output -raw warehouse_uri)"
export SF_DATASET_ID="$(terraform output -raw dataset_id)"
export SF_REGION="us-central1"   # or your deploy region
```

Those five variables are enough to **review** runs. **Submitting** Spark/Dataproc jobs from a bare shell (Cloud Shell, Continuous Integration (CI), or a local terminal) also requires four batch-infrastructure variables read by `BatchInfra.resolve()`:

```bash
export SF_CODE_BUCKET="$(terraform output -raw code_bucket)"
export SF_CONTAINER_IMAGE="$(terraform output -raw runtime_image_repo):latest"
export SF_COMPUTE_SA="$(terraform output -raw compute_sa)"
export SF_SUBNETWORK_URI="$(terraform output -raw subnetwork_uri)"
# optional — only the Dataproc-*cluster* path reads this:
export SF_VENV_ARCHIVE="$(terraform output -raw venv_archive_uri)"
```

`SF_GPU_IMAGE` is omitted on purpose: GPU Dataproc clusters boot the stock image and install the driver via init action. Export `SF_GPU_IMAGE` only from live `terraform output` if you opted into `build_gpu_image = true` — never reuse a stale image URI from an older deployment.

For **Ray on Vertex AI** (`04_ray_on_vertex_gpu`), the notebook calls `RayInfra.from_terraform_outputs()` automatically when the Terraform directory is reachable. Deployed Colab Enterprise templates and Cloud Composer already bake every required `SF_*` variable into their runtime environment.

> **No Terraform state handy?** Default deployments name resources deterministically from `project_id` and `region`. You can derive the full `SF_*` block without Terraform state using the convention snippets in [workshop.md Phase 1](./workshop.md#phase-1--seed-100k-benchmark-runs-background--optional) or [operations.md §3](./operations.md#3-re-run-a-config-short-runs-only).

Install the matching client extras before submitting or reviewing. The `[gcp]` extra carries every Google Cloud client needed for all non-Ray runtimes; the leanest choice for Cloud Shell or CI is `uv sync --extra submit` (`[gcp]` plus Ray's job client, without PySpark's ~300 MB JARs). Add `[spark]` only for interactive Spark Connect or local Spark; see [runtime_dependencies.md](./runtime_dependencies.md#dependency-extras) for the full extras table.

## Notebooks and kernels

All 13 notebooks work from a local Jupyter kernel — ten orchestrate cloud compute via Application Default Credentials (ADC), while three run fully offline. Register the project kernel once:

```bash
uv sync                                                          # core + dev group ([gcp] clients, ipykernel, matplotlib)
uv run python -m ipykernel install --user --name scale-forecasting --display-name "scale-forecasting (uv)"
```

Five notebooks need **no** cloud cluster: `00_model_playground.ipynb` (offline sandbox), `09_custom_models_and_metrics.ipynb` (custom 1-file plugins), `11_auto_forecaster_and_autofocus.ipynb` (offline Glass-Box Auto-Forecaster and evolutionary search), `10_registry_operations_and_scale.ipynb` (read-only registry doctor and cross-run comparison using `SF_*` + ADC), and `12_conversational_analytics_and_knowledge_catalog.ipynb` (11 SQL views, Knowledge Catalog Business Glossary, DataProfile scans, and stateful BigQuery `DataAgent` Q&A). Notebooks `01`–`08` configure, launch, live-monitor (`forecaster.run_live()`), and review runs across BigQuery, Compute Engine (GCE), Vertex AI, Google Kubernetes Engine (GKE), Vertex AI AutoML, Spark, and Ray.

Every cloud surface stays pinned to Python **3.11** to preserve Vertex AI Ray and Spark Connect parity (see [version_matrix.md](./version_matrix.md)). For per-notebook extras and Colab Enterprise template details, see [notebook_runtimes.md](./notebook_runtimes.md).

## 1. Check the config offline first

`--dry-run` resolves the config, resolves the `run_id`, estimates the workload, and prints an
approximate wall-clock (`p50`/`p90`) and cloud cost estimate (`not a quote`) without touching GCP.
Always cheap, always safe:

```bash
python -m scale_forecasting.main --config configs/explode_demo.json --dry-run
```

**A cell is one series and one model — folds are not part of that multiplication.** 1,000 series and
4 models is 4,000 cells whether you backtest twice or ten times, because the folds happen *inside* a
cell. This matters because the cell count is what sizes the fleet: it is the unit of distribution,
so `n_cells` here means the same thing it means in the leaderboard and in the Ray cluster planner.
What backtesting changes is the work *per* cell, and that is a separate number.

### `--feasibility`: what the fold geometry does to your actual data

The count half of the estimate is a pure function of the config. The other half — how many fits each
cell really performs, and how many series achieve all the folds you asked for — is a fact about the
data, not the config, because a series too short for the geometry silently gets fewer folds, or
none. So there is one planning flag that reads BigQuery:

```bash
python -m scale_forecasting.main --config configs/explode_demo.json --feasibility
```

It runs a single `SELECT ts_id, COUNT(*) … GROUP BY ts_id` against the source table and prints a feasibility summary:

```text
feasibility: 1000 series x 4 models = 4000 cells
  fits: 15640 (19,477,760 training rows) = 3.862 whole-history fits per cell
  3 of 3 folds: 970 series (97.0%) — all folds
  0 of 3 folds: 30 series (3.0%) — UNSCORED
  30 series get no folds at all: they are still fit and forecast, but they contribute nothing
  to any leaderboard (see v_backtest_coverage)
  min_train=180 is within budget: up to 316 still keeps 90% of series at full folds
  estimate (approx, not a quote): p50=4.2m p90=6.1m | ~est_cost=$0.38 USD (bottleneck=statistical, median_obs=365)
```

Read it as three answers plus a live-calibrated cost preview. **Cost:** "3.862 whole-history fits per cell" is the honest multiplier on
your compute bill — a three-fold backtest is not 3× a plain run, it is however much the shrinking
training windows add up to, and the number is derived from the same `make_folds` the workers use, so
it cannot drift from what actually runs. **Coverage:** the fold histogram is the population you will
be able to compare models on; a large `UNSCORED` cohort means a leaderboard built from a fraction of
the fleet. **The knob:** the `min_train` line names the largest `min_train` that still brings 90% of series
to full folds, or tells you that no value of `min_train` can and the fold count itself has to come
down. Changing `min_train` changes the config digest and therefore the `run_id`, which the line says
out loud. Finally, the `estimate` line recalibrates `forecaster.predict_duration()` against the
measured series count, median history length, and a zero-cost BigQuery dry-run byte scan when
`native` SQL models are included (see [cost_estimates.md](./cost_estimates.md)).

`--feasibility` implies `--dry-run` — a flag whose name promises a report can never be the thing that
launches a run. If the panel can't be read (no credentials, table missing), it degrades to one line
saying so and you still get your plan and your `run_id`.

## 2. Submit the run

`main.run` is the unified entry point for any config. It compiles the Directed Acyclic Graph (DAG) — one job per active model family — launches every family in parallel on its resolved runtime under one `run_id`, and then runs the downstream ensemble node:

```bash
python -m scale_forecasting.main --config configs/explode_demo.json
```

Useful flags: `--n-series N` overrides `series_limit` (scale the same config up or down without
editing it), `--max-executors N` caps a Spark batch's executors, `--force` re-runs (a fresh attempt
under the same `run_id`).

Under the hood `main.run` launches each family through its runtime's submit-side entrypoint — you can
also drive those directly for a single-runtime job. Both stage your current `src/` + the config JSON
to GCS, then submit:

```bash
# Spark family → Dataproc (explode fan-out: one task per (series, model) cell)
python -m scale_forecasting.submit --config configs/explode_demo.json

# Ray family → Vertex
python -m scale_forecasting.ray_submit --config configs/ray_cpu_demo.json
```

Ray flags: `--n-series N`, `--cluster-name NAME` (reuse a standing cluster, skipping
create/teardown), `--no-wait`.

**BigQuery-native models** need no separate submit — list them in `models` (e.g. `arima_plus`,
`timesfm`) and they run **in parallel** with the Python families under the same `run_id`; `main.run`
orchestrates all of them.

> **Scale knob.** The `configs/*_100k.json` files are demo configs at `series_limit=100000` — the same
> shapes, at scale. Submit them the same way (review spend first).

## 3. Watch it land

Runs are written through the Storage Write API and are **async-visible** — rows appear a few seconds
after the engine finishes, so poll briefly. The run header:

```sql
SELECT * FROM `PROJECT.DATASET.v_run_summary` WHERE run_id = 'YOUR_RUN_ID';
```

`v_run_summary` returns one row per run with status, scaling counts, and a time ledger rolled up from `run_jobs`: `longest_job_seconds` (critical path), `jobs_seconds` (sum of family walls), `jobs_span_seconds` (first start to last end), and `overhead_seconds` / `overhead_fraction`. Dataproc Serverless Data Compute Unit (`dcu_milli_seconds`) and executor columns appear alongside the ledger (NULL when no Serverless batch ran). See [output_schemas.md](./output_schemas.md#v_run_summary--how-did-each-run-go-and-how-efficiently) for column details.

For the **per-family** breakdown — which family ran on which runtime/hardware, its platform job id,
status, and per-job wall-clock — query `v_run_jobs` (one row per `(run_id, family)`, plus the
ensemble node). `provision_seconds` / `execute_seconds` split `runtime_seconds` the way the platform
saw it (capacity stand-up versus the work itself; Dataproc Serverless and Vertex `CustomJob`
families), so a family whose provisioning dominates is visible as such:

```sql
SELECT family, runtime, hardware, system_job_id, status,
       runtime_seconds, provision_seconds, execute_seconds
FROM `PROJECT.DATASET.v_run_jobs` WHERE run_id = 'YOUR_RUN_ID';
```

Rather than poll SQL by hand, `review.monitor_run(run_id)` (also `Forecaster.monitor()` and `Forecaster.run_live()`) rolls the
header, the run's own config, the per-family jobs, and the landed-cell counts into a `RunProgress`:
per-family job state on its runner, `n_done / n_expected` cells, mean fit time, and a run-wide
fraction — with `review.plot_progress` for the progress-bar readout. Progress is coarse (cells land
when a family's writer runs, often at job end), so the per-job `status` is the primary live signal.
[`08_multi_engine_master_workflow`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/08_multi_engine_master_workflow.ipynb)
launches a multi-family run on a background thread via `forecaster.run_live()` and drives this live-refreshing dashboard until it lands.

**When the bar stops moving.** A registry row is written *by the job*, so a job that dies without
writing leaves its row `RUNNING` and its bar frozen — visually identical to a slow one. Two things
tell them apart, and they cost differently:

- **`quiet_seconds`** (free) — every family carries how long it has been since its last registry
  signal, and `plot_progress` prints it (`5/100 · RUNNING · quiet 22m`). It comes off rows the
  monitor already reads, so it costs no extra call and is safe in a poll loop. It is an age, not a
  verdict: a family that writes its cells at job end is legitimately quiet for its whole run.
- **`monitor_run(run_id, probe=True)`** (a few native calls) — escalates the run's non-terminal
  jobs to their runtime and attaches a reconciled `ProbeReport`, so the bar says `LOST` or
  `RUNNING_CONFIRMED` instead of an age. It is the same reconciliation the `--probe` CLI verb (and
  `Forecaster.probe()`) performs, reached from the monitor — use it when an age has grown long
  enough to be suspicious, not on every poll. An already-terminal run short-circuits and touches no
  runtime at all.

`Forecaster.run_live()` is the worked implementation of that policy: it polls registry-only every 15 seconds
and upgrades to `probe=True` only once the quietest unfinished family has been silent for 300
seconds, with a 120-second floor between probes. Those two numbers decide *when to ask*; the probe's
own 900-second startup grace decides *what the silence means*, so escalating after five minutes buys
information without risking a `LOST` verdict on a job that is merely still starting.

For the full operational picture — the six verdicts and how to read them, settling a stale row from
the verdict, cancelling safely, and what a cancelled run keeps — see
[troubleshooting.md § In-flight runs](./troubleshooting.md#in-flight-runs--probe-settle-cancel).

**Did the accelerator you paid for do anything?** Every `FamilyProgress` also reports `device_verdict` once a GPU family finishes writing its cells. The table below explains each verdict shown on `plot_progress`.

| `device_verdict` | On the bar | Means |
| :--- | :--- | :--- |
| `MISSING_DEVICE` | `no gpu` | the family bought a device and **no** cell ran on one — a real fault, and the regression detector for the whole GPU contract |
| `ENGAGED_IDLE` | `gpu idle` | cells ran on the device and barely touched it. Correct run, wasted money |
| `ENGAGED_UTILISED` | `gpu used` | cells ran on the device and used a real share of it |

`ENGAGED_IDLE` is the expected verdict for `neuralprophet` at its shipped defaults, and it is a
finding rather than a failure — nothing is cancelled and no cell is refused. Act on it between runs,
not during one: see
[what `hardware: "gpu"` guarantees](./quota_and_scale.md#what-hardware-gpu-guarantees-and-what-it-does-not).
The same word is a column on `v_run_jobs`, with the counts behind it in `device_use` beside it, so
`WHERE device_verdict != 'ENGAGED_UTILISED'` is the fleet-wide version of this question.

## 4. Review — which model won

```sql
SELECT model_type, compute_engine, n_cells, no_artifact_rate,
       median_fit_seconds, mean_wape, mean_mae
FROM `PROJECT.DATASET.v_model_leaderboard`
WHERE run_id = 'YOUR_RUN_ID'
ORDER BY mean_wape;
```

`v_model_leaderboard` is one row per `(run_id, model_type, ensemble_id)`:

- `compute_engine` — `spark` / `ray` / `vertex` / `gce` / `gke` / `vertex_automl` / `bigquery` / `ensemble`, so every compute runtime (and ensembles)
  are distinguishable on one board.
- `n_cells` / `no_artifact_rate` — coverage and failure signal (a model failing every cell —
  e.g. a missing native lib — shows as `no_artifact_rate = 1.0`).
- `median_fit_seconds` — per-cell fit time (the per-model straggler signal).
- `mean_wape` / `mean_mae` — Weighted Absolute Percentage Error (WAPE) and Mean Absolute Error (MAE), populated whenever a backtest ran.

For the data-science view without hand-writing SQL, `review.review_run(run_id)` (also
`Forecaster.review_run()`) returns a `RunReview`: every model best-first in the run's own
`decision_metric`, the best model per family and overall, the full metric panel aggregated across
every series (mean + p10/p50/p90, read server-side so it holds at 100k+), and each ensemble's lift
over the best base model — with `plot_leaderboard` / `plot_metric_distribution` and, for the
execution timeline, `sdk.build_trace_frame` + `plot_trace`.

The demo notebooks ([`notebooks/`](https://github.com/statmike/scale-forecasting/tree/main/notebooks)) wrap these queries in charts:
[`08_multi_engine_master_workflow`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/08_multi_engine_master_workflow.ipynb) launches
a 4-family run, watches it land, and plots the full diagnostic suite, while
[`10_registry_operations_and_scale`](https://github.com/statmike/scale-forecasting/blob/main/notebooks/10_registry_operations_and_scale.ipynb)
reviews any finished `run_id` and compares 100k-series benchmark runs side by side.

### Did every model answer the same question?

A leaderboard row is only meaningful next to the row below it if both models were scored on the same
series over the same folds, and on a ragged panel they often were not. `backtest.make_folds` drops
the oldest folds a short series cannot afford, so `mean_wape` can be an average over ten folds of two
thousand series on one row and one fold of two hundred on the next. Two views make that visible:

```sql
-- who got scored on what
SELECT model_type, ensemble_id, backtest_status, n_folds_achieved, n_series, series_share
FROM `PROJECT.DATASET.v_backtest_coverage`
WHERE run_id = 'YOUR_RUN_ID'
ORDER BY model_type, n_folds_achieved DESC;

-- the ranking with the question held fixed
SELECT model_type, ensemble_id, n_series, n_points, pooled_wape, pooled_mae
FROM `PROJECT.DATASET.v_model_leaderboard_comparable`
WHERE run_id = 'YOUR_RUN_ID'
ORDER BY pooled_wape;
```

`v_backtest_coverage` is the panel behind each score: one row per cohort of series that shared a
`backtest_status` (`full` / `reduced` / `unscored` / `failed`, or NULL where no backtest was asked
for) and an achieved fold count. `reduced` means the series was scored on some other geometry than
the config asked for — usually fewer folds, but under a rescuing `backtest.short_series` policy it
can be the full fold count bought with a narrowed `step` or a shrunken `min_train` instead. `v_model_leaderboard_comparable` is the ranking rebuilt on one
fold — the newest, which every series that achieved any fold achieved — with the error pooled across
the panel rather than averaged over series. Ensembles are ranked there beside the base models. Full
definitions in [output_schemas.md](./output_schemas.md).

Read `n_series` on the comparable board first: equal across the rows means the models answered the
same question, and unequal is a finding, not a footnote.

`review_run` folds both in, so you get them without the SQL. Every `ModelReview` carries:

- `cohort` — a `BacktestCohort` with `n_series` and the split into `n_full` / `n_reduced` /
  `n_unscored` / `n_failed` / `n_not_requested`, plus `fold_histogram`, a `{n_folds: n_series}` map.
- `pooled_wape` and `n_comparable_series` — that model's number and panel size from the comparable
  board.

All three are `None` when the model has no coverage row at all, which is deliberate: "no backtest
ran" and "a cohort of zero series" are different facts and should not print the same. The underlying
readers are `registry.reads.read_backtest_coverage(run_id)` and
`registry.reads.read_comparable_leaderboard(run_id)` if you want the frames directly.

### Was the correction worth it, and does the band mean what it says?

The leaderboard answers "which model won". It does not answer either question a forecaster asks next
about the numbers themselves, and both are answerable from the run's own held-out folds rather than
from a claim in a doc. `review.calibration_report(run_id)` answers them together:

```python
import scale_forecasting as sf

rep = sf.calibration_report("YOUR_RUN_ID")
for arm in rep.arms:
    print(arm.model_type, arm.raw_arm_rate, arm.win_rate, arm.mean_margin)
print(rep.mean_coverage, "against nominal", rep.nominal_coverage)
print("worst step:", rep.worst_step)
```

**The point forecast.** Every model's `yhat` is either its raw output or that output plus a residual
shift, chosen by `output.point_forecast` (see
[configuration_reference.md](./configuration_reference.md)). `rep.arms` gives one row per model:
which arm shipped, and what the choice was worth. Read `win_rate` before `mean_margin` — a
correction that helps 51% of series by a lot and hurts 49% by a lot is a different proposition from
one that helps everything a little, and the average cannot tell them apart. The margin is estimated
leave-one-fold-out, so a correction is never graded on the folds it was fitted on.

`raw_arm_rate` is the share of that model's series that shipped the uncorrected number. Under a
fleetwide setting it is 0 or 1, which reads as the unanimity it is. Under
`output.point_forecast: "auto"` it is the interesting number: anything strictly between the two
means selection actually split the model's series, and a rate near 1 says the correction is not
earning its place on this data even though the fleet average may still look positive.
`n_auto_decided` counts how many of those rows were decided from held-out folds rather than falling
back to the fleetwide arm for want of enough of them — a low count against a large `n_series` means
the run is not backtesting deeply enough for selection to do anything.

**The interval.** `rep.coverage` is achieved coverage per horizon step per model, against
`rep.nominal_coverage` — the span of the run's quantile set, 0.8 for the shipped default. Read
`worst_step` beside `mean_coverage`: a run whose average looks fine while one end of the horizon is
badly wrong should not read as healthy, and an average will always say it does. That is also the
number to watch when a model's `interval_calibration` is `in-sample` or `oof-flat` rather than
`oof-per-step` — a flat band is too wide early and too narrow late, and only the per-step view shows
it.

### Why did the model predict that? (Two-tier explainability, decomposition & elasticity)

After reviewing which model won and how its intervals calibrated, you can inspect **why** the forecast moved and stress-test promotional/pricing actions using three complementary SDK surfaces:

1. **Two-Tier Feature Attributions (`Forecaster.attributions_df()` & `Forecaster.plot_attributions()`):**
   For all 5 Python `ml` models (`xgboost`, `lightgbm`, `catboost` via exact C++ TreeSHAP; `regression_lags` via closed-form linear attributions; `random_forest` via importance-weighted deviation) and all 4 `automl` models (`vertex_l2l`, `vertex_tide`, `vertex_tft`, `vertex_seq2seq` when `generate_explanation=True`):
   - **Tier 1 (`level="global"`):** Reads `forecast_metadata.fit_diagnostics["feature_attributions"]` to rank normalized driver importance across series.
   - **Tier 2 (`level="local"`):** Reads `forecast_predictions.explanations` to decompose every future `forecast_date` into `baseline_score + sum(attributions)` (`lag_1`, `lag_7`, `dow`, `promo_flag`, `price_index`, etc.).
   ```python
   # Inspect global and per-horizon-step feature attributions:
   attr_df = forecaster.attributions_df(model_type="xgboost", ts_id="S000001")
   fig = forecaster.plot_attributions(model_type="xgboost", ts_id="S000001", top_k=8)
   ```
2. **4-Panel Structural Decomposition (`Forecaster.explain_forecast()` & `Forecaster.plot_forecast_explanation()`):**
   Works universally across all **37 models** and ensembles, decomposing historical actuals and future predictions into trend, regime level shift, seasonal cycle, and exogenous covariate ridge attribution.
3. **Promo & Price Elasticity Decomposition & 5-Stage What-If (`Forecaster.promo_elasticity_df()`, `Forecaster.plot_promo_elasticity()`, & `Forecaster.simulate_scenarios()`):**
   Partitions Tier 2 per-step SHAP/linear attributions into `baseline_demand`, `promo_lift_units`, `price_elasticity_units`, `other_covariate_units`, and `autoregressive_calendar_units` (`total_forecast_units == sum of 5 buckets`), flags causality violations (`causality_violation_flag`), and runs 5-stage counterfactual what-if scenarios (`price_col`, `unit_cost_col`, `holding_cost_rate`, `stockout_penalty_rate`, `lead_time_periods`, `safety_stock_quantile`).
4. **Lifecycle Markdown Clearance & Vendor Contract Volume Mixed-Integer Linear Program (MILP) (`Forecaster.optimize_clearance_df()`, `Forecaster.plot_clearance_schedule()`, & `Forecaster.optimize_contract_volume_df()`):**
   Translates reconciled or ensemble forecasts, Frisch–Waugh–Lovell covariate-adjusted or Double-ML price elasticities, and multi-modal digital-twin similarity priors into a monotone markdown ladder with perishable expiry deadlines, warehouse space reclamation targets (`target_space_freed`), and all-units vendor rebate or Take-or-Pay contract volume plans (with bottom-up `hierarchy_rollup_df` and Copula / Online Adaptive Conformal Inference (ACI) Conditional Value at Risk (`CVaR`) downside buffers).

These views read from the five underlying registry tables (`run_registry`, `run_jobs`, `forecast_metadata`, `forecast_predictions`, `backtest_oof`). To query individual forecast points or Out-of-Fold (OOF) backtest rows directly, see [output_schemas.md](./output_schemas.md).

## 5. Re-ensemble a completed run (optional)

You do not need to re-fit base models to test a new ensemble strategy. `ensemble_run` reads a completed run's predictions and scores fresh `ensemble_*` pseudo-models onto the same leaderboard:

```bash
python -m scale_forecasting.ensemble_run \
  --config configs/mixed_demo.json \
  --run-id YOUR_RUN_ID \
  --strategies mean,median,inverse_error
```

- `--run-id` names the base run whose forecasts get blended (defaults to the config's `make_run_id`).
- `--strategies` overrides the config's ensemble list (comma-separated; invalid names fail validation clearly).
- Each distinct ensemble configuration receives its own `ensemble_id`, so multiple consensus methods coexist on one leaderboard without overwriting each other.

Learned stackers — Non-Negative Least Squares (`nnls`), Ridge (`ridge`), and XGBoost (`xgb`) — require `backtest.enabled = true` on the base run because they fit on Out-of-Fold (OOF) predictions; simple combiners (`mean`, `median`, `inverse_error`) do not.

When the base run was backtested, each ensemble also writes blended OOF rows back into `backtest_oof` under its `ensemble_id` so it appears directly on `v_model_leaderboard_comparable`. Because `ensemble_run` filters input rows to base models only, re-ensembling never blends an older consensus into a new one.

## 6. Managing the registry

Over time, experiment runs accumulate in BigQuery and Cloud Storage. `registry.ops` exposes eight maintenance verbs over the registry your `SF_*` environment points to — identically via CLI, the `Registry` Python class, or a notebook:

```bash
python -m scale_forecasting.registry.ops doctor          # read-only: what's in here, what's wrong
python -m scale_forecasting.registry.ops drop-run RUN_ID # preview — deletes nothing
python -m scale_forecasting.registry.ops drop-run RUN_ID --yes
```

```python
from scale_forecasting import Registry

reg = Registry()  # or Forecaster(...).registry()
print(reg.doctor())
reg.drop_run("abc123", yes=True)
```

The table below summarizes all eight registry operations verbs.

| Verb | What it does |
| :--- | :--- |
| `init` | Create this registry's five tables and eleven analytical SQL views (idempotent) and backfill missing table, view, and column `OPTIONS(description='...')` onto pre-existing registries. Point `SF_REGISTRY_DATASET_ID` at a fresh dataset to stand up a separate registry without touching the source panel. |
| `doctor` | Read-only health check: per-table row counts, runs still marked `RUNNING`, and artifact prefixes with no `run_registry` row. |
| `close-runs` | Finalize abandoned `RUNNING` headers to the status implied by their job rows without deleting data. |
| `drop-run` | Delete named run(s) from every tier — Cloud Storage artifacts, BigQuery ML `sf_model_*` objects, then registry rows. |
| `sweep-orphans` | Delete artifact prefixes under *this* registry's root that have no matching `run_registry` row. |
| `reap-clusters` | Delete Vertex AI Ray clusters belonging to *this* registry whose run has already finished. |
| `snapshot` | Take BigQuery table snapshots of all five registry tables (`--into` another dataset, `--expiration-days` for a Time to Live (TTL)). |
| `export` | Export the registry to Cloud Storage as Parquet (default) or newline-delimited JSON. |

`drop-run` and `sweep-orphans` are **previews by default** — they print the exact runs, object
counts and byte totals they would touch and change nothing until you add `--yes`. They also refuse
to touch a run whose header is still live — `RUNNING`, `PENDING`, `AWAITING_CAPACITY`, or `STAGED`
(a run whose commands are emitted and whose job ids are spent, but which nothing has launched);
check with `monitor(probe=True)` first (a `RUNNING` row can also be a dead job), then `--force` if
you're sure.

**`close-runs` is the one for a header that is stuck rather than wrong.** A driver that dies after
writing its header leaves a `RUNNING` row forever, and none of the other verbs fit: `--cancel`
stamps `CANCELLED` over families that actually completed, `drop-run` destroys real predictions to
repair a status field, and `--probe` only reads. `close-runs` writes the header status the run
itself would have written, and touches nothing else — every family `COMPLETED` ⇒ `COMPLETED`, a mix
⇒ `PARTIAL`, no job rows at all ⇒ `FAILED` (the run died in the submit path):

```bash
python -m scale_forecasting.registry.ops close-runs          # preview every stuck header
python -m scale_forecasting.registry.ops close-runs --yes
```

It reads the run's **config** as well as its job rows, and that matters more than it sounds. A
family that was planned and never submitted leaves no row at all, so on the rows alone an abandoned
run whose last family happened to finish looks like "every job `COMPLETED`" — even if the ensemble
never ran. Comparing the rows against the plan
closes that hole: a missing ensemble on an otherwise-complete run is `FAILED`, because the output
you asked for does not exist, and a missing *base* family alongside completed ones is `PARTIAL`,
because what did land is still usable. Those are the same answers the run's own finalizer would have
written. A run whose config cannot be read falls back to the rows alone.

It **skips any run that still has a non-terminal job row**, with the reason printed, because only a
runtime probe can tell a live job from a stale one. Settling those rows is what unblocks it, so the
order is `monitor(probe=True)` first, then `main --settle --force` for the rows the probe can call,
then `close-runs` for the header. Settle is the same preview-by-default shape as the verbs in this
table — it writes only on confirmation, refuses anything ambiguous, and never deletes; the full
decision table is in
[troubleshooting.md § Settle a stale row](./troubleshooting.md#settle-a-stale-row).

**`reap-clusters` is the one that costs money while you think about it.** A Ray run creates a Vertex
cluster and tears it down in a `finally` block, so anything that kills the launching process — a
closed laptop, a lost SSH session, a machine restart — leaves the cluster running. Vertex has no
idle timeout and no max-age setting for a persistent resource, so nothing reclaims it; a head node
plus a T4 simply keeps billing. (The Dataproc side of the product does not have this problem: every
cluster it creates carries an idle TTL and a max age, and Dataproc deletes it without being asked.)

```bash
python -m scale_forecasting.registry.ops reap-clusters        # preview: what it would delete, and why
python -m scale_forecasting.registry.ops reap-clusters --yes
```

It deletes a cluster only when three separate facts agree: the cluster carries this product's label
*and* a label naming **this** registry, its name is one we generated from a `run_id`, and that run's
header is terminal — or there is no header for it at all and the cluster is older than 30 minutes
(`--min-age-seconds`), which is the window that keeps it from deleting a cluster whose run is still
starting up. Anything else is left alone and printed with the reason, so the preview answers "why is
that GPU still up?" as directly as it answers "what will you delete?". A standing cluster you
provisioned yourself and point runs at with `compute.ray_cluster_name` is never touched: the reuse
path neither creates nor labels a cluster, so this verb cannot see it. Pass `--region` more than once
to sweep several regions in one go; the default is the region your environment already points at.

**The same sweep also runs by itself, just before any Ray cluster is created.** A verb only runs when
someone runs it, and a leak happens when nobody is watching — so every Ray launch reclaims finished
clusters first, which is also when it matters most (the leaked cluster is holding the regional quota
the new one is about to ask for). It never blocks a launch: if the listing or the registry read
fails, it logs and provisions anyway. Set `SF_REAP_ON_LAUNCH=0` to turn it off. It is an environment
variable rather than a config field on purpose — a run's `run_id` is a digest of its config, and a
deployment's cleanup policy has no business changing the identity of a run's results.

**Order matters, and the verbs enforce it.** A registry row is the only index of which GCS objects
belong to which run, so every delete goes *artifacts first, rows last*. Dropping the rows first
would strand the artifacts permanently — which is what makes `sweep-orphans` necessary at all, for
everything stranded before this surface existed.

Two things you won't find here:

- **No wipe verb.** Deleting a whole registry is `bq rm -r -f <project>:<dataset>` (or the BigQuery
  console) — a one-liner nobody needs us to wrap, and wrapping it invites the accident. If you want
  a disposable registry, give it its own dataset via `SF_REGISTRY_DATASET_ID` and delete that.
  [operations.md §2c](./operations.md#2c-discard-the-registry-entirely--bq-rm-and-there-is-no-verb-for-it)
  has the full teardown, including the shared-dataset case (drop the objects by name so the source
  panel survives) and why you sweep the artifacts *before* the rows that index them.
- **No source-table verb.** The source panel is a separate lifetime (a Spark seed job over millions
  of rows); nothing in this surface reads or writes it.

> Just re-running a config? You usually need none of this. Runs land under a deterministic `run_id`
> and dedupe on read, so re-running the same config never double-counts.

## Quick reference — entrypoints

The table below lists every `python -m scale_forecasting.<module>` CLI entry point and what it does.

| Command | Purpose |
| :--- | :--- |
| `python -m scale_forecasting.main --config C [--dry-run]` | Orchestrate one run — a job per family in parallel (Spark / Ray / Vertex / GCE / GKE / Vertex AI AutoML ∥ BigQuery) under one `run_id`. |
| `python -m scale_forecasting.main --config C --feasibility` | Plan without running, then read the source panel's series lengths and report what this run's fold geometry does to it: cost multiplier, fold-coverage histogram, and the `min_train` that would fix it. Implies `--dry-run`. |
| `python -m scale_forecasting.main --config C --quota` | Read this run's capacity meters in every candidate region: what they allow, what they would clamp, and what a quota increase would buy in wall clock. Reads only. See [Quota and scale](quota_and_scale.md#4-which-quotas-and-where). |
| `python -m scale_forecasting.submit --config C` | Submit a single Spark family job to Dataproc. |
| `python -m scale_forecasting.ray_submit --config C` | Submit a Ray run to Vertex AI or GKE (`--ray-mode vertex\|gke`). |
| `python -m scale_forecasting.vertex_submit --config C` | Submit a Vertex AI `CustomJob` family run. |
| `python -m scale_forecasting.gce_submit --config C` | Submit an ephemeral single-VM GCE family run. |
| `python -m scale_forecasting.gke_submit --config C` | Submit a GKE Indexed Job or Ray-on-GKE family run (`--gke-mode job\|ray`). |
| `python -m scale_forecasting.automl_submit --config C` | Submit a Vertex AI AutoML Tabular Workflow (`tabular_workflow`) or AutoML Training Job (`training_job`) family run. |
| `python -m scale_forecasting.ensemble_run --config C [--run-id R] [--strategies …]` | Re-ensemble a completed run. |
| `python -m scale_forecasting.playground --model M [--backtest]` | Run one model on sample data, offline (no GCP). |
| `python -m scale_forecasting.registry.ops <verb>` | Manage the registry — `init` / `doctor` / `close-runs` / `drop-run` / `sweep-orphans` / `reap-clusters` / `snapshot` / `export`. |
| `python -m scale_forecasting.bq_agent [--probe] [--ensure-agent] [--ask "..."]` | Check readiness (`--probe`), provision/refresh **Knowledge Catalog** Business Glossary terms, DataProfile scans, and the stateful BigQuery Conversational Analytics Agent (`sf-registry-<dataset>`), or ask multi-turn natural-language forecasting questions over the registry. See [Agent, MCP & BigQuery DataAgent guide](./agent_and_mcp_guide.md#51-live-verified-multi-turn--domain-qa-gallery). |
