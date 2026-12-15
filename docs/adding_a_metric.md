# Adding a metric

Adding a business-specific accuracy metric should not require hand-editing BigQuery schemas, protobuf descriptors, or every compute engine. In `scale-forecasting`, a metric is **one file** in `src/scale_forecasting/metrics/` ending with `register(...)`, plus **one import line** and **one entry in `METRIC_NAMES`** in `metrics/__init__.py`.

The BigQuery Data Definition Language (DDL), schema migrations, write paths, and leaderboard projections are generated directly from `METRIC_NAMES`. This deliberately mirrors [adding a model](./adding_a_model.md): same factory pattern, same one-thing-one-file rule, same `register(...)` hook.

```mermaid
flowchart TD
    M["1. Copy docs/metric_template.py<br/>-> metrics/my_metric.py"] --> Reg["2. Register in metrics/__init__.py<br/>+ append to METRIC_NAMES"]
    Reg --> DDL["3. registry/ddl.py & write_api.py<br/>CREATE TABLE · ADD COLUMN · Proto Field"]
    DDL --> Score["4. metrics.compute_metrics<br/>Spark · Ray · Vertex · AutoML · BigQuery"]
    Score --> Rev["5. registry/reads.py & review.py<br/>mean_ / p10_ / p50_ / p90_ Aggregations"]

    classDef config fill:#FEF7E0,stroke:#F9AB00,stroke-width:1.5px,color:#7A5A00
    classDef compute fill:#E6F4EA,stroke:#34A853,stroke-width:1.5px,color:#0D652D
    classDef data fill:#E8F0FE,stroke:#4285F4,stroke-width:1.5px,color:#174EA6
    class M,Reg config
    class DDL,Score compute
    class Rev data
```

## The 4-step checklist

1. **Copy the template.** `docs/metric_template.py` →
   `src/scale_forecasting/metrics/my_metric.py`.
2. **Name it.** Rename the class and set `name = "my_metric"` (unique, lowercase, snake_case).
   This string becomes a **BigQuery column name**, so it has to be a bare identifier —
   `register()` rejects anything that isn't.
3. **Declare and compute.** Set `direction`, set any `needs_*` flags, set `mean_optimal` if your
   loss squares the error, and fill in `compute(ctx)`. See the contract below.
4. **Register it.** Add `my_metric,` to the import block in
   `src/scale_forecasting/metrics/__init__.py`, and add `"my_metric"` to `METRIC_NAMES` at the
   position you want the column to sit in. (The import block is alphabetical and does *not* set
   the order; `METRIC_NAMES` does — see [Why the order is written twice](#why-the-order-is-written-twice).)

Then try it immediately, offline:

```python
from scale_forecasting.metrics import compute_metrics, list_metrics

list_metrics()  # "my_metric" now appears
compute_metrics([10.0, 12.0, 11.0], [9.0, 13.0, 11.5])["my_metric"]
```

Your metric is now selectable as the run's decision metric — `"backtest": {"decision_metric":
"my_metric"}` — with no change to `config.py`.

## What you get for free

Four downstream surfaces stay in sync automatically because all four generate their column definitions directly from `METRIC_NAMES`:

| Derived thing | Where | What happens |
| :--- | :--- | :--- |
| The `forecast_metadata` column | `registry/ddl.py` | A `my_metric FLOAT64` line is rendered into the `CREATE TABLE`. |
| The migration for existing deployments | `registry/ddl.render_migrations` | An `ADD COLUMN IF NOT EXISTS my_metric FLOAT64` is emitted, and `ensure_tables` runs it **at the start of every run**—so an existing deployment gains the column with no manual step. |
| The Storage Write API field spec | `registry/write_api.py` | The proto descriptor picks the column up, so rows carry the value. |
| The leaderboard aggregate projection | `registry/reads.py`, `review.py` | `mean_my_metric` / `p10_` / `p50_` / `p90_` appear in the per-run aggregate and in `review_run`. |

Also free: **every engine computes it.** There is one shared scoring function—`metrics.compute_metrics`—called by Spark, Ray, Vertex AI, Compute Engine (GCE), Google Kubernetes Engine (GKE), Vertex AI AutoML, ensembles, and BigQuery-native runs. Native and AutoML paths pull each fold's evaluation frame back to the driver and score it in Python so Weighted Absolute Percentage Error (`wape`) from `arima_plus` or `vertex_tide` matches `xgboost` exactly.

**Two things are *not* generated**, by design:

- `v_model_leaderboard` carries a fixed headline pair, `mean_wape` and `mean_mae`. It is a
  glanceable summary, not the panel. Your metric is on `forecast_metadata` and in the
  aggregate projection above; widening the view is a deliberate edit, not an automatic one.
- The metric tables in [`configuration_reference.md`](./configuration_reference.md#decision_metric)
  and [`output_schemas.md`](./output_schemas.md) are prose. Add a row.

## The contract every metric owes

Every metric subclasses `BaseMetric` (see `metrics/base_metric.py`). The table below lists the attributes and method every metric class defines:

| Piece | What it is |
| :--- | :--- |
| `name` | unique, lowercase, snake_case, **valid SQL identifier** — it becomes a column |
| `direction` | `"lower"` \| `"higher"` \| `"zero"` |
| `needs_intervals` | `True` if you read `ctx.lower` / `ctx.upper` |
| `needs_train_history` | `True` if you read `ctx.y_train` |
| `needs_seasonal_period` | `True` if you read `ctx.seasonal_period` |
| `mean_optimal` | `True` if your loss is quadratic in the error (defaults to `False`) |
| `compute(ctx)` | the value for one scored window, or NaN — **never raises** |

**`direction` is not cosmetic.** `loss_of` reads it to turn any metric into a comparable loss,
and three separate places consume that loss: `inverse_error` ensemble weighting, Hyperparameter
Optimization (HPO) objectives, and `prune_threshold`. Three answers, not two:

- `"lower"` — an error. Smaller is better, zero is perfect. Most of the panel.
- `"higher"` — a fraction of successes or variance explained. Larger is better, one is perfect (`coverage` and `r2`).
- `"zero"` — a signed quantity where **either** sign is a fault. Only `bias`.

Declaring `"lower"` on a higher-is-better metric doesn't fail; it silently inverts every one of
those three consumers, which is exactly the bug the `direction` field exists to prevent.

**`mean_optimal` says which point forecast your loss rewards.** A loss that is quadratic in the
error is minimised by the **mean** of the predictive distribution; every absolute-error shape, and
every proper interval score, is minimised by the **median**. That pairing is a theorem, not a
preference, so the framework uses it: `config.corrected_arm_for` reads this flag, and under
`output.point_forecast="auto"` it decides which corrected arm a series weighs its raw forecast
against — and is the fleetwide fallback for a series with no folds to measure with. Of the twenty-one
shipped metrics, seven set it: `rmse`, `mse`, `rmsse`, `msse`, `r2`, `cv`, and `bias` (that last one
for a different reason that lands in the same place — adding the mean residual drives mean error to
zero by construction). Leave it `False` unless your metric squares the error; getting it wrong ships
a point forecast your own leaderboard punishes.

**`compute(ctx)` sees `ctx` and nothing else.** `MetricContext` carries `y_true` and `yhat`
(equal-length float arrays, never empty), the precomputed `err = yhat − y_true` and `abs_err`,
and the optional `y_train`, `lower`, `upper`, `seasonal_period`. A metric never reads global
config—that is what lets the identical code score a Spark cell, a Ray cell, an ensemble's
Out-of-Fold (OOF) predictions, and a BigQuery-native fold.

**Return NaN, don't raise.** A metric that can't be computed for one cell must not sink the
batch, so guard every divisor and every optional input and return `float("nan")`. The only two
exceptions in the whole layer live in `MetricContext.from_arrays` — mismatched lengths and an
empty window — because those are caller bugs, not undefined metrics.

**Build on another metric with `ctx.value(name)`.** The panel is not independent numbers:
`mase` divides `mae`, `rmsse` divides `rmse`, `mase_seasonal` divides `mae` again. Ask the
context for the number by name rather than recomputing it — the context memoises it across the
whole panel, so the arithmetic happens once and the math for `mae` stays in `mae.py` where a
reader will look for it.

### A metric is computed by the framework, never supplied by a model

This is the rule the leaderboard rests on. A model returns a *forecast*; the framework scores
it. No model may hand back a value for a registered metric name, because the moment one does,
a column that still looks uniform stops meaning one thing — `wape` would be "whatever each
library calls wape" rather than a single function of `(y_true, yhat)`.

Numbers only a fitting library can produce—Akaike Information Criterion (AIC), a log-likelihood,
a training loss, an early-stopping iteration, or a selected `(p,d,q)`—are **fit diagnostics**,
not metrics. They exist for some models and not others and are not comparable across them, so they
do not belong in the panel. They get their own JSON channel beside `best_params`.

### Why the order is written twice

The import block in `metrics/__init__.py` is alphabetical; `METRIC_NAMES` is in panel order.
That looks redundant and isn't. Registry insertion order *is* import order, and import order is
owned by an import sorter — so deriving the column order from registration would let a
formatter silently reorder the columns of a BigQuery table. `METRIC_NAMES` is therefore
hand-written, and an import-time check raises `ConfigError` if it and the registry ever
disagree. Forget the `METRIC_NAMES` line and the package won't import, which is the failure you
want.

## Rules that keep the product coherent

- **One metric, one file.** Shared helpers go in a private module (see `_intervals.py`, which
  holds the interval quantiles the five interval metrics agree on).
- **Never read global config.** Everything arrives on `ctx`.
- **Never raise from `compute`.** NaN is the answer for "undefined here".
- **The `needs_*` flags are declarative, not enforcement.** They exist so config validation can
  say at plan time that a chosen `decision_metric` will be NaN for every cell of this run.
  `compute` must still be NaN-safe on its own; don't rely on the flags to gate anything.
- **Don't reuse a name that a model's `params()` can emit.** The contract test checks this.

## What the tests give you

`tests/unit/test_metrics_contract.py` is parametrized over every registered metric, so yours is
automatically checked for: a unique valid-identifier name, a valid `direction`, a float-or-NaN
return on degenerate input (zeros, constants, a single point, missing optional inputs), and
that `compute` never raises. Run `pytest tests/unit/test_metrics_contract.py -k my_metric`.
