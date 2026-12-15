# Reading the source data — how each runtime reads the panel

Every run reads from the **same** source: one BigQuery table (native or BigQuery-managed Apache Iceberg) holding the long panel of `(series, timestamp, target[, covariates])` rows. Each runtime uses its own client library to pull that panel, yet all of them enforce the same four contracts — **which columns** they read, **which rows**, **as of what timestamp**, and **through which API**.

This guide shows how the source panel travels from BigQuery into a model cell on each runtime, and how to bound read parallelism when sharing project quotas. For config knobs see [configuration_reference.md](./configuration_reference.md); for where results land see [output_schemas.md](./output_schemas.md); for the full end-to-end flow see [architecture.md](./architecture.md).

The diagram below maps how the snapshot-pinned BigQuery source fans out to each runtime's reader.

```mermaid
flowchart TD
    Source["1. BigQuery Source Table<br/>(source_series_iceberg or source_series_native)<br/>Snapshot Pin · Column Projection · series_limit"]

    subgraph TierA["2a. Python Storage Read API (Apache Arrow)"]
        direction TB
        Spark["Spark Explode<br/>spark-bigquery +<br/>snapshotTimeMillis"]
        RayDC["Ray driver_collect (default)<br/>BigQueryReadClient +<br/>row_restriction"]
        VertexGCE["Vertex · GCE · GKE Job<br/>BigQueryReadClient +<br/>contiguous shard pushdown"]
        Spark ~~~ RayDC ~~~ VertexGCE
    end

    subgraph TierB["2b. Opt-In Ray Data, Managed AutoML &amp; SQL"]
        direction TB
        RayData["Ray ray_data (opt-in)<br/>ray.data.read_bigquery"]
        AutoML["Vertex AI AutoML<br/>Snapshot-pinned BQ<br/>staging tables"]
        BQ["BigQuery-Native SQL<br/>Query API +<br/>FOR SYSTEM_TIME AS OF"]
        RayData ~~~ AutoML ~~~ BQ
    end

    Source --> TierA & TierB
```

---

## The four invariants (true for every reader)

Regardless of which runtime executes a model family, four rules guarantee identical input data and predictable read cost:

1. **Column projection:** Every reader selects only the ID, date, target, and configured covariate or hierarchy columns (`features.exog`, `static_covariates`, `future_covariates`, `past_covariates`, `hierarchy.levels`) — never `SELECT *`. Narrow rows save memory and shuffle cost because Spark fans each series out once per model, while Ray, Vertex AI, Compute Engine (GCE), and Google Kubernetes Engine (GKE) pay per row across workers.
2. **Deterministic subset:** When `data.series_limit` is set, every reader keeps the exact same first `N` distinct series IDs in sorted order. That keeps comparisons across 10, 100, and 100,000 series apples-to-apples instead of sampling different series on each runtime. Leaving `series_limit` unset reads the entire panel.
3. **Snapshot pinning:** Each run stamps one BigQuery time-travel instant onto its `run_registry` header with a small safety margin. Every family job pins its read to that instant so all families read **byte-identical** rows even if upstream tables update mid-run.
4. **Storage Read API in Apache Arrow format:** All Python runtimes read through the **BigQuery Storage Read API** in columnar **Arrow** format, delivering zero-copy frames straight into pandas without consuming BigQuery query slots. (BigQuery-native SQL models and Vertex AI AutoML staging queries are the two exceptions; both read inside BigQuery directly.)

---

## Per-runtime read paths

Each engine implements the four invariants using the native primitives of its runtime.

### Spark (`explode`)

`spark_io.read_source_series` reads through the **spark-bigquery connector** (`spark.read.format("bigquery")`). It sets `readDataFormat=ARROW` explicitly, projects columns with `.select(...)`, applies `series_limit` via a deterministic semi-join, and passes the header's snapshot timestamp via `snapshotTimeMillis`.

### Ray (Vertex AI Ray & Ray on GKE) — `driver_collect` (default)

`ray_io._read_driver_collect` reads directly through `BigQueryReadClient.create_read_session` in `DataFormat.ARROW`, pinning the snapshot via `table_modifiers.snapshot_time`. Streams drain concurrently and reassemble in stream order so the panel matches a serial read.

When `series_limit` is set, the reader pushes the subset **into** the Storage Read API as a single range `row_restriction` (`ts_id <= '<Nth id>'`) rather than transferring the full table. Finding the `N`th boundary ID costs one lightweight single-column scan at the same snapshot, and using a range avoids an oversized `IN (...)` clause because BigQuery sorts `STRING` values in the same UTF-8 byte order as Python. This pushdown saves significant network transfer whenever `series_limit` selects a small fraction of a large table.

### Ray — `ray_data` (opt-in)

Select `compute.ray_read_mode="ray_data"` to read via `ray.data.read_bigquery`, which also uses the Storage Read API underneath. Because its direct table-scan form has no snapshot parameter, a pinned read falls back to a `FOR SYSTEM_TIME AS OF TIMESTAMP_MILLIS(...)` query while an unpinned read stays a direct table scan.

`ray_data` also does not accept a `row_restriction`, so `series_limit` is filtered on the driver after reading. For small subsetted runs, the default `driver_collect` path transfers far less data.

### Vertex AI `CustomJob` (`vertex`), Compute Engine (`gce`) & GKE Indexed Jobs (`gke`, `gke_mode="job"`)

`vertex_engine._read_source_panel` uses the same `BigQueryReadClient` Arrow path, snapshot pin, and column projection as Ray's `driver_collect`. When a local-model family (`statistical` or `ml`) runs across multiple workers (`workers > 1`) on Vertex AI or Google Kubernetes Engine (GKE) Indexed Jobs, it adds **per-worker contiguous shard pushdown**:

1. `_read_ordered_ts_ids` scans only the `ts_id` column at the pinned snapshot to resolve sorted distinct IDs up to `series_limit`.
2. `shard_series_for_worker(all_ts_ids, rank=rank, world_size=world_size)` assigns each worker a contiguous sorted slice `[shard_min, shard_max]` instead of modulo-interleaved IDs.
3. Each worker pushes `(ts_id >= '<shard_min>' AND ts_id <= '<shard_max>')` into `row_restriction`, so a 4-worker job transfers roughly one quarter of the table to each worker instead of scanning everything everywhere.
4. When fleetwide Hyperparameter Optimization (HPO) (`hpo.enabled=true`, `granularity="fleetwide"`) runs across multiple workers, `sample_series_ids` deterministically unions the `hpo.sample_n` tuning series into the filter (`(...range...) OR ts_id IN (...)`) so every worker derives identical hyperparameters before fitting its shard.

### Vertex AI AutoML & Tabular Workflows (`vertex_l2l`, `vertex_tide`, `vertex_tft`, `vertex_seq2seq`)

Both `automl_mode="tabular_workflow"` and `automl_mode="training_job"` expect a `bq://project.dataset.table` source containing a `predefined_split_column` (`TRAIN`, `VALIDATE`, `TEST`) plus a prediction input table holding the historical context window and future horizon rows (`y = NULL` with populated future covariates).

`automl_engine.py` materializes both short-lived staging tables in BigQuery using `FOR SYSTEM_TIME AS OF` snapshot-pinned queries scoped to `series_limit` and the projected covariates. Once Vertex AI writes forecasts and explanations to the registry, a `finally` block drops those staging tables automatically.

### BigQuery-native (`arima_plus`, `timesfm`)

The `native` family never moves rows out of BigQuery. It reads via the standard BigQuery query API as a subquery inside BigQuery ML SQL, splicing `FOR SYSTEM_TIME AS OF` directly into the subquery. (Because no Storage Read session is opened, `compute.read_max_streams` does not apply to `native` models.)

---

## The one read that is not a cell read — `plan --feasibility`

Before you spend money on a cloud fleet, `plan --feasibility` measures how many observations each series actually has so it can report how many backtest folds your panel supports. See [running_and_reviewing.md](./running_and_reviewing.md) for the CLI flow and [quota_and_scale.md](./quota_and_scale.md#1-the-arithmetic) for the sizing math.

This preflight intentionally breaks three of the four run invariants:

- **Runs on the driver through the query API:** `launch_plan.read_series_lengths` executes one lightweight aggregation (`SELECT <ts_id>, COUNT(*) ... GROUP BY ts_id ORDER BY ts_id`) using the standard BigQuery client. It needs no Storage Read streams or executors, and consumes normal query slots.
- **Projects only the ID column:** It never touches target or covariate columns because it only needs row counts per series.
- **Reads unpinned (as of now):** Snapshot pinning belongs to a launched run header; preflight checks whether the current table can support your planned run today.

Preflight still honors `data.series_limit` identically to the engines so its numbers reflect the exact series you will forecast. It is also best-effort: if BigQuery is unreachable, the plan prints a clear note instead of failing.

### Source-table lineage discovery for the BigQuery Registry `DataAgent`

When you enable the stateful BigQuery Conversational Analytics `DataAgent` via `Registry.ensure_bq_agent()` (or `output.ensure_bq_agent = true`), `bq_agent.discover_registry_scope` inspects `SELECT DISTINCT JSON_VALUE(raw_config, '$.data.source_table') FROM run_registry`. It attaches only verified source tables alongside the 5 registry tables and 11 analytical SQL views, strictly excluding temporary `_sf_automl_*` staging tables and unrelated tables in the dataset.

Its system instructions guide the `DataAgent` to measure historical backtest accuracy on snapshot-locked `backtest_oof.y_true` (`snapshot_millis`), joining `forecast_predictions` back to discovered source tables only when scoring post-run realized actuals or rolling up by source business attributes.

---

## Bounding read parallelism — `read_max_streams`

`compute.read_max_streams` caps how many BigQuery Storage Read streams a Python engine requests at once. The table below shows where each reader applies that cap.

| Reader | How the cap is applied |
| :--- | :--- |
| Spark connector | Sets the connector's `maxParallelism` option |
| Ray `driver_collect` (Vertex AI Ray & Ray on GKE) | Passes `max_stream_count` to `create_read_session` |
| Vertex AI `CustomJob`, Compute Engine (GCE) & GKE Indexed Jobs (`vertex_engine`) | Passes `max_stream_count` to `create_read_session` |

Leaving `read_max_streams = 0` (the default) lets the BigQuery Storage Read server pick the stream count automatically. Set a positive integer only when you need to cap concurrent read streams inside a shared project quota. The setting is ignored by `ray_data` (Ray sizes its own blocks) and BigQuery-native models (which use the query API). Because it is part of `RunConfig`, changing it produces a new `run_id`.

---

## Why one table, both formats, one read path

Your source table can be either a **native** BigQuery table or a **BigQuery-managed Apache Iceberg** table, and every reader works identically against both. Going through BigQuery's table APIs removes the need for format-specific reader forks across engines.

### Direct Iceberg read — a deliberate non-goal

In principle, a managed-Iceberg table could be read straight from Parquet files in Cloud Storage via an external Iceberg reader, bypassing the Storage Read API. `scale-forecasting` intentionally avoids adding that second read path for three practical reasons:

- **No per-format code fork:** One reader handles both native and Iceberg tables across all Python runtimes, avoiding parallel maintenance paths.
- **Preserves unified snapshot semantics:** Pinning every family in a multi-runtime Directed Acyclic Graph (DAG) to one BigQuery time-travel timestamp guarantees byte-identical reads without rebuilding snapshot resolution in object storage.
- **Narrow payoff:** A forecasting run reads the panel **once** and then fits `series × models` models in memory, so read cost is already amortized over the compute-heavy fitting stage.

Only revisit a direct object-storage reader if measured telemetry shows the initial read taking a material share of total wall-clock time or spend.

---

## See also

- [configuration_reference.md](./configuration_reference.md) — `read_max_streams`, `ray_read_mode`, `series_limit`, and all other `data`/`compute` settings.
- [architecture.md](./architecture.md) — how source reads feed the engine fan-out and cell execution loop.
- [output_schemas.md](./output_schemas.md) — the 5 registry tables and 11 analytical SQL views a run populates.
