# Writing results — one write path, both table formats

A large forecasting run generates millions of rows — per-cell metrics, horizon forecasts, Out-of-Fold (OOF) backtest actuals, and job telemetry — across dozens of parallel workers. This guide explains **how** those rows reach BigQuery and **why** every engine funnels through one deliberately engineered **BigQuery Storage Write API** path.

For the exact columns of every table and view, see [output_schemas.md](./output_schemas.md). For the companion read path, see [reading_source_data.md](./reading_source_data.md).

The diagram below traces results from every worker and driver through `write_cells` into the registry tables and analytical views.

```mermaid
flowchart TD
    subgraph Writers["1. Engine Workers &amp; Drivers"]
        direction TB
        W_PY["Python Engine Workers<br/>Spark Executor · Ray Task ·<br/>Vertex / GCE / GKE Worker"]
        W_DRV["Managed &amp; Ensemble Drivers<br/>Vertex AutoML · BigQuery-Native ·<br/>Ensembler (ensemble_run)"]
        W_PY --> W_DRV
    end

    Cells["2. Unified Result Writer<br/>registry.cells.write_cells<br/>(CellResult batch -> Proto Default Stream)"]

    Tables["3. BigQuery Registry Tables<br/>Storage Write API + Backoff<br/>forecast_metadata · forecast_predictions ·<br/>backtest_oof"]

    Views["4. 11 Analytical SQL Views<br/>QUALIFY ROW_NUMBER() = 1 Dedupe-on-Read<br/>5 Core Operational + 6 Diagnostic &amp; S&amp;OP Views"]

    Writers --> Cells --> Tables --> Views
```

---

## The headline: one write path for both table formats

The BigQuery **Storage Write API** appends rows to **both** native BigQuery tables **and** BigQuery-managed Apache Iceberg tables through the exact same client and protobuf stream. That gives `scale-forecasting` a single result writer with no separate Iceberg output path to maintain.

The five registry tables themselves are always **native** BigQuery tables so fields such as `raw_config`, `quantiles`, `best_params`, and `explanations` use the native `JSON` column type and reseeds stay a clean truncate (see [output_schemas.md](./output_schemas.md)). Even if a downstream table uses Iceberg, the same Storage Write API code writes to it unchanged.

---

## How results are written

Every runtime — Spark, Ray, Vertex AI `CustomJob`, Compute Engine (GCE) Single-VM, Google Kubernetes Engine (GKE), Vertex AI AutoML (`vertex_automl`), and BigQuery-native — routes output through one helper, `registry.cells.write_cells`:

- **Workers stream batches, not per-row RPCs:** Each fitted cell returns a `CellResult` in memory. The worker hands a batch of cells to `write_cells`, which protobuf-encodes the rows and streams them to the Storage Write API default stream — so write throughput scales with compute rather than a central tracking server's request rate.
- **Executor-side bulk writes per partition:** Spark group-runners, Ray chunk-runners, and Vertex/GCE/GKE workers each call `write_cells` directly from the worker process. Predictions never collect back through a single driver bottleneck.
- **Streaming appends, not `INSERT` or load jobs:** The default-stream Storage Write API avoids both slow row-by-row `INSERT` statements and BigQuery's daily per-table load-job quota.
- **BigQuery-native models use the same encoder:** Even though `arima_plus` and `timesfm` train and forecast inside BigQuery, their metrics and predictions pass through `write_cells` so every engine shares one schema and write contract.

---

## Idempotency: append-only + dedupe-on-read

Writes are strictly **append-only**, and all 11 analytical views **deduplicate on read**. Each view keeps only the latest row per logical key (`QUALIFY ROW_NUMBER() OVER (PARTITION BY ... ORDER BY created_at DESC) = 1`), and leaderboard rollups deduplicate at cell grain before aggregating.

This design keeps both task retries and explicit re-runs safe:

- A retried worker task that re-appends its cells never corrupts metrics because the views collapse duplicate rows automatically.
- A `--force` re-run under the same `run_id` appends fresh rows cleanly, and every view returns the latest row per cell.

Dedupe-on-read is a **permanent** architectural guarantee rather than a workaround. Exactly-once streaming would eliminate worker-retry duplicates, but it cannot reconcile two intentional `--force` runs sharing one `run_id` — so view-side deduplication is necessary either way. Because the tables cluster by `run_id`, per-run deduplication prunes tightly and stays inexpensive.

---

## Why not the framework-native sinks

Built-in Spark and Ray BigQuery connectors look simpler at small scale, but each hits a hard scaling or maintenance limit. The table below explains why `scale-forecasting` keeps its unified Storage Write API path instead.

| Alternative | Why it regresses at scale |
| :--- | :--- |
| Ray `Dataset.write_bigquery` | Writes through BigQuery **load jobs**, which hit daily per-table job quotas under wide task fan-out. The Storage Write API has no load-job quota cap. |
| Ray `Dataset.write_iceberg` | Experimental/append-only on the pinned Ray version, adding a second dependency and code path without beating the Storage Write API. |
| Spark `df.writeStream.format("bigquery")` | Forces driver-side collection or structured-streaming checkpoint management, undoing simple executor-side per-partition writes. |

Every alternative would also introduce a second framework- or format-specific sink, breaking the single-writer contract shared across all 7 runtimes.

---

## See also

- [output_schemas.md](./output_schemas.md) — column-by-column reference for all 5 registry tables and 11 analytical SQL views.
- [reading_source_data.md](./reading_source_data.md) — the companion read path (BigQuery Storage Read API + Apache Arrow).
- [architecture.md](./architecture.md) — where `write_cells` fits in the overall execution pipeline.
