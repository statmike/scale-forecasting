# Execution Engines (`src/scale_forecasting/engines/`)

This subpackage implements the five execution engines spanning all **7 cloud runtimes**: Dataproc Spark, Ray on Vertex AI and Google Kubernetes Engine (GKE), Vertex AI `CustomJob` / Compute Engine (GCE) Single-VM / GKE Indexed Jobs, Vertex AI AutoML Tabular Workflows, and BigQuery SQL Native.

All Python engines invoke the exact same per-series contract — [`worker.run_cell()`](../worker/__init__.py) and [`worker.run_panel_model()`](../worker/__init__.py) — streaming completed buckets incrementally to BigQuery so partial progress survives interruptions. Managed engines compile `RunConfig` into Kubeflow Pipelines (KFP) v2 workflows or BigQuery ML SQL and land results into the same registry tables.

```mermaid
flowchart TD
    src[("1. Source Series Table<br/>Iceberg or Native BigQuery<br/>(Snapshot-pinned at run start)")]

    py_in["2. Python Engine Dispatch<br/>(Shared worker.run_cell contract)"]
    aml["2. Vertex AI AutoML<br/>automl_engine.py · automl/<br/>KFP v2 Workflows & 21 metrics"]
    bq["2. BigQuery SQL Native<br/>bigquery_engine.py · bq_sql/<br/>ARIMA_PLUS · XREG · TimesFM"]

    subgraph py_engines["3. Python Compute Engines"]
        spark["Spark Engine<br/>spark_explode.py · spark_io.py<br/>Arrow + applyInPandas"]
        ray["Ray Engine<br/>ray_engine.py · ray/ · ray_io.py<br/>Storage Read + @ray.remote"]
        vtx["Vertex, GCE & GKE Engine<br/>vertex_engine.py · vertex/<br/>Shard pushdown + LPT threads"]
    end

    cell["4. worker.run_cell / run_panel_model<br/>Fit · backtest · calibrate · reconcile"]

    reg[("5. BigQuery Run Registry<br/>forecast_metadata · predictions · oof")]

    src --> py_in & aml & bq
    py_in --> spark & ray & vtx
    spark & ray & vtx --> cell
    cell & aml & bq --> reg
```

---

## Modules & Internal Subpackages

The top-level facades and four internal subpackages below map each cloud engine to its data-reading, scheduling, and writeback responsibilities:

| File / Subpackage | Engine | Role |
| :--- | :--- | :--- |
| [`__init__.py`](./__init__.py) | Shared | Exposes the uniform `run(cfg)` engine contract across all runtimes. |
| [`spark_explode.py`](./spark_explode.py) | Spark | Profiles workloads, runs fleet-wide Hyperparameter Optimization (HPO), packs cost-weighted cell buckets, fans out via `applyInPandas`, and streams each bucket to BigQuery. |
| [`spark_io.py`](./spark_io.py) | Spark | Provides snapshot-pinned BigQuery Spark reads and User-Defined Function (UDF) factories (`make_group_runner`, `make_chunk_runner`) for direct Spark scripts. |
| [`ray_engine.py`](./ray_engine.py) | Ray | Runs Ray on Vertex AI or GKE: runs GPU memory calibration (`gpu_fraction="auto"`), shards cost-weighted chunks, dispatches `@ray.remote` tasks, and harvests completed chunks via `ray.wait`. |
| [`ray_io.py`](./ray_io.py) & [`ray/`](./ray/__init__.py) | Ray | Storage Read API loaders (`driver_collect` / `ray_data`), cluster pool sizing (`cluster_plan.py`), GPU calibration (`gpu_calibration.py`), hardware catalog, and chunking (`chunking.py`). |
| [`vertex_engine.py`](./vertex_engine.py) & [`vertex/`](./vertex/__init__.py) | Vertex / GCE / GKE | Runs `CustomJob`, GCE Single-VM, and GKE Indexed Jobs with per-model GPU pod expansion, Storage Read `ts_id` sharding, Longest Processing Time (LPT) scheduling, and Cloud Storage pool barriers. |
| [`automl_engine.py`](./automl_engine.py) & [`automl/`](./automl/__init__.py) | Vertex AI AutoML | Compiles and runs Vertex AI Tabular Workflows or `AutoMLForecastingTrainingJob` (`vertex_l2l`, `vertex_tide`, `vertex_tft`, `vertex_seq2seq`), harvests two-tier explanations, and scores all **21 metrics**. |
| [`bigquery_engine.py`](./bigquery_engine.py) | BigQuery | Executes `arima_plus`, `arima_plus_xreg`, and `timesfm` inside BigQuery, runs SQL backtest folds, calibrates conformal intervals, scores all **21 metrics**, and writes registry rows. |
| [`bigquery_sql.py`](./bigquery_sql.py) & [`bq_sql/`](./bq_sql/__init__.py) | BigQuery | Pure zero-I/O SQL renderers for `CREATE OR REPLACE MODEL`, `ML.FORECAST`, `ML.EXPLAIN_FORECAST`, `AI.FORECAST`, and backtest evaluation (snapshot-tested in [`test_bigquery_sql.py`](../../../tests/unit/test_bigquery_sql.py)). |
| [`bigquery_names.py`](./bigquery_names.py) | BigQuery | Deterministic BigQuery ML model naming (`sf_model_<run_id>_<model>[_f<fold>]`) and reverse-matching used by [`registry/ops.py`](../registry/ops.py) during cleanup. |

---

## Key Design Patterns

- **Cost-Weighted Cell Bucketing & Salvage:** Python engines weight `(series, model)` cells using profiled cost (`profiling/cost.py`) and commit each bucket to BigQuery as it finishes, so cancelled or preempted jobs retain completed work (`PARTIAL` status) for surgical repair via `--retry`.
- **Snapshot Pinning Across Engines:** Before launching jobs, [`main.py`](../main.py) pins one `snapshot_epoch_ms` timestamp so parallel Spark, Ray, Vertex, GCE, GKE, AutoML, and BigQuery jobs read identical `FOR SYSTEM_TIME AS OF` rows.
