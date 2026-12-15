# Runtime Probes & Reconciliation (`src/scale_forecasting/probes/`)

Because `run_jobs` and `run_registry` rows are written by the launching driver and workers, an abrupt crash, VM preemption, or network partition can leave a registry row stuck in `RUNNING` or `EMITTED` after the cloud job has finished or vanished. This subpackage compares what BigQuery recorded against what all live Google Cloud runtimes report right now, then drives preview-first `cancel` and `settle` repairs.

```mermaid
flowchart TD
    reg[("1. BigQuery Registry<br/>run_registry · run_jobs<br/>forecast_metadata")]
    rt["1. Live Cloud Runtimes<br/>spark_ray · vertex · compute<br/>bigquery probes (runtimes.py)"]

    rec["2. Reconciler (reconcile.py)<br/>Compare registry state & cell tallies<br/>against live platform status"]

    subgraph verdicts["3. Per-Family JobVerdict (vocabulary.py)"]
        v1["RUNNING_CONFIRMED<br/>COMPLETE_CONFIRMED"]
        v2["STALE_REGISTRY<br/>(finished, row still RUNNING)"]
        v3["LOST · NEVER_LAUNCHED<br/>AWAITING_CAPACITY"]
    end

    subgraph actions["4. Safe Operator Actions (Preview Default)"]
        can["cancel.py<br/>Stop live jobs & clusters,<br/>stamp CANCELLED / PARTIAL"]
        set["settle.py<br/>Stamp terminal rows for dead jobs,<br/>close run header"]
    end

    reg & rt --> rec
    rec --> v1 & v2 & v3
    v1 & v2 & v3 --> can & set
```

---

## Modules in This Subpackage

These ten modules separate shared status vocabularies and per-runtime cloud probes from reconciliation and operator actions:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting `probe_run`, `cancel_run`, `settle_run`, and verdict vocabularies. |
| [`vocabulary.py`](./vocabulary.py) | Pure enums and dataclasses (`RuntimeState`, `JobVerdict`, `ProbeEntry`, `ProbeReport`, `CancelPlan`, `SettlePlan`) shared across probes. |
| [`runtimes.py`](./runtimes.py) | Dispatches runtime probes across all **7 runtimes** and normalizes cloud API responses into `ProbeObservation` objects without raising on missing jobs. |
| [`spark_ray_probes.py`](./spark_ray_probes.py) | Live status probes for Dataproc Serverless batches, Dataproc Compute Engine (GCE) clusters, and Ray on Vertex AI. |
| [`vertex_probes.py`](./vertex_probes.py) | Live status probes for Vertex AI `CustomJob` and Vertex AI AutoML `PipelineJob` executions. |
| [`compute_probes.py`](./compute_probes.py) | Live status probes for GCE Single-VMs and Google Kubernetes Engine (GKE) Jobs. |
| [`bigquery_probe.py`](./bigquery_probe.py) | Prefix-scoped BigQuery job probe tracking native `arima_plus` and `timesfm` query executions. |
| [`reconcile.py`](./reconcile.py) | Fuses `run_jobs` rows, cell tallies (`n_done / n_expected`), quiet windows, and live observations into a `ProbeReport`. |
| [`cancel.py`](./cancel.py) | Preview-by-default run cancellation (`Forecaster.cancel()`, `--cancel`) that stops live jobs/clusters/VMs/pods and preserves completed buckets as `PARTIAL`. |
| [`settle.py`](./settle.py) | Preview-by-default run settling (`Forecaster.settle()`, `--settle`) that closes dead jobs without touching `RUNNING_CONFIRMED` work. |

---

## Usage Examples

```python
from scale_forecasting import Forecaster

fc = Forecaster.from_run_id("my-run-a1b2c3d4e5f6")

# 1. Read-only reconciliation against live runtimes
report = fc.probe()
print(report)

# 2. Settle stale or lost jobs (preview first, then execute)
print(fc.settle(execute=False))
fc.settle(execute=True)

# 3. Cancel an in-flight run while retaining completed cells
print(fc.cancel(execute=False))
fc.cancel(execute=True)
```
