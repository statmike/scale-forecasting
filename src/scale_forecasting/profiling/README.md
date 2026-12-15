# Workload Profiling & Cost Estimation (`src/scale_forecasting/profiling/`)

Forecasting models vary widely in resource footprint — from millisecond `naive_mean` fits to multi-second `sarimax` or `neuralprophet` backtests with Hyperparameter Optimization (HPO). This subpackage measures or resolves each model's per-cell CPU, memory, and wall-time profile (`WorkloadProfile`), predicts wall-clock duration and cloud cost across all **7 runtimes**, and supplies cost weights to balance distributed work chunks.

```mermaid
flowchart TD
    mode["1. compute.profile.source<br/>'auto' · 'baseline' · 'measure' · {run_id}"]

    subgraph sources["2. Profile Resolution (source.py)"]
        base["baseline.py<br/>Curated CPU, RAM, VRAM<br/>& wall-time priors"]
        meas["measure.py · sampling.py<br/>Stratified single-thread fits<br/>(process_probes.py)"]
        prior["Prior Run Lookup<br/>Match workload_signature<br/>(signature.py)"]
    end

    stats["3. stats.py · numeric.py<br/>Aggregate p50/p90 wall time,<br/>peak RSS delta & VRAM"]

    subgraph consumers["4. Downstream Consumers"]
        cost["cost.py<br/>Cost-weighted bucketing<br/>& LPT ordering"]
        dur["duration*.py<br/>7-runtime wall-clock<br/>& cloud cost predictor"]
        res["resources/<br/>TaskSlot & fleet sizing<br/>for all runtimes"]
    end

    mode --> base & meas & prior
    base & meas & prior --> stats
    stats --> cost & dur & res
```

---

## Modules in This Subpackage

The 15 modules below separate low-level telemetry probes and stratified sampling from profile resolution, cost bucketing, and 7-runtime duration prediction:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting workload profiling, sampling, signature hashing, cost weights, and duration prediction. |
| [`baseline.py`](./baseline.py) | Built-in empirical priors (`BASELINE_PROFILES`) for registered Python models, scaled dynamically by backtest folds and HPO trials. |
| [`sampling.py`](./sampling.py) | Selects a deterministic, length-stratified series sample so profiling and fleet-wide HPO represent short, medium, and long series evenly. |
| [`process_probes.py`](./process_probes.py) | Layer-0 OS and CUDA telemetry readers capturing CPU time, peak Resident Set Size (RSS) deltas, and GPU memory. |
| [`measure.py`](./measure.py) | Runs instrumented `worker.run_cell()` fits with Basic Linear Algebra Subprograms (BLAS) thread pools pinned to 1 (`OMP_NUM_THREADS=1`). |
| [`stats.py`](./stats.py) | Aggregates raw series statistics and per-cell measurements into `ModelProfile` and `WorkloadProfile` summaries. |
| [`signature.py`](./signature.py) | Hashes cost-affecting config fields (`models`, `horizon`, `backtest`, `features`, `hpo`) into `workload_signature` for safe prior-run reuse. |
| [`source.py`](./source.py) | Orchestrates `resolve_workload_profile()` across `baseline`, live `measure`, and registry lookup modes. |
| [`cost.py`](./cost.py) | Translates profiles into per-model weights for Longest Processing Time (LPT) scheduling and balanced Spark/Ray chunks. |
| [`numeric.py`](./numeric.py) | Absence-aware finite-float coercion (`clean_float`, `positive_or_none`) keeping missing values distinct from `0` in BigQuery JSON. |
| [`duration.py`](./duration.py) | Backward-compatible facade for the 7-runtime wall-clock duration and cloud cost predictor. |
| [`duration_priors.py`](./duration_priors.py) | Immutable provisioning times, per-model fit rates, and Google Cloud unit pricing priors. |
| [`duration_pricing.py`](./duration_pricing.py) | Duration dataclasses, Compute Engine (GCE) machine and GPU Stock Keeping Unit (SKU) resolution (`T4`, `L4`, `A100`, `A100_80GB`), and family cost math. |
| [`duration_predictor.py`](./duration_predictor.py) | Parametric 7-runtime critical-path duration and cost predictor ($T_{\text{provision}} + T_{\text{execute}} + T_{\text{ensemble}}$). |
| [`duration_calibration.py`](./duration_calibration.py) | Calibrates duration priors empirically from historical registry DataFrames or live BigQuery `run_jobs` tables. |
