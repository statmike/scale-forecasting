# Synthetic Data Generation & Seeding (`src/scale_forecasting/data_gen/`)

This subpackage provides a single deterministic time-series panel generator with dual univariate and multivariate capabilities. The same math runs locally in memory for tests and [`playground`](../playground/README.md), and at 100- to 100,000-series scale on Dataproc Serverless to seed both BigLake Apache Iceberg and Native BigQuery tables.

```mermaid
flowchart TD
    spec["GenConfig<br/>history (1460) · freq ('D')<br/>holidays · with_exog · with_hierarchy"]

    subgraph gen["Deterministic Generator (generator.py)"]
        arch["5 Series Archetypes (i % 5)<br/>smooth_seasonal · intermittent<br/>trending · promo_spiky · noisy"]
        cov["Dual Schema Mode<br/>Univariate (5 cols) or<br/>3-Tier Covariates + Hierarchy (10 cols)"]
        arch --> cov
    end

    subgraph execution["Execution Surfaces"]
        local["Local In-Memory<br/>samples.py · generate_panel()<br/>playground & unit tests"]
        driver["Driver BigQuery Load<br/>seed_spark.py --driver-load<br/>(Fast 100-series seeding)"]
        spark["Distributed Spark Batch<br/>seed_spark.py (Dataproc)<br/>(100,000-series parallel seed)"]
    end

    subgraph sinks["Dual-Format BigQuery Storage"]
        uni[("Univariate Tables (5 cols)<br/>source_series_iceberg<br/>source_series_native")]
        multi[("Covariate + Hierarchy (10 cols)<br/>source_series_covariates_iceberg<br/>source_series_covariates_native")]
    end

    spec --> arch
    cov --> local & driver & spark
    driver & spark -->|"Default"| uni
    driver & spark -->|"--include-covariates"| multi
```

---

## Approach, Methodology & Why It Tests Everything

1. **Partition-Invariant Determinism (`(master_seed, series_index)`):**
   Every series `i` draws parameters from an independent NumPy Random Number Generator (RNG) seeded by `np.random.default_rng([master_seed, i])`. As a result:
   - Series `s_000007` is byte-for-byte identical whether generated alone locally, inside a 3-series notebook sample, or across 512 Spark partitions in a 100,000-series cloud job.
   - Subsetting with `data.series_limit: k` yields an exact prefix of the 100,000-series dataset.
   - Dedicated child RNG streams ensure enabling `with_hierarchy=True` leaves univariate `y` unchanged and `with_exog=False` preserves exact baseline values.

2. **Five Diverse Series Archetypes (`ARCHETYPES[i % 5]`):**
   Each series combines `base + trend + seasonality + country holidays + AR(1) colored noise` so different model families win on different fleet slices:
   - **`smooth_seasonal`:** Strong weekly and annual harmonics with low Autoregressive Order 1 (AR(1)) noise favoring exponential smoothing and harmonic models (`theta`, `auto_theta`, `holtwinters`, `autoets`, `tbats`, `fft`).
   - **`intermittent`:** Low baseline with 60% zero-inflation exercising `croston`, zero-safe metrics — Weighted Absolute Percentage Error (WAPE), Mean Arctangent Absolute Percentage Error (MAAPE), Mean Absolute Scaled Error (MASE), Root Mean Squared Scaled Error (RMSSE) — and Box-Cox positivity guards.
   - **`trending`:** Steep positive drift with a 15% structural level-shift probability exercising `naive_drift`, `kalman`, `ucm`, and `features.level_shift`.
   - **`promo_spiky`:** Seasonal baseline with promotional multipliers and holiday lifts exercising tree models (`xgboost`, `lightgbm`, `catboost`, `random_forest`, `regression_lags`) and exogenous regressors (`sarimax`, `prophet`, `arima_plus`).
   - **`noisy`:** High AR(1) persistence and wide innovation variance exercising global neural models (`tide`, `tft`, `tsmixer`, `patchtst`, `neuralprophet`), conformal interval calibration, and Non-Negative Least Squares (NNLS), Ridge, or XGBoost ensembles.

3. **Univariate Default + Three-Tier Covariates & Hierarchy:**
   - **Univariate mode (`with_exog=False, with_hierarchy=False`):** Emits 5 columns (`ts_id, ds, y, archetype, is_holiday`).
   - **Multivariate + Hierarchy mode (`--include-covariates`):** Emits 10 columns across a 3-level tree (`__total__` $\rightarrow$ 4 `region`s $\rightarrow$ 12 `region × category` cells $\rightarrow$ `ts_id`) where static (`region`, `category`), known-future (`is_holiday`, `promo_flag`, `price_index`), and historical-only (`temperature`) covariates all inject realistic causal signal into `y`.

---

## Modules in This Subpackage

These four files separate pure NumPy generation and local sample helpers from the cloud PySpark seeding CLI:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public subpackage facade exposing pure generator helpers alongside the Spark seed shell. |
| [`generator.py`](./generator.py) | Pure, deterministic NumPy/pandas panel generator (`GenConfig`, `generate_partition`, `generate_panel`, `is_holiday_flags`) with zero cloud dependencies. |
| [`samples.py`](./samples.py) | Deterministic synthetic sample panel builders shared by `playground` and `workbench` offline workflows. |
| [`seed_spark.py`](./seed_spark.py) | Cloud seeding entrypoint supporting distributed Dataproc Serverless PySpark and fast driver-side BigQuery loads (`--driver-load`) into Iceberg and Native tables. |

---

## How to Generate Data

### 1. Local In-Memory Generation (Python SDK / Playground)

```python
from scale_forecasting import playground
from scale_forecasting.data_gen.generator import GenConfig, generate_panel

# Quick sample via playground (univariate or with 3-tier covariates + hierarchy)
df_uni = playground.sample_data(n_series=3, history=730)
df_cov = playground.sample_data(n_series=12, history=730, with_exog=True, with_hierarchy=True)

# Direct generator control via GenConfig
cfg = GenConfig(history=1460, freq="D", holidays=("US",), with_exog=True, with_hierarchy=True)
panel = generate_panel(100, cfg, seed=20260726)
```

### 2. Seeding BigQuery & Iceberg Tables (`seed_spark.py`)

```bash
# Fast driver-side seed of the 100-series covariate + hierarchy tables (both Iceberg and Native)
uv run python -m scale_forecasting.data_gen.seed_spark \
  --n-series 100 --include-covariates --driver-load

# Distributed PySpark seed (e.g., 100,000 series across Spark partitions)
uv run python -m scale_forecasting.data_gen.seed_spark \
  --n-series 100000 --variant both
```

### 3. Automated Terraform Deployment Seeding

The 100,000-series cloud dataset (`source_series_iceberg` and `source_series_native`) seeds automatically during initial deployment (`run_seed = true` in `terraform/main/modules/seed/`). To re-seed at another scale, update `seed_num_series` and `seed_run_label` in `terraform/main/terraform.tfvars` and run `terraform apply`.
