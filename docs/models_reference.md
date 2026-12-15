# Models & ensembles reference

Picking the right forecasting model rarely comes down to a single algorithm. Retail, supply chain, and capacity panels mix smooth seasonal series, intermittent demand, price-sensitive promotions, and short-history launches—so running multiple model families side by side gives you an honest, evidence-based winner.

`scale-forecasting` ships **37 built-in forecasting models** (31 Python models, 4 Vertex AI AutoML models, and 2 BigQuery-native SQL models), **8 ensemble blending and stacking strategies**, **9 hierarchical and temporal forecast reconciliation methods**, and **31 composable `<model>@<tag>` variant modifiers**. Every model implements the [`BaseModel`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/models/base_model.py) contract in its own module under [`src/scale_forecasting/models/`](https://github.com/statmike/scale-forecasting/tree/main/src/scale_forecasting/models) and registers itself at import time.

When you submit a run, the orchestrator groups your requested models by **`family`** (`statistical`, `ml`, `deep_learning`, `automl`, and `native`) and dispatches each family to its own compute runtime in parallel. Fast CPU families finish and shut down immediately instead of waiting on GPU or managed AutoML jobs.

```mermaid
flowchart TD
    Base["BaseModel Plugin Contract (base_model.py)<br/>fit / fit_panel · search_space · recondition · explain"]

    subgraph Stat["1. statistical (18 — CPU)"]
        S1["Baselines & Intermittent (6)<br/>naive_mean · naive_seasonal · naive_drift<br/>naive_moving_average · croston · fft"]
        S2["Smoothing & Decomp (7)<br/>theta · auto_theta · holtwinters<br/>autoets · auto_ces · tbats · stl_bagging"]
        S3["ARIMA & State-Space (5)<br/>auto_arima · sarimax · ucm · kalman · prophet"]
        S1 --> S2 --> S3
    end

    subgraph ML_DL["2–3. ml (5) & deep_learning (8)"]
        M1["ml (5 — Trees & Linear)<br/>regression_lags · random_forest<br/>lightgbm · xgboost · catboost"]
        D1["PyTorch Global/Hybrid (5)<br/>neuralprophet · tide · tft<br/>tsmixer · patchtst"]
        D2["Open-Weight Foundation (3)<br/>chronos_bolt · chronos2 · timesfm_torch"]
        M1 --> D1 --> D2
    end

    subgraph Managed["4–5. automl (4) & native (2)"]
        A1["automl (4 — Vertex AI)<br/>vertex_l2l · vertex_tide<br/>vertex_tft · vertex_seq2seq"]
        N1["native (2 — BigQuery SQL)<br/>arima_plus (ARIMA_PLUS / ARIMA_PLUS_XREG)<br/>timesfm (AI.FORECAST)"]
        A1 --> N1
    end

    Tags["31 Composable @tag Modifiers (config.py)<br/>@local · @global · @hybrid · @similarity_global<br/>@direct · @recursive · @univariate .. @cov_all<br/>@transform_log1p / boxcox / clr / ilr · @monotone · @aci"]
    Rec["9 Reconciliation Methods (Spatial + THieF)<br/>bottom_up · top_down · middle_out · ols<br/>wls_struct · wls_var · mint_shrink<br/>mint_nonneg · cross_temporal_mint"]
    Ens["8 Ensemble Strategies (ensembler.py)<br/>mean · median · inverse_error · champion<br/>horizon_specialist · nnls · ridge · xgb<br/>(+ top_k · parsimony_margin)"]

    Base --> S1 & M1 & A1
    S3 & D2 & N1 --> Tags --> Rec & Ens

    classDef config fill:#FEF7E0,stroke:#F9AB00,stroke-width:2px,color:#7A5A00
    classDef route fill:#FCE8E6,stroke:#EA4335,stroke-width:2px,color:#A50E0E
    classDef compute fill:#E6F4EA,stroke:#34A853,stroke-width:2px,color:#0D652D
    classDef decision fill:#E4F7FB,stroke:#12B5CB,stroke-width:2px,color:#005A66
    class Base,Tags config
    class A1,N1 route
    class S1,S2,S3,M1,D1,D2 compute
    class Rec,Ens decision
```

---

## Complete model catalog

Every model declares its capabilities on [`BaseModel`](./api/models_base_model.md) so preflight validation, feature routing, and backtesting behave consistently across engines. Specifically, each class advertises its upstream package (`package`, `package_url`), execution family, three-tier covariate flags (`supports_future_covariates`, `supports_past_covariates`, `supports_static_covariates`), two-tier explainability (`supports_explainability`), training modes (`local`, `global`, `hybrid`), reconciliation support, and fast state updates (`supports_recondition` for `expanding_frozen` backtesting).

The catalog below summarizes all **37 models** by family, runtime, covariate support, explainability, and methodology:

| Model | Family | Runtime | Upstream Package | Univariate | Covariates (`Future` / `Past` / `Static`) | Explainability (`attributions_df`) | Training Modes | Reconciliation | Native Intervals | Frozen Origin (`recondition`) | Methodology & Summary |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **`naive_mean`** | `statistical` | Python | [`numpy`](https://numpy.org/) | Yes | No / No / No | Structural | `local` | All 9 | No | No | Constant forecast equal to the training sample mean with empirical residual intervals. |
| **`naive_seasonal`** | `statistical` | Python | [`numpy`](https://numpy.org/) | Yes | No / No / No | Structural | `local` | All 9 | No | Yes | Repeats the final observed seasonal cycle (`m` derived from `data.freq`). |
| **`naive_drift`** | `statistical` | Python | [`numpy`](https://numpy.org/) | Yes | No / No / No | Structural | `local` | All 9 | No | Yes | Linear trend extrapolation between the first and last training observations. |
| **`naive_moving_average`** | `statistical` | Python | [`numpy`](https://numpy.org/) | Yes | No / No / No | Structural | `local` | All 9 | No | Yes | Flat forecast equal to the mean of the trailing `window` observations. |
| **`croston`** | `statistical` | Python | [`numpy`](https://numpy.org/) | Yes | No / No / No | Structural | `local` | All 9 | No | Yes | Intermittent-demand decomposition (`classic`, `sba`, or `tsb` variant) for zero-heavy series. |
| **`fft`** | `statistical` | Python | [`scipy`](https://scipy.org/) | Yes | No / No / No | Structural | `local` | All 9 | No | No | Discrete Fourier Transform spectral extrapolation with polynomial trend detrending (`scipy.fft.rfft`). |
| **`theta`** | `statistical` | Python | [`statsmodels`](https://www.statsmodels.org/) | Yes | No / No / No | Structural | `local` | All 9 | Yes | No | Assimakopoulos-Nikolopoulos Theta decomposition (`statsmodels.tsa.forecasting.theta.ThetaModel`). |
| **`auto_theta`** | `statistical` | Python | [`statsforecast`](https://nixtlaverse.nixtla.io/statsforecast/) | Yes | No / No / No | Structural | `local` | All 9 | Yes | No | Automated Theta selection across Standard, Optimized (`OTM`), and Dynamic (`DSTM`, `DOTM`) variants (`AutoTheta`). |
| **`holtwinters`** | `statistical` | Python | [`statsmodels`](https://www.statsmodels.org/) | Yes | No / No / No | Structural | `local` | All 9 | No | Yes | Additive Holt-Winters seasonal exponential smoothing (`ExponentialSmoothing`). |
| **`autoets`** | `statistical` | Python | [`statsmodels`](https://www.statsmodels.org/) | Yes | No / No / No | Structural | `local` | All 9 | Yes | Yes | State-space Error-Trend-Seasonal model (`ETSModel`) with analytical prediction intervals. |
| **`auto_ces`** | `statistical` | Python | [`statsforecast`](https://nixtlaverse.nixtla.io/statsforecast/) | Yes | No / No / No | Structural | `local` | All 9 | Yes | No | Automated Complex Exponential Smoothing (`AutoCES`) across `"N"`, `"S"`, `"P"`, and `"F"` seasonality. |
| **`tbats`** | `statistical` | Python | [`statsforecast`](https://nixtlaverse.nixtla.io/statsforecast/) | Yes | No / No / No | Structural | `local` | All 9 | Yes | No | Trigonometric seasonality, Box-Cox transform, ARMA errors, Trend, and Seasonal components (`AutoTBATS`). |
| **`stl_bagging`** | `statistical` | Python | [`statsmodels`](https://www.statsmodels.org/) | Yes | No / No / No | Structural | `local` | All 9 | Yes | No | Bergmeir-Hyndman-Benítez STL decomposition with moving-block-bootstrapped ETS ensembles. |
| **`auto_arima`** | `statistical` | Python | [`statsforecast`](https://nixtlaverse.nixtla.io/statsforecast/) | Yes | Yes / Yes / No | Structural | `local` | All 9 | Yes | No | Hyndman-Khandakar stepwise AICc seasonal ARIMA order search (`AutoARIMA`) with exogenous regressors. |
| **`sarimax`** | `statistical` | Python | [`statsmodels`](https://www.statsmodels.org/) | Yes | Yes / Yes / No | Structural | `local` | All 9 | Yes | Yes | Seasonal ARIMA with exogenous regressors (`SARIMAX`) and analytical state-space intervals. |
| **`ucm`** | `statistical` | Python | [`statsmodels`](https://www.statsmodels.org/) | Yes | Yes / Yes / No | Structural | `local` | All 9 | Yes | Yes | Structural Unobserved Components state-space model (`UnobservedComponents`) with local linear trend. |
| **`kalman`** | `statistical` | Python | [`statsmodels`](https://www.statsmodels.org/) | Yes | Yes / Yes / No | Structural | `local` | All 9 | Yes | Yes | Linear Gaussian state-space Kalman filter (`UnobservedComponents`) with trigonometric seasonal harmonics. |
| **`prophet`** | `statistical` | Python | [`prophet`](https://facebook.github.io/prophet/) | Yes | Yes / Yes / No | Structural | `local` | All 9 | Yes | No | Piecewise linear/logistic trend, multi-period Fourier seasonality, holidays, and exogenous regressors. |
| **`regression_lags`** | `ml` | Python | [`scikit-learn`](https://scikit-learn.org/) | Yes | Yes / Yes / No | **Tier 1 + Tier 2** *(Linear)* | `local`, `@monotone` | All 9 | No | Yes | L2-regularized `Ridge` regression (`ridge_lags` alias) over recursive or direct target lags (`1, 2, 3, 7, 14, 28`), calendar features, `exog`, bounded `lsq_linear` sign constraints, and exact linear attributions. |
| **`random_forest`** | `ml` | Python | [`scikit-learn`](https://scikit-learn.org/) | Yes | Yes / Yes / No | **Tier 1 + Tier 2** *(Deviation)* | `local`, `@monotone` | All 9 | No | Yes | Bagged decision tree ensemble (`RandomForestRegressor`) over recursive or direct target lags, calendar features, `exog`, and native `monotonic_cst` sign constraints. |
| **`lightgbm`** | `ml` | Python | [`lightgbm`](https://lightgbm.readthedocs.io/) | Yes | Yes / Yes / No | **Tier 1 + Tier 2** *(TreeSHAP)* | `local`, `@monotone` | All 9 | No | Yes | Gradient-boosted decision trees (`LGBMRegressor`) over recursive or direct target lags, calendar features, `exog`, native `monotone_constraints`, and TreeSHAP attributions. |
| **`xgboost`** | `ml` | Python | [`xgboost`](https://xgboost.readthedocs.io/) | Yes | Yes / Yes / No | **Tier 1 + Tier 2** *(TreeSHAP)* | `local`, `@monotone` | All 9 | No | Yes | Histogram-based gradient-boosted trees (`XGBRegressor`) over recursive or direct target lags, calendar features, `exog`, native `monotone_constraints`, and TreeSHAP attributions. |
| **`catboost`** | `ml` | Python | [`catboost`](https://catboost.ai/) | Yes | Yes / Yes / No | **Tier 1 + Tier 2** *(ShapValues)* | `local`, `@monotone` | All 9 | No | Yes | Symmetric (oblivious) gradient-boosted trees (`CatBoostRegressor`) over recursive or direct target lags, calendar, `exog`, native `monotone_constraints`, and `ShapValues`. |
| **`neuralprophet`** | `deep_learning` | Python | [`neuralprophet`](https://neuralprophet.com/) | Yes | No / No / No | Structural | `local`, `global`, `hybrid` | All 9 + Global Panel | Yes | No | PyTorch AR-Net with piecewise trend, Fourier seasonality, and quantile heads (`0.1, 0.5, 0.9`). |
| **`tide`** | `deep_learning` | Python | [`neuralforecast`](https://nixtlaverse.nixtla.io/neuralforecast/) | Yes | Yes / Yes / Yes | Structural | `local`, `global` | All 9 + Global Panel | Yes | No | Time-series Dense Encoder (`TiDE`, Das et al. 2023) with future, past, and static covariates and `MQLoss` quantiles. |
| **`tft`** | `deep_learning` | Python | [`neuralforecast`](https://nixtlaverse.nixtla.io/neuralforecast/) | Yes | Yes / Yes / Yes | Structural | `local`, `global` | All 9 + Global Panel | Yes | No | Temporal Fusion Transformer (`TFT`, Lim et al. 2021) with variable selection networks and interpretable multi-head attention. |
| **`tsmixer`** | `deep_learning` | Python | [`neuralforecast`](https://nixtlaverse.nixtla.io/neuralforecast/) | Yes | Yes / Yes / Yes | Structural | `local`, `global` | All 9 + Global Panel | Yes | No | All-MLP time- and feature-mixing network (`TSMixerx`, Chen et al. 2023) with future, past, and static covariates. |
| **`patchtst`** | `deep_learning` | Python | [`neuralforecast`](https://nixtlaverse.nixtla.io/neuralforecast/) | Yes | No / No / No | Structural | `local`, `global` | All 9 + Global Panel | Yes | No | Channel-independent subseries-patch Transformer (`PatchTST`, Nie et al. 2023) with `MQLoss` quantile heads. |
| **`chronos_bolt`** | `deep_learning` | Python | [`chronos-forecasting`](https://github.com/amazon-science/chronos-forecasting) | Yes | No / No / No | Structural | `local`, `global` | All 9 + Global Panel | Yes | Yes | Amazon Chronos-Bolt zero-shot patch-based T5 foundation model (`amazon/chronos-bolt-base` default, `small` / `mini` / `tiny` selectable) with native decile heads. |
| **`chronos2`** | `deep_learning` | Python | [`chronos-forecasting`](https://github.com/amazon-science/chronos-forecasting) | Yes | Yes / Yes / Yes | Structural | `local`, `global` | All 9 + Global Panel | Yes | Yes | Amazon Chronos-2 zero-shot foundation model (`amazon/chronos-2`) with group attention across future, past, and static covariates and panel `cross_learning`. |
| **`timesfm_torch`** | `deep_learning` | Python | [`timesfm`](https://github.com/google-research/timesfm) | Yes | Yes / Yes / Yes | Structural | `local`, `global` | All 9 + Global Panel | Yes | Yes | Google Research open-weight PyTorch `TimesFM 3.0` (`google/timesfm-3.0-pytorch` default with native Variate Attention over covariates) and `TimesFM 2.5` (`version="2.5"` / `@v2.5`). |
| **`vertex_l2l`** | `automl` | Vertex AutoML | [`google-cloud-pipeline-components`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/tabular-data/tabular-workflows/forecasting) | Yes | Yes / Yes / Yes | **Tier 1 + Tier 2** *(Vertex Baseline)* | `global` | All 9 + Global Panel | Yes | No | Managed Vertex AI AutoML / Learn-to-Learn neural architecture search & ensemble with reusable Stage-1 Hyperparameter Optimization (HPO) and explainability. |
| **`vertex_tide`** | `automl` | Vertex AutoML | [`google-cloud-pipeline-components`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/tabular-data/tabular-workflows/forecasting) | Yes | Yes / Yes / Yes | **Tier 1 + Tier 2** *(Vertex Baseline)* | `global` | All 9 + Global Panel | Yes | No | Managed Vertex AI Time-series Dense Encoder (`TiDE`) Tabular Workflow with reusable Stage-1 HPO and explainability. |
| **`vertex_tft`** | `automl` | Vertex AutoML | [`google-cloud-pipeline-components`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/tabular-data/tabular-workflows/forecasting) | Yes | Yes / Yes / Yes | **Tier 1 + Tier 2** *(Vertex Baseline)* | `global` | All 9 + Global Panel | Yes | No | Managed Vertex AI Temporal Fusion Transformer (`TFT`) Tabular Workflow with attention & baseline attributions. |
| **`vertex_seq2seq`** | `automl` | Vertex AutoML | [`google-cloud-pipeline-components`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/tabular-data/tabular-workflows/forecasting) | Yes | Yes / Yes / Yes | **Tier 1 + Tier 2** *(Vertex Baseline)* | `global` | All 9 + Global Panel | Yes | No | Managed Vertex AI Sequence-to-Sequence (`Seq2Seq+`) encoder-decoder Tabular Workflow with two-tier explainability. |
| **`arima_plus`** *(+ `arima_plus_xreg`)* | `native` | BigQuery | [`bigquery-ml`](https://cloud.google.com/bigquery/docs/bqml-introduction) | Yes | Yes / No / No | **Tier 1 + Tier 2** *(ML.EXPLAIN_FORECAST)* | `local` | N/A (SQL) | Yes | No | Runs BigQuery ML `ARIMA_PLUS` when univariate and upgrades automatically to **`ARIMA_PLUS_XREG`** when `future_covariates` are configured (or when written as `arima_plus_xreg` / `arima_plus@xreg`), with custom country holidays, `ML.EXPLAIN_FORECAST` attributions, and `ML.ARIMA_EVALUATE` / `ML.ARIMA_COEFFICIENTS` diagnostics. |
| **`timesfm`** | `native` | BigQuery | [`bigquery-ml`](https://cloud.google.com/bigquery/docs/bqml-introduction) | Yes | Yes / Yes / No | Structural | `local` (zero-shot) | N/A (SQL) | Yes | No | Zero-shot foundation-model forecasting via BigQuery `AI.FORECAST` (`bq_timesfm` alias; `TimesFM 2.0`, `TimesFM 2.5` univariate default, or `TimesFM 3.0` with `future_covariates` and `past_covariates` via `target_cols => ['y']`) plus `AI.DETECT_ANOMALIES`. |

### Covariate tiers & mixed-model fallback policy

Not every model accepts external drivers, yet you often want to benchmark univariate baselines against covariate-rich models in the same run. `scale-forecasting` solves this by separating external features into three tiers and enforcing an explicit fallback policy:

- **Univariate-only runs** require no `features` covariate fields (`future_covariates: []`, `past_covariates: []`, `static_covariates: []`, `exog: []`). All 37 models support univariate forecasting.
- **Three covariate tiers** when configured under `features`:
  - **`future_covariates`** (`exog` alias): known across both history and the forecast horizon (such as promotions, scheduled prices, and calendar events). Supported by 21 models (`auto_arima`, `sarimax`, `ucm`, `kalman`, `prophet`, all 5 `ml` models, `tide`, `tft`, `tsmixer`, `chronos2`, `timesfm_torch`, all 4 `automl` models, `arima_plus` via `ARIMA_PLUS_XREG`, and `timesfm` via `TimesFM 3.0`).
  - **`past_covariates`**: observed historically up to `cutoff_date` and masked in validation and future windows during rolling-origin backtesting and Hyperparameter Optimization (HPO) so future actuals never leak. Supported by 20 dynamic-covariate models (natively as historical encoders in `tide`, `tft`, `tsmixer`, `chronos2`, `timesfm_torch`, `automl` models, and `timesfm` via `TimesFM 3.0`, or via `exog_lags` / cutoff carry-forward in `ml` and `statistical` models).
  - **`static_covariates`**: time-invariant per-series metadata (`region`, `category`). Consumed by the cross-series `neuralforecast` and open-weight foundation architectures (`tide`, `tft`, `tsmixer`, `chronos2`, `timesfm_torch`) and all 4 `automl` models (`vertex_l2l`, `vertex_tide`, `vertex_tft`, `vertex_seq2seq`).
- **Mixed univariate + covariate runs (`features.on_unsupported_covariates`):**
  - **`"fallback"` (default):** When a run mixes covariate-capable and univariate models (for example, `["theta", "xgboost", "tide"]` with all three covariate tiers), preflight logs a clear warning per model and strips unsupported tiers (plus their `exog_lags`) for that model across fit, backtesting, and HPO. Univariate models still train on their full target history.
  - **`"error"` (override):** Fails fast at `dag.check_model_params` with a `ConfigError` naming every model and the covariate tier(s) it does not support.

---

## Model families & hyperparameter reference

You can set model hyperparameters statically under `model_params.<model_name>` in your run config, or let Optuna tune them automatically via Hyperparameter Optimization (HPO) when `hpo.enabled: true`.

### Tagged model variants (`<base_model>@<tag>`)

Comparing two configurations of the same model—such as recursive vs. direct multi-step forecasting, or unconstrained trees vs. price-monotone trees—should not require two separate runs. Any of the 37 registered models can appear multiple times in `models` using the **`<base_model>@<tag>`** syntax (for example, `xgboost@univariate`, `xgboost@direct`, `lightgbm@monotone`, `regression_lags@monotone`, `tide@global_cov_all`, `chronos_bolt@tiny`, `timesfm_torch@v2.5`, or `croston@tsb`).

Each tagged variant executes as an independent model across `forecast_predictions`, `backtest_oof`, `forecast_metadata`, ensembles, and reconciliation, while resolving back to `<base_model>` for class lookup:

- **Per-variant hyperparameter overrides:** `model_params` accepts keys for either the base name (`model_params.xgboost`) or the full tagged name (`model_params["xgboost@direct"]`), merging variant overrides on top of base defaults. When `hpo.enabled: true`, Optuna tunes open hyperparameters while preserving explicit variant pins (such as `strategy: "direct"`, `variant: "tsb"`, or `training_mode: "global"`).
- **Per-variant covariate, feature-ablation & economic sign-constraint tags:** Suffixes declared in [`features.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/features/__init__.py) and [`monotonicity.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/monotonicity.py) automatically filter the exogenous feature matrix `X` or enforce directional monotonicity for that variant so side-by-side ablations run in a single job:
  - `@monotone` (composable with `+`, such as `lightgbm@monotone`, `xgboost@direct+monotone`, `catboost@monotone`, `random_forest@monotone`, `regression_lags@monotone` / `ridge_lags@monotone`; queryable via `list_models(supports_monotonic_constraints=True)` or `list_monotonic_models()`) — enforces directional economic sign constraints (`features.monotonic_constraints`, or auto-inferred `price* -> -1`, `promo* / discount* -> +1` when empty) while leaving untagged sibling models unconstrained for A/B comparison.
  - `@univariate` / `@local_univariate` / `@global_univariate` / `@hybrid_univariate` — strips all exogenous covariates (`X = None`), fitting the model purely on target history.
  - `@cov_<col>` — restricts `X` to a single covariate column `<col>` (plus any matching `<col>_lag_*` columns).
  - `@cov_drop_<col>` — drops `<col>` (and `<col>_lag_*`) while keeping all other covariates for leave-one-covariate-out ablation.
  - `@no_holidays` — drops country-holiday indicator columns while keeping all other features.
  - `@no_lags` — drops engineered exogenous lag columns (`*_lag_*`) while keeping contemporaneous covariates.
  - `@similarity_global` — partitions the panel into $K$ homogeneous behavioral clusters via [`similarity.cluster_by_similarity_df()`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/similarity/__init__.py) strictly within each fold cutoff (`features.similarity_method`, `features.similarity_n_clusters`) and fits a dedicated cross-series global model per cluster, preventing negative cross-learning transfer across incompatible regimes.
  - `@similarity_cold_start` — routes short-history New Product Introduction (NPI) cold-start series (`n < cold_start_min_obs`) through multi-lens digital-twin donor matching (`cold_start_matching="hybrid"` or `"similarity"` via [`similarity.match_cold_start_launch_prefix_df()`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/similarity/__init__.py)) so you can benchmark attribute-only vs. similarity-based cold-start transfer in one run.

### 1. Statistical family (`statistical`)

Models in the `statistical` family fit one classical equation per series on CPU workers across Spark, Ray, Vertex CustomJob, Compute Engine (GCE), or Google Kubernetes Engine (GKE). They are fast to run, require no GPU, and provide the primary Forecast Value Added (FVA) benchmark for every ML and neural contender.

#### Baselines, intermittent demand & spectral models

Use these six models as fast naive baselines or specialized estimators for zero-heavy intermittent demand and periodic signals:

| Model | Upstream Package | Authored `model_params` & Defaults | Optuna `search_space` | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `naive_mean` | [`numpy`](https://numpy.org/) | — | — | Predicts the arithmetic mean of training observations. |
| `naive_seasonal` | [`numpy`](https://numpy.org/) | — | — | Tiles the last $m$ observations forward ($m = 7$ daily, $52$ weekly, $12$ monthly, $24$ hourly). |
| `naive_drift` | [`numpy`](https://numpy.org/) | — | — | Extrapolates the average step change $(y_T - y_1) / (T - 1)$. |
| `naive_moving_average` | [`numpy`](https://numpy.org/) | `window: 7` (`int >= 1`) | `window` $\in [2, 56]$ | Predicts the trailing `window`-step mean; clamps to series length on short series. |
| `croston` | [`numpy`](https://numpy.org/) | `alpha: 0.1`, `variant: "sba"` (`"classic"` \| `"sba"` \| `"tsb"`), `beta: 0.1` | `alpha` $\in [0.02, 0.5]$, `variant` $\in \lbrace\text{classic}, \text{sba}, \text{tsb}\rbrace$, `beta` $\in [0.02, 0.5]$ | Decomposes intermittent demand into non-zero demand size and inter-arrival interval (Syntetos-Boylan or Teunter-Syntetos-Babai). |
| `fft` | [`scipy`](https://scipy.org/) | `K: 10` (top frequencies), `trend_poly_degree: 1` (`0..3`) | `K` $\in [2, 30]$, `trend_poly_degree` $\in [0, 2]$ | Detrends with a polynomial of degree `trend_poly_degree`, filters to the `K` highest-amplitude `rfft` harmonics, and projects forward analytically. |

#### Exponential smoothing, Theta & decomposition models

These seven univariate models handle trend, additive or multiplicative seasonality, and complex multi-period cycles cleanly without needing exogenous features:

| Model | Upstream Package | Authored `model_params` & Defaults | Optuna `search_space` | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `theta` | [`statsmodels`](https://www.statsmodels.org/) | `theta: 2.0` (`float > 1.0`) | `theta` $\in [1.1, 4.0]$ | Deseasonalizes when the series spans at least $2m$ observations and passes an ACF seasonal test. |
| `auto_theta` | [`statsforecast`](https://nixtlaverse.nixtla.io/statsforecast/) | `decomposition_type: "additive"` (`"additive"` \| `"multiplicative"`), `model: None` (`"STM"` \| `"OTM"` \| `"DSTM"` \| `"DOTM"`) | `decomposition_type` $\in \lbrace\text{additive}, \text{multiplicative}\rbrace$ | Evaluates standard, optimized, and dynamic Theta specifications via `statsforecast.models.AutoTheta`. |
| `holtwinters` | [`statsmodels`](https://www.statsmodels.org/) | `damped_trend: False` | `damped_trend` $\in \lbrace\text{True}, \text{False}\rbrace$ | Fits additive trend and seasonality; falls back to trend-only if the series has fewer than $2m$ observations. |
| `autoets` | [`statsmodels`](https://www.statsmodels.org/) | `damped_trend: True` | `damped_trend` $\in \lbrace\text{True}, \text{False}\rbrace$ | State-space `ETSModel` with L-BFGS maximum likelihood estimation and analytical state-space intervals. |
| `auto_ces` | [`statsforecast`](https://nixtlaverse.nixtla.io/statsforecast/) | `model: "Z"` (`"Z"` \| `"N"` \| `"S"` \| `"P"` \| `"F"`) | `model` $\in \lbrace\text{Z}, \text{N}, \text{S}, \text{P}\rbrace$ | Complex Exponential Smoothing (`statsforecast.models.AutoCES`); `"Z"` selects information-criterion optimal seasonality. |
| `tbats` | [`statsforecast`](https://nixtlaverse.nixtla.io/statsforecast/) | `use_boxcox: None`, `use_trend: None`, `use_damped_trend: None`, `use_arma_errors: True` | `use_trend` $\in \lbrace\text{True}, \text{False}, \text{None}\rbrace$, `use_damped_trend` $\in \lbrace\text{True}, \text{False}, \text{None}\rbrace$, `use_arma_errors` $\in \lbrace\text{True}, \text{False}\rbrace$ | Trigonometric seasonal representation (`AutoTBATS`) capable of modeling complex and non-integer seasonal cycles. |
| `stl_bagging` | [`statsmodels`](https://www.statsmodels.org/) | `n_bags: 10`, `block_size: None` (defaults to $2m$) | `n_bags` $\in [5, 20]$ | Decomposes series via `STL`, applies moving-block bootstrap to the remainder, fits an `ETSModel` per bag, and takes empirical quantiles across the bag ensemble. |

#### ARIMA, state-space & structural additive models

Reach for these five models when you want classical statistical structure paired with external drivers (`future_covariates` and `past_covariates`), holidays, or explicit state-space components:

| Model | Upstream Package | Authored `model_params` & Defaults | Optuna `search_space` | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `auto_arima` | [`statsforecast`](https://nixtlaverse.nixtla.io/statsforecast/) | `max_p: 3`, `max_q: 3`, `max_P: 1`, `max_Q: 1`, `max_d: 2`, `max_D: 1`, `stepwise: True`, `seasonal: True` | `max_p` $\in [1, 5]$, `max_q` $\in [1, 5]$, `seasonal` $\in \lbrace\text{True}, \text{False}\rbrace$ | Hyndman-Khandakar automatic seasonal ARIMA order selection (`AutoARIMA`) with native exogenous regressor support. |
| `sarimax` | [`statsmodels`](https://www.statsmodels.org/) | `order: (1, 1, 1)` | `p` $\in [0, 2]$, `d` $\in [0, 1]$, `q` $\in [0, 2]$ | Fixed-order `SARIMAX` with seasonal order $(1, 0, 1, m)$ when length $\ge 3m$, plus exogenous regressors. |
| `ucm` | [`statsmodels`](https://www.statsmodels.org/) | `level: "local linear trend"`, `freq_seasonal_harmonics: 2` | `level` $\in \lbrace\text{local level}, \text{local linear trend}, \text{smooth trend}\rbrace$, `freq_seasonal_harmonics` $\in [1, 4]$ | Structural state-space decomposition (`UnobservedComponents`) with frequency-domain seasonal harmonics and `exog`. |
| `kalman` | [`statsmodels`](https://www.statsmodels.org/) | `level: "local linear trend"`, `harmonics: 3`, `autoregressive: 0` (`0..3`) | `level` $\in \lbrace\text{local level}, \text{local linear trend}, \text{random walk with drift}\rbrace$, `harmonics` $\in [1, 5]$, `autoregressive` $\in [0, 2]$ | State-space Kalman filter (`UnobservedComponents`) combining stochastic state transitions, seasonal harmonics, optional AR($p$) innovations, and `exog`. |
| `prophet` | [`prophet`](https://facebook.github.io/prophet/) | `changepoint_prior_scale: 0.05`, `seasonality_prior_scale: 10.0`, `seasonality_mode: "additive"` | `changepoint_prior_scale` $\in [10^{-3}, 0.5]$, `seasonality_prior_scale` $\in [0.01, 10.0]$, `seasonality_mode` $\in \lbrace\text{additive}, \text{multiplicative}\rbrace$ | Piecewise trend + Fourier seasonality + exogenous covariates via `cmdstanpy` L-BFGS optimization. |

---

### 2. Tabular machine learning family (`ml`)

When demand responds non-linearly to prices, promotions, calendar interactions, and lag structure, tabular machine learning models often beat purely linear statistical equations. All five models in the `ml` family share the autoregressive lag engine in [`_lag_forecaster.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/models/_lag_forecaster.py):

- **Feature matrix construction:** Automatically builds target lags (default `lags: [1, 2, 3, 7, 14, 28]`, dropping any lag $\ge \lfloor T/2 \rfloor$ on short series), four calendar features (`dow`, `dom`, `month`, `doy`), and any configured dynamic `features` columns (`holidays`, `holiday_window`, `fourier`, `level_shift`, `exog`, `future_covariates`, `past_covariates`, `exog_lags`).
- **Recursive vs. direct multi-step forecasting (`strategy: "recursive" | "direct"`):**
  - **`"recursive"` (default):** Fits a single 1-step-ahead estimator and rolls predictions forward across $h \in \lbrace 1, \dots, H \rbrace$, appending each predicted $\hat{y}_{T+h}$ to the history buffer. Historical-only `past_covariates` carry forward from the last observed cutoff value so validation actuals never leak.
  - **`"direct"`:** Fits an independent horizon-specific estimator $f_h$ for each step $h \in \lbrace 1, \dots, H \rbrace$ against $y_{t+h-1}$ using fixed forecast-origin lags alongside step-$h$ calendar and future covariates. This eliminates recursive error accumulation at longer horizons, and you can compare both side by side via `["xgboost", "xgboost@direct"]`.
- **Economic sign & monotonicity constraints (`features.monotonic_constraints` & `@monotone`):** All five `ml` models declare `supports_monotonic_constraints = True` and enforce directional sign constraints $c_j \in \lbrace -1, 0, +1 \rbrace$ via [`monotonicity.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/monotonicity.py). Tree models pass native `monotone_constraints` / `monotonic_cst`, while `regression_lags` solves box-constrained Ridge via `scipy.optimize.lsq_linear`.
- **Two-tier feature attributions (`supports_explainability = True`):** Computes exact per-horizon-step local attributions (`forecast_predictions.explanations`) and series-level driver importance (`forecast_metadata.fit_diagnostics["feature_attributions"]`) for both `"recursive"` and `"direct"` strategies using native C++ TreeSHAP (`xgboost`, `lightgbm`, `catboost`), closed-form linear weights (`regression_lags`), or importance-weighted feature deviations (`random_forest`).
- **Fast state updates (`expanding_frozen`):** Appends newly observed actuals to the lag history buffer without re-fitting tree or regression weights (`supports_recondition = True`).

The table below lists defaults and Optuna search spaces for all five `ml` models:

| Model | Upstream Package | Authored `model_params` & Defaults | Optuna `search_space` | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `regression_lags` | [`scikit-learn`](https://scikit-learn.org/) | `alpha: 1.0`, `strategy: "recursive"` (`"recursive"` \| `"direct"`), `lags: [1, 2, 3, 7, 14, 28]` | `alpha` $\in [10^{-2}, 10^{2}]$ (log scale) | L2-regularized `Ridge` linear regressor (`ridge_lags` alias) over the lag + calendar + `exog` design matrix; enforces exact sign bounds via `scipy.optimize.lsq_linear` when `@monotone` or `monotonic_constraints` is active. |
| `random_forest` | [`scikit-learn`](https://scikit-learn.org/) | `n_estimators: 100`, `max_depth: 10`, `min_samples_leaf: 2`, `max_features: 1.0`, `strategy: "recursive"` (`"recursive"` \| `"direct"`), `lags: [1, 2, 3, 7, 14, 28]` | `n_estimators` $\in [50, 250]$, `max_depth` $\in [4, 16]$, `min_samples_leaf` $\in [1, 10]$, `max_features` $\in \lbrace 1.0, \text{sqrt}\rbrace$ | Bootstrap-aggregated `RandomForestRegressor` (`n_jobs=1` per worker to prevent executor oversubscription). |
| `lightgbm` | [`lightgbm`](https://lightgbm.readthedocs.io/) | `n_estimators: 200`, `learning_rate: 0.05`, `num_leaves: 31`, `strategy: "recursive"` (`"recursive"` \| `"direct"`), `lags: [1, 2, 3, 7, 14, 28]` | `n_estimators` $\in [50, 400]$, `learning_rate` $\in [0.01, 0.2]$, `num_leaves` $\in [15, 63]$ | Leaf-wise `LGBMRegressor` (`n_jobs=1` per worker) with native `monotone_constraints` support (`lightgbm@monotone`). |
| `xgboost` | [`xgboost`](https://xgboost.readthedocs.io/) | `n_estimators: 200`, `max_depth: 4`, `learning_rate: 0.05`, `subsample: 0.8`, `strategy: "recursive"` (`"recursive"` \| `"direct"`), `lags: [1, 2, 3, 7, 14, 28]` | `n_estimators` $\in [50, 400]$, `max_depth` $\in [3, 8]$, `learning_rate` $\in [0.01, 0.2]$, `subsample` $\in [0.6, 1.0]$ | Histogram-based `XGBRegressor` (`tree_method="hist"`) with native `monotone_constraints` support (`xgboost@monotone`). Supports optional CUDA placement, though CPU is recommended for per-series tabular fits (`gpu_usefulness = "suboptimal"`). |
| `catboost` | [`catboost`](https://catboost.ai/) | `iterations: 200`, `depth: 6`, `learning_rate: 0.05`, `l2_leaf_reg: 3.0`, `strategy: "recursive"` (`"recursive"` \| `"direct"`), `lags: [1, 2, 3, 7, 14, 28]` | `iterations` $\in [50, 400]$, `depth` $\in [4, 8]$, `learning_rate` $\in [0.01, 0.2]$, `l2_leaf_reg` $\in [1.0, 10.0]$ | Oblivious (symmetric) decision trees via `CatBoostRegressor` (`thread_count=1`, `allow_writing_files=False`) with native `monotone_constraints` support (`catboost@monotone`). |

---

### 3. Deep learning & open-weight foundation family (`deep_learning`)

Deep learning and pretrained foundation models shine when you have hundreds or thousands of related series that benefit from cross-series representation learning, static metadata, or zero-shot transfer. Models in the `deep_learning` family run on CPU by default, accelerate cleanly on GPUs (`gpu_usefulness = "beneficial"`), and support configurable **`training_mode`** (`model_params.<model>.training_mode`):

- **`"local"` (default):** Fits or conditions one model per `(ts_id, model)` cell across Spark, Ray, Vertex CustomJob, Compute Engine (GCE), or Google Kubernetes Engine (GKE) workers.
- **`"global"`:** Fits a single shared cross-series network or runs batched panel foundation inference across the entire panel (`worker.run_panel_model`). All eight `deep_learning` models support `"global"` mode.
- **`"hybrid"`:** Supported by `neuralprophet`, pairing shared global autoregressive and seasonal weights with per-series local trend (`trend_global_local="local"`, `season_global_local="global"`).
- **Separated optional extras (`[models-dl]` vs. `[models-foundation]`):** Trained neural architectures (`neuralprophet`, `tide`, `tft`, `tsmixer`, `patchtst`) install via `scale-forecasting[models-dl]`, while zero-shot open-weight foundation models (`chronos_bolt`, `chronos2`, `timesfm_torch`) install via `scale-forecasting[models-foundation]`. Both run on CPU out of the box and activate GPU acceleration when `compute.families.deep_learning.use_gpu: true` (`"T4"`, `"L4"`, `"A100"`, or `"A100_80GB"`).

The table below details defaults, HPO search spaces, and covariate support for all eight `deep_learning` models:

| Model | Upstream Package | Authored `model_params` & Defaults | Optuna `search_space` | Covariate Tiers & Notes |
| :--- | :--- | :--- | :--- | :--- |
| `neuralprophet` | [`neuralprophet`](https://neuralprophet.com/) | `training_mode: "local"` (`"local"` \| `"global"` \| `"hybrid"`), `epochs: 50`, `learning_rate: 0.01`, `n_lags: 0`, `n_forecasts: 1`, `batch_size: None` | `epochs` $\in [20, 200]$, `learning_rate` $\in [10^{-3}, 10^{-1}]$ | PyTorch AR-Net + piecewise trend + Fourier seasonality with quantile heads (`[0.1, 0.5, 0.9]`). Univariate local, global, or hybrid panel forecaster (`supports_exog = False`). |
| `tide` | [`neuralforecast`](https://nixtlaverse.nixtla.io/neuralforecast/) | `training_mode: "local"` (`"local"` \| `"global"`), `max_steps: 50`, `input_size: None` (auto $2H$), `hidden_size: 128`, `num_encoder_layers: 2`, `num_decoder_layers: 2`, `dropout: 0.1`, `learning_rate: 1e-3`, `batch_size: 32`, `scaler_type: "standard"` | `max_steps` $\in [25, 100]$, `hidden_size` $\in \lbrace 64, 128, 256\rbrace$, `num_encoder_layers` $\in [1, 3]$, `num_decoder_layers` $\in [1, 3]$, `dropout` $\in [0.0, 0.3]$, `learning_rate` $\in [10^{-4}, 10^{-2}]$ | Time-series Dense Encoder (`TiDE`, Das et al. 2023). Consumes all three covariate tiers (`future_covariates`, `past_covariates`, `static_covariates`) with native `MQLoss` quantile heads. |
| `tft` | [`neuralforecast`](https://nixtlaverse.nixtla.io/neuralforecast/) | `training_mode: "local"` (`"local"` \| `"global"`), `max_steps: 50`, `input_size: None` (auto $2H$), `hidden_size: 64`, `n_head: 4`, `dropout: 0.1`, `learning_rate: 1e-3`, `batch_size: 32`, `scaler_type: "robust"` | `max_steps` $\in [25, 100]$, `hidden_size` $\in \lbrace 32, 64, 128\rbrace$, `n_head` $\in \lbrace 2, 4, 8\rbrace$, `dropout` $\in [0.0, 0.3]$, `learning_rate` $\in [10^{-4}, 10^{-2}]$ | Temporal Fusion Transformer (`TFT`, Lim et al. 2021). Consumes all three covariate tiers (`future_covariates`, `past_covariates`, `static_covariates`) via gated variable selection networks and multi-head attention. |
| `tsmixer` | [`neuralforecast`](https://nixtlaverse.nixtla.io/neuralforecast/) | `training_mode: "local"` (`"local"` \| `"global"`), `max_steps: 50`, `input_size: None` (auto $2H$), `n_block: 2`, `ff_dim: 64`, `dropout: 0.1`, `learning_rate: 1e-3`, `batch_size: 32`, `scaler_type: "standard"` | `max_steps` $\in [25, 100]$, `n_block` $\in [1, 4]$, `ff_dim` $\in \lbrace 32, 64, 128\rbrace$, `dropout` $\in [0.0, 0.3]$, `learning_rate` $\in [10^{-4}, 10^{-2}]$ | All-MLP time- and feature-mixing network (`TSMixerx`, Chen et al. 2023). Consumes all three covariate tiers (`future_covariates`, `past_covariates`, `static_covariates`). |
| `patchtst` | [`neuralforecast`](https://nixtlaverse.nixtla.io/neuralforecast/) | `training_mode: "local"` (`"local"` \| `"global"`), `max_steps: 50`, `input_size: None` (auto $2H$), `hidden_size: 64`, `n_heads: 4`, `encoder_layers: 2`, `patch_len: 16`, `stride: 8`, `dropout: 0.1`, `learning_rate: 1e-3`, `batch_size: 32`, `scaler_type: "standard"` | `max_steps` $\in [25, 100]$, `hidden_size` $\in \lbrace 32, 64, 128\rbrace$, `n_heads` $\in \lbrace 2, 4, 8\rbrace$, `patch_len` $\in \lbrace 8, 16, 24\rbrace$, `dropout` $\in [0.0, 0.3]$, `learning_rate` $\in [10^{-4}, 10^{-2}]$ | Channel-independent subseries-patch Transformer (`PatchTST`, Nie et al. 2023) for univariate local or cross-series global forecasting (`supports_exog = False`). |
| `chronos_bolt` | [`chronos-forecasting`](https://github.com/amazon-science/chronos-forecasting) | `training_mode: "local"` (`"local"` \| `"global"`), `size: "base"` (`"base"` \| `"small"` \| `"mini"` \| `"tiny"` or `@tiny` / `@mini` / `@small` tag), `context_length: None`, `batch_size: 256`, `repo_id: None` | — *(zero-shot)* | Amazon Chronos-Bolt patch-based T5 foundation model (`amazon/chronos-bolt-{size}`) with direct multi-step decile heads (`0.1..0.9`) and process-level LRU checkpoint caching (`supports_exog = False`). |
| `chronos2` | [`chronos-forecasting`](https://github.com/amazon-science/chronos-forecasting) | `training_mode: "local"` (`"local"` \| `"global"`), `cross_learning: True` (default in `global` mode), `context_length: None`, `batch_size: 256`, `repo_id: "amazon/chronos-2"` | — *(zero-shot)* | Amazon Chronos-2 zero-shot foundation model with group attention across `future_covariates`, `past_covariates`, and instance-norm-preserving `static_covariates` carriers (`supports_exog = True`). |
| `timesfm_torch` | [`timesfm`](https://github.com/google-research/timesfm) | `training_mode: "local"` (`"local"` \| `"global"`), `version: "3.0"` (`"3.0"` default \| `"2.5"` or `@v2.5` tag), `context_length: None` (up to `15360`), `batch_size: 32`, `ridge: 1.0`, `repo_id: None` | — *(zero-shot)* | Open-weight PyTorch Google Research `TimesFM 3.0` (`google/timesfm-3.0-pytorch` with native Variate Attention over `future_covariates`, `past_covariates`, and `static_covariates`) and `TimesFM 2.5` (`google/timesfm-2.5-200m-pytorch` with in-context Ridge covariate regression). |

---

### 4. Vertex AI AutoML & Tabular Workflows family (`automl`)

When you want Google Cloud to manage architecture search, distributed training, and batch explainability on a large cross-series panel, use the `automl` family. These four models run as global models on **`runtime = "vertex_automl"`** via [`engines/automl_engine.py`](./api/engines_automl_engine.md).

By default (`automl_mode = "tabular_workflow"`), each model compiles a managed Kubeflow Pipelines v2 Directed Acyclic Graph (DAG) using `google-cloud-pipeline-components`. It exports its Stage-1 Hyperparameter Optimization (HPO) artifact (`stage_1_tuning_result_artifact_uri`) to Cloud Storage (`forecast_metadata.model_artifact`) so later runs can warm-start with `reuse_tuning_from_run_id` and skip architecture search. Batch predictions automatically set `generate_explanation = True`, populating both Tier-1 (`forecast_metadata.fit_diagnostics["feature_attributions"]`) and Tier-2 (`forecast_predictions.explanations`) attributions.

The table below lists pipeline builders and tuning parameters for all four managed Vertex AI forecasting architectures:

| Model | Upstream Package | Pipeline Builder / Training Mode | Authored `model_params` & Defaults | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `vertex_l2l` | [`google-cloud-pipeline-components`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/tabular-data/tabular-workflows/forecasting) | `get_learn_to_learn_forecasting_pipeline_and_parameters` (`tabular_workflow`) or `AutoMLForecastingTrainingJob` (`training_job`) | `context_window`: auto ($2H$), `train_budget_milli_node_hours: 1000`, `optimization_objective: "minimize-wape-mae"`, `stage_1_num_parallel_trials: 8`, `stage_2_num_selected_trials: 3`, `reuse_tuning_from_run_id: None` | Vertex AI AutoML / Learn-to-Learn neural architecture search & trial ensembling across all three covariate tiers. |
| `vertex_tide` | [`google-cloud-pipeline-components`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/tabular-data/tabular-workflows/forecasting) | `get_time_series_dense_encoder_forecasting_pipeline_and_parameters` | `context_window`: auto ($2H$), `train_budget_milli_node_hours: 1000`, `optimization_objective: "minimize-wape-mae"`, `stage_1_num_parallel_trials: 8`, `stage_2_num_selected_trials: 3`, `reuse_tuning_from_run_id: None` | Managed Vertex AI Time-series Dense Encoder (`TiDE`, [Das et al. 2023](https://arxiv.org/abs/2304.08424)) Tabular Workflow with reusable Stage-1 HPO and baseline attributions. |
| `vertex_tft` | [`google-cloud-pipeline-components`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/tabular-data/tabular-workflows/forecasting) | `get_temporal_fusion_transformer_forecasting_pipeline_and_parameters` | `context_window`: auto ($2H$), `train_budget_milli_node_hours: 1000`, `optimization_objective: "minimize-wape-mae"`, `stage_1_num_parallel_trials: 8`, `stage_2_num_selected_trials: 3`, `reuse_tuning_from_run_id: None` | Managed Vertex AI Temporal Fusion Transformer (`TFT`, [Lim et al. 2021](https://arxiv.org/abs/1912.09363)) Tabular Workflow with multi-head attention and baseline attributions. |
| `vertex_seq2seq` | [`google-cloud-pipeline-components`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/tabular-data/tabular-workflows/forecasting) | `get_sequence_to_sequence_forecasting_pipeline_and_parameters` | `context_window`: auto ($2H$), `train_budget_milli_node_hours: 1000`, `optimization_objective: "minimize-wape-mae"`, `stage_1_num_parallel_trials: 8`, `stage_2_num_selected_trials: 3`, `reuse_tuning_from_run_id: None` | Managed Vertex AI Sequence-to-Sequence (`Seq2Seq+`) encoder-decoder Tabular Workflow across all three covariate tiers. |

---

### 5. BigQuery-native SQL family (`native`)

If your time series already live in BigQuery and you want serverless forecasting without provisioning Python compute clusters, use the `native` family. Both models run directly inside BigQuery via [`engines/bigquery_engine.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/engines/bigquery_engine.py) (`use_query_cache=False`) in parallel with any Spark, Ray, Vertex CustomJob, Compute Engine (GCE), Google Kubernetes Engine (GKE), or Vertex AI AutoML families. Each model submits the entire panel in a single SQL statement (`time_series_id_col = 'ts_id'` for `arima_plus` and `id_cols => ['ts_id']` for `timesfm`), and BigQuery forecasts each series independently (**`local`**).

- **How `arima_plus` & `ARIMA_PLUS_XREG` work with covariates:** `"arima_plus"` covers both BigQuery ML ARIMA model types without adding a duplicate entry to the 37-model catalog:
  - **Univariate (no covariates):** Runs `OPTIONS(model_type='ARIMA_PLUS')` on target history and optional country holidays.
  - **With future covariates (automatic upgrade):** Whenever `features.future_covariates` (`exog`) is configured, `"arima_plus"` upgrades automatically to `OPTIONS(model_type='ARIMA_PLUS_XREG')` so known future drivers (promotions, price changes, calendar events) are fit as external regressors.
  - **Side-by-side comparison (`"arima_plus_xreg"` alias):** You can also write `"arima_plus_xreg"` (or `"arima_plus@xreg"`) directly in `models` and `model_params`. Listing `["arima_plus", "arima_plus_xreg"]` in the same run pins `"arima_plus"` to univariate `ARIMA_PLUS` and runs `"arima_plus_xreg"` (`"arima_plus@xreg"`) as `ARIMA_PLUS_XREG` so you can measure exact covariate lift.
- **`timesfm` & `bq_timesfm` alias vs. `timesfm_torch`:** BigQuery's managed `AI.FORECAST` SQL function is registered as `"timesfm"` and also accepts `"bq_timesfm"` (or `"bq_timesfm@<tag>"`) in `models` and `model_params`. Both normalize to `"timesfm"` with identical `run_id` hashes, keeping configs readable when comparing serverless BigQuery `AI.FORECAST` against open-weight PyTorch `timesfm_torch`.
- **Per-series `ML.ARIMA_EVALUATE` & `ML.ARIMA_COEFFICIENTS` diagnostics:** After fitting the final `ARIMA_PLUS` or `ARIMA_PLUS_XREG` model, `bigquery_engine` queries `ML.ARIMA_EVALUATE` and `ML.ARIMA_COEFFICIENTS`. It persists each series' selected `(p, d, q)` order (`non_seasonal_order`), `aic`, `seasonal_periods`, holiday/spike/step flags, AR/MA coefficients, and linear `xreg_weights` inside `forecast_metadata.fit_diagnostics["arima_diagnostics"]`.
- **In-database anomaly & change-point detection (`Forecaster` SDK):** Both native models support historical outlier detection via `forecaster.detect_anomalies_df(model_name="arima_plus" | "timesfm", anomaly_prob_threshold=0.95)` (`ML.DETECT_ANOMALIES` for `arima_plus` and `AI.DETECT_ANOMALIES` for `timesfm`). `arima_plus` also supports structural regime-break detection via `forecaster.detect_change_points_df(model_name="arima_plus")` (`ML.DETECT_CHANGE_POINTS`).

The table below summarizes the SQL constructs and parameters for BigQuery-native models:

| Config Name / Mode | Covariates | Underlying BigQuery SQL Construct | Authored `model_params` & Defaults | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`arima_plus`** *(univariate)* | None | `CREATE MODEL ... OPTIONS(model_type='ARIMA_PLUS')` + `ML.FORECAST` + `ML.EXPLAIN_FORECAST` + `ML.ARIMA_EVALUATE` + `ML.ARIMA_COEFFICIENTS` | `auto_arima_max_order` (`1..5`), `auto_arima_min_order` (`0..5`), `clean_spikes_and_dips` (`bool`), `adjust_step_changes` (`bool`), `decompose_time_series` (`bool`), `holiday_region` (`str` \| `list[str]`), `seasonalities` (`"NO_SEASONALITY"`, `"DAILY"`, `"WEEKLY"`, `"MONTHLY"`, `"QUARTERLY"`, `"YEARLY"`), `time_series_length_fraction`, `min_time_series_length`, `max_time_series_length`, `trend_smoothing_window_size` | Per-series seasonal ARIMA with custom country holiday CTEs (`build_custom_holiday_cte`), `ML.EXPLAIN_FORECAST` trend/seasonal/holiday decomposition, and `ML.ARIMA_EVALUATE` diagnostics. Use `output.floor` / `output.cap` for forecast bounds rather than BQML internal limit options. |
| **`arima_plus`** *(with `future_covariates`)* / **`arima_plus_xreg`** | `future_covariates` (`exog`) | `CREATE MODEL ... OPTIONS(model_type='ARIMA_PLUS_XREG')` + `ML.FORECAST` + `ML.EXPLAIN_FORECAST` + `ML.ARIMA_EVALUATE` + `ML.ARIMA_COEFFICIENTS` | Same `model_params.arima_plus` (or `model_params.arima_plus_xreg`) options as above | Fit automatically whenever `features.future_covariates` is non-empty, or explicitly via `"arima_plus_xreg"` / `"arima_plus@xreg"`. Records per-covariate linear `xreg_weights` in `arima_diagnostics` and per-step driver attributions in `forecast_predictions.explanations`. |
| **`timesfm`** (`bq_timesfm` alias) | Univariate (`2.0` / `2.5`) or `future_covariates` + `past_covariates` (`3.0`) | [`AI.FORECAST(...)`](https://cloud.google.com/bigquery/docs/reference/standard-sql/bigqueryml-syntax-ai-forecast) | `version` / `model`: `"TimesFM 2.0"`, `"TimesFM 2.5"` (univariate default), or `"TimesFM 3.0"` (shorthand `"2.0"`, `"2.5"`, `"3.0"`, auto-selected when covariates are active); `context_window`: `{64..15360}` for 2.0/2.5 or `32n` in `[64, 2048]` for 3.0 | Zero-shot foundation-model inference per `ts_id` in SQL with no `CREATE MODEL` training step. Supports multivariate `future_covariates` + `past_covariates` via `TimesFM 3.0` (`target_cols => ['y']`). Validated at plan time (`max_horizon <= 10000` for 2.0/2.5; `max_horizon <= 1024` for 3.0). |

---

<a id="two-tier-explainability-and-attribution-mechanics"></a>
## Two-tier explainability & model-level attribution mechanics

Accuracy scores tell you *which* model won, while explainability tells stakeholders *why* a forecast moved up or down next week. `scale-forecasting` pairs two complementary explainability surfaces: **feature-level causal attributions** (`attributions_df` / `plot_attributions`) for native explainable models, and **structural time-series decomposition** (`explain_forecast` / `plot_forecast_explanation`) across all 37 models.

```mermaid
flowchart TD
    classDef mods fill:#E8F0FE,stroke:#4285F4,stroke-width:1.5px,color:#174EA6
    classDef tiers fill:#E6F4EA,stroke:#34A853,stroke-width:1.5px,color:#0D652D
    classDef sdk fill:#FEF7E0,stroke:#F9AB00,stroke-width:1.5px,color:#7A5A00

    subgraph Models["10 Native Attribution Models"]
        direction TB
        ML_MODS["5 Python ML Models<br/>xgboost · lightgbm · catboost<br/>regression_lags · random_forest"]:::mods
        AML_MODS["4 Vertex AI AutoML Models<br/>vertex_l2l · vertex_tide<br/>vertex_tft · vertex_seq2seq"]:::mods
        BQ_MODS["1 BigQuery ML Model<br/>arima_plus (ARIMA_PLUS / XREG)<br/>ML.EXPLAIN_FORECAST"]:::mods
        ML_MODS --> AML_MODS --> BQ_MODS
    end

    subgraph Tiers["Two-Tier BigQuery Attribution Storage"]
        direction TB
        T1_BQ["Tier 1: Global / Series Importance<br/>forecast_metadata.fit_diagnostics<br/>$.feature_attributions"]:::tiers
        T2_BQ["Tier 2: Per-Horizon-Step Local<br/>forecast_predictions.explanations<br/>baseline_score + signed deltas"]:::tiers
        T1_BQ --> T2_BQ
    end

    subgraph SDK["Unified SDK & Offline Helpers"]
        direction TB
        DF["forecaster.attributions_df()<br/>level='both' | 'global' | 'local'"]:::sdk
        PLT["forecaster.plot_attributions()<br/>Global Bar + Horizon Stacked Bar"]:::sdk
        DF --> PLT
    end

    Models & Tiers --> SDK
```

### Model-level attribution mechanics (`supports_explainability = True`)

All **10 models** with native explainability (`ml`, `automl`, and `arima_plus` in `native`) populate Tier-1 (`forecast_metadata.fit_diagnostics["feature_attributions"]`) and Tier-2 (`forecast_predictions.explanations`) attributions automatically. The table below maps each explainable model to its exact Tier-1 and Tier-2 calculation contract:

| Model(s) | Family | Tier 1 (Series / Global Importance) | Tier 2 (Per-Horizon-Step Local Attribution) | Additivity & Baseline Contract |
| :--- | :--- | :--- | :--- | :--- |
| **`xgboost`** | `ml` | Normalized mean $\|\phi_{t,j}\|$ across training / horizon (`feature_importances_` fallback) | Exact C++ TreeSHAP via `Booster.predict(DMatrix, pred_contribs=True)` at each recursive or direct step $h \in \lbrace 1,\dots,H\rbrace$ | Exact: $\hat{y}_{T+h}^{\text{raw}} = \hat{y}_{\text{base}} + \sum_j \phi_{h,j}$ (`baseline_score`, transformed scale) |
| **`lightgbm`** | `ml` | Normalized mean $\|\phi_{t,j}\|$ across horizon (`feature_importances_` fallback) | Exact C++ TreeSHAP via `LGBMRegressor.predict(x_step, pred_contrib=True)` at each recursive or direct step $h$ | Exact: $\hat{y}_{T+h}^{\text{raw}} = \hat{y}_{\text{base}} + \sum_j \phi_{h,j}$ (`baseline_score`) |
| **`catboost`** | `ml` | Normalized mean $\|\phi_{t,j}\|$ across horizon (`get_feature_importance()` fallback) | Exact C++ TreeSHAP via `CatBoostRegressor.get_feature_importance(Pool, type="ShapValues")` | Exact: $\hat{y}_{T+h}^{\text{raw}} = \hat{y}_{\text{base}} + \sum_j \phi_{h,j}$ (`baseline_score`) |
| **`regression_lags`** | `ml` | Normalized $\|w_j\| \cdot \sigma_{X_j}$ standardized linear weight share | Closed-form linear attribution $\phi_{h,j} = w_j (x_{h,j} - \bar{x}_j)$ around `baseline_score` $= \bar{y}_{\text{train}}$ | Exact: $\hat{y}_{T+h}^{\text{raw}} = \bar{y}_{\text{train}} + \sum_j w_j (x_{h,j} - \bar{x}_j)$ |
| **`random_forest`** | `ml` | Impurity importance `feature_importances_` normalized to sum to $1$ | Importance-weighted directional deviation allocated across active features at step $h$ around $\bar{y}_{\text{train}}$ | Additive: $\hat{y}_{T+h}^{\text{raw}} = \bar{y}_{\text{train}} + \sum_j \phi_{h,j}$ |
| **`vertex_l2l`**, **`vertex_tide`**, **`vertex_tft`**, **`vertex_seq2seq`** | `automl` | Mean $\|\text{attribution}\|$ per feature aggregated across each series' horizon steps (or Vertex `ModelEvaluation` feature attributions) | Vertex AI Explainable AI (`BatchPredictionJob(generate_explanation=True)` `explanation.attributions` `baseline_score` + `feature_attributions`) | Managed Vertex AI baseline-anchored Shapley / Integrated Gradients attribution per `(ts_id, forecast_date)` |
| **`arima_plus`** | `native` | Normalized mean $\|\text{attribution}\|$ across `trend`, `seasonal`, `holiday_effect`, and each `attribution_<col>` from `ML.EXPLAIN_FORECAST` | BigQuery `ML.EXPLAIN_FORECAST` decomposition (`baseline_score = trend + seasonal`, `attributions = {trend, seasonal, holiday_effect, <xreg_cols>}`) | Additive decomposition of `ARIMA_PLUS` / `ARIMA_PLUS_XREG` components per `(ts_id, forecast_date)` |
| **All 37 Models** *(including `statistical`, `deep_learning`, `native`)* | All 5 families | Post-hoc structural decomposition (`explain_forecast_frame` / `forecaster.explain_forecast`) | Decomposes any series' trajectory into **Trend**, **Regime Level Shift**, **Seasonal Cycle**, **Exogenous Covariate Alignment**, and **Conformal Uncertainty Width** | Model-agnostic: works identically across univariate statistical, neural, foundation, AutoML, and BigQuery SQL models |

---

<a id="hierarchical-forecasting-coherent-reconciliation"></a>
## Hierarchical forecasting & coherent reconciliation

Independent forecasts across stores, categories, and regions almost never add up to the company total—and daily forecasts rarely add up to weekly or monthly totals. When `hierarchy.enabled: true`, the platform aggregates bottom-level series across `hierarchy.levels` (or latent behavioral clusters when `hierarchy.similarity_hierarchy: true`, including `"__total__"` at the root) and optionally across non-overlapping temporal aggregation factors (`hierarchy.reconcile_temporal: true`).

Base models fit every hierarchy node, and [`reconciliation.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/reconciliation/__init__.py) and [`temporal_reconciliation.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/temporal_reconciliation.py) project those base forecasts onto the coherent subspace $\tilde{y_h} = S G \hat{y_h}$. The implementation follows [Hyndman & Athanasopoulos (*Forecasting: Principles and Practice*, 3rd ed., Ch. 11)](https://otexts.com/fpp3/hierarchical.html), Minimum Trace (MinT) optimal reconciliation ([Wickramasuriya et al. 2019](https://doi.org/10.1080/01621459.2018.1448825)), Temporal Hierarchies for Forecasting (THieF; [Athanasopoulos et al. 2017](https://doi.org/10.1016/j.ejor.2017.02.046)), and cross-temporal reconciliation ([Di Fonzo & Girolimetto 2023](https://doi.org/10.1016/j.ijforecast.2022.01.005)). See [Hierarchical, Temporal & Goal-Seek Reconciliation](hierarchical_forecasting.md) for the complete 3-mode architecture.

The table below compares all **9 reconciliation methods** and their weighting matrices:

| Reconciliation Method | Matrix $G$ / Weighting $W_h$ | Methodology |
| :--- | :--- | :--- |
| **`bottom_up`** | $G = [0 \mid I_{n_b}]$ | Preserves bottom-level (or finest-frequency $k=1$) forecasts verbatim and sums them upward via the summing matrix $S$. |
| **`top_down`** | $G = [p \mid 0]$ | Disaggregates the top-level (`"__total__"` or macro-cycle $k_{\max}$) forecast downward using average historical proportions $p_j = \frac{1}{T}\sum_t y_{j,t} / y_{\text{Total},t}$. |
| **`middle_out`** | Disaggregate from `middle_level`, sum upward | Preserves base forecasts at `hierarchy.middle_level` (or the median temporal factor $k_{\text{mid}}$), sums upward to higher levels, and disaggregates downward to bottom series by historical proportions. |
| **`ols`** | $W_h = I_n$ | Ordinary Least Squares (OLS) MinT projection $G = (S^\top S)^{-1} S^\top$. |
| **`wls_struct`** | $W_h = \text{diag}(S \mathbf{1})$ | Structural-scaling Weighted Least Squares (WLS; $w_i = k$ in temporal `THieF`); requires only the hierarchy structure $S$. |
| **`wls_var`** | $W_h = \text{diag}(W_1)$ | Variance-scaling WLS using 1-step Out-of-Fold (OOF) residual variances per node or temporal bucket. |
| **`mint_shrink`** | $W_h = \lambda_D W_{1,D} + (1 - \lambda_D) W_1$ | [Wickramasuriya et al. (2019)](https://doi.org/10.1080/01621459.2018.1448825) Minimum Trace (MinT) optimal reconciliation with analytical [Schäfer-Strimmer (2005)](https://doi.org/10.2202/1544-6115.1175) shrinkage covariance of residuals; guaranteed positive-definite even when $n_{\text{series}} \gg T_{\text{obs}}$. |
| **`mint_nonneg`** | $\min_{\tilde{b} \ge 0} (S\tilde{b} - \hat{y})^\top W_h^{-1} (S\tilde{b} - \hat{y})$ | Non-negative constrained MinT Quadratic Program (QP; [Wickramasuriya, Turlach & Hyndman 2020](https://doi.org/10.1007/s11222-020-09930-0)) solved via `scipy.optimize.minimize(method="SLSQP", bounds=[(0, None)])`; guarantees $\tilde{y} = S\tilde{b} \ge 0$ at every node while preserving exact coherence without post-hoc clipping distortion. |
| **`cross_temporal_mint`** | $\tilde{\mathbf{Y}}_{\text{ct}} = \alpha \tilde{\mathbf{Y}}_{\text{tcs}} + (1 - \alpha) \tilde{\mathbf{Y}}_{\text{cst}}$ | Iterative / convex-blended cross-temporal MinT ([Di Fonzo & Girolimetto 2023](https://doi.org/10.1016/j.ijforecast.2022.01.005)) simultaneously enforcing cross-sectional ($\mathbf{S}_{\text{cs}} \tilde{\mathbf{B}} = \tilde{\mathbf{Y}}$) and temporal ($\tilde{\mathbf{Y}}^{(k)} = \tilde{\mathbf{Y}}^{(1)} (\mathbf{S}_{\text{temp}}^{(k)})^\top$) coherence to $< 10^{-6}$ via `hierarchy.spatial_temporal_weight`. |

### Post-hoc matrix reconciliation vs. cross-series global models

- **All 35 Python and Vertex AI AutoML models** (`statistical`, `ml`, `deep_learning`, `automl`) support all **9 post-hoc reconciliation methods** above.
- **Local per-series models (`training_mode: "local"`):** Fit each bottom and aggregated upper-level node (`"__total__"`, `"region=NA"`, `"region=NA/category=SMB"`, `"s_000000"`, $\dots$) independently. The platform then applies the reconciliation projection ($\tilde{y_h} = S G \hat{y_h}$ or constrained QP $\tilde{y_h} = S\tilde{b}_h \ge 0$) across both backtest OOF folds and the final horizon forecast.
- **Global & hybrid panel models (`training_mode: "global"` or `"hybrid"`):** Models like `tide`, `tft`, `tsmixer`, `patchtst`, `neuralprophet`, `chronos_bolt`, `chronos2`, `timesfm_torch`, and the four `vertex_*` architectures learn cross-level patterns inside shared weights. Because shared weights alone do not guarantee strict additivity ($y_{\text{upper}} = \sum y_{\text{bottom}}$), the platform still applies post-hoc reconciliation to both point forecasts and prediction intervals (`yhat_lower`, `yhat_upper`).
- **BigQuery-native models (`arima_plus`, `timesfm`):** Execute directly in BigQuery SQL on the source table without driver-side hierarchy rollups. Setting `hierarchy.enabled: true` on `native` models is rejected at preflight with a `ConfigError`.

---

## Ensemble blending & stacking strategies

No single model dominates every series and every horizon step. Combining diverse base models reduces variance and routinely outperforms the best individual contender on Out-of-Fold (OOF) accuracy.

When `ensemble.enabled: true`, the driver builds one or more `ensemble_<strategy>` pseudo-models and writes them to `forecast_predictions`, `backtest_oof`, and `forecast_metadata` alongside your base models. The table below compares all **8 ensemble strategies**:

| Strategy | Type | Requires Backtest | Upstream Package | Methodology |
| :--- | :--- | :---: | :--- | :--- |
| **`mean`** | Calculated | No | [`numpy`](https://numpy.org/) | Unweighted arithmetic average across all available base models per `(ts_id, forecast_date)`. |
| **`median`** | Calculated | No | [`numpy`](https://numpy.org/) | Row-wise median across base models; robust to single-model divergence. |
| **`inverse_error`** | Calculated | Recommended | [`numpy`](https://numpy.org/) | Weighted average with weights $w_m \propto 1 / \text{loss}_m$ under `backtest.decision_metric` (with optional shrinkage toward uniform $1/K$ via `ensemble.weight_shrinkage`), normalized to sum to $1$. |
| **`champion`** | Calculated Selection | Yes | [`numpy`](https://numpy.org/) | Per-series winner-take-all selector ($w_{m^*} = 1.0$, $0$ elsewhere) picking the single model with the lowest Out-of-Fold (OOF) `backtest.decision_metric` loss on that `ts_id`. |
| **`horizon_specialist`** | Learned Horizon Blending | Yes | [`numpy`](https://numpy.org/) | Partitions the forecast horizon into 3 buckets (short `1..H/3`, medium, long) and computes inverse Root Mean Squared Error (RMSE) weights per `(ts_id, bucket)` so autoregressive models lead near-term steps and trend/seasonal models lead long-horizon steps. |
| **`nnls`** | Learned Stacking | Yes | [`scipy`](https://scipy.org/) | Non-Negative Least Squares (NNLS; `scipy.optimize.nnls`) fit on OOF predictions (`w_m >= 0`, normalized to sum to $1$, with optional shrinkage toward $1/K$ via `ensemble.weight_shrinkage`). |
| **`ridge`** | Learned Stacking | Yes | [`numpy`](https://numpy.org/) | Closed-form L2-regularized linear meta-learner ($\alpha = 1.0$) fit on the OOF matrix; allows negative corrective weights. |
| **`xgb`** | Learned Stacking | Yes | [`xgboost`](https://xgboost.readthedocs.io/) | Non-linear gradient-boosted tree meta-learner (`XGBRegressor`) trained on OOF predictions. |

On short or noisy series, raw per-series OOF losses can overfit to a single quirky fold. Setting `ensemble.similarity_smoothing` to a positive weight $\alpha \in (0.0, 1.0]$ (such as `0.25`) blends each series' OOF loss with its top-$K$ digital-twin neighbors via $\tilde{L}_{i,m} = (1 - \alpha) L_{i,m} + \alpha \sum_{j \ne i} \tilde{S}_{i,j} L_{j,m}$ ([`similarity.py`](https://github.com/statmike/scale-forecasting/blob/main/src/scale_forecasting/similarity/__init__.py)) before `"champion"` selection or `"inverse_error"` weighting.

---

## Environment agility & optional package management

Forecasting environments vary widely—some teams run a lightweight CPU image with only `statsmodels` and `lightgbm`, while others install PyTorch and foundation models on GPUs. To keep startup fast and avoid hard failures in restricted environments, every third-party model library is imported **lazily inside `fit()`** rather than at module import time:

1. **Every model registers unconditionally** in `scale_forecasting.models` with zero heavy imports at startup.
2. **Restricted or air-gapped environments** that omit specific packages (such as `catboost` or `neuralprophet`) can still import `scale_forecasting` and run every other model whose upstream package is installed.

### Granular installation extras

`pyproject.toml` layers the install (see [runtime_dependencies.md](./runtime_dependencies.md#dependency-extras) for the full dependency matrix): the core package already fits 15 of the 37 models, and family-scoped extras add the rest so you install only what your environment approves. Each model declares its required extra (`optional_extra`), and missing-package errors name that exact extra.

The table below maps each installation extra to its upstream packages and enabled models:

| Extra | Installed upstream packages | Models enabled |
| :--- | :--- | :--- |
| *(core — no extra)* | `numpy`, `scipy`, `statsmodels>=0.14`, `scikit-learn>=1.5` | `naive_mean`, `naive_seasonal`, `naive_drift`, `naive_moving_average`, `croston`, `regression_lags`, `fft`, `theta`, `holtwinters`, `autoets`, `stl_bagging`, `sarimax`, `ucm`, `kalman`, `random_forest` (15) |
| `scale-forecasting[models-stats]` | `statsforecast>=2.0` | `auto_arima`, `auto_theta`, `auto_ces`, `tbats` |
| `scale-forecasting[models-trees]` | `xgboost>=2.0`, `lightgbm>=4.3`, `catboost>=1.2` | `xgboost`, `lightgbm`, `catboost` |
| `scale-forecasting[models-prophet]` | `prophet>=1.1.5` | `prophet` |
| `scale-forecasting[models-dl]` | `neuralprophet>=0.9`, `neuralforecast>=1.7`, `torch>=2.13,<2.14` | `neuralprophet`, `tide`, `tft`, `tsmixer`, `patchtst` |
| `scale-forecasting[models-foundation]` | `chronos-forecasting>=2.2`, `timesfm[torch]>=3.0` | `chronos_bolt`, `chronos2`, `timesfm_torch` |
| `scale-forecasting[models-automl]` | `google-cloud-pipeline-components>=2.14` (+ `[gcp]`, which carries `google-cloud-aiplatform`) | `vertex_l2l`, `vertex_tide`, `vertex_tft`, `vertex_seq2seq` |
| `scale-forecasting[gcp]` | `google-cloud-bigquery` and the other Google Cloud clients | `arima_plus`, `timesfm` (BigQuery ML runs them; the client submits the SQL) |
| `scale-forecasting[models]` | The six `models-*` extras above | All 37 built-in models (with `[gcp]` for the two BigQuery ML models) |

### Inspecting and filtering available models

You can inspect package availability from the CLI or Python SDK, and optionally skip unavailable models when running a shared configuration in a restricted environment:

```bash
# List all registered models alongside their upstream package and installation status
uv run python -m scale_forecasting.playground --list

# Run a shared config while automatically skipping any models whose optional package is not installed
uv run python -m scale_forecasting.main --config configs/ensemble_demo.json --ignore-unavailable-models
```

From Python:

```python
from scale_forecasting.models import filter_available_models, get_model, list_models
from scale_forecasting.playground import model_catalog

# Return only models whose upstream package is importable in the current Python environment
installed = list_models(available_only=True)

# Inspect the full model catalog DataFrame (includes package, package_url, and available columns)
df_catalog = model_catalog()

# Check a single model class directly
cls = get_model("catboost")
print(cls.package, cls.package_url, cls.is_available())
```

---

## Adding a custom model

Adding a new model requires **one file** in `src/scale_forecasting/models/` and **one import line** in `src/scale_forecasting/models/__init__.py`:

1. Copy [`docs/model_template.py`](https://github.com/statmike/scale-forecasting/blob/main/docs/model_template.py) to `src/scale_forecasting/models/my_model.py`.
2. Set `name`, `family`, `package`, `package_url`, and implement `fit(y, X)` and `predict(horizon, X, quantiles)`.
3. End the file with `register(MyModel)` and import `my_model` in `src/scale_forecasting/models/__init__.py`.

Because `src/scale_forecasting` is zipped and shipped dynamically on every job submission, your custom model runs on Dataproc Serverless, Dataproc clusters, and Vertex AI Ray immediately with **zero container image rebuilds**.

See **[Adding a model (`docs/adding_a_model.md`)](./adding_a_model.md)** for the full contract and step-by-step walkthrough.
