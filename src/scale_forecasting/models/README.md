# Forecasting Models (`src/scale_forecasting/models/`)

This subpackage implements all **37 built-in forecasting models** (31 Python, 4 Vertex AI AutoML, and 2 BigQuery-native SQL models), the [`BaseModel`](./base_model.py) interface, four shared model-family adapters, and the registration factory ([`__init__.py`](./__init__.py)). Each model lives in its own file and registers under one of five **families** (`statistical`, `ml`, `deep_learning`, `automl`, `native`) so [`dag.py`](../dag.py) can route every family to its optimal compute runtime in parallel.

```mermaid
flowchart TD
    base["BaseModel (base_model.py)<br/>fit · predict · fit_panel · predict_panel<br/>feature_attributions · search_space · recondition"]

    subgraph stat["1. statistical (18 Python Models)"]
        naive["Baselines, Spectral & Intermittent (6)<br/>naive_mean · naive_seasonal · naive_drift<br/>naive_moving_average · croston · fft"]
        ets["Smoothing, Theta & Decomposition (7)<br/>theta · auto_theta · holtwinters · autoets<br/>auto_ces · tbats · stl_bagging"]
        ss["ARIMA, State-Space & Additive (5)<br/>auto_arima · sarimax · ucm<br/>kalman · prophet"]
        naive --> ets --> ss
    end

    subgraph ml["2. ml (5 Models via _lag_forecaster.py)"]
        lag["Lag Matrix · @monotone · Explainability<br/>regression_lags · random_forest<br/>lightgbm · xgboost · catboost"]
    end

    subgraph dl["3. deep_learning (8 GPU/CPU Models)"]
        np["Local, Global, @similarity_global & Hybrid<br/>neuralprophet · tide · tft<br/>tsmixer · patchtst"]
        fnd["Open-Weight Foundation Models<br/>chronos_bolt · chronos2<br/>timesfm_torch"]
        np --> fnd
    end

    subgraph managed["4. automl (4) & native (2)"]
        vaml["automl (_vertex_automl_base.py)<br/>vertex_l2l · vertex_tide<br/>vertex_tft · vertex_seq2seq"]
        bq["native (bigquery_native.py)<br/>arima_plus (ARIMA_PLUS / XREG)<br/>timesfm (AI.FORECAST)"]
        vaml --> bq
    end

    base --> naive & np
    ss --> lag
    fnd --> vaml
```

---

## Model Catalogue

The table below lists all **37 registered models**, their source modules, family routing, covariate and explainability capabilities, and upstream packages (Autoregressive Integrated Moving Average = ARIMA; Exponential Smoothing = ETS; Seasonal-Trend decomposition using Loess = STL; Multi-Layer Perceptron = MLP; Hyperparameter Optimization = HPO):

| Model Name | File | Family | Runtime | Upstream Package | Accepts `exog` | Explainability | Training Modes | GPU Support | Description |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `naive_mean` | [`naive_mean.py`](./naive_mean.py) | `statistical` | Python | [`numpy`](https://numpy.org/) | No | Structural | `local` | CPU only | Constant forecast equal to the training sample mean with empirical residual intervals. |
| `naive_seasonal` | [`naive_seasonal.py`](./naive_seasonal.py) | `statistical` | Python | [`numpy`](https://numpy.org/) | No | Structural | `local` | CPU only | Repeats the final observed seasonal cycle (`m` inferred from frequency). |
| `naive_drift` | [`naive_drift.py`](./naive_drift.py) | `statistical` | Python | [`numpy`](https://numpy.org/) | No | Structural | `local` | CPU only | Linear trend connecting the first and last training observations. |
| `naive_moving_average` | [`naive_moving_average.py`](./naive_moving_average.py) | `statistical` | Python | [`numpy`](https://numpy.org/) | No | Structural | `local` | CPU only | Trailing `window`-step simple moving average. |
| `croston` | [`croston.py`](./croston.py) | `statistical` | Python | [`numpy`](https://numpy.org/) | No | Structural | `local` | CPU only | Intermittent-demand decomposition (`classic`, `sba`, or `tsb`) for zero-heavy series. |
| `fft` | [`fft.py`](./fft.py) | `statistical` | Python | [`scipy`](https://scipy.org/) | No | Structural | `local` | CPU only | Discrete Fourier Transform spectral extrapolation with polynomial detrending. |
| `theta` | [`theta.py`](./theta.py) | `statistical` | Python | [`statsmodels`](https://www.statsmodels.org/) | No | Structural | `local` | CPU only | Assimakopoulos–Nikolopoulos Theta method via `statsmodels.ThetaModel`. |
| `auto_theta` | [`auto_theta.py`](./auto_theta.py) | `statistical` | Python | [`statsforecast`](https://nixtlaverse.nixtla.io/statsforecast/) | No | Structural | `local` | CPU only | Automated Theta variant selection (`STM`, `OTM`, `DSTM`, `DOTM`) via `AutoTheta`. |
| `holtwinters` | [`holtwinters.py`](./holtwinters.py) | `statistical` | Python | [`statsmodels`](https://www.statsmodels.org/) | No | Structural | `local` | CPU only | Additive Holt-Winters ETS with automatic fallback on short series. |
| `autoets` | [`autoets.py`](./autoets.py) | `statistical` | Python | [`statsmodels`](https://www.statsmodels.org/) | No | Structural | `local` | CPU only | State-space `ETSModel` with analytical prediction intervals. |
| `auto_ces` | [`auto_ces.py`](./auto_ces.py) | `statistical` | Python | [`statsforecast`](https://nixtlaverse.nixtla.io/statsforecast/) | No | Structural | `local` | CPU only | Automated Complex Exponential Smoothing (`AutoCES`). |
| `tbats` | [`tbats_model.py`](./tbats_model.py) | `statistical` | Python | [`statsforecast`](https://nixtlaverse.nixtla.io/statsforecast/) | No | Structural | `local` | CPU only | Trigonometric seasonality, Box-Cox transform, ARMA errors, Trend, and Seasonal components (`AutoTBATS`). |
| `stl_bagging` | [`stl_bagging.py`](./stl_bagging.py) | `statistical` | Python | [`statsmodels`](https://www.statsmodels.org/) | No | Structural | `local` | CPU only | Bergmeir–Hyndman–Benítez STL decomposition with block-bootstrapped ETS ensembles. |
| `auto_arima` | [`auto_arima.py`](./auto_arima.py) | `statistical` | Python | [`statsforecast`](https://nixtlaverse.nixtla.io/statsforecast/) | Yes | Structural | `local` | CPU only | Hyndman–Khandakar stepwise seasonal ARIMA (`AutoARIMA`) selected by corrected Akaike Information Criterion (AICc). |
| `sarimax` | [`sarimax.py`](./sarimax.py) | `statistical` | Python | [`statsmodels`](https://www.statsmodels.org/) | Yes | Structural | `local` | CPU only | Seasonal ARIMA (`SARIMAX`) with exogenous regressors and state-space intervals. |
| `ucm` | [`ucm.py`](./ucm.py) | `statistical` | Python | [`statsmodels`](https://www.statsmodels.org/) | Yes | Structural | `local` | CPU only | Unobserved Components structural state-space model with local linear trend and trigonometric seasonality. |
| `kalman` | [`kalman.py`](./kalman.py) | `statistical` | Python | [`statsmodels`](https://www.statsmodels.org/) | Yes | Structural | `local` | CPU only | State-space Kalman filter with trigonometric seasonal harmonics and optional AR($p$) state. |
| `prophet` | [`prophet_model.py`](./prophet_model.py) | `statistical` | Python | [`prophet`](https://facebook.github.io/prophet/) | Yes | Structural | `local` | CPU only | Piecewise trend, Fourier seasonality, country holidays, and exogenous covariates. |
| `regression_lags` | [`regression_lags.py`](./regression_lags.py) | `ml` | Python | [`scikit-learn`](https://scikit-learn.org/) | Yes | Two-Tier (Linear) | `local` | CPU only | `Ridge` linear model over `recursive` or `direct` target lags, calendar features, and `exog` with exact linear attributions. |
| `random_forest` | [`random_forest.py`](./random_forest.py) | `ml` | Python | [`scikit-learn`](https://scikit-learn.org/) | Yes | Two-Tier (Deviation) | `local` | CPU only | `RandomForestRegressor` over recursive or direct target lags, calendar features, and `exog`. |
| `lightgbm` | [`lightgbm_model.py`](./lightgbm_model.py) | `ml` | Python | [`lightgbm`](https://lightgbm.readthedocs.io/) | Yes | Two-Tier (TreeSHAP) | `local` | CPU only | `LGBMRegressor` on recursive or direct target lags, calendar features, and `exog` with native TreeSHAP attributions. |
| `xgboost` | [`xgboost_model.py`](./xgboost_model.py) | `ml` | Python | [`xgboost`](https://xgboost.readthedocs.io/) | Yes | Two-Tier (TreeSHAP) | `local` | Optional (`cuda`) | `XGBRegressor` (`tree_method="hist"`) on recursive or direct lags, calendar features, and `exog` with TreeSHAP attributions. |
| `catboost` | [`catboost_model.py`](./catboost_model.py) | `ml` | Python | [`catboost`](https://catboost.ai/) | Yes | Two-Tier (TreeSHAP) | `local` | CPU only | Oblivious trees (`CatBoostRegressor`) over recursive or direct lags, calendar features, and `exog` with native `ShapValues`. |
| `neuralprophet` | [`neuralprophet_model.py`](./neuralprophet_model.py) | `deep_learning` | Python | [`neuralprophet`](https://neuralprophet.com/) | No | Structural | `local`, `global`, `hybrid` | Beneficial (`cuda`) | PyTorch AR-Net with trend, seasonality, and quantile regression across local, global, and hybrid modes. |
| `tide` | [`tide.py`](./tide.py) | `deep_learning` | Python | [`neuralforecast`](https://nixtlaverse.nixtla.io/neuralforecast/) | Yes | Structural | `local`, `global` | Beneficial (`cuda`) | Time-series Dense Encoder (`TiDE`) supporting future, past, and static covariates with `MQLoss` quantiles. |
| `tft` | [`tft.py`](./tft.py) | `deep_learning` | Python | [`neuralforecast`](https://nixtlaverse.nixtla.io/neuralforecast/) | Yes | Structural | `local`, `global` | Beneficial (`cuda`) | Temporal Fusion Transformer (`TFT`) with variable-selection networks and multi-head attention. |
| `tsmixer` | [`tsmixer.py`](./tsmixer.py) | `deep_learning` | Python | [`neuralforecast`](https://nixtlaverse.nixtla.io/neuralforecast/) | Yes | Structural | `local`, `global` | Beneficial (`cuda`) | All-MLP time- and feature-mixing network (`TSMixerx`) with future, past, and static covariates. |
| `patchtst` | [`patchtst.py`](./patchtst.py) | `deep_learning` | Python | [`neuralforecast`](https://nixtlaverse.nixtla.io/neuralforecast/) | No | Structural | `local`, `global` | Beneficial (`cuda`) | Channel-independent subseries-patch Transformer (`PatchTST`) with `MQLoss` quantile heads. |
| `chronos_bolt` | [`chronos_bolt.py`](./chronos_bolt.py) | `deep_learning` | Python | [`chronos-forecasting`](https://github.com/amazon-science/chronos-forecasting) | No | Structural | `local`, `global` | Beneficial (`cuda`) | Amazon Chronos-Bolt zero-shot patch-based T5 foundation model (`base` default; `small`/`mini`/`tiny` selectable). |
| `chronos2` | [`chronos2.py`](./chronos2.py) | `deep_learning` | Python | [`chronos-forecasting`](https://github.com/amazon-science/chronos-forecasting) | Yes | Structural | `local`, `global` | Beneficial (`cuda`) | Amazon Chronos-2 zero-shot foundation model with 3-tier covariates and panel `cross_learning`. |
| `timesfm_torch` | [`timesfm_torch.py`](./timesfm_torch.py) | `deep_learning` | Python | [`timesfm`](https://github.com/google-research/timesfm) | Yes | Structural | `local`, `global` | Beneficial (`cuda`) | Open-weight PyTorch `TimesFM 3.0` (default, with Variate Attention) and `TimesFM 2.5` (`@v2.5`). |
| `vertex_l2l` | [`vertex_l2l.py`](./vertex_l2l.py) | `automl` | Vertex AutoML | [`google-cloud-pipeline-components`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/tabular-data/tabular-workflows/forecasting) | Yes | Two-Tier (Vertex Baseline) | `global` | Optional (`cuda`) | Managed Vertex AI Learn-to-Learn neural architecture search and ensemble with two-tier explainability. |
| `vertex_tide` | [`vertex_tide.py`](./vertex_tide.py) | `automl` | Vertex AutoML | [`google-cloud-pipeline-components`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/tabular-data/tabular-workflows/forecasting) | Yes | Two-Tier (Vertex Baseline) | `global` | Beneficial (`cuda`) | Managed Vertex AI `TiDE` Tabular Workflow with reusable Stage-1 HPO and baseline explanations. |
| `vertex_tft` | [`vertex_tft.py`](./vertex_tft.py) | `automl` | Vertex AutoML | [`google-cloud-pipeline-components`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/tabular-data/tabular-workflows/forecasting) | Yes | Two-Tier (Vertex Baseline) | `global` | Beneficial (`cuda`) | Managed Vertex AI `TFT` Tabular Workflow with attention and baseline attributions. |
| `vertex_seq2seq` | [`vertex_seq2seq.py`](./vertex_seq2seq.py) | `automl` | Vertex AutoML | [`google-cloud-pipeline-components`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/tabular-data/tabular-workflows/forecasting) | Yes | Two-Tier (Vertex Baseline) | `global` | Beneficial (`cuda`) | Managed Vertex AI Sequence-to-Sequence (`Seq2Seq+`) Tabular Workflow with two-tier explainability. |
| `arima_plus` | [`bigquery_native.py`](./bigquery_native.py) | `native` | BigQuery | [`bigquery-ml`](https://cloud.google.com/bigquery/docs/bqml-introduction) | Yes (Future) | Two-Tier (`ML.EXPLAIN_FORECAST`) | `local` | Managed SQL | BigQuery ML `ARIMA_PLUS` and `ARIMA_PLUS_XREG` with country holiday Common Table Expressions (CTEs) and `ML.EXPLAIN_FORECAST`. |
| `timesfm` | [`bigquery_native.py`](./bigquery_native.py) | `native` | BigQuery | [`bigquery-ml`](https://cloud.google.com/bigquery/docs/bqml-introduction) | No | Structural | `local` (zero-shot) | Managed SQL | Zero-shot foundation forecasting via BigQuery `AI.FORECAST` (`TimesFM 2.0`, `2.5` default, or `3.0`). |

---

## Core Abstractions & Shared Adapters

- **[`BaseModel`](./base_model.py):** Declares `name`, `runtime`, `family`, upstream provenance (`package`, `package_url`, `optional_extra`), covariate and explainability flags, `supports_global`/`supports_hybrid`, `gpu_useful(params)`, `lags_covariates_internally`, `fit()`/`predict()`, `fit_panel()`/`predict_panel()`, `search_space(trial)` for Optuna HPO, and `recondition()`/`advance_origin()` for frozen/stale backtesting.
- **[`_lag_forecaster.py`](./_lag_forecaster.py):** Shared tabular engine behind all five `ml` models, supporting `recursive` and `direct` multi-horizon strategies, customizable target lags and calendar features, empirical residual intervals, and Two-Tier attributions (TreeSHAP, exact linear, and importance-weighted deviations).
- **[`_neuralforecast_base.py`](./_neuralforecast_base.py):** Shared adapter for `tide`, `tft`, `tsmixer`, and `patchtst` wrapping Nixtla `neuralforecast` with `MQLoss`, local/global execution, and 3-tier covariate routing (`futr_exog_list`, `hist_exog_list`, `stat_exog_list`).
- **[`_foundation_base.py`](./_foundation_base.py):** Shared adapter for `chronos_bolt`, `chronos2`, and `timesfm_torch` providing zero-shot local and batched panel inference, bounded Least Recently Used (LRU) checkpoint caching, quantile interpolation, and static covariate phase carriers.
- **[`_vertex_automl_base.py`](./_vertex_automl_base.py):** Shared adapter for `vertex_l2l`, `vertex_tide`, `vertex_tft`, and `vertex_seq2seq` providing offline ridge-regression parity for local tests while delegating cloud execution to [`engines/automl_engine.py`](../engines/automl_engine.py).

---

## Reference & Extending

- **Complete model & hyperparameter reference:** [`docs/models_reference.md`](../../../docs/models_reference.md)
- **Adding a new model in one file:** [`docs/adding_a_model.md`](../../../docs/adding_a_model.md) + [`docs/model_template.py`](../../../docs/model_template.py)
