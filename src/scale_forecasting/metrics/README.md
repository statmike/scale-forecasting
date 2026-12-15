# Evaluation Metrics (`src/scale_forecasting/metrics/`)

This subpackage implements all **21 evaluation metrics** (16 point metrics and 5 prediction-interval metrics) computed for every `(series, model)` cell during rolling-origin backtesting. It also provides the [`BaseMetric`](./base_metric.py) contract, shared interval helpers ([`_intervals.py`](./_intervals.py)), and the ordered [`METRIC_NAMES`](./__init__.py) tuple that drives BigQuery Data Definition Language (DDL) schemas and leaderboards.

```mermaid
flowchart TD
    oof["1. Out-of-Fold Predictions<br/>y_true · yhat · lower · upper · y_train"]
    cat["2. compute_metrics() (__init__.py)<br/>Evaluates all 21 registered metrics"]

    subgraph panel["3. 21-Metric Evaluation Panel"]
        pt["10 Unscaled Point & Log<br/>wape · smape · mape · maape · ope<br/>mae · rmse · mse · rmsle · bias"]
        sc["4 Training-Scaled Point<br/>mase · mase_seasonal · rmsse · msse<br/>(needs_train_history = True)"]
        gf["2 Goodness-of-Fit & Dispersion<br/>r2 · cv"]
        iv["5 Prediction-Interval Metrics<br/>coverage · interval_width · pinball<br/>interval_score · msis (_intervals.py)"]
        pt --> sc
        gf --> iv
    end

    ddl["4. Downstream Consumers<br/>forecast_metadata DDL (ddl.py)<br/>Point Arm Selection · Leaderboard Views"]

    oof --> cat
    cat --> pt & gf
    sc & iv --> ddl
```

---

## The 21 Built-In Metrics

Every metric below is evaluated per fold during [`backtest.run_backtest`](../backtest/__init__.py) and averaged across folds into `forecast_metadata` (Prediction Interval = PI):

| Metric | File | Category | `direction` | `mean_optimal` | Formula / Interpretation |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `wape` | [`wape.py`](./wape.py) | Point (Relative) | `lower` | `False` | **Weighted Absolute Percentage Error:** $\sum \|y - \hat{y}\| / \sum \|y\|$. Default `backtest.decision_metric`. |
| `smape` | [`smape.py`](./smape.py) | Point (Relative) | `lower` | `False` | **Symmetric MAPE:** $\text{mean}(2\|y - \hat{y}\| / (\|y\| + \|\hat{y}\|))$, bounded in $[0, 2]$. |
| `mape` | [`mape.py`](./mape.py) | Point (Relative) | `lower` | `False` | **Mean Absolute Percentage Error:** $\text{mean}(\|y - \hat{y}\| / \|y\|)$ (`NaN` when any $y_t = 0$). |
| `maape` | [`maape.py`](./maape.py) | Point (Relative) | `lower` | `False` | **Mean Arctangent Absolute Percentage Error:** $\text{mean}(\arctan(\|y - \hat{y}\| / \|y\|))$; finite when $y_t = 0$. |
| `ope` | [`ope.py`](./ope.py) | Point (Relative) | `lower` | `False` | **Overall Percentage Error:** $\|\sum y - \sum \hat{y}\| / \|\sum y\|$; cumulative volume accuracy. |
| `mae` | [`mae.py`](./mae.py) | Point (Scale-Dependent) | `lower` | `False` | **Mean Absolute Error:** $\text{mean}(\|y - \hat{y}\|)$ in native target units. |
| `rmse` | [`rmse.py`](./rmse.py) | Point (Scale-Dependent) | `lower` | `True` | **Root Mean Squared Error:** $\sqrt{\text{mean}((y - \hat{y})^2)}$ in native target units. |
| `mse` | [`mse.py`](./mse.py) | Point (Scale-Dependent) | `lower` | `True` | **Mean Squared Error:** $\text{mean}((y - \hat{y})^2)$. |
| `rmsle` | [`rmsle.py`](./rmsle.py) | Point (Log-Scale) | `lower` | `False` | **Root Mean Squared Logarithmic Error:** $\sqrt{\text{mean}((\ln(1+y) - \ln(1+\hat{y}))^2)}$ (`NaN` if $< 0$). |
| `bias` | [`bias.py`](./bias.py) | Point (Signed) | `zero` | `True` | **Signed Mean Error:** $\text{mean}(\hat{y} - y)$. Positive = over-forecasting; negative = under-forecasting. |
| `mase` | [`mase.py`](./mase.py) | Point (Scaled, `m=1`) | `lower` | `False` | **Mean Absolute Scaled Error (Naive-1):** $\text{MAE}$ divided by in-sample one-step naive error. |
| `mase_seasonal` | [`mase_seasonal.py`](./mase_seasonal.py) | Point (Scaled, `m=P`) | `lower` | `False` | **Seasonal MASE:** $\text{MAE}$ divided by in-sample seasonal-naive error $\text{mean}(\|y_t - y_{t-m}\|)$. |
| `rmsse` | [`rmsse.py`](./rmsse.py) | Point (Scaled, `m=1`) | `lower` | `True` | **Root Mean Squared Scaled Error:** $\text{RMSE}$ divided by in-sample root mean squared naive error. |
| `msse` | [`msse.py`](./msse.py) | Point (Scaled, `m=1`) | `lower` | `True` | **Mean Squared Scaled Error:** $\text{MSE}$ divided by in-sample mean squared naive error ($\text{RMSSE}^2$). |
| `r2` | [`r2.py`](./r2.py) | Goodness-of-Fit | `higher` | `True` | **Coefficient of Determination ($R^2$):** $1 - \sum(y - \hat{y})^2 / \sum(y - \bar{y})^2$. |
| `cv` | [`cv.py`](./cv.py) | Dispersion | `lower` | `True` | **Coefficient of Variation of RMSE:** $\text{RMSE} / \bar{y}$ (`NaN` when $\bar{y} = 0$). |
| `coverage` | [`coverage.py`](./coverage.py) | Interval (`80%` PI) | `higher` | `False` | **Empirical Interval Coverage:** Fraction of actuals inside $[\hat{y}_{\text{lower}}, \hat{y}_{\text{upper}}]$. |
| `interval_width` | [`interval_width.py`](./interval_width.py) | Interval (`80%` PI) | `lower` | `False` | **Mean Interval Sharpness:** $\text{mean}(\hat{y}_{\text{upper}} - \hat{y}_{\text{lower}})$ in native target units. |
| `interval_score` | [`interval_score.py`](./interval_score.py) | Interval (Proper) | `lower` | `False` | **Winkler / Gneiting–Raftery Interval Score ($\alpha = 0.20$):** Width plus $\frac{2}{\alpha}$ out-of-bounds penalty. |
| `pinball` | [`pinball.py`](./pinball.py) | Interval (Quantile) | `lower` | `False` | **Mean Pinball Loss:** Average quantile loss across the $q_{0.10}$ and $q_{0.90}$ bounds. |
| `msis` | [`msis.py`](./msis.py) | Interval (Scaled) | `lower` | `False` | **Mean Scaled Interval Score (M4):** `interval_score` normalized by in-sample seasonal naive error. |

---

## Core Abstractions & Schema Synchronization

Each metric subclasses [`BaseMetric`](./base_metric.py), shares the prediction-interval convention in [`_intervals.py`](./_intervals.py), and declares:
1. **`direction`** (`"lower"`, `"higher"`, or `"zero"`) — Used by `loss_of(name, value)` to rank models consistently in Hyperparameter Optimization (HPO), `inverse_error` weighting, and ensemble pruning.
2. **`mean_optimal: bool`** — Used by [`calibration.py`](../calibration.py) to select the optimal point-forecast arm (`output.point_forecast: "auto"`): squared-error metrics set `True`, while absolute, percentage, log, and interval metrics set `False`.
3. **`needs_train_history`**, **`needs_intervals`**, and **`needs_seasonal_period`** — Declare optional `MetricContext` inputs so plan-time validation warns if a `decision_metric` requires disabled inputs.

The ordered tuple `METRIC_NAMES` in [`__init__.py`](./__init__.py) drives schema generation across [`registry/ddl.py`](../registry/ddl.py), [`registry/write_api.py`](../registry/write_api.py), [`registry/reads.py`](../registry/reads.py), [`review/`](../review/README.md), and [`tests/unit/test_metrics_contract.py`](../../../tests/unit/test_metrics_contract.py).

- **Complete mathematical reference:** [`docs/metrics_reference.md`](../../../docs/metrics_reference.md)
- **Adding a new metric in one file:** [`docs/adding_a_metric.md`](../../../docs/adding_a_metric.md) + [`docs/metric_template.py`](../../../docs/metric_template.py)
