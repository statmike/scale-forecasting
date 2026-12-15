# Forecaster Workbench: Bounds, Quantiles, Econometrics, Scenarios & Reports

Accurate point forecasts are only half the job. Demand planners, supply-chain analysts, and merchandisers still have to enforce physical capacity bounds, prove statistical lift over naive baselines, estimate causal promotional lift, buffer tail risk, and turn forecasts into concrete replenishment, markdown, and assortment plans.

`scale-forecasting` bundles those workflows into an end-to-end **Forecaster Workbench**. Every method runs identically in the zero-cloud local playground (`scale_forecasting.playground`), the Python SDK (`sf.Forecaster`), the built-in Model Context Protocol (MCP) server (`scale_forecasting.mcp`), and distributed Google Cloud jobs.

```mermaid
flowchart TD
    IN_WB["Governed Predictions, OOF & Metadata<br/>Cloud Forecaster (BigQuery) OR Offline BakeOff"]

    subgraph COL1["1. Hygiene, Trust & Similarity"]
        S1["Pre-Fit Hygiene & Bounds<br/>grid_policy · censored_col · SBC<br/>floor / cap · cumulative_round<br/>8 Ensembles · mint_nonneg"]
        S2["Practitioner Trust & Live Drift<br/>7-Q assess() · fva_df (DM/Wilcoxon)<br/>horizon_decay · score_realized<br/>revision_stability · change-points"]
        S3["7-Lens Similarity & NPI<br/>Multi-Modal Kernel · @similarity_global<br/>recommend_substitutes_df<br/>detect_emerging_trends_df · cold_start"]
        S1 --> S2 --> S3
    end

    subgraph COL2["2. Causal, Tail Risk & 7 Solvers"]
        S4["Causal & 5-Stage What-If<br/>@monotone · holiday_window<br/>promo_elasticity_df (Double-ML)<br/>simulate_scenarios (Margin + ROP)"]
        S5["Coherence, ACI & Copula Risk<br/>THieF · cross_temporal_mint · clr/ilr<br/>aci_df · Copula VaR / CVaR<br/>allocate_target Goal-Seek QP"]
        S6["Inventory & 7 LP/MILP Solvers<br/>ROP/SS · optimize_inventory_df<br/>optimize_scenario · clearance · contracts<br/>assortment · prepacks · rebalancing"]
        S4 --> S5 --> S6
    end

    REP["12-Tab Self-Contained HTML & JSON Report (export_report)"]

    IN_WB --> S1 & S4
    S3 & S6 --> REP

    classDef data fill:#E8F0FE,stroke:#4285F4,stroke-width:2px,color:#174EA6
    classDef config fill:#FEF7E0,stroke:#F9AB00,stroke-width:2px,color:#7A5A00
    classDef compute fill:#E6F4EA,stroke:#34A853,stroke-width:2px,color:#0D652D
    classDef semantic fill:#F3E8FD,stroke:#9334E6,stroke-width:2px,color:#5B1799
    classDef decision fill:#E4F7FB,stroke:#12B5CB,stroke-width:2px,color:#005A66
    class IN_WB data
    class S1 config
    class S2,S3 compute
    class S4,S5 semantic
    class S6,REP decision
```

---

## 1. Physical Bounds, Non-Negative Hierarchies & Smart Ensembles

Operational forecasts must obey physical rules—non-negative unit demand, warehouse or hotel capacity ceilings, and integer shipment packs—while keeping noisy tail models out of ensembles.

### Declarative `output`, `ensemble`, and `hierarchy` guardrails

The table below maps each declarative `RunConfig` guardrail—spanning Out-of-Fold (OOF) ensembling and Minimum Trace (MinT) reconciliation—to its operational effect:

| Config Path | Type / Values | Default | Operational Purpose |
| :--- | :--- | :--- | :--- |
| `output.floor` | `float \| null` | `null` | Clips point forecasts (`yhat`), intervals (`yhat_lower`, `yhat_upper`), and all quantiles at a lower bound (e.g., `0.0` for non-negative physical demand). |
| `output.cap` | `float \| null` | `null` | Clips point forecasts, intervals, and quantiles at a static ceiling (e.g., `100.0` for utilization percentages or fixed plant capacity). |
| `output.floor_col` / `output.cap_col` | `str \| null` | `null` | Reads dynamic per-series, per-date floor or ceiling bounds directly from a source column (e.g., store shelf capacity or min safety stock). |
| `output.integer_rounding` | `"none"` \| `"round"` \| `"ceil"` \| `"floor"` \| `"cumulative_round"` | `"none"` | Rounds discrete unit forecasts after interval calibration. `"cumulative_round"` applies error-diffusion rounding so multi-step horizon totals are preserved without systematic downward bias on slow movers. |
| `ensemble.strategies` | `list[str]` | `["median"]` | Supports 8 strategies: `"mean"`, `"median"`, `"inverse_error"`, `"champion"` (per-series OOF winner), `"horizon_specialist"` (per-series, per-horizon-bucket OOF weights), `"nnls"`, `"ridge"`, and `"xgb"`. |
| `ensemble.top_k` | `int \| null` | `null` | Prunes the candidate pool per series to the top-$K$ lowest-error base models before computing ensemble weights. |
| `ensemble.parsimony_margin` | `float` | `0.0` | Complexity guardrail (e.g., `0.01` = 1%): if a complex model or ensemble does not beat the simplest baseline (`naive_seasonal` / `theta`) by at least this relative margin on OOF folds, `"champion"` falls back to the simpler model. |
| `ensemble.variant_policy` | `"all"` \| `"best_per_base_model"` \| `"primary_only"` | `"all"` | Controls how `<base_model>@<tag>` variants participate in ensemble blending (`"best_per_base_model"` selects the single best variant per `(ts_id, base_model)` before blending). |
| `hierarchy.reconciliation_methods` | `list[str]` | `["bottom_up", "wls_struct", "mint_shrink"]` | Supports 9 methods including `"mint_nonneg"` (active-set non-negative Minimum Trace projection) and `"cross_temporal_mint"` (simultaneous cross-sectional and temporal reconciliation) so reconciled bottom-level SKU forecasts are guaranteed $\ge 0$ and sum coherently across the tree and calendar. |

All 8 ensemble strategies automatically propagate conformal prediction intervals (`yhat_lower`, `yhat_upper`) and score all 5 interval evaluation metrics (`coverage`, `pinball`, `interval_score`, `interval_width`, Mean Scaled Interval Score (`msis`)) alongside the 16 point metrics.

---

## 2. Multi-Quantile Fans, Newsvendor Targets & Pre-Fit Hygiene

Inventory replenishment and safety-stock systems depend on full probability fans (`p10`, `p25`, `p50`, `p75`, `p90`, `p95`, `p99`) and asymmetric cost trade-offs rather than symmetric mean forecasts.

### Multi-percentile fans & Newsvendor critical fractile (`output`)

Use the `output` knobs below to emit monotonic multi-quantile fans or shift point forecasts directly to a service-level or Newsvendor cost target:

| Config Path | Type / Values | Default | Operational Purpose |
| :--- | :--- | :--- | :--- |
| `output.quantiles` | `list[float]` | `[]` | Emits empirical conformal quantiles (such as `[0.1, 0.25, 0.5, 0.75, 0.9, 0.95]`) into `quantiles` (`{"p10": ..., "p95": ...}`) with **Chernozhukov et al. (2010) monotone rearrangement** so $q_{\tau_1}(t) \le q_{\tau_2}(t)$ holds at every horizon step. |
| `output.target_quantile` | `float \| null` | `null` | Shifts the primary `yhat` column to a target service-level percentile $\tau \in (0, 1)$ (for example, `0.90` for a 90% cycle service level). |
| `output.underage_cost` / `output.overage_cost` | `float \| null` | `null` | Computes the **Newsvendor critical fractile** $\tau^* = c_u / (c_u + c_o)$ from unit stockout cost $c_u$ (`underage_cost`) and holding/spoilage cost $c_o$ (`overage_cost`), setting `yhat` to the profit-maximizing order quantity $q_{\tau^*}$. |

### Fold-safe pre-fit hygiene & Syntetos–Boylan–Croston (SBC) regime routing (`data` & `features`)

Every pre-fit transformation runs **strictly inside each backtest fold** (`ds <= cutoff_date`) so future observations never leak into historical training windows. The table below lists each hygiene and regime-routing control:

| Config Path | Type / Values | Default | Operational Purpose |
| :--- | :--- | :--- | :--- |
| `data.grid_policy` | `"none"` \| `"zero_fill"` \| `"fill_zero"` \| `"ffill"` \| `"linear"` | `"none"` | Regularizes ragged timestamp grids to `data.freq` before fitting (`"zero_fill"` for missing Point-of-Sale (POS) transaction days; `"ffill"` or `"linear"` for sensor or inventory snapshots). |
| `data.trim_leading_zeros` | `bool` | `false` | Strips pre-launch leading zeros before the first non-zero demand observation so newly launched products are not fit on pre-existence zeros. |
| `features.trading_days` | `bool` | `false` | Adds calendar business-day counts (`trading_days_in_period`) for monthly and weekly series to separate calendar-length noise from real demand changes. |
| `features.censored_col` | `str \| null` | `null` | Column flagging historical stockout or capacity-censored dates (`1`/`True`); treats censored observations as missing actuals and imputes uncensored demand within each training fold. |
| `features.outlier_policy` | `"none"` \| `"winsorize"` \| `"interpolate"` \| `"flag"` \| `"stl_resid"` | `"none"` | Detects unflagged historical spikes exceeding `outlier_sigma` seasonal Median Absolute Deviations (MADs) and winsorizes, interpolates, or flags them while **preserving rows where `promo_flag` or `is_holiday` is active**. |
| `features.outlier_sigma` | `float` | `3.5` | Robust seasonal-MAD threshold ($\ge 1.5$) for `outlier_policy`. |
| `features.regime_routing` | `bool` | `false` | Classifies each series using the **Syntetos–Boylan–Croston (SBC) matrix** (Average Demand Interval (`ADI`) vs. Squared Coefficient of Variation ($CV^2$) into `smooth`, `erratic`, `intermittent`, or `lumpy`) and routes `intermittent`/`lumpy` series away from smooth continuous models unless intermittent-capable (`croston`, `naive_*`, tree models). |

---

## 3. Econometric Diagnostics, Promo Elasticity, Lead-Time Rollups & Full-Chain What-If Scenarios

Every Sales and Operations Planning (S&OP) and merchandising review comes down to three questions: Did complex models add statistically significant value over a naive baseline? What is the true causal price elasticity and net promo lift after removing seasonal confounding, post-promo pull-forward dips, and cross-SKU cannibalization? And what happens to units, hierarchy totals, gross profit, and inventory reorder points when you change next month's promo or price plan?

The pure offline modules [`scale_forecasting.diagnostics`](./api/review.md), [`scale_forecasting.monotonicity`](./api/monotonicity.md), [`scale_forecasting.holiday_window`](./api/holiday_window.md), [`scale_forecasting.elasticity`](./api/elasticity.md), and [`scale_forecasting.scenarios`](./api/review.md) answer all three end to end. The diagram below connects causal guardrails to the 5-stage counterfactual simulator:

```mermaid
flowchart TD
    classDef causal fill:#E8F0FE,stroke:#4285F4,stroke-width:1.5px,color:#174EA6
    classDef chain fill:#E6F4EA,stroke:#34A853,stroke-width:1.5px,color:#0D652D

    subgraph Causal["1. Causal & Econometric Guardrails"]
        C1["Monotonic Sign Constraints (monotonicity.py)<br/>monotonic_constraints = {'price': -1, 'promo': 1}<br/>@monotone on all 5 ML models"]:::causal
        C2["Moving-Holiday Windows (holiday_window.py)<br/>pre_holiday_days=7 · post_holiday_days=3<br/>lead/lag ramps & holiday_offset_days"]:::causal
        C3["Double/Debiased ML (elasticity.py)<br/>Cross-fitted partialing-out decomposition<br/>baseline · promo lift · pull-forward · cannibalization"]:::causal
        C1 & C2 --> C3
    end

    subgraph Chain["2. 5-Stage Counterfactual Simulator (scenarios.py)"]
        S_1["Stage 1: Shock Future Covariates<br/>apply_scenario_shocks (+ / * / =)<br/>on price & promo trajectories"]:::chain
        S_2["Stage 2: Refit-Free Model & Ensemble<br/>Base models + winning ensemble<br/>(mean / nnls / ridge / champion)"]:::chain
        S_3["Stage 3: Coherent Reconciliation<br/>mint_nonneg projection<br/>(0.000000 coherence discrepancy)"]:::chain
        S_4["Stage 4: Gross Profit & Margin Delta<br/>(p_scen - c)*yhat_scen - (p_0 - c)*yhat_0"]:::chain
        S_5["Stage 5: Operational Inventory Impact<br/>delta_reorder_point (ΔROP)<br/>delta_safety_stock (ΔSS) · Δorder_qty"]:::chain
        S_1 --> S_2 --> S_3
        S_3 --> S_4 & S_5
    end

    Causal --> Chain
```

The table below lists each econometric diagnostic, inventory policy, and scenario-simulation entrypoint:

| Function / SDK Method | Purpose & Key Outputs |
| :--- | :--- |
| `sf.compute_fva(oof_df, ...)` / `bo.fva_df()` / `forecaster.fva_df()` | Computes the **Forecast Value Added (FVA)** waterfall (`Baseline` $\to$ `Statistical` $\to$ `ML` $\to$ `Deep Learning` $\to$ `AutoML` $\to$ `Ensemble`) with `fva_vs_baseline_pct`, **Sibling Covariate Lift (`covariate_fva_pct`)**, **Sibling Pooling Lift (`pooling_fva_pct`)**, `pct_series_beating_baseline`, **Harvey–Leybourne–Newbold (1997) modified Diebold–Mariano** `dm_stat` & `dm_pvalue`, and **paired Wilcoxon** `wilcoxon_pvalue`. |
| `sf.promo_elasticity_df(data, cfg, ...)` / `bo.promo_elasticity_df()` / `forecaster.promo_elasticity_df()` | Performs **Robinson (1988) / Chernozhukov et al. (2018) Double/Debiased ML** cross-fitted partialing-out against seasonal/trend/holiday baseline nuisance controls to decompose demand into `baseline_yhat`, `incremental_promo_lift`, `pull_forward_dip` (post-promo pantry-loading slump), `cannibalization_effect` (leave-one-out peer promo halo/cannibalization), `price_effect`, and `net_causal_elasticity` vs. `naive_ols_elasticity`. Pair with `forecaster.plot_promo_elasticity()` and `sf.summarize_promo_elasticity()`. |
| `sf.compute_horizon_decay(oof_df, ...)` / `bo.horizon_decay_df()` / `forecaster.horizon_decay_df()` | Evaluates accuracy and empirical interval coverage at each step $h = 1 \dots H$ and identifies `crossover_step` ($h^*$), the first lead-time step where a model's error exceeds the baseline. |
| `sf.compute_bias_report(oof_df)` / `bo.bias_df()` / `forecaster.bias_df()` | Audits per-`(ts_id, model_type)` signed `bias_pct`, **Trigg / APICS Tracking Signal** ($\text{TS} = \sum e_t / \text{MAD}$), `max_over_streak`, `max_under_streak`, and `bias_status` (`unbiased`, `over_forecasting`, `under_forecasting`). |
| `sf.rollup_time(predictions_df, freq="W", oof_df=...)` / `bo.rollup_time(...)` | Aggregates daily/weekly forecasts to Weekly (`"W"`), Monthly (`"MS"`), Quarterly (`"QS"`), or $L$-day supplier lead-time windows (`window=7`) using **empirical AR(1) multi-step error covariance** so cumulative uncertainty bands are realistic rather than naively summed. |
| `sf.compute_inventory_policy(predictions_df, oof_df=..., ...)` / `bo.inventory_policy_df(...)` / `forecaster.inventory_policy_df(...)` | Translates non-stationary forward forecasts ($\hat{y}_1 \dots \hat{y}_H$), empirical AR(1) residual autocorrelation ($\hat{\rho}_1$ from `oof_df`), and supplier lead-time variability ($\mu_L, \sigma_L$) into continuous-review $(s, S)$ and periodic-review $(R, S)$ **Reorder Points (`reorder_point`)**, **Calibrated Safety Stock (`safety_stock` vs. `naive_iid_safety_stock` and `naive_linear_safety_stock`)**, **Order-Up-To Levels (`order_up_to_level`)**, **Recommended Order Quantities (`recommended_order_qty` with `min_order_qty` & `order_multiple` lot-sizing)**, and **Expected Holding vs. Stockout Cost** across **Cycle Service Level ($\alpha$)**, **Unit Fill Rate ($\beta$ via standard normal loss $G(z)$)**, or **Newsvendor Critical Fractile ($\alpha^* = c_u / (c_u + c_o)$)**. |
| `sf.plot_inventory_policy(policy_df)` / `bo.plot_inventory_policy(...)` / `forecaster.plot_inventory_policy(...)` | Plots a horizontal stacked bar chart of Lead-Time Demand ($\mu_L$), Calibrated Safety Stock (`SS`), Review-Period Demand ($R$), current Inventory Position (`IP`), and annotated Recommended Order Quantities ($Q$). |
| `sf.simulate_scenarios(..., unit_cost=..., reconcile=True, include_inventory_impact=True)` / `forecaster.simulate_scenarios(...)` | Runs counterfactual future covariate trajectories (additive `+`, multiplicative `*`, or override `=` shocks to `price_index`, `promo_flag`, etc.) across base models and winning ensembles, reconciles hierarchy nodes via `mint_nonneg` (`0.000000` coherence discrepancy), and computes delta units (`delta_yhat`, `delta_pct`), revenue (`delta_revenue`), gross profit (`baseline_gross_margin`, `scenario_gross_margin`, `gross_margin_delta`, `gross_margin_delta_pct`), and replenishment shifts (`delta_reorder_point`, `delta_safety_stock`, `delta_order_qty`). |
| `sf.list_monotonic_models()` / `sf.audit_scenario_monotonicity(sim_df)` / `forecaster.audit_monotonicity_df(sim_df)` | Discovers all models with native training-time monotonic sign constraints (`supports_monotonic_constraints = True`: `lightgbm`, `xgboost`, `catboost`, `random_forest`, `regression_lags`) and audits counterfactual scenario runs for directional sign violations (`n_violations`, `violation_rate`, `max_violation`, `status = "PASS" \| "VIOLATION"`). |

---

## 4. Realized Drift, Revision Stability, Exception Triage & Executive HTML Reports

Once forecasts go live, you need to monitor accuracy as actuals arrive and catch run-to-run instability before it disrupts supply plans. [`scale_forecasting.diagnostics`](./api/review.md) and [`scale_forecasting.report`](./api/review.md) close that operational loop.

The table below summarizes live drift monitoring, whipsaw tracking (Mean Absolute Revision (`mar`)), exception triage, and single-file Key Performance Indicator (KPI) reporting:

| Capability | Function / SDK / CLI Entrypoint | What It Detects & Produces |
| :--- | :--- | :--- |
| **Realized Accuracy & Live Drift** | `sf.compute_realized_accuracy(pred_df, actuals_df, oof_df=...)`<br/>`forecaster.score_realized(actuals_df)` | Joins published forecasts against newly arrived actuals, scores all 21 metrics + realized interval coverage, and flags `drift_flagged = True` when live error exceeds `drift_threshold` $\times$ backtest OOF expectation (`drift_ratio`). |
| **Cross-Run Revision Stability ("Whipsaw")** | `sf.compute_revision_stability(runs_predictions)`<br/>`forecaster.revision_stability_df([run_1, run_2, ...])` | Compares overlapping forecast target dates across consecutive runs (`run_t-2`, `run_t-1`, `run_t`) to measure Mean Absolute Revision (`mar`), Revision CoV (`revision_cov`), and `max_single_step_jump_pct`, flagging supply-chain whipsaw (`whipsaw_flagged`). |
| **Top-$N$ Exception Triage Queue** | `sf.compute_exceptions_queue(...)`<br/>`bo.exceptions_df()` · `forecaster.exceptions_df()` | Ranks `(ts_id, model_type)` cells by a composite `severity_score` across 5 operational flags (`worse_than_naive`, `chronic_bias`, `realized_drift`, `whipsaw_jump`, `capacity_ceiling_hit`) with plain-English `exception_reasons`. |
| **Self-Contained HTML & JSON Report** | `sf.export_report(target, "report.html", write_json=True)`<br/>`python -m scale_forecasting.report --out report.html` | Exports a single-file, zero-server interactive `.html` report (and optional `.json` sidecar) with KPI cards, SVG FVA waterfall + DM significance badges, Double-ML Promo Elasticity & Full-Chain Scenario Margin/Inventory cards, Top-Down Goal-Seek Allocation card, filterable Exception Triage table, SVG Horizon Decay & Bias tables, Operational Inventory Policy (`ROP` / `SS` / `Order-Up-To`) tab, and an interactive client-side Series & Multi-Quantile Fan Explorer. |

---

## 5. Model Variants (`<base_model>@<tag>`), Ablation Ladders & Cross-Run Cell Borrowing

Forecasters regularly need to test whether future promo calendars, `@monotone` sign constraints, or cross-series global pooling actually improve accuracy over simpler fits—without re-running unchanged models from scratch.

The table below lists the variant-tagging, ablation-ladder, and BigQuery cell-borrowing controls:

| Surface / Config Knob | Type / Values | Purpose |
| :--- | :--- | :--- |
| `<base_model>@<tag>` in `models` & `model_params` | e.g., `"xgboost@univariate"`, `"lightgbm@monotone"`, `"regression_lags@monotone"`, `"naive_mean@transform_ilr"`, `"tide@local_cov_all"` | Runs multiple configurations of the same base estimator in a single run, with per-variant hyperparameters, economic sign constraints (`@monotone`), compositional log-ratio transforms (`@transform_clr`, `@transform_ilr`), and covariate/scope overrides (`training_mode`, `use_covariates`, `future_covariates`, `past_covariates`, `static_covariates`, `exog_lags`). |
| `features.include_univariate_baselines` | `bool` (`false`) | Automatically appends `<model>@univariate` for every covariate-capable model in `models`. |
| `features.ablation_modes` & `features.ablation_models` | `list[AblationMode]`, `list[str] \| null` | Expands a full or targeted covariate/scope ablation ladder (`"univariate"`, `"cov_future_only"`, `"cov_past_only"`, `"cov_static_only"`, `"cov_all"`, `"local_cov_all"`, `"local_univariate"`, `"global_cov_all"`, `"global_univariate"`), deduplicating equivalent `(training_mode, cov_profile)` specs automatically. |
| `forecaster.variant_matrix()` | `pd.DataFrame` | Offline preflight table showing every expanded variant's `scope_capability` (`local`, `global`, `hybrid`), `training_mode`, dynamic `cov_profile` (`univariate`, `cov_future_only`, `cov_future_past`, `cov_all`, `cov_custom`), `covariates_used`, `monotonic_constraints`, and deterministic `model_spec_hash`. |
| `compute.reuse_prior_runs` & `data.snapshot_millis` | `bool` (`false`), `int \| null` | Queries BigQuery before compute launch for prior `COMPLETED` cells matching `(source_table, snapshot_millis, ts_id, model_type, model_spec_hash)`, copies matching `forecast_metadata`, `forecast_predictions`, and `backtest_oof` rows (`borrowed_from_run_id`), and skips or narrows cloud compute jobs to only the uncached models/series. Overridden by `--force`. |

---

## 6. Temporal & Cross-Temporal Reconciliation (THieF), Compositional Simplex Transforms & Top-Down Goal-Seek QP

Enterprise Sales and Operations Planning (S&OP) and financial planning require three mathematical coherence guarantees beyond cross-sectional tree reconciliation:

1. **Three-Mode Reconciliation & Coherent Sample Paths (Temporal Hierarchies for Forecasting (`THieF`), [`temporal_reconciliation.py`](./api/temporal_reconciliation.md)):** `HierarchyConfig` supports Mode 1 (`spatial_only`, `spatial_weight_alpha = 1.0`), Mode 2 (`temporal_only`, `levels = []` with `reconcile_temporal = true` and Out-of-Fold (OOF) metric recomputation), and Mode 3 (`cross_temporal = true`, `"cross_temporal_mint"` raced side by side against pure spatial `<model>_mint_shrink` / `<model>_mint_nonneg` with `spatial_temporal_weight = "auto"` or float $\alpha \in [0, 1]$), plus `sample_coherent_paths(n_paths=200)`.
2. **Compositional Simplex Coherence ([`simplex.py`](./api/simplex.md)):** Market-share, category-mix, and budget-allocation panels on the simplex $\mathcal{S}^D = \lbrace x \in (0, S)^D : \sum_{j=1}^D x_{t,j} = S\rbrace$ ($S = 1.0$ or $100.0$) use Aitchison Centered Log-Ratio (`clr`) or Egozcue Isometric Log-Ratio (`ilr`) Helmert transforms (`features.transform = "clr" | "ilr"`, `<model>@transform_clr`, `<model>@transform_ilr`) with Martín-Fernández multiplicative zero replacement and post-blend `enforce_simplex_closure()` so forecasts stay strictly inside $(0, S)$ and sum to $S$ (`verify_simplex < 1e-6`).
3. **Top-Down Goal-Seek & Smooth Multi-Period Target Allocation ([`goal_seek.py`](./api/goal_seek.md)):** When executives set a top-down target on `"__total__"` or a regional sub-tree (such as `+8%` Q4 volume or \$50M revenue) while locking contractual SKUs and enforcing warehouse capacity bounds $[l_i, u_i]$, `forecaster.allocate_target(..., smoothness_weight=10.0)` solves the precision-weighted convex Quadratic Program (QP) $\min_b \frac{1}{2}(b - \hat{b})^\top W^{-1}(b - \hat{b}) + \frac{\lambda_{\text{smooth}}}{2}\|D(b - \hat{b})\|_2^2$ subject to $C b = d$ and $l \le b \le u$, propagating adjustments into reconciled nodes, gross margin (`gross_margin_delta`), and inventory policy (Reorder Point ($\Delta\text{ROP}$) and Safety Stock ($\Delta\text{SS}$)).

The diagram below shows how temporal reconciliation, simplex closure, and constrained goal-seek connect:

```mermaid
flowchart TD
    subgraph THieF["1. 3-Mode Reconciliation & Coherent Paths"]
        T1["Non-Overlapping Temporal Buckets (THieF)<br/>Factors k in {12, 6, 4, 3, 2, 1} (MS)<br/>or {28, 14, 7, 1} (D)"]
        T2["3 Modes: spatial · temporal · cross_temporal<br/>spatial_temporal_weight = 'auto' | float<br/>Side-by-Side Leaderboard"]
        T3["Simultaneous S_cs x S_temp Projection<br/>verify_cross_temporal_coherence < 1e-6<br/>sample_coherent_paths(n_paths=200)"]
        T1 --> T2 --> T3
    end

    subgraph Simplex["2. Compositional Simplex Pipeline"]
        X1["Martín-Fernández Zero Replacement<br/>Handles 0.0 and S (1.0 or 100.0)<br/>Boundary Shares Safely"]
        X2["Forward Aitchison Log-Ratio Transform<br/>CLR (Centered) or ILR (Helmert Basis V)"]
        X3["Inverse Softmax & Ensemble Closure<br/>0 < yhat < S across panel<br/>verify_simplex < 1e-6"]
        X1 --> X2 --> X3
    end

    subgraph GoalSeek["3. Smooth Top-Down Goal-Seek QP"]
        G1["Targets, Locks, Bounds & Smoothness<br/>targets={'__total__': 1200} · locked_nodes<br/>bounds · smoothness_weight=10.0"]
        G2["MinT / WLS + Roughness Convex QP<br/>Precision-weighted target allocation<br/>with temporal smoothing penalty"]
        G3["Full-Chain Margin & Inventory Output<br/>allocated_yhat · adjustment_pct<br/>gross_margin_delta · delta_reorder_point"]
        G1 --> G2 --> G3
    end

    THieF & Simplex --> GoalSeek

    classDef compute fill:#E6F4EA,stroke:#34A853,stroke-width:1.5px,color:#0D652D
    classDef data fill:#E8F0FE,stroke:#4285F4,stroke-width:1.5px,color:#174EA6
    classDef decision fill:#FEF7E0,stroke:#F9AB00,stroke-width:1.5px,color:#7A5A00
    class T1,T2,T3 compute
    class X1,X2,X3 data
    class G1,G2,G3 decision
```

The table below lists the SDK entrypoints, key parameters, and outputs for all three coherence engines:

| Capability | SDK / Workbench Entrypoint | Key Parameters & Outputs |
| :--- | :--- | :--- |
| **Temporal & Cross-Temporal Reconciliation (`THieF`) & Coherent Paths** | `forecaster.temporal_reconcile_df(method="cross_temporal_mint")`<br/>`forecaster.sample_coherent_paths(n_paths=200)`<br/>`sf.reconcile_temporal_forecasts(preds_df, history_df=...)`<br/>`sf.reconcile_cross_temporal(preds_df, spec, spatial_temporal_weight="auto")` | Reconciles per-series or panel forecasts across temporal factors (`aggregations=[3, 6, 12]`, `[7, 14, 28]`, `[4, 13, 52]`) and optional cross-sectional `HierarchySpec`, recording `out_df.attrs["cross_temporal_diagnostics"]`. Verify with `sf.verify_temporal_coherence()`, `sf.verify_cross_temporal_coherence()`, and simulate joint trajectories via `sf.sample_coherent_paths()`. |
| **Compositional Simplex Transforms (`clr` & `ilr`)** | `features={"transform": "ilr", "simplex_sum": 100.0}`<br/>`models=["lightgbm@transform_ilr", "ridge_lags@transform_clr"]`<br/>`sf.forecast_simplex_panel(panel_df, horizon=6, transform="ilr")` | Maps $D$-part compositional shares to unconstrained log-ratio space and closes predictions (including `Forecaster.evolve(target="ensemble")`) back onto the simplex $\sum_{j=1}^D \hat{y}_{t,j} = S$. Verify with `sf.verify_simplex(preds_df, simplex_sum=100.0)`. Automatically detected by `Forecaster.profile_data()` (`is_compositional_simplex=True`) and reported in `f.assess()` Question 5. |
| **Top-Down Goal-Seek Target Allocation QP (`smoothness_weight`)** | `forecaster.allocate_target(1200.0, locked_nodes=[...], floor=0.0, cap=500.0, smoothness_weight=10.0)`<br/>`bo.allocate_target(targets={"__total__": 1200.0}, smoothness_weight=5.0)`<br/>`sf.allocate_forecast_target(preds_df, targets=..., ...)` | Solves the constrained QP (raising `sf.GoalSeekInfeasibleError` with an exact diagnostic message if locks or bounds make the target mathematically unreachable) with optional $\ell_2$ first-difference trajectory smoothing (`smoothness_weight`) and returns `baseline_yhat`, `allocated_yhat`, `adjustment_delta`, `adjustment_pct`, `is_locked`, `bound_hit`, plus optional `gross_margin_delta` and `delta_reorder_point`. Visualize with `forecaster.plot_goal_seek(goal_seek_df)` or pass `goal_seek_df=...` to `export_report()`. |

---

## 7. Cold-Start Transfer, Online ACI, Copula Risk & Prescriptive Optimization

Probabilistic forecasts become directly actionable when they handle brand-new launches, adapt to post-shock drift, model cross-SKU tail risk, and optimize inventory or promo calendars under real working-capital limits.

These modules bridge forecasting to **closed-loop prescriptive supply-chain and commercial decisions** across New Product Introductions (NPIs), Adaptive Conformal Inference (ACI), joint Value at Risk (VaR) / Conditional Value at Risk (CVaR) copulas, Minimum Order Quantity (MOQ) inventory optimization, and Double/Debiased Machine Learning (Double-ML) price/promo calendars:

```mermaid
flowchart TD
    subgraph CS["1. Cold-Start & NPI Transfer (cold_start.py)"]
        CS1["cold_start_transfer_df · match_cold_start_donors<br/>analog_transfer · bass_diffusion · weibull_lifecycle"]
    end
    subgraph Risk["2. Online ACI & Copula Tail Risk"]
        R1["aci_df (Gibbs & Candes 2021 + normalized)<br/>sample_trajectories (Gaussian / Student-t)<br/>tail_risk_df (VaR / CVaR)"]
    end
    subgraph Presc["3. Portfolio Inventory & Scenario Optimization"]
        P1["optimize_inventory_df (budget · volume · MOQ)<br/>optimize_scenario (Double-ML + CVaR profit)"]
    end
    CS --> Risk --> Presc

    classDef config fill:#FEF7E0,stroke:#F9AB00,stroke-width:1.5px,color:#7A5A00
    classDef compute fill:#E8F0FE,stroke:#4285F4,stroke-width:1.5px,color:#174EA6
    classDef decision fill:#E6F4EA,stroke:#34A853,stroke-width:1.5px,color:#0D652D
    class CS1 config
    class R1 compute
    class P1 decision
```

The table below maps each cold-start, risk, and prescriptive optimization capability to its SDK entrypoint and outputs:

| Capability | SDK / Workbench Entrypoint | Key Parameters & Outputs |
| :--- | :--- | :--- |
| **Cold-Start & NPI Analog Donor Transfer** | `features={"cold_start_transfer": True, "cold_start_min_obs": 14, "cold_start_method": "auto"}`<br/>`forecaster.cold_start_transfer_df(method="auto", top_k_donors=3)`<br/>`sf.cold_start_transfer_df(panel_df, min_obs=14)` | Matches ultra-short-history series (`n < min_obs`) to mature donor peers using static metadata, hierarchy lineage, and normalized early-ramp shape (`analog_transfer`), or fits parametric `bass_diffusion` ($p, q, m$) and `weibull_lifecycle` curves with empirical-Bayes shrinkage. Automatically evaluated as Branch 2c (`cold_start_analog_transfer`) in `Forecaster.auto()` and surfaced in `f.assess()` Question 4. |
| **Online Adaptive Conformal Inference (ACI)** | `output={"calibration_method": "aci_normalized", "aci_gamma": 0.05}`<br/>`forecaster.aci_df(gamma=0.05, normalized=True, horizon_delay=True)`<br/>`sf.compute_aci_df(oof_df, predictions_df=..., gamma=0.05)` | Updates the effective miscoverage rate $\alpha_{t+1} = \text{clip}(\alpha_t + \gamma(\alpha - \text{err}_{t-h+1}), [0.001, 0.999])$ online under distribution shift (`aci`) and scales intervals by an exponentially weighted volatility estimate $\hat{\sigma}_t$ (`aci_normalized`), guaranteeing finite-sample long-run coverage recovery after structural breaks. |
| **Joint Cross-Series & Cross-Horizon Copula Trajectories & Tail Risk** | `forecaster.sample_trajectories(n_paths=500, copula_type="auto")`<br/>`forecaster.tail_risk_df(alphas=(0.90, 0.95, 0.99), window=7)`<br/>`sf.sample_trajectories(preds_df, oof_df=..., copula_type="student_t")` | Fits shrinkage-regularized Gaussian or heavy-tailed Student-$t$ copulas ($\nu=4$) over Out-of-Fold (OOF) residual rank correlations across $(H \times N)$ series-horizon cells, enforces non-negative `floor`/`cap`, simplex closure, and hierarchical coherence per path, and computes portfolio `var_alpha`, `cvar_alpha`, `stockout_prob`, and `expected_shortfall_cost`. |
| **Multi-SKU Portfolio-Constrained Inventory Optimizer** | `forecaster.optimize_inventory_df(max_budget=50000.0, max_volume=1200.0, target_portfolio_fill_rate=0.96, uncertainty_source="copula")`<br/>`sf.optimize_inventory_portfolio(preds_df, oof_df=..., max_budget=...)` | Solves joint multi-SKU replenishment (`recommended_order_qty`, `reorder_point`, `safety_stock`, `achieved_service_level`, `expected_total_cost`, `shadow_price_budget`) under shared working-capital (`max_budget`), warehouse capacity (`max_volume`), aggregate fill-rate (`target_portfolio_fill_rate`), and discrete `vendor_moq` / `order_multiple` constraints using either analytical or copula-trajectory distributions. Visualize with `forecaster.plot_inventory_frontier()`. |
| **Prescriptive Price & Promo Calendar Optimizer** | `forecaster.optimize_scenario(objective="risk_adjusted_profit", price_bounds=(-0.10, 0.10), max_promo_days=3, min_cooldown_days=2, risk_aversion_lambda=0.3)`<br/>`sf.optimize_scenario(panel_df, config=..., objective="gross_profit")` | Optimizes the forward price and promotional calendar over the Double-ML causal response surface (`elasticity.py`)—incorporating own-price elasticity, promo lift, post-promo pull-forward dip, cross-SKU halo/cannibalization, hierarchical coherence, and inventory holding/stockout cost—subject to price bounds, promo frequency/cooldown rules, margin floors, and capacity caps. Visualize with `forecaster.plot_optimal_scenario()`. |

---

## 8. Multi-Lens & Multi-Modal Time-Series Similarity, Merchandising Intelligence & Similarity-Woven Decisioning

Comparing series by raw correlation alone misses lagged promotions, frequency shifts, and structural regime differences. Time-series similarity ([`similarity.py`](./api/similarity.md)) acts as a **first-class structural primitive** woven across cold-start transfer, cluster-aware global pooling, latent hierarchy discovery, SKU substitution, emerging trend detection, copula tail-risk shrinkage, inventory pooling, promo cannibalization priors, ensemble OOF selection, and AlphaEvolve kernel synthesis.

The diagram below traces the seven temporal lenses and multi-modal Positive Semi-Definite (PSD) kernel fusion into downstream forecasting and merchandising integrations:

```mermaid
flowchart TD
    subgraph LENS["1. Seven Temporal Lenses + Multi-Modal Metadata"]
        L1["Physics & Spectral Lenses<br/>physics_attractor (Takens · Lyapunov · Hurst)<br/>spectral_phase (FFT · Hilbert Kuramoto · tau*)"]
        L2["Elastic, Conv, Structural & Metadata<br/>elastic_dtw · minirocket (PPV) · structural<br/>foundation_latent + TF-IDF · Gower · LCA"]
        L3["Adaptive Hybrid PSD Kernel (method='hybrid')<br/>Eigenvalue-Clipped Symmetric S in [0, 1]^{N x N}"]
        L1 --> L2 --> L3
    end
    subgraph WEAVE["2. Similarity-Woven System Integrations"]
        W1["Cold-Start Handoff & Cluster Global Pooling<br/>@similarity_cold_start · @similarity_global<br/>similarity_cluster_feature"]
        W2["Substitutes, Trends & Latent Hierarchies<br/>recommend_substitutes_df · detect_emerging_trends_df<br/>similarity_hierarchy · similarity_smoothing"]
        W3["Regularized Copulas, Inventory & Elasticity<br/>sample_trajectories(similarity_shrinkage=True)<br/>optimize_inventory_df · promo_elasticity_df"]
        W1 --> W2 --> W3
    end
    LENS --> WEAVE

    classDef data fill:#E8F0FE,stroke:#4285F4,stroke-width:1.5px,color:#174EA6
    classDef compute fill:#E6F4EA,stroke:#34A853,stroke-width:1.5px,color:#0D652D
    class L1,L2,L3 data
    class W1,W2,W3 compute
```

The table below lists each similarity lens and integration entrypoint—spanning Fast Fourier Transform (FFT), Dynamic Time Warping (DTW), Proportion of Positive Values (PPV), Term Frequency-Inverse Document Frequency (TF-IDF), and Lowest Common Ancestor (LCA) metadata fusion:

| Similarity Lens / Integration | SDK / Config Entrypoint | Mathematical & Operational Behavior |
| :--- | :--- | :--- |
| **7 Similarity Lenses, Multi-Modal Fusion & Digital-Twin Search** | `forecaster.similarity_df(method="hybrid", text_cols=..., attribute_cols=..., hierarchy_cols=...)`<br/>`forecaster.cluster_by_similarity_df(n_clusters=None)`<br/>`forecaster.find_similar_series_df(query_ts_id, top_k=5)`<br/>`forecaster.plot_similarity_map()` | Computes symmetric Positive Semi-Definite (PSD) similarity matrices ($S_{i,i}=1, S_{i,j} \in [0, 1]$) across `"hybrid"`, `"physics_attractor"`, `"spectral_phase"`, `"elastic_dtw"`, `"minirocket"`, `"structural_signature"`, and `"foundation_latent"`, fused with character/word $n$-gram TF-IDF (`semantic_sim`), Gower attributes, and LCA tree similarity (`hierarchy_sim`), plus directed lead-lag shift discovery ($\tau_{i \to j}^*$) and spectral clustering. |
| **SKU Substitute & Cannibalization Recommender** | `forecaster.recommend_substitutes_df(inventory_df=..., text_cols=..., hierarchy_cols=..., within_hierarchy_level=...)`<br/>`sf.recommend_substitutes_df(panel_df, inventory_df=...)` | Ranks in-stock digital-twin substitutes for each query SKU (`substitution_score`, `similarity_score`, `semantic_sim`, `hierarchy_sim`, `available_units`, `stock_status` in `{"in_stock_surplus", "adequate_stock", "low_stock_risk", "out_of_stock"}`, `substitution_rationale`), optionally restricted to the same category or department (`within_hierarchy_level`). |
| **Emerging Trend & Breakout Detector** | `forecaster.emerging_trends_df(window=14)`<br/>`sf.detect_emerging_trends_df(panel_df, window=14)` | Combines kinematic velocity ($\dot{y}_t$), acceleration ($\ddot{y}_t$), recent-vs-baseline breakout $z$-scores, Hurst persistence ($H > 0.55$), and Kuramoto lead-lag bellwether shifts ($\tau_{i \to j}^* > 0$) to classify `trend_regime` (`{"accelerating_breakout", "steady_growth", "maturing_plateau", "declining", "stable"}`) and prescribe `recommended_merchandising_action` (`{"promote_trend_leader", "co_promote_lagging_twin", "replenish_breakout_risk", "clearance_candidate", "hold_baseline"}`). |
| **Cluster-Aware Global Pooling (`@similarity_global`)** | `models=["lightgbm@similarity_global", "regression_lags@similarity_global"]`<br/>`features={"similarity_cluster_feature": True}` | Partitions heterogeneous panels into homogeneous dynamical clusters before fitting global tabular or deep-learning models (both locally and via distributed `spark_io.add_bucket` panel isolation), eliminating cross-regime negative transfer. |
| **Day-0 to Day-14 Cold-Start Transfer (`@similarity_cold_start`)** | `models=["theta@similarity_cold_start"]`<br/>`features={"cold_start_transfer": True, "cold_start_matching": "hybrid", "cold_start_handoff": "auto"}`<br/>`sf.match_cold_start_launch_prefix_df(panel_df)` | Smoothly transitions from Day-0 pre-launch metadata/semantic/hierarchy donor matching (`0` history observations) through Day-1 to Day-14 launch-prefix kinematic/DTW matching via ramp weight $\alpha(n) = \text{clip}(n / n_{\text{min}}, 0, 1)$. |
| **Latent Similarity Hierarchy (`similarity_hierarchy`)** | `hierarchy={"enabled": True, "similarity_hierarchy": True, "reconciliation_methods": ["mint_shrink"]}` | Auto-discovers a 2-level hierarchy (`__total__ -> similarity_cluster_id -> ts_id`) on flat panels without metadata columns and reconciles via `mint_shrink`, `mint_nonneg`, `cross_temporal_mint`, and `allocate_target()`. |
| **Copula Shrinkage, Inventory Pooling, Cannibalization & OOF Smoothing** | `sample_trajectories(similarity_shrinkage=True)`<br/>`optimize_inventory_df(similarity_pooling=True)`<br/>`promo_elasticity_df(use_similarity_priors=True)`<br/>`ensemble={"similarity_smoothing": 0.25}` | Regularizes high-dimensional copula correlations toward $S_{i,j}$ when $K_{\text{folds}} < N_{\text{series}}$, pools sparse Out-of-Fold (OOF) residuals across digital twins for safety-stock sizing, weights cross-SKU cannibalization candidates by $S_{i,j}$ (`similarity_prior_weight`), and smooths noisy per-series OOF losses across top-$K$ neighbors before `"champion"` / `"inverse_error"` selection. |

---

## 9. Lifecycle Markdown, Perishable Expiry, Space Reclamation, Contract Volume, Assortment Transference, Simplex Pre-Packs & Lateral Rebalancing

Seasonal apparel, perishable groceries, vendor rebate commitments, assortment reviews, size-curve pre-packs, and store-to-store inventory imbalances all require **state-dependent depletion, demand transference, and network transshipment optimization**. [`clearance_optimizer.py`](./api/clearance_optimizer.md) and [`inventory_optimizer.py`](./api/inventory_optimizer.md) formulate these workflows as fast `scipy.optimize.milp` (`HiGHS`) Mixed-Integer Linear Programs (MILPs) and Linear Programs (LPs) coupled with multi-lens similarity and Centered Log-Ratio (CLR) compositional simplex geometry.

The diagram below shows how demand forecasts, digital-twin elasticities, and size curves feed into the HiGHS MILP/LP solvers:

```mermaid
flowchart TD
    subgraph Inputs["1. Forecasts, Stock, Size Curves & Priors"]
        direction TB
        I1["Forward Demand & Finite Stock<br/>predictions_df · initial_inventory<br/>expiry_step · unit_volume · shelf_space"]
        I2["Elasticity, Similarity & Size Curves<br/>Double-ML · Digital-Twin Elasticity<br/>Transference · Aitchison CLR Shares"]
    end
    subgraph MILP["2. HiGHS Mixed-Integer Solvers"]
        direction TB
        M1["Clearance, Space & Contracts<br/>optimize_clearance<br/>optimize_contract_volume"]
        M2["Assortment & Transference<br/>optimize_assortment<br/>(walk_rate · max_skus · shelf_space)"]
        M3["Pre-Packs & Network Rebalancing<br/>optimize_prepacks (integer bundles)<br/>optimize_rebalancing (LP / MILP)"]
    end
    subgraph Outputs["3. Schedules, Transfers & Guidance"]
        direction TB
        O1["Clearance & Contract Results<br/>schedule_df · summary_df<br/>plot_clearance_schedule · rebate"]
        O2["Assortment, Pre-Pack & Transfers<br/>assortment_df · pack_orders_df<br/>transfers_df · relaxation_hint"]
    end
    I1 & I2 --> M1 & M2 & M3
    M1 --> O1
    M2 & M3 --> O2

    classDef data fill:#E8F0FE,stroke:#4285F4,stroke-width:1.5px,color:#174EA6
    classDef compute fill:#E6F4EA,stroke:#34A853,stroke-width:1.5px,color:#0D652D
    classDef decision fill:#FEF7E0,stroke:#F9AB00,stroke-width:1.5px,color:#7A5A00
    class I1,I2 data
    class M1,M2,M3 compute
    class O1,O2 decision
```

The table below documents each MILP/LP optimization capability, its entrypoint, and its mathematical constraints:

| Optimization Capability | SDK / Workbench Entrypoint | Mathematical & Operational Behavior |
| :--- | :--- | :--- |
| **Lifecycle Markdown & Perishable Expiry MILP** | `forecaster.optimize_clearance_df(initial_inventory=..., expiry_step=..., discount_ladder=(0.0, 0.10, 0.20, 0.30, 0.50), salvage_value=2.0, spoilage_cost=4.0)`<br/>`sf.optimize_clearance(preds_df, history_df=...)`<br/>`forecaster.plot_clearance_schedule()` | Selects a discount rung $d_{i,t}$ from `discount_ladder` at each horizon step $t = 1 \dots H$ subject to non-decreasing markdowns ($d_{i,t} \le d_{i,t+1}$ when `monotone_markdown=True`), finite starting stock $\sum_{t=1}^{T_{\text{expiry},i}} q_{i,t} \le I_{i,0}$, zero post-expiry sales ($t > T_{\text{expiry},i}$), terminal salvage value minus spoilage cost, and cross-SKU substitute cannibalization penalties. |
| **Digital-Twin Deep-Discount Elasticity Borrowing** | `use_digital_twin_elasticity=True` (default in `optimize_clearance` & `optimize_contract_volume`) | When a seasonal or newly launched SKU has never been discounted before ($p_{i,t} \equiv p_{i,0}$), automatically borrows a similarity-weighted price elasticity $\epsilon_i < 0$ from its top-$K$ digital-twin neighbors that have measured markdown history, stamping `elasticity_source` in `{"own_history", "digital_twin_borrowed", "prior_default"}`. |
| **Warehouse & Shelf Space Reclamation** | `forecaster.optimize_clearance_df(target_space_freed=500.0, unit_volume={"coat": 4.0, "hat": 0.5}, reclaim_by_step=7)` | Enforces $\sum_i v_i \sum_{t=1}^{T_{\text{reclaim}}} q_{i,t}(d_{i,t}) \ge V_{\text{target}}$ so the solver identifies the minimum-margin-erosion clearance schedule that frees target cubic feet, pallet positions, or shelf facings by `reclaim_by_step`. If `target_space_freed` exceeds physical stock or maximum-discount demand, returns `status="infeasible"`, `is_feasible=False`, and an actionable `relaxation_hint`. |
| **Vendor Contract Volume, Tiered Rebate & Take-or-Pay Solver** | `forecaster.optimize_contract_volume_df(contract_tiers=[(500.0, 1500.0), (650.0, 3200.0)], min_contract_volume=450.0, shortfall_penalty_per_unit=10.0)`<br/>`sf.optimize_contract_volume(preds_df, ...)` | Jointly allocates promotional discounts across a vendor SKU portfolio (or energy Take-or-Pay / Cloud FinOps commitment lines) to cross cumulative all-units rebate tiers $(\tau_m, R_m)$ or avoid Take-or-Pay shortfall penalties when the unlocked rebate exceeds the promotional margin cost, with optional Copula Conditional Value at Risk ($\text{CVaR}_{\alpha}$) tail-shortfall buffering (`risk_aversion_lambda > 0`). |
| **Assortment Delisting, Demand Transference & Walk-Rate MILP** | `forecaster.optimize_assortment_df(max_skus=..., max_shelf_space=..., walk_rate=..., must_keep_skus=...)`<br/>`sf.optimize_assortment(preds_df, similarity_df=...)` | Solves for binary SKU retention $z_i \in \lbrace 0, 1 \rbrace$ under SKU count (`min_skus`, `max_skus`) and shelf-space (`max_shelf_space`) budgets. When SKU $i$ is delisted ($z_i = 0$), its baseline demand $D_i$ partitions exactly into demand transferred to retained digital-twin substitutes $j$ ($t_{ij} \le (1 - w_i^{\text{walk}}) z_j$, weighted by pairwise similarity $S_{ij}$) and lost shopper walk-away volume (`lost_walk_units` $= D_i - \sum_{j \ne i} D_i t_{ij}$). |
| **Simplex Size-Curve & Integer Pre-Pack Allocation MILP** | `forecaster.optimize_prepacks_df(prepacks=..., size_curves=..., allow_eaches=False, summary=False)`<br/>`sf.estimate_simplex_size_curves(df, sizes=...)`<br/>`sf.optimize_prepacks(preds_df, ...)` | Estimates strictly positive store-level size shares ($p_{s,k} > 0, \sum_k p_{s,k} = 1.0$) via Aitchison CLR Empirical-Bayes shrinkage (`estimate_simplex_size_curves`) and solves for integer pre-pack bundle counts $n_{s,b} \in \mathbb{Z}_{\ge 0}$ minimizing size-level stockout underage plus leftover broken-size overstock and pack procurement cost. |
| **Lateral Store-to-Store / Depot Rebalancing LP & MILP** | `forecaster.optimize_rebalancing_df(initial_inventory=..., transfer_cost=2.5, safety_stock=..., integer_transfers=False, summary=False)`<br/>`sf.optimize_rebalancing(preds_df, ...)` | Solves the Hitchcock–Koopmans transshipment problem across stores and depots within the replenishment lead-time window (`transfer_lead_time <= max_transfer_lead_time`), shipping surplus inventory from overstocked origins to deficit destinations whenever unit freight cost is strictly smaller than avoided stockout plus holding cost ($c_{o \to d}^{\text{trans}} < p_d + h_o$). |

---

## Complete Declarative Example (`RunConfig`)

The `RunConfig` example below combines fold-safe hygiene, moving-holiday windows, monotonic constraints, cold-start transfer, Online Adaptive Conformal Inference (`aci_normalized`), Newsvendor cost targets, non-negative hierarchy reconciliation, and BigQuery `DataAgent` auto-refresh in one validated JSON file:

```json
{
  "run_name": "workbench_supply_chain_plan",
  "data": {
    "source_table": "source_series_iceberg",
    "series_limit": 100,
    "freq": "D",
    "horizon": 14,
    "grid_policy": "zero_fill",
    "trim_leading_zeros": true
  },
  "models": ["naive_seasonal", "theta", "croston", "lightgbm", "lightgbm@monotone"],
  "features": {
    "holidays": ["US"],
    "holiday_window": {
      "enabled": true,
      "pre_holiday_days": 7,
      "post_holiday_days": 3,
      "kernel": "linear"
    },
    "future_covariates": ["promo_flag", "price_index"],
    "exog_lags": {"promo_flag": [1, 2, 3]},
    "monotonic_constraints": {"price_index": -1, "promo_flag": 1},
    "outlier_policy": "winsorize",
    "outlier_sigma": 3.5,
    "regime_routing": true,
    "cold_start_transfer": true,
    "cold_start_min_obs": 14,
    "cold_start_method": "auto"
  },
  "backtest": {
    "enabled": true,
    "scheme": "expanding",
    "n_folds": 3,
    "horizon": 14,
    "step": 14,
    "decision_metric": "wape"
  },
  "output": {
    "point_forecast": "auto",
    "floor": 0.0,
    "cap": 5000.0,
    "integer_rounding": "cumulative_round",
    "quantiles": [0.1, 0.25, 0.5, 0.75, 0.9, 0.95],
    "underage_cost": 4.0,
    "overage_cost": 1.0,
    "calibration_method": "aci_normalized",
    "aci_gamma": 0.05,
    "ensure_bq_agent": true
  },
  "ensemble": {
    "enabled": true,
    "strategies": ["champion", "horizon_specialist", "nnls"],
    "top_k": 3,
    "parsimony_margin": 0.01
  },
  "hierarchy": {
    "enabled": true,
    "levels": [["region"], ["region", "category"]],
    "reconciliation_methods": ["bottom_up", "mint_nonneg"]
  }
}
```

### Quick Python & CLI Walkthrough

```python
import scale_forecasting as sf
from scale_forecasting.playground import bakeoff

# 1. Run an offline multi-model bake-off with @monotone guardrails, floor=0, and multi-quantile fan
bo = bakeoff(
    models=["naive_seasonal", "theta", "lightgbm", "lightgbm@monotone"],
    horizon=14,
    n_folds=3,
    floor=0.0,
    quantiles=[0.10, 0.50, 0.90, 0.95],
)

# 2. Inspect econometric FVA waterfall, Double-ML promo elasticity decomposition, decay, bias & exceptions
print(bo.fva_df()[["model_type", "fva_stage", "mean_metric", "fva_pct", "p_value_dm", "significant_at_05"]])
print(bo.promo_elasticity_df()[["ts_id", "ds", "baseline_yhat", "incremental_promo_lift", "pull_forward_dip", "cannibalization_effect", "net_causal_elasticity"]].head())
print(bo.horizon_decay_df().head())
print(bo.bias_df().head())
print(bo.exceptions_df().head())

# 3. Run a full-chain price/promo What-If with gross-margin and inventory replenishment impact
sim_df = bo.simulate_scenarios(
    scenarios={"price_hike_10pct": {"price_index": "*1.10"}, "promo_push": {"promo_flag": "=1.0", "price_index": "*0.90"}},
    price_col="price_index",
    unit_cost=0.55,
    reconcile=True,
    include_inventory_impact=True,
)
print(sf.summarize_scenarios(sim_df)[["scenario", "model_type", "delta_pct", "gross_margin_delta", "delta_reorder_point", "delta_safety_stock"]])
print(sf.audit_scenario_monotonicity(sim_df))

# 4. Online ACI intervals, joint Copula VaR/CVaR tail risk, portfolio inventory, scenario & clearance/contract optimization
aci_df = bo.aci_df(gamma=0.05, normalized=True)
risk_df = bo.tail_risk_df(n_paths=200, copula_type="auto")
port_inv_df = bo.optimize_inventory_df(max_budget=25000.0, service_level=0.95, uncertainty_source="copula")
scen_opt = bo.optimize_scenario(objective="gross_profit", price_bounds=(-0.10, 0.10), max_promo_days=3)
clear_df = bo.optimize_clearance_df(summary=True, initial_inventory=180.0, expiry_step=10, target_space_freed=60.0)
contract_df = bo.optimize_contract_volume_df(summary=True, min_contract_volume=150.0)
assort_df = bo.optimize_assortment_df(max_skus=2)
prepack_df = bo.optimize_prepacks_df(allow_eaches=True)
rebal_df = bo.optimize_rebalancing_df(summary=True)

# 5. Roll daily forecasts up to weekly replenishment buckets, ask a natural-language question, and export HTML + JSON
weekly_df = bo.rollup_time(freq="W")
inv_df = bo.inventory_policy_df(lead_time=7.0, lead_time_std=1.0, service_level=0.95, on_hand=150.0, order_multiple=10.0)
qa = bo.ask("Which model won on WAPE and what was the FVA lift over baseline?")
print(qa.answer)
bo.export_report("workbench_report.html", write_json=True)
```

```bash
# Generate an interactive HTML + JSON report directly from the CLI:
python -m scale_forecasting.report --models naive_seasonal theta --horizon 14 --out report.html --json
```

