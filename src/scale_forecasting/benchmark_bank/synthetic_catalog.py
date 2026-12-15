"""Catalog of 20 canonical synthetic DGP benchmarks with known mathematical ground truth."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import pandas as pd

from .schema import BenchmarkSpec

BENCHMARK_NAMES: tuple[str, ...] = (
    "dgp_01_smooth_seasonal",
    "dgp_02_multiplicative_log",
    "dgp_03_intermittent_lumpy",
    "dgp_04_true_vs_decoy_covs",
    "dgp_05_horizon_crossover",
    "dgp_06_structural_break_spikes",
    "dgp_07_censored_stockouts",
    "dgp_08_hierarchical_nonneg",
    "dgp_09_cross_series_global",
    "dgp_10_newsvendor_service",
    "dgp_11_cold_start_mixed",
    "dgp_12_already_optimal_white_noise",
    "dgp_13_all_decoy_univariate_wins",
    "dgp_14_large_hierarchy_intermittent_leaves",
    "dgp_15_scale_crossover_panel",
    "dgp_16_monthly_trading_days",
    "dgp_17_missing_gaps_and_leading_zeros",
    "dgp_18_promo_lag_pullforward",
    "dgp_19_hourly_diurnal_weekly_load",
    "dgp_20_monthly_regime_drift_damped",
)


_SPECS: Mapping[str, BenchmarkSpec] = MappingProxyType(
    {
        "dgp_01_smooth_seasonal": BenchmarkSpec(
            name="dgp_01_smooth_seasonal",
            title="Smooth Additive Trend + Weekly Seasonal Harmonics",
            description=(
                "12 daily series with smooth linear trend, two weekly harmonics, low Gaussian "
                "noise "
                "(CV ~ 0.10), and strictly positive demand."
            ),
            freq="D",
            horizon=14,
            n_series=12,
            history_length=140,
            expected_regime="smooth",
            non_negative=True,
            true_transform="none",
            expected_autofocus_actions=("floor=0.0", "seasonal_harmonics"),
            seed=101,
        ),
        "dgp_02_multiplicative_log": BenchmarkSpec(
            name="dgp_02_multiplicative_log",
            title="Exponential Growth with Multiplicative Variance (Log-Normal DGP)",
            description=(
                "12 daily series with compounding exponential growth where seasonal amplitude and "
                "shock variance scale strictly with the series level (sigma proportional to mu)."
            ),
            freq="D",
            horizon=14,
            n_series=12,
            history_length=140,
            expected_regime="smooth",
            non_negative=True,
            heteroskedastic=True,
            true_transform="log1p",
            expected_autofocus_actions=("inject_transform_log1p", "champion_selection"),
            seed=102,
        ),
        "dgp_03_intermittent_lumpy": BenchmarkSpec(
            name="dgp_03_intermittent_lumpy",
            title="Sparse Intermittent & Lumpy Integer Spare-Parts Demand",
            description=(
                "12 daily integer count series mixing 60% intermittent/lumpy SKUs (ADI > 1.6, "
                "CV^2 > 0.6) with 40% smooth/erratic SKUs."
            ),
            freq="D",
            horizon=14,
            n_series=12,
            history_length=140,
            expected_regime="intermittent",
            non_negative=True,
            integer_valued=True,
            needs_regime_routing=True,
            expected_autofocus_actions=("regime_routing", "croston_sba_tsb", "cumulative_round"),
            seed=103,
        ),
        "dgp_04_true_vs_decoy_covs": BenchmarkSpec(
            name="dgp_04_true_vs_decoy_covs",
            title="2 True Exogenous Drivers + 3 Pure-Noise Decoy Covariates",
            description=(
                "12 daily retail series driven by true future covariates ('promo_depth', "
                "'price_index') alongside 3 uncorrelated decoy noise columns ('noise_a', "
                "'noise_b', 'noise_c') that degrade unregularized models."
            ),
            freq="D",
            horizon=14,
            n_series=12,
            history_length=140,
            expected_regime="smooth",
            non_negative=True,
            true_covariates=("promo_depth", "price_index"),
            decoy_covariates=("noise_a", "noise_b", "noise_c"),
            expected_autofocus_actions=("prune_decoy_covariates", "retain_true_drivers"),
            seed=104,
        ),
        "dgp_05_horizon_crossover": BenchmarkSpec(
            name="dgp_05_horizon_crossover",
            title="Short-Memory AR(1) Shock + Long-Horizon Seasonal Regime Crossover",
            description=(
                "12 daily series with persistent AR(1) momentum dominating steps 1..5 and "
                "deterministic calendar/promo structure dominating steps 6..14."
            ),
            freq="D",
            horizon=14,
            n_series=12,
            history_length=140,
            expected_regime="smooth",
            non_negative=True,
            true_covariates=("promo_flag",),
            has_horizon_crossover=True,
            crossover_step=5,
            expected_autofocus_actions=(
                "inject_direct_horizon_models",
                "horizon_specialist_ensemble",
            ),
            seed=105,
        ),
        "dgp_06_structural_break_spikes": BenchmarkSpec(
            name="dgp_06_structural_break_spikes",
            title="Permanent Historical Level Shift + Isolated 5-Sigma Outlier Spikes",
            description=(
                "12 daily series experiencing a permanent +65% step-change level shift at 65% of "
                "history plus 3 isolated one-day anomalous spikes."
            ),
            freq="D",
            horizon=14,
            n_series=12,
            history_length=140,
            expected_regime="erratic",
            non_negative=True,
            has_structural_break=True,
            has_anomalies=True,
            expected_autofocus_actions=("enable_level_shift", "enable_stl_resid_outlier_scrubbing"),
            seed=106,
        ),
        "dgp_07_censored_stockouts": BenchmarkSpec(
            name="dgp_07_censored_stockouts",
            title="Right-Censored Demand Under Inventory Stockouts",
            description=(
                "12 daily series where true latent demand is clipped at a warehouse capacity "
                "ceiling "
                "on dates flagged by 'stockout_flag == 1'."
            ),
            freq="D",
            horizon=14,
            n_series=12,
            history_length=140,
            expected_regime="smooth",
            non_negative=True,
            true_covariates=("promo_flag",),
            censored_col="stockout_flag",
            expected_autofocus_actions=("enable_stockout_imputation",),
            seed=107,
        ),
        "dgp_08_hierarchical_nonneg": BenchmarkSpec(
            name="dgp_08_hierarchical_nonneg",
            title="Two-Level Region -> Store Hierarchy with Non-Negative Leaf Counts",
            description=(
                "12 daily series across 3 regions x 4 stores where coherent cross-level "
                "aggregation "
                "and non-negativity require hierarchical reconciliation."
            ),
            freq="D",
            horizon=14,
            n_series=12,
            history_length=140,
            expected_regime="smooth",
            non_negative=True,
            hierarchy_id_cols=("region", "store"),
            expected_autofocus_actions=("enable_hierarchy_reconciliation", "mint_nonneg"),
            seed=108,
        ),
        "dgp_09_cross_series_global": BenchmarkSpec(
            name="dgp_09_cross_series_global",
            title="Shared Cross-Series Promo & Price Elasticity Curve (Global Pooling)",
            description=(
                "16 moderate-length daily series sharing a common nonlinear price/promo elasticity "
                "surface where global cross-series models outperform per-series local fits."
            ),
            freq="D",
            horizon=14,
            n_series=16,
            history_length=112,
            expected_regime="smooth",
            non_negative=True,
            true_covariates=("promo_depth", "price_index"),
            static_covariates=("category", "store_tier"),
            prefers_global_pooling=True,
            expected_autofocus_actions=("prefer_global_pooling", "include_static_covariates"),
            seed=109,
        ),
        "dgp_10_newsvendor_service": BenchmarkSpec(
            name="dgp_10_newsvendor_service",
            title="Asymmetric Newsvendor Replenishment (9:1 Stockout-to-Holding Cost)",
            description=(
                "12 daily SKU demand series with 7-day supplier lead time and 9:1 underage/overage "
                "cost ratio (critical fractile q* = 0.90)."
            ),
            freq="D",
            horizon=14,
            n_series=12,
            history_length=140,
            expected_regime="smooth",
            non_negative=True,
            recommended_goal="service_level",
            optimal_quantile=0.90,
            lead_time=7,
            expected_autofocus_actions=("quantile_grid_service_level", "conformal_calibration"),
            seed=110,
        ),
        "dgp_11_cold_start_mixed": BenchmarkSpec(
            name="dgp_11_cold_start_mixed",
            title="Mixed Maturity Panel (Mature SKUs + Newly Launched Cold-Start SKUs)",
            description=(
                "12 mature daily series (T=140) alongside 4 newly launched cold-start series "
                "(T=21) "
                "requiring short-series fallback and zero-shot/simple baseline routing."
            ),
            freq="D",
            horizon=14,
            n_series=16,
            history_length=140,
            expected_regime="cold_start",
            non_negative=True,
            has_cold_start=True,
            needs_regime_routing=True,
            expected_autofocus_actions=("short_series_fallback", "regime_routing"),
            seed=111,
        ),
        "dgp_12_already_optimal_white_noise": BenchmarkSpec(
            name="dgp_12_already_optimal_white_noise",
            title="Stationary Seasonal Wave + Irreducible White Noise (Stopping-Rule Test)",
            description=(
                "12 daily series consisting of a clean stationary seasonal wave plus irreducible "
                "i.i.d. Gaussian noise. Pass 1 captures 100% of the predictable signal; autofocus "
                "must recognize low continuation confidence and stop after Pass 1."
            ),
            freq="D",
            horizon=14,
            n_series=12,
            history_length=140,
            expected_regime="smooth",
            non_negative=True,
            already_optimal_at_pass_1=True,
            expected_autofocus_actions=("stop_after_pass_1",),
            seed=112,
        ),
        "dgp_13_all_decoy_univariate_wins": BenchmarkSpec(
            name="dgp_13_all_decoy_univariate_wins",
            title="Pure Univariate Seasonal Signal + 3 Uncorrelated Decoy Covariates",
            description=(
                "12 daily series driven strictly by trend and weekly harmonics, accompanied by 3 "
                "pure-noise decoy covariates ('noise_a', 'noise_b', 'noise_c'). Autofocus must "
                "detect zero covariate value, fall back to plain univariate forecasting, and "
                "highlight beaten multivariate challengers."
            ),
            freq="D",
            horizon=14,
            n_series=12,
            history_length=140,
            expected_regime="smooth",
            non_negative=True,
            true_covariates=(),
            decoy_covariates=("noise_a", "noise_b", "noise_c"),
            expected_autofocus_actions=("fallback_to_plain_univariate", "champion_is_univariate"),
            seed=113,
        ),
        "dgp_14_large_hierarchy_intermittent_leaves": BenchmarkSpec(
            name="dgp_14_large_hierarchy_intermittent_leaves",
            title="Multi-Level Region -> Store Hierarchy with Sparse Intermittent Leaves",
            description=(
                "16 daily count series across 4 regions x 4 stores where bottom-level leaves "
                "exhibit "
                "sparse intermittent demand while regional and total rollups are smooth."
            ),
            freq="D",
            horizon=14,
            n_series=16,
            history_length=140,
            expected_regime="intermittent",
            non_negative=True,
            integer_valued=True,
            hierarchy_id_cols=("region", "store"),
            needs_regime_routing=True,
            expected_autofocus_actions=(
                "enable_hierarchy_reconciliation",
                "top_down",
                "inject_intermittent_specialists",
            ),
            seed=114,
        ),
        "dgp_15_scale_crossover_panel": BenchmarkSpec(
            name="dgp_15_scale_crossover_panel",
            title="Small-to-Medium Scale Crossover Panel with High Cross-Series Correlation",
            description=(
                "24 daily series sharing synchronized seasonal harmonics and macro trend where "
                "scale-aware policy activates hybrid local + @global cross-series pooling."
            ),
            freq="D",
            horizon=14,
            n_series=24,
            history_length=112,
            expected_regime="smooth",
            non_negative=True,
            prefers_global_pooling=True,
            expected_autofocus_actions=("scale_regime_small", "global_cross_series_pooling"),
            seed=115,
        ),
        "dgp_16_monthly_trading_days": BenchmarkSpec(
            name="dgp_16_monthly_trading_days",
            title="Monthly Revenue Series Driven by Calendar Trading-Day Counts",
            description=(
                "12 monthly series (freq='MS', T=48, H=6) where monthly billing totals fluctuate "
                "with the number of weekday business days vs. weekend days in each calendar month."
            ),
            freq="MS",
            horizon=6,
            n_series=12,
            history_length=48,
            expected_regime="smooth",
            non_negative=True,
            expected_autofocus_actions=("enable_trading_days",),
            seed=116,
        ),
        "dgp_17_missing_gaps_and_leading_zeros": BenchmarkSpec(
            name="dgp_17_missing_gaps_and_leading_zeros",
            title="Staggered Product Launches (Leading Zeros) + Missing Timestamp Gaps",
            description=(
                "12 daily series where half of the SKUs have 28 pre-launch leading zeros and "
                "internal missing date gaps requiring automatic grid_policy and trim_leading_zeros."
            ),
            freq="D",
            horizon=14,
            n_series=12,
            history_length=140,
            expected_regime="smooth",
            non_negative=True,
            expected_autofocus_actions=("enable_trim_leading_zeros", "regularize_grid_policy"),
            seed=117,
        ),
        "dgp_18_promo_lag_pullforward": BenchmarkSpec(
            name="dgp_18_promo_lag_pullforward",
            title="Promotional Spike Followed by Post-Promo Pull-Forward Dip (Exog Lags)",
            description=(
                "12 daily series where promotions trigger a +85 unit contemporaneous spike on day "
                "t "
                "followed by a -52 unit pantry-loading dip on day t+1, requiring exog_lags "
                "synthesis."
            ),
            freq="D",
            horizon=14,
            n_series=12,
            history_length=140,
            expected_regime="smooth",
            non_negative=True,
            true_covariates=("promo_flag",),
            expected_autofocus_actions=("synthesize_exog_lags",),
            seed=118,
        ),
        "dgp_19_hourly_diurnal_weekly_load": BenchmarkSpec(
            name="dgp_19_hourly_diurnal_weekly_load",
            title="Hourly Transformer Load with Diurnal (24h) + Weekly (168h) Multi-Seasonality",
            description=(
                "12 hourly series (freq='h', T=336, H=24) exhibiting dual 24-hour diurnal "
                "double-peak "
                "and 168-hour weekend load cycles plus ambient temperature cooling load."
            ),
            freq="h",
            horizon=24,
            n_series=12,
            history_length=336,
            expected_regime="smooth",
            non_negative=True,
            true_covariates=("ambient_temp",),
            expected_autofocus_actions=("fourier_multi_seasonal", "frequency_matched_lags"),
            seed=119,
        ),
        "dgp_20_monthly_regime_drift_damped": BenchmarkSpec(
            name="dgp_20_monthly_regime_drift_damped",
            title="Monthly Macro/Tourism Series with 12-Month Seasonality & Damped Regime Drift",
            description=(
                "12 monthly series (freq='MS', T=60, H=12) with 12-month annual harmonics, a "
                "mid-history structural slope shift, and damped long-horizon trend requiring "
                "frequency-matched monthly lags."
            ),
            freq="MS",
            horizon=12,
            n_series=12,
            history_length=60,
            expected_regime="smooth",
            non_negative=True,
            has_structural_break=True,
            has_horizon_crossover=True,
            crossover_step=4,
            expected_autofocus_actions=("enable_level_shift", "inject_direct_horizon_models"),
            seed=120,
        ),
    }
)


BENCHMARK_SPECS: Mapping[str, BenchmarkSpec] = _SPECS


def list_benchmarks() -> list[str]:
    """Return the sorted names of all 20 canonical DGP benchmark panels."""
    return list(BENCHMARK_NAMES)


def benchmark_catalog() -> pd.DataFrame:
    """Return a summary DataFrame describing all 20 canonical DGP benchmark panels."""
    rows: list[dict[str, Any]] = []
    for name in BENCHMARK_NAMES:
        spec = _SPECS[name]
        rows.append(
            {
                "name": spec.name,
                "title": spec.title,
                "freq": spec.freq,
                "horizon": spec.horizon,
                "n_series": spec.n_series,
                "history_length": spec.history_length,
                "expected_regime": spec.expected_regime,
                "true_transform": spec.true_transform,
                "true_covariates": list(spec.true_covariates),
                "decoy_covariates": list(spec.decoy_covariates),
                "has_horizon_crossover": spec.has_horizon_crossover,
                "has_structural_break": spec.has_structural_break,
                "censored_col": spec.censored_col,
                "hierarchy_id_cols": list(spec.hierarchy_id_cols),
                "already_optimal_at_pass_1": spec.already_optimal_at_pass_1,
            }
        )
    return pd.DataFrame(rows)
