"""Evolved Auto-Forecaster policy thresholds and canonical defaults (Layer-0 leaf)."""

from __future__ import annotations

from typing import Any


def evolved_policy_thresholds() -> dict[str, Any]:
    """Return calibrated decision thresholds and action weights for `auto_policy`.

    Evolved via Mode A AlphaEvolve (`gemini-3.8-flash` + `gemini-4-argon`) across the
    20 canonical synthetic DGP benchmarks and multi-scale empirical cell bank.
    """
    return {
        "intermittent_share_min": 0.165,
        "log1p_level_vol_corr_min": 0.635,
        "log1p_growth_ratio_min": 1.336,
        "resid_hetero_min": 0.30,
        "structural_break_share_min": 0.251,
        "outlier_spike_share_min": 0.195,
        "direct_horizon_decay_ratio_min": 1.323,
        "resid_acf1_escalate_min": 0.309,
        "fva_escalate_min_pct": 3.077,
        "white_noise_growth_tol": 0.179,
        "white_noise_acf_season_max": 0.17,
        "require_white_noise_stop": True,
        "pass_decay_factor": 0.70,
        "first_light_include_regression_lags": True,
        "first_light_selection_rule": "best_single",
        "first_light_ensemble_strategies": ["inverse_error", "mean"],
        "tree_n_estimators_fast": 60,
        "enable_similarity_global": True,
        "similarity_silhouette_threshold": 0.30,
        "action_weights": {
            "prune_decoy_covariates": (0.86, 6.6),
            "fallback_to_plain_univariate": (0.65, 7.4),
            "synthesize_exog_lags": (0.92, 5.0),
            "inject_monotone_guardrails": (0.88, 4.2),
            "inject_transform_log1p": (0.92, 10.4),
            "inject_transform_simplex": (0.87, 8.0),
            "inject_direct_horizon_models": (0.84, 5.7),
            "inject_similarity_global": (0.86, 6.4),
            "inject_similarity_cold_start": (0.85, 5.2),
            "enable_level_shift": (0.92, 11.5),
            "enable_sliding_window_backtest": (0.67, 4.3),
            "enable_stl_resid_outlier_scrubbing": (0.96, 5.9),
            "inject_intermittent_specialists": (0.68, 5.3),
            "enable_cold_start_pooling": (0.94, 3.4),
            "enable_cold_start_transfer": (0.85, 5.2),
            "enable_cold_start_donor_transfer": (0.85, 5.2),
            "enable_similarity_hierarchy": (0.83, 5.5),
            "enable_adaptive_conformal": (0.82, 4.1),
            "enable_aci_conformal_tracking": (0.82, 4.1),
            "refine_hierarchical_coherence": (0.86, 10.5),
            "enable_temporal_reconciliation": (0.78, 4.8),
            "refine_probabilistic_quantiles": (0.66, 2.9),
            "refine_censored_demand_models": (0.96, 7.2),
            "escalate_bigquery_foundation": (0.66, 2.0),
            "synthesize_winning_dag_branches": (0.65, 3.7),
            "escalate_model_diversity": (0.63, 2.7),
        },
    }
