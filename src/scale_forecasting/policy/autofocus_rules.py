"""Closed-loop Autofocus single-pass diagnostic mutation rules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..monotonicity import infer_monotonic_constraints
from .constants import select_hierarchy_reconciliation_methods
from .panel_profiler import PanelAutoProfile
from .thresholds import evolved_policy_thresholds
from .tier_selection import frequency_matched_lags as _frequency_matched_lags


def propose_autofocus_pass(
    profile: PanelAutoProfile | dict[str, Any],
    prior_config_dict: dict[str, Any] | PanelAutoProfile,
    pass_index: int | dict[str, Any] = 2,
    diagnostics_summary: dict[str, Any] | None = None,
    *,
    tier: str = "wide_field",
    where: str = "auto",
    goal: str = "accuracy",
    available_models: Sequence[str] | None = None,
    threshold_overrides: Mapping[str, Any] | None = None,
) -> Any:
    """Closed-Loop `Observe -> Review -> Re-Plan`: propose surgical mutations for Pass `pass_index`.

    Inspects out-of-fold econometric diagnostics from Pass `pass_index - 1` (FVA waterfall,
    feature attributions, horizon decay crossover $h^*$, directional bias, SBC demand regime
    sparsity/cold-start share, hierarchy structure, and residual heteroskedasticity/autocorrelation)
    and returns a dictionary of targeted config updates plus structured evidence rationales.
    """
    _return_mutations_only = False
    if isinstance(profile, dict) and isinstance(prior_config_dict, PanelAutoProfile):
        _return_mutations_only = True
        _real_prior = dict(profile)
        _real_profile = prior_config_dict
        if isinstance(pass_index, dict):
            _real_diag = dict(pass_index)
            _real_pass_idx = int(diagnostics_summary) if isinstance(diagnostics_summary, int) else 2
        else:
            _real_pass_idx = int(pass_index)
            _real_diag = dict(diagnostics_summary or {})
        profile = _real_profile
        prior_config_dict = _real_prior
        pass_index = _real_pass_idx
        diagnostics_summary = _real_diag
    else:
        if not (isinstance(profile, PanelAutoProfile)):
            raise TypeError("Expected isinstance(profile, PanelAutoProfile)")
        if not (isinstance(prior_config_dict, dict)):
            raise TypeError("Expected isinstance(prior_config_dict, dict)")
        pass_index = int(pass_index) if isinstance(pass_index, int) else 2
        diagnostics_summary = dict(diagnostics_summary or {})

    avail = set(
        available_models
        if available_models is not None
        else (
            "naive_seasonal",
            "naive_mean",
            "naive_moving_average",
            "theta",
            "holtwinters",
            "stl_bagging",
            "croston",
            "fft",
            "autoets",
            "regression_lags",
            "lightgbm",
            "xgboost",
            "catboost",
            "random_forest",
            "tide",
            "tsmixer",
            "chronos_bolt",
            "chronos2",
            "timesfm_torch",
        )
    )
    current_models: list[str] = list(prior_config_dict.get("models", []))
    features_cfg: dict[str, Any] = dict(prior_config_dict.get("features", {}))
    backtest_cfg: dict[str, Any] = dict(prior_config_dict.get("backtest", {}))
    hierarchy_cfg: dict[str, Any] = dict(prior_config_dict.get("hierarchy", {}))
    output_cfg: dict[str, Any] = dict(prior_config_dict.get("output", {}))
    ensemble_cfg: dict[str, Any] = dict(prior_config_dict.get("ensemble", {}))
    model_params: dict[str, dict[str, Any]] = {
        k: dict(v) for k, v in dict(prior_config_dict.get("model_params", {})).items()
    }

    mutations: list[dict[str, str]] = []
    added_models: list[str] = []
    th = {
        **evolved_policy_thresholds(),
        **(dict(threshold_overrides) if threshold_overrides else {}),
    }
    n_folds = int(prior_config_dict.get("backtest", {}).get("n_folds", 1))
    decision_metric = str(
        prior_config_dict.get("backtest", {}).get(
            "decision_metric", diagnostics_summary.get("decision_metric", "wape")
        )
    )

    is_intermittent_heavy = (
        profile.dominant_regime in ("intermittent", "lumpy")
        or profile.zero_fraction >= 0.20
        or profile.median_adi >= 1.32
        or (
            profile.regime_shares.get("intermittent", 0.0) + profile.regime_shares.get("lumpy", 0.0)
        )
        >= float(th.get("intermittent_share_min", 0.25))
    )
    has_cold_start = (
        profile.dominant_regime == "cold_start"
        or profile.regime_shares.get("cold_start", 0.0) > 0.0
        or profile.min_n_obs < max(28, 2 * profile.horizon)
    )
    has_hierarchy = bool(profile.hierarchy_id_cols) or bool(
        prior_config_dict.get("hierarchy", {}).get("enabled", False)
    )
    is_probabilistic_goal = goal in ("service_level", "probabilistic") or decision_metric in (
        "pinball",
        "pinball_loss",
        "interval_score",
        "wis",
    )

    # 0. Stationary White-Noise Early Exit: only when the panel is genuinely smooth stationary
    # white noise (not intermittent, not cold-start, not hierarchical, not service-level quantile).
    wn_stop = bool(th.get("require_white_noise_stop", True))
    if (
        wn_stop
        and where != "bigquery"
        and not is_intermittent_heavy
        and not has_cold_start
        and not has_hierarchy
        and not is_probabilistic_goal
        and not profile.is_compositional_simplex
        and not bool(diagnostics_summary.get("coverage_drift_detected", False))
        and not bool(diagnostics_summary.get("cold_start_donor_transfer_recommended", False))
        and abs(profile.end_to_start_ratio - 1.0) < float(th.get("white_noise_growth_tol", 0.15))
        and profile.median_acf_season < float(th.get("white_noise_acf_season_max", 0.18))
        and not profile.future_covariates
        and profile.structural_break_share < 0.10
        and profile.outlier_spike_share < 0.10
        and diagnostics_summary.get("white_noise_residuals", False)
    ):
        if _return_mutations_only:
            return mutations
        return {
            "models": current_models,
            "added_models": added_models,
            "model_params": model_params,
            "features": features_cfg,
            "output": output_cfg,
            "ensemble": ensemble_cfg,
            "backtest": backtest_cfg,
            "hierarchy": hierarchy_cfg,
            "mutations": mutations,
        }

    # 1. Covariate Pruning, Plain Univariate Fallback & Exogenous Lag Synthesis
    noisy_covs: list[str] = list(diagnostics_summary.get("zero_or_negative_covariates", []))
    positive_covs: list[str] = list(diagnostics_summary.get("positive_covariates", []))
    curr_fut = list(features_cfg.get("future_covariates", []))
    cov_fva_pct = float(diagnostics_summary.get("covariate_fva_pct", 0.0))
    if noisy_covs and positive_covs and len(curr_fut) > len(positive_covs):
        pruned_fut = [c for c in curr_fut if c in positive_covs]
        if pruned_fut and pruned_fut != curr_fut:
            features_cfg["future_covariates"] = pruned_fut
            mutations.append(
                {
                    "action": "prune_decoy_covariates",
                    "domain": "covariates_and_horizon",
                    "parameter": "features.future_covariates",
                    "old_value": str(curr_fut),
                    "new_value": str(pruned_fut),
                    "evidence": f"noisy_covariates={noisy_covs}, positive_drivers={positive_covs}",
                    "rationale": (
                        f"Pruned {len(curr_fut) - len(pruned_fut)} zero/negative-value decoy "
                        f"covariate(s) ({', '.join(noisy_covs)}) identified by feature attribution "
                        "and covariate FVA audit."
                    ),
                }
            )
    elif curr_fut and not positive_covs and len(noisy_covs) >= len(curr_fut) and cov_fva_pct <= 0.0:
        features_cfg["future_covariates"] = []
        for uni_cand in ("theta", "holtwinters"):
            if uni_cand in avail and uni_cand not in current_models:
                current_models.append(uni_cand)
                added_models.append(uni_cand)
        mutations.append(
            {
                "action": "fallback_to_plain_univariate",
                "domain": "covariates_and_horizon",
                "parameter": "features.future_covariates",
                "old_value": str(curr_fut),
                "new_value": "[] (plain univariate)",
                "evidence": (
                    f"all_covariates_noisy={noisy_covs}, covariate_fva_pct={cov_fva_pct:+.2f}%"
                ),
                "rationale": (
                    "All candidate future covariates degraded or failed to improve validation "
                    "accuracy against plain univariate anchors; dropping all decoy covariates "
                    "and reverting to plain univariate forecasting."
                ),
            }
        )

    if (
        bool(diagnostics_summary.get("exog_lag_signal", False))
        and features_cfg.get("future_covariates")
        and not features_cfg.get("exog_lags")
    ):
        exog_lag_steps = [1, 2, 4] if str(profile.freq).upper().startswith("W") else [1, 2, 7]
        fut_for_lags = [str(c) for c in features_cfg.get("future_covariates", [])]
        exog_lags_dict = {c: list(exog_lag_steps) for c in fut_for_lags}
        features_cfg["exog_lags"] = exog_lags_dict
        mutations.append(
            {
                "action": "synthesize_exog_lags",
                "domain": "covariates_and_horizon",
                "parameter": "features.exog_lags",
                "old_value": "{}",
                "new_value": str(exog_lags_dict),
                "evidence": "exog_lag_signal=True (post-promo pull-forward / lagged response)",
                "rationale": (
                    "Residuals exhibit lagged correlation with exogenous drivers; synthesizing "
                    f"lagged covariate features ({exog_lag_steps}) to capture post-promo dips "
                    "and delayed price/promotion effects."
                ),
            }
        )

    # 1.5. Monotonic Price / Promo Elasticity Guardrail Injection
    eff_fut_covs = [str(c) for c in features_cfg.get("future_covariates", [])]
    eff_past_covs = [str(c) for c in features_cfg.get("past_covariates", [])]
    active_cov_set = set(eff_fut_covs) | set(eff_past_covs)
    raw_mono = dict(profile.monotonic_constraints) or infer_monotonic_constraints(
        [*eff_fut_covs, *eff_past_covs]
    )
    active_mono = {k: int(v) for k, v in raw_mono.items() if k in active_cov_set and int(v) != 0}
    has_monotone_variant = any("@monotone" in m for m in current_models)
    if active_mono and not has_monotone_variant:
        mono_candidates = (
            ("lightgbm", "regression_lags")
            if tier in ("first_light", "wide_field")
            else ("lightgbm", "xgboost", "regression_lags")
        )
        mono_added: list[str] = []
        for mc in mono_candidates:
            if mc in avail:
                spec_m = f"{mc}@monotone"
                if spec_m not in current_models:
                    current_models.append(spec_m)
                    added_models.append(spec_m)
                    mono_added.append(spec_m)
                if mc in ("lightgbm", "xgboost") and tier in ("first_light", "wide_field"):
                    model_params.setdefault(
                        spec_m, {"n_estimators": int(th.get("tree_n_estimators_fast", 55))}
                    )
        old_mono = dict(prior_config_dict.get("features", {}).get("monotonic_constraints", {}))
        features_cfg["monotonic_constraints"] = active_mono
        if mono_added:
            strats_m = list(ensemble_cfg.get("strategies", ["inverse_error"]))
            if "champion" not in strats_m:
                strats_m.append("champion")
            ensemble_cfg["strategies"] = strats_m
            mutations.append(
                {
                    "action": "inject_monotone_guardrails",
                    "domain": "covariates_and_horizon",
                    "parameter": "models + features.monotonic_constraints",
                    "old_value": str(old_mono or "unconstrained"),
                    "new_value": f"{', '.join(mono_added)} ({active_mono})",
                    "evidence": f"structural_drivers={list(active_mono.keys())}",
                    "rationale": (
                        "Injecting sign-constrained @monotone learners and monotonic_constraints "
                        "to prevent wrong-signed price/promotion elasticity under collinearity."
                    ),
                }
            )

    # 2. Multiplicative Variance / Log1p Transform Exploration
    resid_hetero = float(diagnostics_summary.get("residual_heteroskedasticity", 0.0))
    has_log_variant = features_cfg.get("transform") in ("log1p", "boxcox") or any(
        "@transform_log1p" in m or "@transform_boxcox" in m for m in current_models
    )
    if (
        not profile.is_compositional_simplex
        and profile.non_negative
        and not profile.integer_valued
        and not has_log_variant
        and (
            resid_hetero >= float(th.get("resid_hetero_min", 0.42))
            or (
                profile.level_vol_corr >= float(th.get("log1p_level_vol_corr_min", 0.65))
                and profile.end_to_start_ratio >= float(th.get("log1p_growth_ratio_min", 1.45))
            )
        )
    ):
        log_added: list[str] = []
        log_candidates = (
            ("lightgbm", "regression_lags", "theta")
            if tier in ("first_light", "wide_field")
            else ("lightgbm", "xgboost", "regression_lags", "theta")
        )
        for cand in log_candidates:
            if cand in avail:
                spec = f"{cand}@transform_log1p"
                if spec not in current_models:
                    current_models.append(spec)
                    added_models.append(spec)
                    log_added.append(spec)
                if cand in ("lightgbm", "xgboost") and tier in ("first_light", "wide_field"):
                    model_params.setdefault(
                        spec, {"n_estimators": int(th.get("tree_n_estimators_fast", 55))}
                    )
        if log_added:
            strats = list(ensemble_cfg.get("strategies", ["inverse_error"]))
            if "champion" not in strats:
                strats.append("champion")
            ensemble_cfg["strategies"] = strats
            mutations.append(
                {
                    "action": "inject_transform_log1p",
                    "domain": "transform_and_hygiene",
                    "parameter": "models",
                    "old_value": "linear_scale_only",
                    "new_value": ", ".join(log_added),
                    "evidence": (
                        f"residual_heteroskedasticity={resid_hetero:.2f}, "
                        f"level_vol_corr={profile.level_vol_corr:.2f}"
                    ),
                    "rationale": (
                        "Residuals exhibit level-dependent variance; injecting @transform_log1p "
                        "variants while reusing Pass 1 linear models via cell borrowing."
                    ),
                }
            )

    # 2.5. Compositional Simplex Log-Ratio Exploration (@transform_ilr / @transform_clr)
    if profile.is_compositional_simplex and where != "bigquery":
        simplex_added: list[str] = []
        simplex_total_val = round(float(profile.simplex_total or 1.0), 4)
        for cand, tag in (
            ("lightgbm", "transform_ilr"),
            ("regression_lags", "transform_ilr"),
            ("theta", "transform_clr"),
            ("lightgbm", "transform_clr"),
        ):
            if cand in avail:
                spec_s = f"{cand}@{tag}"
                if spec_s not in current_models:
                    current_models.append(spec_s)
                    added_models.append(spec_s)
                    simplex_added.append(spec_s)
                if cand == "lightgbm" and tier in ("first_light", "wide_field"):
                    model_params.setdefault(
                        spec_s, {"n_estimators": int(th.get("tree_n_estimators_fast", 55))}
                    )
        features_cfg["simplex_sum"] = simplex_total_val
        if simplex_added:
            strats_s = list(ensemble_cfg.get("strategies", ["inverse_error"]))
            if "champion" not in strats_s:
                strats_s.append("champion")
            ensemble_cfg["strategies"] = strats_s
            mutations.append(
                {
                    "action": "inject_transform_simplex",
                    "domain": "transform_and_hygiene",
                    "parameter": "models + features.simplex_sum",
                    "old_value": str(prior_config_dict.get("features", {}).get("simplex_sum")),
                    "new_value": f"{', '.join(simplex_added)} (simplex_sum={simplex_total_val})",
                    "evidence": (
                        f"is_compositional_simplex=True, simplex_total={simplex_total_val}"
                    ),
                    "rationale": (
                        "Panel series form a constant-sum compositional simplex; injecting "
                        "Aitchison @transform_ilr and @transform_clr variants with exact "
                        "post-forecast simplex closure."
                    ),
                }
            )

    # 3. Lead-Time Horizon Crossover -> Direct Multi-Horizon Variants + Horizon Specialist
    crossover_step = diagnostics_summary.get("horizon_crossover_step")
    late_decay_ratio = float(diagnostics_summary.get("late_horizon_degradation_ratio", 1.0))
    has_direct = any("@direct" in m for m in current_models)
    has_specialist_regime = (
        is_intermittent_heavy or has_hierarchy or is_probabilistic_goal or has_cold_start
    )
    if not has_direct and (
        (isinstance(crossover_step, int) and 2 <= crossover_step < profile.horizon)
        or (
            not has_specialist_regime
            and late_decay_ratio >= float(th.get("direct_horizon_decay_ratio_min", 1.38))
        )
    ):
        direct_added: list[str] = []
        direct_candidates = (
            ("regression_lags", "lightgbm")
            if tier in ("first_light", "wide_field")
            else ("regression_lags", "lightgbm", "xgboost")
        )
        for ml_cand in direct_candidates:
            if ml_cand in avail:
                spec = f"{ml_cand}@direct"
                if spec not in current_models:
                    current_models.append(spec)
                    added_models.append(spec)
                    direct_added.append(spec)
                if ml_cand in ("lightgbm", "xgboost") and tier in ("first_light", "wide_field"):
                    model_params.setdefault(spec, {"n_estimators": 45})
        if direct_added:
            strats_hd = list(ensemble_cfg.get("strategies", ["inverse_error"]))
            if "horizon_specialist" not in strats_hd:
                strats_hd.append("horizon_specialist")
            ensemble_cfg["strategies"] = strats_hd
            mutations.append(
                {
                    "action": "inject_direct_horizon_models",
                    "domain": "covariates_and_horizon",
                    "parameter": "models + ensemble.strategies",
                    "old_value": str(prior_config_dict.get("ensemble", {}).get("strategies")),
                    "new_value": f"{', '.join(direct_added)} + horizon_specialist",
                    "evidence": (
                        f"horizon_crossover_step={crossover_step}, "
                        f"late_horizon_degradation_ratio={late_decay_ratio:.2f}"
                    ),
                    "rationale": (
                        "Recursive lag rollouts degrade beyond short lead times; adding @direct "
                        "horizon models and enabling 'horizon_specialist' ensembling."
                    ),
                }
            )

    # 4. Structural Breaks & Outlier Spikes Discovered in Post-Run Residual Audit
    cp_share = float(diagnostics_summary.get("change_point_share", profile.structural_break_share))
    anom_share = float(diagnostics_summary.get("anomaly_share", profile.outlier_spike_share))
    if cp_share >= float(th.get("structural_break_share_min", 0.15)) and not features_cfg.get(
        "level_shift", False
    ):
        features_cfg["level_shift"] = True
        mutations.append(
            {
                "action": "enable_level_shift",
                "domain": "transform_and_hygiene",
                "parameter": "features.level_shift",
                "old_value": "False",
                "new_value": "True",
                "evidence": f"change_point_share={cp_share:.1%}",
                "rationale": (
                    "Post-fit change-point audit flagged structural level shifts; enabling "
                    "binary-segmentation step indicators."
                ),
            }
        )
    if (
        anom_share >= float(th.get("outlier_spike_share_min", 0.10))
        and features_cfg.get("outlier_policy", "none") == "none"
    ):
        features_cfg["outlier_policy"] = "stl_resid"
        mutations.append(
            {
                "action": "enable_stl_resid_outlier_scrubbing",
                "domain": "transform_and_hygiene",
                "parameter": "features.outlier_policy",
                "old_value": "none",
                "new_value": "stl_resid",
                "evidence": f"anomaly_share={anom_share:.1%}",
                "rationale": (
                    "Residual anomaly audit flagged extreme historical spikes; enabling "
                    "fold-safe STL residual outlier scrubbing."
                ),
            }
        )
    if (
        bool(diagnostics_summary.get("sliding_window_recommended", False))
        and backtest_cfg.get("scheme", "expanding") == "expanding"
        and profile.median_n_obs >= max(180, 4 * profile.horizon)
    ):
        backtest_cfg["scheme"] = "sliding"
        mutations.append(
            {
                "action": "enable_sliding_window_backtest",
                "domain": "transform_and_hygiene",
                "parameter": "backtest.scheme",
                "old_value": "expanding",
                "new_value": "sliding",
                "evidence": (
                    f"change_point_share={cp_share:.1%}, median_n_obs={profile.median_n_obs}"
                ),
                "rationale": (
                    "Persistent structural breaks with deep history bias expanding-window folds "
                    "toward pre-shift regimes; switching to sliding-window cross-validation."
                ),
            }
        )

    # 5. Intermittent / Lumpy Demand Specialist Escalation (dgp_03)
    if is_intermittent_heavy:
        inter_added: list[str] = []
        for inter_spec in ("naive_mean", "croston@classic", "croston@sba", "croston@tsb"):
            base_i = inter_spec.split("@", 1)[0]
            if base_i in avail and inter_spec not in current_models:
                current_models.append(inter_spec)
                added_models.append(inter_spec)
                inter_added.append(inter_spec)
        if inter_added:
            features_cfg["regime_routing"] = True
            strats_i = list(ensemble_cfg.get("strategies", ["inverse_error"]))
            for s_i in ("champion", "median"):
                if s_i not in strats_i:
                    strats_i.append(s_i)
            ensemble_cfg["strategies"] = strats_i
            mutations.append(
                {
                    "action": "inject_intermittent_specialists",
                    "domain": "regime_and_specialists",
                    "parameter": "models + features.regime_routing",
                    "old_value": (
                        f"regime_routing="
                        f"{prior_config_dict.get('features', {}).get('regime_routing')}"
                    ),
                    "new_value": f"+{', '.join(inter_added)}, regime_routing=True",
                    "evidence": (
                        f"zero_fraction={profile.zero_fraction:.1%}, "
                        f"median_adi={profile.median_adi:.2f}, regime={profile.dominant_regime}"
                    ),
                    "rationale": (
                        "High zero-inflation and inter-demand intervals require dedicated "
                        "Syntetos-Boylan (SBA), Classic Croston, and unbiased level anchors "
                        "under SBC demand regime routing."
                    ),
                }
            )

    # 6. Cold-Start & Mixed-History Cross-Series Pooling / Donor Transfer Escalation (dgp_11)
    cold_start_donor_sim = max(
        float(getattr(profile, "cold_start_donor_similarity", 0.0)),
        float(diagnostics_summary.get("cold_start_donor_similarity", 0.0)),
    )
    cold_start_rec = bool(diagnostics_summary.get("cold_start_donor_transfer_recommended", False))
    if (
        has_cold_start or cold_start_donor_sim > 0.0 or cold_start_rec
    ) and not is_intermittent_heavy:
        cs_added: list[str] = []
        for cs_cand in ("holtwinters", "regression_lags", "xgboost"):
            if cs_cand in avail and cs_cand not in current_models:
                current_models.append(cs_cand)
                added_models.append(cs_cand)
                cs_added.append(cs_cand)
                if cs_cand == "xgboost" and tier in ("first_light", "wide_field"):
                    model_params.setdefault(
                        cs_cand, {"n_estimators": int(th.get("tree_n_estimators_fast", 55))}
                    )
        donor_transfer_active = (
            cold_start_rec
            or cold_start_donor_sim >= 0.65
            or (has_cold_start and profile.n_series >= 2 and profile.min_n_obs < 14)
        )
        needs_cs_flag = (
            donor_transfer_active and not bool(features_cfg.get("cold_start_transfer"))
        ) or (bool(cs_added) or not bool(features_cfg.get("regime_routing")))
        if cs_added or (donor_transfer_active and needs_cs_flag):
            features_cfg["regime_routing"] = True
            if donor_transfer_active:
                features_cfg["cold_start_transfer"] = True
                if profile.has_similarity_clusters or profile.optimal_similarity_clusters >= 2:
                    features_cfg["cold_start_matching"] = "hybrid"
            strats_cs = list(ensemble_cfg.get("strategies", ["inverse_error"]))
            if "champion" not in strats_cs:
                strats_cs.append("champion")
            if n_folds >= 2 and "nnls" not in strats_cs:
                strats_cs.append("nnls")
            ensemble_cfg["strategies"] = strats_cs
            mutations.append(
                {
                    "action": (
                        "enable_cold_start_transfer"
                        if donor_transfer_active
                        else "enable_cold_start_pooling"
                    ),
                    "domain": "regime_and_specialists",
                    "parameter": "models + features.regime_routing + features.cold_start_transfer",
                    "old_value": f"{len(current_models) - len(cs_added)} models",
                    "new_value": (
                        f"+{', '.join(cs_added) or 'existing'}, regime_routing=True, "
                        f"cold_start_transfer={donor_transfer_active}"
                    ),
                    "evidence": (
                        f"cold_start_share={profile.regime_shares.get('cold_start', 0.0):.1%}, "
                        f"min_n_obs={profile.min_n_obs}, "
                        f"cold_start_donor_similarity={cold_start_donor_sim:.2f}"
                    ),
                    "rationale": (
                        "Panel mixes mature donor series and short-history cold-start series; "
                        "enabling k-NN analog donor shrinkage transfer and SBC regime routing."
                    ),
                }
            )

    # 6b. Trajectory Similarity Clustering & Cross-Series Peer Context Escalation (Track P)
    sim_sil_min = float(th.get("similarity_silhouette_threshold", 0.30))
    if (
        bool(th.get("enable_similarity_global", True))
        and where != "bigquery"
        and profile.n_series >= 2
        and (
            profile.has_similarity_clusters
            or (
                profile.optimal_similarity_clusters >= 2
                and profile.similarity_silhouette_score >= sim_sil_min
            )
            or bool(diagnostics_summary.get("cold_start_donor_transfer_recommended", False))
        )
    ):
        features_cfg["similarity_cluster_feature"] = True
        features_cfg["similarity_n_clusters"] = int(max(profile.optimal_similarity_clusters, 2))
        sim_added: list[str] = []
        for sim_base in ("lightgbm", "regression_lags"):
            if sim_base in avail:
                sim_var = f"{sim_base}@similarity_global"
                if sim_var not in current_models:
                    current_models.append(sim_var)
                    added_models.append(sim_var)
                    sim_added.append(sim_var)
                    if sim_base == "lightgbm" and tier in ("first_light", "wide_field"):
                        model_params.setdefault(
                            sim_var,
                            {"n_estimators": int(th.get("tree_n_estimators_fast", 55))},
                        )
        was_sim_active = bool(
            prior_config_dict.get("features", {}).get("similarity_cluster_feature", False)
        )
        if sim_added or not was_sim_active:
            mutations.append(
                {
                    "action": "inject_similarity_global",
                    "domain": "covariates_and_horizon",
                    "parameter": "models + features.similarity_cluster_feature",
                    "old_value": "similarity_cluster_feature=False",
                    "new_value": (
                        f"+{', '.join(sim_added) or 'similarity_global'}, "
                        "similarity_cluster_feature=True "
                        f"(K={features_cfg['similarity_n_clusters']})"
                    ),
                    "evidence": (
                        f"optimal_similarity_clusters={profile.optimal_similarity_clusters}, "
                        f"similarity_silhouette_score={profile.similarity_silhouette_score:.2f}, "
                        f"mean_pairwise_similarity={profile.mean_pairwise_similarity:.2f}"
                    ),
                    "rationale": (
                        "Panel exhibits distinct trajectory clusters; synthesizing "
                        "similarity_cluster_id and injecting @similarity_global peer-context lag "
                        "specialists."
                    ),
                }
            )
        if (
            not has_hierarchy
            and not bool(hierarchy_cfg.get("similarity_hierarchy", False))
            and profile.n_series >= 4
            and profile.optimal_similarity_clusters >= 2
            and profile.similarity_silhouette_score >= sim_sil_min
        ):
            hierarchy_cfg["similarity_hierarchy"] = True
            hierarchy_cfg["similarity_n_clusters"] = int(profile.optimal_similarity_clusters)
            hierarchy_cfg.setdefault("reconciliation_methods", ["wls_struct", "mint_shrink"])
            mutations.append(
                {
                    "action": "enable_similarity_hierarchy",
                    "domain": "regime_and_specialists",
                    "parameter": "hierarchy.similarity_hierarchy",
                    "old_value": "False",
                    "new_value": f"True (K={profile.optimal_similarity_clusters})",
                    "evidence": (
                        f"optimal_similarity_clusters={profile.optimal_similarity_clusters}, "
                        f"similarity_silhouette_score={profile.similarity_silhouette_score:.2f}"
                    ),
                    "rationale": (
                        "Materializing synthetic __sim_cluster_id__ hierarchy for coherent "
                        "cross-cluster WLS/MinT reconciliation."
                    ),
                }
            )

    # 7. Hierarchical Non-Negative Coherent & Cross-Temporal Specialist Escalation (dgp_08 / dgp_14)
    if has_hierarchy:
        hier_added: list[str] = []
        for h_cand in ("holtwinters", "regression_lags", "xgboost"):
            if h_cand in avail and h_cand not in current_models:
                current_models.append(h_cand)
                added_models.append(h_cand)
                hier_added.append(h_cand)
                if h_cand == "xgboost" and tier in ("first_light", "wide_field"):
                    model_params.setdefault(
                        h_cand, {"n_estimators": int(th.get("tree_n_estimators_fast", 55))}
                    )
        rec_methods = list(select_hierarchy_reconciliation_methods(profile, tier=tier))
        if profile.horizon >= 7 and profile.median_n_obs >= 28:
            hierarchy_cfg["reconcile_temporal"] = True
            hierarchy_cfg["cross_temporal"] = True
            if "cross_temporal_mint" not in rec_methods:
                rec_methods.append("cross_temporal_mint")
        hierarchy_cfg["reconciliation_methods"] = rec_methods
        if hier_added:
            strats_h = list(ensemble_cfg.get("strategies", ["inverse_error"]))
            if "champion" not in strats_h:
                strats_h.append("champion")
            ensemble_cfg["strategies"] = strats_h
            mutations.append(
                {
                    "action": "refine_hierarchical_coherence",
                    "domain": "regime_and_specialists",
                    "parameter": "models + hierarchy.reconciliation_methods",
                    "old_value": f"{len(current_models) - len(hier_added)} base models",
                    "new_value": (
                        f"+{', '.join(hier_added)} (reconciled via {', '.join(rec_methods)})"
                    ),
                    "evidence": (
                        f"hierarchy_id_cols={list(profile.hierarchy_id_cols)}, "
                        f"hierarchy_node_count={profile.hierarchy_node_count or profile.n_series}"
                    ),
                    "rationale": (
                        "Adding triple exponential smoothing and regularized lag models across all "
                        "hierarchy nodes before applying scale-aware coherent reconciliation "
                        f"({', '.join(rec_methods)})."
                    ),
                }
            )
    elif (
        profile.is_compositional_simplex
        and profile.horizon >= 7
        and profile.median_n_obs >= 28
        and where != "bigquery"
        and not bool(hierarchy_cfg.get("reconcile_temporal", False))
    ):
        hierarchy_cfg["reconcile_temporal"] = True
        hierarchy_cfg.setdefault("reconciliation_methods", ["wls_struct"])
        mutations.append(
            {
                "action": "enable_temporal_reconciliation",
                "domain": "regime_and_specialists",
                "parameter": "hierarchy.reconcile_temporal",
                "old_value": "False",
                "new_value": "True (wls_struct)",
                "evidence": f"freq='{profile.freq}', horizon={profile.horizon}",
                "rationale": (
                    "Enables multi-horizon THieF temporal hierarchy reconciliation across "
                    "aggregated calendar horizons."
                ),
            }
        )

    # 8. Probabilistic / Newsvendor Service-Level Quantile Refinement (dgp_10)
    if is_probabilistic_goal:
        prob_added: list[str] = []
        for p_cand in ("holtwinters", "regression_lags", "xgboost"):
            if p_cand in avail and p_cand not in current_models:
                current_models.append(p_cand)
                added_models.append(p_cand)
                prob_added.append(p_cand)
                if p_cand == "xgboost" and tier in ("first_light", "wide_field"):
                    model_params.setdefault(
                        p_cand, {"n_estimators": int(th.get("tree_n_estimators_fast", 55))}
                    )
        old_pf = str(output_cfg.get("point_forecast", "median"))
        if prob_added or old_pf != "auto":
            output_cfg["point_forecast"] = "auto"
            if (
                goal == "service_level"
                and output_cfg.get("target_quantile") is None
                and output_cfg.get("underage_cost") is None
            ):
                output_cfg["underage_cost"] = 9.0
                output_cfg["overage_cost"] = 1.0
            strats_p = list(ensemble_cfg.get("strategies", ["inverse_error"]))
            if "champion" not in strats_p:
                strats_p.append("champion")
            if n_folds >= 2 and "nnls" not in strats_p:
                strats_p.append("nnls")
            ensemble_cfg["strategies"] = strats_p
            mutations.append(
                {
                    "action": "refine_probabilistic_quantiles",
                    "domain": "regime_and_specialists",
                    "parameter": "models + output.point_forecast",
                    "old_value": f"point_forecast={old_pf}",
                    "new_value": (f"+{', '.join(prob_added) or 'existing'}, point_forecast='auto'"),
                    "evidence": f"goal='{goal}', decision_metric='{decision_metric}'",
                    "rationale": (
                        "Optimizing upper-tail Newsvendor pinball / interval loss via per-cell "
                        "OOF arm calibration (point_forecast='auto') and expanded learners."
                    ),
                }
            )

    # 8.2. Non-Exchangeable Drift -> Adaptive Conformal Inference (ACI / CQR) Escalation
    ks_drift = max(
        float(getattr(profile, "residual_drift_ks_stat", 0.0)),
        float(diagnostics_summary.get("residual_drift_ks_stat", 0.0)),
    )
    cov_drift = bool(diagnostics_summary.get("coverage_drift_detected", False)) or (
        is_probabilistic_goal and ks_drift >= 0.28
    )
    old_cal = str(output_cfg.get("calibration_method", "conformal"))
    if cov_drift and old_cal == "conformal":
        output_cfg["calibration_method"] = "aci_normalized"
        output_cfg.setdefault("aci_gamma", 0.05)
        mutations.append(
            {
                "action": "enable_adaptive_conformal",
                "domain": "regime_and_specialists",
                "parameter": "output.calibration_method",
                "old_value": old_cal,
                "new_value": f"aci_normalized (aci_gamma={output_cfg['aci_gamma']})",
                "evidence": (
                    f"coverage_drift_detected={cov_drift}, residual_drift_ks_stat={ks_drift:.2f}"
                ),
                "rationale": (
                    "Non-exchangeable residual drift detected across backtest folds; escalating "
                    "prediction intervals to Adaptive Conformal Inference (ACI) online tracking."
                ),
            }
        )

    # 8.5. Censored Demand / Stockout Reconstruction Specialist Escalation (dgp_07)
    has_censored = bool(profile.censored_col) or bool(features_cfg.get("censored_col"))
    if has_censored:
        cens_added: list[str] = []
        for c_cand in ("holtwinters", "regression_lags", "xgboost"):
            if c_cand in avail and c_cand not in current_models:
                current_models.append(c_cand)
                added_models.append(c_cand)
                cens_added.append(c_cand)
                if c_cand == "xgboost" and tier in ("first_light", "wide_field"):
                    model_params.setdefault(
                        c_cand, {"n_estimators": int(th.get("tree_n_estimators_fast", 55))}
                    )
        if cens_added:
            strats_c = list(ensemble_cfg.get("strategies", ["inverse_error"]))
            for s_tag in ("champion", "horizon_specialist"):
                if s_tag not in strats_c:
                    strats_c.append(s_tag)
            ensemble_cfg["strategies"] = strats_c
            mutations.append(
                {
                    "action": "refine_censored_demand_models",
                    "domain": "regime_and_specialists",
                    "parameter": "models + ensemble.strategies",
                    "old_value": f"censored_col={features_cfg.get('censored_col')}",
                    "new_value": f"+{', '.join(cens_added)}",
                    "evidence": f"censored_col='{features_cfg.get('censored_col')}'",
                    "rationale": (
                        "Adding triple exponential smoothing, regularized linear lags, and "
                        "gradient boosting over reconstructed uncensored latent demand."
                    ),
                }
            )

    # 8.8. In-Warehouse BigQuery SQL Foundation Escalation (`where == 'bigquery'`)
    if where == "bigquery" and "timesfm" in avail and "timesfm" not in current_models:
        current_models.append("timesfm")
        added_models.append("timesfm")
        ensemble_cfg["enabled"] = True
        strats_bq = list(ensemble_cfg.get("strategies", ["inverse_error", "mean"]))
        for s_tag in ("champion", "horizon_specialist"):
            if s_tag not in strats_bq:
                strats_bq.append(s_tag)
        ensemble_cfg["strategies"] = strats_bq
        mutations.append(
            {
                "action": "escalate_bigquery_foundation",
                "domain": "regime_and_specialists",
                "parameter": "models + ensemble.strategies",
                "old_value": "arima_plus",
                "new_value": "arima_plus, timesfm (with champion + horizon_specialist blending)",
                "evidence": "where='bigquery', Pass 1 evaluated arima_plus baseline",
                "rationale": (
                    "Escalating in-warehouse BigQuery SQL portfolio to include AI.FORECAST "
                    "(TimesFM foundation model) while borrowing Pass 1's ARIMA_PLUS cells."
                ),
            }
        )

    # 9. Residual Autocorrelation / Underfitting -> Escalate Model Expressiveness
    resid_acf1 = float(diagnostics_summary.get("residual_autocorr_lag1", 0.0))
    fva_pct = float(diagnostics_summary.get("fva_vs_naive_pct", 0.0))
    if (
        not mutations
        and (
            resid_acf1 >= float(th.get("resid_acf1_escalate_min", 0.30))
            or fva_pct < float(th.get("fva_escalate_min_pct", 2.0))
        )
        and not (wn_stop and diagnostics_summary.get("white_noise_residuals", False))
    ):
        escalated: list[str] = []
        esc_pool = (
            ("holtwinters", "regression_lags", "catboost", "random_forest", "fft", "autoets")
            if tier in ("first_light", "wide_field")
            else ("catboost", "random_forest", "stl_bagging", "autoets", "tide")
        )
        for cand in esc_pool:
            if cand in avail and cand not in [m.split("@", 1)[0] for m in current_models]:
                spec_cand = f"{cand}@global" if (cand == "tide" and profile.n_series >= 4) else cand
                current_models.append(spec_cand)
                added_models.append(spec_cand)
                escalated.append(spec_cand)
                if tier in ("first_light", "wide_field"):
                    if cand == "catboost":
                        model_params.setdefault(spec_cand, {"iterations": 80})
                    elif cand in ("lightgbm", "xgboost", "random_forest"):
                        model_params.setdefault(spec_cand, {"n_estimators": 80})
                if len(escalated) >= 2:
                    break
        if escalated:
            if profile.horizon >= 7 and profile.median_n_obs >= 28 and where != "bigquery":
                hierarchy_cfg["reconcile_temporal"] = True
            strats_esc = list(ensemble_cfg.get("strategies", ["inverse_error"]))
            if "champion" not in strats_esc:
                strats_esc.append("champion")
            ensemble_cfg["strategies"] = strats_esc
            mutations.append(
                {
                    "action": "escalate_model_diversity",
                    "domain": "regime_and_specialists",
                    "parameter": "models",
                    "old_value": f"{len(current_models) - len(escalated)} models",
                    "new_value": f"+{', '.join(escalated)}",
                    "evidence": f"residual_acf1={resid_acf1:.2f}, fva_vs_naive_pct={fva_pct:.2f}%",
                    "rationale": (
                        "Exploitable autocorrelation remains in Pass 1 residuals; expanding model "
                        "diversity while borrowing completed Pass 1 models."
                    ),
                }
            )

    freq_lags_p2 = _frequency_matched_lags(profile, n_folds=n_folds)
    if freq_lags_p2 is not None:
        for lag_m in ("lightgbm", "xgboost", "catboost", "random_forest", "regression_lags"):
            if any(m.split("@", 1)[0] == lag_m for m in current_models):
                model_params.setdefault(lag_m, {}).setdefault("lags", list(freq_lags_p2))

    if _return_mutations_only:
        return mutations

    return {
        "models": current_models,
        "added_models": added_models,
        "model_params": model_params,
        "features": features_cfg,
        "output": output_cfg,
        "ensemble": ensemble_cfg,
        "backtest": backtest_cfg,
        "hierarchy": hierarchy_cfg,
        "mutations": mutations,
    }
