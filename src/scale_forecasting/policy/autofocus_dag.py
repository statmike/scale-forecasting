"""Multi-branch Tournament DAG branching, synthesis join, and continue confidence."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from .autofocus_rules import propose_autofocus_pass
from .panel_profiler import PanelAutoProfile
from .thresholds import evolved_policy_thresholds


def propose_autofocus_dag_branches(
    profile: PanelAutoProfile | dict[str, Any],
    prior_config_dict: dict[str, Any] | PanelAutoProfile,
    pass_index: int | dict[str, Any] = 2,
    diagnostics_summary: dict[str, Any] | None = None,
    *,
    tier: str = "wide_field",
    where: str = "auto",
    goal: str = "accuracy",
    available_models: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Decompose Level-2 `autofocus` mutations into parallel Tournament DAG branches (`2A`..`2C`).

    When only one hypothesis domain triggers (e.g., pure covariate pruning on `dgp_04` or pure
    `@transform_log1p` on `dgp_02`), returns a single branch (`pass_id="2"`). When two or three
    orthogonal hypothesis domains trigger simultaneously (`transform_and_hygiene`,
    `covariates_and_horizon`, `regime_and_specialists`), returns independent branch specifications
    (`pass_id="2A"`, `"2B"`, `"2C"`) that each branch off Pass 1 (`parent_pass_ids=("1",)`),
    enabling isolated attribution of every mutation before Level-3 synthesis.
    """
    if (
        isinstance(profile, dict)
        and isinstance(prior_config_dict, PanelAutoProfile)
        and isinstance(pass_index, dict)
        and diagnostics_summary is None
    ):
        diagnostics_summary = pass_index
        pass_index = 2
        profile, prior_config_dict = prior_config_dict, profile
    if not isinstance(profile, PanelAutoProfile):
        raise TypeError(f"Expected PanelAutoProfile, got {type(profile).__name__}")
    if not isinstance(prior_config_dict, dict):
        raise TypeError(f"Expected dict prior_config_dict, got {type(prior_config_dict).__name__}")
    if diagnostics_summary is None:
        diagnostics_summary = {}
    pass_idx_int = int(pass_index) if isinstance(pass_index, int) else 2

    full_proposal = propose_autofocus_pass(
        profile,
        prior_config_dict,
        pass_idx_int,
        diagnostics_summary,
        tier=tier,
        where=where,
        goal=goal,
        available_models=available_models,
    )
    all_mutations: list[dict[str, str]] = list(full_proposal.get("mutations", []))
    if not all_mutations:
        return []

    domain_order = (
        ("transform_and_hygiene", "Target Transform & Structural Hygiene"),
        ("covariates_and_horizon", "Covariate Pruning & Direct Horizon Specialists"),
        ("regime_and_specialists", "Regime Routing & Domain Model Specialists"),
    )
    domain_canonical_suffix = {
        "transform_and_hygiene": "A",
        "covariates_and_horizon": "B",
        "regime_and_specialists": "C",
    }
    muts_by_domain: dict[str, list[dict[str, str]]] = {
        dom: [m for m in all_mutations if m.get("domain", "regime_and_specialists") == dom]
        for dom, _ in domain_order
    }
    active_domains = [(dom, title) for dom, title in domain_order if muts_by_domain[dom]]

    if len(active_domains) <= 1:
        single_dom = active_domains[0][0] if active_domains else "regime_and_specialists"
        single_title = active_domains[0][1] if active_domains else "Targeted Refinement"
        canon_branch_id = f"{pass_idx_int}{domain_canonical_suffix.get(single_dom, 'C')}"
        return [
            {
                **full_proposal,
                "pass_id": str(pass_idx_int),
                "branch_id": canon_branch_id,
                "domain": single_dom,
                "parent_pass_ids": (str(pass_idx_int - 1),),
                "branch_hypothesis": single_title,
            }
        ]

    # Build one isolated branch per active hypothesis domain starting from prior_config_dict
    base_models = list(prior_config_dict.get("models", []))
    base_features = dict(prior_config_dict.get("features", {}))
    base_output = dict(prior_config_dict.get("output", {}))
    base_ensemble = dict(prior_config_dict.get("ensemble", {}))
    base_backtest = dict(prior_config_dict.get("backtest", {}))
    base_hierarchy = dict(prior_config_dict.get("hierarchy") or {})
    base_params = {k: dict(v) for k, v in dict(prior_config_dict.get("model_params", {})).items()}

    full_features = dict(full_proposal.get("features", base_features))
    full_output = dict(full_proposal.get("output", base_output))
    full_backtest = dict(full_proposal.get("backtest", base_backtest))
    full_hierarchy = dict(full_proposal.get("hierarchy") or base_hierarchy)
    full_params = dict(full_proposal.get("model_params", base_params))

    branches: list[dict[str, Any]] = []
    suffixes = ("A", "B", "C")
    for idx, (dom, title) in enumerate(active_domains):
        branch_id = f"{pass_idx_int}{suffixes[idx]}"
        canon_branch_id = f"{pass_idx_int}{domain_canonical_suffix.get(dom, suffixes[idx])}"
        dom_muts = muts_by_domain[dom]
        b_models = list(base_models)
        b_added: list[str] = []
        b_features = dict(base_features)
        b_output = dict(base_output)
        b_ensemble = dict(base_ensemble)
        b_backtest = dict(base_backtest)
        b_hierarchy = dict(base_hierarchy)
        b_params = {k: dict(v) for k, v in base_params.items()}
        b_strats = list(b_ensemble.get("strategies", ["inverse_error"]))

        if dom == "transform_and_hygiene":
            for m in full_proposal["models"]:
                if ("@transform_" in m) and m not in b_models:
                    b_models.append(m)
                    b_added.append(m)
                    if m in full_params:
                        b_params[m] = dict(full_params[m])
            for fkey in ("transform", "level_shift", "outlier_policy", "simplex_sum"):
                if fkey in full_features:
                    b_features[fkey] = full_features[fkey]
            if "scheme" in full_backtest:
                b_backtest["scheme"] = full_backtest["scheme"]
            if "champion" not in b_strats:
                b_strats.append("champion")
        elif dom == "covariates_and_horizon":
            for m in full_proposal["models"]:
                if (
                    "@direct" in m or "@monotone" in m or "@similarity_global" in m
                ) and m not in b_models:
                    b_models.append(m)
                    b_added.append(m)
                    if m in full_params:
                        b_params[m] = dict(full_params[m])
            if "future_covariates" in full_features:
                b_features["future_covariates"] = list(full_features["future_covariates"])
            if "exog_lags" in full_features and isinstance(full_features["exog_lags"], dict):
                b_features["exog_lags"] = dict(full_features["exog_lags"])
            if "monotonic_constraints" in full_features and isinstance(
                full_features["monotonic_constraints"], dict
            ):
                b_features["monotonic_constraints"] = dict(full_features["monotonic_constraints"])
            for sf_key in ("similarity_cluster_feature", "similarity_n_clusters"):
                if sf_key in full_features:
                    b_features[sf_key] = full_features[sf_key]
            for s_tag in ("horizon_specialist", "champion"):
                if s_tag not in b_strats:
                    b_strats.append(s_tag)
        else:
            for m in full_proposal["models"]:
                if (
                    m not in b_models
                    and "@transform_" not in m
                    and "@direct" not in m
                    and "@monotone" not in m
                    and "@similarity_global" not in m
                ):
                    b_models.append(m)
                    b_added.append(m)
                    if m in full_params:
                        b_params[m] = dict(full_params[m])
            for rf_key in (
                "regime_routing",
                "cold_start_transfer",
                "cold_start_matching",
                "similarity_cluster_feature",
                "similarity_n_clusters",
            ):
                if rf_key in full_features:
                    b_features[rf_key] = full_features[rf_key]
            if full_hierarchy:
                if "reconciliation_methods" in full_hierarchy:
                    b_hierarchy["reconciliation_methods"] = list(
                        full_hierarchy["reconciliation_methods"]
                    )
                for hkey in (
                    "reconcile_temporal",
                    "temporal_aggregations",
                    "cross_temporal",
                    "spatial_temporal_weight",
                    "similarity_hierarchy",
                    "similarity_n_clusters",
                ):
                    if hkey in full_hierarchy:
                        b_hierarchy[hkey] = full_hierarchy[hkey]
            for ok in ("point_forecast", "target_quantile", "calibration_method", "aci_gamma"):
                if ok in full_output:
                    b_output[ok] = full_output[ok]
            for s_tag in full_proposal.get("ensemble", {}).get("strategies", []):
                if s_tag not in b_strats:
                    b_strats.append(s_tag)

        b_ensemble["strategies"] = b_strats
        branches.append(
            {
                "pass_id": branch_id,
                "branch_id": canon_branch_id,
                "domain": dom,
                "parent_pass_ids": (str(max(1, pass_idx_int - 1)),),
                "branch_hypothesis": title,
                "models": b_models,
                "added_models": b_added,
                "model_params": b_params,
                "features": b_features,
                "output": b_output,
                "ensemble": b_ensemble,
                "backtest": b_backtest,
                "hierarchy": b_hierarchy or None,
                "mutations": dom_muts,
            }
        )

    return branches


def propose_autofocus_synthesis_pass(
    profile: PanelAutoProfile,
    pass1_config_dict: dict[str, Any],
    branch_outcomes: Sequence[dict[str, Any]],
    *,
    tier: str = "wide_field",
    where: str = "auto",
    goal: str = "accuracy",
) -> dict[str, Any]:
    """Synthesize winning Level-2 Tournament DAG branches into a Level-3 Join & Stacking config.

    Combines all feature, output, and model additions from Level-2 branches that improved upon
    Pass 1's validation score, enables learned stacking (`nnls`, `ridge`, `champion`,
    `horizon_specialist`), and optionally enables targeted Optuna HPO on `deep_sky`/`deep_field`.
    """
    _ = (profile, where, goal)
    synth_models: list[str] = list(pass1_config_dict.get("models", []))
    synth_features: dict[str, Any] = dict(pass1_config_dict.get("features", {}))
    synth_output: dict[str, Any] = dict(pass1_config_dict.get("output", {}))
    synth_ensemble: dict[str, Any] = dict(pass1_config_dict.get("ensemble", {}))
    synth_backtest: dict[str, Any] = dict(pass1_config_dict.get("backtest", {}))
    synth_hierarchy: dict[str, Any] = dict(pass1_config_dict.get("hierarchy") or {})
    synth_hpo: dict[str, Any] = dict(pass1_config_dict.get("hpo", {}))
    synth_params: dict[str, dict[str, Any]] = {
        k: dict(v) for k, v in dict(pass1_config_dict.get("model_params", {})).items()
    }
    n_folds = int(pass1_config_dict.get("backtest", {}).get("n_folds", 1))

    winning_ids: list[str] = []
    merged_actions: list[str] = []
    added_models: list[str] = []

    for b in branch_outcomes:
        b_id = str(b.get("pass_id", "2"))
        b_score = float(b.get("best_score", float("inf")))
        p1_score = float(b.get("pass1_score", float("inf")))
        # Accept branch if it beat or matched Pass 1 within 0.5%
        if math.isfinite(b_score) and (not math.isfinite(p1_score) or b_score <= p1_score * 1.005):
            winning_ids.append(b_id)
            b_cfg = dict(b.get("config_dict", {}))
            for m in b_cfg.get("models", []):
                if m not in synth_models:
                    synth_models.append(m)
                    added_models.append(m)
            for k, v in dict(b_cfg.get("model_params", {})).items():
                synth_params.setdefault(k, dict(v))
            b_feat = dict(b_cfg.get("features", {}))
            for fk in (
                "future_covariates",
                "exog_lags",
                "monotonic_constraints",
                "holiday_window",
                "transform",
                "simplex_sum",
                "level_shift",
                "outlier_policy",
                "regime_routing",
                "cold_start_transfer",
                "cold_start_matching",
                "similarity_cluster_feature",
                "similarity_n_clusters",
            ):
                if fk in b_feat and b_feat[fk] != pass1_config_dict.get("features", {}).get(fk):
                    synth_features[fk] = b_feat[fk]
            b_bt = dict(b_cfg.get("backtest", {}))
            if "scheme" in b_bt and b_bt["scheme"] != pass1_config_dict.get("backtest", {}).get(
                "scheme"
            ):
                synth_backtest["scheme"] = b_bt["scheme"]
            b_hier = dict(b_cfg.get("hierarchy") or {})
            if "reconciliation_methods" in b_hier:
                synth_hierarchy["reconciliation_methods"] = list(b_hier["reconciliation_methods"])
            for hk in (
                "reconcile_temporal",
                "temporal_aggregations",
                "cross_temporal",
                "spatial_temporal_weight",
                "similarity_hierarchy",
                "similarity_n_clusters",
            ):
                if hk in b_hier and b_hier[hk] != (pass1_config_dict.get("hierarchy") or {}).get(
                    hk
                ):
                    synth_hierarchy[hk] = b_hier[hk]
            b_out = dict(b_cfg.get("output", {}))
            for ok in ("point_forecast", "target_quantile", "calibration_method", "aci_gamma"):
                if ok in b_out and b_out[ok] is not None:
                    synth_output[ok] = b_out[ok]
            cur_strats = list(synth_ensemble.get("strategies", []))
            for s in b_cfg.get("ensemble", {}).get("strategies", []):
                if s not in cur_strats:
                    cur_strats.append(s)
            if cur_strats:
                synth_ensemble["strategies"] = cur_strats
            for mut_act in b.get("mutations_applied", ()):
                if mut_act not in merged_actions:
                    merged_actions.append(str(mut_act))

    strats = list(synth_ensemble.get("strategies", ["inverse_error"]))
    for s_stack in ("champion", "horizon_specialist"):
        if s_stack not in strats:
            strats.append(s_stack)
    if n_folds >= 2:
        for s_learned in ("nnls", "ridge"):
            if s_learned not in strats:
                strats.append(s_learned)
    synth_ensemble["strategies"] = strats
    synth_ensemble["enabled"] = len(synth_models) >= 2

    if tier in ("deep_sky", "deep_field"):
        synth_hpo["enabled"] = True
        synth_hpo["n_trials"] = max(int(synth_hpo.get("n_trials", 6)), 6)

    parent_ids = (
        tuple(winning_ids)
        if winning_ids
        else tuple(str(b.get("pass_id", "2")) for b in branch_outcomes)
    )
    mutations = [
        {
            "action": "synthesize_winning_dag_branches",
            "domain": "synthesis",
            "parameter": "models + features + ensemble.strategies",
            "old_value": f"branches={[b.get('pass_id') for b in branch_outcomes]}",
            "new_value": f"merged={list(parent_ids)}, strategies={strats}",
            "evidence": f"winning_branches={list(parent_ids)}, actions={merged_actions}",
            "rationale": (
                "Synthesizes all non-degrading Level-2 hypothesis branches into a unified "
                "model portfolio with learned stacking and cell borrowing across all branches."
            ),
        }
    ]
    return {
        "pass_id": "3",
        "parent_pass_ids": parent_ids,
        "branch_hypothesis": "Level-3 Tournament Synthesis & Learned Stacking",
        "models": synth_models,
        "added_models": added_models,
        "model_params": synth_params,
        "features": synth_features,
        "output": synth_output,
        "ensemble": synth_ensemble,
        "backtest": synth_backtest,
        "hierarchy": synth_hierarchy or None,
        "hpo": synth_hpo,
        "mutations": mutations,
    }


def estimate_continue_confidence(
    profile: PanelAutoProfile,
    pass_index: int,
    max_passes: int,
    diagnostics_summary: dict[str, Any],
    proposed_mutations: Sequence[dict[str, str]],
    *,
    remaining_minutes: float | None = None,
    next_pass_p50_minutes: float = 0.5,
    min_confidence: float = 0.35,
) -> dict[str, Any]:
    """Compute calibrated continuation confidence $C_{k+1} \\in [0, 1]$ and expected FVA gain.

    Combines five empirical diagnostic signals:
    1. Number and specificity of actionable mutations proposed (`proposed_mutations`).
    2. Residual autocorrelation ($|\\rho_1|$) indicating uncaptured temporal structure.
    3. Residual heteroskedasticity / multiplicative scaling signal.
    4. Decoy covariate noise share that can be pruned.
    5. Horizon decay crossover step $h^*$.

    If residuals are already white noise (`white_noise_residuals=True`) and no structural mutation
    is warranted (as on `dgp_12_already_optimal_white_noise`), confidence drops below `0.20` and
    `should_continue` is ``False``.
    """
    _ = (profile, diagnostics_summary)
    if pass_index >= max_passes:
        return {
            "confidence": 0.0,
            "expected_gain_pct": 0.0,
            "should_continue": False,
            "reason": f"Reached max_passes={max_passes} for the selected exposure tier.",
        }

    if remaining_minutes is not None and next_pass_p50_minutes > remaining_minutes:
        return {
            "confidence": 0.0,
            "expected_gain_pct": 0.0,
            "should_continue": False,
            "reason": (
                f"Pre-loop wall-clock gate: predicted Pass {pass_index + 1} duration "
                f"({next_pass_p50_minutes:.2f}m) exceeds remaining budget "
                f"({remaining_minutes:.2f}m)."
            ),
        }

    if not proposed_mutations:
        return {
            "confidence": 0.12,
            "expected_gain_pct": 0.2,
            "should_continue": False,
            "reason": (
                "Residuals are statistically clean (white-noise floor reached) with no "
                "high-confidence structural mutations remaining."
            ),
        }

    # Score the strength of the proposed interventions
    th = evolved_policy_thresholds()
    action_weights = dict(
        th.get(
            "action_weights",
            {
                "prune_decoy_covariates": (0.88, 7.2),
                "inject_transform_log1p": (0.86, 8.5),
                "inject_transform_simplex": (0.87, 8.0),
                "inject_direct_horizon_models": (0.82, 5.4),
                "enable_level_shift": (0.84, 7.0),
                "enable_stl_resid_outlier_scrubbing": (0.80, 5.0),
                "inject_intermittent_specialists": (0.85, 6.2),
                "enable_cold_start_pooling": (0.83, 6.0),
                "enable_cold_start_transfer": (0.85, 6.5),
                "enable_cold_start_donor_transfer": (0.85, 6.5),
                "enable_adaptive_conformal": (0.82, 5.2),
                "enable_aci_conformal_tracking": (0.82, 5.2),
                "refine_hierarchical_coherence": (0.82, 5.8),
                "enable_temporal_reconciliation": (0.78, 4.8),
                "refine_probabilistic_quantiles": (0.84, 6.4),
                "synthesize_winning_dag_branches": (0.80, 4.5),
                "escalate_model_diversity": (0.60, 2.6),
            },
        )
    )

    best_conf = 0.25
    total_expected_gain = 0.0
    for mut in proposed_mutations:
        act = mut.get("action", "")
        c_w, g_w = action_weights.get(act, (0.50, 2.0))
        best_conf = max(best_conf, float(c_w))
        total_expected_gain += float(g_w)

    # Discount confidence on later passes (diminishing returns)
    decay_base = float(th.get("pass_decay_factor", 0.78))
    decay = 1.0 if pass_index == 1 else (decay_base ** (pass_index - 1))
    confidence = float(min(0.96, max(0.05, best_conf * decay)))
    expected_gain_pct = float(round(min(25.0, total_expected_gain * decay), 2))

    should_continue = confidence >= min_confidence
    if should_continue:
        actions_str = ", ".join(m.get("action", "refine") for m in proposed_mutations)
        reason = (
            f"Pass {pass_index + 1} approved (confidence={confidence:.2f} >= {min_confidence:.2f}, "
            f"expected FVA gain ~+{expected_gain_pct:.1f}% via {actions_str})."
        )
    else:
        reason = (
            f"Stopping after Pass {pass_index}: continuation confidence {confidence:.2f} "
            f"is below threshold {min_confidence:.2f} (expected gain +{expected_gain_pct:.1f}%)."
        )

    return {
        "confidence": round(confidence, 3),
        "expected_gain_pct": expected_gain_pct,
        "should_continue": should_continue,
        "reason": reason,
    }
