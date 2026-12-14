"""Glass-Box RunConfig compilation from profiled panels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import pandas as pd

from ..config_io import load_config
from ..config_schema import RunConfig
from ..errors import ConfigError, get_logger
from ..models import base_model_name, get_model, list_models
from ..policy.constants import (
    LARGE_OR_HYPERSCALE_REGIMES,
    SCALE_REGIMES,
    classify_scale_regime,
    select_hierarchy_reconciliation_methods,
)
from ..policy.panel_profiler import PanelAutoProfile, inspect_panel_for_auto
from ..policy.tier_selection import select_default_baselines, select_tier_models_and_features
from ..profiling.duration import (
    DurationCalibration,
    calibrate_duration_from_registry,
    predict_run_duration,
)
from .blueprint_schema import (
    ConfigBlueprint,
)
from .blueprint_schema import deep_merge_dict as _deep_merge_dict
from .blueprint_schema import normalize_decision_metric as _normalize_decision_metric
from .blueprint_schema import normalize_tier as _normalize_tier

if TYPE_CHECKING:
    from ..settings import Settings

_log = get_logger(__name__)


def _cached_available_models(where: str) -> tuple[str, ...]:
    if where == "local":
        names = list_models(available_only=True)
        return tuple(n for n in names if get_model(n).runtime == "python")
    if where == "bigquery":
        return ("arima_plus", "timesfm")
    return tuple(list_models(available_only=False))


def _available_models_for_where(
    where: str,
    *,
    exclude_models: Sequence[str] | None = None,
) -> list[str]:
    """Return candidate base model names eligible for the requested `where` sandbox."""
    excl = {m.split("@", 1)[0] for m in (exclude_models or ())}
    return [m for m in _cached_available_models(where) if m not in excl]


def _build_compute_block_for_where(
    where: str,
    models: Sequence[str],
    *,
    n_series: int = 10,
    max_usd: float | None = None,
) -> dict[str, Any]:
    """Build the `compute` dictionary matching the user's `where` sandbox envelope and scale."""
    compute_cfg: dict[str, Any] = {}
    if where != "local":
        compute_cfg["reuse_prior_runs"] = True
    if max_usd is not None:
        compute_cfg["budget_usd"] = max(1.0, float(max_usd))

    s_regime = classify_scale_regime(n_series)
    default_workers = int(SCALE_REGIMES[s_regime]["default_cloud_workers"])
    families_present = {get_model(base_model_name(m)).family for m in models}
    families_block: dict[str, Any] = {}

    if (
        where in ("cloud_cpu", "cloud_all", "auto")
        and (families_present & {"statistical", "ml"})
        and s_regime in LARGE_OR_HYPERSCALE_REGIMES
    ):
        compute_cfg["persist_models"] = False
        compute_cfg["bucket_target_cells"] = 200

    if where == "cloud_cpu":
        for fam in ("statistical", "ml", "deep_learning"):
            if fam in families_present:
                fam_entry: dict[str, Any] = {
                    "runtime": "vertex" if fam == "deep_learning" else "spark",
                    "hardware": "cpu",
                }
                if fam_entry["runtime"] == "vertex" and default_workers > 1:
                    fam_entry["workers"] = default_workers
                families_block[fam] = fam_entry
    elif where in ("cloud_all", "auto") and "deep_learning" in families_present:
        compute_cfg["ray_regions"] = ["us-central1", "us-east4", "us-east1", "us-west1"]
        dl_entry: dict[str, Any] = {
            "runtime": "vertex",
            "hardware": "gpu",
            "gpu_type": "T4",
            "workers": max(2, default_workers),
        }
        families_block["deep_learning"] = dl_entry
    if families_block:
        compute_cfg["families"] = families_block
    return compute_cfg


def _extract_base_config_overrides(
    base_config: RunConfig | Mapping[str, Any] | str | Path | None,
) -> dict[str, Any]:
    """Extract explicitly set fields from ``base_config`` so user seeds override auto defaults."""
    if base_config is None:
        return {}
    if isinstance(base_config, (str, Path)):
        loaded = load_config(base_config)
        return loaded.model_dump(mode="json", exclude_unset=True)
    if isinstance(base_config, RunConfig):
        return base_config.model_dump(mode="json", exclude_unset=True)
    if isinstance(base_config, Mapping):
        return dict(base_config)
    raise ConfigError(f"Unsupported base_config type: {type(base_config).__name__}")


def build_config(
    data: pd.DataFrame | str | PanelAutoProfile,
    *,
    tier: str = "wide_field",
    where: str = "auto",
    goal: str = "accuracy",
    allowed_families: Sequence[str] | None = None,
    base_config: RunConfig | Mapping[str, Any] | str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    models: Sequence[str] | None = None,
    include_models: Sequence[str] | None = None,
    exclude_models: Sequence[str] | None = None,
    baselines: str | Sequence[str] | None = "auto",
    holidays: Sequence[str] | str | None = None,
    decision_metric: str | None = None,
    n_folds: int | None = None,
    hpo: bool | Mapping[str, Any] | None = None,
    ensemble: bool | Sequence[str] | Mapping[str, Any] | None = None,
    explainability: bool = True,
    calibration: DurationCalibration | str | bool | None = None,
    point_forecast_calibration: bool | str | None = None,
    duration_calibration: DurationCalibration | bool | None = None,
    max_minutes: float | None = None,
    max_wall_clock_minutes: float | None = None,
    max_usd: float | None = None,
    only_available_models: bool = True,
    future_df: pd.DataFrame | None = None,
    ts_id_col: str | None = None,
    date_col: str | None = None,
    target_col: str | None = None,
    freq: str | None = None,
    horizon: int | None = None,
    run_name: str | None = None,
    settings: Settings | None = None,
) -> ConfigBlueprint:
    """Compile a Glass-Box :class:`ConfigBlueprint` (`RunConfig` + Rationale Table + Duration).

    100% transparent compiler: inspects ``data`` (or accepts an already-computed
    :class:`PanelAutoProfile`), applies the evolved decision policy in :mod:`auto_policy`,
    layers any explicit user constraint pins (`base_config`, `overrides`, `models`,
    `include_models`, `exclude_models`, `baselines`, `holidays`, `decision_metric`, `n_folds`,
    `hpo`, `ensemble`, `explainability`), enforces ``max_minutes`` and ``max_usd`` budgets via
    :func:`predict_run_duration`, and returns a validated :class:`ConfigBlueprint`.
    """
    tier = _normalize_tier(tier)
    if max_minutes is None and max_wall_clock_minutes is not None:
        max_minutes = max_wall_clock_minutes
    if where not in ("auto", "local", "bigquery", "cloud_cpu", "cloud_all"):
        raise ConfigError(
            f"Unknown where='{where}'. Valid values: "
            "'auto', 'local', 'bigquery', 'cloud_cpu', 'cloud_all'"
        )
    if goal not in ("accuracy", "probabilistic", "service_level", "fast"):
        raise ConfigError(
            f"Unknown goal='{goal}'. Valid values: "
            "'accuracy', 'probabilistic', 'service_level', 'fast'"
        )

    base_seed = _extract_base_config_overrides(base_config)
    seed_data = (
        dict(base_seed.get("data", {})) if isinstance(base_seed.get("data"), Mapping) else {}
    )

    if isinstance(data, PanelAutoProfile):
        profile = data
        if horizon is not None and horizon != profile.horizon:
            profile = replace(profile, horizon=int(horizon))
    else:
        profile = inspect_panel_for_auto(
            data,
            future_df=future_df,
            ts_id_col=ts_id_col or seed_data.get("ts_id_col"),
            date_col=date_col or seed_data.get("date_col"),
            target_col=target_col or seed_data.get("target_col"),
            freq=freq or seed_data.get("freq"),
            horizon=horizon or seed_data.get("horizon"),
            settings=settings,
        )

    eff_where = (
        "local" if (where == "auto" and profile.source_table == "dataframe_panel") else where
    )
    avail_models = _available_models_for_where(
        "local" if only_available_models and eff_where == "local" else eff_where,
        exclude_models=exclude_models,
    )

    policy_out = select_tier_models_and_features(
        profile,
        tier=tier,
        where=eff_where,
        goal=goal,
        allowed_families=allowed_families,
        available_models=avail_models,
    )

    selected_models: list[str] = list(policy_out["models"])
    rationales: list[dict[str, str]] = list(policy_out["rationales"])
    protected_models: set[str] = {"naive_seasonal"}

    if allowed_families is not None:
        rationales.append(
            {
                "category": "user_constraint",
                "parameter": "allowed_families",
                "value": ", ".join(allowed_families),
                "evidence": "Explicit user pin [PINNED]",
                "rationale": "Restricts candidate model selection to user-approved families.",
            }
        )

    # Apply model pins / inclusions / exclusions
    if models is not None:
        selected_models = list(dict.fromkeys(str(m) for m in models))
        protected_models.update(selected_models)
        rationales.append(
            {
                "category": "user_constraint",
                "parameter": "models",
                "value": ", ".join(selected_models),
                "evidence": "Explicit user pin [PINNED]",
                "rationale": "Uses the exact model portfolio specified by the caller.",
            }
        )
    elif "models" in base_seed and isinstance(base_seed["models"], Sequence):
        selected_models = list(dict.fromkeys(str(m) for m in base_seed["models"]))
        protected_models.update(selected_models)
        rationales.append(
            {
                "category": "user_constraint",
                "parameter": "models",
                "value": ", ".join(selected_models),
                "evidence": "Seeded from base_config [PINNED]",
                "rationale": "Preserves the model list declared in base_config.",
            }
        )

    if exclude_models:
        excl_set = set(exclude_models)
        excl_bases = {m.split("@", 1)[0] for m in excl_set}
        selected_models = [
            m for m in selected_models if m not in excl_set and m.split("@", 1)[0] not in excl_bases
        ]
        rationales.append(
            {
                "category": "user_constraint",
                "parameter": "exclude_models",
                "value": ", ".join(exclude_models),
                "evidence": "Explicit user pin [PINNED]",
                "rationale": "Excludes user-disallowed models from Pass 1 and autofocus.",
            }
        )

    if include_models:
        for inc_m in include_models:
            if inc_m not in selected_models:
                selected_models.append(inc_m)
            protected_models.add(inc_m)
        rationales.append(
            {
                "category": "user_constraint",
                "parameter": "include_models",
                "value": ", ".join(include_models),
                "evidence": "Explicit user pin [PINNED]",
                "rationale": "Guarantees user-requested models are included and never trimmed.",
            }
        )

    # Resolve 4-anchor baseline ladder (or user-pinned baselines)
    baseline_entries = select_default_baselines(
        profile,
        where=eff_where,
        available_models=avail_models,
        selected_models=selected_models,
        user_baselines=baselines,
    )
    user_pinned_baselines = baselines is not None and baselines != "auto"
    for b_entry in baseline_entries:
        b_m = str(b_entry["model_type"])
        b_base = b_m.split("@", 1)[0]
        if user_pinned_baselines:
            if b_m not in selected_models and (b_base in avail_models or not only_available_models):
                selected_models.append(b_m)
            protected_models.add(b_m)
        elif b_entry["baseline_role"] in ("naive_anchor", "plain_univariate_stat"):
            protected_models.add(b_m)

    if baseline_entries:
        b_summary = ", ".join(f"{b['model_type']} ({b['baseline_role']})" for b in baseline_entries)
        rationales.append(
            {
                "category": "user_constraint" if user_pinned_baselines else "baseline_ladder",
                "parameter": "baselines",
                "value": b_summary,
                "evidence": (
                    f"baselines={baselines} [PINNED]"
                    if user_pinned_baselines
                    else (
                        "4-anchor baseline ladder (naive, plain univariate, "
                        "foundation, covariate ablation)"
                    )
                ),
                "rationale": (
                    "Guarantees protected baseline anchors across passes so every model and "
                    "mutation is scored on Forecast Value Added (FVA) over baseline."
                ),
            }
        )

    # Explainability guarantee: if explainability=True and ML family is allowed, ensure at least
    # one attribution-capable model is in the portfolio
    if (
        explainability
        and models is None
        and (allowed_families is None or "ml" in allowed_families)
        and eff_where != "bigquery"
    ):
        has_explainable = any(
            get_model(base_model_name(m)).supports_explainability for m in selected_models
        )
        if not has_explainable:
            for exp_cand in ("lightgbm", "regression_lags", "xgboost"):
                if exp_cand in avail_models:
                    selected_models.append(exp_cand)
                    rationales.append(
                        {
                            "category": "explainability",
                            "parameter": exp_cand,
                            "value": "include (explainability=True)",
                            "evidence": "supports_explainability=True",
                            "rationale": (
                                "Ensures Tier 1 global feature attributions and Tier 2 per-step "
                                "explanations are populated."
                            ),
                        }
                    )
                    break

    if not selected_models:
        selected_models = ["naive_seasonal", "theta"]

    hol_list: list[str] = list(policy_out.get("holidays", []))
    if holidays is not None:
        hol_list = [holidays] if isinstance(holidays, str) else [str(h) for h in holidays]
        rationales.append(
            {
                "category": "user_constraint",
                "parameter": "features.holidays",
                "value": ", ".join(hol_list),
                "evidence": "Explicit user pin [PINNED]",
                "rationale": "Enables country holiday calendar indicator features.",
            }
        )

    features_cfg: dict[str, Any] = {
        "future_covariates": list(profile.future_covariates),
        "past_covariates": list(profile.past_covariates),
        "static_covariates": list(profile.static_covariates),
        "transform": policy_out["target_transform"],
        "outlier_policy": policy_out["outlier_policy"],
        "level_shift": bool(policy_out["level_shift"]),
        "regime_routing": bool(policy_out["regime_routing"]),
        "fourier": bool(policy_out.get("fourier", False)),
        "trading_days": bool(policy_out.get("trading_days", False)),
        "holidays": hol_list,
        "include_univariate_baselines": (
            False if models is not None else bool(policy_out["include_univariate_baselines"])
        ),
        "ablation_modes": [] if models is not None else list(policy_out["ablation_modes"]),
    }
    if policy_out.get("simplex_sum") is not None:
        features_cfg["simplex_sum"] = float(policy_out["simplex_sum"])
    if policy_out.get("censored_col"):
        features_cfg["censored_col"] = policy_out["censored_col"]
    if policy_out.get("monotonic_constraints"):
        features_cfg["monotonic_constraints"] = dict(policy_out["monotonic_constraints"])
    if hol_list and str(profile.freq).strip().upper() in ("D", "B", "H", "1H", "BH"):
        features_cfg["holiday_window"] = {
            "enabled": True,
            "pre_holiday_days": 7,
            "post_holiday_days": 3,
            "kernel": "linear",
        }
        rationales.append(
            {
                "category": "features",
                "parameter": "features.holiday_window",
                "value": "pre=7d, post=3d, kernel='linear'",
                "evidence": f"holidays={hol_list}, freq='{profile.freq}'",
                "rationale": (
                    "Expands point-day holiday indicators into asymmetric pre-holiday stock-up "
                    "ramps and post-holiday dip windows."
                ),
            }
        )

    if profile.future_covariates:
        rationales.append(
            {
                "category": "features",
                "parameter": "features.future_covariates",
                "value": ", ".join(profile.future_covariates),
                "evidence": f"{len(profile.future_covariates)} known future driver(s) detected",
                "rationale": "Registers known future drivers for elastic and global models.",
            }
        )
    if profile.static_covariates:
        rationales.append(
            {
                "category": "features",
                "parameter": "features.static_covariates",
                "value": ", ".join(profile.static_covariates),
                "evidence": f"{len(profile.static_covariates)} time-invariant series attribute(s)",
                "rationale": "Enables cross-series conditioning on static metadata.",
            }
        )

    hierarchy_cfg: dict[str, Any] = {"enabled": False}
    has_bq_native_model = any(
        get_model(base_model_name(m)).runtime == "bigquery" for m in selected_models
    )
    if profile.hierarchy_id_cols and eff_where != "bigquery" and not has_bq_native_model:
        rec_methods = list(select_hierarchy_reconciliation_methods(profile, tier=tier))
        h_cols = list(profile.hierarchy_id_cols)
        h_levels = [h_cols[: i + 1] for i in range(len(h_cols))]
        hierarchy_cfg = {
            "enabled": True,
            "levels": h_levels,
            "reconciliation_methods": rec_methods,
        }
        rationales.append(
            {
                "category": "hierarchy",
                "parameter": "hierarchy.reconciliation_methods",
                "value": ", ".join(rec_methods),
                "evidence": (
                    f"hierarchy_id_cols={list(profile.hierarchy_id_cols)}, "
                    f"n_nodes={profile.hierarchy_node_count or profile.n_series}"
                ),
                "rationale": (
                    "Enforces additive cross-level coherence and scale-aware non-negative leaf "
                    f"reconciliation ({', '.join(rec_methods)})."
                ),
            }
        )

    output_cfg: dict[str, Any] = {
        "point_forecast": "auto" if goal in ("service_level", "probabilistic") else "raw",
        "quantiles": list(policy_out["quantiles"]),
        "integer_rounding": policy_out["integer_rounding"],
    }
    if policy_out.get("floor") is not None:
        output_cfg["floor"] = policy_out["floor"]
    if policy_out.get("target_quantile") is not None:
        output_cfg["target_quantile"] = policy_out["target_quantile"]
    if policy_out.get("underage_cost") is not None:
        output_cfg["underage_cost"] = policy_out["underage_cost"]
    if policy_out.get("overage_cost") is not None:
        output_cfg["overage_cost"] = policy_out["overage_cost"]

    eff_pf_cal = (
        point_forecast_calibration if point_forecast_calibration is not None else calibration
    )
    if isinstance(eff_pf_cal, bool):
        output_cfg["point_forecast"] = "auto" if eff_pf_cal else "raw"
        rationales.append(
            {
                "category": "user_constraint",
                "parameter": "output.point_forecast",
                "value": output_cfg["point_forecast"],
                "evidence": f"calibration={eff_pf_cal} [PINNED]",
                "rationale": "Applies user-pinned OOF point-forecast calibration policy.",
            }
        )
    elif isinstance(eff_pf_cal, str) and eff_pf_cal in ("raw", "median", "mean", "auto"):
        output_cfg["point_forecast"] = eff_pf_cal
        rationales.append(
            {
                "category": "user_constraint",
                "parameter": "output.point_forecast",
                "value": eff_pf_cal,
                "evidence": f"calibration='{eff_pf_cal}' [PINNED]",
                "rationale": "Applies user-pinned OOF point-forecast calibration policy.",
            }
        )

    eff_n_folds = int(n_folds) if n_folds is not None else int(policy_out["n_folds"])
    if n_folds is not None:
        rationales.append(
            {
                "category": "user_constraint",
                "parameter": "backtest.n_folds",
                "value": str(eff_n_folds),
                "evidence": "Explicit user pin [PINNED]",
                "rationale": (
                    f"Pins rolling-origin backtest cross-validation to {eff_n_folds} fold(s)."
                ),
            }
        )

    eff_decision_metric = (
        _normalize_decision_metric(decision_metric)
        if decision_metric is not None
        else str(policy_out["decision_metric"])
    )
    if decision_metric is not None:
        rationales.append(
            {
                "category": "user_constraint",
                "parameter": "backtest.decision_metric",
                "value": eff_decision_metric,
                "evidence": "Explicit user pin [PINNED]",
                "rationale": (
                    f"Pins model ranking and ensemble optimization to '{eff_decision_metric}'."
                ),
            }
        )

    eff_min_obs = (
        int(profile.min_n_obs * 0.55) if policy_out.get("trim_leading_zeros") else profile.min_n_obs
    )
    min_train_obs = max(14, min(180, max(14, eff_min_obs - profile.horizon * eff_n_folds - 2)))
    backtest_cfg: dict[str, Any] = {
        "enabled": eff_n_folds >= 1,
        "n_folds": max(1, eff_n_folds),
        "horizon": profile.horizon,
        "step": profile.horizon,
        "min_train": min_train_obs,
        "decision_metric": eff_decision_metric,
    }
    if profile.min_n_obs < profile.horizon * (eff_n_folds + 1) + 5:
        backtest_cfg["short_series"] = "adapt"

    ensemble_strats = list(policy_out["ensemble_strategies"])
    sel_rule = policy_out.get("selection_rule")
    if sel_rule in ("champion", "horizon_specialist") and sel_rule not in ensemble_strats:
        ensemble_strats.append(sel_rule)
    ensemble_cfg: dict[str, Any] = {
        "enabled": len(selected_models) >= 2,
        "strategies": ensemble_strats,
        "parsimony_margin": float(policy_out.get("parsimony_margin", 0.005)),
    }
    if policy_out.get("ensemble_top_k") is not None:
        ensemble_cfg["top_k"] = int(policy_out["ensemble_top_k"])
    if ensemble is not None:
        if isinstance(ensemble, bool):
            ensemble_cfg["enabled"] = ensemble and len(selected_models) >= 2
        elif isinstance(ensemble, Sequence) and not isinstance(ensemble, str):
            ensemble_cfg["enabled"] = len(ensemble) > 0 and len(selected_models) >= 2
            ensemble_cfg["strategies"] = [str(s) for s in ensemble]
        elif isinstance(ensemble, Mapping):
            ensemble_cfg = _deep_merge_dict(ensemble_cfg, ensemble)
        rationales.append(
            {
                "category": "user_constraint",
                "parameter": "ensemble",
                "value": str(ensemble_cfg),
                "evidence": "Explicit user pin [PINNED]",
                "rationale": "Applies user-pinned ensemble strategy configuration.",
            }
        )

    hpo_cfg: dict[str, Any] = {
        "enabled": bool(policy_out["hpo_enabled"]),
        "n_trials": int(policy_out["hpo_trials"]) if policy_out["hpo_enabled"] else 10,
        "granularity": str(policy_out.get("hpo_granularity", "fleetwide")),
    }
    if hpo is not None:
        if isinstance(hpo, bool):
            hpo_cfg["enabled"] = hpo
            if hpo and int(hpo_cfg.get("n_trials", 0)) < 5:
                hpo_cfg["n_trials"] = 8
        elif isinstance(hpo, Mapping):
            hpo_cfg = _deep_merge_dict(hpo_cfg, hpo)
        rationales.append(
            {
                "category": "user_constraint",
                "parameter": "hpo",
                "value": f"enabled={hpo_cfg['enabled']}, n_trials={hpo_cfg.get('n_trials')}",
                "evidence": "Explicit user pin [PINNED]",
                "rationale": "Applies user-pinned Optuna hyperparameter optimization setting.",
            }
        )

    slug_tier = tier.replace("_", "-")
    data_cfg: dict[str, Any] = {
        "source_table": profile.source_table,
        "ts_id_col": profile.ts_id_col,
        "date_col": profile.date_col,
        "target_col": profile.target_col,
        "freq": profile.freq,
        "horizon": profile.horizon,
        "trim_leading_zeros": bool(policy_out.get("trim_leading_zeros", False)),
        "grid_policy": str(policy_out.get("grid_policy", "strict")),
    }
    raw_cfg: dict[str, Any] = {
        "run_name": run_name or base_seed.get("run_name") or f"auto-{slug_tier}",
        "data": data_cfg,
        "models": selected_models,
        "model_params": dict(policy_out.get("model_params", {})),
        "features": features_cfg,
        "backtest": backtest_cfg,
        "output": output_cfg,
        "hpo": hpo_cfg,
        "ensemble": ensemble_cfg,
        "hierarchy": hierarchy_cfg,
        "compute": _build_compute_block_for_where(
            eff_where,
            selected_models,
            n_series=profile.n_series,
            max_usd=max_usd,
        ),
    }

    # Merge any remaining sub-blocks from base_config (unless overridden by explicit pins)
    for block_key in (
        "features",
        "backtest",
        "output",
        "hpo",
        "ensemble",
        "hierarchy",
        "compute",
        "model_params",
    ):
        if block_key in base_seed and isinstance(base_seed[block_key], Mapping):
            # Explicit keyword arguments take precedence over base_seed
            if block_key == "hpo" and hpo is not None:
                continue
            if block_key == "ensemble" and ensemble is not None:
                continue
            merged_blk = _deep_merge_dict(dict(raw_cfg.get(block_key, {})), base_seed[block_key])
            if block_key == "backtest":
                if decision_metric is not None:
                    merged_blk["decision_metric"] = eff_decision_metric
                if n_folds is not None:
                    merged_blk["n_folds"] = max(1, eff_n_folds)
            raw_cfg[block_key] = merged_blk

    # Apply explicit dictionary overrides last (highest priority)
    if overrides:
        raw_cfg = _deep_merge_dict(raw_cfg, overrides)
        selected_models = list(raw_cfg.get("models", selected_models))
        for ov_k, ov_v in overrides.items():
            rationales.append(
                {
                    "category": "user_constraint",
                    "parameter": f"overrides.{ov_k}",
                    "value": str(ov_v),
                    "evidence": "Explicit user override [PINNED]",
                    "rationale": f"Applied explicit dictionary override on '{ov_k}'.",
                }
            )

    # Filter out covariates that don't exist in the current panel when base_config is supplied
    if not any(k in (overrides or {}) for k in ("features",)) and "features" in base_seed:
        valid_covs = (
            set(profile.future_covariates)
            | set(profile.past_covariates)
            | set(profile.static_covariates)
        )
        for cov_field in ("future_covariates", "past_covariates", "static_covariates", "exog"):
            if cov_field in raw_cfg["features"]:
                raw_cfg["features"][cov_field] = [
                    c for c in raw_cfg["features"][cov_field] if c in valid_covs
                ]

    # Resolve optional live duration calibration
    eff_calibration: DurationCalibration | None = None
    dur_cal_req = (
        duration_calibration
        if duration_calibration is not None
        else (
            calibration
            if isinstance(calibration, DurationCalibration)
            else bool(calibration is True and eff_where != "local")
        )
    )
    if isinstance(dur_cal_req, DurationCalibration):
        eff_calibration = dur_cal_req
    elif dur_cal_req is True:
        try:
            eff_calibration = calibrate_duration_from_registry(settings=settings)
        except Exception as exc:  # noqa: BLE001 - best-effort duration calibration
            _log.debug("Duration calibration from registry unavailable: %r", exc)

    cfg = RunConfig.model_validate(raw_cfg)
    dur = predict_run_duration(
        cfg,
        n_series=profile.n_series,
        median_n_obs=float(profile.median_n_obs),
        where="local" if eff_where == "local" else None,
        calibration=eff_calibration,
    )

    # Budget clamping: if max_minutes or max_usd is exceeded, trim heaviest non-protected models
    while len(selected_models) > 2 and (
        (max_minutes is not None and dur.total_p50_minutes > max_minutes)
        or (max_usd is not None and dur.estimated_usd > max_usd)
    ):
        trim_idx = next(
            (
                i
                for i in range(len(selected_models) - 1, -1, -1)
                if selected_models[i] not in protected_models
            ),
            None,
        )
        if trim_idx is None:
            break
        dropped = selected_models.pop(trim_idx)
        raw_cfg["models"] = list(selected_models)
        if hpo is None:
            raw_cfg["hpo"] = {"enabled": False, "n_trials": 5, "granularity": "fleetwide"}
        cfg = RunConfig.model_validate(raw_cfg)
        dur = predict_run_duration(
            cfg,
            n_series=profile.n_series,
            median_n_obs=float(profile.median_n_obs),
            where="local" if eff_where == "local" else None,
            calibration=eff_calibration,
        )
        rationales.append(
            {
                "category": "budget_guardrail",
                "parameter": dropped,
                "value": "trimmed",
                "evidence": f"max_minutes={max_minutes}, max_usd={max_usd}",
                "rationale": (
                    f"Trimmed '{dropped}' (and disabled HPO) so predicted duration "
                    f"({dur.total_p50_minutes:.2f}m, ${dur.estimated_usd:.2f}) stays within budget."
                ),
            }
        )

    rationale_df = pd.DataFrame(
        rationales,
        columns=["category", "parameter", "value", "evidence", "rationale"],
    )
    user_pins: dict[str, Any] = {
        pin_k: pin_v
        for pin_k, pin_v in (
            ("allowed_families", allowed_families),
            ("base_config", base_config),
            ("overrides", overrides),
            ("models", models),
            ("include_models", include_models),
            ("exclude_models", exclude_models),
            ("holidays", holidays),
            ("decision_metric", decision_metric),
            ("n_folds", n_folds),
            ("hpo", hpo),
            ("ensemble", ensemble),
            ("calibration", calibration),
            ("point_forecast_calibration", point_forecast_calibration),
            ("duration_calibration", duration_calibration),
            ("max_minutes", max_minutes),
            ("max_usd", max_usd),
            ("future_df", future_df),
            ("run_name", run_name),
            ("settings", settings),
        )
        if pin_v is not None
    }
    if baselines != "auto":
        user_pins["baselines"] = baselines
    if explainability is False:
        user_pins["explainability"] = False
    if only_available_models is False:
        user_pins["only_available_models"] = False
    return ConfigBlueprint(
        config=cfg,
        profile=profile,
        tier=tier,
        where=eff_where,
        goal=goal,
        rationale_df=rationale_df,
        duration_estimate=dur,
        cost_estimate_usd=dur.estimated_usd,
        baselines=tuple(baseline_entries),
        _user_pins=MappingProxyType(user_pins),
        _compiler=build_config,
    )


normalize_tier = _normalize_tier
normalize_decision_metric = _normalize_decision_metric
available_models_for_where = _available_models_for_where
deep_merge_dict = _deep_merge_dict
