"""Model variant tag parsing, capability narrowing, and ablation expansion (Layer 2).

Sits strictly below ``config_schema`` so ``RunConfig._normalize()`` can validate
``arima_plus@xreg`` and expand ``ablation_modes`` without creating any runtime
or static import cycle with ``config_schema``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ..config_literals import (
    VALID_ABLATION_MODES,
    VALID_COVARIATE_MODES,
    VARIANT_FEATURE_META_KEYS,
    CovProfile,
)
from ..errors import ConfigError
from ..holiday_window import coerce_holiday_window_config
from ..monotonicity import resolve_monotonic_constraints, validate_monotonic_constraints_map

if TYPE_CHECKING:
    from ..models.base_model import BaseModel


def compute_cov_profile(
    features: Any,
    *,
    model_cls: type[Any] | None = None,
) -> CovProfile:
    """Compute the realized covariate profile after narrowing to ``model_cls`` capabilities."""
    has_future = bool(features.exog or features.future_covariates) and (
        model_cls is None or bool(model_cls.supports_future_covariates)
    )
    has_past = bool(features.past_covariates) and (
        model_cls is None or bool(model_cls.supports_past_covariates)
    )
    has_static = bool(features.static_covariates) and (
        model_cls is None or bool(model_cls.supports_static_covariates)
    )
    if has_future and has_past and has_static:
        return "cov_all"
    if has_future and has_past:
        return "cov_dynamic"
    if has_future and has_static:
        return "cov_future_static"
    if has_past and has_static:
        return "cov_past_static"
    if has_future:
        return "cov_future_only"
    if has_past:
        return "cov_past_only"
    if has_static:
        return "cov_static_only"
    return "cov_none"


def clean_model_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``params`` with per-variant feature-override meta-keys stripped (pure)."""
    return {k: v for k, v in params.items() if k not in VARIANT_FEATURE_META_KEYS}


def _parse_mode_token(mode: str) -> tuple[str | None, str | None]:
    """Parse a canonical ablation or tag token into ``(training_mode, covariate_mode)``."""
    token = mode.strip()
    if token in ("similarity_global", "local", "global", "hybrid"):
        return token, None
    if token in VALID_COVARIATE_MODES:
        return None, token
    for prefix in ("similarity_global_", "local_", "global_", "hybrid_"):
        if token.startswith(prefix):
            rest = token[len(prefix) :]
            if rest in VALID_COVARIATE_MODES:
                return prefix[:-1], rest
    return None, None


@dataclass(frozen=True)
class ModelVariantSpec:
    """Resolved execution contract and orthogonal taxonomy for one ``models`` entry."""

    model_name: str
    base_model: str
    variant_tag: str | None
    scope_capability: Literal["local_only", "multi_scope", "global_only"]
    training_mode: Literal["local", "global", "hybrid", "similarity_global"]
    cov_profile: CovProfile
    is_univariate: bool
    covariates_used: tuple[str, ...]
    effective_cfg: Any
    clean_params: dict[str, Any]
    model_cls: type[BaseModel]
    intended_features: Any = None


def _narrow_unsupported_features(
    cfg: Any,
    model_cls: type[Any],
    *,
    allow_unsupported: bool = False,
) -> Any:
    """Narrow ``cfg.features`` to tiers supported by ``model_cls`` or raise when configured."""
    f = cfg.features
    unsupported = model_cls.unsupported_covariate_tiers(f)
    if not unsupported:
        return cfg
    if f.on_unsupported_covariates == "error" and not allow_unsupported:
        raise ConfigError(
            f"features.on_unsupported_covariates='error': model '{model_cls.name}' does not "
            f"support configured covariate tier(s) {list(unsupported)} (supports_future_covariates="
            f"{model_cls.supports_future_covariates}, "
            f"supports_past_covariates={model_cls.supports_past_covariates}, "
            f"supports_static_covariates={model_cls.supports_static_covariates}). "
            f"Remove '{model_cls.name}' or the unsupported covariate tier(s), or set "
            f"features.on_unsupported_covariates='fallback' to let '{model_cls.name}' fall back "
            f"to the tiers it supports."
        )
    new_exog = list(f.exog) if model_cls.supports_future_covariates else []
    new_future = list(f.future_covariates) if model_cls.supports_future_covariates else []
    new_past = list(f.past_covariates) if model_cls.supports_past_covariates else []
    new_static = list(f.static_covariates) if model_cls.supports_static_covariates else []
    kept_dynamic = set(new_exog) | set(new_future) | set(new_past)
    new_lags = {k: list(v) for k, v in f.exog_lags.items() if k in kept_dynamic}
    new_degree_days = {k: float(v) for k, v in f.degree_day_cols.items() if k in kept_dynamic}
    kept_mono_cols = (
        kept_dynamic | {f"hdd_{k}" for k in new_degree_days} | {f"cdd_{k}" for k in new_degree_days}
    )
    new_mono = {k: v for k, v in f.monotonic_constraints.items() if k in kept_mono_cols}
    new_features = f.model_copy(
        update={
            "exog": new_exog,
            "future_covariates": new_future,
            "past_covariates": new_past,
            "static_covariates": new_static,
            "exog_lags": new_lags,
            "degree_day_cols": new_degree_days,
            "monotonic_constraints": new_mono,
        }
    )
    return cfg.model_copy(update={"features": new_features})


def resolve_model_variant(
    cfg: Any,
    model_name: str,
    *,
    model_cls: type[Any] | None = None,
    allow_unsupported: bool = False,
) -> ModelVariantSpec:
    """Resolve a ``<base_model>`` or ``<base_model>@<tag>`` entry into its `ModelVariantSpec`."""
    raw_base, sep, tag = model_name.partition("@")
    raw_base = raw_base.strip()
    variant_tag = tag.strip() if sep else None
    if sep and (not raw_base or not variant_tag):
        raise ConfigError(f"malformed model variant '{model_name}'; expected '<base_model>@<tag>'")

    from ..models import base_model_name, get_model

    base = base_model_name(raw_base)
    if model_cls is None:
        model_cls = get_model(base)

    variant_explicit: dict[str, Any] = {}
    if model_name != base:
        if raw_base != base and f"{base}@{variant_tag}" in cfg.model_params:
            variant_explicit.update(cfg.model_params[f"{base}@{variant_tag}"])
        if model_name in cfg.model_params:
            variant_explicit.update(cfg.model_params[model_name])
    raw_params: dict[str, Any] = dict(cfg.model_params.get(base, {}))
    if raw_base != base and raw_base in cfg.model_params:
        raw_params.update(cfg.model_params[raw_base])
    if variant_explicit:
        raw_params.update(variant_explicit)

    f = cfg.features
    has_monotone_tag = False
    if variant_tag is not None:
        norm_tag_tokens = [t for t in variant_tag.replace("+", "_").split("_") if t]
        has_monotone_tag = any(t in ("monotone", "monotonic") for t in norm_tag_tokens)

        declared = set(f.all_covariates)
        inferred_scope, inferred_cov = _parse_mode_token(variant_tag)
        if inferred_scope is not None and "training_mode" not in variant_explicit:
            if inferred_scope == "similarity_global":
                if "global" in model_cls.supported_training_modes():
                    raw_params["training_mode"] = "similarity_global"
                elif "similarity_cluster_feature" not in variant_explicit:
                    raw_params["similarity_cluster_feature"] = True
            else:
                raw_params["training_mode"] = inferred_scope
        if inferred_cov is not None and "covariate_mode" not in variant_explicit:
            raw_params["covariate_mode"] = inferred_cov

        # Handle single-column drop/keep tags first so column names with underscores stay intact
        matched_col_slice = False
        if inferred_cov is None and not any(
            k in variant_explicit
            for k in ("exog", "future_covariates", "past_covariates", "static_covariates")
        ):
            if variant_tag.startswith("cov_drop_"):
                drop_col = variant_tag[len("cov_drop_") :]
                if drop_col in declared:
                    matched_col_slice = True
                    raw_params["covariate_mode"] = None
                    raw_params["exog"] = [c for c in f.exog if c != drop_col]
                    raw_params["future_covariates"] = [
                        c for c in f.future_covariates if c != drop_col
                    ]
                    raw_params["past_covariates"] = [c for c in f.past_covariates if c != drop_col]
                    raw_params["static_covariates"] = [
                        c for c in f.static_covariates if c != drop_col
                    ]
            elif variant_tag.startswith("cov_") and variant_tag not in VALID_COVARIATE_MODES:
                keep_col = variant_tag[len("cov_") :]
                if keep_col in declared:
                    matched_col_slice = True
                    raw_params["covariate_mode"] = None
                    raw_params["exog"] = [c for c in f.exog if c == keep_col]
                    raw_params["future_covariates"] = [
                        c for c in f.future_covariates if c == keep_col
                    ]
                    raw_params["past_covariates"] = [c for c in f.past_covariates if c == keep_col]
                    raw_params["static_covariates"] = [
                        c for c in f.static_covariates if c == keep_col
                    ]

        if not matched_col_slice:
            # Composable token parser: supports both single tags (@v2.5, @transform_log1p, @direct,
            # @monotone, @similarity_global, @similarity_cold_start) and compound tags.
            rem_tag = variant_tag.replace("+", "_")
            for multi_cov in sorted(VALID_COVARIATE_MODES, key=len, reverse=True):
                if "_" in multi_cov and multi_cov in rem_tag:
                    if "covariate_mode" not in variant_explicit:
                        raw_params["covariate_mode"] = multi_cov
                    rem_tag = rem_tag.replace(multi_cov, "")
            for multi_tr, tr_norm in (
                ("transform_log1p", "log1p"),
                ("transform_boxcox", "boxcox"),
                ("transform_clr", "clr"),
                ("transform_ilr", "ilr"),
                ("transform_none", "none"),
            ):
                if multi_tr in rem_tag:
                    if "transform" not in variant_explicit:
                        raw_params["transform"] = tr_norm
                    rem_tag = rem_tag.replace(multi_tr, "")
            for cs_m in (
                "analog_transfer",
                "bass_diffusion",
                "weibull_lifecycle",
                "arps_decline",
            ):
                if cs_m in rem_tag:
                    if "cold_start_transfer" not in variant_explicit:
                        raw_params["cold_start_transfer"] = True
                    if "cold_start_method" not in variant_explicit:
                        raw_params["cold_start_method"] = cs_m
                    rem_tag = rem_tag.replace(cs_m, "")
            if "cold_start_arps" in rem_tag:
                if "cold_start_transfer" not in variant_explicit:
                    raw_params["cold_start_transfer"] = True
                if "cold_start_method" not in variant_explicit:
                    raw_params["cold_start_method"] = "arps_decline"
                rem_tag = rem_tag.replace("cold_start_arps", "")
            if "similarity_cold_start" in rem_tag:
                if "cold_start_transfer" not in variant_explicit:
                    raw_params["cold_start_transfer"] = True
                if "cold_start_matching" not in variant_explicit:
                    raw_params["cold_start_matching"] = "similarity"
                rem_tag = rem_tag.replace("similarity_cold_start", "")
            if "cold_start" in rem_tag:
                if "cold_start_transfer" not in variant_explicit:
                    raw_params["cold_start_transfer"] = True
                rem_tag = rem_tag.replace("cold_start", "")
            if "similarity_global" in rem_tag:
                if "global" in model_cls.supported_training_modes():
                    if "training_mode" not in variant_explicit:
                        raw_params["training_mode"] = "similarity_global"
                elif "similarity_cluster_feature" not in variant_explicit:
                    raw_params["similarity_cluster_feature"] = True
                rem_tag = rem_tag.replace("similarity_global", "")
            for aci_tok in ("aci_normalized", "aci_norm"):
                if aci_tok in rem_tag:
                    if "calibration_method" not in variant_explicit:
                        raw_params["calibration_method"] = "aci_normalized"
                    rem_tag = rem_tag.replace(aci_tok, "")

            supported_for_tag = model_cls.supported_training_modes()
            for tok in (t for t in rem_tag.split("_") if t):
                if tok in ("local", "global", "hybrid") and "training_mode" not in variant_explicit:
                    if not has_monotone_tag or tok in supported_for_tag:
                        raw_params["training_mode"] = tok
                elif tok in VALID_COVARIATE_MODES and "covariate_mode" not in variant_explicit:
                    raw_params["covariate_mode"] = tok
                elif (
                    base == "chronos_bolt"
                    and tok in ("tiny", "mini", "small", "base")
                    and "size" not in variant_explicit
                ):
                    raw_params["size"] = tok
                elif (
                    base in ("timesfm_torch", "timesfm")
                    and tok in ("v2.0", "2.0", "v2.5", "2.5", "v3.0", "3.0")
                    and "version" not in variant_explicit
                ):
                    raw_params["version"] = tok.lstrip("v")
                elif (
                    tok in ("log1p", "boxcox", "clr", "ilr", "linear")
                    and "transform" not in variant_explicit
                ):
                    raw_params["transform"] = "none" if tok == "linear" else tok
                elif tok in ("direct", "recursive") and "strategy" not in variant_explicit:
                    raw_params["strategy"] = tok
                elif tok in ("sba", "tsb", "classic") and "variant" not in variant_explicit:
                    raw_params["variant"] = tok
                elif tok == "aci" and "calibration_method" not in variant_explicit:
                    raw_params["calibration_method"] = "aci"

    # If the run includes a `@monotone` sibling for this base model, an untagged base model
    # serves as the unconstrained baseline unless `monotonic_constraints` was explicitly passed
    # in `model_params[base]`.
    has_monotone_sibling = any(
        base_model_name(m) == base
        and "@" in m
        and any(
            t in ("monotone", "monotonic") for t in m.partition("@")[2].replace("+", "_").split("_")
        )
        for m in cfg.models
    )
    if (
        not has_monotone_tag
        and has_monotone_sibling
        and f.monotonic_constraints
        and "monotonic_constraints" not in raw_params
    ):
        raw_params["monotonic_constraints"] = {}
    elif has_monotone_tag:
        explicit_param_mono = raw_params.get("monotonic_constraints")
        cand_mono_cols = [
            *f.dynamic_covariates,
            *(f"hdd_{c}" for c in f.degree_day_cols),
            *(f"cdd_{c}" for c in f.degree_day_cols),
        ]
        resolved_mono = resolve_monotonic_constraints(
            f.monotonic_constraints,
            explicit_param_mono if isinstance(explicit_param_mono, Mapping) else None,
            candidate_columns=cand_mono_cols,
            infer_if_empty=True,
        )
        raw_params["monotonic_constraints"] = resolved_mono
        if not resolved_mono:
            raw_params.setdefault("monotone", True)

    scope_cap = model_cls.scope_capability()
    default_tm = "global" if scope_cap == "global_only" else "local"
    raw_tm = raw_params.get("training_mode")
    tm_str = str(raw_tm) if raw_tm is not None else default_tm
    supported_tms = model_cls.supported_training_modes()
    req_tm_check = "global" if tm_str == "similarity_global" else tm_str
    if req_tm_check not in supported_tms:
        raise ConfigError(
            f"model_params.{model_name}.training_mode={tm_str!r} is not supported by "
            f"'{model_name}' (supported modes: {list(supported_tms)})."
        )
    training_mode: Literal["local", "global", "hybrid", "similarity_global"] = (
        "similarity_global"
        if tm_str == "similarity_global"
        else ("global" if tm_str == "global" else ("hybrid" if tm_str == "hybrid" else "local"))
    )

    has_feature_overrides = any(k in raw_params for k in VARIANT_FEATURE_META_KEYS)
    if not has_feature_overrides:
        cand_features = f
        eff_cfg = _narrow_unsupported_features(cfg, model_cls, allow_unsupported=allow_unsupported)
    else:
        new_exog = list(f.exog)
        new_future = list(f.future_covariates)
        new_past = list(f.past_covariates)
        new_static = list(f.static_covariates)
        new_lags = {k: list(v) for k, v in f.exog_lags.items()}
        new_holidays = list(f.holidays)
        new_fourier = f.fourier
        new_level_shift = f.level_shift
        new_trading_days = f.trading_days
        new_transform = f.transform
        new_simplex_sum = f.simplex_sum
        new_mono_constraints: dict[str, Any] = dict(f.monotonic_constraints)
        new_holiday_window = f.holiday_window
        new_sim_cluster_feature = f.similarity_cluster_feature

        if "transform" in raw_params and raw_params["transform"] is not None:
            tr_val = str(raw_params["transform"])
            if tr_val not in ("none", "log1p", "boxcox", "clr", "ilr"):
                raise ConfigError(
                    f"model_params.{model_name}.transform={tr_val!r} is invalid; "
                    "must be 'none', 'log1p', 'boxcox', 'clr', or 'ilr'"
                )
            new_transform = tr_val

        if "simplex_sum" in raw_params:
            raw_ss = raw_params["simplex_sum"]
            if raw_ss is None:
                new_simplex_sum = None
            else:
                ss_val = float(raw_ss)
                if not np.isfinite(ss_val) or ss_val <= 0.0:
                    raise ConfigError(
                        f"model_params.{model_name}.simplex_sum={raw_ss!r} must be > 0"
                    )
                new_simplex_sum = ss_val

        if "covariate_mode" in raw_params and raw_params["covariate_mode"] is not None:
            cm = str(raw_params["covariate_mode"])
            if cm not in VALID_COVARIATE_MODES:
                raise ConfigError(
                    f"model_params.{model_name}.covariate_mode={cm!r} is invalid; "
                    f"must be one of {sorted(VALID_COVARIATE_MODES)}"
                )
            if cm in ("univariate", "cov_none"):
                new_exog, new_future, new_past, new_static, new_lags = [], [], [], [], {}
                new_sim_cluster_feature = False
            elif cm in ("cov_future_only", "future_only", "xreg"):
                new_past, new_static = [], []
            elif cm in ("cov_past_only", "past_only"):
                new_exog, new_future, new_static = [], [], []
            elif cm in ("cov_static_only", "static_only"):
                new_exog, new_future, new_past, new_lags = [], [], [], {}
            elif cm in ("cov_dynamic", "dynamic_only"):
                new_static = []
            elif cm == "cov_future_static":
                new_past = []
            elif cm == "cov_past_static":
                new_exog, new_future = [], []

        declared_all = set(f.all_covariates)
        for tier_key, target_name in (
            ("exog", "new_exog"),
            ("future_covariates", "new_future"),
            ("past_covariates", "new_past"),
            ("static_covariates", "new_static"),
        ):
            if tier_key in raw_params and raw_params[tier_key] is not None:
                raw_val = raw_params[tier_key]
                if not isinstance(raw_val, list):
                    raise ConfigError(
                        f"model_params.{model_name}.{tier_key} must be a list of column names"
                    )
                cols = [str(c) for c in raw_val]
                undeclared = [c for c in cols if c not in declared_all]
                if undeclared:
                    raise ConfigError(
                        f"model_params.{model_name}.{tier_key} references column(s) {undeclared} "
                        f"that are not declared in features.{tier_key} ({sorted(declared_all)}); "
                        "declare all candidate columns in the top-level features block so the "
                        "panel reader loads them."
                    )
                if target_name == "new_exog":
                    new_exog = cols
                elif target_name == "new_future":
                    new_future = cols
                elif target_name == "new_past":
                    new_past = cols
                elif target_name == "new_static":
                    new_static = cols

        if "exog_lags" in raw_params and raw_params["exog_lags"] is not None:
            raw_lags = raw_params["exog_lags"]
            if not isinstance(raw_lags, dict):
                raise ConfigError(f"model_params.{model_name}.exog_lags must be a dict")
            new_lags = {str(k): [int(x) for x in v] for k, v in raw_lags.items()}
        if "holidays" in raw_params and raw_params["holidays"] is not None:
            raw_hol = raw_params["holidays"]
            if not isinstance(raw_hol, list):
                raise ConfigError(f"model_params.{model_name}.holidays must be a list of ISO codes")
            new_holidays = [str(c) for c in raw_hol]
        if "fourier" in raw_params and raw_params["fourier"] is not None:
            new_fourier = bool(raw_params["fourier"])
        if "level_shift" in raw_params and raw_params["level_shift"] is not None:
            new_level_shift = bool(raw_params["level_shift"])
        if "trading_days" in raw_params and raw_params["trading_days"] is not None:
            new_trading_days = bool(raw_params["trading_days"])
        if (
            "monotonic_constraints" in raw_params
            and raw_params["monotonic_constraints"] is not None
        ):
            raw_mc = raw_params["monotonic_constraints"]
            if isinstance(raw_mc, Mapping):
                new_mono_constraints = validate_monotonic_constraints_map(raw_mc)
        if "holiday_window" in raw_params:
            new_holiday_window = coerce_holiday_window_config(raw_params["holiday_window"])
        new_cs_transfer = (
            bool(raw_params["cold_start_transfer"])
            if "cold_start_transfer" in raw_params and raw_params["cold_start_transfer"] is not None
            else f.cold_start_transfer
        )
        new_cs_min_obs = (
            int(raw_params["cold_start_min_obs"])
            if "cold_start_min_obs" in raw_params and raw_params["cold_start_min_obs"] is not None
            else f.cold_start_min_obs
        )
        new_cs_method = (
            str(raw_params["cold_start_method"])
            if "cold_start_method" in raw_params and raw_params["cold_start_method"] is not None
            else f.cold_start_method
        )
        new_cs_matching = (
            str(raw_params["cold_start_matching"])
            if "cold_start_matching" in raw_params and raw_params["cold_start_matching"] is not None
            else f.cold_start_matching
        )
        if (
            "similarity_cluster_feature" in raw_params
            and raw_params["similarity_cluster_feature"] is not None
        ):
            new_sim_cluster_feature = bool(raw_params["similarity_cluster_feature"])
        new_sim_method = (
            str(raw_params["similarity_method"])
            if "similarity_method" in raw_params and raw_params["similarity_method"] is not None
            else f.similarity_method
        )
        new_sim_n_clusters = (
            raw_params["similarity_n_clusters"]
            if (
                "similarity_n_clusters" in raw_params
                and raw_params["similarity_n_clusters"] is not None
            )
            else f.similarity_n_clusters
        )
        new_degree_days = dict(f.degree_day_cols)
        if "degree_day_cols" in raw_params and raw_params["degree_day_cols"] is not None:
            raw_dd = raw_params["degree_day_cols"]
            if not isinstance(raw_dd, Mapping):
                raise ConfigError(f"model_params.{model_name}.degree_day_cols must be a dict")
            new_degree_days = {str(k): float(v) for k, v in raw_dd.items()}
        new_supersession = dict(f.supersession_map)
        if "supersession_map" in raw_params and raw_params["supersession_map"] is not None:
            raw_sm = raw_params["supersession_map"]
            if not isinstance(raw_sm, Mapping):
                raise ConfigError(f"model_params.{model_name}.supersession_map must be a dict")
            new_supersession = {str(k): str(v) for k, v in raw_sm.items()}

        kept_dynamic = set(new_exog) | set(new_future) | set(new_past)
        new_lags = {k: list(v) for k, v in new_lags.items() if k in kept_dynamic}
        new_degree_days = {k: float(v) for k, v in new_degree_days.items() if k in kept_dynamic}
        kept_mono_cols = (
            kept_dynamic
            | {f"hdd_{k}" for k in new_degree_days}
            | {f"cdd_{k}" for k in new_degree_days}
        )
        new_mono_constraints = {
            k: v for k, v in new_mono_constraints.items() if k in kept_mono_cols
        }
        cand_features = f.model_copy(
            update={
                "transform": new_transform,
                "simplex_sum": new_simplex_sum,
                "exog": new_exog,
                "future_covariates": new_future,
                "past_covariates": new_past,
                "static_covariates": new_static,
                "exog_lags": new_lags,
                "degree_day_cols": new_degree_days,
                "supersession_map": new_supersession,
                "holidays": new_holidays,
                "fourier": new_fourier,
                "level_shift": new_level_shift,
                "trading_days": new_trading_days,
                "monotonic_constraints": new_mono_constraints,
                "holiday_window": new_holiday_window,
                "cold_start_transfer": new_cs_transfer,
                "cold_start_min_obs": new_cs_min_obs,
                "cold_start_method": new_cs_method,
                "cold_start_matching": new_cs_matching,
                "similarity_cluster_feature": new_sim_cluster_feature,
                "similarity_method": new_sim_method,
                "similarity_n_clusters": new_sim_n_clusters,
            }
        )
        cand_cfg = cfg if cand_features == f else cfg.model_copy(update={"features": cand_features})
        eff_cfg = _narrow_unsupported_features(
            cand_cfg,
            model_cls,
            allow_unsupported=allow_unsupported,
        )
        output_updates: dict[str, Any] = {}
        if "calibration_method" in raw_params and raw_params["calibration_method"] is not None:
            cm_val = str(raw_params["calibration_method"])
            if cm_val not in ("conformal", "aci", "aci_normalized"):
                raise ConfigError(
                    f"model_params.{model_name}.calibration_method={cm_val!r} is invalid; "
                    "must be 'conformal', 'aci', or 'aci_normalized'"
                )
            output_updates["calibration_method"] = cm_val
        if "aci_gamma" in raw_params and raw_params["aci_gamma"] is not None:
            gamma_val = float(raw_params["aci_gamma"])
            if not np.isfinite(gamma_val) or gamma_val <= 0.0:
                raise ConfigError(
                    f"model_params.{model_name}.aci_gamma={raw_params['aci_gamma']!r} must be > 0"
                )
            output_updates["aci_gamma"] = gamma_val
        if output_updates:
            eff_cfg = eff_cfg.model_copy(
                update={"output": eff_cfg.output.model_copy(update=output_updates)}
            )

    eff_f = eff_cfg.features
    cov_prof = compute_cov_profile(eff_f, model_cls=model_cls)
    used_fut = list(eff_f.known_future_covariates) if model_cls.supports_future_covariates else []
    used_past = list(eff_f.past_covariates) if model_cls.supports_past_covariates else []
    used_stat = list(eff_f.static_covariates) if model_cls.supports_static_covariates else []
    if (variant_tag == "xreg" or raw_params.get("covariate_mode") == "xreg") and not used_fut:
        raise ConfigError(
            f"model variant {model_name!r} ('ARIMA_PLUS_XREG') requires at least one known-future "
            "covariate in features.future_covariates (or features.exog)."
        )
    covariates_used = tuple(dict.fromkeys([*used_fut, *used_past, *used_stat]))

    cleaned = clean_model_params(raw_params)
    return ModelVariantSpec(
        model_name=model_name,
        base_model=base,
        variant_tag=variant_tag,
        scope_capability=scope_cap,
        training_mode=training_mode,
        cov_profile=cov_prof,
        is_univariate=(cov_prof == "cov_none"),
        covariates_used=covariates_used,
        effective_cfg=eff_cfg,
        clean_params=cleaned,
        model_cls=model_cls,
        intended_features=cand_features,
    )


def effective_config_for_model(
    cfg: Any,
    model_cls: type[Any],
    model_name: str | None = None,
) -> Any:
    """Return a `RunConfig` narrowed to ``model_name``'s variant overrides and ``model_cls`` tiers.

    Used inside the worker and HPO so that in a multi-model or multi-variant benchmark under
    ``on_unsupported_covariates="fallback"`` (the default), a univariate model or a variant with
    narrowed covariates never has its target truncated by ``exog_lags`` of an unused covariate tier
    or receives columns it should not consume. The run identity (`run_id` and `model_hash`) is
    always computed from the original ``cfg`` before calling this helper.
    """
    target_name = model_name if model_name is not None else str(model_cls.name)
    if (
        "@" not in target_name
        and target_name not in cfg.model_params
        and not cfg.features.monotonic_constraints
        and not model_cls.unsupported_covariate_tiers(cfg.features)
    ):
        return cfg
    return resolve_model_variant(cfg, target_name, model_cls=model_cls).effective_cfg


def should_stamp_variant_diagnostics(model_name: str, cfg: Any) -> bool:
    """Whether ``run_cell`` / ``run_panel`` should stamp taxonomy diagnostics onto `CellResult`."""
    base = model_name.split("@", 1)[0].strip()
    return bool(
        "@" in model_name
        or cfg.features.all_covariates
        or cfg.features.include_univariate_baselines
        or cfg.features.ablation_modes
        or cfg.compute.reuse_prior_runs
        or cfg.compute.reuse_from_run_id is not None
        or cfg.model_params.get(model_name)
        or cfg.model_params.get(base)
    )


def variant_diagnostics_for(
    model_name: str,
    cfg: Any,
    *,
    model_cls: type[Any] | None = None,
    borrowed_from_run_id: str | None = None,
) -> dict[str, Any]:
    """Return the canonical scope/covariate taxonomy and spec-hash metadata for ``model_name``."""
    from ..registry.spec_hash import hash_model_variant_spec

    spec = resolve_model_variant(cfg, model_name, model_cls=model_cls)
    out: dict[str, Any] = {
        "base_model": spec.base_model,
        "variant_tag": spec.variant_tag,
        "scope_capability": spec.scope_capability,
        "training_mode": spec.training_mode,
        "cov_profile": spec.cov_profile,
        "is_univariate": spec.is_univariate,
        "covariates_used": list(spec.covariates_used),
        "model_spec_hash": hash_model_variant_spec(spec, cfg),
    }
    if borrowed_from_run_id is not None:
        out["borrowed_from_run_id"] = borrowed_from_run_id
    return out


def _cov_mode_is_feasible(cov_mode: str | None, features: Any, model_cls: type[Any]) -> bool:
    """Whether ``cov_mode`` can produce a distinct realized covariate tier for ``model_cls``."""
    if cov_mode is None or cov_mode in ("univariate", "cov_none"):
        return True
    has_fut = bool(features.exog or features.future_covariates) and bool(
        model_cls.supports_future_covariates
    )
    has_past = bool(features.past_covariates) and bool(model_cls.supports_past_covariates)
    has_stat = bool(features.static_covariates) and bool(model_cls.supports_static_covariates)
    if cov_mode in ("cov_future_only", "future_only", "xreg"):
        return has_fut
    if cov_mode in ("cov_past_only", "past_only"):
        return has_past
    if cov_mode in ("cov_static_only", "static_only"):
        return has_stat
    if cov_mode in ("cov_dynamic", "dynamic_only"):
        return has_fut and has_past
    if cov_mode == "cov_future_static":
        return has_fut and has_stat
    if cov_mode == "cov_past_static":
        return has_past and has_stat
    if cov_mode in ("cov_all", "all"):
        return has_fut or has_past or has_stat
    return False


def expand_model_variants(
    cfg: Any,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Expand ``include_univariate_baselines`` and ``ablation_modes`` into concrete ``models`` and
    ``model_params`` with capability-aware filtering and semantic deduplication (pure).
    """
    f = cfg.features
    models_out: list[str] = list(cfg.models)
    params_out: dict[str, dict[str, Any]] = {k: dict(v) for k, v in cfg.model_params.items()}

    if not f.include_univariate_baselines and not f.ablation_modes and not f.ablation_models:
        return models_out, params_out

    if f.ablation_models and not f.include_univariate_baselines and not f.ablation_modes:
        raise ValueError(
            "features.ablation_models requires features.ablation_modes or "
            "features.include_univariate_baselines=true"
        )

    for mode in f.ablation_modes:
        if mode not in VALID_ABLATION_MODES:
            raise ValueError(
                f"features.ablation_modes contains unknown mode {mode!r}; "
                f"valid modes: {sorted(VALID_ABLATION_MODES)}"
            )

    existing_bases = {m.split("@", 1)[0].strip() for m in models_out}
    for target in f.ablation_models:
        target_base = target.split("@", 1)[0].strip()
        if target not in models_out and target_base not in existing_bases:
            raise ValueError(
                f"features.ablation_models contains {target!r}, which is not in models {models_out}"
            )

    # Track semantic signatures of all already-scheduled models so we never add a duplicate fit.
    def _semantic_key(spec: ModelVariantSpec) -> tuple[Any, ...]:
        clean_without_tm = {
            k: (tuple(v) if isinstance(v, list) else v)
            for k, v in sorted(spec.clean_params.items())
            if k != "training_mode"
        }
        return (
            spec.base_model,
            spec.training_mode,
            spec.cov_profile,
            spec.covariates_used,
            tuple(clean_without_tm.items()),
        )

    seen_names: set[str] = set(models_out)
    seen_signatures: set[tuple[Any, ...]] = set()
    all_seed_models: list[str] = []
    scoped_seed_models: list[str] = []
    for m in models_out:
        spec = resolve_model_variant(cfg, m)
        seen_signatures.add(_semantic_key(spec))
        if "@" not in m:
            all_seed_models.append(m)
        if f.ablation_models and (m in f.ablation_models or spec.base_model in f.ablation_models):
            scoped_seed_models.append(m)

    if not all_seed_models:
        # All initial models had @ tags; allow expanding unique base models.
        seen_b: set[str] = set()
        for m in models_out:
            b = m.split("@", 1)[0].strip()
            if b not in seen_b:
                seen_b.add(b)
                all_seed_models.append(m)

    if not f.ablation_models:
        scoped_seed_models = list(all_seed_models)

    def _apply_mode(seed: str, mode_str: str) -> None:
        seed_spec = resolve_model_variant(cfg, seed)
        base = seed_spec.base_model
        cls = seed_spec.model_cls
        req_scope, req_cov = _parse_mode_token(mode_str)
        eff_scope = req_scope if req_scope is not None else seed_spec.training_mode
        req_tm_check = "global" if eff_scope == "similarity_global" else eff_scope
        if req_tm_check not in cls.supported_training_modes():
            return
        if not _cov_mode_is_feasible(req_cov, f, cls):
            return

        cand_name = f"{base}@{mode_str}"
        if cand_name in seen_names:
            return

        cand_params: dict[str, Any] = dict(params_out.get(base, {}))
        if req_scope is not None:
            cand_params["training_mode"] = req_scope
        elif "training_mode" in seed_spec.clean_params:
            cand_params["training_mode"] = seed_spec.clean_params["training_mode"]
        if req_cov is not None:
            cand_params["covariate_mode"] = req_cov

        temp_params = {**params_out, cand_name: cand_params}
        temp_cfg = cfg.model_copy(update={"model_params": temp_params})
        cand_spec = resolve_model_variant(temp_cfg, cand_name, model_cls=cls)
        sig = _semantic_key(cand_spec)
        if sig in seen_signatures:
            return

        seen_names.add(cand_name)
        seen_signatures.add(sig)
        models_out.append(cand_name)
        params_out[cand_name] = cand_params

    if f.include_univariate_baselines:
        uni_seeds = all_seed_models if f.ablation_modes else scoped_seed_models
        for seed in uni_seeds:
            _apply_mode(seed, "univariate")

    for seed in scoped_seed_models:
        for mode_str in f.ablation_modes:
            _apply_mode(seed, mode_str)

    return models_out, params_out
