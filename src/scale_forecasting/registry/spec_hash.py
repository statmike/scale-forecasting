"""Pure deterministic digest of a resolved ``ModelVariantSpec`` (Layer-0 leaf).

Extracted from ``registry/ids.py`` so ``features`` can compute a variant's
16-hex ``model_spec_hash`` directly from an already-resolved ``spec`` without
importing ``registry.ids`` (severing ``features <-> registry.ids`` in SCC #2).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def hash_model_variant_spec(spec: Any, cfg: Any) -> str:
    """Return the deterministic 16-hex digest of one resolved ``ModelVariantSpec``.

    Produces the exact byte-for-byte payload previously hashed inline by
    ``registry.ids.make_model_spec_hash``.
    """
    eff_f = spec.effective_cfg.features
    uses_calendar = bool(
        spec.model_cls.supports_future_covariates or spec.base_model in ("prophet", "arima_plus")
    )
    uses_py_calendar = bool(
        spec.model_cls.supports_future_covariates and spec.base_model != "arima_plus"
    )
    clean_no_tm = {k: v for k, v in spec.clean_params.items() if k != "training_mode"}
    features_payload: dict[str, Any] = {
        "transform": eff_f.transform,
        "holidays": sorted(eff_f.holidays) if uses_calendar else [],
        "fourier": bool(eff_f.fourier) if uses_py_calendar else False,
        "level_shift": bool(eff_f.level_shift) if uses_py_calendar else False,
        "trading_days": bool(eff_f.trading_days) if uses_py_calendar else False,
        "exog_lags": eff_f.exog_lags,
        "censored_col": eff_f.censored_col,
        "outlier_policy": eff_f.outlier_policy,
        "outlier_sigma": eff_f.outlier_sigma if eff_f.outlier_policy != "none" else 3.5,
        "regime_routing": eff_f.regime_routing,
    }
    if eff_f.simplex_sum is not None:
        features_payload["simplex_sum"] = float(eff_f.simplex_sum)
    if eff_f.monotonic_constraints:
        features_payload["monotonic_constraints"] = dict(
            sorted(eff_f.monotonic_constraints.items())
        )
    if eff_f.holiday_window is not None and uses_py_calendar and eff_f.holidays:
        features_payload["holiday_window"] = eff_f.holiday_window.model_dump(mode="json")
    if eff_f.cold_start_transfer:
        features_payload["cold_start_transfer"] = True
        features_payload["cold_start_min_obs"] = eff_f.cold_start_min_obs
        features_payload["cold_start_method"] = eff_f.cold_start_method
        if eff_f.cold_start_matching != "auto":
            features_payload["cold_start_matching"] = eff_f.cold_start_matching
    if eff_f.supersession_map:
        features_payload["supersession_map"] = dict(sorted(eff_f.supersession_map.items()))
    if eff_f.degree_day_cols:
        features_payload["degree_day_cols"] = {
            k: float(v) for k, v in sorted(eff_f.degree_day_cols.items())
        }
    if eff_f.similarity_cluster_feature:
        features_payload["similarity_cluster_feature"] = True
        features_payload["similarity_method"] = eff_f.similarity_method
        features_payload["similarity_n_clusters"] = eff_f.similarity_n_clusters
    elif spec.training_mode == "similarity_global":
        if eff_f.similarity_method != "hybrid":
            features_payload["similarity_method"] = eff_f.similarity_method
        if eff_f.similarity_n_clusters != "auto":
            features_payload["similarity_n_clusters"] = eff_f.similarity_n_clusters

    output_payload = spec.effective_cfg.output.model_dump(mode="json")
    output_payload.pop("ensure_bq_agent", None)
    if output_payload.get("calibration_method") == "conformal":
        output_payload.pop("calibration_method", None)
    if output_payload.get("aci_gamma") == 0.05:
        output_payload.pop("aci_gamma", None)

    spec_payload: dict[str, Any] = {
        "base_model": spec.base_model,
        "training_mode": spec.training_mode,
        "cov_profile": spec.cov_profile,
        "covariates_used": list(spec.covariates_used),
        "clean_params": clean_no_tm,
        "features": features_payload,
        "data": {
            "source_table": cfg.data.source_table,
            "ts_id_col": cfg.data.ts_id_col,
            "date_col": cfg.data.date_col,
            "target_col": cfg.data.target_col,
            "freq": cfg.data.freq,
            "horizon": cfg.data.horizon,
            "grid_policy": cfg.data.grid_policy,
            "trim_leading_zeros": cfg.data.trim_leading_zeros,
        },
        "backtest": cfg.backtest.model_dump(mode="json"),
        "output": output_payload,
        "hpo": cfg.hpo.model_dump(mode="json"),
    }
    raw = json.dumps(spec_payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:16]
