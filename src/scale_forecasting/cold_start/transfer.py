"""Cold-start shrinkage transfer forecasting, dataframe report, and diagnostic plots."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ..calibration import CALIBRATED_COLUMNS, rearrange_monotone_quantiles
from ..models.base_model import DEFAULT_QUANTILES
from ..seasonality import seasonal_period
from .contracts import DEFAULT_KAPPA as _DEFAULT_KAPPA
from .contracts import EPS as _EPS
from .contracts import ColdStartArchetype
from .donor_pool import build_fallback_levels as _build_fallback_levels

if TYPE_CHECKING:
    from ..config import ColdStartMatching, ColdStartMethod, RunConfig, SimilarityMethod
from ..errors import get_logger
from .contracts import ColdStartDonorPool, ColdStartForecastResult
from .donor_pool import (
    build_cold_start_donor_pool,
)
from .donor_pool import (
    compute_donor_launch_similarity as _compute_donor_launch_similarity,
)
from .donor_pool import (
    match_donors_hierarchical as _match_donors_hierarchical,
)
from .donor_pool import (
    project_archetype_from_donors as _project_archetype_from_donors,
)
from .parametric_curves import (
    extract_seasonal_indices as _extract_seasonal_indices,
)
from .supersession import apply_supersession_map

_log = get_logger(__name__)


def forecast_cold_start_series(
    series_df: pd.DataFrame,
    donor_pool: ColdStartDonorPool | pd.DataFrame | None = None,
    *,
    ts_id: str | None = None,
    horizon: int = 14,
    freq: str = "D",
    method: ColdStartMethod = "auto",
    matching: ColdStartMatching = "auto",
    cold_start_matching: ColdStartMatching | None = None,
    similarity_method: SimilarityMethod = "hybrid",
    min_obs: int = 14,
    top_k_donors: int = 3,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    static_covariates: Sequence[str] = (),
    hierarchy_cols: Sequence[str] = (),
    text_cols: Sequence[str] | str | None = (),
    attribute_cols: Sequence[str] | str | None = (),
    embedding_col: str | None = None,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    base_predictions: pd.DataFrame | None = None,
    kappa: float | None = None,
) -> ColdStartForecastResult:
    """Produce a cold-start NPI forecast and calibrated interval fan for one series."""
    h = max(1, int(horizon))
    if isinstance(donor_pool, pd.DataFrame):
        donor_pool = build_cold_start_donor_pool(
            donor_pool,
            freq=freq,
            horizon=h,
            min_obs=int(min_obs),
            ts_id_col=ts_id_col,
            date_col=date_col,
            target_col=target_col,
            static_covariates=static_covariates,
            hierarchy_cols=hierarchy_cols,
            text_cols=text_cols,
            attribute_cols=attribute_cols,
            embedding_col=embedding_col,
        )
    eff_freq = donor_pool.freq if donor_pool is not None else freq
    m_per = (
        donor_pool.seasonal_period if donor_pool is not None else max(1, seasonal_period(eff_freq))
    )
    eff_min_obs = int(min_obs)
    eff_matching: ColdStartMatching = (
        cold_start_matching if cold_start_matching is not None else matching
    )
    q_levels = tuple(sorted({round(float(q), 6) for q in quantiles} | {0.1, 0.5, 0.9}))

    tid = str(ts_id) if ts_id is not None else "series_0"
    if (
        ts_id is None
        and series_df is not None
        and not series_df.empty
        and ts_id_col in series_df.columns
    ):
        non_na_id = series_df[ts_id_col].dropna()
        if not non_na_id.empty:
            tid = str(non_na_id.iloc[0])

    sub = (
        series_df.sort_values(date_col).reset_index(drop=True)
        if (series_df is not None and not series_df.empty and date_col in series_df.columns)
        else (series_df.copy() if series_df is not None else pd.DataFrame())
    )
    y_raw = (
        pd.to_numeric(sub[target_col], errors="coerce").to_numpy(dtype=float)
        if (not sub.empty and target_col in sub.columns)
        else np.empty(0, dtype=float)
    )
    y_valid = y_raw[np.isfinite(y_raw)]
    y_obs = np.maximum(0.0, y_valid)
    n_obs = int(y_obs.size)
    n_nz = int(np.count_nonzero(y_obs > _EPS))
    is_cs = bool(n_obs < eff_min_obs)

    # Extract static/hierarchy/text/attribute metadata from series_df
    target_attrs: dict[str, Any] = {}
    if not sub.empty:
        cand_cols = set(sub.columns) - {ts_id_col, date_col, target_col}
        for col in (*static_covariates, *hierarchy_cols, *sorted(cand_cols)):
            if col in sub.columns:
                vals = sub[col].dropna()
                if not vals.empty:
                    target_attrs[str(col)] = vals.iloc[0]

    has_multimodal_args = bool(text_cols or attribute_cols or embedding_col)
    eff_attr_cols: list[str] = []
    for c_src in (attribute_cols, static_covariates):
        if isinstance(c_src, str):
            if c_src and c_src not in eff_attr_cols:
                eff_attr_cols.append(c_src)
        elif c_src is not None:
            for c_item in c_src:
                if str(c_item) and str(c_item) not in eff_attr_cols:
                    eff_attr_cols.append(str(c_item))

    prior_scale_col_val: float | None = None
    for scale_col in ("launch_scale", "prior_scale", "expected_scale"):
        if scale_col in target_attrs:
            try:
                val = float(target_attrs[scale_col])
                if math.isfinite(val) and val > 0.0:
                    prior_scale_col_val = val
                    break
            except (TypeError, ValueError) as exc:
                _log.debug("Ignoring non-numeric cold-start scale column %r: %s", scale_col, exc)

    donor_sim_map: dict[str, float] | None = None
    matching_mode_used = "attribute"
    if donor_pool is not None and donor_pool.donors:
        all_candidates = [d for d in donor_pool.donors if d.ts_id != tid]
        fallback_levels = (
            donor_pool.attribute_Hierarchy
            if donor_pool.attribute_Hierarchy
            else _build_fallback_levels(static_covariates, hierarchy_cols, set(target_attrs.keys()))
        )
        attr_donors, attr_group, attr_level = _match_donors_hierarchical(
            target_attrs,
            donor_pool.donors,
            fallback_levels,
            exclude_ts_id=tid,
        )
        if eff_matching == "similarity":
            matched_donors = all_candidates
            donor_group = f"similarity:{similarity_method}"
            matched_level = "similarity_launch_prefix"
            matching_mode_used = "similarity"
            if (n_obs >= 2 or has_multimodal_args) and matched_donors:
                donor_sim_map = _compute_donor_launch_similarity(
                    y_obs,
                    matched_donors,
                    similarity_method=similarity_method,
                    target_attrs=target_attrs,
                    text_cols=text_cols,
                    attribute_cols=eff_attr_cols if has_multimodal_args else None,
                    hierarchy_cols=hierarchy_cols if has_multimodal_args else None,
                    embedding_col=embedding_col,
                    min_obs=eff_min_obs,
                )
        elif eff_matching == "hybrid":
            matched_donors = (
                all_candidates
                if has_multimodal_args
                else (attr_donors if attr_donors else all_candidates)
            )
            donor_group = (
                attr_group if attr_group != "__global__" else f"hybrid:{similarity_method}"
            )
            matched_level = (
                f"{attr_level}+similarity"
                if attr_level != "__global__"
                else "similarity_launch_prefix"
            )
            matching_mode_used = "hybrid"
            if (n_obs >= 2 or has_multimodal_args or bool(hierarchy_cols)) and matched_donors:
                donor_sim_map = _compute_donor_launch_similarity(
                    y_obs,
                    matched_donors,
                    similarity_method=similarity_method,
                    target_attrs=target_attrs,
                    text_cols=text_cols,
                    attribute_cols=eff_attr_cols or None,
                    hierarchy_cols=hierarchy_cols or None,
                    embedding_col=embedding_col,
                    min_obs=eff_min_obs,
                )
        elif eff_matching == "attribute":
            matched_donors = attr_donors
            donor_group = attr_group
            matched_level = attr_level
            matching_mode_used = "attribute"
        else:
            # eff_matching == "auto":
            if has_multimodal_args and all_candidates:
                matched_donors = all_candidates
                donor_group = (
                    attr_group if attr_group != "__global__" else f"hybrid:{similarity_method}"
                )
                matched_level = (
                    f"{attr_level}+similarity"
                    if attr_level != "__global__"
                    else "similarity_launch_prefix"
                )
                matching_mode_used = "hybrid"
                donor_sim_map = _compute_donor_launch_similarity(
                    y_obs,
                    matched_donors,
                    similarity_method=similarity_method,
                    target_attrs=target_attrs,
                    text_cols=text_cols,
                    attribute_cols=eff_attr_cols or None,
                    hierarchy_cols=hierarchy_cols or None,
                    embedding_col=embedding_col,
                    min_obs=eff_min_obs,
                )
            elif attr_level == "__global__" and n_obs >= 2 and all_candidates:
                matched_donors = all_candidates
                donor_group = f"similarity:{similarity_method}"
                matched_level = "similarity_launch_prefix"
                matching_mode_used = "similarity"
                donor_sim_map = _compute_donor_launch_similarity(
                    y_obs, matched_donors, similarity_method=similarity_method
                )
            elif attr_level != "__global__" and n_obs >= 3 and attr_donors:
                matched_donors = attr_donors
                donor_group = attr_group
                matched_level = attr_level
                matching_mode_used = "hybrid"
                donor_sim_map = _compute_donor_launch_similarity(
                    y_obs, matched_donors, similarity_method=similarity_method
                )
            else:
                matched_donors = attr_donors
                donor_group = attr_group
                matched_level = attr_level
                matching_mode_used = "attribute"

        eff_kappa = (
            float(kappa)
            if kappa is not None
            else donor_pool.group_kappa.get(
                attr_group, donor_pool.group_kappa.get("__global__", _DEFAULT_KAPPA)
            )
        )
        oof_lift = donor_pool.group_oof_lift_pct.get(
            attr_group, donor_pool.group_oof_lift_pct.get("__global__", 0.0)
        )
    else:
        matched_donors = []
        donor_group = "__global__"
        matched_level = "__global__"
        eff_kappa = float(kappa) if kappa is not None else _DEFAULT_KAPPA
        oof_lift = 0.0
        matching_mode_used = (
            eff_matching if eff_matching in ("attribute", "similarity", "hybrid") else "attribute"
        )

    # Resolve archetype method
    if method == "auto":
        if donor_pool is not None and donor_group in donor_pool.group_archetypes:
            resolved_arch: Literal[
                "analog_transfer", "bass_diffusion", "weibull_lifecycle", "arps_decline"
            ] = donor_pool.group_archetypes[donor_group]  # type: ignore[assignment]
        elif donor_pool is not None and "__global__" in donor_pool.group_archetypes:
            resolved_arch = donor_pool.group_archetypes["__global__"]  # type: ignore[assignment]
        elif matched_donors:
            resolved_arch = "analog_transfer"
        else:
            resolved_arch = "bass_diffusion"
    else:
        resolved_arch = method

    default_seasonal = _extract_seasonal_indices(y_obs, m_per)
    yhat_cs, donor_ids, sim_weights, eb_w, prior_scale, blended_scale, lc_params = (
        _project_archetype_from_donors(
            resolved_arch,
            y_obs,
            h,
            matched_donors,
            seasonal_indices=default_seasonal,
            top_k_donors=top_k_donors,
            kappa=eff_kappa,
            prior_scale_override=prior_scale_col_val,
            donor_similarity_map=donor_sim_map,
        )
    )

    if donor_ids and donor_sim_map:
        best_sim_score = float(
            np.sum(
                np.asarray(sim_weights, dtype=float)
                * np.array([donor_sim_map.get(did, 0.5) for did in donor_ids], dtype=float)
            )
        )
    elif sim_weights:
        best_sim_score = float(np.max(sim_weights))
    else:
        best_sim_score = 0.0

    # Blend with base_predictions if provided and n_obs > 0
    if (
        base_predictions is not None
        and not base_predictions.empty
        and "yhat" in base_predictions.columns
    ):
        base_yhat = pd.to_numeric(base_predictions["yhat"], errors="coerce").to_numpy(dtype=float)
        if base_yhat.size == h and np.all(np.isfinite(base_yhat)):
            if is_cs:
                # Empirical-Bayes blend between donor trajectory and base model prediction
                yhat_final = eb_w * np.maximum(0.0, base_yhat) + (1.0 - eb_w) * yhat_cs
            else:
                yhat_final = base_yhat
        else:
            yhat_final = yhat_cs
    else:
        yhat_final = yhat_cs

    # Pooled conformal residual quantiles from matched donors
    if matched_donors:
        pooled_q_map: dict[float, float] = {}
        for q in q_levels:
            q_vals = [d.residual_quantiles.get(q, (q - 0.5) * 0.4) for d in matched_donors]
            pooled_q_map[q] = float(np.median(q_vals))
    elif donor_pool is not None and donor_pool.pooled_residual_quantiles:
        pooled_q_map = dict(donor_pool.pooled_residual_quantiles)
    else:
        pooled_q_map = {q: (q - 0.5) * 0.4 for q in q_levels}

    # Construct future dates
    if (
        base_predictions is not None
        and not base_predictions.empty
        and "ds" in base_predictions.columns
        and len(base_predictions) == h
    ):
        fut_dates = pd.to_datetime(base_predictions["ds"]).to_numpy()
    elif not sub.empty and date_col in sub.columns and sub[date_col].notna().any():
        last_dt = pd.Timestamp(sub[date_col].dropna().iloc[-1])
        fut_dates = pd.date_range(start=last_dt, periods=h + 1, freq=eff_freq)[1:].to_numpy()
    else:
        fut_dates = pd.date_range(start="2025-01-01", periods=h, freq=eff_freq).to_numpy()

    lo_q, hi_q = q_levels[0], q_levels[-1]
    lower_list: list[float] = []
    upper_list: list[float] = []
    qjson_list: list[str] = []
    for step_idx in range(h):
        center = float(yhat_final[step_idx])
        # Widening factor across horizon steps: sqrt(1 + 0.05 * step)
        step_widen = math.sqrt(1.0 + 0.05 * step_idx)
        scale_ref = max(center, blended_scale, 1.0)
        raw_qmap: dict[float, float] = {}
        for q in q_levels:
            rel_offset = pooled_q_map.get(q, (q - 0.5) * 0.4)
            val = center + scale_ref * rel_offset * step_widen
            if q == 0.5:
                val = center
            raw_qmap[q] = max(0.0, float(val))
        mono_qmap = rearrange_monotone_quantiles(raw_qmap)
        lower_list.append(float(mono_qmap.get(lo_q, center * 0.8)))
        upper_list.append(float(mono_qmap.get(hi_q, center * 1.2)))
        qjson_list.append(json.dumps({str(q): round(v, 6) for q, v in mono_qmap.items()}))

    pred_df = pd.DataFrame(
        {
            "ds": fut_dates,
            "yhat": yhat_final.astype(float),
            "yhat_raw": (
                base_predictions["yhat_raw"].to_numpy(dtype=float)
                if (
                    base_predictions is not None
                    and "yhat_raw" in base_predictions.columns
                    and len(base_predictions) == h
                )
                else yhat_final.astype(float)
            ),
            "yhat_adjusted": yhat_final.astype(float),
            "yhat_lower": np.asarray(lower_list, dtype=float),
            "yhat_upper": np.asarray(upper_list, dtype=float),
            "quantiles": pd.array(qjson_list, dtype="string"),
        },
        columns=list(CALIBRATED_COLUMNS),
    )

    pooled_rel_q80 = float(
        (pooled_q_map.get(0.9, 0.2) - pooled_q_map.get(0.1, -0.2)) * max(blended_scale, 1.0)
    )
    if n_obs == 0:
        stage = "pre_launch"
    elif is_cs:
        stage = "early_launch"
    else:
        stage = "mature"

    arch_used: ColdStartArchetype = resolved_arch if is_cs else "none"
    diag: dict[str, Any] = {
        "is_cold_start": is_cs,
        "cold_start_flag": is_cs,
        "n_obs": n_obs,
        "donor_group": donor_group,
        "matched_level": matched_level,
        "matching_mode_used": matching_mode_used,
        "donor_similarity_score": round(best_sim_score, 6),
        "top_donor_ts_ids": list(donor_ids),
        "selected_archetype": resolved_arch,
        "method_used": arch_used,
        "donor_ts_ids": list(donor_ids),
        "similarity_weights": list(sim_weights),
        "empirical_bayes_weight": round(eb_w, 6),
        "prior_scale": round(prior_scale, 4),
        "blended_scale": round(blended_scale, 4),
        "lifecycle_stage": stage,
        "lifecycle_params": lc_params,
        "pooled_q80_width": round(pooled_rel_q80, 4),
        "oof_wape_lift_pct": round(float(oof_lift), 4),
    }

    return ColdStartForecastResult(
        ts_id=tid,
        cold_start_flag=is_cs,
        is_cold_start=is_cs,
        n_obs=n_obs,
        n_nonzero=n_nz,
        donor_group=donor_group,
        matched_level=matched_level,
        selected_archetype=resolved_arch,
        method_used=arch_used,
        donor_ts_ids=donor_ids,
        similarity_weights=sim_weights,
        empirical_bayes_weight=round(eb_w, 6),
        prior_scale=round(prior_scale, 4),
        scale_factor=round(blended_scale / max(prior_scale, _EPS), 6),
        lifecycle_stage=stage,
        lifecycle_params=lc_params,
        pooled_q80_width=round(pooled_rel_q80, 4),
        oof_wape_lift_pct=round(float(oof_lift), 4),
        predictions=pred_df,
        diagnostics=diag,
        matching_mode_used=matching_mode_used,
        donor_similarity_score=round(best_sim_score, 6),
        top_donor_ts_ids=donor_ids,
    )


def cold_start_transfer_df(
    panel_df: pd.DataFrame,
    *,
    cfg: RunConfig | None = None,
    forecasts_df: pd.DataFrame | None = None,
    predictions_df: pd.DataFrame | None = None,
    oof_df: pd.DataFrame | None = None,
    min_obs: int | None = None,
    method: ColdStartMethod | None = None,
    matching: ColdStartMatching | None = None,
    cold_start_matching: ColdStartMatching | None = None,
    similarity_method: SimilarityMethod | None = None,
    supersession_map: Mapping[str, str] | None = None,
    static_covariates: Sequence[str] = (),
    hierarchy_cols: Sequence[str] = (),
    text_cols: Sequence[str] | str | None = (),
    attribute_cols: Sequence[str] | str | None = (),
    embedding_col: str | None = None,
    top_k_donors: int = 3,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    horizon: int | None = None,
    freq: str | None = None,
) -> pd.DataFrame:
    """Return a per-series cold-start NPI transfer diagnostic and archetype summary DataFrame."""
    eff_ts_col = cfg.data.ts_id_col if cfg is not None else ts_id_col
    eff_date_col = cfg.data.date_col if cfg is not None else date_col
    eff_target_col = cfg.data.target_col if cfg is not None else target_col
    eff_freq = freq if freq is not None else (cfg.data.freq if cfg is not None else "D")
    eff_horizon = (
        int(horizon) if horizon is not None else (int(cfg.data.horizon) if cfg is not None else 14)
    )
    eff_min_obs = (
        int(min_obs)
        if min_obs is not None
        else (int(cfg.features.cold_start_min_obs) if cfg is not None else 14)
    )
    eff_method: ColdStartMethod = (
        method
        if method is not None
        else (cfg.features.cold_start_method if cfg is not None else "auto")
    )
    req_matching = cold_start_matching if cold_start_matching is not None else matching
    eff_matching: ColdStartMatching = (
        req_matching
        if req_matching is not None
        else (cfg.features.cold_start_matching if cfg is not None else "auto")
    )
    eff_sim_method: SimilarityMethod = (
        similarity_method
        if similarity_method is not None
        else (cfg.features.similarity_method if cfg is not None else "hybrid")
    )
    eff_sup_map = (
        supersession_map
        if supersession_map is not None
        else (cfg.features.supersession_map if cfg is not None else None)
    )
    if eff_sup_map and panel_df is not None and not panel_df.empty:
        panel_df = apply_supersession_map(
            panel_df,
            eff_sup_map,
            ts_id_col=eff_ts_col,
            date_col=eff_date_col,
            target_col=eff_target_col,
        )

    preds_src = forecasts_df if forecasts_df is not None else predictions_df
    donor_pool = build_cold_start_donor_pool(
        panel_df,
        cfg,
        apply_supersession=False,
        ts_id_col=eff_ts_col,
        date_col=eff_date_col,
        target_col=eff_target_col,
        freq=eff_freq,
        min_obs=eff_min_obs,
        static_covariates=static_covariates,
        hierarchy_cols=hierarchy_cols,
        text_cols=text_cols,
        attribute_cols=attribute_cols,
        embedding_col=embedding_col,
        oof_df=oof_df,
    )

    columns = [
        "ts_id",
        "n_obs",
        "n_nonzero",
        "is_cold_start",
        "cold_start_flag",
        "donor_group",
        "matched_level",
        "matching_mode_used",
        "selected_archetype",
        "method_used",
        "donor_ts_ids",
        "top_donor_ts_ids",
        "donor_similarity_score",
        "similarity_scores",
        "empirical_bayes_weight",
        "prior_scale",
        "scale_factor",
        "lifecycle_stage",
        "bass_p",
        "bass_q",
        "bass_m",
        "weibull_k",
        "weibull_lambda",
        "arps_qi",
        "arps_b",
        "arps_di",
        "eur_total",
        "eur_remaining",
        "pooled_q80_width",
        "yhat_mean",
        "mean_forecast",
        "interval_width_80",
        "oof_wape_lift_pct",
    ]
    if panel_df is None or panel_df.empty or eff_ts_col not in panel_df.columns:
        return pd.DataFrame(columns=columns)

    preds_by_id: dict[str, pd.DataFrame] = {}
    if preds_src is not None and not preds_src.empty and eff_ts_col in preds_src.columns:
        for raw_id, p_grp in preds_src.groupby(eff_ts_col, sort=False):
            if "model_type" in p_grp.columns and p_grp["model_type"].nunique() > 1:
                first_m = p_grp["model_type"].iloc[0]
                p_grp = p_grp[p_grp["model_type"] == first_m]
            preds_by_id[str(raw_id)] = p_grp

    rows: list[dict[str, Any]] = []
    for raw_id, grp in panel_df.groupby(eff_ts_col, sort=True):
        tid = str(raw_id)
        cs_res = forecast_cold_start_series(
            grp,
            donor_pool,
            horizon=eff_horizon,
            freq=eff_freq,
            method=eff_method,
            matching=eff_matching,
            similarity_method=eff_sim_method,
            min_obs=eff_min_obs,
            top_k_donors=top_k_donors,
            ts_id_col=eff_ts_col,
            date_col=eff_date_col,
            target_col=eff_target_col,
            static_covariates=static_covariates,
            hierarchy_cols=hierarchy_cols,
            text_cols=text_cols,
            attribute_cols=attribute_cols,
            embedding_col=embedding_col,
            base_predictions=preds_by_id.get(tid),
        )
        yhat_mean_val = float(cs_res.predictions["yhat"].mean())
        iw80_val = float(
            (cs_res.predictions["yhat_upper"] - cs_res.predictions["yhat_lower"]).mean()
        )
        lcp = cs_res.lifecycle_params
        rows.append(
            {
                "ts_id": tid,
                "n_obs": cs_res.n_obs,
                "n_nonzero": cs_res.n_nonzero,
                "is_cold_start": cs_res.is_cold_start,
                "cold_start_flag": cs_res.cold_start_flag,
                "donor_group": cs_res.donor_group,
                "matched_level": cs_res.matched_level,
                "matching_mode_used": cs_res.matching_mode_used,
                "selected_archetype": cs_res.selected_archetype,
                "method_used": cs_res.method_used,
                "donor_ts_ids": ",".join(cs_res.donor_ts_ids),
                "top_donor_ts_ids": ",".join(cs_res.top_donor_ts_ids),
                "donor_similarity_score": cs_res.donor_similarity_score,
                "similarity_scores": ",".join(f"{w:.3f}" for w in cs_res.similarity_weights),
                "empirical_bayes_weight": cs_res.empirical_bayes_weight,
                "prior_scale": cs_res.prior_scale,
                "scale_factor": cs_res.scale_factor,
                "lifecycle_stage": cs_res.lifecycle_stage,
                "bass_p": lcp.get("p", float("nan")),
                "bass_q": lcp.get("q", float("nan")),
                "bass_m": lcp.get("m", float("nan")),
                "weibull_k": lcp.get("k", float("nan")),
                "weibull_lambda": lcp.get("lambda", float("nan")),
                "arps_qi": lcp.get("q_i", float("nan")),
                "arps_b": lcp.get("b", float("nan")),
                "arps_di": lcp.get("d_i", float("nan")),
                "eur_total": lcp.get("eur_total", float("nan")),
                "eur_remaining": lcp.get("eur_remaining", float("nan")),
                "pooled_q80_width": cs_res.pooled_q80_width,
                "yhat_mean": round(yhat_mean_val, 4),
                "mean_forecast": round(yhat_mean_val, 4),
                "interval_width_80": round(iw80_val, 4),
                "oof_wape_lift_pct": cs_res.oof_wape_lift_pct,
            }
        )

    out_df = pd.DataFrame(rows, columns=columns)
    out_df.attrs["donor_pool"] = donor_pool
    return out_df


cold_start_diagnostic_df = cold_start_transfer_df
cold_start_report_df = cold_start_transfer_df


def plot_cold_start_transfer(
    panel_or_transfer_df: pd.DataFrame,
    panel_df: pd.DataFrame | None = None,
    *,
    ts_id: str | None = None,
    donor_pool: ColdStartDonorPool | None = None,
    horizon: int = 14,
    method: ColdStartMethod = "auto",
    min_obs: int = 14,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    ax: Any | None = None,
) -> Any:
    """Plot a cold-start SKU's observed prefix, matched donor trajectories, and transferred fan."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))

    work_df = panel_df if panel_df is not None else panel_or_transfer_df
    if work_df is None or work_df.empty:
        ax.set_title("Cold-Start Transfer (Empty DataFrame)")
        return ax

    if "empirical_bayes_weight" in work_df.columns and target_col not in work_df.columns:
        # Summary table passed directly: plot bar chart of Empirical-Bayes weights & mean forecasts
        df_sub = work_df.head(15)
        ax.bar(df_sub[ts_id_col].astype(str), df_sub["yhat_mean"].to_numpy(dtype=float), alpha=0.8)
        ax.set_title("Cold-Start Transferred Mean Forecast by Series")
        ax.set_xlabel("Series ID")
        ax.set_ylabel("Mean Forecast")
        return ax

    pool = donor_pool or build_cold_start_donor_pool(
        work_df,
        ts_id_col=ts_id_col,
        date_col=date_col,
        target_col=target_col,
        min_obs=min_obs,
        horizon=horizon,
    )
    target_id = ts_id
    if target_id is None:
        for raw_id, grp in work_df.groupby(ts_id_col, sort=True):
            n_valid = int(pd.to_numeric(grp[target_col], errors="coerce").notna().sum())
            if n_valid < min_obs:
                target_id = str(raw_id)
                break
        if target_id is None:
            target_id = str(work_df[ts_id_col].iloc[0])

    series_sub = work_df[work_df[ts_id_col].astype(str) == str(target_id)]
    res = forecast_cold_start_series(
        series_sub,
        pool,
        horizon=horizon,
        method=method,
        min_obs=min_obs,
        ts_id_col=ts_id_col,
        date_col=date_col,
        target_col=target_col,
    )

    y_obs = (
        pd.to_numeric(series_sub[target_col], errors="coerce").dropna().to_numpy(dtype=float)
        if not series_sub.empty and target_col in series_sub.columns
        else np.empty(0, dtype=float)
    )
    n_obs = y_obs.size
    if n_obs > 0:
        ax.plot(np.arange(1, n_obs + 1), y_obs, "o-", label=f"{target_id} observed (n={n_obs})")

    fut_x = np.arange(n_obs + 1, n_obs + len(res.predictions) + 1)
    yhat = res.predictions["yhat"].to_numpy(dtype=float)
    lo = res.predictions["yhat_lower"].to_numpy(dtype=float)
    hi = res.predictions["yhat_upper"].to_numpy(dtype=float)
    ax.plot(
        fut_x,
        yhat,
        "--",
        linewidth=2.0,
        label=f"Transferred ({res.selected_archetype}, w_EB={res.empirical_bayes_weight:.2f})",
    )
    ax.fill_between(fut_x, lo, hi, alpha=0.25, label="Pooled 80% Conformal Interval")
    ax.set_title(f"Cold-Start NPI Transfer — {target_id} ({res.donor_group})")
    ax.set_xlabel("Launch Period (t)")
    ax.set_ylabel("Demand")
    ax.legend(loc="best")
    return ax
