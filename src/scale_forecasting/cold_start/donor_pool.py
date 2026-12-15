"""Hierarchical donor matching, launch similarity, archetype projection, and LODO-CV pool "
"builder."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ..models.base_model import DEFAULT_QUANTILES
from ..seasonality import seasonal_period
from .contracts import (
    DEFAULT_KAPPA as _DEFAULT_KAPPA,
)
from .contracts import (
    EPS as _EPS,
)
from .contracts import (
    MAX_TRAJECTORY_LEN as _MAX_TRAJECTORY_LEN,
)
from .contracts import (
    ColdStartArchetype,
)
from .parametric_curves import (
    arps_cumulative_eur as _arps_cumulative_eur,
)
from .parametric_curves import (
    arps_unit_basis as _arps_unit_basis,
)

if TYPE_CHECKING:
    from ..config import RunConfig
from ..errors import get_logger
from .contracts import ColdStartDonorPool, DonorProfile
from .parametric_curves import (
    arps_rate_curve as _arps_rate_curve,
)
from .parametric_curves import (
    bass_rate_curve as _bass_rate_curve,
)
from .parametric_curves import (
    extract_seasonal_indices as _extract_seasonal_indices,
)
from .parametric_curves import (
    fit_arps_decline,
    fit_bass_diffusion,
    fit_weibull_lifecycle,
)
from .parametric_curves import (
    weibull_rate_curve as _weibull_rate_curve,
)
from .supersession import apply_supersession_map

_log = get_logger(__name__)


def _build_fallback_levels(
    static_covariates: Sequence[str],
    hierarchy_cols: Sequence[str],
    available_cols: set[str],
) -> tuple[tuple[str, ...], ...]:
    """Construct ordered attribute tuples from finest to coarsest for hierarchical donor fallback.

    For example, given ``("category", "brand", "region")``, produces:
    ``(("category", "brand", "region"), ("category", "region"),
    ("category", "brand"), ("category",))``
    followed by ``()`` (representing ``"__global__"``).
    """
    ordered_cols: list[str] = []
    for col in (*static_covariates, *hierarchy_cols):
        c_str = str(col)
        if c_str in available_cols and c_str not in ordered_cols:
            ordered_cols.append(c_str)

    if not ordered_cols:
        return ((),)

    levels: list[tuple[str, ...]] = []
    full = tuple(ordered_cols)
    levels.append(full)
    if len(ordered_cols) >= 3:
        # e.g. (category, brand, region) -> (category, region) -> (category, brand)
        first_last = (ordered_cols[0], ordered_cols[-1])
        if first_last not in levels:
            levels.append(first_last)
        first_two = (ordered_cols[0], ordered_cols[1])
        if first_two not in levels:
            levels.append(first_two)
    if len(ordered_cols) >= 2:
        first_only = (ordered_cols[0],)
        if first_only not in levels:
            levels.append(first_only)
        for c in ordered_cols[1:]:
            single = (c,)
            if single not in levels:
                levels.append(single)
    levels.append(())
    return tuple(levels)


def _format_donor_group(attrs: Mapping[str, Any], level_cols: Sequence[str]) -> tuple[str, str]:
    """Return ``(donor_group_key, matched_level_name)`` for ``level_cols``."""
    if not level_cols:
        return "__global__", "__global__"
    parts = [f"{col}={attrs.get(col, 'NA')}" for col in level_cols]
    return "|".join(parts), "+".join(level_cols)


def _match_donors_hierarchical(
    target_attrs: Mapping[str, Any],
    donors: Sequence[DonorProfile],
    fallback_levels: Sequence[tuple[str, ...]],
    *,
    exclude_ts_id: str | None = None,
) -> tuple[list[DonorProfile], str, str]:
    """Find mature donors matching ``target_attrs`` at the finest non-empty hierarchy level."""
    candidates = [d for d in donors if d.ts_id != exclude_ts_id]
    if not candidates:
        return [], "__global__", "__global__"

    for level_cols in fallback_levels:
        if not level_cols:
            return candidates, "__global__", "__global__"
        if not all(col in target_attrs for col in level_cols):
            continue
        matched = [
            d
            for d in candidates
            if all(
                str(d.static_features.get(col)) == str(target_attrs.get(col)) for col in level_cols
            )
        ]
        if matched:
            grp_key, lvl_name = _format_donor_group(target_attrs, level_cols)
            return matched, grp_key, lvl_name

    return candidates, "__global__", "__global__"


def _compute_donor_launch_similarity(
    y_obs: np.ndarray,
    donors: Sequence[DonorProfile],
    *,
    similarity_method: str = "hybrid",
    target_attrs: Mapping[str, Any] | None = None,
    text_cols: Sequence[str] | str | None = None,
    attribute_cols: Sequence[str] | str | None = None,
    hierarchy_cols: Sequence[str] | str | None = None,
    embedding_col: str | None = None,
    min_obs: int = 14,
) -> dict[str, float]:
    """Score mature ``donors`` against the cold-start series' multi-modal metadata and/or observed
    launch prefix ``y_obs`` with continuous Day-0 ($n_i = 0$) to Day-14 handoff."""
    n_obs = int(y_obs.size)
    if not donors:
        return {}

    text_list = (
        [text_cols] if isinstance(text_cols, str) else [str(c) for c in (text_cols or ()) if str(c)]
    )
    attr_list = (
        [attribute_cols]
        if isinstance(attribute_cols, str)
        else [str(c) for c in (attribute_cols or ()) if str(c)]
    )
    hier_list = (
        [hierarchy_cols]
        if isinstance(hierarchy_cols, str)
        else [str(c) for c in (hierarchy_cols or ()) if str(c)]
    )
    has_meta = bool(target_attrs) and bool(text_list or attr_list or hier_list or embedding_col)

    if n_obs < 2 and not has_meta:
        return {d.ts_id: 0.5 for d in donors}

    from ..similarity import compute_similarity_matrix, find_similar_series_df

    meta_scores: dict[str, float] = {d.ts_id: 0.5 for d in donors}
    if has_meta and target_attrs is not None:
        meta_rows: list[dict[str, Any]] = [
            {"ts_id": "__cs_query__", "ds": 0, "y": 1.0, **dict(target_attrs)}
        ]
        for d in donors:
            meta_rows.append({"ts_id": d.ts_id, "ds": 0, "y": 1.0, **dict(d.static_features)})
        sem_active = bool(text_list or attr_list or embedding_col)
        hier_active = bool(hier_list)
        w_s = 0.6 if (sem_active and hier_active) else (1.0 if sem_active else 0.0)
        w_h = 0.4 if (sem_active and hier_active) else (1.0 if hier_active else 0.0)
        sim_res = compute_similarity_matrix(
            pd.DataFrame(meta_rows),
            method=similarity_method,
            text_cols=text_list or None,
            embedding_col=embedding_col,
            attribute_cols=attr_list or None,
            hierarchy_cols=hier_list or None,
            semantic_weight=w_s,
            hierarchy_weight=w_h,
        )
        if "__cs_query__" in sim_res.matrix_df.index:
            q_row = sim_res.matrix_df.loc["__cs_query__"].to_dict()
            for tid_d, raw_sim in q_row.items():
                if str(tid_d) != "__cs_query__":
                    meta_scores[str(tid_d)] = float(np.clip(float(raw_sim), 0.0, 1.0))

    if n_obs == 0:
        return meta_scores

    traj_scores: dict[str, float] = {d.ts_id: 0.5 for d in donors}
    if n_obs >= 2:
        pref_len = max(2, n_obs)
        panel_rows: list[dict[str, Any]] = []
        for t_idx, val in enumerate(y_obs[:pref_len]):
            panel_rows.append({"ts_id": "__cs_query__", "ds": t_idx, "y": float(val)})
        for d in donors:
            d_slice = d.raw_launch_trajectory[
                : max(pref_len, min(d.raw_launch_trajectory.size, 14))
            ]
            for t_idx, val in enumerate(d_slice):
                panel_rows.append({"ts_id": d.ts_id, "ds": t_idx, "y": float(val)})

        sim_df = find_similar_series_df(
            pd.DataFrame(panel_rows),
            query_ts_id="__cs_query__",
            top_k=len(donors),
            mode="launch_prefix",
            method=similarity_method,
            prefix_len=n_obs,
        )
        for row in sim_df.to_dict(orient="records"):
            nbr = str(row["neighbor_ts_id"])
            traj_scores[nbr] = float(np.clip(float(row["similarity_score"]), 0.0, 1.0))
    else:
        # n_obs == 1: initial level proximity against donor Day-1 observation
        y0 = max(0.0, float(y_obs[0]))
        for d in donors:
            d0 = (
                max(0.0, float(d.raw_launch_trajectory[0]))
                if d.raw_launch_trajectory.size > 0
                else max(0.0, float(d.mean_level))
            )
            traj_scores[d.ts_id] = float(
                np.clip(math.exp(-abs(math.log((y0 + 1.0) / (d0 + 1.0)))), 0.0, 1.0)
            )

    if not has_meta:
        return traj_scores

    alpha_traj = float(np.clip(float(n_obs) / float(max(int(min_obs), 1)), 0.0, 1.0))
    return {
        d.ts_id: float(
            np.clip(
                (1.0 - alpha_traj) * meta_scores.get(d.ts_id, 0.5)
                + alpha_traj * traj_scores.get(d.ts_id, 0.5),
                0.0,
                1.0,
            )
        )
        for d in donors
    }


def _project_archetype_from_donors(
    method: Literal["analog_transfer", "bass_diffusion", "weibull_lifecycle", "arps_decline"],
    y_obs: np.ndarray,
    horizon: int,
    matched_donors: Sequence[DonorProfile],
    *,
    seasonal_indices: np.ndarray,
    top_k_donors: int = 3,
    kappa: float = _DEFAULT_KAPPA,
    prior_scale_override: float | None = None,
    donor_similarity_map: dict[str, float] | None = None,
) -> tuple[
    np.ndarray,
    tuple[str, ...],
    tuple[float, ...],
    float,
    float,
    float,
    dict[str, float],
]:
    """Project ``horizon`` steps for one cold-start series using ``method`` and ``matched_donors``.

    Returns
    -------
    tuple
        ``(yhat, donor_ids, weights, eb_weight, prior_scale, blended_scale, lifecycle_params)``
    """
    n_obs = int(y_obs.size)
    h = max(1, int(horizon))
    m_per = max(1, int(seasonal_indices.size))

    if not matched_donors:
        # Pure single-series fallback when panel has no mature donors.
        prior_scale = (
            float(prior_scale_override)
            if prior_scale_override is not None
            else (float(np.mean(y_obs)) if n_obs > 0 else 10.0)
        )
        eb_weight = float(n_obs / (n_obs + max(kappa, 1e-3)))
        local_scale = float(np.mean(y_obs)) if n_obs > 0 else prior_scale
        blended_scale = eb_weight * local_scale + (1.0 - eb_weight) * prior_scale
        if method == "bass_diffusion":
            yhat, params = fit_bass_diffusion(y_obs, h, seasonal_indices=seasonal_indices)
            if n_obs == 0:
                yhat = yhat * (blended_scale / max(float(np.mean(yhat)), _EPS))
            return yhat, (), (), eb_weight, prior_scale, blended_scale, params
        if method == "weibull_lifecycle":
            yhat, params = fit_weibull_lifecycle(y_obs, h, seasonal_indices=seasonal_indices)
            if n_obs == 0:
                yhat = yhat * (blended_scale / max(float(np.mean(yhat)), _EPS))
            return yhat, (), (), eb_weight, prior_scale, blended_scale, params
        if method == "arps_decline":
            yhat, params = fit_arps_decline(y_obs, h, seasonal_indices=seasonal_indices)
            if n_obs == 0:
                scale_mult = blended_scale / max(float(np.mean(yhat)), _EPS)
                yhat = yhat * scale_mult
                qi_scaled = params["q_i"] * scale_mult
                eur_t, eur_r = _arps_cumulative_eur(qi_scaled, params["b"], params["d_i"], n_obs=0)
                params = {
                    **params,
                    "q_i": round(float(qi_scaled), 4),
                    "eur_total": round(float(eur_t), 4),
                    "eur_remaining": round(float(eur_r), 4),
                }
            return yhat, (), (), eb_weight, prior_scale, blended_scale, params
        base_curve = np.array(
            [blended_scale * seasonal_indices[(n_obs + step) % m_per] for step in range(h)],
            dtype=float,
        )
        return np.maximum(0.0, base_curve), (), (), eb_weight, prior_scale, blended_scale, {}

    # Compute similarity weights across matched donors over observed prefix 0..n_obs.
    raw_scores: list[float] = []
    donor_prefix_scales: list[float] = []
    for d in matched_donors:
        traj = d.raw_launch_trajectory
        if donor_similarity_map is not None and d.ts_id in donor_similarity_map:
            sim_01 = float(np.clip(donor_similarity_map[d.ts_id], 0.0, 1.0))
            score = math.exp(3.0 * sim_01)
        elif n_obs >= 2 and traj.size >= n_obs:
            d_pref = traj[:n_obs]
            y_norm = y_obs - float(np.mean(y_obs))
            d_norm = d_pref - float(np.mean(d_pref))
            denom = float(np.linalg.norm(y_norm) * np.linalg.norm(d_norm))
            cos_sim = float(np.dot(y_norm, d_norm) / denom) if denom > _EPS else 0.0
            # Map [-1, 1] similarity into positive softmax-like weight
            score = math.exp(1.5 * cos_sim)
        else:
            score = 1.0
        raw_scores.append(score)
        if n_obs >= 1 and traj.size >= n_obs:
            # Expected ratio of full-launch mean to prefix mean on donor
            pref_mean = float(np.mean(traj[:n_obs]))
            donor_prefix_scales.append(pref_mean if pref_mean > _EPS else max(d.mean_level, _EPS))
        else:
            donor_prefix_scales.append(max(d.mean_level, _EPS))

    order = np.argsort(raw_scores)[::-1][: max(1, min(int(top_k_donors), len(matched_donors)))]
    top_donors = [matched_donors[int(i)] for i in order]
    top_scores = np.array([raw_scores[int(i)] for i in order], dtype=float)
    top_weights = top_scores / max(float(np.sum(top_scores)), _EPS)
    top_pref_scales = np.array([donor_prefix_scales[int(i)] for i in order], dtype=float)

    prior_scale = (
        float(prior_scale_override)
        if prior_scale_override is not None
        else float(np.sum(top_weights * np.array([d.mean_level for d in top_donors], dtype=float)))
    )
    prior_scale = max(prior_scale, _EPS)

    # Empirical-Bayes precision weight w_i = n_i / (n_i + kappa)
    eb_weight = float(n_obs / (n_obs + max(float(kappa), _EPS)))
    if n_obs > 0:
        obs_mean = float(np.mean(np.maximum(0.0, y_obs)))
        # Infer implied series mean accounting for where prefix sits on the donor launch curve
        expected_pref_ratio = float(
            np.sum(
                top_weights
                * (
                    top_pref_scales
                    / np.maximum(np.array([d.mean_level for d in top_donors], dtype=float), _EPS)
                )
            )
        )
        expected_pref_ratio = float(np.clip(expected_pref_ratio, 0.2, 5.0))
        local_scale_est = obs_mean / expected_pref_ratio
    else:
        local_scale_est = prior_scale

    blended_scale = float(eb_weight * local_scale_est + (1.0 - eb_weight) * prior_scale)
    blended_scale = max(0.0, blended_scale)

    # Blend seasonal profile from top donors
    blended_seasonal = np.zeros(m_per, dtype=float)
    for w, d in zip(top_weights, top_donors, strict=False):
        if d.seasonal_indices.size == m_per:
            blended_seasonal += float(w) * d.seasonal_indices
        else:
            blended_seasonal += float(w) * seasonal_indices
    s_mean = float(np.mean(blended_seasonal))
    blended_seasonal = blended_seasonal / s_mean if s_mean > _EPS else np.ones(m_per, dtype=float)

    donor_ids = tuple(d.ts_id for d in top_donors)
    weights_tuple = tuple(round(float(w), 6) for w in top_weights)

    if method == "analog_transfer":
        # Normalized trajectory shape from top donors at steps n_obs .. n_obs + h - 1
        shape_vec = np.zeros(h, dtype=float)
        for w, d in zip(top_weights, top_donors, strict=False):
            ntraj = d.normalized_trajectory
            for step_idx in range(h):
                pos = n_obs + step_idx
                if pos < ntraj.size:
                    val = float(ntraj[pos])
                else:
                    # Carry forward terminal normalized level modulated by donor seasonality
                    tail_mean = float(np.mean(ntraj[-min(m_per, ntraj.size) :]))
                    val = tail_mean * float(
                        d.seasonal_indices[pos % d.seasonal_indices.size]
                        if d.seasonal_indices.size > 0
                        else 1.0
                    )
                shape_vec[step_idx] += float(w) * val

        donor_yhat = np.maximum(0.0, blended_scale * shape_vec)
        if n_obs >= 2:
            # Also compute local linear/level continuation modulated by donor seasonality
            last_deseas = float(y_obs[-1]) / max(float(blended_seasonal[(n_obs - 1) % m_per]), 0.1)
            local_anchor = 0.5 * last_deseas + 0.5 * local_scale_est
            local_yhat = np.array(
                [
                    max(0.0, local_anchor * float(blended_seasonal[(n_obs + s) % m_per]))
                    for s in range(h)
                ],
                dtype=float,
            )
            yhat = eb_weight * local_yhat + (1.0 - eb_weight) * donor_yhat
        else:
            yhat = donor_yhat
        return (
            np.maximum(0.0, yhat),
            donor_ids,
            weights_tuple,
            eb_weight,
            prior_scale,
            blended_scale,
            {},
        )

    if method == "bass_diffusion":
        # Weighted donor (p, q) prior + optional local refinement
        p_prior = float(
            np.sum(top_weights * np.array([d.bass_params.get("p", 0.03) for d in top_donors]))
        )
        q_prior = float(
            np.sum(top_weights * np.array([d.bass_params.get("q", 0.35) for d in top_donors]))
        )
        m_ratio_prior = float(
            np.sum(
                top_weights
                * np.array(
                    [
                        d.bass_params.get("m", d.mean_level * 30.0) / max(d.mean_level, _EPS)
                        for d in top_donors
                    ]
                )
            )
        )
        if n_obs >= 4:
            _, local_b = fit_bass_diffusion(y_obs, h, seasonal_indices=blended_seasonal)
            p_blend = eb_weight * local_b["p"] + (1.0 - eb_weight) * p_prior
            q_blend = eb_weight * local_b["q"] + (1.0 - eb_weight) * q_prior
        else:
            p_blend, q_blend = p_prior, q_prior

        # Calibrate m_pot so the Bass trajectory matches blended_scale and observed prefix
        t_all = np.arange(1, n_obs + h + 1, dtype=float)
        unit_curve = _bass_rate_curve(t_all, p_blend, q_blend, 1.0)
        if n_obs > 0:
            obs_s = np.array([blended_seasonal[i % m_per] for i in range(n_obs)], dtype=float)
            unit_pref_mean = float(np.mean(unit_curve[:n_obs] * obs_s))
            m_from_obs = (
                float(np.mean(y_obs)) / max(unit_pref_mean, _EPS)
                if unit_pref_mean > _EPS
                else blended_scale * m_ratio_prior
            )
            m_prior = blended_scale * m_ratio_prior
            m_blend = eb_weight * m_from_obs + (1.0 - eb_weight) * m_prior
        else:
            m_blend = blended_scale * m_ratio_prior

        fut_t = np.arange(n_obs + 1, n_obs + h + 1, dtype=float)
        fut_s = np.array([blended_seasonal[(n_obs + s) % m_per] for s in range(h)], dtype=float)
        yhat = _bass_rate_curve(fut_t, p_blend, q_blend, m_blend) * fut_s
        return (
            np.maximum(0.0, yhat),
            donor_ids,
            weights_tuple,
            eb_weight,
            prior_scale,
            blended_scale,
            {
                "p": round(float(p_blend), 6),
                "q": round(float(q_blend), 6),
                "m": round(float(m_blend), 4),
            },
        )

    if method == "arps_decline":
        b_prior = float(
            np.sum(top_weights * np.array([d.arps_params.get("b", 0.5) for d in top_donors]))
        )
        di_prior = float(
            np.sum(top_weights * np.array([d.arps_params.get("d_i", 0.05) for d in top_donors]))
        )
        qi_ratio_prior = float(
            np.sum(
                top_weights
                * np.array(
                    [
                        d.arps_params.get("q_i", d.mean_level * 1.5) / max(d.mean_level, _EPS)
                        for d in top_donors
                    ]
                )
            )
        )
        local_a: dict[str, float] = {}
        if n_obs >= 3:
            _, local_a = fit_arps_decline(y_obs, h, seasonal_indices=blended_seasonal)
            w_arps = 1.0 if n_obs >= 14 else eb_weight
            b_blend = float(np.clip(w_arps * local_a["b"] + (1.0 - w_arps) * b_prior, 0.0, 1.0))
            di_blend = float(max(w_arps * local_a["d_i"] + (1.0 - w_arps) * di_prior, 1e-6))
        else:
            b_blend, di_blend = b_prior, di_prior

        if n_obs >= 14 and "q_i" in local_a:
            qi_blend = float(local_a["q_i"])
        elif n_obs > 0:
            t_pref = np.arange(0, n_obs, dtype=float)
            obs_s = np.array([blended_seasonal[i % m_per] for i in range(n_obs)], dtype=float)
            g_pref = _arps_unit_basis(t_pref, b_blend, di_blend) * obs_s
            denom_g = float(np.dot(g_pref, g_pref))
            qi_from_obs = (
                float(np.dot(y_obs, g_pref) / max(denom_g, _EPS))
                if denom_g > _EPS
                else float(y_obs[0])
            )
            qi_prior = blended_scale * qi_ratio_prior
            qi_blend = max(float(eb_weight * qi_from_obs + (1.0 - eb_weight) * qi_prior), _EPS)
        else:
            qi_blend = max(blended_scale * qi_ratio_prior, _EPS)

        fut_t = np.arange(n_obs, n_obs + h, dtype=float)
        fut_s = np.array([blended_seasonal[(n_obs + s) % m_per] for s in range(h)], dtype=float)
        yhat = _arps_rate_curve(fut_t, qi_blend, b_blend, di_blend) * fut_s
        eur_tot, eur_rem = _arps_cumulative_eur(qi_blend, b_blend, di_blend, n_obs=n_obs)
        return (
            np.maximum(0.0, yhat),
            donor_ids,
            weights_tuple,
            eb_weight,
            prior_scale,
            blended_scale,
            {
                "q_i": round(float(qi_blend), 4),
                "b": round(float(b_blend), 6),
                "d_i": round(float(di_blend), 6),
                "eur_total": round(float(eur_tot), 4),
                "eur_remaining": round(float(eur_rem), 4),
            },
        )

    # method == "weibull_lifecycle"
    k_prior = float(
        np.sum(top_weights * np.array([d.weibull_params.get("k", 1.6) for d in top_donors]))
    )
    lam_prior = float(
        np.sum(top_weights * np.array([d.weibull_params.get("lambda", 10.0) for d in top_donors]))
    )
    amp_ratio_prior = float(
        np.sum(
            top_weights
            * np.array(
                [
                    d.weibull_params.get("amplitude", d.mean_level * 15.0) / max(d.mean_level, _EPS)
                    for d in top_donors
                ]
            )
        )
    )
    base_ratio_prior = float(
        np.sum(
            top_weights
            * np.array(
                [
                    d.weibull_params.get("baseline", d.mean_level * 0.2) / max(d.mean_level, _EPS)
                    for d in top_donors
                ]
            )
        )
    )
    if n_obs >= 4:
        _, local_w = fit_weibull_lifecycle(y_obs, h, seasonal_indices=blended_seasonal)
        k_blend = eb_weight * local_w["k"] + (1.0 - eb_weight) * k_prior
        lam_blend = eb_weight * local_w["lambda"] + (1.0 - eb_weight) * lam_prior
    else:
        k_blend, lam_blend = k_prior, lam_prior

    amp_blend = blended_scale * amp_ratio_prior
    base_blend = blended_scale * base_ratio_prior
    if n_obs > 0:
        t_pref = np.arange(1, n_obs + 1, dtype=float)
        obs_s = np.array([blended_seasonal[i % m_per] for i in range(n_obs)], dtype=float)
        pred_pref = _weibull_rate_curve(t_pref, k_blend, lam_blend, amp_blend, base_blend) * obs_s
        pref_mean = float(np.mean(pred_pref))
        if pref_mean > _EPS:
            obs_ratio = float(np.mean(y_obs)) / pref_mean
            scale_mult = eb_weight * obs_ratio + (1.0 - eb_weight) * 1.0
            amp_blend *= scale_mult
            base_blend *= scale_mult

    fut_t = np.arange(n_obs + 1, n_obs + h + 1, dtype=float)
    fut_s = np.array([blended_seasonal[(n_obs + s) % m_per] for s in range(h)], dtype=float)
    yhat = _weibull_rate_curve(fut_t, k_blend, lam_blend, amp_blend, base_blend) * fut_s
    return (
        np.maximum(0.0, yhat),
        donor_ids,
        weights_tuple,
        eb_weight,
        prior_scale,
        blended_scale,
        {
            "k": round(float(k_blend), 6),
            "lambda": round(float(lam_blend), 6),
            "amplitude": round(float(amp_blend), 4),
            "baseline": round(float(base_blend), 4),
        },
    )


DEFAULT_MAX_LODO_DONORS: int = 100


def _select_stratified_lodo_donors(
    donors: Sequence[DonorProfile],
    *,
    max_lodo_donors: int,
    min_traj_len: int,
) -> list[DonorProfile]:
    """Deterministically cap LODO-CV donors via quantile stratification on scale & volatility."""
    eligible = [d for d in donors if d.raw_launch_trajectory.size >= min_traj_len]
    cap = max(2, int(max_lodo_donors))
    if len(eligible) <= cap:
        return eligible

    # Sort deterministically by (mean_level, cv, ts_id) with NaN-safe total ordering and take
    # evenly spaced quantile indices so all scale/volatility strata remain represented while
    # bounding O(N^2) LODO-CV cost regardless of input permutation.
    def _sort_key(d: DonorProfile) -> tuple[int, float, int, float, str]:
        ml = float(d.mean_level)
        cv = float(d.cv)
        ml_nan = 1 if math.isnan(ml) else 0
        cv_nan = 1 if math.isnan(cv) else 0
        return (ml_nan, 0.0 if ml_nan else ml, cv_nan, 0.0 if cv_nan else cv, str(d.ts_id))

    ordered = sorted(eligible, key=_sort_key)
    idxs = np.unique(np.linspace(0, len(ordered) - 1, cap, dtype=int))
    return [ordered[int(i)] for i in idxs]


def _evaluate_lodo_cv(
    donors: Sequence[DonorProfile],
    *,
    seasonal_indices: np.ndarray,
    horizon: int = 14,
    prefix_len: int = 5,
    kappa: float = _DEFAULT_KAPPA,
    max_lodo_donors: int = DEFAULT_MAX_LODO_DONORS,
) -> tuple[ColdStartArchetype, float]:
    """Run Leave-One-Donor-Out CV across ``donors`` to pick the best cold-start archetype.

    Returns ``(winning_archetype, wape_lift_pct_over_local_naive)``.
    """
    if len(donors) < 2:
        return "analog_transfer", 0.0

    h_eval = max(3, min(int(horizon), 14))
    eval_donors = _select_stratified_lodo_donors(
        donors,
        max_lodo_donors=max_lodo_donors,
        min_traj_len=prefix_len + h_eval,
    )
    if len(eval_donors) < 2:
        return "analog_transfer", 0.0

    candidates: tuple[
        Literal["analog_transfer", "bass_diffusion", "weibull_lifecycle", "arps_decline"], ...
    ] = (
        "analog_transfer",
        "bass_diffusion",
        "weibull_lifecycle",
        "arps_decline",
    )
    abs_err_by_arch: dict[str, float] = dict.fromkeys(candidates, 0.0)
    naive_abs_err = 0.0
    total_actual = 0.0

    for idx, held_out in enumerate(eval_donors):
        traj = held_out.raw_launch_trajectory
        others = [d for j, d in enumerate(eval_donors) if j != idx]
        y_pref = traj[:prefix_len]
        y_true = traj[prefix_len : prefix_len + h_eval]
        denom_sum = float(np.sum(np.abs(y_true)))
        if denom_sum <= _EPS:
            continue
        total_actual += denom_sum
        # Local naive/mean baseline from prefix
        naive_val = float(y_pref[-1]) if y_pref.size > 0 else 0.0
        naive_abs_err += float(np.sum(np.abs(y_true - naive_val)))

        for arch in candidates:
            yhat_cv, _, _, _, _, _, _ = _project_archetype_from_donors(
                arch,
                y_pref,
                h_eval,
                others,
                seasonal_indices=seasonal_indices,
                kappa=kappa,
            )
            abs_err_by_arch[arch] += float(np.sum(np.abs(y_true - yhat_cv)))

    if total_actual <= _EPS:
        return "analog_transfer", 0.0

    wape_by_arch = {arch: err / total_actual for arch, err in abs_err_by_arch.items()}
    best_arch = min(candidates, key=lambda a: wape_by_arch[a])
    naive_wape = naive_abs_err / total_actual
    best_wape = wape_by_arch[best_arch]
    lift_pct = (
        100.0 * (naive_wape - best_wape) / max(naive_wape, _EPS) if naive_wape > _EPS else 0.0
    )
    return best_arch, round(float(lift_pct), 4)


def build_cold_start_donor_pool(
    panel_df: pd.DataFrame,
    cfg: RunConfig | None = None,
    *,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    freq: str = "D",
    min_obs: int | None = None,
    horizon: int | None = None,
    static_covariates: Sequence[str] = (),
    hierarchy_cols: Sequence[str] = (),
    text_cols: Sequence[str] | str | None = (),
    attribute_cols: Sequence[str] | str | None = (),
    embedding_col: str | None = None,
    oof_df: pd.DataFrame | None = None,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    apply_supersession: bool = True,
    max_lodo_donors: int = DEFAULT_MAX_LODO_DONORS,
) -> ColdStartDonorPool:
    """Build a `ColdStartDonorPool` from all mature series (`n_obs >= min_obs`) in ``panel_df``."""
    _ = (text_cols, attribute_cols, embedding_col)
    eff_ts_col = cfg.data.ts_id_col if cfg is not None else ts_id_col
    eff_date_col = cfg.data.date_col if cfg is not None else date_col
    eff_target_col = cfg.data.target_col if cfg is not None else target_col
    eff_freq = cfg.data.freq if cfg is not None else freq
    eff_min_obs = (
        int(min_obs)
        if min_obs is not None
        else (int(cfg.features.cold_start_min_obs) if cfg is not None else 14)
    )
    eff_horizon = (
        int(horizon) if horizon is not None else (int(cfg.data.horizon) if cfg is not None else 14)
    )

    stat_cols = list(static_covariates)
    if cfg is not None:
        for c in cfg.features.static_covariates:
            if c not in stat_cols:
                stat_cols.append(c)
    hier_cols = list(hierarchy_cols)
    if cfg is not None and cfg.hierarchy.enabled:
        for lvl in cfg.hierarchy.levels:
            for c in lvl:
                if c not in hier_cols:
                    hier_cols.append(c)

    m_per = max(1, seasonal_period(eff_freq))
    q_levels = tuple(sorted({round(float(q), 6) for q in quantiles} | {0.1, 0.5, 0.9}))

    if panel_df is None or panel_df.empty or eff_ts_col not in panel_df.columns:
        default_qs = {q: (q - 0.5) * 0.4 for q in q_levels}
        return ColdStartDonorPool(
            freq=eff_freq,
            seasonal_period=m_per,
            min_obs=eff_min_obs,
            donors=(),
            pooled_residual_quantiles=default_qs,
        )

    if apply_supersession and cfg is not None and cfg.features.supersession_map:
        panel_df = apply_supersession_map(
            panel_df,
            cfg.features.supersession_map,
            ts_id_col=eff_ts_col,
            date_col=eff_date_col,
            target_col=eff_target_col,
        )

    avail_cols = set(panel_df.columns) - {eff_ts_col, eff_date_col, eff_target_col}
    if not stat_cols and not hier_cols:
        # Auto-detect series-constant categorical/attribute columns in panel_df when not explicitly
        # passed so novice calls `cold_start_transfer_df(panel_df)` work with zero configuration.
        for cand_col in ("category", "brand", "region", "store", "department", "segment", "group"):
            if cand_col in avail_cols:
                stat_cols.append(cand_col)

    fallback_levels = _build_fallback_levels(stat_cols, hier_cols, avail_cols)

    # Index OOF residuals per ts_id if provided.
    oof_resid_by_id: dict[str, np.ndarray] = {}
    if (
        oof_df is not None
        and not oof_df.empty
        and eff_ts_col in oof_df.columns
        and "y_true" in oof_df.columns
    ):
        pred_c = "yhat_raw" if "yhat_raw" in oof_df.columns else "yhat"
        if pred_c in oof_df.columns:
            for raw_id, o_grp in oof_df.groupby(eff_ts_col, sort=False):
                r_vals = pd.to_numeric(o_grp["y_true"], errors="coerce").to_numpy(
                    dtype=float
                ) - pd.to_numeric(o_grp[pred_c], errors="coerce").to_numpy(dtype=float)
                r_vals = r_vals[np.isfinite(r_vals)]
                if r_vals.size > 0:
                    oof_resid_by_id[str(raw_id)] = r_vals

    donors: list[DonorProfile] = []
    all_scaled_resids: list[np.ndarray] = []

    for raw_id, grp in panel_df.groupby(eff_ts_col, sort=True):
        tid = str(raw_id)
        sub = grp.sort_values(eff_date_col) if eff_date_col in grp.columns else grp
        y_raw = (
            pd.to_numeric(sub[eff_target_col], errors="coerce").to_numpy(dtype=float)
            if eff_target_col in sub.columns
            else np.empty(0, dtype=float)
        )
        y_valid = y_raw[np.isfinite(y_raw)]
        n_obs = int(y_valid.size)
        if n_obs < eff_min_obs:
            continue

        y_pos = np.maximum(0.0, y_valid)
        n_nz = int(np.count_nonzero(y_pos > _EPS))
        mean_lvl = max(float(np.mean(y_pos)), _EPS)
        std_lvl = float(np.std(y_pos))
        cv_val = std_lvl / mean_lvl
        zero_sh = float(1.0 - (n_nz / max(1, n_obs)))
        x_idx = np.arange(n_obs, dtype=float)
        x_centered = x_idx - float(np.mean(x_idx))
        denom_x = float(np.sum(x_centered**2))
        slope_val = (
            float(np.sum(x_centered * (y_pos - mean_lvl)) / denom_x) if denom_x > _EPS else 0.0
        )

        s_indices = _extract_seasonal_indices(y_pos, m_per)
        launch_slice = y_pos[: min(n_obs, _MAX_TRAJECTORY_LEN)].copy()
        norm_traj = launch_slice / mean_lvl

        static_feats: dict[str, Any] = {}
        meta_cand_cols = [
            c for c in sub.columns if c not in {eff_ts_col, eff_date_col, eff_target_col}
        ]
        for col in dict.fromkeys([*stat_cols, *hier_cols, *meta_cand_cols]):
            if col in sub.columns:
                non_na = sub[col].dropna()
                if not non_na.empty:
                    static_feats[str(col)] = non_na.iloc[0]

        # Extract scale-normalized residuals (from OOF if available, else deseasonalized diff)
        if tid in oof_resid_by_id:
            scaled_res = oof_resid_by_id[tid] / mean_lvl
        else:
            deseas = np.array([y_pos[i] / s_indices[i % m_per] for i in range(n_obs)], dtype=float)
            if n_obs >= 4:
                smooth = pd.Series(deseas).rolling(window=min(5, n_obs), min_periods=1).mean()
                expected = np.array(
                    [float(smooth.iloc[max(0, i - 1)]) * s_indices[i % m_per] for i in range(n_obs)]
                )
                scaled_res = (y_pos - expected) / mean_lvl
            else:
                scaled_res = (y_pos - mean_lvl) / mean_lvl
        scaled_res = scaled_res[np.isfinite(scaled_res)]
        if scaled_res.size > 0:
            all_scaled_resids.append(scaled_res)
            res_qs = {float(q): float(np.quantile(scaled_res, q)) for q in q_levels}
        else:
            res_qs = {float(q): (float(q) - 0.5) * 0.4 for q in q_levels}

        _, bass_p = fit_bass_diffusion(launch_slice, eff_horizon, seasonal_indices=s_indices)
        _, weib_p = fit_weibull_lifecycle(launch_slice, eff_horizon, seasonal_indices=s_indices)
        _, arps_p = fit_arps_decline(launch_slice, eff_horizon, seasonal_indices=s_indices)

        donors.append(
            DonorProfile(
                ts_id=tid,
                n_obs=n_obs,
                n_nonzero=n_nz,
                mean_level=mean_lvl,
                std_level=std_lvl,
                cv=cv_val,
                zero_share=zero_sh,
                slope=slope_val,
                seasonal_indices=s_indices,
                normalized_trajectory=norm_traj,
                raw_launch_trajectory=launch_slice,
                static_features=static_feats,
                residual_quantiles=res_qs,
                bass_params=bass_p,
                weibull_params=weib_p,
                arps_params=arps_p,
            )
        )

    if all_scaled_resids:
        pooled_arr = np.concatenate(all_scaled_resids)
        pooled_qs = {float(q): float(np.quantile(pooled_arr, q)) for q in q_levels}
    else:
        pooled_qs = {float(q): (float(q) - 0.5) * 0.4 for q in q_levels}

    # Pre-compute LODO-CV archetype winner & Empirical-Bayes kappa per donor group
    group_archetypes: dict[str, str] = {}
    group_oof_lift: dict[str, float] = {}
    group_kappa: dict[str, float] = {}

    if donors:
        # Evaluate global group + each discovered attribute group
        grouped_donors: dict[str, list[DonorProfile]] = {"__global__": list(donors)}
        for level_cols in fallback_levels:
            if not level_cols:
                continue
            for d in donors:
                if all(col in d.static_features for col in level_cols):
                    g_key, _ = _format_donor_group(d.static_features, level_cols)
                    grouped_donors.setdefault(g_key, []).append(d)

        global_seasonal = np.mean(np.stack([d.seasonal_indices for d in donors], axis=0), axis=0)
        for g_key, g_list in grouped_donors.items():
            # Empirical-Bayes kappa = sigma^2_within / max(sigma^2_between, eps) clipped to [2, 12]
            means = np.array([d.mean_level for d in g_list], dtype=float)
            stds = np.array([d.std_level for d in g_list], dtype=float)
            var_between = float(np.var(means)) if means.size >= 2 else 0.0
            var_within = float(np.mean(stds**2))
            if var_between > _EPS and var_within > _EPS:
                kappa_g = float(np.clip(var_within / var_between, 2.0, 12.0))
            else:
                kappa_g = _DEFAULT_KAPPA
            group_kappa[g_key] = kappa_g

            arch_win, lift_val = _evaluate_lodo_cv(
                g_list,
                seasonal_indices=global_seasonal,
                horizon=eff_horizon,
                prefix_len=max(2, min(eff_min_obs // 2, 6)),
                kappa=kappa_g,
                max_lodo_donors=max_lodo_donors,
            )
            group_archetypes[g_key] = arch_win
            group_oof_lift[g_key] = lift_val

    return ColdStartDonorPool(
        freq=eff_freq,
        seasonal_period=m_per,
        min_obs=eff_min_obs,
        donors=tuple(donors),
        pooled_residual_quantiles=pooled_qs,
        attribute_hierarchy=fallback_levels,
        group_archetypes=group_archetypes,
        group_oof_lift_pct=group_oof_lift,
        group_kappa=group_kappa,
    )


build_fallback_levels = _build_fallback_levels
format_donor_group = _format_donor_group
match_donors_hierarchical = _match_donors_hierarchical
compute_donor_launch_similarity = _compute_donor_launch_similarity
project_archetype_from_donors = _project_archetype_from_donors
evaluate_lodo_cv = _evaluate_lodo_cv
