"""Inventory-aware stockout substitute recommendation and lead-lag emerging trend detection."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from .clustering_and_search import cluster_by_similarity_df
from .kernels import zscore as _zscore
from .multimodal import (
    DEFAULT_ATTR_CANDIDATE_COLS as _DEFAULT_ATTR_CANDIDATE_COLS,
)
from .multimodal import (
    DEFAULT_HIER_CANDIDATE_COLS as _DEFAULT_HIER_CANDIDATE_COLS,
)
from .multimodal import (
    DEFAULT_TEXT_CANDIDATE_COLS as _DEFAULT_TEXT_CANDIDATE_COLS,
)
from .multimodal import (
    extract_series_metadata as _extract_series_metadata,
)

if TYPE_CHECKING:
    from ..config_schema import RunConfig
from ..errors import get_logger
from .kernels import (
    extract_panel_series as _extract_panel_series,
)
from .lenses_trajectory import compute_optimal_lead_lag as _compute_optimal_lead_lag
from .multimodal import normalize_col_list as _normalize_col_list
from .pairwise_matrix import compute_similarity_matrix

_log = get_logger(__name__)


def _extract_inventory_snapshot(
    panel_df: pd.DataFrame,
    inventory_df: pd.DataFrame | None,
    series_ids: Sequence[str],
    series_map: Mapping[str, np.ndarray],
    *,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    on_hand_col: str = "on_hand",
    safety_stock_col: str = "safety_stock",
) -> tuple[dict[str, float], dict[str, str], bool]:
    """Return ``(available_units_map, stock_status_map, has_inventory_data)``."""
    src_df: pd.DataFrame | None = None
    if (
        inventory_df is not None
        and isinstance(inventory_df, pd.DataFrame)
        and not inventory_df.empty
    ):
        src_df = inventory_df
    elif isinstance(panel_df, pd.DataFrame) and not panel_df.empty:
        cand_inv_cols = {
            on_hand_col,
            safety_stock_col,
            "on_hand",
            "on_hand_units",
            "inventory_units",
            "current_inventory",
            "inventory",
            "available_units",
            "stock",
        }
        if any(c in panel_df.columns for c in cand_inv_cols):
            src_df = panel_df

    avail_map: dict[str, float] = {}
    status_map: dict[str, str] = {}
    if src_df is None or ts_id_col not in src_df.columns:
        for sid in series_ids:
            arr = series_map.get(sid, np.ones(1, dtype=np.float64))
            est_avail = round(max(10.0, float(np.mean(np.maximum(arr, 0.0))) * 7.0), 2)
            avail_map[sid] = est_avail
            status_map[sid] = "adequate_stock"
        return avail_map, status_map, False

    eff_oh_col: str | None = None
    for c in (
        on_hand_col,
        "on_hand",
        "on_hand_units",
        "inventory_units",
        "current_inventory",
        "inventory",
        "stock",
    ):
        if c in src_df.columns:
            eff_oh_col = c
            break
    eff_ss_col: str | None = None
    for c in (safety_stock_col, "safety_stock", "safety_stock_units", "min_stock"):
        if c in src_df.columns:
            eff_ss_col = c
            break
    has_direct_avail = "available_units" in src_df.columns

    work = src_df.sort_values(date_col) if date_col in src_df.columns else src_df
    latest_by_id: dict[str, pd.Series] = {}
    for raw_id, grp in work.groupby(ts_id_col, sort=False):
        latest_by_id[str(raw_id)] = grp.iloc[-1]

    for sid in series_ids:
        if sid not in latest_by_id:
            avail_map[sid] = 0.0
            status_map[sid] = "out_of_stock"
            continue
        row = latest_by_id[sid]
        ss_val = (
            float(pd.to_numeric(row[eff_ss_col], errors="coerce"))
            if (eff_ss_col is not None and pd.notna(row[eff_ss_col]))
            else 0.0
        )
        if not math.isfinite(ss_val):
            ss_val = 0.0

        if eff_oh_col is not None and pd.notna(row[eff_oh_col]):
            oh_val = float(pd.to_numeric(row[eff_oh_col], errors="coerce"))
            if not math.isfinite(oh_val):
                oh_val = 0.0
            avail_val = oh_val - ss_val
        elif has_direct_avail and pd.notna(row["available_units"]):
            avail_val = float(pd.to_numeric(row["available_units"], errors="coerce"))
            if not math.isfinite(avail_val):
                avail_val = 0.0
            oh_val = max(0.0, avail_val + ss_val)
        else:
            oh_val = 0.0
            avail_val = 0.0

        if oh_val <= 0.0 or (avail_val <= 0.0 and ss_val <= 0.0):
            st = "out_of_stock"
        elif avail_val <= 0.0:
            st = "low_stock_risk"
        elif avail_val >= max(0.5 * max(ss_val, 0.0), 10.0):
            st = "in_stock_surplus"
        else:
            st = "adequate_stock"
        avail_map[sid] = round(float(avail_val), 4)
        status_map[sid] = st

    return avail_map, status_map, True


def recommend_substitutes_df(
    panel_df: pd.DataFrame,
    inventory_df: pd.DataFrame | None = None,
    *,
    query_ts_id: str | Sequence[str] | None = None,
    top_k: int = 5,
    text_cols: Sequence[str] | str | None = None,
    embedding_col: str | None = None,
    attribute_cols: Sequence[str] | None = None,
    hierarchy_cols: Sequence[str] | None = None,
    within_hierarchy_level: str | Sequence[str] | None = None,
    require_in_stock: bool = True,
    exclude_out_of_stock: bool | None = None,
    on_hand_col: str = "on_hand",
    inventory_col: str | None = None,
    safety_stock_col: str = "safety_stock",
    method: str = "hybrid",
    semantic_weight: float | Literal["auto"] = "auto",
    hierarchy_weight: float | Literal["auto"] = "auto",
    cfg: RunConfig | None = None,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    **kwargs: Any,
) -> pd.DataFrame:
    """Recommend top-:math:`K` in-stock retail assortment substitutes combining semantic/attribute
    similarity, Wu-Palmer hierarchy LCA proximity, behavioral trajectory similarity, and inventory
    availability surplus."""
    eff_require_in_stock = (
        bool(exclude_out_of_stock) if exclude_out_of_stock is not None else bool(require_in_stock)
    )
    eff_on_hand_col = str(inventory_col) if inventory_col is not None else on_hand_col
    out_cols = [
        "query_ts_id",
        "substitute_ts_id",
        "rank",
        "substitution_score",
        "similarity_score",
        "semantic_sim",
        "hierarchy_sim",
        "available_units",
        "stock_status",
        "substitution_rationale",
    ]
    series_ids, series_map = _extract_panel_series(
        panel_df, cfg=cfg, ts_id_col=ts_id_col, date_col=date_col, target_col=target_col
    )
    if len(series_ids) <= 1:
        return pd.DataFrame(columns=out_cols)

    meta_df = _extract_series_metadata(panel_df, series_ids, cfg=cfg, ts_id_col=ts_id_col)
    avail_cols = list(meta_df.columns)

    eff_text_cols = (
        _normalize_col_list(text_cols, avail_cols)
        if text_cols is not None
        else [c for c in _DEFAULT_TEXT_CANDIDATE_COLS if c in avail_cols]
    )
    eff_attr_cols = (
        _normalize_col_list(attribute_cols, avail_cols)
        if attribute_cols is not None
        else [c for c in _DEFAULT_ATTR_CANDIDATE_COLS if c in avail_cols]
    )
    if hierarchy_cols is not None:
        eff_hier_cols = _normalize_col_list(hierarchy_cols, avail_cols)
    elif cfg is not None and cfg.hierarchy.levels:
        eff_hier_cols = _normalize_col_list(
            [c for lvl in cfg.hierarchy.levels for c in lvl], avail_cols
        )
    else:
        eff_hier_cols = [c for c in _DEFAULT_HIER_CANDIDATE_COLS if c in avail_cols]

    within_cols = _normalize_col_list(within_hierarchy_level, avail_cols)

    sim_res = compute_similarity_matrix(
        panel_df,
        cfg=cfg,
        method=method,
        top_k=len(series_ids),
        text_cols=eff_text_cols or None,
        embedding_col=embedding_col,
        attribute_cols=eff_attr_cols or None,
        hierarchy_cols=eff_hier_cols or None,
        within_hierarchy_level=within_hierarchy_level,
        semantic_weight=semantic_weight,
        hierarchy_weight=hierarchy_weight,
        ts_id_col=ts_id_col,
        date_col=date_col,
        target_col=target_col,
        **kwargs,
    )
    has_sem = bool(sim_res.diagnostics.get("has_semantic_similarity", False))
    has_hier = bool(sim_res.diagnostics.get("has_hierarchy_similarity", False))

    avail_map, status_map, has_inv = _extract_inventory_snapshot(
        panel_df,
        inventory_df,
        series_ids,
        series_map,
        ts_id_col=ts_id_col,
        date_col=date_col,
        on_hand_col=eff_on_hand_col,
        safety_stock_col=safety_stock_col,
    )

    if query_ts_id is None:
        queries = list(series_ids)
    elif isinstance(query_ts_id, str):
        if str(query_ts_id) not in series_map:
            raise ValueError(
                f"query_ts_id {query_ts_id!r} not found in panel series {series_ids[:10]}."
            )
        queries = [str(query_ts_id)]
    else:
        queries = [str(q) for q in query_ts_id if str(q) in series_map]

    pairs_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for row in sim_res.pairs_df.to_dict(orient="records"):
        pairs_lookup[(str(row["ts_id"]), str(row["neighbor_ts_id"]))] = {
            str(k): v for k, v in row.items()
        }

    pos_avails = [max(0.0, v) for v in avail_map.values() if v > 0.0]
    max_pos_avail = max(pos_avails) if pos_avails else 1.0
    eff_k = max(1, int(top_k))

    rows: list[dict[str, Any]] = []
    for q_id in queries:
        candidates: list[tuple[float, str, dict[str, Any]]] = []
        for cand_id in series_ids:
            if cand_id == q_id:
                continue
            if within_cols:
                same_scope = all(
                    str(meta_df.loc[q_id, c]).strip().lower()
                    == str(meta_df.loc[cand_id, c]).strip().lower()
                    for c in within_cols
                )
                if not same_scope:
                    continue

            c_status = status_map.get(cand_id, "adequate_stock")
            c_avail = float(avail_map.get(cand_id, 0.0))
            if has_inv and eff_require_in_stock and (c_status == "out_of_stock" or c_avail <= 0.0):
                continue

            p_info = pairs_lookup.get((q_id, cand_id))
            if p_info is None:
                continue

            sim_score = float(p_info["similarity_score"])
            sem_sim = float(p_info["semantic_sim"])
            hier_sim = float(p_info["hierarchy_sim"])
            behav_sim = (
                0.30 * float(p_info["physics_sim"])
                + 0.25 * float(p_info["spectral_sim"])
                + 0.25 * float(p_info["shape_sim"])
                + 0.20 * float(p_info["structural_sim"])
            )

            if has_inv:
                if c_avail <= 0.0 or c_status == "out_of_stock":
                    inv_bonus = 0.0
                else:
                    norm_av = float(np.clip(c_avail / max(max_pos_avail, 1.0), 0.0, 1.0))
                    inv_bonus = (
                        0.50 + 0.50 * norm_av
                        if c_status == "in_stock_surplus"
                        else 0.35 + 0.45 * norm_av
                    )
            else:
                inv_bonus = sim_score

            if has_inv and (c_avail <= 0.0 or c_status == "out_of_stock"):
                sub_score = 0.0
            elif has_sem and has_hier:
                sub_score = 0.40 * sem_sim + 0.25 * hier_sim + 0.20 * behav_sim + 0.15 * inv_bonus
                if sem_sim < 0.12 and hier_sim < 0.15:
                    sub_score *= 0.35
            elif has_sem:
                sub_score = 0.55 * sem_sim + 0.30 * behav_sim + 0.15 * inv_bonus
                if sem_sim < 0.10:
                    sub_score *= 0.50
            elif has_hier:
                sub_score = 0.45 * hier_sim + 0.40 * behav_sim + 0.15 * inv_bonus
                if hier_sim < 0.10:
                    sub_score *= 0.50
            else:
                sub_score = 0.85 * sim_score + 0.15 * inv_bonus

            sub_score = float(np.clip(sub_score, 0.0, 1.0))
            rationale_parts: list[str] = []
            if has_sem:
                rationale_parts.append(f"semantic_sim={sem_sim:.2f}")
            if has_hier:
                rationale_parts.append(f"hierarchy_sim={hier_sim:.2f}")
            rationale_parts.append(f"trajectory_sim={behav_sim:.2f}")
            rationale_parts.append(f"stock={c_status} (available_units={c_avail:.1f})")
            rationale = f"Substitute {cand_id} for {q_id}: " + ", ".join(rationale_parts)

            candidates.append(
                (
                    sub_score,
                    cand_id,
                    {
                        "query_ts_id": q_id,
                        "substitute_ts_id": cand_id,
                        "substitution_score": round(sub_score, 6),
                        "similarity_score": round(sim_score, 6),
                        "semantic_sim": round(sem_sim, 6),
                        "hierarchy_sim": round(hier_sim, 6),
                        "available_units": round(c_avail, 4),
                        "stock_status": c_status,
                        "substitution_rationale": rationale,
                    },
                )
            )

        candidates.sort(key=lambda item: (-item[0], item[1]))
        for rank_idx, (_, _, info) in enumerate(candidates[:eff_k], start=1):
            row_out = dict(info)
            row_out["rank"] = rank_idx
            rows.append(row_out)

    return pd.DataFrame(rows, columns=out_cols)


# ---------------------------------------------------------------------------
# Public Function 7: detect_emerging_trends_df (Emerging Trend Breakout Sensing)
# ---------------------------------------------------------------------------


def detect_emerging_trends_df(
    panel_df: pd.DataFrame,
    *,
    window: int = 14,
    recent_window: int | None = None,
    baseline_window: int | None = None,
    top_k_related: int = 3,
    text_cols: Sequence[str] | str | None = None,
    embedding_col: str | None = None,
    attribute_cols: Sequence[str] | None = None,
    hierarchy_cols: Sequence[str] | None = None,
    max_lag: int = 7,
    method: str = "hybrid",
    cfg: RunConfig | None = None,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    **kwargs: Any,
) -> pd.DataFrame:
    """Detect emerging trend breakouts, kinematic velocity/acceleration (:math:`\\dot{y},
    \\ddot{y}`), directed Kuramoto/cross-correlation lead-lag bellwether leaders
    (:math:`\\tau_{i \\to j}^*`), and lagging co-promotion candidates."""
    eff_window = int(recent_window) if recent_window is not None else int(window)
    out_cols = [
        "ts_id",
        "trend_score",
        "trend_regime",
        "recent_velocity",
        "recent_acceleration",
        "breakout_zscore",
        "hurst_exp",
        "similarity_cluster_id",
        "leading_bellwether_ts_id",
        "lag_behind_leader",
        "co_promote_candidates",
        "recommended_merchandising_action",
    ]
    series_ids, series_map = _extract_panel_series(
        panel_df, cfg=cfg, ts_id_col=ts_id_col, date_col=date_col, target_col=target_col
    )
    if not series_ids:
        return pd.DataFrame(columns=out_cols)

    meta_df = _extract_series_metadata(panel_df, series_ids, cfg=cfg, ts_id_col=ts_id_col)
    avail_cols = list(meta_df.columns)
    eff_text_cols = (
        _normalize_col_list(text_cols, avail_cols)
        if text_cols is not None
        else [c for c in _DEFAULT_TEXT_CANDIDATE_COLS if c in avail_cols]
    )
    eff_attr_cols = (
        _normalize_col_list(attribute_cols, avail_cols)
        if attribute_cols is not None
        else [c for c in _DEFAULT_ATTR_CANDIDATE_COLS if c in avail_cols]
    )
    if hierarchy_cols is not None:
        eff_hier_cols = _normalize_col_list(hierarchy_cols, avail_cols)
    elif cfg is not None and cfg.hierarchy.levels:
        eff_hier_cols = _normalize_col_list(
            [c for lvl in cfg.hierarchy.levels for c in lvl], avail_cols
        )
    else:
        eff_hier_cols = [c for c in _DEFAULT_HIER_CANDIDATE_COLS if c in avail_cols]

    eff_max_lag = max(1, int(max_lag))
    sim_res = compute_similarity_matrix(
        panel_df,
        cfg=cfg,
        method=method,
        top_k=len(series_ids),
        max_lag=eff_max_lag,
        text_cols=eff_text_cols or None,
        embedding_col=embedding_col,
        attribute_cols=eff_attr_cols or None,
        hierarchy_cols=eff_hier_cols or None,
        ts_id_col=ts_id_col,
        date_col=date_col,
        target_col=target_col,
        **kwargs,
    )
    clusters_df = cluster_by_similarity_df(
        panel_df,
        cfg=cfg,
        method=method,
        similarity_result=sim_res,
    )
    cluster_by_id = dict(
        zip(
            clusters_df["ts_id"].astype(str),
            clusters_df["similarity_cluster_id"].astype(str),
            strict=False,
        )
    )
    hurst_by_id = dict(
        zip(
            sim_res.embeddings_df["ts_id"].astype(str),
            sim_res.embeddings_df["hurst_exp"].astype(float),
            strict=False,
        )
    )

    kinematics_by_id: dict[str, dict[str, Any]] = {}
    for sid in series_ids:
        y = series_map[sid]
        t_len = int(y.size)
        w = min(max(3, eff_window), t_len)
        y_rec = y[-w:]
        y_prior = y[:-w] if t_len > w + 2 else y[: max(2, t_len // 2)]
        if baseline_window is not None and y_prior.size > max(2, int(baseline_window)):
            y_prior = y_prior[-int(baseline_window) :]

        mu_prior = float(np.mean(y_prior)) if y_prior.size > 0 else float(np.mean(y))
        sd_prior = float(np.std(y_prior)) if y_prior.size > 1 else 0.0
        scale_base = max(abs(mu_prior), float(np.mean(np.abs(y))), 1e-6)
        denom_sd = max(sd_prior, 0.05 * abs(mu_prior), 1e-6)

        y_rec_norm = y_rec / scale_base
        t_grid = np.arange(w, dtype=np.float64)
        t_centered = t_grid - float(np.mean(t_grid))
        t_ss = float(np.dot(t_centered, t_centered))
        vel = (
            float(np.dot(t_centered, y_rec_norm - np.mean(y_rec_norm)) / t_ss)
            if t_ss > 1e-12
            else 0.0
        )

        if w >= 4:
            half = w // 2
            y1 = y_rec_norm[: max(2, half)]
            y2 = y_rec_norm[half:]
            t1 = np.arange(y1.size, dtype=np.float64)
            t1 -= float(np.mean(t1))
            v1 = float(np.dot(t1, y1 - np.mean(y1)) / max(float(np.dot(t1, t1)), 1e-12))
            t2 = np.arange(y2.size, dtype=np.float64)
            t2 -= float(np.mean(t2))
            v2 = float(np.dot(t2, y2 - np.mean(y2)) / max(float(np.dot(t2, t2)), 1e-12))
            d2_mean = float(np.mean(np.diff(y_rec_norm, n=2)))
            acc = 0.60 * ((v2 - v1) / max(1.0, float(half))) + 0.40 * d2_mean
        elif w == 3:
            acc = float(y_rec_norm[2] - 2.0 * y_rec_norm[1] + y_rec_norm[0])
        else:
            acc = 0.0

        tail_len = max(3, w // 2)
        rec_level = 0.65 * float(np.mean(y_rec[-tail_len:])) + 0.35 * float(np.mean(y_rec))
        z_break = (rec_level - mu_prior) / denom_sd
        hurst_val = float(hurst_by_id.get(sid, 0.5))

        z_pos = max(0.0, z_break) / 3.0
        v_pos = max(0.0, vel * 15.0)
        a_pos = max(0.0, acc * 25.0)
        h_pos = max(0.0, hurst_val - 0.5)
        raw_strength = 0.45 * z_pos + 0.30 * v_pos + 0.15 * a_pos + 0.10 * h_pos
        if z_break < 0.0 and vel < 0.0:
            t_score = float(np.clip(0.15 * math.exp(0.5 * z_break), 0.0, 0.25))
        else:
            t_score = float(np.clip(1.0 - math.exp(-1.5 * raw_strength), 0.0, 1.0))

        if (z_break >= 1.5 and vel > 0.005 and acc >= -0.005) or (z_break >= 2.2 and vel > 0.01):
            regime = "accelerating_breakout"
        elif z_break >= 0.8 and vel > 0.002:
            regime = "steady_growth" if acc >= -0.01 else "maturing_plateau"
        elif z_break >= 1.0 and vel <= 0.002:
            regime = "maturing_plateau"
        elif vel < -0.008 and z_break < -0.8:
            regime = "declining"
        else:
            regime = "stable"

        kinematics_by_id[sid] = {
            "trend_score": t_score,
            "trend_regime": regime,
            "recent_velocity": vel,
            "recent_acceleration": acc,
            "breakout_zscore": z_break,
            "hurst_exp": hurst_val,
        }

    # Build pair lookup and evaluate directed lead-lag (including prior-window lag when a leader
    # has just surged in the recent window ahead of its follower).
    pairs_by_src: dict[str, list[dict[str, Any]]] = {sid: [] for sid in series_ids}
    pair_map: dict[tuple[str, str], dict[str, Any]] = {}
    for row in sim_res.pairs_df.to_dict(orient="records"):
        sa = str(row["ts_id"])
        sb = str(row["neighbor_ts_id"])
        r_copy = {str(k): v for k, v in row.items()}
        pairs_by_src.setdefault(sa, []).append(r_copy)
        pair_map[(sa, sb)] = r_copy

    leader_for_id: dict[str, tuple[str, int]] = {}
    followers_by_leader: dict[str, list[str]] = {sid: [] for sid in series_ids}

    for sid_i in series_ids:
        yi = series_map[sid_i]
        best_leader = ""
        best_lag = 0
        best_leader_score = -1.0
        for sid_j in series_ids:
            if sid_j == sid_i:
                continue
            kj = kinematics_by_id[sid_j]
            if kj["trend_regime"] not in ("accelerating_breakout", "steady_growth"):
                continue
            p_ji = pair_map.get((sid_j, sid_i))
            sim_ji = float(p_ji["similarity_score"]) if p_ji is not None else 0.0
            opt_lag = int(p_ji["optimal_lag"]) if p_ji is not None else 0
            lag_corr = float(p_ji["lag_correlation"]) if p_ji is not None else 0.0

            # Also check pre-breakout / detrended lag if leader surged ahead of follower at the tail
            if opt_lag <= 0 or lag_corr < 0.45:
                yj = series_map[sid_j]
                zj, _, _, fj = _zscore(yj)
                zi, _, _, fi = _zscore(yi)
                alt_lag, alt_corr = _compute_optimal_lead_lag(zj, zi, fj, fi, max_lag=eff_max_lag)
                if alt_lag > 0 and alt_corr > lag_corr:
                    opt_lag, lag_corr = alt_lag, alt_corr
                if (opt_lag <= 0 or lag_corr < 0.45) and min(yj.size, yi.size) > eff_window + 6:
                    cut = max(6, int(eff_window) // 2)
                    zj_p, _, _, fjp = _zscore(yj[:-cut])
                    zi_p, _, _, fip = _zscore(yi[:-cut])
                    p_lag, p_corr = _compute_optimal_lead_lag(
                        zj_p, zi_p, fjp, fip, max_lag=eff_max_lag
                    )
                    if p_lag > 0 and p_corr >= 0.50:
                        opt_lag, lag_corr = p_lag, p_corr

            if (
                opt_lag > 0
                and lag_corr >= 0.45
                and sim_ji >= 0.25
                and (
                    kj["trend_score"] > kinematics_by_id[sid_i]["trend_score"] - 0.05
                    or kj["breakout_zscore"] >= kinematics_by_id[sid_i]["breakout_zscore"]
                )
            ):
                cand_rank_score = float(kj["trend_score"]) * 0.6 + lag_corr * 0.4
                if cand_rank_score > best_leader_score:
                    best_leader_score = cand_rank_score
                    best_leader = sid_j
                    best_lag = int(opt_lag)

        if best_leader and best_lag > 0:
            leader_for_id[sid_i] = (best_leader, best_lag)
            followers_by_leader.setdefault(best_leader, []).append(sid_i)

    eff_k_rel = max(1, int(top_k_related))
    rows_out: list[dict[str, Any]] = []
    for sid in series_ids:
        k_info = kinematics_by_id[sid]
        regime = str(k_info["trend_regime"])
        leader_id, lag_steps = leader_for_id.get(sid, ("", 0))
        own_followers = followers_by_leader.get(sid, [])

        if not leader_id and regime in ("accelerating_breakout", "steady_growth"):
            leader_id = sid
            lag_steps = 0

        # Build co_promote_candidates prioritizing lagging followers and top similarity twins
        rel_ids: list[str] = []
        for f_sid in own_followers:
            if f_sid != sid and f_sid not in rel_ids:
                rel_ids.append(f_sid)
        for p_row in pairs_by_src.get(sid, []):
            nbr = str(p_row["neighbor_ts_id"])
            if nbr != sid and nbr not in rel_ids:
                rel_ids.append(nbr)
            if len(rel_ids) >= eff_k_rel:
                break
        co_promote_str = ",".join(rel_ids[:eff_k_rel])

        if lag_steps > 0 and leader_id and leader_id != sid:
            action = "co_promote_lagging_twin"
        elif regime == "accelerating_breakout":
            if own_followers or float(k_info["breakout_zscore"]) < 6.0:
                action = "promote_trend_leader"
            else:
                action = "replenish_breakout_risk"
        elif regime == "steady_growth":
            action = "promote_trend_leader"
        elif regime == "declining":
            action = "clearance_candidate"
        else:
            action = "hold_baseline"

        rows_out.append(
            {
                "ts_id": sid,
                "trend_score": round(float(k_info["trend_score"]), 6),
                "trend_regime": regime,
                "recent_velocity": round(float(k_info["recent_velocity"]), 6),
                "recent_acceleration": round(float(k_info["recent_acceleration"]), 6),
                "breakout_zscore": round(float(k_info["breakout_zscore"]), 6),
                "hurst_exp": round(float(k_info["hurst_exp"]), 6),
                "similarity_cluster_id": cluster_by_id.get(sid, "cluster_0"),
                "leading_bellwether_ts_id": leader_id,
                "lag_behind_leader": int(lag_steps),
                "co_promote_candidates": co_promote_str,
                "recommended_merchandising_action": action,
            }
        )

    out_df = pd.DataFrame(rows_out, columns=out_cols)
    return out_df.sort_values(
        ["trend_score", "breakout_zscore", "ts_id"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)


extract_inventory_snapshot = _extract_inventory_snapshot
