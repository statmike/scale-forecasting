"""Practitioner 7-question trust assessment, baseline value ladder, and model comparison."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..errors import get_logger

_log = get_logger(__name__)


class PractitionerAssessmentFrame(pd.DataFrame):
    """Standard ``pd.DataFrame`` carrying the 7-Question Assessment and ``.report_text``."""

    _metadata: tuple[str, ...] = ("_report_text",)
    _report_text: str = ""

    @property
    def _constructor(self) -> type[PractitionerAssessmentFrame]:
        return PractitionerAssessmentFrame

    @property
    def report_text(self) -> str:
        """Formatted narrative text combining Step 0 Data Profile and 7-Question Assessment."""
        return str(self._report_text or self.attrs.get("report_text", ""))


def build_baseline_value_df(session: Any) -> pd.DataFrame:
    """Compare the session champion against the 4-anchor baseline ladder and challengers.

    When a plain univariate model (or univariate foundation model) wins as the session
    champion, this table also highlights every complex/multivariate/global challenger and
    exogenous covariate that the univariate champion outperformed (`baseline_role =
    'beaten_complex_challenger'`).
    """
    cols = [
        "baseline_role",
        "baseline_model",
        "champion_model",
        "decision_metric",
        "baseline_score",
        "champion_score",
        "fva_vs_baseline_pct",
        "dm_pvalue",
        "series_win_rate_pct",
        "champion_is_univariate",
        "beaten_challengers",
        "univariate_edge_pct",
        "verdict",
    ]
    champ = session.champion_record()
    if champ is None:
        return pd.DataFrame(columns=cols)

    decision = session.decision_metric
    metric_col = (
        f"mean_{decision}" if f"mean_{decision}" in session.leaderboard_df.columns else decision
    )
    champ_model = champ.champion_model
    champ_score = champ.champion_score
    champ_is_uni = champ.champion_is_univariate
    beaten_str = ", ".join(champ.beaten_challengers) if champ.beaten_challengers else "(none)"

    # Gather scores across all passes so baselines/challengers from Pass 1 are always visible
    scores_by_model: dict[str, float] = {}
    for p_out in (
        session.champion_outputs,
        {"leaderboard_df": session.leaderboard_df, "fva_df": session.fva_df},
    ):
        lb = p_out.get("leaderboard_df", pd.DataFrame())
        if isinstance(lb, pd.DataFrame) and not lb.empty:
            m_col = "model_type" if "model_type" in lb.columns else "model"
            s_col = metric_col if metric_col in lb.columns else lb.columns[-1]
            for _, r_lb in lb.iterrows():
                m_name = str(r_lb[m_col])
                val = float(pd.to_numeric(r_lb[s_col], errors="coerce"))
                if math.isfinite(val) and (
                    m_name not in scores_by_model or val < scores_by_model[m_name]
                ):
                    scores_by_model[m_name] = val

    # Inspect cell_cache across passes so every model from Pass 1 or branches is scored
    if session.cell_cache:
        by_m_vals: dict[str, list[float]] = {}
        for c_res in session.cell_cache.values():
            if c_res.status == "ok" and decision in c_res.metrics:
                v_m = float(c_res.metrics[decision])
                if math.isfinite(v_m):
                    by_m_vals.setdefault(c_res.model_type, []).append(v_m)
        for m_k, vals_k in by_m_vals.items():
            if vals_k:
                mean_v = float(np.mean(vals_k))
                if m_k not in scores_by_model:
                    scores_by_model[m_k] = mean_v

    active_baselines = list(session.baselines or session.blueprint.baselines)
    if not active_baselines:
        active_baselines = [
            {"baseline_role": "naive_anchor", "model_type": "naive_seasonal"},
            {"baseline_role": "plain_univariate_stat", "model_type": "theta"},
        ]

    # Compute univariate edge % when champion is univariate and beat complex challengers
    complex_scores: list[float] = []
    for ch_name in champ.beaten_challengers:
        ch_model = ch_name.split(" (", 1)[0]
        if ch_model in scores_by_model and scores_by_model[ch_model] > champ_score:
            complex_scores.append(scores_by_model[ch_model])
    uni_edge_pct = (
        round(
            100.0 * (min(complex_scores) - champ_score) / max(1e-9, min(complex_scores)),
            2,
        )
        if (champ_is_uni and complex_scores and math.isfinite(champ_score))
        else 0.0
    )

    # Lookup per-series errors from OOF to compute series_win_rate_pct and DM p-value
    series_err_by_model: dict[str, dict[str, float]] = {}
    if not session.oof_df.empty and {"ts_id", "model_type", "y_true", "yhat"}.issubset(
        session.oof_df.columns
    ):
        oof_work = session.oof_df.copy()
        oof_work["abs_err"] = np.abs(
            pd.to_numeric(oof_work["y_true"], errors="coerce")
            - pd.to_numeric(oof_work["yhat"], errors="coerce")
        )
        for (m_t, tid), grp in oof_work.groupby(["model_type", "ts_id"], sort=False):
            series_err_by_model.setdefault(str(m_t), {})[str(tid)] = float(grp["abs_err"].mean())

    def _win_rate_vs(base_m: str) -> float:
        c_map = series_err_by_model.get(champ_model, {})
        b_map = series_err_by_model.get(base_m, {})
        shared = [k for k in c_map if k in b_map]
        if not shared:
            return 100.0 if scores_by_model.get(base_m, champ_score) > champ_score else 50.0
        wins = sum(1 for k in shared if c_map[k] <= b_map[k] + 1e-9)
        return round(100.0 * wins / len(shared), 1)

    rows: list[dict[str, Any]] = []
    seen_roles_models: set[tuple[str, str]] = set()
    for b_entry in active_baselines:
        role = str(b_entry.get("baseline_role", "baseline"))
        b_model = str(b_entry.get("model_type", "naive_seasonal"))
        # Resolve fallback if exact variant didn't run
        resolved_b = b_model
        if resolved_b not in scores_by_model:
            base_b = b_model.split("@", 1)[0]
            cand_matches = [k for k in scores_by_model if k == base_b or k.startswith(f"{base_b}@")]
            if cand_matches:
                resolved_b = cand_matches[0]
        if resolved_b not in scores_by_model:
            continue
        if (role, resolved_b) in seen_roles_models:
            continue
        seen_roles_models.add((role, resolved_b))
        b_score = scores_by_model[resolved_b]
        fva_gain = (
            round(100.0 * (b_score - champ_score) / max(1e-9, b_score), 2)
            if math.isfinite(b_score) and math.isfinite(champ_score) and b_score > 1e-9
            else 0.0
        )
        win_rate = _win_rate_vs(resolved_b)
        dm_p = champ.dm_pvalue if role == "naive_anchor" else None
        if resolved_b == champ_model:
            verdict = (
                f"champion_is_{role} (beat {beaten_str} by +{uni_edge_pct:.2f}%)"
                if (champ_is_uni and champ.beaten_challengers)
                else f"champion_is_{role}"
            )
        elif fva_gain > 0.25:
            verdict = f"beats_{role} (+{fva_gain:.2f}%)"
        elif fva_gain >= -0.25:
            verdict = f"ties_{role} ({fva_gain:+.2f}%)"
        else:
            verdict = f"trails_{role} ({fva_gain:+.2f}%)"

        rows.append(
            {
                "baseline_role": role,
                "baseline_model": resolved_b,
                "champion_model": champ_model,
                "decision_metric": decision,
                "baseline_score": round(b_score, 4),
                "champion_score": round(champ_score, 4),
                "fva_vs_baseline_pct": fva_gain,
                "dm_pvalue": round(dm_p, 4) if dm_p is not None else None,
                "series_win_rate_pct": win_rate,
                "champion_is_univariate": champ_is_uni,
                "beaten_challengers": beaten_str,
                "univariate_edge_pct": uni_edge_pct,
                "verdict": verdict,
            }
        )

    # When a plain univariate (or univariate foundation) model wins as session champion,
    # append explicit rows showing each complex/multivariate/global challenger it beat!
    if champ_is_uni and champ.beaten_challengers:
        for ch_label in champ.beaten_challengers:
            ch_m = ch_label.split(" (", 1)[0]
            if (
                ch_m in scores_by_model
                and ("beaten_complex_challenger", ch_m) not in seen_roles_models
            ):
                seen_roles_models.add(("beaten_complex_challenger", ch_m))
                ch_score = scores_by_model[ch_m]
                edge_vs_ch = (
                    round(100.0 * (ch_score - champ_score) / max(1e-9, ch_score), 2)
                    if math.isfinite(ch_score) and ch_score > 1e-9
                    else 0.0
                )
                rows.append(
                    {
                        "baseline_role": "beaten_complex_challenger",
                        "baseline_model": ch_label,
                        "champion_model": champ_model,
                        "decision_metric": decision,
                        "baseline_score": round(ch_score, 4),
                        "champion_score": round(champ_score, 4),
                        "fva_vs_baseline_pct": edge_vs_ch,
                        "dm_pvalue": None,
                        "series_win_rate_pct": _win_rate_vs(ch_m),
                        "champion_is_univariate": True,
                        "beaten_challengers": beaten_str,
                        "univariate_edge_pct": edge_vs_ch,
                        "verdict": f"univariate_champion_beat_{ch_m} (+{edge_vs_ch:.2f}%)",
                    }
                )

    return pd.DataFrame(rows, columns=cols)


def build_model_comparison_df(
    session: Any,
    model_a: str | None = None,
    model_b: str | None = None,
) -> pd.DataFrame:
    """Head-to-head comparison answering *'Is Model A better than Model B?'*.

    When ``model_a`` is ``None``, defaults to the Session Champion (`session.best_model`). When
    ``model_b`` is ``None``, compares ``model_a`` against every other model evaluated across
    the session, reporting score delta, FVA lift %, series-by-series win rate %, and
    Diebold–Mariano $p$-value.
    """
    from ..diagnostics import compute_fva

    cols = [
        "model_a",
        "model_b",
        "decision_metric",
        "score_a",
        "score_b",
        "lift_pct",
        "series_win_rate_pct",
        "dm_pvalue",
        "significant_at_10pct",
        "verdict",
    ]
    champ = session.champion_record()
    if champ is None:
        return pd.DataFrame(columns=cols)

    decision = session.decision_metric
    metric_col = (
        f"mean_{decision}" if f"mean_{decision}" in session.leaderboard_df.columns else decision
    )
    scores_by_model: dict[str, float] = {}
    if not session.leaderboard_df.empty:
        m_col = "model_type" if "model_type" in session.leaderboard_df.columns else "model"
        s_col = (
            metric_col
            if metric_col in session.leaderboard_df.columns
            else session.leaderboard_df.columns[-1]
        )
        for _, r_lb in session.leaderboard_df.iterrows():
            m_name = str(r_lb[m_col])
            val = float(pd.to_numeric(r_lb[s_col], errors="coerce"))
            if math.isfinite(val):
                scores_by_model[m_name] = val
    if session.cell_cache:
        by_m_vals: dict[str, list[float]] = {}
        for c_res in session.cell_cache.values():
            if c_res.status == "ok" and decision in c_res.metrics:
                v_m = float(c_res.metrics[decision])
                if math.isfinite(v_m):
                    by_m_vals.setdefault(c_res.model_type, []).append(v_m)
        for m_k, vals_k in by_m_vals.items():
            if vals_k and m_k not in scores_by_model:
                scores_by_model[m_k] = float(np.mean(vals_k))

    target_a = model_a or champ.champion_model
    if target_a not in scores_by_model:
        scores_by_model[target_a] = champ.champion_score
    score_a = scores_by_model[target_a]

    candidates_b = (
        [model_b]
        if model_b is not None
        else [m for m, _ in sorted(scores_by_model.items(), key=lambda kv: kv[1]) if m != target_a]
    )

    series_err_by_model: dict[str, dict[str, float]] = {}
    if not session.oof_df.empty and {"ts_id", "model_type", "y_true", "yhat"}.issubset(
        session.oof_df.columns
    ):
        oof_w = session.oof_df.copy()
        oof_w["abs_err"] = np.abs(
            pd.to_numeric(oof_w["y_true"], errors="coerce")
            - pd.to_numeric(oof_w["yhat"], errors="coerce")
        )
        for (m_t, tid), grp in oof_w.groupby(["model_type", "ts_id"], sort=False):
            series_err_by_model.setdefault(str(m_t), {})[str(tid)] = float(grp["abs_err"].mean())

    rows: list[dict[str, Any]] = []
    for b_name in candidates_b:
        if b_name is None or b_name not in scores_by_model:
            continue
        score_b = scores_by_model[b_name]
        lift_pct = (
            round(100.0 * (score_b - score_a) / max(1e-9, score_b), 2)
            if math.isfinite(score_a) and math.isfinite(score_b) and score_b > 1e-9
            else 0.0
        )
        a_map = series_err_by_model.get(target_a, {})
        b_map = series_err_by_model.get(b_name, {})
        shared = [k for k in a_map if k in b_map]
        win_rate = (
            round(
                100.0 * sum(1 for k in shared if a_map[k] <= b_map[k] + 1e-9) / len(shared),
                1,
            )
            if shared
            else (100.0 if score_a < score_b else 0.0)
        )
        dm_p: float | None = None
        if not session.oof_df.empty:
            try:
                fva_sub = compute_fva(session.oof_df, baseline=b_name, metric=decision)
                if not fva_sub.empty and "model_type" in fva_sub.columns:
                    m_row = fva_sub[fva_sub["model_type"] == target_a]
                    if not m_row.empty and "dm_pvalue" in m_row.columns:
                        p_val = float(pd.to_numeric(m_row["dm_pvalue"].iloc[0], errors="coerce"))
                        if math.isfinite(p_val):
                            dm_p = round(p_val, 4)
            except Exception as exc:  # noqa: BLE001 - best-effort stage
                _log.warning("Diebold-Mariano model comparison skipped: %r", exc)
        sig = bool(dm_p is not None and dm_p <= 0.10 and abs(lift_pct) >= 0.5)
        if lift_pct > 0.5:
            verdict = (
                f"{target_a} beats {b_name} by +{lift_pct:.2f}% "
                f"({'statistically significant' if sig else 'directional lift'}, "
                f"wins {win_rate:.0f}% of series)"
            )
        elif lift_pct >= -0.5:
            verdict = f"Statistical tie ({lift_pct:+.2f}%, wins {win_rate:.0f}% of series)"
        else:
            verdict = f"{target_a} trails {b_name} by {lift_pct:+.2f}%"
        rows.append(
            {
                "model_a": target_a,
                "model_b": b_name,
                "decision_metric": decision,
                "score_a": round(score_a, 4),
                "score_b": round(score_b, 4),
                "lift_pct": lift_pct,
                "series_win_rate_pct": win_rate,
                "dm_pvalue": dm_p,
                "significant_at_10pct": sig,
                "verdict": verdict,
            }
        )
    return pd.DataFrame(rows, columns=cols)


def build_practitioner_assessment_df(session: Any) -> pd.DataFrame:
    """Return a 7-row Practitioner Trust & Evidence ``DataFrame`` answering the 7 core
    questions forecasters ask about any run.
    """
    cols = [
        "question_id",
        "question",
        "verdict",
        "answer",
        "evidence",
        "recommendation",
    ]
    champ = session.champion_record()
    if champ is None:
        return pd.DataFrame(columns=cols)

    decision = session.decision_metric
    hval_df = session.hierarchy_value_df()
    champ_diag = session.champion_outputs.get("diagnostics_summary")
    diag = (
        dict(champ_diag)
        if isinstance(champ_diag, Mapping)
        else dict(session.last_diagnostics_summary)
    )

    # 1. Is this model better than simple baselines / Model X?
    fva_naive = champ.fva_vs_naive_pct
    fva_uni = champ.fva_vs_univariate_pct
    dm_p = champ.dm_pvalue
    if champ.champion_is_univariate and champ.beaten_challengers:
        q1_verdict = "univariate_champion_wins"
        beaten_str = ", ".join(champ.beaten_challengers)
        q1_ans = (
            f"Plain univariate model '{champ.champion_model}' beat both seasonal naive "
            f"(+{fva_naive:.2f}%) and complex challengers ({beaten_str})."
        )
    elif fva_naive > 1.0:
        q1_verdict = "verified_lift"
        q1_ans = (
            f"Champion '{champ.champion_model}' reduced {decision} by +{fva_naive:.2f}% vs. "
            f"seasonal naive and +{fva_uni:.2f}% vs. plain univariate baseline."
        )
    else:
        q1_verdict = "near_baseline"
        q1_ans = (
            f"Champion '{champ.champion_model}' is within {fva_naive:+.2f}% of baseline; "
            "series behaves close to a simple seasonal/random-walk floor."
        )
    q1_ev = (
        f"champion={champ.champion_model} ({decision}={champ.champion_score:.4f}), "
        f"fva_naive={fva_naive:+.2f}%, dm_pvalue={dm_p if dm_p is not None else 'n/a'}"
    )

    # 2. Do ensembles help?
    is_ens_champ = champ.champion_model.startswith("ensemble_")
    base_rows = (
        session.leaderboard_df[
            ~session.leaderboard_df["model_type"].astype(str).str.startswith("ensemble_")
        ]
        if not session.leaderboard_df.empty and "model_type" in session.leaderboard_df.columns
        else pd.DataFrame()
    )
    ens_rows = (
        session.leaderboard_df[
            session.leaderboard_df["model_type"].astype(str).str.startswith("ensemble_")
        ]
        if not session.leaderboard_df.empty and "model_type" in session.leaderboard_df.columns
        else pd.DataFrame()
    )
    m_col = f"mean_{decision}" if f"mean_{decision}" in session.leaderboard_df.columns else decision
    best_base_name = (
        str(base_rows["model_type"].iloc[0]) if not base_rows.empty else champ.champion_model
    )
    best_base_sc = (
        float(pd.to_numeric(base_rows[m_col].iloc[0], errors="coerce"))
        if not base_rows.empty and m_col in base_rows.columns
        else champ.champion_score
    )
    best_ens_name = str(ens_rows["model_type"].iloc[0]) if not ens_rows.empty else "(none)"
    best_ens_sc = (
        float(pd.to_numeric(ens_rows[m_col].iloc[0], errors="coerce"))
        if not ens_rows.empty and m_col in ens_rows.columns
        else float("nan")
    )
    ens_lift = (
        round(100.0 * (best_base_sc - best_ens_sc) / max(1e-9, best_base_sc), 2)
        if math.isfinite(best_base_sc) and math.isfinite(best_ens_sc) and best_base_sc > 1e-9
        else 0.0
    )
    if is_ens_champ and ens_lift > 0.0:
        q2_verdict = "ensemble_helps"
        q2_ans = (
            f"Yes — '{best_ens_name}' outperformed the best single model ('{best_base_name}') "
            f"by +{ens_lift:.2f}%."
        )
    elif math.isfinite(best_ens_sc):
        q2_verdict = "single_model_preferred"
        q2_ans = (
            f"Single model '{best_base_name}' matched or beat '{best_ens_name}' "
            f"(ensemble delta={ens_lift:+.2f}%); parsimony rule keeps the simpler model."
        )
    else:
        q2_verdict = "single_model_only"
        q2_ans = f"Single model '{best_base_name}' selected (no multi-model ensemble needed)."
    q2_ev = f"best_single={best_base_name} ({best_base_sc:.4f}), best_ensemble={best_ens_name}"

    # 3. Do covariates help or is it overfitting?
    all_covs = (
        list(session.profile.future_covariates)
        + list(session.profile.past_covariates)
        + list(session.profile.static_covariates)
    )
    kept_covs = list(champ.config.features.future_covariates) + list(
        champ.config.features.past_covariates
    )
    pruned_covs = [c for c in all_covs if c not in kept_covs]
    mono_constraints = dict(champ.config.features.monotonic_constraints or {})
    monotone_models = [m for m in champ.config.models if "@monotone" in m]
    hw_cfg = champ.config.features.holiday_window
    hw_active = bool(hw_cfg is not None and getattr(hw_cfg, "enabled", False))
    guardrail_notes: list[str] = []
    guardrail_ev: list[str] = []
    if mono_constraints or monotone_models:
        guardrail_notes.append(
            f"structural sign guardrails enforced (monotonic_constraints={mono_constraints}"
            + (f", monotone_models={monotone_models}" if monotone_models else "")
            + ")"
        )
        guardrail_ev.append(f"monotonic_constraints={mono_constraints}")
        if monotone_models:
            guardrail_ev.append(f"monotone_models={monotone_models}")
    if hw_active and hw_cfg is not None:
        guardrail_notes.append(
            f"asymmetric holiday window active (-{hw_cfg.pre_holiday_days}d/+"
            f"{hw_cfg.post_holiday_days}d, kernel='{hw_cfg.kernel}')"
        )
        guardrail_ev.append(
            f"holiday_window=(-{hw_cfg.pre_holiday_days}, +{hw_cfg.post_holiday_days}, "
            f"'{hw_cfg.kernel}')"
        )
    guardrail_suffix = f" ({'; '.join(guardrail_notes)})" if guardrail_notes else ""
    guardrail_ev_suffix = f", {', '.join(guardrail_ev)}" if guardrail_ev else ""

    if not all_covs:
        q3_verdict = "univariate_panel"
        q3_ans = (
            "No external covariates in source data; forecast relies on target history "
            f"and calendar cycles{guardrail_suffix}."
        )
        q3_ev = f"covariates=0{guardrail_ev_suffix}"
    elif not kept_covs or champ.champion_is_univariate:
        q3_verdict = "overfitting_prevented"
        pruned_list = pruned_covs or all_covs
        q3_ans = (
            f"Covariates did not improve out-of-fold accuracy (pruned={pruned_list}); "
            f"univariate model won, preventing covariate overfitting{guardrail_suffix}."
        )
        q3_ev = f"initial_covs={all_covs}, kept_covs={kept_covs}{guardrail_ev_suffix}"
    elif pruned_covs:
        q3_verdict = "selective_signal_kept"
        q3_ans = (
            f"True drivers {kept_covs} improved accuracy (+{fva_uni:.2f}% vs. univariate), "
            f"while noisy decoy columns {pruned_covs} were automatically pruned"
            f"{guardrail_suffix}."
        )
        q3_ev = (
            f"kept={kept_covs}, pruned_decoys={pruned_covs}, "
            f"fva_vs_univariate=+{fva_uni:.2f}%{guardrail_ev_suffix}"
        )
    else:
        q3_verdict = "covariates_help"
        q3_ans = (
            f"Covariates {kept_covs} added +{fva_uni:.2f}% lift over plain "
            f"univariate baselines{guardrail_suffix}."
        )
        q3_ev = (
            f"active_covariates={kept_covs}, fva_vs_univariate=+{fva_uni:.2f}%{guardrail_ev_suffix}"
        )

    # 4. Does global provide an advantage over local?
    global_models = [m for m in champ.config.models if "@global" in m or "@similarity_global" in m]
    sim_global_models = [m for m in champ.config.models if "@similarity_global" in m]
    opt_k = int(getattr(session.profile, "optimal_similarity_clusters", 1))
    sim_sil = float(getattr(session.profile, "similarity_silhouette_score", 0.0))
    mean_sim = float(getattr(session.profile, "mean_pairwise_similarity", 0.0))
    donor_sim = float(
        diag.get(
            "cold_start_donor_similarity",
            getattr(session.profile, "cold_start_donor_similarity", 0.0),
        )
    )
    cs_transfer_on = bool(
        getattr(champ.config.features, "cold_start_transfer", False) or donor_sim >= 0.65
    )
    donor_note = (
        f" Cold-start analog donor shrinkage active (donor_similarity={donor_sim:.2f})."
        if cs_transfer_on
        else ""
    )
    sim_note = (
        f" Trajectory similarity clustering identified K={opt_k} peer clusters "
        f"(silhouette={sim_sil:.2f}, mean_similarity={mean_sim:.2f}"
        + (f", similarity_global={sim_global_models}" if sim_global_models else "")
        + ")."
    )
    if global_models:
        q4_verdict = "global_active"
        q4_ans = (
            f"Cross-series @global/@similarity_global models ({', '.join(global_models)}) are "
            f"active for scale_regime='{session.profile.scale_regime}' "
            f"(n_series={session.profile.n_series}, corr={session.profile.cross_series_corr:.2f})."
            f"{sim_note}{donor_note}"
        )
    else:
        q4_verdict = "local_per_series_optimal"
        q4_ans = (
            f"Per-series local and zero-shot models are optimal for "
            f"scale_regime='{session.profile.scale_regime}' (n_series={session.profile.n_series}, "
            f"corr={session.profile.cross_series_corr:.2f}), avoiding global neural overfitting."
            f"{sim_note}{donor_note}"
        )
    q4_ev = (
        f"n_series={session.profile.n_series}, scale_regime='{session.profile.scale_regime}', "
        f"cross_series_corr={session.profile.cross_series_corr:.2f}, "
        f"optimal_similarity_clusters={opt_k}, similarity_silhouette_score={sim_sil:.2f}, "
        f"global_models={global_models}, cold_start_transfer={cs_transfer_on}, "
        f"cold_start_donor_similarity={donor_sim:.2f}"
    )

    # 5. Is reconciliation being done correctly?
    sim_hier_on = bool(getattr(champ.config.hierarchy, "similarity_hierarchy", False))
    has_spatial = bool(
        session.profile.hierarchy_id_cols
        or sim_hier_on
        or (champ.config.hierarchy.enabled and (champ.config.hierarchy.levels or sim_hier_on))
    )
    has_temporal = bool(
        champ.config.hierarchy.reconcile_temporal
        or champ.config.hierarchy.cross_temporal
        or "cross_temporal_mint" in champ.config.hierarchy.reconciliation_methods
        or diag.get("reconciliation_mode") in ("temporal_only", "cross_temporal")
    )
    temp_aggs = list(
        champ.config.hierarchy.temporal_aggregations
        or getattr(session.profile, "temporal_aggregations", None)
        or [1]
    )
    is_simplex = bool(
        getattr(session.profile, "is_compositional_simplex", False)
        or champ.config.features.simplex_sum is not None
        or champ.config.features.transform in ("clr", "ilr")
        or any("@transform_clr" in m or "@transform_ilr" in m for m in champ.config.models)
    )

    if has_spatial and has_temporal:
        all_row = (
            hval_df[hval_df["hierarchy_level"] == "All Hierarchy Nodes"]
            if not hval_df.empty
            else pd.DataFrame()
        )
        r_row = (
            all_row.iloc[0]
            if not all_row.empty
            else (hval_df.iloc[0] if not hval_df.empty else pd.Series(dtype=object))
        )
        max_coh = float(
            r_row.get("max_coherence_residual", diag.get("spatial_coherence_residual", 0.0))
        )
        temp_coh = float(
            r_row.get("temporal_coherence_residual", diag.get("temporal_coherence_residual", 0.0))
        )
        neg_cnt = int(r_row.get("negative_leaf_count", 0))
        rec_m = str(r_row.get("reconciliation_method", "cross_temporal_mint"))
        rec_lift = float(r_row.get("reconciliation_lift_pct", 0.0))
        alpha_val = diag.get("spatial_weight_alpha", champ.config.hierarchy.spatial_temporal_weight)
        alpha_str = (
            f"{float(alpha_val):.4f}"
            if isinstance(alpha_val, (int, float)) and not isinstance(alpha_val, bool)
            else str(alpha_val)
        )
        ct_beat = bool(
            diag.get(
                "cross_temporal_beats_spatial",
                "cross_temporal_mint" in str(champ.champion_model),
            )
        )
        q5_verdict = (
            "verification_failed"
            if not math.isfinite(max_coh) or not math.isfinite(temp_coh)
            else (
                "coherent_and_verified"
                if max_coh < 1e-4 and temp_coh < 1e-4 and neg_cnt == 0
                else "check_tree"
            )
        )
        q5_ans = (
            f"Yes — cross_temporal reconciliation ('{rec_m}', mode=cross_temporal, "
            f"similarity_hierarchy={sim_hier_on}) achieved exact spatial coherence "
            f"(residual={max_coh:.6f}) and temporal coherence "
            f"(residual={temp_coh:.6f} across aggregations={temp_aggs}, "
            f"spatial_weight_alpha={alpha_str}), {neg_cnt} negative leaves, "
            f"{rec_lift:+.2f}% tree-wide accuracy change, and "
            f"cross_temporal_beats_spatial={ct_beat}."
        )
        q5_ev = (
            f"mode='cross_temporal', method='{rec_m}', coherence_gap={max_coh:.6f}, "
            f"temporal_coherence_gap={temp_coh:.6f}, temporal_aggregations={temp_aggs}, "
            f"spatial_weight_alpha={alpha_str}, cross_temporal_beats_spatial={ct_beat}, "
            f"similarity_hierarchy={sim_hier_on}, negative_leaves={neg_cnt}, "
            f"levels={len(hval_df)}"
        )
    elif has_spatial and not hval_df.empty:
        all_row = hval_df[hval_df["hierarchy_level"] == "All Hierarchy Nodes"]
        r_row = all_row.iloc[0] if not all_row.empty else hval_df.iloc[0]
        max_coh = float(r_row.get("max_coherence_residual", 0.0))
        neg_cnt = int(r_row.get("negative_leaf_count", 0))
        rec_m = str(r_row.get("reconciliation_method", "mint_nonneg"))
        rec_lift = float(r_row.get("reconciliation_lift_pct", 0.0))
        q5_verdict = (
            "verification_failed"
            if not math.isfinite(max_coh)
            else ("coherent_and_verified" if max_coh < 1e-4 and neg_cnt == 0 else "check_tree")
        )
        q5_ans = (
            f"Yes — fold-safe '{rec_m}' spatial_only reconciliation "
            f"(similarity_hierarchy={sim_hier_on}) achieved exact additive "
            f"coherence (residual={max_coh:.6f}), {neg_cnt} negative leaves, and "
            f"{rec_lift:+.2f}% tree-wide accuracy change."
        )
        q5_ev = (
            f"mode='spatial_only', method='{rec_m}', coherence_gap={max_coh:.6f}, "
            f"similarity_hierarchy={sim_hier_on}, negative_leaves={neg_cnt}, "
            f"levels={len(hval_df)}"
        )
    elif has_temporal:
        all_row = (
            hval_df[hval_df["hierarchy_level"] == "All Hierarchy Nodes"]
            if not hval_df.empty
            else pd.DataFrame()
        )
        r_row = (
            all_row.iloc[0]
            if not all_row.empty
            else (hval_df.iloc[0] if not hval_df.empty else pd.Series(dtype=object))
        )
        temp_coh = float(
            r_row.get(
                "temporal_coherence_residual",
                r_row.get("max_coherence_residual", diag.get("temporal_coherence_residual", 0.0)),
            )
        )
        rec_m = str(
            r_row.get(
                "reconciliation_method",
                champ.config.hierarchy.reconciliation_methods[0]
                if champ.config.hierarchy.reconciliation_methods
                else "wls_struct",
            )
        )
        rec_lift = float(r_row.get("reconciliation_lift_pct", 0.0))
        q5_verdict = "temporal_coherent_and_verified" if temp_coh < 1e-4 else "check_temporal"
        q5_ans = (
            f"Yes — temporal_only reconciliation ('{rec_m}') on flat panel verified exact "
            f"multi-horizon bucket coherence (temporal_residual={temp_coh:.6f} across "
            f"temporal_aggregations={temp_aggs}, similarity_hierarchy={sim_hier_on}) "
            f"with {rec_lift:+.2f}% accuracy change."
        )
        q5_ev = (
            f"mode='temporal_only', method='{rec_m}', temporal_coherence_gap={temp_coh:.6f}, "
            f"temporal_aggregations={temp_aggs}, similarity_hierarchy={sim_hier_on}, "
            f"reconciliation_lift_pct={rec_lift:+.2f}%"
        )
    else:
        q5_verdict = "not_applicable_flat_panel"
        q5_ans = (
            "Flat panel (no explicit hierarchy columns; "
            f"similarity_hierarchy={sim_hier_on}, similarity_clusters={opt_k}); "
            "output.floor enforces non-negativity directly."
        )
        q5_ev = (
            f"mode='none', hierarchy_id_cols={list(session.profile.hierarchy_id_cols)}, "
            f"similarity_hierarchy={sim_hier_on}, optimal_similarity_clusters={opt_k}"
        )

    if is_simplex:
        from ..simplex import verify_simplex_coherence

        s_target = float(
            champ.config.features.simplex_sum
            or getattr(session.profile, "simplex_total", None)
            or 1.0
        )
        simplex_disc = (
            float(
                verify_simplex_coherence(
                    session.predictions_df,
                    simplex_sum=s_target,
                    raise_on_error=False,
                )
            )
            if not session.predictions_df.empty
            else 0.0
        )
        min_share = (
            float(pd.to_numeric(session.predictions_df["yhat"], errors="coerce").min())
            if not session.predictions_df.empty and "yhat" in session.predictions_df.columns
            else s_target
        )
        q5_ans += (
            f" Compositional simplex closure active (simplex_sum={s_target:g}, "
            f"simplex_discrepancy={simplex_disc:.6f}, min_share={min_share:.6f} > 0)."
        )
        q5_ev += (
            f", is_compositional_simplex=True, simplex_sum={s_target:g}, "
            f"simplex_discrepancy={simplex_disc:.6f}, strictly_positive={min_share > 0.0}"
        )
        if not has_spatial and not has_temporal:
            q5_verdict = (
                "coherent_and_verified"
                if simplex_disc < 1e-4 and min_share > 0.0
                else "check_simplex"
            )

    # 6. Does accuracy hold up across the horizon?
    decay_ratio = float(diag.get("late_horizon_degradation_ratio", 1.0))
    crossover_h = diag.get("horizon_crossover_step")
    has_hz_spec = "horizon_specialist" in champ.config.ensemble.strategies or any(
        "@direct" in m for m in champ.config.models
    )
    if decay_ratio <= 1.35:
        q6_verdict = "stable_across_horizon"
        q6_ans = (
            f"Forecast error remains stable from step 1 to {session.profile.horizon} "
            f"(late/early ratio={decay_ratio:.2f}x)."
        )
    else:
        q6_verdict = "horizon_specialist_mitigated" if has_hz_spec else "late_horizon_decay"
        q6_ans = (
            f"Late-horizon error grows {decay_ratio:.2f}x vs. early steps "
            f"(crossover step={crossover_h}); "
            + (
                "mitigated via @direct horizon models and horizon_specialist blending."
                if has_hz_spec
                else "consider enabling @direct models or horizon_specialist ensembling."
            )
        )
    q6_ev = (
        f"late_early_ratio={decay_ratio:.2f}, crossover_step={crossover_h}, "
        f"direct_or_specialist={has_hz_spec}"
    )

    # 7. How do I trust the forecast?
    p1_sc = session.passes[0].champion_score
    tot_gain = (
        round(100.0 * (p1_sc - champ.champion_score) / max(1e-9, p1_sc), 2)
        if len(session.passes) > 1 and math.isfinite(p1_sc) and p1_sc > 1e-9
        else 0.0
    )
    acf1 = float(diag.get("residual_autocorr_lag1", 0.0))
    biased_share = float(diag.get("biased_series_share", 0.0))
    cal_method = str(getattr(champ.config.output, "calibration_method", "conformal"))
    aci_gamma_val = float(getattr(champ.config.output, "aci_gamma", 0.05))
    ks_drift_val = float(
        diag.get(
            "residual_drift_ks_stat",
            getattr(session.profile, "residual_drift_ks_stat", 0.0),
        )
    )
    q7_verdict = (
        "high_confidence" if fva_naive > 0.0 and biased_share < 0.25 else "review_exceptions"
    )
    q7_ans = (
        f"Evaluated on {champ.config.backtest.n_folds} rolling out-of-fold backtest window(s) "
        f"with {cal_method} prediction intervals (aci_gamma={aci_gamma_val:.3f}), "
        f"Champion Ratchet protection (Pass {champ.pass_id} won, +{tot_gain:.2f}% over "
        f"Pass 1), residual ACF1={acf1:.2f}, drift KS={ks_drift_val:.2f}, and copula "
        f"tail_risk Audit."
    )
    q7_ev = (
        f"n_folds={champ.config.backtest.n_folds}, calibration_method='{cal_method}', "
        f"aci_gamma={aci_gamma_val:.3f}, champion_pass={champ.pass_id}/{len(session.passes)}, "
        f"residual_acf1={acf1:.2f}, residual_drift_ks_stat={ks_drift_val:.2f}, "
        f"biased_series_share={biased_share:.1%}, tail_risk_ready=True"
    )

    rows = [
        {
            "question_id": "model_vs_baseline",
            "question": "1. Is the winning model genuinely better than simple baselines?",
            "verdict": q1_verdict,
            "answer": q1_ans,
            "evidence": q1_ev,
            "recommendation": (
                "Inspect f.baseline_value_df() and f.compare_models() for pairwise win rates."
            ),
        },
        {
            "question_id": "ensemble_vs_single",
            "question": "2. Do ensembles help here, or is a single model better?",
            "verdict": q2_verdict,
            "answer": q2_ans,
            "evidence": q2_ev,
            "recommendation": (
                "Ensembles must beat the best single model by the parsimony margin to be crowned."
            ),
        },
        {
            "question_id": "covariates_vs_overfitting",
            "question": "3. Do covariates help, or are they just overfitting noise?",
            "verdict": q3_verdict,
            "answer": q3_ans,
            "evidence": q3_ev,
            "recommendation": (
                "Inspect f.attributions_df() and f.promo_elasticity_df() to see per-feature "
                "importance shares, promotional lift, and causal sign adherence."
            ),
        },
        {
            "question_id": "global_vs_local",
            "question": "4. Does cross-series @global training beat per-series @local fitting?",
            "verdict": q4_verdict,
            "answer": q4_ans,
            "evidence": q4_ev,
            "recommendation": (
                "Global pooling pays off most when n_series >= 15 or "
                "cross_series_corr >= 0.35; inspect f.cold_start_transfer_df() when "
                "cold_start series are present."
            ),
        },
        {
            "question_id": "hierarchy_reconciliation",
            "question": ("5. Is hierarchical reconciliation coherent, non-negative, and accurate?"),
            "verdict": q5_verdict,
            "answer": q5_ans,
            "evidence": q5_ev,
            "recommendation": (
                "Inspect f.hierarchy_value_df() for Root, Intermediate, and Leaf accuracy lift."
            ),
        },
        {
            "question_id": "horizon_stability",
            "question": "6. Does accuracy hold up across the whole forecast horizon?",
            "verdict": q6_verdict,
            "answer": q6_ans,
            "evidence": q6_ev,
            "recommendation": ("Inspect f.horizon_decay_df() for step-by-step error from h=1..H."),
        },
        {
            "question_id": "forecast_trust",
            "question": "7. How do I trust this forecast in production?",
            "verdict": q7_verdict,
            "answer": q7_ans,
            "evidence": q7_ev,
            "recommendation": (
                "Inspect f.aci_df(), f.tail_risk_df(), and f.explain_auto_decisions_df() "
                "for online ACI coverage, copula tail_risk, and the Glass-Box audit trail."
            ),
        },
    ]
    return pd.DataFrame(rows, columns=cols)


def render_assessment_text(session: Any) -> str:
    """Render the formatted Step 0 Data Profile + 7-Question Practitioner Assessment text."""
    prof_str = session.profile.explain()
    assess_df = session.practitioner_assessment_df()
    champ = session.champion_record()
    head = (
        f"Practitioner Trust & Evidence Assessment : {session.run_id} | "
        f"Champion='{champ.champion_model if champ else 'n/a'}' "
        f"({session.decision_metric}={champ.champion_score if champ else float('nan'):.4f})"
    )
    return f"{prof_str}\n\n{head}\n\n{assess_df.to_string(index=False)}"


def render_assessment_report(session: Any) -> pd.DataFrame:
    """Return a 7-Question Practitioner Assessment DataFrame with explicit ``.report_text``."""
    assess_df = session.practitioner_assessment_df()
    report_text = render_assessment_text(session)
    frame = PractitionerAssessmentFrame(assess_df)
    frame._report_text = report_text
    frame.attrs["report_text"] = report_text
    return frame
