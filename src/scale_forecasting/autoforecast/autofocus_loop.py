"""Closed-loop Autofocus controller (DAG & linear) with zero SDK coupling."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import pandas as pd

from ..config_schema import RunConfig
from ..errors import ConfigError
from ..policy.autofocus_dag import (
    estimate_continue_confidence,
    propose_autofocus_dag_branches,
    propose_autofocus_synthesis_pass,
)
from ..policy.autofocus_rules import propose_autofocus_pass
from ..policy.constants import EXPOSURE_TIERS
from ..profiling.duration import DurationCalibration, predict_run_duration
from ..registry.ids import make_model_spec_hash, make_run_id
from .blueprint import available_models_for_where as _available_models_for_where
from .blueprint import build_config
from .blueprint import normalize_tier as _normalize_tier
from .local_executor import execute_local_panel_pass as _execute_local_panel_pass
from .pass_diagnostics import summarize_pass_diagnostics as _summarize_pass_diagnostics
from .session_models import AutofocusPassRecord, AutoForecastSession, NextLoopPreview

if TYPE_CHECKING:
    from ..settings import Settings


def _compile_proposal_into_config(
    session: AutoForecastSession,
    prior_dict: dict[str, Any],
    proposal: dict[str, Any],
    *,
    run_suffix: str,
    prior_run_id: str,
) -> RunConfig:
    """Turn a policy proposal dictionary into a validated `RunConfig`."""
    next_raw = dict(prior_dict)
    next_raw["run_name"] = f"{session.blueprint.config.run_name}-{run_suffix}"
    if session.pinned_models:
        next_raw["models"] = list(prior_dict.get("models", []))
    else:
        excl = set(session.exclude_models)
        excl_bases = {m.split("@", 1)[0] for m in excl}
        next_raw["models"] = [
            m
            for m in proposal.get("models", prior_dict.get("models", []))
            if m not in excl and m.split("@", 1)[0] not in excl_bases
        ]
    next_raw["model_params"] = dict(
        proposal.get("model_params", prior_dict.get("model_params", {}))
    )
    next_raw["features"] = dict(proposal.get("features", prior_dict.get("features", {})))
    if "output" in proposal:
        next_raw["output"] = dict(proposal["output"])
    if "ensemble" in proposal:
        next_raw["ensemble"] = dict(proposal["ensemble"])
    if "backtest" in proposal and isinstance(proposal["backtest"], Mapping):
        next_raw["backtest"] = dict(proposal["backtest"])
    if "hierarchy" in proposal and isinstance(proposal["hierarchy"], Mapping):
        next_raw["hierarchy"] = dict(proposal["hierarchy"])
    if "hpo" in proposal and session.pinned_hpo is None:
        next_raw["hpo"] = dict(proposal["hpo"])
    comp = dict(next_raw.get("compute", {}))
    comp["reuse_prior_runs"] = True
    if session.where != "local":
        comp["reuse_from_run_id"] = prior_run_id
    next_raw["compute"] = comp
    return RunConfig.model_validate(next_raw)


def build_next_loop_preview(session: AutoForecastSession) -> NextLoopPreview:
    """Compute a :class:`NextLoopPreview` from the latest pass in ``session`` (pure)."""
    last_pass = session.champion_record() or session.passes[-1]
    next_idx = max(p.pass_index for p in session.passes) + 1
    prior_dict = last_pass.config.model_dump(mode="json")
    champ_diag = session.champion_outputs.get("diagnostics_summary")
    eff_diag = (
        dict(champ_diag)
        if isinstance(champ_diag, Mapping)
        else dict(session.last_diagnostics_summary)
    )
    avail_models = _available_models_for_where(session.where, exclude_models=session.exclude_models)

    if session.autofocus_mode == "dag" and last_pass.pass_index == 1:
        branches = propose_autofocus_dag_branches(
            session.profile,
            prior_dict,
            next_idx,
            eff_diag,
            tier=session.tier,
            where=session.where,
            goal=session.goal,
            available_models=avail_models,
        )
    else:
        branches = []

    proposal = propose_autofocus_pass(
        session.profile,
        prior_dict,
        next_idx,
        eff_diag,
        tier=session.tier,
        where=session.where,
        goal=session.goal,
        available_models=avail_models,
    )

    mutations: list[dict[str, str]] = list(proposal["mutations"])
    next_cfg = _compile_proposal_into_config(
        session,
        prior_dict,
        proposal,
        run_suffix=f"p{next_idx}",
        prior_run_id=last_pass.run_id,
    )

    # Determine which models in next_cfg can be borrowed from Pass k vs must be fitted fresh
    prior_hashes = {make_model_spec_hash(m, last_pass.config): m for m in last_pass.config.models}
    borrowed: list[str] = []
    new_to_fit: list[str] = []
    for m in next_cfg.models:
        if make_model_spec_hash(m, next_cfg) in prior_hashes:
            borrowed.append(m)
        else:
            new_to_fit.append(m)

    dur = predict_run_duration(
        next_cfg,
        n_series=session.profile.n_series,
        median_n_obs=float(session.profile.median_n_obs),
        where="local" if session.where == "local" else None,
        borrowed_models=borrowed,
    )

    elapsed_minutes = sum(p.actual_wall_s for p in session.passes) / 60.0
    rem_minutes = (
        max(0.0, session.max_minutes - elapsed_minutes) if session.max_minutes is not None else None
    )

    conf_info = estimate_continue_confidence(
        session.profile,
        last_pass.pass_index,
        session.max_passes,
        eff_diag,
        mutations,
        remaining_minutes=rem_minutes,
        next_pass_p50_minutes=dur.total_p50_minutes,
        min_confidence=session.min_confidence,
    )

    mutations_df = pd.DataFrame(
        mutations,
        columns=["action", "parameter", "old_value", "new_value", "evidence", "rationale"],
    )
    return NextLoopPreview(
        next_pass_index=next_idx,
        should_continue=bool(conf_info["should_continue"]),
        confidence=float(conf_info["confidence"]),
        expected_gain_pct=float(conf_info["expected_gain_pct"]),
        reason=str(conf_info["reason"]),
        proposed_config=next_cfg,
        mutations_df=mutations_df,
        borrowed_models=tuple(borrowed),
        new_models_to_fit=tuple(new_to_fit),
        duration_estimate=dur,
        branches=tuple(branches),
    )


def _refresh_session_champion_flags(session: AutoForecastSession) -> None:
    """Update ``is_session_champion`` across ``session.passes`` so only the best pass is True."""
    if not session.passes:
        return
    best_idx = 0
    best_val = float("inf")
    for idx, p in enumerate(session.passes):
        if math.isfinite(p.champion_score) and p.champion_score <= best_val:
            best_val = p.champion_score
            best_idx = idx
    for idx, p in enumerate(session.passes):
        session.passes[idx] = replace(p, is_session_champion=(idx == best_idx))


class CloudPassRunner(Protocol):
    """Callback that runs one cloud pass for ``cfg`` and returns diagnostic frames + ``run_id``."""

    def __call__(self, cfg: RunConfig, *, settings: Settings | None = None) -> dict[str, Any]: ...


def _count_borrowed_models(session: AutoForecastSession, cfg: RunConfig) -> int:
    """Count models whose deterministic ``model_spec_hash`` already ran in an earlier pass."""
    prior_hashes = {
        make_model_spec_hash(m, p.config) for p in session.passes for m in p.config.models
    }
    return sum(1 for m in cfg.models if make_model_spec_hash(m, cfg) in prior_hashes)


def execute_session_pass(
    session: AutoForecastSession,
    cfg: RunConfig,
    pass_index: int,
    mutations_applied: tuple[str, ...],
    *,
    pass_id: str | None = None,
    parent_pass_ids: tuple[str, ...] | None = None,
    branch_hypothesis: str | None = None,
    mutations_detail: Sequence[dict[str, str]] | None = None,
    settings: Settings | None = None,
    cloud_runner: CloudPassRunner | None = None,
) -> AutoForecastSession:
    """Execute one pass (local in-memory or injected ``cloud_runner``) and update ``session``."""
    eff_pass_id = pass_id or str(pass_index)
    eff_parents = (
        parent_pass_ids
        if parent_pass_ids is not None
        else (() if pass_index == 1 else (str(pass_index - 1),))
    )
    eff_hypothesis = branch_hypothesis or (
        "Initial Tier Exposure" if pass_index == 1 else ", ".join(mutations_applied)
    )
    eff_mut_detail = tuple(mutations_detail or ())

    pred_dur = predict_run_duration(
        cfg,
        n_series=session.profile.n_series,
        median_n_obs=float(session.profile.median_n_obs),
        where="local" if session.where == "local" else None,
    )

    t0 = time.monotonic()
    run_id = make_run_id(cfg)
    if session.where == "local" and session.data_df is not None:
        full_panel = session.data_df.copy()
        out = _execute_local_panel_pass(
            full_panel,
            cfg,
            cell_cache=session.cell_cache,
            future_df=session.future_df,
        )
        wall_s = time.monotonic() - t0
        pass_outputs: dict[str, Any] = {
            "leaderboard_df": out["leaderboard_df"],
            "predictions_df": out["predictions_df"],
            "raw_predictions_df": out["raw_predictions_df"],
            "oof_df": out["oof_df"],
            "fva_df": out["fva_df"],
            "horizon_decay_df": out["horizon_decay_df"],
            "bias_df": out["bias_df"],
            "attributions_df": out["attributions_df"],
            "hierarchy_summary_df": out["hierarchy_summary_df"],
            "hierarchy_spec": out.get("hierarchy_spec"),
            "diagnostics_summary": out["diagnostics_summary"],
        }
        diag = out["diagnostics_summary"]
        session.last_diagnostics_summary = diag
        n_borrowed = len(out["borrowed_models"])
        n_executed = len(out["executed_models"])
    else:
        if cloud_runner is None:
            raise ConfigError(
                "Cloud autofocus execution requires a cloud_runner callback "
                "(use Forecaster.auto() or auto.auto_forecast())."
            )
        cloud_out = cloud_runner(cfg, settings=settings)
        wall_s = time.monotonic() - t0
        run_id = str(cloud_out.get("run_id") or run_id)
        lb_df = cloud_out.get("leaderboard_df", pd.DataFrame())
        fva_df = cloud_out.get("fva_df", pd.DataFrame())
        hd_df = cloud_out.get("horizon_decay_df", pd.DataFrame())
        bias_df = cloud_out.get("bias_df", pd.DataFrame())
        attr_df = cloud_out.get("attributions_df", pd.DataFrame())
        oof_df = cloud_out.get("oof_df", pd.DataFrame())
        diag = _summarize_pass_diagnostics(
            cfg=cfg,
            leaderboard_df=lb_df,
            fva_df=fva_df,
            horizon_decay_df=hd_df,
            bias_df=bias_df,
            attributions_df=attr_df,
            oof_df=oof_df,
        )
        pass_outputs = {
            "leaderboard_df": lb_df,
            "predictions_df": cloud_out.get("predictions_df", pd.DataFrame()),
            "raw_predictions_df": cloud_out.get("raw_predictions_df", pd.DataFrame()),
            "oof_df": oof_df,
            "fva_df": fva_df,
            "horizon_decay_df": hd_df,
            "bias_df": bias_df,
            "attributions_df": attr_df,
            "hierarchy_summary_df": cloud_out.get("hierarchy_summary_df", pd.DataFrame()),
            "diagnostics_summary": diag,
        }
        session.last_diagnostics_summary = diag
        n_borrowed = 0 if pass_index == 1 else _count_borrowed_models(session, cfg)
        n_executed = max(0, len(cfg.models) - n_borrowed)

    this_score = float(diag.get("best_score", float("nan")))

    if (
        not session.passes
        or not math.isfinite(session.champion_score)
        or (math.isfinite(this_score) and this_score <= session.champion_score)
    ):
        session.champion_pass_id = eff_pass_id
        session.champion_score = this_score
        session.champion_outputs = pass_outputs
        session.leaderboard_df = pass_outputs["leaderboard_df"]
        session.predictions_df = pass_outputs["predictions_df"]
        session.raw_predictions_df = pass_outputs["raw_predictions_df"]
        session.oof_df = pass_outputs["oof_df"]
        session.fva_df = pass_outputs["fva_df"]
        session.horizon_decay_df = pass_outputs["horizon_decay_df"]
        session.bias_df = pass_outputs["bias_df"]
        session.attributions_df = pass_outputs["attributions_df"]
        session.hierarchy_summary_df = pass_outputs["hierarchy_summary_df"]

    temp_record = AutofocusPassRecord(
        pass_index=pass_index,
        run_id=run_id,
        tier=session.tier,
        models_total=len(cfg.models),
        models_borrowed=n_borrowed,
        models_executed=n_executed,
        champion_model=str(diag.get("best_model", cfg.models[0])),
        decision_metric=str(diag.get("decision_metric", cfg.backtest.decision_metric)),
        champion_score=this_score,
        fva_vs_naive_pct=float(diag.get("fva_vs_naive_pct", 0.0)),
        dm_pvalue=diag.get("dm_pvalue"),
        predicted_p50_s=pred_dur.total_p50_s,
        actual_wall_s=wall_s,
        continue_confidence=0.0,
        expected_next_gain_pct=0.0,
        mutations_applied=mutations_applied,
        stop_or_continue_reason="",
        config=cfg,
        pass_id=eff_pass_id,
        parent_pass_ids=eff_parents,
        branch_hypothesis=eff_hypothesis,
        mutations_detail=eff_mut_detail,
        is_session_champion=False,
        fva_vs_univariate_pct=float(diag.get("fva_vs_univariate_pct", 0.0)),
        fva_vs_foundation_pct=float(diag.get("fva_vs_foundation_pct", 0.0)),
        covariate_lift_pct=float(diag.get("covariate_lift_pct", 0.0)),
        reconciliation_lift_pct=float(diag.get("reconciliation_lift_pct", 0.0)),
        champion_is_univariate=bool(diag.get("champion_is_univariate", False)),
        beaten_challengers=tuple(diag.get("beaten_challengers", ())),
    )
    session.passes.append(temp_record)
    preview = build_next_loop_preview(session)
    session.passes[-1] = replace(
        temp_record,
        continue_confidence=preview.confidence,
        expected_next_gain_pct=preview.expected_gain_pct,
        stop_or_continue_reason=preview.reason,
    )
    _refresh_session_champion_flags(session)
    return session


def run_auto_session(
    data: pd.DataFrame | str,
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
    autofocus: bool = True,
    autofocus_mode: str = "dag",
    max_passes: int | None = None,
    max_autofocus_passes: int | None = None,
    max_minutes: float | None = None,
    max_wall_clock_minutes: float | None = None,
    max_usd: float | None = None,
    min_confidence: float = 0.35,
    step_by_step: bool = False,
    execute: bool = True,
    future_df: pd.DataFrame | None = None,
    ts_id_col: str | None = None,
    date_col: str | None = None,
    target_col: str | None = None,
    freq: str | None = None,
    horizon: int | None = None,
    run_name: str | None = None,
    settings: Settings | None = None,
    cloud_runner: CloudPassRunner | None = None,
) -> AutoForecastSession:
    """Run the Glass-Box Auto-Forecaster and return the populated :class:`AutoForecastSession`."""
    tier = _normalize_tier(tier)
    if autofocus_mode not in ("dag", "linear"):
        raise ConfigError(
            f"Unknown autofocus_mode='{autofocus_mode}'. Valid values: 'dag', 'linear'"
        )
    if max_minutes is None and max_wall_clock_minutes is not None:
        max_minutes = max_wall_clock_minutes
    if max_passes is None and max_autofocus_passes is not None:
        max_passes = int(max_autofocus_passes) + 1

    blueprint = build_config(
        data,
        tier=tier,
        where=where,
        goal=goal,
        allowed_families=allowed_families,
        base_config=base_config,
        overrides=overrides,
        models=models,
        include_models=include_models,
        exclude_models=exclude_models,
        baselines=baselines,
        holidays=holidays,
        decision_metric=decision_metric,
        n_folds=n_folds,
        hpo=hpo,
        ensemble=ensemble,
        explainability=explainability,
        calibration=calibration,
        point_forecast_calibration=point_forecast_calibration,
        duration_calibration=duration_calibration,
        max_minutes=max_minutes,
        max_usd=max_usd,
        future_df=future_df,
        ts_id_col=ts_id_col,
        date_col=date_col,
        target_col=target_col,
        freq=freq,
        horizon=horizon,
        run_name=run_name,
        settings=settings,
    )

    tier_default_passes = int(EXPOSURE_TIERS[tier]["default_max_passes"])
    eff_max_passes = (
        1
        if not autofocus
        else int(max_passes if max_passes is not None else max(2, tier_default_passes))
    )

    session = AutoForecastSession(
        blueprint=blueprint,
        profile=blueprint.profile,
        tier=tier,
        where=blueprint.where,
        goal=goal,
        max_minutes=max_minutes,
        max_usd=max_usd,
        min_confidence=min_confidence,
        max_passes=eff_max_passes,
        autofocus_mode=autofocus_mode,
        exclude_models=tuple(exclude_models or ()),
        pinned_models=(models is not None),
        pinned_hpo=(hpo if isinstance(hpo, bool) else None),
        baselines=blueprint.baselines,
        data_df=data.copy() if isinstance(data, pd.DataFrame) else None,
        future_df=future_df.copy() if future_df is not None else None,
    )

    if not execute:
        return session

    execute_session_pass(
        session,
        blueprint.config,
        pass_index=1,
        mutations_applied=("initial_tier_compilation",),
        pass_id="1",
        parent_pass_ids=(),
        branch_hypothesis="Initial Tier Exposure",
        settings=settings,
        cloud_runner=cloud_runner,
    )

    if not autofocus or step_by_step or eff_max_passes <= 1:
        return session

    pass1_record = session.passes[0]
    pass1_dict = pass1_record.config.model_dump(mode="json")
    pass1_diag = dict(session.last_diagnostics_summary)

    preview1 = build_next_loop_preview(session)
    if not preview1.should_continue:
        return session

    if autofocus_mode == "dag" and len(preview1.branches) >= 2:
        branch_outcomes: list[dict[str, Any]] = []
        for b_spec in preview1.branches:
            elapsed_m = sum(p.actual_wall_s for p in session.passes) / 60.0
            if max_minutes is not None and elapsed_m >= max_minutes:
                break
            b_id = str(b_spec.get("pass_id", "2A"))
            b_cfg = _compile_proposal_into_config(
                session,
                pass1_dict,
                b_spec,
                run_suffix=f"p{b_id.lower()}",
                prior_run_id=pass1_record.run_id,
            )
            b_muts = list(b_spec.get("mutations", []))
            b_actions = tuple(m.get("action", "refine") for m in b_muts) or ("refine",)
            session.last_diagnostics_summary = dict(pass1_diag)
            execute_session_pass(
                session,
                b_cfg,
                pass_index=2,
                mutations_applied=b_actions,
                pass_id=b_id,
                parent_pass_ids=("1",),
                branch_hypothesis=str(b_spec.get("branch_hypothesis", "Hypothesis Branch")),
                mutations_detail=b_muts,
                settings=settings,
                cloud_runner=cloud_runner,
            )
            rec_b = session.passes[-1]
            branch_outcomes.append(
                {
                    "pass_id": b_id,
                    "config_dict": b_cfg.model_dump(mode="json"),
                    "best_score": rec_b.champion_score,
                    "pass1_score": pass1_record.champion_score,
                    "best_model": rec_b.champion_model,
                    "mutations_applied": b_actions,
                }
            )

        winning_branches = [
            b
            for b in branch_outcomes
            if math.isfinite(b["best_score"])
            and (not math.isfinite(b["pass1_score"]) or b["best_score"] <= b["pass1_score"] * 1.005)
        ]
        elapsed_m = sum(p.actual_wall_s for p in session.passes) / 60.0
        allow_synth_passes = eff_max_passes >= 3 or (
            max_passes is None and len(winning_branches) >= 2
        )
        can_run_synth = (
            len(branch_outcomes) >= 2
            and allow_synth_passes
            and (max_minutes is None or elapsed_m < max_minutes)
        )
        if can_run_synth:
            synth_spec = propose_autofocus_synthesis_pass(
                session.profile,
                pass1_dict,
                branch_outcomes,
                tier=session.tier,
                where=session.where,
                goal=session.goal,
            )
            synth_cfg = _compile_proposal_into_config(
                session,
                pass1_dict,
                synth_spec,
                run_suffix="p3-synth",
                prior_run_id=session.run_id,
            )
            synth_muts = list(synth_spec.get("mutations", []))
            execute_session_pass(
                session,
                synth_cfg,
                pass_index=3,
                mutations_applied=("synthesize_winning_dag_branches",),
                pass_id="3",
                parent_pass_ids=tuple(synth_spec.get("parent_pass_ids", ("2A", "2B"))),
                branch_hypothesis=str(
                    synth_spec.get(
                        "branch_hypothesis", "Level-3 Tournament Synthesis & Learned Stacking"
                    )
                ),
                mutations_detail=synth_muts,
                settings=settings,
                cloud_runner=cloud_runner,
            )
        return session

    while len(session.passes) < eff_max_passes:
        preview = build_next_loop_preview(session)
        if not preview.should_continue:
            break
        mut_records = preview.mutations_df.to_dict(orient="records")
        mut_names = tuple(str(r["action"]) for r in mut_records) if mut_records else ("refine",)
        b_title = (
            str(preview.branches[0].get("branch_hypothesis", ", ".join(mut_names)))
            if preview.branches
            else ", ".join(mut_names)
        )
        execute_session_pass(
            session,
            preview.proposed_config,
            pass_index=preview.next_pass_index,
            mutations_applied=mut_names,
            pass_id=str(preview.next_pass_index),
            parent_pass_ids=(session.passes[-1].pass_id,),
            branch_hypothesis=b_title,
            mutations_detail=[{str(k): str(v) for k, v in r.items()} for r in mut_records],
            settings=settings,
            cloud_runner=cloud_runner,
        )

    return session
