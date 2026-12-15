"""Report payload assembly and KPI aggregation for the 12-tab HTML report."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from ..diagnostics import (
    compute_bias_report,
    compute_exceptions_queue,
    compute_fva,
    compute_horizon_decay,
    compute_inventory_policy,
)
from .extractors import (
    build_explorer_series_map,
    df_to_records,
    extract_target_frames,
)

logger = logging.getLogger(__name__)


def build_report_payload(
    target: Any = None,
    *,
    title: str = "Scale-Forecasting Executive Workbench Report",
    run_id: str = "local-workbench",
    leaderboard_df: pd.DataFrame | None = None,
    oof_df: pd.DataFrame | None = None,
    predictions_df: pd.DataFrame | None = None,
    history_df: pd.DataFrame | None = None,
    fva_df: pd.DataFrame | None = None,
    horizon_decay_df: pd.DataFrame | None = None,
    bias_df: pd.DataFrame | None = None,
    exceptions_df: pd.DataFrame | None = None,
    realized_df: pd.DataFrame | None = None,
    stability_df: pd.DataFrame | None = None,
    inventory_policy_df: pd.DataFrame | None = None,
    autofocus_ledger_df: pd.DataFrame | None = None,
    blueprint_rationale_df: pd.DataFrame | None = None,
    promo_elasticity_df: pd.DataFrame | None = None,
    scenarios_df: pd.DataFrame | None = None,
    goal_seek_df: pd.DataFrame | None = None,
    aci_df: pd.DataFrame | None = None,
    tail_risk_df: pd.DataFrame | None = None,
    cold_start_df: pd.DataFrame | None = None,
    inventory_opt_df: pd.DataFrame | None = None,
    scenario_opt_df: pd.DataFrame | None = None,
    similarity_df: pd.DataFrame | None = None,
    similarity_clusters_df: pd.DataFrame | None = None,
    substitutes_df: pd.DataFrame | None = None,
    emerging_trends_df: pd.DataFrame | None = None,
    metric: str = "wape",
) -> dict[str, Any]:
    """Assemble the structured dictionary backing both HTML and JSON report exports."""
    if target is not None:
        ext = extract_target_frames(target, run_id=run_id, metric=metric)
        if "_prebuilt_payload" in ext:
            return dict(ext["_prebuilt_payload"])
        run_id = ext.get("run_id", run_id)
        metric = ext.get("metric", metric)
        if leaderboard_df is None:
            leaderboard_df = ext.get("leaderboard_df")
        if oof_df is None:
            oof_df = ext.get("oof_df")
        if predictions_df is None:
            predictions_df = ext.get("predictions_df")
        if history_df is None:
            history_df = ext.get("history_df")
        if fva_df is None:
            fva_df = ext.get("fva_df")
        if horizon_decay_df is None:
            horizon_decay_df = ext.get("horizon_decay_df")
        if bias_df is None:
            bias_df = ext.get("bias_df")
        if exceptions_df is None:
            exceptions_df = ext.get("exceptions_df")
        if inventory_policy_df is None:
            inventory_policy_df = ext.get("inventory_policy_df")
        if autofocus_ledger_df is None:
            autofocus_ledger_df = ext.get("autofocus_ledger_df")
        if blueprint_rationale_df is None:
            blueprint_rationale_df = ext.get("blueprint_rationale_df")
        if promo_elasticity_df is None:
            promo_elasticity_df = ext.get("promo_elasticity_df")
        if scenarios_df is None:
            scenarios_df = ext.get("scenarios_df")
        if goal_seek_df is None:
            goal_seek_df = ext.get("goal_seek_df")
        if aci_df is None:
            aci_df = ext.get("aci_df")
        if tail_risk_df is None:
            tail_risk_df = ext.get("tail_risk_df")
        if cold_start_df is None:
            cold_start_df = ext.get("cold_start_df")
        if inventory_opt_df is None:
            inventory_opt_df = ext.get("inventory_opt_df")
        if scenario_opt_df is None:
            scenario_opt_df = ext.get("scenario_opt_df")
        if similarity_df is None:
            similarity_df = ext.get("similarity_df")
        if similarity_clusters_df is None:
            similarity_clusters_df = ext.get("similarity_clusters_df")
        if substitutes_df is None:
            substitutes_df = ext.get("substitutes_df")
        if emerging_trends_df is None:
            emerging_trends_df = ext.get("emerging_trends_df")

    if (
        (similarity_df is None or similarity_clusters_df is None or emerging_trends_df is None)
        and history_df is not None
        and not history_df.empty
        and "ts_id" in history_df.columns
        and history_df["ts_id"].nunique() >= 2
    ):
        from ..similarity import (
            cluster_by_similarity_df,
            compute_similarity_matrix,
            detect_emerging_trends_df,
        )

        try:
            if similarity_df is None:
                similarity_df = compute_similarity_matrix(history_df).pairs_df
            if similarity_clusters_df is None:
                similarity_clusters_df = cluster_by_similarity_df(history_df)
            if emerging_trends_df is None:
                emerging_trends_df = detect_emerging_trends_df(history_df)
        except Exception as exc:  # noqa: BLE001 - optional similarity computation falls back cleanly
            import logging

            logging.getLogger(__name__).debug("Optional report similarity section skipped: %s", exc)

    if fva_df is None and oof_df is not None and not oof_df.empty:
        fva_df = compute_fva(oof_df, metric=metric, series_df=history_df)
    if horizon_decay_df is None and oof_df is not None and not oof_df.empty:
        horizon_decay_df = compute_horizon_decay(oof_df, metric=metric)
    if bias_df is None and oof_df is not None and not oof_df.empty:
        bias_df = compute_bias_report(oof_df)
    if exceptions_df is None:
        exceptions_df = compute_exceptions_queue(
            oof_df=oof_df,
            predictions_df=predictions_df,
            realized_df=realized_df,
            stability_df=stability_df,
            metric=metric,
        )
    if (
        (inventory_policy_df is None or inventory_policy_df.empty)
        and predictions_df is not None
        and not predictions_df.empty
    ):
        inventory_policy_df = compute_inventory_policy(predictions_df, oof_df=oof_df)
    if promo_elasticity_df is None and history_df is not None and not history_df.empty:
        lower_cols = {str(c).lower() for c in history_df.columns}
        if any(
            k in col
            for col in lower_cols
            for k in ("promo", "price", "discount", "markdown", "deal", "sale")
        ):
            from ..elasticity import (
                compute_promo_elasticity_decomposition,
                summarize_promo_elasticity,
            )

            try:
                decomp = compute_promo_elasticity_decomposition(history_df)
                promo_elasticity_df = summarize_promo_elasticity(decomp)
            except Exception as exc:  # noqa: BLE001 - optional diagnostic enrichment
                logger.debug(
                    "Optional report payload diagnostic skipped for promo_elasticity_df: %s", exc
                )
                promo_elasticity_df = None

    fva_recs = df_to_records(fva_df)
    lb_recs = df_to_records(leaderboard_df)
    exc_recs = df_to_records(exceptions_df)
    decay_recs = df_to_records(horizon_decay_df)
    bias_recs = df_to_records(bias_df)
    real_recs = df_to_records(realized_df)
    stab_recs = df_to_records(stability_df)
    inv_recs = df_to_records(inventory_policy_df)
    af_recs = df_to_records(autofocus_ledger_df)
    bp_recs = df_to_records(blueprint_rationale_df)
    promo_recs = df_to_records(promo_elasticity_df)
    scen_recs = df_to_records(scenarios_df)
    gs_recs = df_to_records(goal_seek_df)
    aci_recs = df_to_records(aci_df)
    tail_risk_recs = df_to_records(tail_risk_df)
    cold_start_recs = df_to_records(cold_start_df)
    inv_opt_recs = df_to_records(inventory_opt_df)
    scen_opt_recs = df_to_records(scenario_opt_df)
    sim_recs = df_to_records(similarity_df)
    sim_cluster_recs = df_to_records(similarity_clusters_df)
    subs_recs = df_to_records(substitutes_df)
    trends_recs = df_to_records(emerging_trends_df)
    explorer = build_explorer_series_map(predictions_df, history_df)

    best_model = "n/a"
    best_fva_pct: float | None = None
    if fva_recs:
        best_row = min(
            fva_recs,
            key=lambda r: float(r["mean_metric"]) if r.get("mean_metric") is not None else 1e9,
        )
        best_model = str(best_row.get("model_type", "n/a"))
        if best_row.get("fva_pct") is not None:
            best_fva_pct = round(float(best_row["fva_pct"]) * 100.0, 2)
    elif lb_recs:
        first_row = lb_recs[0]
        best_model = str(first_row.get("model_type") or first_row.get("model") or "n/a")

    return {
        "title": title,
        "run_id": run_id,
        "metric": metric,
        "kpis": {
            "n_series": len(explorer["ts_ids"]),
            "n_models": len(explorer["models"]) or len(lb_recs) or len(fva_recs),
            "champion_model": best_model,
            "best_fva_pct": best_fva_pct,
            "n_exceptions": len(exc_recs),
        },
        "leaderboard": lb_recs,
        "fva": fva_recs,
        "exceptions": exc_recs,
        "horizon_decay": decay_recs,
        "bias_report": bias_recs,
        "realized_accuracy": real_recs,
        "revision_stability": stab_recs,
        "inventory_policy": inv_recs,
        "autofocus_ledger": af_recs,
        "blueprint_rationale": bp_recs,
        "promo_elasticity": promo_recs,
        "scenarios": scen_recs,
        "goal_seek": gs_recs,
        "aci": aci_recs,
        "tail_risk": tail_risk_recs,
        "cold_start": cold_start_recs,
        "inventory_optimization": inv_opt_recs,
        "scenario_optimization": scen_opt_recs,
        "similarity": sim_recs,
        "similarity_clusters": sim_cluster_recs,
        "substitutes": subs_recs,
        "emerging_trends": trends_recs,
        "explorer": explorer,
    }
