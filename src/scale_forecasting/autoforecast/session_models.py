"""Autofocus pass records, loop preview, and mutable session state containers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pandas as pd

from ..config_schema import RunConfig
from ..errors import DataError
from ..policy.panel_profiler import PanelAutoProfile
from ..profiling.duration import DurationEstimate
from .blueprint_schema import ConfigBlueprint

if TYPE_CHECKING:
    from ..worker.cell_types import CellResult


@dataclass(frozen=True)
class AutofocusPassRecord:
    """Audit record for one executed pass or Tournament DAG branch in a closed-loop `autofocus`."""

    pass_index: int
    run_id: str
    tier: str
    models_total: int
    models_borrowed: int
    models_executed: int
    champion_model: str
    decision_metric: str
    champion_score: float
    fva_vs_naive_pct: float
    dm_pvalue: float | None
    predicted_p50_s: float
    actual_wall_s: float
    continue_confidence: float
    expected_next_gain_pct: float
    mutations_applied: tuple[str, ...]
    stop_or_continue_reason: str
    config: RunConfig
    pass_id: str = "1"
    parent_pass_ids: tuple[str, ...] = ()
    branch_hypothesis: str = "Initial Tier Exposure"
    mutations_detail: tuple[dict[str, str], ...] = ()
    is_session_champion: bool = False
    fva_vs_univariate_pct: float = 0.0
    fva_vs_foundation_pct: float = 0.0
    covariate_lift_pct: float = 0.0
    reconciliation_lift_pct: float = 0.0
    champion_is_univariate: bool = False
    beaten_challengers: tuple[str, ...] = ()

    @property
    def best_model(self) -> str:
        """Alias for `champion_model`."""
        return self.champion_model

    @property
    def best_score(self) -> float:
        """Alias for `champion_score`."""
        return self.champion_score


@dataclass(frozen=True)
class NextLoopPreview:
    """Dry-run preview of what the next `autofocus` pass ($k+1$) or DAG branches would execute."""

    next_pass_index: int
    should_continue: bool
    confidence: float
    expected_gain_pct: float
    reason: str
    proposed_config: RunConfig
    mutations_df: pd.DataFrame
    borrowed_models: tuple[str, ...]
    new_models_to_fit: tuple[str, ...]
    duration_estimate: DurationEstimate
    branches: tuple[dict[str, Any], ...] = ()

    @property
    def stop_reason(self) -> str:
        """Alias for `reason`."""
        return self.reason

    def to_dataframe(self) -> pd.DataFrame:
        """Return a summary DataFrame of the next-loop preview (1 row per proposed branch)."""
        if len(self.branches) > 1:
            rows = [
                {
                    "next_pass_index": self.next_pass_index,
                    "pass_id": b.get("pass_id", str(self.next_pass_index)),
                    "branch_hypothesis": b.get("branch_hypothesis", ""),
                    "should_continue": self.should_continue,
                    "confidence": self.confidence,
                    "expected_gain_pct": self.expected_gain_pct,
                    "borrowed_models": ", ".join(self.borrowed_models)
                    if self.borrowed_models
                    else "(none)",
                    "new_models_to_fit": ", ".join(b.get("added_models", ())) or "(feature_update)",
                    "predicted_p50_seconds": round(self.duration_estimate.total_p50_seconds, 2),
                    "reason": self.reason,
                }
                for b in self.branches
            ]
            return pd.DataFrame(rows)
        return pd.DataFrame(
            [
                {
                    "next_pass_index": self.next_pass_index,
                    "pass_id": str(self.next_pass_index),
                    "branch_hypothesis": (
                        self.branches[0].get("branch_hypothesis", "Targeted Refinement")
                        if self.branches
                        else "None"
                    ),
                    "should_continue": self.should_continue,
                    "confidence": self.confidence,
                    "expected_gain_pct": self.expected_gain_pct,
                    "borrowed_models": ", ".join(self.borrowed_models)
                    if self.borrowed_models
                    else "(none)",
                    "new_models_to_fit": ", ".join(self.new_models_to_fit)
                    if self.new_models_to_fit
                    else "(none)",
                    "predicted_p50_seconds": round(self.duration_estimate.total_p50_seconds, 2),
                    "reason": self.reason,
                }
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize next-loop preview to a JSON-compatible dictionary."""
        return {
            "next_pass_index": self.next_pass_index,
            "should_continue": self.should_continue,
            "confidence": self.confidence,
            "expected_gain_pct": self.expected_gain_pct,
            "reason": self.reason,
            "borrowed_models": list(self.borrowed_models),
            "new_models_to_fit": list(self.new_models_to_fit),
            "branch_count": max(1, len(self.branches)) if self.should_continue else 0,
            "duration_estimate": self.duration_estimate.to_dict(),
            "mutations": self.mutations_df.to_dict(orient="records"),
            "proposed_config": self.proposed_config.model_dump(mode="json"),
        }


@dataclass
class AutoForecastSession:
    """State container attached to a `Forecaster` produced by `Forecaster.auto()`."""

    blueprint: ConfigBlueprint
    profile: PanelAutoProfile
    tier: str
    where: str
    goal: str
    max_minutes: float | None
    max_usd: float | None
    min_confidence: float
    max_passes: int
    autofocus_mode: str = "dag"
    exclude_models: tuple[str, ...] = ()
    pinned_models: bool = False
    pinned_hpo: bool | None = None
    baselines: tuple[dict[str, str], ...] = ()
    data_df: pd.DataFrame | None = None
    future_df: pd.DataFrame | None = None
    passes: list[AutofocusPassRecord] = field(default_factory=list)
    last_diagnostics_summary: dict[str, Any] = field(default_factory=dict)
    # In-memory tables for local DataFrame execution (populated when where == "local")
    leaderboard_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    predictions_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    oof_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    fva_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    horizon_decay_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    bias_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    attributions_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    raw_predictions_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    hierarchy_summary_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    cell_cache: dict[tuple[str, str], CellResult] = field(default_factory=dict)
    # Champion ratchet state: preserves the best pass's outputs so autofocus never degrades
    champion_pass_id: str = "1"
    champion_score: float = float("inf")
    champion_outputs: dict[str, Any] = field(default_factory=dict)

    def champion_record(self) -> AutofocusPassRecord | None:
        """Return the :class:`AutofocusPassRecord` marked ``is_session_champion=True``."""
        for p in self.passes:
            if p.is_session_champion:
                return p
        return self.passes[-1] if self.passes else None

    @property
    def run_id(self) -> str:
        """Return the winning session champion `run_id` (or blueprint `run_id`)."""
        champ = self.champion_record()
        return champ.run_id if champ is not None else self.blueprint.run_id

    @property
    def best_model(self) -> str:
        """Return the winning model from the session champion pass."""
        champ = self.champion_record()
        return champ.champion_model if champ is not None else self.blueprint.config.models[0]

    @property
    def best_metric(self) -> float:
        """Return the winning decision metric value from the session champion pass."""
        champ = self.champion_record()
        return champ.champion_score if champ is not None else float("nan")

    @property
    def decision_metric(self) -> str:
        """Return the decision metric name from the session."""
        return (
            self.passes[-1].decision_metric
            if self.passes
            else self.blueprint.config.backtest.decision_metric
        )

    def ledger_df(self) -> pd.DataFrame:
        """Return a tidy DataFrame of all executed `autofocus` passes and DAG branches."""
        rows = [
            {
                "pass_index": p.pass_index,
                "pass_id": p.pass_id,
                "parent_pass_ids": ", ".join(p.parent_pass_ids) if p.parent_pass_ids else "root",
                "branch_hypothesis": p.branch_hypothesis,
                "run_id": p.run_id,
                "tier": p.tier,
                "models_total": p.models_total,
                "models_borrowed": p.models_borrowed,
                "models_executed": p.models_executed,
                "champion_model": p.champion_model,
                "decision_metric": p.decision_metric,
                "champion_score": round(p.champion_score, 4),
                "fva_vs_naive_pct": round(p.fva_vs_naive_pct, 2),
                "fva_vs_univariate_pct": round(p.fva_vs_univariate_pct, 2),
                "fva_vs_foundation_pct": round(p.fva_vs_foundation_pct, 2),
                "covariate_lift_pct": round(p.covariate_lift_pct, 2),
                "reconciliation_lift_pct": round(p.reconciliation_lift_pct, 2),
                "champion_is_univariate": p.champion_is_univariate,
                "beaten_challengers": ", ".join(p.beaten_challengers)
                if p.beaten_challengers
                else "(none)",
                "dm_pvalue": round(p.dm_pvalue, 4) if p.dm_pvalue is not None else None,
                "predicted_p50_s": round(p.predicted_p50_s, 2),
                "actual_wall_s": round(p.actual_wall_s, 2),
                "continue_confidence": round(p.continue_confidence, 3),
                "expected_next_gain_pct": round(p.expected_next_gain_pct, 2),
                "mutations_applied": ", ".join(p.mutations_applied)
                if p.mutations_applied
                else "initial_pass",
                "is_session_champion": p.is_session_champion,
                "stop_or_continue_reason": p.stop_or_continue_reason,
            }
            for p in self.passes
        ]
        return pd.DataFrame(rows)

    def baseline_value_df(self) -> pd.DataFrame:
        """Return the ordered baseline value-added comparison ladder for the session champion."""
        from .assessment import build_baseline_value_df

        return build_baseline_value_df(self)

    def compare_models(
        self,
        model_a: str | None = None,
        model_b: str | None = None,
    ) -> pd.DataFrame:
        """Head-to-head model comparison table with FVA and Diebold–Mariano p-values."""
        from .assessment import build_model_comparison_df

        return build_model_comparison_df(self, model_a=model_a, model_b=model_b)

    def practitioner_assessment_df(self) -> Any:
        """Return the structured 7-Question Practitioner Trust & Evidence Assessment."""
        from .assessment import build_practitioner_assessment_df

        return build_practitioner_assessment_df(self)

    def assess(self) -> pd.DataFrame:
        """Return the 7-Question Practitioner Assessment DataFrame with ``.report_text``."""
        from .assessment import render_assessment_report

        return render_assessment_report(self)

    def assess_text(self) -> str:
        """Return a formatted narrative text report of the 7-Question Practitioner Assessment."""
        from .assessment import render_assessment_text

        return render_assessment_text(self)

    def hierarchy_value_df(self) -> pd.DataFrame:
        """Return per-level accuracy and reconciliation lift across the hierarchy tree."""
        if not self.hierarchy_summary_df.empty:
            return self.hierarchy_summary_df.copy()
        return pd.DataFrame(
            columns=[
                "hierarchy_level",
                "n_nodes",
                "reconciliation_method",
                "decision_metric",
                "unreconciled_score",
                "reconciled_score",
                "reconciliation_lift_pct",
                "max_coherence_residual",
                "negative_leaf_count",
            ]
        )

    def diff_df(self) -> pd.DataFrame:
        """Return a parameter-by-parameter and score diff table across all `autofocus` passes."""
        cols = [
            "pass_index",
            "pass_id",
            "parent_pass_ids",
            "branch_hypothesis",
            "action",
            "parameter",
            "old_value",
            "new_value",
            "champion_model",
            "champion_score",
            "delta_vs_pass1_pct",
            "is_session_champion",
            "evidence",
            "rationale",
        ]
        if not self.passes:
            return pd.DataFrame(columns=cols)
        p1_score = self.passes[0].champion_score
        rows: list[dict[str, Any]] = []
        for p in self.passes:
            delta_pct = (
                round(100.0 * (p1_score - p.champion_score) / max(1e-9, p1_score), 2)
                if math.isfinite(p1_score) and math.isfinite(p.champion_score) and p1_score > 1e-9
                else 0.0
            )
            if not p.mutations_detail:
                rows.append(
                    {
                        "pass_index": p.pass_index,
                        "pass_id": p.pass_id,
                        "parent_pass_ids": ", ".join(p.parent_pass_ids) or "root",
                        "branch_hypothesis": p.branch_hypothesis,
                        "action": "initial_tier_compilation",
                        "parameter": "models",
                        "old_value": "(none)",
                        "new_value": ", ".join(p.config.models),
                        "champion_model": p.champion_model,
                        "champion_score": round(p.champion_score, 4),
                        "delta_vs_pass1_pct": delta_pct,
                        "is_session_champion": p.is_session_champion,
                        "evidence": f"tier='{p.tier}'",
                        "rationale": "Initial Glass-Box exposure tier model & feature compilation.",
                    }
                )
            else:
                for m in p.mutations_detail:
                    rows.append(
                        {
                            "pass_index": p.pass_index,
                            "pass_id": p.pass_id,
                            "parent_pass_ids": ", ".join(p.parent_pass_ids) or "1",
                            "branch_hypothesis": p.branch_hypothesis,
                            "action": m.get("action", ""),
                            "parameter": m.get("parameter", ""),
                            "old_value": m.get("old_value", ""),
                            "new_value": m.get("new_value", ""),
                            "champion_model": p.champion_model,
                            "champion_score": round(p.champion_score, 4),
                            "delta_vs_pass1_pct": delta_pct,
                            "is_session_champion": p.is_session_champion,
                            "evidence": m.get("evidence", ""),
                            "rationale": m.get("rationale", ""),
                        }
                    )
        return pd.DataFrame(rows, columns=cols)

    def explain_decisions_df(self) -> pd.DataFrame:
        """Return a unified audit table of Pass 1 blueprint decisions + `autofocus` mutations."""
        cols = [
            "phase",
            "source",
            "category",
            "parameter",
            "value",
            "evidence",
            "rationale",
            "realized_delta_pct",
            "is_session_champion",
        ]
        rows: list[dict[str, Any]] = []
        p1_score = self.passes[0].champion_score if self.passes else float("nan")
        p1_champ = self.passes[0].is_session_champion if self.passes else True
        for _, r in self.blueprint.rationale_df.iterrows():
            cat = str(r.get("category", ""))
            src = (
                "user_pin"
                if cat == "user_constraint" or "[PINNED]" in str(r.get("evidence", ""))
                else "auto_policy"
            )
            rows.append(
                {
                    "phase": "pass_1_blueprint",
                    "source": src,
                    "category": cat,
                    "parameter": str(r.get("parameter", "")),
                    "value": str(r.get("value", "")),
                    "evidence": str(r.get("evidence", "")),
                    "rationale": str(r.get("rationale", "")),
                    "realized_delta_pct": 0.0,
                    "is_session_champion": p1_champ,
                }
            )
        for p in self.passes[1:]:
            delta_pct = (
                round(100.0 * (p1_score - p.champion_score) / max(1e-9, p1_score), 2)
                if math.isfinite(p1_score) and math.isfinite(p.champion_score) and p1_score > 1e-9
                else 0.0
            )
            for m in p.mutations_detail:
                rows.append(
                    {
                        "phase": f"pass_{p.pass_id}_autofocus",
                        "source": "autofocus_dag" if len(p.pass_id) > 1 else "autofocus_loop",
                        "category": m.get("action", "autofocus"),
                        "parameter": m.get("parameter", ""),
                        "value": m.get("new_value", ""),
                        "evidence": m.get("evidence", ""),
                        "rationale": m.get("rationale", ""),
                        "realized_delta_pct": delta_pct,
                        "is_session_champion": p.is_session_champion,
                    }
                )
        champ = self.champion_record()
        if champ is not None and champ.champion_is_univariate and champ.beaten_challengers:
            rows.append(
                {
                    "phase": f"pass_{champ.pass_id}_champion_verdict",
                    "source": "champion_ratchet",
                    "category": "univariate_champion_victory",
                    "parameter": "champion_model",
                    "value": champ.champion_model,
                    "evidence": f"beaten_challengers={list(champ.beaten_challengers)}",
                    "rationale": (
                        f"Plain univariate model '{champ.champion_model}' won the session "
                        f"championship ({champ.decision_metric}={champ.champion_score:.4f}), "
                        f"outperforming complex/multivariate challengers "
                        f"({', '.join(champ.beaten_challengers)})."
                    ),
                    "realized_delta_pct": round(champ.fva_vs_naive_pct, 2),
                    "is_session_champion": True,
                }
            )
        return pd.DataFrame(rows, columns=cols)

    def profile_df(self) -> pd.DataFrame:
        """Return the 7-row Step 0 Data Profile & Readiness ``DataFrame`` for this session."""
        return self.profile.to_df()

    def promo_elasticity_df(
        self,
        *,
        data: pd.DataFrame | None = None,
        promo_col: str | None = None,
        price_col: str | None = None,
        confounders: Sequence[str] | None = None,
        summary: bool = False,
    ) -> pd.DataFrame:
        """Compute cross-fitted Double-ML promo & price elasticity decomposition on this session's
        panel (`elasticity.compute_promo_elasticity_decomposition`).
        """
        from ..elasticity import compute_promo_elasticity_decomposition, summarize_promo_elasticity

        panel = data if data is not None else self.data_df
        if panel is None or panel.empty:
            return pd.DataFrame()
        champ = self.champion_record()
        cfg = champ.config if champ is not None else self.blueprint.config
        decomp = compute_promo_elasticity_decomposition(
            panel,
            ts_id_col=cfg.data.ts_id_col,
            date_col=cfg.data.date_col,
            target_col=cfg.data.target_col,
            promo_col=promo_col,
            price_col=price_col,
            confounders=confounders,
            freq=cfg.data.freq,
            holidays=cfg.features.holidays,
        )
        return summarize_promo_elasticity(decomp) if summary else decomp

    promo_elasticity = promo_elasticity_df

    def plot_promo_elasticity(
        self,
        *,
        data: pd.DataFrame | None = None,
        ts_id: str | None = None,
        promo_col: str | None = None,
        price_col: str | None = None,
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Plot organic baseline vs. promotional lift and post-promo dip for ``ts_id``."""
        from ..elasticity import plot_promo_elasticity

        decomp = self.promo_elasticity_df(
            data=data, promo_col=promo_col, price_col=price_col, summary=False
        )
        return plot_promo_elasticity(decomp, ts_id=ts_id, ax=ax, title=title)

    def simulate_scenarios(
        self,
        scenarios: Mapping[str, Mapping[str, Any]],
        *,
        data: pd.DataFrame | None = None,
        models: Sequence[str] | None = None,
        future_covariates_df: pd.DataFrame | None = None,
        price_col: str | None = None,
        unit_cost: float | str | Mapping[str, float] | None = None,
        reconcile: bool = True,
        include_inventory_impact: bool = False,
        lead_time: float = 7.0,
        lead_time_std: float = 0.0,
        service_level: float = 0.95,
        inventory_params: Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Run full-chain counterfactual scenario propagation across this session's champion
        configuration (base models -> ensembles -> hierarchy reconciliation -> gross margin &
        inventory policy shift).
        """
        from ..scenarios import simulate_scenarios

        panel = data if data is not None else self.data_df
        if panel is None or panel.empty:
            raise DataError("No in-memory panel available on AutoForecastSession; pass data=...")
        champ = self.champion_record()
        cfg = champ.config if champ is not None else self.blueprint.config
        fut = future_covariates_df if future_covariates_df is not None else self.future_df
        oof = self.oof_df if not self.oof_df.empty else None
        return simulate_scenarios(
            panel,
            cfg,
            scenarios,
            models=models,
            future_covariates_df=fut,
            price_col=price_col,
            unit_cost=unit_cost,
            reconcile=reconcile,
            include_inventory_impact=include_inventory_impact,
            lead_time=lead_time,
            lead_time_std=lead_time_std,
            service_level=service_level,
            oof_df=oof,
            inventory_params=inventory_params,
        )
