"""Glass-Box Auto-Forecaster & Autofocus Controller — backward-compatible Layer-5 facade.

Internal callers should import directly from ``policy.*`` and ``autoforecast.*`` so that
``sdk.Forecaster`` sits cleanly above the auto-forecasting engine with zero cycles.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from .autoforecast.assessment import PractitionerAssessmentFrame
from .autoforecast.autofocus_loop import (
    build_next_loop_preview,
    execute_session_pass,
    run_auto_session,
)
from .autoforecast.blueprint import ConfigBlueprint, build_config
from .autoforecast.cli import auto_cli as _main
from .autoforecast.local_executor import (
    apply_learned_weights as _apply_learned_weights,
)
from .autoforecast.local_executor import (
    execute_local_panel_pass as _execute_local_panel_pass,
)
from .autoforecast.pass_diagnostics import (
    summarize_pass_diagnostics as _summarize_pass_diagnostics,
)
from .autoforecast.session_models import (
    AutofocusPassRecord,
    AutoForecastSession,
    NextLoopPreview,
)
from .policy.constants import (
    EXPOSURE_TIERS,
    SCALE_REGIMES,
    classify_scale_regime,
    select_hierarchy_reconciliation_methods,
)
from .policy.panel_profiler import (
    DataProfile,
    DatasetProfile,
    PanelAutoProfile,
    inspect_panel_for_auto,
)
from .policy.schema_inference import (
    infer_columns_and_freq as _infer_columns_and_freq,
)
from .policy.schema_inference import (
    resolve_bq_table_columns as _resolve_bq_table_columns,
)
from .policy.tier_selection import select_default_baselines

if TYPE_CHECKING:
    from .config_schema import RunConfig
    from .profiling.duration import DurationCalibration
    from .sdk import Forecaster
    from .settings import Settings

__all__ = [
    "EXPOSURE_TIERS",
    "SCALE_REGIMES",
    "AutoForecastSession",
    "AutofocusPassRecord",
    "ConfigBlueprint",
    "DataProfile",
    "DatasetProfile",
    "NextLoopPreview",
    "PanelAutoProfile",
    "PractitionerAssessmentFrame",
    "_apply_learned_weights",
    "_execute_local_panel_pass",
    "_infer_columns_and_freq",
    "_main",
    "_resolve_bq_table_columns",
    "_summarize_pass_diagnostics",
    "auto_forecast",
    "build_config",
    "build_next_loop_preview",
    "classify_scale_regime",
    "execute_one_session_pass",
    "inspect_panel_for_auto",
    "select_default_baselines",
    "select_hierarchy_reconciliation_methods",
]


def _sdk_cloud_runner(cfg: RunConfig, *, settings: Settings | None = None) -> dict[str, Any]:
    """Run one cloud pass via ``sdk.Forecaster`` and return diagnostic tables."""
    from .registry.reads import read_oof
    from .sdk import Forecaster

    f = Forecaster(cfg, settings=settings)
    f.run()
    oof_rows = read_oof(f.run_id, limit=None, settings=settings)
    return {
        "run_id": f.run_id,
        "leaderboard_df": f.leaderboard_df(),
        "fva_df": f.fva_df(),
        "horizon_decay_df": f.horizon_decay_df(),
        "bias_df": f.bias_report_df(),
        "attributions_df": f.attributions_df(),
        "oof_df": pd.DataFrame.from_records(oof_rows) if oof_rows else pd.DataFrame(),
    }


def _wrap_session_forecaster(
    session: AutoForecastSession, *, settings: Settings | None = None
) -> Forecaster:
    from .sdk import Forecaster

    champ = session.champion_record()
    cfg = champ.config if champ is not None else session.blueprint.config
    f = Forecaster(cfg, settings=settings)
    f._auto_session = session
    return f


def execute_one_session_pass(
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
) -> Forecaster:
    """Execute one pass on ``session`` and return a :class:`Forecaster` bound to its champion."""
    execute_session_pass(
        session,
        cfg,
        pass_index,
        mutations_applied,
        pass_id=pass_id,
        parent_pass_ids=parent_pass_ids,
        branch_hypothesis=branch_hypothesis,
        mutations_detail=mutations_detail,
        settings=settings,
        cloud_runner=_sdk_cloud_runner,
    )
    return _wrap_session_forecaster(session, settings=settings)


def auto_forecast(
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
) -> Forecaster:
    """Execute the Glass-Box Auto-Forecaster and return a :class:`Forecaster` handle."""
    session = run_auto_session(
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
        autofocus=autofocus,
        autofocus_mode=autofocus_mode,
        max_passes=max_passes,
        max_autofocus_passes=max_autofocus_passes,
        max_minutes=max_minutes,
        max_wall_clock_minutes=max_wall_clock_minutes,
        max_usd=max_usd,
        min_confidence=min_confidence,
        step_by_step=step_by_step,
        execute=execute,
        future_df=future_df,
        ts_id_col=ts_id_col,
        date_col=date_col,
        target_col=target_col,
        freq=freq,
        horizon=horizon,
        run_name=run_name,
        settings=settings,
        cloud_runner=_sdk_cloud_runner,
    )
    return _wrap_session_forecaster(session, settings=settings)


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(_main())
