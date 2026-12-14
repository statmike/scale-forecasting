"""Tabular DataFrame builders for review leaderboards, forecasts, cohorts, and attributions."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from ..registry.rows import METRIC_COLUMNS
from .records import BacktestCohort, RunReview
from .records import first_date as _first_date
from .records import num as _num


def build_leaderboard_frame(review: RunReview, *, all_metrics: bool = False) -> pd.DataFrame:
    """Convert a `RunReview` into a ranked pandas ``DataFrame`` (pure, offline).

    Includes core ranking columns (`rank`, `model_type`, `family`, `is_ensemble`, `compute_engine`,
    `n_series`, `score`, `pooled_wape`, `n_comparable_series`), key accuracy and interval metrics
    (`mean_wape`, `mean_smape`, `mean_mase`, `mean_rmsse`, `mean_mae`, `mean_rmse`,
    `mean_coverage`, `mean_interval_score`), runtime/reliability (`mean_fit_seconds`,
    `median_fit_seconds`, `no_artifact_rate`, `n_predictions`), and ensemble lift
    (`lift_vs_best_base`, `lift_pct`). When ``all_metrics=True``, appends ``mean_<metric>`` and
    ``p50_<metric>`` for every metric in `METRIC_COLUMNS`.
    """
    import pandas as pd

    from ..models import base_model_name

    lift_map = {(e.model_type): e for e in review.ensemble_lift}
    records: list[dict[str, Any]] = []
    for idx, m in enumerate(review.models, start=1):
        lift = lift_map.get(m.model_type)
        row: dict[str, Any] = {
            "rank": idx,
            "model_type": m.model_type,
            "base_model": m.base_model
            or (m.model_type if m.is_ensemble else base_model_name(m.model_type)),
            "family": m.family,
            "scope_capability": m.scope_capability,
            "training_mode": m.training_mode,
            "cov_profile": m.cov_profile,
            "is_univariate": m.is_univariate,
            "covariates_used": m.covariates_used,
            "model_spec_hash": m.model_spec_hash,
            "borrowed_from_run_id": m.borrowed_from_run_id,
            "n_borrowed": m.n_borrowed,
            "is_ensemble": m.is_ensemble,
            "ensemble_id": m.ensemble_id,
            "compute_engine": m.compute_engine,
            "n_series": m.n_series,
            "decision_metric": review.decision_metric,
            "score": m.score,
            "pooled_wape": m.pooled_wape,
            "n_comparable_series": m.n_comparable_series,
            "mean_wape": m.metric_means.get("wape"),
            "mean_smape": m.metric_means.get("smape"),
            "mean_mase": m.metric_means.get("mase"),
            "mean_rmsse": m.metric_means.get("rmsse"),
            "mean_mae": m.metric_means.get("mae"),
            "mean_rmse": m.metric_means.get("rmse"),
            "mean_coverage": m.metric_means.get("coverage"),
            "mean_interval_score": m.metric_means.get("interval_score"),
            "mean_fit_seconds": m.mean_fit_seconds,
            "median_fit_seconds": m.median_fit_seconds,
            "no_artifact_rate": m.no_artifact_rate,
            "n_predictions": m.n_predictions,
            "lift_vs_best_base": lift.lift if lift is not None else None,
            "lift_pct": lift.lift_pct if lift is not None else None,
        }
        if all_metrics:
            for col in METRIC_COLUMNS:
                row[f"mean_{col}"] = m.metric_means.get(col)
                row[f"p50_{col}"] = m.metric_p50.get(col)
        records.append(row)
    if not records:
        return pd.DataFrame(
            columns=[
                "rank",
                "model_type",
                "base_model",
                "family",
                "scope_capability",
                "training_mode",
                "cov_profile",
                "is_univariate",
                "covariates_used",
                "model_spec_hash",
                "borrowed_from_run_id",
                "n_borrowed",
                "is_ensemble",
                "ensemble_id",
                "compute_engine",
                "n_series",
                "decision_metric",
                "score",
                "pooled_wape",
                "n_comparable_series",
                "mean_wape",
                "mean_smape",
                "mean_mase",
                "mean_rmsse",
                "mean_mae",
                "mean_rmse",
                "mean_coverage",
                "mean_interval_score",
                "mean_fit_seconds",
                "median_fit_seconds",
                "no_artifact_rate",
                "n_predictions",
                "lift_vs_best_base",
                "lift_pct",
            ]
        )
    return pd.DataFrame.from_records(records)


def build_predictions_frame(
    pred_rows: list[dict[str, Any]],
    *,
    oof_rows: list[dict[str, Any]] | None = None,
    history_rows: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Stack historical observations, out-of-fold backtests, and forward predictions into one tidy
    ``DataFrame`` (pure, offline).

    Columns: ``ts_id``, ``segment`` (``"history"`` / ``"oof"`` / ``"forecast"``), ``model_type``,
    ``ds``, ``y_true``, ``yhat``, ``yhat_lower``, ``yhat_upper``, ``fold_id``.
    """
    import pandas as pd

    cols = [
        "ts_id",
        "segment",
        "model_type",
        "ds",
        "y_true",
        "yhat",
        "yhat_lower",
        "yhat_upper",
        "fold_id",
    ]
    records: list[dict[str, Any]] = []
    for r in history_rows or []:
        records.append(
            {
                "ts_id": str(r["ts_id"]),
                "segment": "history",
                "model_type": "actual",
                "ds": _first_date(r, "ds", "forecast_date"),
                "y_true": _num(r.get("y") if "y" in r else r.get("y_true")),
                "yhat": None,
                "yhat_lower": None,
                "yhat_upper": None,
                "fold_id": None,
            }
        )
    for r in oof_rows or []:
        records.append(
            {
                "ts_id": str(r["ts_id"]),
                "segment": "oof",
                "model_type": str(r["model_type"]),
                "ds": _first_date(r, "forecast_date", "ds"),
                "y_true": _num(r.get("y_true")),
                "yhat": _num(r.get("yhat")),
                "yhat_lower": _num(r.get("yhat_lower")),
                "yhat_upper": _num(r.get("yhat_upper")),
                "fold_id": r.get("fold_id"),
            }
        )
    for r in pred_rows:
        records.append(
            {
                "ts_id": str(r["ts_id"]),
                "segment": "forecast",
                "model_type": str(r["model_type"]),
                "ds": _first_date(r, "forecast_date", "ds"),
                "y_true": None,
                "yhat": _num(r.get("yhat")),
                "yhat_lower": _num(r.get("yhat_lower")),
                "yhat_upper": _num(r.get("yhat_upper")),
                "fold_id": None,
            }
        )
    if not records:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame.from_records(records, columns=cols)
    return df.sort_values(["ts_id", "segment", "model_type", "ds"]).reset_index(drop=True)


def _hierarchy_level_label(ts_id: str) -> str:
    """Classify a hierarchical ``ts_id`` into ``total``, ``aggregate``, or ``bottom`` (pure)."""
    if ts_id == "__total__":
        return "total"
    if "/" in ts_id or "=" in ts_id:
        return "aggregate"
    return "bottom"


def _default_hierarchy_model(models: pd.Series) -> str:
    """Prefer a reconciled model (e.g. ``*_mint_shrink``) when ``model_type`` is omitted."""
    unique = [str(m) for m in dict.fromkeys(models.astype(str))]
    for suffix in (
        "_cross_temporal_mint",
        "_mint_shrink",
        "_wls_var",
        "_wls_struct",
        "_ols",
        "_middle_out",
        "_top_down",
        "_bottom_up",
    ):
        for m in unique:
            if m.endswith(suffix):
                return m
    return unique[0] if unique else ""


def build_hierarchy_frame(pred_rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Summarize hierarchical predictions by model and level, verifying additive coherence
    ($\\max_t |\\hat{y}_{\\text{total},t} - \\sum_{b \\in \\text{bottom}} \\hat{y}_{b,t}|$) (pure).
    """
    import pandas as pd

    cols = [
        "model_type",
        "level",
        "n_series",
        "n_points",
        "mean_yhat",
        "sum_yhat",
        "max_coherence_residual",
    ]
    if not pred_rows:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame.from_records(pred_rows)
    df["ts_id"] = df["ts_id"].astype(str)
    df["level"] = df["ts_id"].map(_hierarchy_level_label)
    date_col = "forecast_date" if "forecast_date" in df.columns else "ds"

    records: list[dict[str, Any]] = []
    for model_type, m_grp in df.groupby("model_type", sort=True):
        tot = m_grp[m_grp["level"] == "total"].groupby(date_col)["yhat"].sum()
        bot = m_grp[m_grp["level"] == "bottom"].groupby(date_col)["yhat"].sum()
        residual: float | None = None
        if not tot.empty and not bot.empty:
            aligned = pd.concat([tot.rename("total"), bot.rename("bottom")], axis=1).dropna()
            if not aligned.empty:
                residual = float((aligned["total"] - aligned["bottom"]).abs().max())
        for lvl in ("total", "aggregate", "bottom"):
            l_grp = m_grp[m_grp["level"] == lvl]
            if l_grp.empty:
                continue
            records.append(
                {
                    "model_type": str(model_type),
                    "level": lvl,
                    "n_series": int(l_grp["ts_id"].nunique()),
                    "n_points": len(l_grp),
                    "mean_yhat": float(l_grp["yhat"].astype(float).mean()),
                    "sum_yhat": float(l_grp["yhat"].astype(float).sum()),
                    "max_coherence_residual": residual,
                }
            )
    return pd.DataFrame.from_records(records, columns=cols)


def build_cohorts_frame(review: RunReview) -> pd.DataFrame:
    """Convert a `RunReview`'s per-model `BacktestCohort` and comparable holdout metrics into a
    tidy ``DataFrame`` (pure, offline).

    Exposes ``v_backtest_coverage`` and ``v_model_leaderboard_comparable`` side-by-side so you can
    inspect achieved fold counts (`fold_histogram`), refit modes (`per_fold` / `recondition` /
    `extrapolate` / `unsupported`), `staleness_gap` (cost of never refitting), and holdout-fold
    `pooled_wape` alongside the fleet mean `score`.
    """
    import pandas as pd

    cols = [
        "model_type",
        "family",
        "is_ensemble",
        "n_series",
        "score",
        "pooled_wape",
        "n_comparable_series",
        "n_full",
        "n_reduced",
        "n_unscored",
        "n_failed",
        "n_not_requested",
        "fold_histogram",
        "refit_modes",
        "staleness_gap",
    ]
    if not review.models:
        return pd.DataFrame(columns=cols)

    records: list[dict[str, Any]] = []
    for m in review.models:
        c = m.cohort or BacktestCohort()
        hist_str = ", ".join(f"{k}f:{v}" for k, v in c.fold_histogram.items()) or "none"
        modes_str = ", ".join(f"{k}:{v}" for k, v in c.refit_modes.items()) or "none"
        records.append(
            {
                "model_type": m.model_type,
                "family": m.family,
                "is_ensemble": m.is_ensemble,
                "n_series": m.n_series if m.n_series is not None else c.n_series,
                "score": m.score,
                "pooled_wape": m.pooled_wape,
                "n_comparable_series": m.n_comparable_series,
                "n_full": c.n_full,
                "n_reduced": c.n_reduced,
                "n_unscored": c.n_unscored,
                "n_failed": c.n_failed,
                "n_not_requested": c.n_not_requested,
                "fold_histogram": hist_str,
                "refit_modes": modes_str,
                "staleness_gap": c.staleness_gap,
            }
        )
    return pd.DataFrame.from_records(records, columns=cols)


def build_ensemble_weights_frame(
    best_params_rows: list[dict[str, Any]] | pd.DataFrame,
) -> pd.DataFrame:
    """Unpack learned ensemble stacking weights from `read_best_params` rows or a
    `build_best_params_frame` ``DataFrame`` into a long-form ``DataFrame`` (pure, offline).

    Columns: ``ts_id``, ``ensemble_model``, ``strategy``, ``base_model``, ``weight``, ``wape``.
    """
    import json

    import pandas as pd

    cols = ["ts_id", "ensemble_model", "strategy", "base_model", "weight", "wape"]
    raw_list: Sequence[Mapping[Any, Any]]
    if isinstance(best_params_rows, pd.DataFrame):
        if best_params_rows.empty:
            return pd.DataFrame(columns=cols)
        raw_list = best_params_rows.to_dict(orient="records")
    else:
        raw_list = list(best_params_rows)
    if not raw_list:
        return pd.DataFrame(columns=cols)

    records: list[dict[str, Any]] = []
    for r in raw_list:
        m_type = str(r.get("model_type") or "")
        is_ens = (
            bool(r.get("is_ensemble"))
            or (r.get("ensemble_id") is not None)
            or m_type.startswith("ensemble_")
        )
        if not is_ens:
            continue
        raw_bp = r.get("best_params")
        parsed: Any = None
        if isinstance(raw_bp, dict):
            parsed = raw_bp
        elif isinstance(raw_bp, str) and raw_bp:
            try:
                parsed = json.loads(raw_bp)
            except ValueError:
                parsed = None
        if not isinstance(parsed, dict) or not parsed:
            continue
        strategy = m_type.removeprefix("ensemble_")
        for base_model, weight in sorted(parsed.items()):
            w_val = _num(weight)
            if w_val is None:
                continue
            records.append(
                {
                    "ts_id": str(r.get("ts_id") or ""),
                    "ensemble_model": m_type,
                    "strategy": strategy,
                    "base_model": str(base_model),
                    "weight": w_val,
                    "wape": _num(r.get("wape")),
                }
            )
    if not records:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame.from_records(records, columns=cols)


def build_attributions_frame(
    rows: list[dict[str, Any]],
    *,
    level: str = "global",
) -> pd.DataFrame:
    """Unpack Tier 1 (``level="global"``) or Tier 2 (``level="local"``) attribution rows into a
    tidy ``DataFrame`` (pure, offline).

    - ``level="global"`` unpacks ``fit_diagnostics["feature_attributions"]`` into columns
      ``["ts_id", "model_type", "compute_engine", "feature", "importance"]`` sorted by
      ``ts_id, model_type, importance DESC``.
    - ``level="local"`` unpacks per-horizon-step ``explanations`` JSON into columns
      ``["ts_id", "model_type", "compute_engine", "forecast_date", "yhat", "baseline_score",
      "feature", "attribution"]`` sorted by ``ts_id, model_type, forecast_date``.
    """
    import json

    import pandas as pd

    if level == "local":
        cols = [
            "ts_id",
            "model_type",
            "compute_engine",
            "forecast_date",
            "yhat",
            "baseline_score",
            "feature",
            "attribution",
        ]
        if not rows:
            return pd.DataFrame(columns=cols)
        records: list[dict[str, Any]] = []
        for r in rows:
            raw_exp = r.get("explanations")
            if isinstance(raw_exp, str) and raw_exp:
                try:
                    parsed = json.loads(raw_exp)
                except ValueError:
                    continue
            elif isinstance(raw_exp, dict):
                parsed = raw_exp
            else:
                continue
            attrs = parsed.get("attributions") if isinstance(parsed, dict) else None
            if not isinstance(attrs, dict) or not attrs:
                continue
            baseline = parsed.get("baseline_score", 0.0)
            baseline_val = (
                float(baseline)
                if isinstance(baseline, (int, float)) and math.isfinite(float(baseline))
                else 0.0
            )
            fdate_raw = _first_date(r, "forecast_date")
            if fdate_raw is None:
                continue
            fdate = (
                fdate_raw.tz_convert("UTC").tz_localize(None)
                if fdate_raw.tzinfo is not None
                else fdate_raw
            )
            yhat_raw = r.get("yhat")
            yhat_val = (
                float(yhat_raw)
                if isinstance(yhat_raw, (int, float)) and math.isfinite(float(yhat_raw))
                else float("nan")
            )
            for feat, val in sorted(
                attrs.items(),
                key=lambda kv: -abs(float(kv[1])) if isinstance(kv[1], (int, float)) else 0.0,
            ):
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    records.append(
                        {
                            "ts_id": str(r.get("ts_id") or ""),
                            "model_type": str(r.get("model_type") or ""),
                            "compute_engine": r.get("compute_engine"),
                            "forecast_date": fdate,
                            "yhat": yhat_val,
                            "baseline_score": baseline_val,
                            "feature": str(feat),
                            "attribution": float(val),
                        }
                    )
        if not records:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame.from_records(records, columns=cols)

    cols = ["ts_id", "model_type", "compute_engine", "feature", "importance"]
    if not rows:
        return pd.DataFrame(columns=cols)
    records = []
    for r in rows:
        raw_diag = r.get("fit_diagnostics")
        if isinstance(raw_diag, str) and raw_diag:
            try:
                parsed = json.loads(raw_diag)
            except ValueError:
                continue
        elif isinstance(raw_diag, dict):
            parsed = raw_diag
        else:
            continue
        f_attrs = parsed.get("feature_attributions") if isinstance(parsed, dict) else None
        if not isinstance(f_attrs, dict) or not f_attrs:
            continue
        for feat, val in sorted(
            f_attrs.items(),
            key=lambda kv: -float(kv[1]) if isinstance(kv[1], (int, float)) else 0.0,
        ):
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                records.append(
                    {
                        "ts_id": str(r.get("ts_id") or ""),
                        "model_type": str(r.get("model_type") or ""),
                        "compute_engine": r.get("compute_engine"),
                        "feature": str(feat),
                        "importance": float(val),
                    }
                )
    if not records:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame.from_records(records, columns=cols)


hierarchy_level_label = _hierarchy_level_label
default_hierarchy_model = _default_hierarchy_model
