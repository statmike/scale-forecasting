"""Pure-offline natural-language router for in-memory forecast targets.

Allows ``.ask(...)`` to execute offline with zero GCP credentials, returning
the identical ``BQAgentResponse`` contract paired with canonical Golden SQL.
Imports ``BQAgentResponse`` from ``bq_agent.contracts`` (never ``client.py``),
permanently severing SCC #7.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

from .contracts import BQAgentResponse, GoldenQuery
from .golden_queries import build_golden_queries

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import pandas as pd

_PUNCTUATION_CHARS = "?.,!():;'\""

_CATEGORY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("fva", ("fva", "value added", "waterfall", "complexity", "naive", "lift")),
    (
        "exceptions",
        (
            "exception",
            "bias",
            "over-forecast",
            "under-forecast",
            "tracking signal",
            "triage",
            "stockout",
            "attention",
            "sbc",
            "regime",
        ),
    ),
    (
        "explainability",
        ("driver", "feature", "attribution", "shap", "covariate", "explain", "weight"),
    ),
    (
        "horizon_and_anomalies",
        ("horizon", "decay", "lead time", "step", "coverage", "anomal", "spike", "staleness"),
    ),
    ("forecasts", ("forecast", "yhat", "quantile", "p10", "p50", "p90", "uncertainty", "volume")),
    ("finops_and_realized", ("gpu", "provision", "runtime", "finops", "realized", "actuals")),
    (
        "leaderboard",
        ("win", "won", "best", "lowest", "leaderboard", "rank", "compare", "champion", "wape"),
    ),
    ("executive_summary", ("summary", "scorecard", "s&op", "sop", "overview", "recent")),
)


def _tokenize_question(text: str) -> set[str]:
    """Strip punctuation before filtering out short stop-word tokens."""
    tokens: set[str] = set()
    for raw in text.lower().split():
        cleaned = raw.strip(_PUNCTUATION_CHARS)
        if len(cleaned) > 2:
            tokens.add(cleaned)
    return tokens


def match_golden_query(
    question: str,
    *,
    project_id: str = "your-gcp-project-id",
    dataset_id: str = "scale_forecasting",
) -> GoldenQuery:
    """Match a natural-language ``question`` to the closest ``GoldenQuery`` template."""
    q_lower = question.lower()
    queries = build_golden_queries(project_id, dataset_id)

    best_score = -1
    best_query = queries[0]
    q_tokens = _tokenize_question(q_lower)

    category_hits: dict[str, int] = {}
    for category, keywords in _CATEGORY_KEYWORDS:
        hits = sum(1 for kw in keywords if kw in q_lower)
        if hits > 0:
            category_hits[category] = hits

    for candidate in queries:
        cand_tokens = _tokenize_question(candidate.question)
        overlap = len(q_tokens & cand_tokens) * 3
        overlap += category_hits.get(candidate.category, 0) * 5
        if overlap > best_score:
            best_score = overlap
            best_query = candidate
    return best_query


def _safe_extract_df(target: Any, *names: str) -> pd.DataFrame:
    """Try zero-arg methods or DataFrame attributes on ``target`` in priority order."""
    import pandas as pd

    for name in names:
        attr = getattr(target, name, None)
        if isinstance(attr, pd.DataFrame) and not attr.empty:
            return attr.copy()
        if callable(attr):
            try:
                res = attr()
                if isinstance(res, pd.DataFrame) and not res.empty:
                    return res.copy()
            except Exception as exc:  # noqa: BLE001 - graceful offline fallback across target types
                logger.debug("Offline extraction %s() skipped: %s", name, exc)
                continue
    cell_res = getattr(target, "result", None)
    if cell_res is not None:
        if "leaderboard_df" in names or "leaderboard" in names:
            metrics = getattr(cell_res, "metrics", None)
            if isinstance(metrics, dict) and metrics:
                return pd.DataFrame.from_records(
                    [{"model_type": getattr(cell_res, "model_type", "model"), **metrics}]
                )
        if "predictions_df" in names or "predictions" in names:
            preds = getattr(cell_res, "predictions", None)
            if isinstance(preds, pd.DataFrame) and not preds.empty:
                return preds.copy()
    return pd.DataFrame()


def _infer_run_id(target: Any) -> str:
    rid = getattr(target, "run_id", None)
    if isinstance(rid, str) and rid:
        return rid
    cfg = getattr(target, "config", None) or getattr(target, "_config", None)
    if cfg is not None:
        from ..registry.ids import make_run_id

        try:
            return make_run_id(cfg)
        except Exception:
            logger.debug("offline._infer_run_id could not hash config; falling back", exc_info=True)
    return "offline-run"


def build_offline_sop_summary_df(
    target: Any,
    *,
    run_id: str | None = None,
    default_n_series: int = 0,
) -> pd.DataFrame:
    """Compute a 1-row offline Executive S&OP Scorecard aligned with ``v_executive_sop_summary``."""
    import pandas as pd

    rid = run_id or _infer_run_id(target)
    cfg = getattr(target, "_config", None) or getattr(target, "config", None)
    run_name = getattr(cfg, "run_name", rid) if cfg is not None else rid
    source_table = getattr(getattr(cfg, "data", None), "source_table", None)
    lb = _safe_extract_df(target, "leaderboard_df", "leaderboard")
    preds = _safe_extract_df(target, "predictions_df", "predictions")
    model_col = (
        "model_type" if "model_type" in lb.columns else ("model" if "model" in lb.columns else None)
    )
    champ_model = str(lb.iloc[0][model_col]) if not lb.empty and model_col is not None else None
    champ_wape: float | None = None
    champ_mae: float | None = None
    if not lb.empty:
        for wcol in ("pooled_wape", "wape", "mean_wape"):
            if wcol in lb.columns and pd.notna(lb.iloc[0][wcol]):
                val = float(lb.iloc[0][wcol])
                if math.isfinite(val):
                    champ_wape = val
                    break
        for mcol in ("pooled_mae", "mae", "mean_mae"):
            if mcol in lb.columns and pd.notna(lb.iloc[0][mcol]):
                val = float(lb.iloc[0][mcol])
                if math.isfinite(val):
                    champ_mae = val
                    break
    champ_mase = (
        float(lb.iloc[0]["mase"])
        if not lb.empty and "mase" in lb.columns and pd.notna(lb.iloc[0]["mase"])
        else None
    )
    champ_cov = (
        float(lb.iloc[0]["coverage"])
        if not lb.empty and "coverage" in lb.columns and pd.notna(lb.iloc[0]["coverage"])
        else None
    )
    champ_preds = (
        preds[preds["model_type"].astype(str) == champ_model]
        if not preds.empty and champ_model is not None and "model_type" in preds.columns
        else preds
    )
    date_col = "forecast_date" if "forecast_date" in champ_preds.columns else "ds"

    fva_lift: float | None = None
    baseline_wape: float | None = None
    try:
        fva = _safe_extract_df(target, "fva_df", "fva_cascade_df")
        fcol = (
            "model_type"
            if "model_type" in fva.columns
            else ("model" if "model" in fva.columns else None)
        )
        if not fva.empty and champ_model is not None and fcol is not None:
            frow = fva[fva[fcol].astype(str) == champ_model]
            for lcol in ("fva_pct", "fva_relative_lift_pct"):
                if not frow.empty and lcol in frow.columns and pd.notna(frow.iloc[0][lcol]):
                    fva_lift = float(frow.iloc[0][lcol])
                    break
            for bcol in ("baseline_wape", "baseline_loss"):
                if bcol in fva.columns and fva[bcol].notna().any():
                    baseline_wape = float(fva[bcol].dropna().iloc[0])
                    break
    except Exception as exc:  # noqa: BLE001 - optional FVA frame on minimal offline targets
        logger.debug("Skipping FVA extraction in offline S&OP summary: %s", exc)

    n_bias = 0
    try:
        bias_df = _safe_extract_df(target, "bias_report_df", "bias_df")
        if not bias_df.empty:
            bsub = (
                bias_df[bias_df["model_type"].astype(str) == champ_model]
                if champ_model is not None and "model_type" in bias_df.columns
                else bias_df
            )
            if "bias_status" in bsub.columns:
                statuses = bsub["bias_status"].fillna("").astype(str).str.strip().str.lower()
                n_bias = int(statuses.isin({"over_forecasting", "under_forecasting"}).sum())
            elif "bias_alert" in bsub.columns:
                n_bias = int(bsub["bias_alert"].fillna(False).astype(bool).sum())
    except Exception as exc:  # noqa: BLE001 - optional bias frame on minimal offline targets
        logger.debug("Skipping bias extraction in offline S&OP summary: %s", exc)

    n_series = (
        int(champ_preds["ts_id"].nunique())
        if not champ_preds.empty and "ts_id" in champ_preds.columns
        else default_n_series
    )
    n_models = (
        int(lb[model_col].nunique())
        if not lb.empty and model_col is not None
        else (1 if champ_model else 0)
    )
    horizon_start = (
        champ_preds[date_col].min()
        if not champ_preds.empty and date_col in champ_preds.columns
        else None
    )
    horizon_end = (
        champ_preds[date_col].max()
        if not champ_preds.empty and date_col in champ_preds.columns
        else None
    )
    mean_width: float | None = None
    if (
        not champ_preds.empty
        and "yhat_upper" in champ_preds.columns
        and "yhat_lower" in champ_preds.columns
    ):
        widths = pd.to_numeric(champ_preds["yhat_upper"], errors="coerce") - pd.to_numeric(
            champ_preds["yhat_lower"], errors="coerce"
        )
        if widths.notna().any():
            mean_width = float(widths.mean())

    exception_rate = float(n_bias / n_series) if n_series > 0 else 0.0
    total_units = (
        float(pd.to_numeric(champ_preds["yhat"], errors="coerce").sum())
        if not champ_preds.empty and "yhat" in champ_preds.columns
        else 0.0
    )
    total_lower = (
        float(pd.to_numeric(champ_preds["yhat_lower"], errors="coerce").sum())
        if not champ_preds.empty and "yhat_lower" in champ_preds.columns
        else 0.0
    )
    total_upper = (
        float(pd.to_numeric(champ_preds["yhat_upper"], errors="coerce").sum())
        if not champ_preds.empty and "yhat_upper" in champ_preds.columns
        else 0.0
    )

    return pd.DataFrame.from_records(
        [
            {
                # Canonical v_executive_sop_summary columns:
                "run_id": rid,
                "created_at": None,
                "status": "COMPLETED",
                "source_table": source_table,
                "n_series": n_series,
                "n_models": n_models,
                "runtime_seconds": None,
                "champion_model": champ_model,
                "champion_pooled_wape": champ_wape,
                "champion_pooled_mae": champ_mae,
                "baseline_wape": baseline_wape,
                "fva_relative_lift_pct": fva_lift,
                "horizon_start_date": horizon_start,
                "horizon_end_date": horizon_end,
                "total_forecast_units": total_units,
                "mean_interval_width": mean_width,
                "n_exception_series": n_bias,
                "exception_rate": exception_rate,
                "n_gpu_waste_jobs": 0,
                # Backward-compatible offline scorecard aliases:
                "run_name": run_name,
                "champion_wape": champ_wape,
                "champion_mase": champ_mase,
                "champion_coverage": champ_cov,
                "fva_lift_pct": fva_lift,
                "horizon_dates": (
                    int(champ_preds[date_col].nunique())
                    if not champ_preds.empty and date_col in champ_preds.columns
                    else 0
                ),
                "total_lower_bound_units": total_lower,
                "total_upper_bound_units": total_upper,
                "n_bias_alert_skus": n_bias,
            }
        ]
    )


def ask_offline(
    target: Any,
    question: str,
    *,
    project_id: str = "your-gcp-project-id",
    dataset_id: str = "scale_forecasting",
    conversation_id: str | None = None,
) -> BQAgentResponse:
    """Answer ``question`` from in-memory ``target`` DataFrames."""
    import pandas as pd

    if not isinstance(question, str) or not question.strip():
        from ..errors import ConfigError

        raise ConfigError("question must be a non-empty string")

    golden = match_golden_query(question, project_id=project_id, dataset_id=dataset_id)
    run_id = _infer_run_id(target)
    conv_id = conversation_id or f"offline-{run_id}"

    df = pd.DataFrame()
    summary_lines: list[str] = []

    if golden.category == "executive_summary":
        df = _safe_extract_df(target, "sop_summary_df")
        if not df.empty:
            champ = df.iloc[0].get("champion_model", "champion")
            raw_units = df.iloc[0].get("total_forecast_units", 0.0)
            units = (
                float(raw_units) if pd.notna(raw_units) and math.isfinite(float(raw_units)) else 0.0
            )
            summary_lines.append(
                f"Executive S&OP rollup for `{run_id}`: champion `{champ}` forecasts "
                f"{units:,.2f} total units."
            )
    elif golden.category == "fva":
        df = _safe_extract_df(target, "fva_df", "fva_cascade_df")
        if not df.empty:
            summary_lines.append(
                f"Computed Forecast Value Added (FVA) across {len(df)} model stage(s) "
                f"for `{run_id}`."
            )
    elif golden.category == "exceptions":
        df = _safe_extract_df(target, "exceptions_df", "bias_report_df", "bias_df")
        summary_lines.append(
            f"Evaluated planner bias & exception triage for `{run_id}` ({len(df)} flagged row(s))."
        )
    elif golden.category == "horizon_and_anomalies":
        if "anomal" in question.lower() or "spike" in question.lower():
            df = _safe_extract_df(target, "detect_anomalies_df")
            summary_lines.append(
                f"Inspected historical anomalies for `{run_id}` ({len(df)} row(s))."
            )
        else:
            df = _safe_extract_df(target, "horizon_decay_df")
            summary_lines.append(
                f"Computed step-by-step horizon accuracy decay for `{run_id}` "
                f"({len(df)} step row(s))."
            )
    elif golden.category == "forecasts":
        df = _safe_extract_df(target, "predictions_df", "predictions")
        if not df.empty and "yhat" in df.columns:
            # Filter to the champion model when multiple models are present to avoid
            # inflating cumulative forecast volume by the number of bakeoff models.
            vol_df = df
            if "model_type" in df.columns and df["model_type"].nunique() > 1:
                lb = _safe_extract_df(target, "leaderboard_df", "leaderboard")
                mcol = (
                    "model_type"
                    if "model_type" in lb.columns
                    else ("model" if "model" in lb.columns else None)
                )
                if not lb.empty and mcol is not None:
                    champ = str(lb.iloc[0][mcol])
                    matched = df[df["model_type"].astype(str) == champ]
                    if not matched.empty:
                        vol_df = matched
            total_vol = float(pd.to_numeric(vol_df["yhat"], errors="coerce").sum())
            summary_lines.append(
                f"Forward forecast table for `{run_id}` contains {len(vol_df)} row(s) "
                f"(cumulative `yhat` = {total_vol:,.2f})."
            )
    elif golden.category == "explainability":
        df = _safe_extract_df(target, "feature_attributions_df", "promo_elasticity_df")
        summary_lines.append(f"Extracted driver attributions for `{run_id}` ({len(df)} row(s)).")

    if df.empty:
        df = _safe_extract_df(
            target, "leaderboard_df", "leaderboard", "predictions_df", "predictions"
        )
        model_col = (
            "model_type"
            if "model_type" in df.columns
            else ("model" if "model" in df.columns else None)
        )
        if not df.empty and model_col is not None:
            top_model = str(df.iloc[0][model_col])
            wape_txt = ""
            for col in ("pooled_wape", "wape", "mean_wape", "score"):
                if col in df.columns and pd.notna(df.iloc[0][col]):
                    wape_txt = f" ({col}={float(df.iloc[0][col]):.4f})"
                    break
            summary_lines.append(
                f"Top-ranked model on `{run_id}` is `{top_model}`{wape_txt} across "
                f"{len(df)} candidate(s)."
            )

    if not summary_lines:
        summary_lines.append(
            f"Answered offline for `{run_id}` using matched BigQuery Golden SQL template "
            f"(`{golden.category}`)."
        )

    return BQAgentResponse(
        question=question.strip(),
        answer=" ".join(summary_lines),
        sql=golden.sql,
        df=df,
        chart_spec=None,
        conversation_id=conv_id,
        agent_name="offline-workbench-router",
        run_id=run_id,
        mode="offline",
    )
