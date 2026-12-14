"""Matplotlib visualization suite for run progress, leaderboards, calibration, and forecasts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Any

import pandas as pd

from ..capacity import AWAITING_CAPACITY
from ..device_audit import verdict_label
from ..errors import require_extra
from ..registry.rows import EMITTED
from .calibration import build_calibration_frames
from .frames import (
    build_ensemble_weights_frame,
)
from .frames import (
    default_hierarchy_model as _default_hierarchy_model,
)
from .frames import (
    hierarchy_level_label as _hierarchy_level_label,
)
from .records import (
    CalibrationReport,
    RunProgress,
    RunReview,
)
from .records import (
    sort_key as _sort_key,
)

if TYPE_CHECKING:
    pass

# Shared immutable Google-inspired color palette across all review charts.
_PALETTE: tuple[str, ...] = (
    "#1A73E8",
    "#34A853",
    "#FBBC04",
    "#EA4335",
    "#9334E6",
    "#00ACC1",
    "#F06292",
    "#7CB342",
)

#
# Palette validated with the dataviz skill's checker (do not eyeball / re-pick by taste):
#   - base vs ensemble #0072B2/#E69F00 — CVD ΔE 29.2 (PASS); the orange's sub-3:1 surface contrast
#     is relieved by the direct value label every bar carries.
#   - status green/blue/vermillion #009E73/#0072B2/#D55E00 (PASS separation); pending is gray
#     #999999 by design (a status, not a categorical hue) and every bar is annotated with its status
#     text, so identity is never colour-alone.
#   - AWAITING_CAPACITY and EMITTED share PENDING's gray on purpose rather than taking a seventh and
#     eighth hue: all three are the same fact to a reader scanning the chart (this family has not
#     started), the status text on the bar carries the difference, and a new hue would have to be
#     re-validated for CVD separation against six existing ones to add nothing.
_BASE_COLOR = "#0072B2"
_ENSEMBLE_COLOR = "#E69F00"
_STATUS_COLORS: Mapping[str | None, str] = MappingProxyType(
    {
        "COMPLETED": "#009E73",
        "RUNNING": "#0072B2",
        "PENDING": "#999999",
        AWAITING_CAPACITY: "#999999",
        EMITTED: "#999999",
        "FAILED": "#D55E00",
        "PARTIAL": "#E69F00",
        "CANCELLED": "#CC79A7",
    }
)
_STATUS_DEFAULT = "#999999"


def _human_age(seconds: float) -> str:
    """A quiet-time as a short human age — ``42s`` / ``22m`` / ``3.1h``, for a bar-end label."""
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.1f}h"


def _reportable_verdicts(progress: RunProgress) -> dict[str, str]:
    """``{family: verdict}`` for the probed families whose verdict is worth showing (pure).

    Empty when no probe ran. ``TRUST_REGISTRY`` is dropped: it is what the bar's own status colour
    already says (terminal, or never launched), so surfacing it would put a word on every row and
    bury the two that matter — ``LOST`` and ``STALE_REGISTRY``.
    """
    if progress.probe is None:
        return {}
    from ..probes.vocabulary import VERDICT_TRUST_REGISTRY

    return {
        v.family: v.verdict for v in progress.probe.families if v.verdict != VERDICT_TRUST_REGISTRY
    }


def _pyplot() -> ModuleType:
    """``matplotlib.pyplot``, imported lazily behind the ``notebook`` extra.

    Every plot helper in this module goes through here, so matplotlib never touches the
    near-instant ``import scale_forecasting`` path and a core-only install fails with the install
    line for the extra rather than a ``ModuleNotFoundError`` from inside a chart.
    """
    require_extra("notebook", purpose="Plotting")
    import matplotlib.pyplot as plt

    return plt


def plot_progress(progress: RunProgress, *, ax: Any = None, title: str | None = None) -> Any:
    """Render a `RunProgress` as a per-family progress bar chart and return the matplotlib ``Axes``.

    One horizontal bar per family — length is the fraction of expected cells that have landed,
    colour is the family's job status (`_STATUS_COLORS`) — with the ``done/expected`` count and
    status labelled at the bar end (the label doubles as the status's secondary encoding). Families
    keep DAG order, ensemble last. matplotlib imports lazily so it never touches the package import;
    an empty run renders an empty titled axes rather than raising.

    A non-terminal family also gets its ``quiet_seconds`` in the label (``quiet 22m``): the bar of a
    job that died mid-run stops moving and its status stays ``RUNNING``, so without this a dead run
    and a slow one are pixel-identical. It is reported as an age, not flagged against a threshold —
    a family that writes its cells at job end is legitimately quiet the whole time, and a
    cry-wolf marker teaches the reader to ignore it. When a `probes.reconcile.ProbeReport` is
    attached (``monitor_run(probe=True)``), its verdict replaces the age for the families it
    covers, since a live reading beats an inference from silence.

    A family that finished with a device verdict gets two more words at the end of its label
    (``gpu used`` / ``gpu idle`` / ``no gpu``). A GPU family's bar is otherwise indistinguishable
    from a CPU family's, which is the whole reason the accelerator went twenty-one jobs without
    anyone noticing it was doing nothing.
    """
    plt = _pyplot()

    heading = title or f"{progress.run_id} — {progress.status or 'unknown'}"
    if progress.fraction is not None:
        heading += f" — {progress.fraction:.0%} of cells landed"
    if ax is None:
        _, ax = plt.subplots(figsize=(10, max(2.0, 0.6 * len(progress.families) + 1)))
    ax.set_title(heading if progress.families else f"{heading} (no families)")
    if not progress.families:
        return ax

    fams = list(reversed(progress.families))  # first family on top
    ys = range(len(fams))
    ax.barh(
        list(ys),
        [f.fraction if f.fraction is not None else 0.0 for f in fams],
        height=0.6,
        color=[_STATUS_COLORS.get(f.status, _STATUS_DEFAULT) for f in fams],
    )
    verdicts = _reportable_verdicts(progress)
    for y, f in zip(ys, fams, strict=True):
        expected = f.n_expected if f.n_expected is not None else "?"
        label = f"{f.n_done}/{expected} · {f.status or 'pending'}"
        if (verdict := verdicts.get(f.family)) is not None:
            label += f" · {verdict.lower().replace('_', ' ')}"
        elif (f.status or "").upper() == "RUNNING" and f.quiet_seconds is not None:
            label += f" · quiet {_human_age(f.quiet_seconds)}"
        # Appended rather than chained into the ladder above: liveness and cost are different
        # questions, and a finished GPU family has an answer to both.
        if (device := verdict_label(f.device_verdict)) is not None:
            label += f" · {device}"
        ax.text(
            (f.fraction if f.fraction is not None else 0.0) + 0.01,
            y,
            label,
            va="center",
            fontsize=9,
        )
    ax.set_yticks(list(ys))
    ax.set_yticklabels([f.family for f in fams])
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("fraction of expected cells landed")
    return ax


def plot_leaderboard(
    review: RunReview, *, ax: Any = None, top: int | None = None, title: str | None = None
) -> Any:
    """Render a `RunReview`'s scored models as a ranked bar chart; return the matplotlib ``Axes``.

    One horizontal bar per model, best (lowest decision-metric error) on top, coloured base vs.
    ensemble (`_BASE_COLOR`/`_ENSEMBLE_COLOR`) with a legend when both are present and the score
    labelled at each bar end. Unscored models (no backtest) are dropped. ``top`` caps the bar count.
    matplotlib imports lazily; a review with no scored model renders an empty titled axes.
    """
    plt = _pyplot()

    scored = [m for m in review.models if m.score is not None]
    if top is not None:
        scored = scored[:top]
    heading = title or f"{review.run_id} — model leaderboard ({review.decision_metric})"
    if ax is None:
        _, ax = plt.subplots(figsize=(10, max(2.0, 0.5 * len(scored) + 1)))
    ax.set_title(heading if scored else f"{heading} (no scored models)")
    if not scored:
        return ax

    ranked = list(reversed(scored))  # best on top
    ys = range(len(ranked))
    ax.barh(
        list(ys),
        [m.score for m in ranked],
        height=0.6,
        color=[_ENSEMBLE_COLOR if m.is_ensemble else _BASE_COLOR for m in ranked],
    )
    for y, m in zip(ys, ranked, strict=True):
        ax.text(m.score, y, f" {m.score:.4g}", va="center", fontsize=9)
    max_score = max((float(m.score) for m in ranked if m.score is not None), default=0.0)
    if max_score > 0:
        ax.set_xlim(0, max_score * 1.32)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([m.model_type for m in ranked])
    ax.set_xlabel(f"mean {review.decision_metric} (lower is better)")
    if any(m.is_ensemble for m in ranked) and any(not m.is_ensemble for m in ranked):
        from matplotlib.patches import Patch

        ax.legend(
            handles=[
                Patch(color=_BASE_COLOR, label="base model"),
                Patch(color=_ENSEMBLE_COLOR, label="ensemble"),
            ],
            loc="lower right",
            fontsize=9,
        )
    return ax


def plot_metric_distribution(
    review: RunReview, *, metric: str | None = None, ax: Any = None, title: str | None = None
) -> Any:
    """Render each model's cross-series spread for one metric (p10–p90 range, p50 dot) as ``Axes``.

    One row per scored model: a thin line from the 10th to the 90th cross-series percentile with a
    marker at the median, coloured base vs. ensemble — the distribution shape (not just the mean) of
    a metric across every series, read straight off the server-side aggregates so it holds at scale.
    ``metric`` defaults to the run's decision metric. matplotlib imports lazily; a review with no
    aggregated percentiles renders an empty titled axes.
    """
    plt = _pyplot()

    chosen = metric or review.decision_metric
    rows = [m for m in review.models if m.metric_p50.get(chosen) is not None]
    heading = title or f"{review.run_id} — {chosen} across series (p10–p50–p90)"
    if ax is None:
        _, ax = plt.subplots(figsize=(10, max(2.0, 0.5 * len(rows) + 1)))
    ax.set_title(heading if rows else f"{heading} (no aggregated percentiles)")
    if not rows:
        return ax

    ordered = sorted(rows, key=lambda m: _sort_key(m.metric_p50.get(chosen)), reverse=True)
    for y, m in enumerate(ordered):
        color = _ENSEMBLE_COLOR if m.is_ensemble else _BASE_COLOR
        lo = m.metric_p10.get(chosen)
        hi = m.metric_p90.get(chosen)
        mid = m.metric_p50[chosen]
        if lo is not None and hi is not None:
            ax.hlines(y, lo, hi, color=color, linewidth=2)
        ax.plot(mid, y, "o", color=color, markersize=8)
    ax.set_yticks(range(len(ordered)))
    ax.set_yticklabels([m.model_type for m in ordered])
    ax.set_xlabel(f"{chosen} (p10–p90 range, dot = median)")
    if any(m.is_ensemble for m in ordered) and any(not m.is_ensemble for m in ordered):
        from matplotlib.lines import Line2D

        ax.legend(
            handles=[
                Line2D([0], [0], color=_BASE_COLOR, marker="o", label="base model"),
                Line2D([0], [0], color=_ENSEMBLE_COLOR, marker="o", label="ensemble"),
            ],
            loc="lower right",
            fontsize=9,
        )
    return ax


def plot_forecasts_frame(
    frame: pd.DataFrame,
    *,
    ts_id: str | None = None,
    ts_ids: Sequence[str] | None = None,
    models: Sequence[str] | None = None,
    max_series: int = 3,
    history_tail: int | None = None,
    ax: Any = None,
    title: str | None = None,
) -> Any:
    """Plot historical actuals, out-of-fold backtests, and forward predictions with 80% intervals
    from a `build_predictions_frame` ``DataFrame`` (pure, offline).

    Renders up to ``max_series`` subplots (one per ``ts_id``) and returns the matplotlib ``Axes``
    (or array of ``Axes`` when multiple series are plotted).
    """
    plt = _pyplot()
    import pandas as pd

    if frame.empty:
        if ax is None:
            _, ax = plt.subplots(figsize=(10, 3))
        ax.set_title(f"{title or 'Forecasts'} (no rows)")
        return ax

    df = frame.copy()
    if "ds" not in df.columns and "forecast_date" in df.columns:
        df["ds"] = pd.to_datetime(df["forecast_date"])
    if "segment" not in df.columns:
        df["segment"] = "forecast"

    effective_ts_ids = [ts_id] if ts_id is not None else (list(ts_ids) if ts_ids else None)
    all_ts = list(dict.fromkeys(df["ts_id"].astype(str)))
    chosen_ts = [t for t in all_ts if not effective_ts_ids or t in set(effective_ts_ids)][
        : max(1, max_series)
    ]
    if not chosen_ts:
        if ax is None:
            _, ax = plt.subplots(figsize=(10, 3))
        ax.set_title(f"{title or 'Forecasts'} (no matching series)")
        return ax

    palette = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
    if ax is None:
        _, axes_raw = plt.subplots(
            len(chosen_ts),
            1,
            figsize=(11, 3.4 * len(chosen_ts)),
            squeeze=False,
        )
        axes = [axes_raw[i, 0] for i in range(len(chosen_ts))]
    else:
        axes = [ax]
        chosen_ts = chosen_ts[:1]

    for sub_ax, tid in zip(axes, chosen_ts, strict=True):
        sub = df[df["ts_id"].astype(str) == tid]
        hist = sub[sub["segment"] == "history"].sort_values("ds")
        if history_tail is not None and history_tail > 0:
            hist = hist.tail(history_tail)
        if not hist.empty:
            sub_ax.plot(
                hist["ds"],
                hist["y_true"],
                color="#222222",
                linewidth=1.6,
                label="actual (history)",
            )
        oof = sub[sub["segment"] == "oof"]
        if not oof.empty and hist.empty and "y_true" in oof.columns:
            actual_oof = (
                oof.dropna(subset=["y_true"]).drop_duplicates(subset=["ds"]).sort_values("ds")
            )
            if not actual_oof.empty:
                sub_ax.plot(
                    actual_oof["ds"],
                    actual_oof["y_true"],
                    color="#222222",
                    linewidth=1.5,
                    label="actual (OOF)",
                )
        fc_models = [
            m
            for m in dict.fromkeys(sub[sub["segment"] != "history"]["model_type"].astype(str))
            if not models or m in set(models)
        ]
        for m_idx, m_name in enumerate(fc_models):
            color = palette[m_idx % len(palette)]
            m_oof = oof[oof["model_type"].astype(str) == m_name].sort_values("ds")
            if not m_oof.empty:
                sub_ax.plot(
                    m_oof["ds"],
                    m_oof["yhat"],
                    linestyle="--",
                    linewidth=1.3,
                    color=color,
                    alpha=0.85,
                    label=f"{m_name} (OOF)",
                )
            m_fc = sub[
                (sub["segment"] == "forecast") & (sub["model_type"].astype(str) == m_name)
            ].sort_values("ds")
            if not m_fc.empty:
                sub_ax.plot(
                    m_fc["ds"],
                    m_fc["yhat"],
                    linestyle="-",
                    linewidth=2.0,
                    color=color,
                    label=f"{m_name} (forecast)",
                )
                if (
                    "yhat_lower" in m_fc.columns
                    and "yhat_upper" in m_fc.columns
                    and m_fc["yhat_lower"].notna().any()
                    and m_fc["yhat_upper"].notna().any()
                ):
                    sub_ax.fill_between(
                        m_fc["ds"],
                        m_fc["yhat_lower"].astype(float),
                        m_fc["yhat_upper"].astype(float),
                        color=color,
                        alpha=0.16,
                    )
        sub_ax.set_title(f"{title + ' — ' if title else ''}series: {tid}")
        sub_ax.set_ylabel("value")
        sub_ax.legend(loc="best", fontsize=8, ncol=2)
    axes[-1].set_xlabel("date")
    return axes[0] if len(axes) == 1 else axes


def plot_hierarchy_frame(
    pred_rows: list[dict[str, Any]] | pd.DataFrame,
    *,
    model_type: str | None = None,
    ax: Any = None,
    title: str | None = None,
) -> Any:
    """Plot top-level (``__total__``) forecast against the sum of bottom-level leaf forecasts (or
    a level summary from `build_hierarchy_frame`) to visually verify hierarchical coherence.
    """
    plt = _pyplot()
    import pandas as pd

    df = (
        pred_rows.copy()
        if isinstance(pred_rows, pd.DataFrame)
        else pd.DataFrame.from_records(pred_rows)
    )
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4.5))
    if df.empty:
        ax.set_title(f"{title or 'Hierarchical Coherence'} (no rows)")
        return ax

    # Support passing the summary DataFrame from build_hierarchy_frame directly
    if {"level", "sum_yhat", "model_type"} <= set(df.columns) and "ts_id" not in df.columns:
        chosen_model = model_type or _default_hierarchy_model(df["model_type"])
        sub = df[df["model_type"].astype(str) == chosen_model]
        ax.bar(sub["level"].astype(str), sub["sum_yhat"].astype(float), color="#0072B2", alpha=0.85)
        ax.set_title(f"{title or 'Hierarchical Rollup Totals'}: {chosen_model}")
        ax.set_xlabel("hierarchy level")
        ax.set_ylabel("sum of yhat")
        return ax

    df["ts_id"] = df["ts_id"].astype(str)
    df["level"] = df["ts_id"].map(_hierarchy_level_label)
    date_col = "forecast_date" if "forecast_date" in df.columns else "ds"
    df[date_col] = pd.to_datetime(df[date_col])

    chosen_model = model_type or _default_hierarchy_model(df["model_type"])
    sub = df[df["model_type"].astype(str) == chosen_model]
    if sub.empty:
        ax.set_title(f"{title or 'Hierarchical Coherence'} (no rows for {chosen_model})")
        return ax

    tot = sub[sub["level"] == "total"].groupby(date_col)["yhat"].sum().sort_index()
    bot = sub[sub["level"] == "bottom"].groupby(date_col)["yhat"].sum().sort_index()
    if not tot.empty:
        ax.plot(
            tot.index,
            tot.to_numpy(),
            color="#0072B2",
            linewidth=2.4,
            label=f"Top-level total ({chosen_model})",
        )
    if not bot.empty:
        ax.plot(
            bot.index,
            bot.to_numpy(),
            color="#E69F00",
            linestyle="--",
            linewidth=2.0,
            label=f"Σ bottom-level leaves ({chosen_model})",
        )
    residual_str = ""
    if not tot.empty and not bot.empty:
        aligned = pd.concat([tot.rename("t"), bot.rename("b")], axis=1).dropna()
        if not aligned.empty:
            max_err = float((aligned["t"] - aligned["b"]).abs().max())
            residual_str = f" — max |total − Σ bottom| = {max_err:.2e}"
    ax.set_title(f"{title or 'Hierarchical Coherence'}: {chosen_model}{residual_str}")
    ax.set_xlabel("forecast date")
    ax.set_ylabel("forecast value")
    ax.tick_params(axis="x", labelrotation=15)
    ax.legend(loc="best", fontsize=9)
    return ax


def plot_calibration(
    report: CalibrationReport,
    *,
    ax: Any = None,
    title: str | None = None,
) -> Any:
    """Plot empirical prediction-interval coverage and mean interval width by horizon step from a
    `CalibrationReport` (pure, offline).

    When ``ax=None``, creates a two-panel side-by-side figure:
    * Left panel: Empirical coverage by horizon step ($h = 1 \\dots H$) vs. nominal target
      (dashed horizontal reference line at ``report.nominal_coverage``).
    * Right panel: Mean prediction-interval width ($\\hat{y}_{\\text{upper}} -
      \\hat{y}_{\\text{lower}}$) by horizon step.
    """
    plt = _pyplot()

    _, cov_df = build_calibration_frames(report)
    palette = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
    heading = (
        title or f"{report.run_id} — Interval Calibration (nominal {report.nominal_coverage:.0%})"
    )

    if ax is not None:
        fig = ax.figure
        ax_cov = ax
        ax_width = None
    elif not cov_df.empty and cov_df["mean_width"].notna().any():
        fig, (ax_cov, ax_width) = plt.subplots(1, 2, figsize=(12, 4.2))
    else:
        fig, ax_cov = plt.subplots(figsize=(8, 4.2))
        ax_width = None

    if cov_df.empty:
        ax_cov.set_title(f"{heading} (no OOF coverage rows)")
        return ax_cov

    for idx, (m_name, grp) in enumerate(cov_df.groupby("model_type", sort=True)):
        ordered = grp.sort_values("horizon_step")
        color = palette[idx % len(palette)]
        ax_cov.plot(
            ordered["horizon_step"],
            ordered["coverage"],
            marker="o",
            markersize=4,
            linewidth=1.8,
            color=color,
            label=str(m_name),
        )
        if ax_width is not None and ordered["mean_width"].notna().any():
            ax_width.plot(
                ordered["horizon_step"],
                ordered["mean_width"],
                marker="s",
                markersize=3.5,
                linewidth=1.8,
                color=color,
                label=str(m_name),
            )

    ax_cov.axhline(
        report.nominal_coverage,
        color="#222222",
        linestyle="--",
        linewidth=1.4,
        label=f"nominal ({report.nominal_coverage:.0%})",
    )
    ax_cov.set_ylim(-0.02, 1.05)
    ax_cov.set_xlabel("horizon step (h)")
    ax_cov.set_ylabel("empirical coverage")
    ax_cov.legend(loc="best", fontsize=8)

    if ax_width is not None:
        ax_cov.set_title(f"Empirical Coverage by Step (nominal {report.nominal_coverage:.0%})")
        ax_width.set_xlabel("horizon step (h)")
        ax_width.set_ylabel("mean interval width (yhat_upper − yhat_lower)")
        ax_width.set_title("Mean Interval Width by Step")
        ax_width.legend(loc="best", fontsize=8)
        fig.suptitle(heading, fontsize=11, y=1.02)
        fig.tight_layout()
        return (ax_cov, ax_width)

    ax_cov.set_title(heading)
    return ax_cov


def plot_ensemble_weights(
    weights_df: list[dict[str, Any]] | pd.DataFrame,
    *,
    ax: Any = None,
    title: str | None = None,
) -> Any:
    """Plot base-model stacking weights across learned ensemble strategies (`nnls`, `ridge`, `xgb`)
    as a horizontal stacked bar chart (pure, offline).
    """
    plt = _pyplot()
    import numpy as np
    import pandas as pd

    df = (
        weights_df
        if isinstance(weights_df, pd.DataFrame) and "base_model" in weights_df.columns
        else build_ensemble_weights_frame(weights_df)
    )
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3.8))
    if df.empty:
        ax.set_title(f"{title or 'Ensemble Stacking Weights'} (no learned weight rows)")
        return ax

    pivot = (
        df.groupby(["ensemble_model", "base_model"], as_index=False)["weight"]
        .mean()
        .pivot(index="ensemble_model", columns="base_model", values="weight")
        .fillna(0.0)
    )
    # Normalize each strategy row by sum(|w|) so unconstrained (ridge) negative weights
    # never shift stacked bar segments backward or exceed 1.0
    abs_pivot = pivot.abs()
    row_sums = abs_pivot.sum(axis=1).replace(0.0, 1.0)
    norm_pivot = abs_pivot.div(row_sums, axis=0)

    palette = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]
    strategies = list(norm_pivot.index)
    base_models = list(norm_pivot.columns)
    ys = np.arange(len(strategies))
    left = np.zeros(len(strategies))

    for idx, bm in enumerate(base_models):
        vals = norm_pivot[bm].to_numpy(dtype=float)
        color = palette[idx % len(palette)]
        ax.barh(ys, vals, left=left, height=0.55, color=color, label=bm)
        for y_idx, v in enumerate(vals):
            if v >= 0.08:
                ax.text(
                    left[y_idx] + v / 2.0,
                    y_idx,
                    f"{v:.0%}",
                    ha="center",
                    va="center",
                    color="white" if idx in (0, 2, 3) else "#111111",
                    fontsize=8.5,
                    fontweight="bold",
                )
        left += vals

    ax.set_yticks(list(ys))
    ax.set_yticklabels(strategies)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("mean relative weight share (|w| / sum |w|) across series")
    ax.set_title(title or "Learned Ensemble Stacking Weights by Strategy")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=min(4, len(base_models)), fontsize=8.5
    )
    return ax


def plot_forecast_explanation(
    explanation_df: pd.DataFrame,
    *,
    history_tail: int | None = None,
    title: str | None = None,
) -> Any:
    """Render a 4-panel forecast explainability & decomposition chart from an
    `explain_forecast_frame` ``DataFrame`` (pure, offline).

    Panels:
    1. **Trajectory, Trend Baseline & Regime Shift**: History, OOF backtest, future forecast + 80%
       prediction interval, and structural trend baseline.
    2. **Periodic Seasonal Cycle**: Extracted seasonal wave across history and forecast horizon.
    3. **Exogenous Covariate Attribution** (or Detrended Residual Wave when univariate): Individual
       ``cov_<name>`` contributions and total covariate effect across history and the future
       horizon.
    4. **Backtest OOF Residuals & Forecast Horizon Uncertainty**: Out-of-fold errors ($y -
       \\hat{y}_{\\text{OOF}}$) transitioning into future 80% interval width
       ($\\hat{y}_{\\text{upper}} - \\hat{y}_{\\text{lower}}$).
    """
    plt = _pyplot()
    import pandas as pd

    if explanation_df.empty:
        _, ax = plt.subplots(figsize=(10, 3))
        ax.set_title(f"{title or 'Forecast Explanation'} (no rows)")
        return ax

    df = explanation_df.copy()
    df["ds"] = pd.to_datetime(df["ds"])
    if history_tail is not None and history_tail > 0:
        hist_part = df[df["segment"] == "history"].tail(history_tail)
        fc_part = df[df["segment"] != "history"]
        df = pd.concat([hist_part, fc_part], ignore_index=True)
    tid = str(df["ts_id"].iloc[0])
    m_name = str(df["model_type"].iloc[0])
    heading = title or f"Forecast Decomposition & Attribution — series={tid} · model={m_name}"

    _, axes = plt.subplots(4, 1, figsize=(11, 9.2), sharex=True)
    ax_main, ax_seas, ax_cov, ax_err = axes

    hist = df[df["segment"] == "history"]
    fc = df[df["segment"] == "forecast"]

    # Panel 1: Main trajectory + trend + level shift
    if not hist.empty:
        ax_main.plot(
            hist["ds"],
            hist["y_true"],
            color="#222222",
            linewidth=1.5,
            label="actual (history)",
        )
        oof_valid = hist[hist["yhat"].notna()]
        if not oof_valid.empty:
            ax_main.plot(
                oof_valid["ds"],
                oof_valid["yhat"],
                color="#E69F00",
                linestyle="--",
                linewidth=1.4,
                label=f"{m_name} (OOF)",
            )
    if not fc.empty:
        ax_main.plot(
            fc["ds"],
            fc["yhat"],
            color="#0072B2",
            linewidth=2.1,
            label=f"{m_name} (forecast)",
        )
        if fc["yhat_lower"].notna().any() and fc["yhat_upper"].notna().any():
            ax_main.fill_between(
                fc["ds"],
                fc["yhat_lower"].astype(float),
                fc["yhat_upper"].astype(float),
                color="#0072B2",
                alpha=0.18,
                label="80% interval",
            )
        ax_main.axvline(fc["ds"].iloc[0], color="#666666", linestyle=":", linewidth=1.2)

    ax_main.plot(
        df["ds"],
        df["trend_baseline"],
        color="#009E73",
        linewidth=1.8,
        alpha=0.9,
        label="trend + regime baseline",
    )
    if df["level_shift"].abs().max() > 0:
        shift_idx = df.index[df["level_shift"].abs() > 0][0]
        ax_main.axvline(
            df.loc[shift_idx, "ds"],
            color="#D55E00",
            linestyle="-.",
            linewidth=1.3,
            label="detected level shift",
        )
    ax_main.set_title(heading)
    ax_main.set_ylabel("value")
    ax_main.legend(loc="best", fontsize=8, ncol=3)

    # Panel 2: Seasonal effect
    ax_seas.plot(
        df["ds"], df["seasonal_effect"], color="#0072B2", linewidth=1.4, label="seasonal cycle"
    )
    ax_seas.axhline(0.0, color="#999999", linestyle=":", linewidth=0.9)
    if not fc.empty:
        ax_seas.axvline(fc["ds"].iloc[0], color="#666666", linestyle=":", linewidth=1.2)
    ax_seas.set_ylabel("seasonal")
    ax_seas.legend(loc="upper right", fontsize=8)

    # Panel 3: Exogenous covariate attribution
    cov_cols = [c for c in df.columns if c.startswith("cov_")]
    palette = ["#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    if cov_cols:
        for idx, c_col in enumerate(cov_cols):
            ax_cov.plot(
                df["ds"],
                df[c_col],
                linewidth=1.3,
                color=palette[idx % len(palette)],
                label=c_col.removeprefix("cov_"),
            )
        ax_cov.plot(
            df["ds"],
            df["covariate_effect"],
            color="#222222",
            linestyle="--",
            linewidth=1.4,
            label="total covariate effect",
        )
    else:
        ax_cov.plot(
            df["ds"],
            df["covariate_effect"],
            color="#666666",
            linewidth=1.2,
            label="covariate effect (none configured)",
        )
    ax_cov.axhline(0.0, color="#999999", linestyle=":", linewidth=0.9)
    if not fc.empty:
        ax_cov.axvline(fc["ds"].iloc[0], color="#666666", linestyle=":", linewidth=1.2)
    ax_cov.set_ylabel("covariates")
    ax_cov.legend(loc="upper right", fontsize=8, ncol=min(4, max(1, len(cov_cols) + 1)))

    # Panel 4: OOF residuals & future interval width
    oof_res = df[df["oof_residual"].notna()]
    if not oof_res.empty:
        ax_err.bar(
            oof_res["ds"],
            oof_res["oof_residual"],
            width=0.8,
            color="#E69F00",
            alpha=0.75,
            label="OOF residual (y − yhat)",
        )
    if not fc.empty and fc["interval_width"].notna().any():
        ax_err.plot(
            fc["ds"],
            fc["interval_width"],
            color="#0072B2",
            marker="o",
            markersize=3.5,
            linewidth=1.6,
            label="forecast 80% interval width",
        )
        ax_err.axvline(fc["ds"].iloc[0], color="#666666", linestyle=":", linewidth=1.2)
    ax_err.axhline(0.0, color="#999999", linestyle=":", linewidth=0.9)
    ax_err.set_ylabel("error / width")
    ax_err.set_xlabel("date")
    ax_err.legend(loc="best", fontsize=8, ncol=2)
    return axes


def plot_attributions(
    attributions_df: pd.DataFrame,
    *,
    ts_id: str | None = None,
    model_type: str | None = None,
    top_k: int = 12,
    ax: Any = None,
    title: str | None = None,
) -> Any:
    """Plot Tier 1 global driver importance or Tier 2 per-horizon-step local feature attributions
    (pure, offline).
    """
    plt = _pyplot()
    import numpy as np

    if ax is None:
        _, ax = plt.subplots(figsize=(9.5, 4.5))
    if attributions_df.empty:
        ax.set_title(f"{title or 'Feature Attributions'} (no attribution rows)")
        return ax

    df = attributions_df.copy()
    if ts_id is not None and "ts_id" in df.columns:
        df = df[df["ts_id"].astype(str) == str(ts_id)]
    if model_type is not None and "model_type" in df.columns:
        df = df[df["model_type"].astype(str) == str(model_type)]
    if df.empty:
        ax.set_title(f"{title or 'Feature Attributions'} (no matching rows)")
        return ax

    is_local = "attribution" in df.columns and "forecast_date" in df.columns
    if is_local:
        # Aggregate mean |attribution| to pick top_k features, then plot signed mean attribution
        # or horizon trajectory.
        top_feats = (
            df["attribution"]
            .abs()
            .groupby(df["feature"])
            .mean()
            .sort_values(ascending=False)
            .head(max(1, top_k))
            .index.tolist()
        )
        sub = df[df["feature"].isin(top_feats)]
        agg = sub.groupby("feature")["attribution"].mean().sort_values(ascending=True)
        ys = np.arange(len(agg))
        vals = agg.to_numpy(dtype=float)
        colors = ["#0072B2" if v >= 0 else "#D55E00" for v in vals]
        ax.barh(ys, vals, color=colors, height=0.6)
        ax.axvline(0.0, color="#666666", linestyle=":", linewidth=1.0)
        ax.set_yticks(list(ys))
        ax.set_yticklabels([str(f) for f in agg.index])
        ax.set_xlabel("mean signed local attribution across horizon")
        ax.set_title(title or "Tier 2 Local Feature Attributions (Horizon Mean)")
        return ax

    agg = (
        df.groupby("feature")["importance"]
        .mean()
        .sort_values(ascending=False)
        .head(max(1, top_k))
        .iloc[::-1]
    )
    ys = np.arange(len(agg))
    vals = agg.to_numpy(dtype=float)
    ax.barh(ys, vals, color="#0072B2", height=0.6)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([str(f) for f in agg.index])
    ax.set_xlabel("normalized driver importance")
    ax.set_title(title or "Tier 1 Global Feature Attributions")
    return ax


STATUS_COLORS = _STATUS_COLORS
pyplot = _pyplot
human_age = _human_age
reportable_verdicts = _reportable_verdicts
