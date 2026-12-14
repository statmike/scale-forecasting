"""Forecast Value Added (FVA) waterfall computation and plotting."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .hypothesis_tests import diebold_mariano_test, wilcoxon_pvalue
from .oof_prep import (
    cell_metric_loss as _cell_metric_loss,
)
from .oof_prep import (
    classify_model_stage as _classify_model_stage,
)
from .oof_prep import (
    ensure_oof_columns as _ensure_oof_columns,
)
from .oof_prep import (
    resolve_baseline_model as _resolve_baseline_model,
)


def _match_sibling_baselines(
    model_type: str, all_models: Sequence[str]
) -> tuple[str | None, str | None]:
    """Find matched same-model univariate and local baselines for ``model_type`` in ``all_models``.

    Returns ``(univariate_baseline, local_baseline)``.
    """
    from ..models import base_model_name

    if model_type.startswith("ensemble_"):
        return None, None
    bname = base_model_name(model_type)
    siblings = [m for m in all_models if base_model_name(m) == bname and m != model_type]
    if not siblings:
        return None, None

    tag = model_type.split("@", 1)[1] if "@" in model_type else ""
    is_univariate = (
        tag in ("univariate", "cov_none")
        or tag.endswith(("_univariate", "_cov_none"))
        or (not tag and f"{bname}@xreg" in siblings)
    )
    has_global_uni_sibling = any(
        s in siblings for s in (f"{bname}@global_univariate", f"{bname}@global_cov_none")
    )
    has_local_override_sibling = any(s.startswith(f"{bname}@local") for s in siblings)
    inherits_primary_scope = not tag or not tag.startswith(("local", "global", "hybrid"))
    inferred_global_primary = (
        inherits_primary_scope
        and (has_global_uni_sibling or has_local_override_sibling)
        and f"{bname}@global_cov_all" not in siblings
        and f"{bname}@global" not in siblings
    )
    is_global = tag == "global" or tag.startswith("global_") or inferred_global_primary
    is_hybrid = tag == "hybrid" or tag.startswith("hybrid_")

    uni_base: str | None = None
    if not is_univariate:
        if is_global:
            cands = [
                f"{bname}@global_univariate",
                f"{bname}@global_cov_none",
                f"{bname}@univariate",
                f"{bname}@cov_none",
                f"{bname}@local_univariate",
                f"{bname}@local_cov_none",
            ]
        elif is_hybrid:
            cands = [
                f"{bname}@hybrid_univariate",
                f"{bname}@hybrid_cov_none",
                f"{bname}@univariate",
                f"{bname}@cov_none",
                f"{bname}@local_univariate",
                f"{bname}@local_cov_none",
            ]
        else:
            cands = [
                f"{bname}@local_univariate",
                f"{bname}@local_cov_none",
                f"{bname}@univariate",
                f"{bname}@cov_none",
            ]
            if f"{bname}@xreg" in all_models:
                cands.append(bname)
        uni_base = next((c for c in cands if c in siblings), None)

    local_base: str | None = None
    if is_global or is_hybrid:
        prefix = "global_" if is_global else "hybrid_"
        if tag.startswith(prefix):
            cov_suffix = tag[len(prefix) :]
        elif tag in ("univariate", "cov_none"):
            cov_suffix = "univariate"
        elif tag.startswith("cov_"):
            cov_suffix = tag
        else:
            cov_suffix = "cov_all"
        cands_local = [f"{bname}@local_{cov_suffix}", f"{bname}@{cov_suffix}"]
        if cov_suffix in ("cov_none", "univariate"):
            cands_local.extend(
                [
                    f"{bname}@local_univariate",
                    f"{bname}@local_cov_none",
                    f"{bname}@univariate",
                    f"{bname}@cov_none",
                ]
            )
        elif cov_suffix == "cov_all":
            cands_local.extend(
                [
                    bname,
                    f"{bname}@local",
                    f"{bname}@local_univariate",
                    f"{bname}@local_cov_none",
                ]
            )
        local_base = next((c for c in cands_local if c in siblings and c != model_type), None)

    return uni_base, local_base


def compute_fva(
    oof_df: pd.DataFrame,
    *,
    baseline: str | None = None,
    metric: str = "wape",
    series_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute the Forecast Value Added (FVA) Waterfall & Statistical Significance table.

    Evaluates each ``model_type`` in ``oof_df`` against ``baseline`` (defaulting to
    ``"naive_seasonal"`` or the simplest benchmark present) and reports:

    - ``fva_stage_rank`` / ``fva_stage``: position on the FVA ladder (`Baseline`, `Statistical`,
      `Machine Learning`, `Deep Learning`, `AutoML`, `Ensemble`).
    - ``metric``: the decision metric name (e.g. ``"wape"``).
    - ``mean_metric`` / ``pooled_wape`` / ``mean_mae``: accuracy across all scored series.
    - ``baseline_model`` / ``baseline_metric``: benchmark reference loss.
    - ``fva_abs`` ($L_{\\text{baseline}} - L_{\\text{model}}$) and ``fva_pct``
      ($(L_{\\text{baseline}} - L_{\\text{model}}) / L_{\\text{baseline}}$): positive values mean
      the model added value over the baseline; negative values mean it destroyed value.
    - ``win_rate_vs_baseline``: fraction of series where ``model_type`` achieved strictly lower
      loss than ``baseline``.
    - ``dm_stat``, ``p_value_dm``, ``p_value_wilcoxon``, ``significant_at_05``: Harvey–Leybourne–
      Newbold (1997) modified Diebold–Mariano statistic/p-value and paired Wilcoxon signed-rank
      p-value testing whether the accuracy gain over ``baseline`` is statistically significant.
    """
    from ..models import base_model_name

    cols = [
        "fva_stage_rank",
        "fva_stage",
        "model_type",
        "base_model",
        "demand_class",
        "n_series",
        "n_points",
        "metric",
        "mean_metric",
        "pooled_wape",
        "mean_mae",
        "baseline_model",
        "baseline_metric",
        "fva_abs",
        "fva_pct",
        "win_rate_vs_baseline",
        "dm_stat",
        "p_value_dm",
        "p_value_wilcoxon",
        "significant_at_05",
        "univariate_baseline_model",
        "covariate_fva_abs",
        "covariate_fva_pct",
        "covariate_p_value_dm",
        "covariate_significant_at_05",
        "local_baseline_model",
        "pooling_fva_abs",
        "pooling_fva_pct",
        "pooling_p_value_dm",
        "pooling_significant_at_05",
    ]
    if oof_df is None or oof_df.empty:
        return pd.DataFrame(columns=cols)

    df = _ensure_oof_columns(oof_df)
    if series_df is not None and not series_df.empty and "demand_class" not in df.columns:
        from ..features import compute_demand_profile

        ts_col = "ts_id" if "ts_id" in series_df.columns else None
        y_col = "y" if "y" in series_df.columns else None
        if ts_col and y_col:
            regime_map = {
                str(tid): str(compute_demand_profile(grp[y_col])["demand_class"])
                for tid, grp in series_df.groupby(ts_col, sort=False)
            }
            df["demand_class"] = df["ts_id"].astype(str).map(regime_map).fillna("all")
    if "demand_class" not in df.columns:
        df["demand_class"] = "all"

    all_models = list(dict.fromkeys(df["model_type"].astype(str)))
    base_model = _resolve_baseline_model(all_models, baseline)

    # Compute per-(ts_id, model_type) loss and per-(ts_id, fold_id, forecast_date, model_type)
    # pointwise absolute errors so DM tests have power even on single-series panels.
    series_losses: dict[tuple[str, str], float] = {}
    fold_losses: dict[tuple[str, int, str], float] = {}
    for (tid, mtype), grp in df.groupby(["ts_id", "model_type"], sort=False):
        series_losses[(str(tid), str(mtype))] = _cell_metric_loss(grp, metric)
    for (tid, fid, mtype), grp in df.groupby(["ts_id", "fold_id", "model_type"], sort=False):
        fold_losses[(str(tid), int(str(fid)), str(mtype))] = _cell_metric_loss(grp, metric)

    df["_abs_err"] = np.abs(
        pd.to_numeric(df["y_true"], errors="coerce") - pd.to_numeric(df["yhat"], errors="coerce")
    )
    point_pivot = df.pivot_table(
        index=["ts_id", "fold_id", "forecast_date"],
        columns="model_type",
        values="_abs_err",
        aggfunc="mean",
    )

    all_ts = sorted({str(t) for t in df["ts_id"].unique()})
    all_folds = sorted({(str(t), int(f)) for t, f in zip(df["ts_id"], df["fold_id"], strict=False)})

    def _compare_pair(
        cand_model: str,
        ref_model: str | None,
        cand_series_vec: np.ndarray,
        cand_mean: float,
        max_h: int,
    ) -> tuple[float, float, float, float, float, float, float, bool]:
        if ref_model is None:
            return (
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                False,
            )
        ref_series_vec = np.array(
            [series_losses.get((tid, ref_model), float("nan")) for tid in all_ts], dtype=float
        )
        ref_mean = (
            float(np.nanmean(ref_series_vec)) if np.isfinite(ref_series_vec).any() else float("nan")
        )
        both_series = np.isfinite(cand_series_vec) & np.isfinite(ref_series_vec)
        if cand_model == ref_model:
            win_rate = 0.5
            dm_stat, p_dm, p_wilcox = 0.0, 1.0, 1.0
        else:
            win_rate = (
                float(np.mean(cand_series_vec[both_series] < ref_series_vec[both_series]))
                if both_series.any()
                else float("nan")
            )
            if int(both_series.sum()) >= 5:
                dm_stat, p_dm = diebold_mariano_test(cand_series_vec, ref_series_vec, h=1)
                p_wilcox = wilcoxon_pvalue(cand_series_vec, ref_series_vec)
            else:
                m_fold_vec = np.array(
                    [
                        fold_losses.get((tid, fid, cand_model), float("nan"))
                        for tid, fid in all_folds
                    ],
                    dtype=float,
                )
                b_fold_vec = np.array(
                    [
                        fold_losses.get((tid, fid, ref_model), float("nan"))
                        for tid, fid in all_folds
                    ],
                    dtype=float,
                )
                both_folds = np.isfinite(m_fold_vec) & np.isfinite(b_fold_vec)
                if int(both_folds.sum()) >= 5:
                    dm_stat, p_dm = diebold_mariano_test(m_fold_vec, b_fold_vec, h=1)
                    p_wilcox = wilcoxon_pvalue(m_fold_vec, b_fold_vec)
                elif cand_model in point_pivot.columns and ref_model in point_pivot.columns:
                    mp = point_pivot[cand_model].to_numpy(dtype=float)
                    bp = point_pivot[ref_model].to_numpy(dtype=float)
                    dm_stat, p_dm = diebold_mariano_test(mp, bp, h=max(1, min(max_h, 7)))
                    p_wilcox = wilcoxon_pvalue(mp, bp)
                else:
                    dm_stat, p_dm, p_wilcox = float("nan"), float("nan"), float("nan")
        fva_abs = (
            float(ref_mean - cand_mean)
            if math.isfinite(ref_mean) and math.isfinite(cand_mean)
            else float("nan")
        )
        fva_pct = (
            float(fva_abs / ref_mean) if math.isfinite(fva_abs) and ref_mean > 0 else float("nan")
        )
        sig_05 = bool(
            cand_model != ref_model
            and math.isfinite(fva_abs)
            and fva_abs > 0.0
            and math.isfinite(p_dm)
            and p_dm < 0.05
        )
        return ref_mean, fva_abs, fva_pct, win_rate, dm_stat, p_dm, p_wilcox, sig_05

    records: list[dict[str, Any]] = []
    for mtype in all_models:
        stage_rank, stage_label = _classify_model_stage(mtype, base_model)
        m_df = df[df["model_type"] == mtype]
        y_true = pd.to_numeric(m_df["y_true"], errors="coerce").to_numpy(dtype=float)
        yhat = pd.to_numeric(m_df["yhat"], errors="coerce").to_numpy(dtype=float)
        keep = np.isfinite(y_true) & np.isfinite(yhat)
        n_points = int(keep.sum())
        n_series = int(m_df["ts_id"].nunique())

        denom = float(np.sum(np.abs(y_true[keep]))) if n_points else 0.0
        pooled_wape = (
            float(np.sum(np.abs(y_true[keep] - yhat[keep])) / denom) if denom > 0 else float("nan")
        )
        mean_mae = float(np.mean(np.abs(y_true[keep] - yhat[keep]))) if n_points else float("nan")

        m_series_vec = np.array(
            [series_losses.get((tid, mtype), float("nan")) for tid in all_ts], dtype=float
        )
        mean_metric = (
            float(np.nanmean(m_series_vec)) if np.isfinite(m_series_vec).any() else float("nan")
        )
        raw_max_h = pd.to_numeric(m_df["horizon_step"], errors="coerce").max()
        max_h = int(raw_max_h) if pd.notna(raw_max_h) and float(raw_max_h) >= 1 else 1

        (
            base_mean_metric,
            fva_abs,
            fva_pct,
            win_rate,
            dm_stat,
            p_dm,
            p_wilcox,
            sig_05,
        ) = _compare_pair(mtype, base_model, m_series_vec, mean_metric, max_h)

        uni_base, local_base = _match_sibling_baselines(mtype, all_models)
        (
            _,
            cov_fva_abs,
            cov_fva_pct,
            _,
            _,
            cov_p_dm,
            _,
            cov_sig_05,
        ) = _compare_pair(mtype, uni_base, m_series_vec, mean_metric, max_h)
        (
            _,
            pool_fva_abs,
            pool_fva_pct,
            _,
            _,
            pool_p_dm,
            _,
            pool_sig_05,
        ) = _compare_pair(mtype, local_base, m_series_vec, mean_metric, max_h)

        dom_regime = (
            str(m_df["demand_class"].mode().iloc[0])
            if not m_df["demand_class"].dropna().empty
            else "all"
        )
        records.append(
            {
                "fva_stage_rank": stage_rank,
                "fva_stage": stage_label,
                "model_type": mtype,
                "base_model": base_model_name(mtype),
                "demand_class": dom_regime,
                "n_series": n_series,
                "n_points": n_points,
                "metric": metric,
                "mean_metric": mean_metric,
                "pooled_wape": pooled_wape,
                "mean_mae": mean_mae,
                "baseline_model": base_model,
                "baseline_metric": base_mean_metric,
                "fva_abs": fva_abs,
                "fva_pct": fva_pct,
                "win_rate_vs_baseline": win_rate,
                "dm_stat": dm_stat,
                "p_value_dm": p_dm,
                "p_value_wilcoxon": p_wilcox,
                "significant_at_05": sig_05,
                "univariate_baseline_model": uni_base,
                "covariate_fva_abs": cov_fva_abs,
                "covariate_fva_pct": cov_fva_pct,
                "covariate_p_value_dm": cov_p_dm,
                "covariate_significant_at_05": cov_sig_05,
                "local_baseline_model": local_base,
                "pooling_fva_abs": pool_fva_abs,
                "pooling_fva_pct": pool_fva_pct,
                "pooling_p_value_dm": pool_p_dm,
                "pooling_significant_at_05": pool_sig_05,
            }
        )

    out = pd.DataFrame.from_records(records, columns=cols)
    return out.sort_values(
        ["fva_stage_rank", "mean_metric"], ascending=[True, True], ignore_index=True
    )


def plot_fva(
    fva_df: pd.DataFrame,
    *,
    ax: Any = None,
    title: str | None = None,
) -> Any:
    """Plot the Forecast Value Added (FVA) accuracy waterfall by model and modeling tier."""
    from ..errors import require_extra

    require_extra("notebook", purpose="Plotting FVA waterfall")
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))
    if fva_df is None or fva_df.empty:
        ax.set_title(title or "Forecast Value Added (no backtest OOF rows)")
        return ax

    ordered = fva_df.sort_values(["fva_stage_rank", "mean_metric"], ascending=[True, False])
    labels = [
        f"{r.model_type} ({r.fva_stage})" + (" *" if r.significant_at_05 else "")
        for r in ordered.itertuples(index=False)
    ]
    vals = ordered["fva_pct"].fillna(0.0).to_numpy(dtype=float) * 100.0
    colors = ["#2E7D32" if v > 0 else ("#757575" if v == 0 else "#C62828") for v in vals]

    y_pos = np.arange(len(labels))
    ax.barh(y_pos, vals, color=colors, alpha=0.88)
    ax.axvline(0.0, color="#333333", linewidth=1.0, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel(f"FVA % Improvement vs. {ordered['baseline_model'].iloc[0]} (* p < 0.05)")
    ax.set_title(title or "Forecast Value Added (FVA) Ladder")
    ax.grid(axis="x", alpha=0.25)
    return ax


match_sibling_baselines = _match_sibling_baselines
