"""OOF and future-forecast blending across calculated and learned ensemble strategies."""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..backtest import holdout_fold_id
from ..calibration import (
    apply_output_constraints,
    has_output_constraints,
)

if TYPE_CHECKING:
    from ..config import RunConfig

from .selection import (
    filter_variants_for_ensemble,
    smooth_oof_losses_by_similarity,
)
from .selection import (
    resolve_ensemble_similarity_matrix as _resolve_ensemble_similarity_matrix,
)
from .selection import (
    select_or_weight_models as _select_or_weight_models,
)

_OOF_BLEND_COLS = (
    "ts_id",
    "model_type",
    "fold_id",
    # Carried, not just joined on: the scorer needs it to cut each series' history at the fold's
    # last training date before handing it to `compute_metrics` as the MASE/RMSSE denominator. An
    # ensemble scored against the full history — the window it is being judged on included — is not
    # comparable to the base models it sits beside on the leaderboard.
    "cutoff_date",
    "forecast_date",
    # Carried for the same reason `fold_id` is: the blended rows are written into the same
    # `backtest_oof` table as the base rows, and a per-horizon read (`reads.read_coverage_by_step`)
    # that finds this NULL on the ensembles can only report on the base models. NaN when the base
    # OOF did not carry it — an older run, or an engine that never filled it.
    "horizon_step",
    "y_true",
    "yhat",
)


def _fold_key(oof_df: pd.DataFrame) -> list[str]:
    """The columns that identify one fold's one forecast date, for joining models to each other.

    `cutoff_date` — the fold's last training date — rather than `fold_id`, because `fold_id` is an
    ordinal within one series' own plan and the two engines number from different anchors. The
    Python path anchors each series on its own last observation; the BigQuery-native path anchors
    every series on a single global ``MAX(ds)``. On a panel where series end on different dates
    those disagree, and the disagreement is silent: rows pair up on a matching ordinal that stands
    for different training windows, and the rows that *should* have paired fall out of the join.
    Two models blend only when they saw the same history and forecast the same date, which is what
    the cutoff says and the ordinal does not.

    Falls back to `fold_id` when `cutoff_date` is absent or not fully populated, which is the state
    of any OOF written before it was projected on both engines. Blending on the ordinal is what the
    product did for its whole history — the fallback is that behaviour, not a new risk — and it
    beats dropping every row of an older run on the floor.
    """
    date_col = "forecast_date" if "forecast_date" in oof_df.columns else "ds"
    if "cutoff_date" in oof_df.columns and oof_df["cutoff_date"].notna().all():
        return ["ts_id", "cutoff_date", date_col]
    return ["ts_id", "fold_id", date_col]


def inner_fold_mask(oof_df: pd.DataFrame, cfg: RunConfig) -> tuple[np.ndarray, str]:
    """Which OOF rows a fit is allowed to see, and what that says about the resulting numbers.

    Returns ``(mask, basis)``. ``mask`` is True on the rows belonging to a fold other than
    `backtest.holdout_fold_id` — the folds a stacker, an ``inverse_error`` weight or a
    hyperparameter search may learn from. ``basis`` is ``"holdout"`` when a real split exists and
    ``"in_sample"`` when it does not, in which case the mask is all-True and the caller fits on
    everything it will later be scored on.

    Two ways the split can fail to exist, and both are ordinary rather than exceptional: the run
    asked for ``n_folds: 1``, or a short series in a ragged panel achieved only the newest fold.
    Falling back is the right behaviour — a stacker with no rows is worse than an optimistic one --
    but it has to be *said*, because an in-sample number is indistinguishable from an honest one
    once it is sitting in a metric column. That is what ``basis`` is written to the registry for.
    """
    holdout = holdout_fold_id(cfg)
    if "fold_id" not in oof_df.columns:
        return np.ones(len(oof_df), dtype=bool), "in_sample"
    mask = (oof_df["fold_id"] != holdout).to_numpy(dtype=bool)
    if not mask.any():
        return np.ones(len(oof_df), dtype=bool), "in_sample"
    return mask, "holdout"


def _carried(aligned: pd.DataFrame, keys: list[str], name: str, dtype: str) -> pd.Series:
    """A column to write on each ensemble row, read from wherever the join key left it.

    `_fold_key` decides what the ensemble joins on; ``fold_id`` and ``cutoff_date`` are both written
    out either way. ``fold_id`` is the ordinal a reader recognises and the ensemble rows sit in the
    same table as the base rows; ``cutoff_date`` is what the scorer cuts history at. Whichever one
    the key used *is* an index level, and the other is still an ordinary column. Reading either from
    the wrong side is how it silently comes out all-NaN — which for the cutoff means every ensemble
    quietly reverting to a whole-history MASE denominator.
    """
    if name in keys:
        return pd.Series(aligned.index.get_level_values(name), index=aligned.index)
    if name in aligned.columns:
        return aligned[name]
    return pd.Series(index=aligned.index, dtype=dtype)


def _weighted_blend(vals: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Row-wise weighted combination over present (finite) models.

    When all weights are non-negative, renormalizes weights over the present subset per row
    (convex mean). When any weight is negative (e.g. unconstrained Ridge regression), applies
    the direct finite-masked linear dot product ``X @ w`` without dividing by potentially
    near-zero canceling weight sums (P0-40).
    """
    present = np.isfinite(vals)
    w_arr = np.asarray(weights, dtype=float)
    has_negative = bool(np.any(w_arr < 0.0))
    wrow = np.where(present, w_arr, 0.0)
    num = np.sum(np.where(present, vals, 0.0) * wrow, axis=1)
    if has_negative:
        has_any = np.any(present & (wrow != 0.0), axis=1)
        return np.where(has_any, num, np.nan)
    denom = wrow.sum(axis=1)
    return np.where(denom > 0.0, num / np.where(denom > 0.0, denom, 1.0), np.nan)


def _predict_with_estimator(
    vals: np.ndarray,
    estimator: Any,
    fallback_weights: np.ndarray,
) -> np.ndarray:
    """Predict stacked values via ``estimator.predict(X)`` on complete rows, fallback on partial."""
    complete = np.all(np.isfinite(vals), axis=1)
    out = _weighted_blend(vals, fallback_weights)
    if np.any(complete) and hasattr(estimator, "predict"):
        preds = np.asarray(estimator.predict(vals[complete]), dtype=float)
        if preds.shape[0] == int(np.sum(complete)):
            out = out.copy()
            out[complete] = preds
    return out


def apply_learned_weights(
    base_df: pd.DataFrame,
    wmap: dict[str, float],
    run_id: str,
    strategy: str,
    *,
    artifact_bytes: bytes | None = None,
) -> list[dict[str, Any]]:
    """Blend base predictions by learned weights (or ``XGBRegressor.predict``) into rows (pure)."""
    model_type = f"ensemble_{strategy}"
    rows: list[dict[str, Any]] = []
    if base_df.empty:
        return rows
    models = [m for m in wmap if m in set(base_df["model_type"].unique())]
    if not models:
        return rows
    weights = np.array([wmap[m] for m in models], dtype=float)
    has_negative = bool(np.any(weights < 0.0))
    estimator: Any = None
    if strategy == "xgb" and artifact_bytes is not None:
        loaded = pickle.loads(artifact_bytes)
        if hasattr(loaded, "predict") and getattr(loaded, "n_features_in_", len(models)) == len(
            models
        ):
            estimator = loaded

    def _blend(value_col: str, target_index: Any = None, *, use_estimator: bool = False) -> Any:
        if value_col not in base_df.columns:
            empty_idx = target_index if target_index is not None else pd.MultiIndex.from_tuples([])
            return empty_idx, np.full(len(empty_idx), np.nan, dtype=float)
        wide = base_df.pivot_table(
            index=["ts_id", "forecast_date"],
            columns="model_type",
            values=value_col,
            dropna=False,
        )
        wide = (
            wide.reindex(index=target_index, columns=models)
            if target_index is not None
            else wide.reindex(columns=models)
        )
        vals = wide.to_numpy(dtype=float)
        if use_estimator and estimator is not None:
            return wide.index, _predict_with_estimator(vals, estimator, weights)
        return wide.index, _weighted_blend(vals, weights)

    index, yhat = _blend("yhat", use_estimator=True)
    _, lower = _blend("yhat_lower", index)
    _, upper = _blend("yhat_upper", index)
    for (ts_id, forecast_date), yh, lo, up in zip(index, yhat, lower, upper, strict=True):
        if np.isnan(yh):
            continue
        lo_out = None if np.isnan(lo) else float(lo)
        up_out = None if np.isnan(up) else float(up)
        if has_negative and lo_out is not None and up_out is not None and lo_out > up_out:
            lo_out, up_out = up_out, lo_out
        if estimator is not None:
            lo_out = None
            up_out = None
        rows.append(
            {
                "run_id": run_id,
                "ts_id": ts_id,
                "model_type": model_type,
                "compute_engine": "ensemble",
                "forecast_date": forecast_date,
                "yhat": float(yh),
                "yhat_lower": lo_out,
                "yhat_upper": up_out,
                "quantiles": None,
            }
        )
    return rows


def combine_oof(
    oof_df: pd.DataFrame,
    cfg: RunConfig,
    learned_weights: dict[str, dict[str, float]] | None = None,
    *,
    learned_artifacts: Mapping[str, bytes] | None = None,
    similarity_matrix: pd.DataFrame | np.ndarray | None = None,
) -> pd.DataFrame:
    """Blend base-model OOF forecasts into ensemble OOF, per requested strategy (pure).

    The scoring counterpart to the future-prediction consensus: because the base
    ``forecast_predictions`` are a true beyond-data forecast (no actuals to join), each ensemble is
    scored on the **backtest OOF window** — exactly the window the base models are scored on. This
    applies the same consensus rules in OOF space (where ``y_true`` lives) and returns long-format
    ``(ts_id, model_type='ensemble_<s>', fold_id, cutoff_date, forecast_date, y_true, yhat)`` for
    the caller to score with `metrics.compute_metrics`. The cutoff is carried out as well as joined
    on, because the caller cuts each series' history there to get the fold's MASE denominator.

    Blends over whichever base models are present per ``(ts_id, cutoff_date, forecast_date)`` key
    (see `_fold_key` for why the cutoff and not the fold ordinal):
    ``mean``/``median`` are unweighted; ``inverse_error`` weights each model per ``ts_id`` by
    ``1/WAPE`` over that model's OOF (self-contained — the same signal ``forecast_metadata`` would
    carry); learned strategies apply ``learned_weights[strategy]`` (skipped if absent). Returns an
    empty frame when the OOF is empty or no strategy produces a blend.

    **Bounds are not blended, so an ensemble's ``coverage``/``pinball``/``interval_score`` are
    NaN.** The base models' are not, any more — the OOF frame now carries ``yhat_lower`` and
    ``yhat_upper`` per fold, and the base cells score them. Blending them is a separate question
    with a real answer to choose (averaging two models' 80% intervals does not give an 80%
    interval), so the columns stay NaN rather than being filled with something plausible and
    wrong. An ensemble is compared to its base models on the point metrics.
    """
    learned_weights = learned_weights or {}
    empty = pd.DataFrame(columns=list(_OOF_BLEND_COLS))
    if oof_df.empty:
        return empty
    models = filter_variants_for_ensemble(list(cfg.models), cfg, oof_df=oof_df)
    keys = _fold_key(oof_df)
    wide = oof_df.pivot_table(index=keys, columns="model_type", values="yhat", aggfunc="first")
    present_models = [m for m in models if m in wide.columns]
    if not present_models:
        return empty
    vals = wide.reindex(columns=present_models).to_numpy(dtype=float)
    aligned = oof_df.drop_duplicates(keys).set_index(keys).reindex(wide.index)
    truth = aligned["y_true"].to_numpy()
    # `fold_id` is still written out — it is the ordinal a reader recognises and the ensemble rows
    # have to line up with the base rows in the same table. It is carried, not joined on, so it is
    # read off whichever side of `aligned` the key put it on: the index when the fallback key is in
    # use, a column when the join went on the cutoff.
    fold_ids = _carried(aligned, keys, "fold_id", "float64")
    cutoffs = _carried(aligned, keys, "cutoff_date", "object")
    steps = _carried(aligned, keys, "horizon_step", "float64")
    ts_ids = wide.index.get_level_values("ts_id").to_numpy()
    # `inverse_error` is the one calculated strategy that *fits* something — a per-series weight
    # off these very rows — so it is held to the same rule as the meta-learners and only sees the
    # inner folds. Every strategy is then scored on all of them: the holdout is reserved from the
    # fit, not from the score. `mean` and `median` fit nothing, so the mask does not reach them.
    fit_rows = (fold_ids != holdout_fold_id(cfg)).to_numpy(dtype=bool)

    parts: list[pd.DataFrame] = []
    steps_arr = steps.to_numpy(dtype=float)
    folds_arr = fold_ids.to_numpy(dtype=float)
    sim_mat = (
        similarity_matrix
        if similarity_matrix is not None
        else _resolve_ensemble_similarity_matrix(cfg, oof_df=oof_df)
    )
    for strategy in cfg.ensemble.strategies:
        yhat = _blend_oof_strategy(
            strategy,
            vals,
            present_models,
            ts_ids,
            steps_arr,
            truth,
            learned_weights,
            fit_rows,
            cfg,
            fold_ids=folds_arr,
            similarity_matrix=sim_mat,
            learned_artifacts=learned_artifacts,
        )
        if yhat is None:
            continue
        part = pd.DataFrame(
            {
                "ts_id": wide.index.get_level_values("ts_id"),
                "model_type": f"ensemble_{strategy}",
                "fold_id": fold_ids.to_numpy(),
                "cutoff_date": cutoffs.to_numpy(),
                "forecast_date": wide.index.get_level_values(keys[-1]),
                "horizon_step": steps.to_numpy(),
                "y_true": truth,
                "yhat": yhat,
            }
        )
        part = part[~part["yhat"].isna()].reset_index(drop=True)
        if has_output_constraints(cfg.output) and not part.empty:
            if cfg.output.integer_rounding != "cumulative_round":
                part = apply_output_constraints(part, cfg.output)
            else:
                constrained_parts: list[pd.DataFrame] = []
                for (_tid, _fid), fg in part.groupby(
                    ["ts_id", "fold_id"], sort=False, dropna=False
                ):
                    fg_sorted = fg.sort_values("forecast_date").copy()
                    fg_c = apply_output_constraints(fg_sorted[["yhat"]].copy(), cfg.output)
                    fg_sorted["yhat"] = fg_c["yhat"].to_numpy(dtype=float)
                    constrained_parts.append(fg_sorted)
                part = pd.concat(constrained_parts, ignore_index=True)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)[list(_OOF_BLEND_COLS)] if parts else empty


def _blend_oof_strategy(
    strategy: str,
    vals: np.ndarray,
    models: list[str],
    ts_ids: np.ndarray,
    steps: np.ndarray,
    truth: np.ndarray,
    learned_weights: dict[str, dict[str, float]],
    fit_rows: np.ndarray,
    cfg: RunConfig,
    *,
    fold_ids: np.ndarray | None = None,
    similarity_matrix: pd.DataFrame | np.ndarray | None = None,
    learned_artifacts: Mapping[str, bytes] | None = None,
) -> np.ndarray | None:
    """The blended yhat for one strategy over the OOF value matrix, or ``None`` to skip it.

    ``vals`` is ``(n_rows, n_models)`` of base OOF yhats aligned to ``models``; ``ts_ids``,
    ``steps``, ``truth`` and ``fit_rows`` are per-row, the last marking the folds a weight may be
    estimated from. Skips (returns ``None``) a learned strategy with no fitted weights.
    """
    top_k = cfg.ensemble.top_k
    margin = cfg.ensemble.parsimony_margin
    sim_smoothing = float(getattr(cfg.ensemble, "similarity_smoothing", 0.0))
    sim_k = int(getattr(cfg.ensemble, "similarity_top_k_neighbors", 5))
    if strategy in ("mean", "median") and top_k is None and margin == 0.0:
        if strategy == "mean":
            return _weighted_blend(vals, np.ones(len(models)))
        return np.nanmedian(vals, axis=1)
    if strategy in ("mean", "median"):
        return _filtered_unweighted_oof_blend(
            strategy,
            vals,
            models,
            ts_ids,
            truth,
            fit_rows,
            top_k=top_k,
            parsimony_margin=margin,
            similarity_smoothing=sim_smoothing,
            similarity_top_k_neighbors=sim_k,
            similarity_matrix=similarity_matrix,
        )
    if strategy in ("inverse_error", "champion"):
        return _inverse_error_blend(
            vals,
            models,
            ts_ids,
            truth,
            fit_rows,
            top_k=top_k,
            parsimony_margin=margin,
            champion_only=(strategy == "champion"),
            fold_ids=fold_ids,
            similarity_smoothing=sim_smoothing,
            similarity_top_k_neighbors=sim_k,
            similarity_matrix=similarity_matrix,
        )
    if strategy == "horizon_specialist":
        return _horizon_specialist_oof_blend(
            vals,
            models,
            ts_ids,
            steps,
            truth,
            fit_rows,
            top_k=top_k,
            parsimony_margin=margin,
        )
    wmap = learned_weights.get(strategy)
    if not wmap:  # learned strategy not fitted (e.g. backtest off) → nothing to score
        return None
    weights = np.array([wmap.get(m, 0.0) for m in models], dtype=float)
    if strategy == "xgb" and learned_artifacts and strategy in learned_artifacts:
        estimator = pickle.loads(learned_artifacts[strategy])
        if hasattr(estimator, "predict") and getattr(
            estimator, "n_features_in_", len(models)
        ) == len(models):
            return _predict_with_estimator(vals, estimator, weights)
    return _weighted_blend(vals, weights)


def _series_oof_wape(wblock: np.ndarray, wtruth: np.ndarray) -> np.ndarray:
    """Per-model WAPE over ``wblock`` (``(n_rows, n_models)``) vs ``wtruth`` (``(n_rows,)``).

    Returns ``np.nan`` for any model column that is entirely NaN on ``wblock``.
    """
    truth_f = np.asarray(wtruth, dtype=float)
    denom = float(np.nansum(np.abs(truth_f)))
    abs_err = np.abs(wblock - truth_f[:, None])
    has_obs = np.any(np.isfinite(abs_err), axis=0)
    raw = (
        np.nansum(np.where(np.isfinite(abs_err), abs_err, 0.0), axis=0) / denom
        if denom > 0.0
        else np.nansum(np.where(np.isfinite(abs_err), abs_err, 0.0), axis=0)
    )
    return np.where(has_obs, raw, np.nan)


def _group_row_indices(ts_ids: np.ndarray) -> dict[Any, np.ndarray]:
    """Map each unique ``ts_id`` to its 1-D integer row-index array in $O(N)$ time."""
    if len(ts_ids) == 0:
        return {}
    raw = pd.Series(np.arange(len(ts_ids), dtype=np.intp)).groupby(ts_ids, sort=False).indices
    return {k: np.asarray(v, dtype=np.intp) for k, v in raw.items()}


def _filtered_unweighted_oof_blend(
    strategy: str,
    vals: np.ndarray,
    models: list[str],
    ts_ids: np.ndarray,
    truth: np.ndarray,
    fit_rows: np.ndarray,
    *,
    top_k: int | None,
    parsimony_margin: float,
    similarity_smoothing: float = 0.0,
    similarity_top_k_neighbors: int = 5,
    similarity_matrix: pd.DataFrame | np.ndarray | None = None,
) -> np.ndarray:
    """``mean`` or ``median`` after per-series ``top_k`` and ``parsimony_margin`` pruning."""
    out = np.full(vals.shape[0], np.nan)
    grouped = _group_row_indices(ts_ids)
    wape_by_series: dict[str, np.ndarray] = {}
    for tid_key, idx in grouped.items():
        fit_idx = idx[fit_rows[idx]]
        if len(fit_idx) == 0:
            fit_idx = idx
        wape_by_series[str(tid_key)] = _series_oof_wape(vals[fit_idx], truth[fit_idx])
    if similarity_smoothing > 0.0 and similarity_matrix is not None and len(wape_by_series) >= 2:
        wape_by_series = smooth_oof_losses_by_similarity(
            wape_by_series,
            similarity_matrix,
            smoothing=similarity_smoothing,
            top_k_neighbors=similarity_top_k_neighbors,
        )
    for tid_key, idx in grouped.items():
        block = vals[idx]
        wape = wape_by_series[str(tid_key)]
        w = _select_or_weight_models(
            wape,
            models,
            top_k=top_k,
            parsimony_margin=parsimony_margin,
            champion_only=False,
        )
        active = w > 0.0
        if strategy == "median":
            masked = np.where(active[None, :], block, np.nan)
            out[idx] = np.nanmedian(masked, axis=1)
        else:
            uniform_active = np.where(active, 1.0, 0.0)
            out[idx] = _weighted_blend(block, uniform_active)
    return out


def _inverse_error_blend(
    vals: np.ndarray,
    models: list[str],
    ts_ids: np.ndarray,
    truth: np.ndarray,
    fit_rows: np.ndarray,
    *,
    top_k: int | None = None,
    parsimony_margin: float = 0.0,
    champion_only: bool = False,
    fold_ids: np.ndarray | None = None,
    similarity_smoothing: float = 0.0,
    similarity_top_k_neighbors: int = 5,
    similarity_matrix: pd.DataFrame | np.ndarray | None = None,
) -> np.ndarray:
    """Inverse-WAPE-weighted (or single-winner ``champion``) blend per ``ts_id`` from OOF."""
    out = np.full(vals.shape[0], np.nan)
    grouped = _group_row_indices(ts_ids)
    wape_fit_by_series: dict[str, np.ndarray] = {}
    for tid_key, idx in grouped.items():
        fit_idx = idx[fit_rows[idx]]
        if len(fit_idx) == 0:
            fit_idx = idx
        wape_fit_by_series[str(tid_key)] = _series_oof_wape(vals[fit_idx], truth[fit_idx])
    if (
        similarity_smoothing > 0.0
        and similarity_matrix is not None
        and len(wape_fit_by_series) >= 2
    ):
        wape_fit_by_series = smooth_oof_losses_by_similarity(
            wape_fit_by_series,
            similarity_matrix,
            smoothing=similarity_smoothing,
            top_k_neighbors=similarity_top_k_neighbors,
        )

    # Pre-smooth per-fold leave-one-fold-out WAPE across series when champion_only & multi-fold
    wape_by_fold_series: dict[float, dict[str, np.ndarray]] = {}
    if champion_only and fold_ids is not None:
        all_finite_folds = np.unique(fold_ids[~np.isnan(fold_ids)])
        if len(all_finite_folds) >= 2:
            for f_val in all_finite_folds:
                raw_fold_map: dict[str, np.ndarray] = {}
                for tid_key, idx in grouped.items():
                    s_folds = fold_ids[idx]
                    other_idx = idx[s_folds != f_val]
                    if len(other_idx) == 0:
                        other_idx = idx
                    raw_fold_map[str(tid_key)] = _series_oof_wape(vals[other_idx], truth[other_idx])
                if (
                    similarity_smoothing > 0.0
                    and similarity_matrix is not None
                    and len(raw_fold_map) >= 2
                ):
                    raw_fold_map = smooth_oof_losses_by_similarity(
                        raw_fold_map,
                        similarity_matrix,
                        smoothing=similarity_smoothing,
                        top_k_neighbors=similarity_top_k_neighbors,
                    )
                wape_by_fold_series[float(f_val)] = raw_fold_map

    for tid_key, idx in grouped.items():
        tid_str = str(tid_key)
        if champion_only and fold_ids is not None:
            s_folds = fold_ids[idx]
            unique_folds = np.unique(s_folds[~np.isnan(s_folds)])
            if len(unique_folds) >= 2:
                for f_val in unique_folds:
                    f_mask = s_folds == f_val
                    fold_map = wape_by_fold_series.get(float(f_val), {})
                    if tid_str in fold_map:
                        wape_f = fold_map[tid_str]
                    else:
                        other_idx = idx[~f_mask]
                        wape_f = _series_oof_wape(vals[other_idx], truth[other_idx])
                    weights_f = _select_or_weight_models(
                        wape_f,
                        models,
                        top_k=top_k,
                        parsimony_margin=parsimony_margin,
                        champion_only=True,
                    )
                    out[idx[f_mask]] = _weighted_blend(vals[idx[f_mask]], weights_f)
                nan_f = np.isnan(s_folds)
                if np.any(nan_f):
                    wape_all = wape_fit_by_series[tid_str]
                    w_all = _select_or_weight_models(
                        wape_all,
                        models,
                        top_k=top_k,
                        parsimony_margin=parsimony_margin,
                        champion_only=True,
                    )
                    out[idx[nan_f]] = _weighted_blend(vals[idx[nan_f]], w_all)
                continue
        block = vals[idx]
        wape = wape_fit_by_series[tid_str]
        weights = _select_or_weight_models(
            wape,
            models,
            top_k=top_k,
            parsimony_margin=parsimony_margin,
            champion_only=champion_only,
        )
        out[idx] = _weighted_blend(block, weights)
    return out


def _horizon_specialist_oof_blend(
    vals: np.ndarray,
    models: list[str],
    ts_ids: np.ndarray,
    steps: np.ndarray,
    truth: np.ndarray,
    fit_rows: np.ndarray,
    *,
    top_k: int | None = None,
    parsimony_margin: float = 0.0,
) -> np.ndarray:
    """Per-``(ts_id, horizon_step)`` inverse-WAPE blend over inner folds."""
    out = np.full(vals.shape[0], np.nan)
    for idx in _group_row_indices(ts_ids).values():
        fit_idx = idx[fit_rows[idx]]
        if len(fit_idx) == 0:
            fit_idx = idx
        fallback_wape = _series_oof_wape(vals[fit_idx], truth[fit_idx])
        fallback_w = _select_or_weight_models(
            fallback_wape,
            models,
            top_k=top_k,
            parsimony_margin=parsimony_margin,
            champion_only=False,
        )
        s_steps = steps[idx]
        if np.all(np.isnan(s_steps)):
            out[idx] = _weighted_blend(vals[idx], fallback_w)
            continue
        s_fit = fit_rows[idx]
        finite_steps = np.unique(s_steps[~np.isnan(s_steps)])
        small_step_grid = len(finite_steps) <= 3
        radius = 0 if small_step_grid else max(1, int(np.ceil(len(finite_steps) / 4.0)))
        for step_val in finite_steps:
            step_mask = s_steps == step_val
            h_idx = idx[step_mask]
            exact_fit_count = int(np.count_nonzero(step_mask & s_fit))
            if exact_fit_count >= 2:
                win_mask = (np.abs(s_steps - step_val) <= radius) & s_fit
            else:
                # Single inner fold: exclude the exact step_val point so Fold 0 is not scored
                # on a weight fitted to its own single observation.
                nbr_radius = max(1, radius)
                win_mask = (
                    (np.abs(s_steps - step_val) <= nbr_radius) & (s_steps != step_val) & s_fit
                )
                if not np.any(win_mask):
                    win_mask = (np.abs(s_steps - step_val) <= nbr_radius) & s_fit
            h_fit_idx = idx[win_mask]
            if len(h_fit_idx) == 0:
                h_fit_idx = fit_idx
            wape = _series_oof_wape(vals[h_fit_idx], truth[h_fit_idx])
            if np.all(np.isnan(wape)):
                weights = fallback_w
            else:
                step_w = _select_or_weight_models(
                    wape,
                    models,
                    top_k=top_k,
                    parsimony_margin=parsimony_margin,
                    champion_only=False,
                )
                weights = step_w if small_step_grid else 0.5 * step_w + 0.5 * fallback_w
            out[h_idx] = _weighted_blend(vals[h_idx], weights)
        nan_mask = np.isnan(s_steps)
        if nan_mask.any():
            nan_idx = idx[nan_mask]
            out[nan_idx] = _weighted_blend(vals[nan_idx], fallback_w)
    return out


OOF_BLEND_COLS = _OOF_BLEND_COLS
fold_key = _fold_key
carried = _carried
weighted_blend = _weighted_blend
blend_oof_strategy = _blend_oof_strategy
series_oof_wape = _series_oof_wape
group_row_indices = _group_row_indices
filtered_unweighted_oof_blend = _filtered_unweighted_oof_blend
inverse_error_blend = _inverse_error_blend
horizon_specialist_oof_blend = _horizon_specialist_oof_blend
