"""OOF pivoting, NNLS / Ridge / XGBoost meta-learners, and calculated forecast combination."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from ..config import CALCULATED_STRATEGIES, LEARNED_STRATEGIES
from ..errors import ConfigError, get_logger
from ..metrics import loss_of
from .blend import carried as _carried
from .blend import series_oof_wape as _series_oof_wape

if TYPE_CHECKING:
    from ..config import RunConfig

from .blend import (
    fold_key as _fold_key,
)
from .blend import (
    group_row_indices as _group_row_indices,
)
from .blend import (
    inner_fold_mask,
)
from .blend import (
    weighted_blend as _weighted_blend,
)
from .selection import (
    EMPTY_X as _EMPTY_X,
)
from .selection import (
    EMPTY_Y as _EMPTY_Y,
)
from .selection import (
    RIDGE_ALPHA as _RIDGE_ALPHA,
)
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

_log = get_logger(__name__)


def _pivot_oof(oof_df: pd.DataFrame, models: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Reshape long OOF rows into ``(X, y)`` for stacking.

    ``X`` is ``(n_samples, n_models)`` of base-model OOF forecasts, ``y`` the aligned truth.
    Samples are `_fold_key` keys — ``(ts_id, cutoff_date, forecast_date)`` — and rows missing any
    base model are dropped so every column is comparable. That `dropna` is why the key matters
    here more than anywhere else: a key that fails to align two engines does not merely blend the
    wrong things, it silently deletes the training rows a meta-learner would have fitted on.
    Column order follows ``models`` (stable weights).
    """
    keys = _fold_key(oof_df)
    wide = oof_df.pivot_table(
        index=keys,
        columns="model_type",
        values="yhat",
        aggfunc="first",
    )
    present = [m for m in models if m in wide.columns]
    if not present:
        raise ConfigError(f"OOF is missing all base models {models}; cannot fit learned ensemble")
    missing = [m for m in models if m not in wide.columns]
    if missing:
        _log.warning(
            "OOF is missing failed base models %s; fitting learned ensemble on %s",
            missing,
            present,
        )
    wide = wide[present].dropna()

    truth = oof_df.drop_duplicates(keys).set_index(keys)["y_true"].reindex(wide.index)
    X_arr = wide.to_numpy(dtype=float)
    y_arr = pd.to_numeric(truth, errors="coerce").to_numpy(dtype=float)
    finite_mask = np.isfinite(X_arr).all(axis=1) & np.isfinite(y_arr)
    return X_arr[finite_mask], y_arr[finite_mask]


def _fit_nnls(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Non-negative least squares: weights ≥ 0 (no model enters with a negative weight)."""
    weights, _ = nnls(X, y)
    return np.asarray(weights, dtype=float)


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = _RIDGE_ALPHA) -> np.ndarray:
    """Closed-form ridge regression weights: ``(XᵀX + αI)⁻¹ Xᵀy`` (no intercept)."""
    xtx = X.T @ X
    reg = xtx + alpha * np.eye(xtx.shape[0])
    return np.asarray(np.linalg.solve(reg, X.T @ y), dtype=float)


def _fit_xgb(X: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, object]:
    """Fit an ``XGBRegressor`` meta-learner and compute a linear projection surrogate.

    Predictions use ``model.predict(X)`` directly when the fitted estimator artifact is supplied
    (P0-40). The returned weight vector projects ``model.predict(X)`` onto ``X`` via regularized
    least squares so fallback linear summaries preserve sign and scale rather than using raw
    tree split counts (``feature_importances_``).
    """
    try:
        from xgboost import XGBRegressor
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ConfigError("xgb ensemble needs xgboost; install the 'models' extra") from e
    model = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=seed)
    model.fit(X, y)
    y_hat = np.asarray(model.predict(X), dtype=float)
    n_models = X.shape[1]
    xtx = X.T @ X
    reg_scale = max(float(np.trace(xtx)) / max(1, n_models), 1.0) * 1e-6
    try:
        surrogate = np.asarray(
            np.linalg.solve(xtx + reg_scale * np.eye(n_models), X.T @ y_hat),
            dtype=float,
        )
    except np.linalg.LinAlgError:
        surrogate, _, _, _ = np.linalg.lstsq(X, y_hat, rcond=None)
        surrogate = np.asarray(surrogate, dtype=float)
    if not np.all(np.isfinite(surrogate)):
        surrogate = np.full(n_models, 1.0 / max(1, n_models), dtype=float)
    return surrogate, model


def fit_learned(
    oof_df: pd.DataFrame, cfg: RunConfig
) -> tuple[dict[str, dict[str, float]], dict[str, bytes], str]:
    """Fit every learned strategy in ``cfg`` on the backtest OOF's **inner** folds.

    Returns ``(weights, artifacts, scoring_basis)``:
      * ``weights[strategy]`` maps base-model name → learned weight,
      * ``artifacts[strategy]`` is the pickled, uploadable meta-learner payload,
      * ``scoring_basis`` is ``"holdout"`` when the newest fold was successfully reserved from the
        fit and ``"in_sample"`` when it could not be — the caller writes it to the registry beside
        the metrics it qualifies.

    **The newest fold is not in ``X``.** A meta-learner that trains and is scored on the same folds
    reports a fit statistic, and it lands in the same leaderboard column as the base models'
    genuinely out-of-fold numbers, where nothing distinguishes the two. Holding the newest fold out
    of the fit is what makes ``ensemble_nnls`` comparable to ``theta`` — see `inner_fold_mask`.

    Refuses to run when backtesting is off — a learned ensemble has no legitimate,
    leakage-free data to train on (the guard that keeps stacking honest). Base models come
    from ``cfg.models`` in order; native vs python doesn't matter — only their OOF forecasts do.
    """
    learned = [s for s in cfg.ensemble.strategies if s in LEARNED_STRATEGIES]
    if not learned:
        return {}, {}, "holdout"
    if not cfg.backtest.enabled:
        raise ConfigError(
            "learned ensemble strategies require backtest.enabled=true (they train on OOF)"
        )
    if oof_df.empty:
        raise ConfigError("cannot fit a learned ensemble: backtest_oof is empty")

    models = filter_variants_for_ensemble(list(cfg.models), cfg, oof_df=oof_df)
    inner, basis = inner_fold_mask(oof_df, cfg)
    active_models: list[str]
    if basis == "holdout":
        inner_df = oof_df[inner]
        inner_avail = set(inner_df["model_type"].unique()) if not inner_df.empty else set()
        active_models = [m for m in models if m in inner_avail]
        X, y = _pivot_oof(inner_df, active_models) if active_models else (_EMPTY_X, _EMPTY_Y)
    else:
        active_models = []
        X, y = _EMPTY_X, _EMPTY_Y
    if X.shape[0] == 0:
        # The inner folds exist but no *complete* row survives across surviving base models there —
        # fall back to all OOF rows and record scoring_basis="in_sample".
        basis = "in_sample"
        all_avail = set(oof_df["model_type"].unique())
        active_models = [m for m in models if m in all_avail]
        if not active_models:
            raise ConfigError(
                f"OOF is missing all base models {models}; cannot fit learned ensemble"
            )
        X, y = _pivot_oof(oof_df, active_models)
    if X.shape[0] == 0:
        raise ConfigError("no complete OOF rows across surviving base models to train on")

    weights: dict[str, dict[str, float]] = {}
    artifacts: dict[str, bytes] = {}
    for strategy in learned:
        if strategy == "nnls":
            w = _fit_nnls(X, y)
            payload: object = {"strategy": strategy, "models": active_models, "weights": w.tolist()}
        elif strategy == "ridge":
            w = _fit_ridge(X, y)
            payload = {"strategy": strategy, "models": active_models, "weights": w.tolist()}
        else:  # xgb
            w, payload = _fit_xgb(X, y, seed=0)
        weights[strategy] = {m: float(wi) for m, wi in zip(active_models, w, strict=True)}
        artifacts[strategy] = pickle.dumps(payload)
        _log.info("fit %s ensemble on %d %s OOF rows", strategy, X.shape[0], basis)

    return weights, artifacts, basis


# --- calculated ensembles in pandas (Write-API path) ---------------------------

# The prediction-row columns combine_calculated emits (ensemble_id + run_id filled by the caller).
_PRED_OUT_COLS = ("ts_id", "model_type", "forecast_date", "yhat", "yhat_lower", "yhat_upper")


def _pruned_models(
    cfg: RunConfig,
    metric_df: pd.DataFrame | None,
    oof_df: pd.DataFrame | None = None,
) -> list[str]:
    """The base models a calculated ensemble should blend, after optional pruning (pure).

    Pruning (``ensemble.prune_threshold`` > 0) drops any model whose mean backtest decision metric
    is worse than the threshold, so a bad base model can't drag the consensus down — equivalent to
    a ``model_type NOT IN (… metric > threshold)`` filter, but applied fleet-wide (a model pruned
    on its run-level metric is dropped from every series' blend). Threshold 0.0, or no metric
    frame, means no pruning. Order follows ``cfg.models`` (stable).
    """
    models = filter_variants_for_ensemble(list(cfg.models), cfg, oof_df=oof_df, metric_df=metric_df)
    threshold = cfg.ensemble.prune_threshold
    if threshold <= 0.0 or metric_df is None or metric_df.empty:
        return models
    metric = cfg.backtest.decision_metric
    if metric not in metric_df.columns:
        return models
    mean_by_model = metric_df.groupby("model_type")[metric].mean()

    def keep(name: str) -> bool:
        mean = mean_by_model.get(name, float("nan"))
        if mean != mean:  # no scored rows for this model — no evidence, so keep it (as before)
            return True
        return not (loss_of(metric, float(mean)) > threshold)

    kept = [m for m in models if keep(m)]
    if kept or not models:
        return kept
    # Never prune down to an empty pool: retain the single lowest-loss model.
    best_model = min(
        models,
        key=lambda name: loss_of(metric, float(mean_by_model.get(name, float("nan")))),
    )
    return [best_model]


def _calc_blend(strategy: str, vals: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    """Blend an ``(n_rows, n_models)`` value matrix by one calculated strategy (pure).

    ``mean``/``median`` are unweighted when ``weights`` is ``None``; when ``top_k`` or
    ``parsimony_margin`` is active on ``median``, zero-weight columns are masked to NaN before
    taking the row median. Weighted strategies pass their per-row weight matrix.
    """
    if strategy == "median":
        if weights is not None:
            masked = np.where(weights > 0.0, vals, np.nan)
            return np.nanmedian(masked, axis=1)
        return np.nanmedian(vals, axis=1)
    w = np.ones(vals.shape[1]) if weights is None else weights
    return _weighted_blend(vals, w)


def combine_calculated(
    base_df: pd.DataFrame,
    cfg: RunConfig,
    metric_df: pd.DataFrame | None = None,
    oof_df: pd.DataFrame | None = None,
    *,
    similarity_matrix: pd.DataFrame | np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Blend base predictions into ``ensemble_<s>`` rows for every calculated strategy (pure).

    Builds the ``ensemble_<s>`` rows in pandas rather than via SQL ``INSERT…SELECT``: reads the base
    ``forecast_predictions`` (long-format ``ts_id, model_type, forecast_date, yhat, yhat_lower,
    yhat_upper``) and returns prediction-row dicts the caller stamps with ``run_id``/``ensemble_id``
    and appends via the Storage Write API. Supports ``mean``, ``median``, ``inverse_error``,
    ``champion`` (per-series single winner), and ``horizon_specialist`` (per-series,
    per-horizon-step inverse-error blend when ``oof_df`` is supplied, falling back to series-level
    ``inverse_error`` otherwise), as well as ``top_k`` and ``parsimony_margin`` pruning.
    """
    calculated = [s for s in cfg.ensemble.strategies if s in CALCULATED_STRATEGIES]
    if not calculated or base_df.empty:
        return []
    models = _pruned_models(cfg, metric_df, oof_df=oof_df)
    present = [m for m in models if m in set(base_df["model_type"].unique())]
    if not present:
        return []

    # One wide frame per value column, aligned to the present base models, reused across strategies.
    keys = ["ts_id", "forecast_date"]
    wide = {
        col: base_df.pivot_table(index=keys, columns="model_type", values=col).reindex(
            columns=present
        )
        for col in ("yhat", "yhat_lower", "yhat_upper")
    }
    index = wide["yhat"].index
    ts_ids_arr = np.asarray(index.get_level_values("ts_id"))
    has_selection_filter = cfg.ensemble.top_k is not None or cfg.ensemble.parsimony_margin > 0.0

    ie_weights: np.ndarray | None = None
    if "inverse_error" in calculated or (
        has_selection_filter and ("mean" in calculated or "median" in calculated)
    ):
        ie_weights = _inverse_error_weight_matrix(
            present,
            cfg,
            metric_df,
            ts_ids_arr,
            champion_only=False,
            oof_df=oof_df,
            base_df=base_df,
            similarity_matrix=similarity_matrix,
        )

    champ_weights: np.ndarray | None = None
    if "champion" in calculated:
        champ_weights = _inverse_error_weight_matrix(
            present,
            cfg,
            metric_df,
            ts_ids_arr,
            champion_only=True,
            oof_df=oof_df,
            base_df=base_df,
            similarity_matrix=similarity_matrix,
        )

    hs_weights: np.ndarray | None = None
    if "horizon_specialist" in calculated:
        hs_weights = _horizon_specialist_weight_matrix(present, cfg, metric_df, oof_df, index)

    rows: list[dict[str, Any]] = []
    for strategy in calculated:
        weights: np.ndarray | None = None
        if strategy == "inverse_error":
            weights = ie_weights
        elif strategy == "champion":
            weights = champ_weights
        elif strategy == "horizon_specialist":
            weights = hs_weights
        elif has_selection_filter and ie_weights is not None:
            weights = np.where(ie_weights > 0.0, 1.0, 0.0)
        blended = {
            col: _calc_blend(strategy, wide[col].to_numpy(dtype=float), weights)
            for col in ("yhat", "yhat_lower", "yhat_upper")
        }
        model_type = f"ensemble_{strategy}"
        for i, (ts_id, forecast_date) in enumerate(index):
            yh = blended["yhat"][i]
            if np.isnan(yh):
                continue
            lo, up = blended["yhat_lower"][i], blended["yhat_upper"][i]
            rows.append(
                {
                    "ts_id": ts_id,
                    "model_type": model_type,
                    "forecast_date": forecast_date,
                    "yhat": float(yh),
                    "yhat_lower": None if np.isnan(lo) else float(lo),
                    "yhat_upper": None if np.isnan(up) else float(up),
                }
            )
    return rows


def _inverse_error_weight_matrix(
    models: list[str],
    cfg: RunConfig,
    metric_df: pd.DataFrame | None,
    ts_ids: np.ndarray,
    *,
    champion_only: bool = False,
    oof_df: pd.DataFrame | None = None,
    base_df: pd.DataFrame | None = None,
    similarity_matrix: pd.DataFrame | np.ndarray | None = None,
) -> np.ndarray:
    """Inverse-error (or ``champion``) weights per prediction row, estimated **per series**."""
    n = len(models)
    metric = cfg.backtest.decision_metric
    top_k = cfg.ensemble.top_k
    margin = cfg.ensemble.parsimony_margin
    uniform = np.full(n, 1.0 / n)
    if metric_df is None or metric_df.empty or metric not in metric_df.columns:
        if champion_only:
            fallback = np.zeros(n, dtype=float)
            fallback[0] = 1.0
            return np.tile(fallback, (len(ts_ids), 1))
        return np.tile(uniform, (len(ts_ids), 1))
    if "ts_id" not in metric_df.columns:
        return np.tile(
            _inverse_error_run_weights(models, cfg, metric_df, champion_only=champion_only),
            (len(ts_ids), 1),
        )

    mean_by_series = (
        metric_df.groupby(["ts_id", "model_type"])[metric]
        .mean()
        .unstack("model_type")
        .reindex(columns=models)
    )
    losses_by_series: dict[str, np.ndarray] = {}
    for ts_id, row in zip(mean_by_series.index, mean_by_series.to_numpy(), strict=True):
        losses_by_series[str(ts_id)] = np.array(
            [loss_of(metric, float(v)) for v in row], dtype=float
        )

    sim_smoothing = float(getattr(cfg.ensemble, "similarity_smoothing", 0.0))
    sim_k = int(getattr(cfg.ensemble, "similarity_top_k_neighbors", 5))
    if sim_smoothing > 0.0 and len(losses_by_series) >= 2:
        sim_mat = similarity_matrix
        if sim_mat is None:
            sim_mat = metric_df.attrs.get("similarity_matrix")
        if sim_mat is None:
            sim_mat = _resolve_ensemble_similarity_matrix(cfg, oof_df=oof_df, base_df=base_df)
        if sim_mat is not None:
            losses_by_series = smooth_oof_losses_by_similarity(
                losses_by_series,
                sim_mat,
                smoothing=sim_smoothing,
                top_k_neighbors=sim_k,
            )

    per_series: dict[str, np.ndarray] = {}
    for tid_str, losses in losses_by_series.items():
        per_series[tid_str] = _select_or_weight_models(
            losses,
            models,
            top_k=top_k,
            parsimony_margin=margin,
            champion_only=champion_only,
        )
    return np.array([per_series.get(str(t), uniform) for t in ts_ids], dtype=float)


def _inverse_error_run_weights(
    models: list[str],
    cfg: RunConfig,
    metric_df: pd.DataFrame | None,
    *,
    champion_only: bool = False,
) -> np.ndarray:
    """Per-model inverse-error weights pooled over the whole metric frame (pure)."""
    n = len(models)
    metric = cfg.backtest.decision_metric
    if metric_df is None or metric_df.empty or metric not in metric_df.columns:
        return np.full(n, 1.0 / n)
    mean_by_model = metric_df.groupby("model_type")[metric].mean()
    errors = np.array(
        [loss_of(metric, float(mean_by_model.get(m, np.nan))) for m in models], dtype=float
    )
    return _select_or_weight_models(
        errors,
        models,
        top_k=cfg.ensemble.top_k,
        parsimony_margin=cfg.ensemble.parsimony_margin,
        champion_only=champion_only,
    )


def _horizon_specialist_weight_matrix(
    models: list[str],
    cfg: RunConfig,
    metric_df: pd.DataFrame | None,
    oof_df: pd.DataFrame | None,
    index: pd.Index,
) -> np.ndarray:
    """Per-``(ts_id, horizon_step)`` weight matrix ``(n_rows, n_models)`` for future predictions.

    Assigns each future prediction row its 1-based ordinal ``horizon_step`` within its ``ts_id``
    (sorted by ``forecast_date``) and looks up the inner-fold OOF WAPE for ``(ts_id, step)``.
    Falls back to series-level `_inverse_error_weight_matrix` when ``oof_df`` is absent or empty.
    """
    ts_ids = np.asarray(index.get_level_values("ts_id"))
    fallback = _inverse_error_weight_matrix(models, cfg, metric_df, ts_ids, champion_only=False)
    if oof_df is None or oof_df.empty or "horizon_step" not in oof_df.columns:
        return fallback

    keys = _fold_key(oof_df)
    wide = oof_df.pivot_table(index=keys, columns="model_type", values="yhat", aggfunc="first")
    present_in_oof = [m for m in models if m in wide.columns]
    if not present_in_oof:
        return fallback

    vals = wide.reindex(columns=models).to_numpy(dtype=float)
    aligned = oof_df.drop_duplicates(keys).set_index(keys).reindex(wide.index)
    truth = aligned["y_true"].to_numpy(dtype=float)
    steps = _carried(aligned, keys, "horizon_step", "float64").to_numpy(dtype=float)
    oof_ts = wide.index.get_level_values("ts_id").to_numpy()

    top_k = cfg.ensemble.top_k
    margin = cfg.ensemble.parsimony_margin
    step_weights: dict[tuple[str, int], np.ndarray] = {}
    small_step_grid_by_ts: dict[str, bool] = {}
    for tid, idx in _group_row_indices(oof_ts).items():
        s_steps = steps[idx]
        if np.all(np.isnan(s_steps)):
            continue
        finite_steps = np.unique(s_steps[~np.isnan(s_steps)])
        small_step_grid = len(finite_steps) <= 3
        tid_str = str(tid)
        small_step_grid_by_ts[tid_str] = small_step_grid
        radius = 0 if small_step_grid else max(1, int(np.ceil(len(finite_steps) / 4.0)))
        for step_val in finite_steps:
            win_mask = np.abs(s_steps - step_val) <= radius
            h_fit_idx = idx[win_mask]
            if len(h_fit_idx) == 0:
                h_fit_idx = idx
            wape = _series_oof_wape(vals[h_fit_idx], truth[h_fit_idx])
            if not np.all(np.isnan(wape)):
                step_weights[(tid_str, round(float(step_val)))] = _select_or_weight_models(
                    wape,
                    models,
                    top_k=top_k,
                    parsimony_margin=margin,
                    champion_only=False,
                )

    if not step_weights:
        return fallback

    out = fallback.copy()
    # Compute 1-based horizon_step for each row in `index` (already sorted by (ts_id, forecast_date)
    # from pivot_table) and shrink 50% toward series-level inverse-error fallback weights.
    step_counter: dict[str, int] = {}
    for i, tid_raw in enumerate(ts_ids):
        tid_str = str(tid_raw)
        step_idx = step_counter.get(tid_str, 0) + 1
        step_counter[tid_str] = step_idx
        w = step_weights.get((tid_str, step_idx))
        if w is not None:
            out[i] = w if small_step_grid_by_ts.get(tid_str, False) else 0.5 * w + 0.5 * fallback[i]
    return out


pivot_oof = _pivot_oof
fit_nnls = _fit_nnls
fit_ridge = _fit_ridge
fit_xgb = _fit_xgb
PRED_OUT_COLS = _PRED_OUT_COLS
pruned_models = _pruned_models
calc_blend = _calc_blend
inverse_error_weight_matrix = _inverse_error_weight_matrix
inverse_error_run_weights = _inverse_error_run_weights
horizon_specialist_weight_matrix = _horizon_specialist_weight_matrix
