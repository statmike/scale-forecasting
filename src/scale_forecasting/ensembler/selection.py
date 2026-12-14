"""Model simplicity ranking, variant pruning, inverse-error weights, and similarity smoothing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..backtest import holdout_fold_id
from ..errors import ConfigError
from ..metrics import compute_metrics, loss_of
from ..models import base_model_name


def _fold_key(oof_df: pd.DataFrame) -> list[str]:
    """The columns that identify one fold's one forecast date, for joining models to each other."""
    date_col = "forecast_date" if "forecast_date" in oof_df.columns else "ds"
    if "cutoff_date" in oof_df.columns and oof_df["cutoff_date"].notna().all():
        return ["ts_id", "cutoff_date", date_col]
    return ["ts_id", "fold_id", date_col]


def inner_fold_mask(oof_df: pd.DataFrame, cfg: RunConfig) -> tuple[np.ndarray, str]:
    """Which OOF rows a fit is allowed to see, and what that says about the resulting numbers."""
    holdout = holdout_fold_id(cfg)
    if "fold_id" not in oof_df.columns:
        return np.ones(len(oof_df), dtype=bool), "in_sample"
    mask = (oof_df["fold_id"] != holdout).to_numpy(dtype=bool)
    if not mask.any():
        return np.ones(len(oof_df), dtype=bool), "in_sample"
    return mask, "holdout"


fold_key = _fold_key


if TYPE_CHECKING:
    from ..config import RunConfig


_RIDGE_ALPHA = 1.0  # L2 strength for the ridge meta-learner

# Stand-ins for "the inner-fold fit was not attempted", so the fallback below is one
# `X.shape[0] == 0` check rather than two branches that have to stay in step.
_EMPTY_X = np.empty((0, 0))
_EMPTY_Y = np.empty(0)

_BASELINE_MODELS: frozenset[str] = frozenset(
    {
        "naive",
        "naive_last",
        "naive_mean",
        "naive_seasonal",
        "naive_drift",
        "naive_moving_average",
        "snaive",
        "moving_average",
        "croston",
        "sba",
        "tsb",
        "adida",
        "imapa",
    }
)
_STATISTICAL_MODELS: frozenset[str] = frozenset(
    {
        "theta",
        "auto_theta",
        "holtwinters",
        "ets",
        "autoets",
        "auto_arima",
        "auto_ces",
        "sarimax",
        "stl_bagging",
        "tbats",
        "ces",
        "mstl",
        "fft",
        "kalman",
        "ucm",
        "arima_plus",
    }
)
_ML_MODELS: frozenset[str] = frozenset(
    {
        "ridge_lags",
        "regression_lags",
        "random_forest",
        "xgboost",
        "lightgbm",
        "catboost",
        "prophet",
    }
)


def _model_simplicity_rank(model_name: str, order_idx: int) -> tuple[int, int]:
    """Return ``(complexity_tier, config_order_idx)`` for Occam's-razor parsimony tie-breaking."""
    root = base_model_name(model_name)
    base = root.split("_")[0] if root not in _BASELINE_MODELS else root
    if root in _BASELINE_MODELS or base in _BASELINE_MODELS:
        return (0, order_idx)
    if root in _STATISTICAL_MODELS:
        return (1, order_idx)
    if root in _ML_MODELS:
        return (2, order_idx)
    return (3, order_idx)


def filter_variants_for_ensemble(
    models: list[str],
    cfg: RunConfig,
    *,
    oof_df: pd.DataFrame | None = None,
    metric_df: pd.DataFrame | None = None,
) -> list[str]:
    """Select the ensemble candidate pool across `<base_model>@<tag>` variants (pure).

    Controlled by ``cfg.ensemble.variant_policy``:
    - ``"all"``: keep all configured model variants.
    - ``"primary_only"``: keep at most one variant per ``base_model_name(m)`` — preferring the
      untagged base model if present, else the first variant of that base model in config order.
    - ``"best_per_base_model"`` (default): when multiple variants of the same ``base_model`` exist,
      keep the variant with the lowest inner-fold OOF loss (or mean ``decision_metric`` loss in
      ``metric_df`` when ``oof_df`` is absent), preventing collinear multi-variant dilution.
    """
    policy = cfg.ensemble.variant_policy
    if policy == "all" or len(models) <= 1:
        return list(models)

    groups: dict[str, list[str]] = {}
    for m in models:
        groups.setdefault(base_model_name(m), []).append(m)
    if all(len(g) == 1 for g in groups.values()):
        return list(models)

    if policy == "primary_only":
        chosen_primary = {(base if base in g else g[0]) for base, g in groups.items()}
        return [m for m in models if m in chosen_primary]

    # policy == "best_per_base_model"
    losses: dict[str, float] = {}
    metric = cfg.backtest.decision_metric
    metric_fallback = (
        metric_df.groupby("model_type")[metric].mean()
        if metric_df is not None and not metric_df.empty and metric in metric_df.columns
        else None
    )
    if (
        oof_df is not None
        and not oof_df.empty
        and {"model_type", "y_true", "yhat"}.issubset(oof_df.columns)
    ):
        inner, _ = inner_fold_mask(oof_df, cfg)
        ref_oof = oof_df[inner] if inner.any() else oof_df
        has_bounds = {"yhat_lower", "yhat_upper"}.issubset(ref_oof.columns)
        for m in models:
            sub = ref_oof[ref_oof["model_type"] == m]
            if sub.empty:
                losses[m] = float("nan")
                continue
            yt = pd.to_numeric(sub["y_true"], errors="coerce").to_numpy(dtype=float)
            yh = pd.to_numeric(sub["yhat"], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(yt) & np.isfinite(yh)
            if not valid.any():
                losses[m] = float("nan")
                continue
            lo = (
                pd.to_numeric(sub["yhat_lower"], errors="coerce").to_numpy(dtype=float)[valid]
                if has_bounds
                else None
            )
            up = (
                pd.to_numeric(sub["yhat_upper"], errors="coerce").to_numpy(dtype=float)[valid]
                if has_bounds
                else None
            )
            panel_scores = compute_metrics(yt[valid], yh[valid], lower=lo, upper=up)
            raw_val = float(panel_scores.get(metric, float("nan")))
            if not np.isfinite(raw_val) and metric_fallback is not None:
                raw_val = float(metric_fallback.get(m, float("nan")))
            if np.isfinite(raw_val):
                losses[m] = loss_of(metric, raw_val)
            else:
                losses[m] = loss_of("wape", float(panel_scores.get("wape", float("nan"))))
    elif metric_fallback is not None:
        for m in models:
            val = float(metric_fallback.get(m, float("nan")))
            losses[m] = loss_of(metric, val)

    order_map = {m: idx for idx, m in enumerate(models)}
    chosen_best: set[str] = set()
    for base, g in groups.items():
        if len(g) == 1:
            chosen_best.add(g[0])
            continue
        finite_candidates = [m for m in g if m in losses and np.isfinite(losses[m])]
        if not finite_candidates:
            chosen_best.add(base if base in g else g[0])
        else:
            winner = min(
                finite_candidates,
                key=lambda m: (
                    losses[m],
                    0 if "@" in m and "univariate" in m else (0 if "cov_none" in m else 1),
                    order_map[m],
                ),
            )
            chosen_best.add(winner)
    return [m for m in models if m in chosen_best]


# --- pure combine helpers (calculated) -----------------------------------------


def mean_combine(yhats: np.ndarray) -> np.ndarray:
    """Row-wise mean across models. ``yhats`` is ``(n_models, horizon)``."""
    return np.asarray(yhats, dtype=float).mean(axis=0)


def median_combine(yhats: np.ndarray) -> np.ndarray:
    """Row-wise median across models — robust to a single wild base forecast."""
    return np.median(np.asarray(yhats, dtype=float), axis=0)


def inverse_error_weights(errors: np.ndarray) -> np.ndarray:
    """Weights ∝ 1/error, normalized to sum to 1.

    Lower-error models get more weight. A zero-error model would divide by zero, so zeros are
    treated as "perfectly trusted" and share the weight equally among themselves. Falls back to
    uniform weights when no error is finite and positive.

    ``errors`` must be **losses** — non-negative, zero is perfect — not raw metric values. That is
    what `metrics.loss_of` produces, and every caller here routes through it. Handing this function
    a metric where larger is better inverts the weighting silently, which is exactly what used to
    happen with ``decision_metric="coverage"``.
    """
    err = np.asarray(errors, dtype=float)
    if err.ndim != 1 or err.size == 0:
        raise ValueError("errors must be a non-empty 1-D array")

    zero = err == 0.0
    if zero.any():
        w = zero.astype(float)
        return w / w.sum()

    finite = np.isfinite(err) & (err > 0.0)
    if not finite.any():
        return np.full(err.size, 1.0 / err.size)

    inv = np.where(finite, 1.0 / err, 0.0)
    return inv / inv.sum()


def _select_or_weight_models(
    errors: np.ndarray,
    models: list[str],
    *,
    top_k: int | None = None,
    parsimony_margin: float = 0.0,
    champion_only: bool = False,
) -> np.ndarray:
    """Compute per-model weights from losses ``errors`` under ``champion``, ``top_k``, and
    ``parsimony_margin`` rules (pure).
    """
    err = np.asarray(errors, dtype=float)
    n = err.size
    if n == 0:
        return np.empty(0, dtype=float)
    finite_idx = [i for i in range(n) if np.isfinite(err[i]) and err[i] >= 0.0]
    if not finite_idx:
        if champion_only:
            best_i = min(range(n), key=lambda i: _model_simplicity_rank(models[i], i))
            w = np.zeros(n, dtype=float)
            w[best_i] = 1.0
            return w
        return np.full(n, 1.0 / n, dtype=float)

    min_err = min(float(err[i]) for i in finite_idx)
    tol = min_err * (1.0 + parsimony_margin) if min_err > 0.0 else parsimony_margin

    if champion_only:
        if parsimony_margin > 0.0:
            elig = [i for i in finite_idx if float(err[i]) <= tol + 1e-12]
        else:
            elig = [i for i in finite_idx if abs(float(err[i]) - min_err) <= 1e-12]
        winner = min(elig, key=lambda i: _model_simplicity_rank(models[i], i))
        w = np.zeros(n, dtype=float)
        w[winner] = 1.0
        return w

    filtered = err.copy()
    if parsimony_margin > 0.0:
        # Drop any higher-complexity model that fails to beat the best simpler model by at least
        # `parsimony_margin`.
        for i in finite_idx:
            rank_i = _model_simplicity_rank(models[i], i)[0]
            simpler_losses = [
                float(err[j])
                for j in finite_idx
                if _model_simplicity_rank(models[j], j)[0] < rank_i
            ]
            if simpler_losses:
                best_simple = min(simpler_losses)
                req = best_simple / (1.0 + parsimony_margin) if best_simple > 0.0 else 0.0
                if float(err[i]) > req + 1e-12:
                    filtered[i] = np.nan

    surviving = [i for i in range(n) if np.isfinite(filtered[i]) and filtered[i] >= 0.0]
    if not surviving:
        surviving = finite_idx
        filtered = err.copy()

    if top_k is not None and top_k < len(surviving):
        ranked = sorted(
            surviving,
            key=lambda i: (float(filtered[i]), _model_simplicity_rank(models[i], i)),
        )
        keep_set = set(ranked[:top_k])
        for i in range(n):
            if i not in keep_set:
                filtered[i] = np.nan

    return inverse_error_weights(filtered)


def smooth_oof_losses_by_similarity(
    losses_by_series: Mapping[str, np.ndarray],
    similarity_matrix: pd.DataFrame | np.ndarray,
    *,
    smoothing: float = 0.0,
    top_k_neighbors: int = 5,
    series_ids: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Smooth per-series OOF loss vectors across the top-$K$ trajectory-similar neighbors.

    For each series $i$ and candidate model $m$:
    $$\\tilde{L}_{i, m} = (1 - \\alpha)\\,L_{i, m}
      + \\alpha \\sum_{j \\in \\mathcal{N}_K(i)} \\tilde{S}_{i, j}\\,L_{j, m}$$
    where $\\alpha = \\text{smoothing} \\in [0, 1]$ and $\\tilde{S}_{i, j}$ are the normalized
    positive trajectory similarities over the top-$K$ peers $j \\ne i$ with $S_{i, j} > 0$.
    """
    if (
        isinstance(smoothing, bool)
        or not isinstance(smoothing, (int, float, np.number))
        or not np.isfinite(float(smoothing))
        or float(smoothing) < 0.0
        or float(smoothing) > 1.0
    ):
        raise ConfigError(
            f"similarity_smoothing must be a finite float in [0.0, 1.0], got {smoothing!r}"
        )
    alpha = float(smoothing)
    ordered_ids = (
        [str(s) for s in series_ids]
        if series_ids is not None
        else [str(k) for k in losses_by_series]
    )
    out: dict[str, np.ndarray] = {
        str(k): np.asarray(v, dtype=float).copy() for k, v in losses_by_series.items()
    }
    if alpha <= 0.0 or len(ordered_ids) <= 1 or similarity_matrix is None:
        return out

    n_s = len(ordered_ids)
    if isinstance(similarity_matrix, pd.DataFrame):
        sim_arr = (
            similarity_matrix.reindex(index=ordered_ids, columns=ordered_ids)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
    else:
        sim_arr = np.asarray(similarity_matrix, dtype=float).copy()
        if sim_arr.shape != (n_s, n_s):
            return out

    k_max = max(1, int(top_k_neighbors))
    for i, tid_i in enumerate(ordered_ids):
        if tid_i not in out:
            continue
        base_loss = np.asarray(losses_by_series[tid_i], dtype=float)
        n_m = len(base_loss)
        peer_cands = [
            (j, float(sim_arr[i, j]))
            for j in range(n_s)
            if j != i
            and ordered_ids[j] in losses_by_series
            and np.isfinite(sim_arr[i, j])
            and float(sim_arr[i, j]) > 0.0
        ]
        if not peer_cands:
            continue
        peer_cands.sort(key=lambda pair: pair[1], reverse=True)
        top_peers = peer_cands[:k_max]

        smoothed = base_loss.copy()
        for m in range(n_m):
            if not np.isfinite(base_loss[m]):
                continue
            w_sum = 0.0
            l_sum = 0.0
            for j, s_ij in top_peers:
                peer_vec = np.asarray(losses_by_series[ordered_ids[j]], dtype=float)
                if m < len(peer_vec) and np.isfinite(peer_vec[m]):
                    w_sum += s_ij
                    l_sum += s_ij * float(peer_vec[m])
            if w_sum > 1e-12:
                neighbor_loss = l_sum / w_sum
                smoothed[m] = (1.0 - alpha) * float(base_loss[m]) + alpha * neighbor_loss
        out[tid_i] = smoothed
    return out


def _resolve_ensemble_similarity_matrix(
    cfg: RunConfig,
    *,
    oof_df: pd.DataFrame | None = None,
    base_df: pd.DataFrame | None = None,
) -> pd.DataFrame | np.ndarray | None:
    """Resolve or compute the pairwise trajectory similarity matrix when smoothing is active."""
    alpha = float(getattr(cfg.ensemble, "similarity_smoothing", 0.0))
    if alpha <= 0.0:
        return None
    for frame in (oof_df, base_df):
        if frame is not None:
            sim_attr = frame.attrs.get("similarity_matrix")
            if sim_attr is not None:
                return sim_attr

    from ..similarity import compute_similarity_matrix

    if (
        oof_df is not None
        and not oof_df.empty
        and "ts_id" in oof_df.columns
        and "y_true" in oof_df.columns
        and int(oof_df["ts_id"].nunique()) >= 2
    ):
        dcol = "forecast_date" if "forecast_date" in oof_df.columns else "ds"
        if dcol in oof_df.columns:
            inner, _ = inner_fold_mask(oof_df, cfg)
            ref_oof = oof_df[inner] if inner.any() else oof_df
            dedup = ref_oof[["ts_id", dcol, "y_true"]].drop_duplicates(subset=["ts_id", dcol])
            return compute_similarity_matrix(
                dedup,
                method="hybrid",
                ts_id_col="ts_id",
                date_col=dcol,
                target_col="y_true",
            ).matrix_df

    if (
        base_df is not None
        and not base_df.empty
        and "ts_id" in base_df.columns
        and "yhat" in base_df.columns
        and int(base_df["ts_id"].nunique()) >= 2
    ):
        dcol = "forecast_date" if "forecast_date" in base_df.columns else "ds"
        if dcol in base_df.columns:
            agg_base = base_df.groupby(["ts_id", dcol])["yhat"].mean().reset_index()
            return compute_similarity_matrix(
                agg_base,
                method="hybrid",
                ts_id_col="ts_id",
                date_col=dcol,
                target_col="yhat",
            ).matrix_df
    return None


RIDGE_ALPHA = _RIDGE_ALPHA
EMPTY_X = _EMPTY_X
EMPTY_Y = _EMPTY_Y
BASELINE_MODELS = _BASELINE_MODELS
STATISTICAL_MODELS = _STATISTICAL_MODELS
ML_MODELS = _ML_MODELS
model_simplicity_rank = _model_simplicity_rank
select_or_weight_models = _select_or_weight_models
resolve_ensemble_similarity_matrix = _resolve_ensemble_similarity_matrix
