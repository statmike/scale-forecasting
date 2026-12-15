"""Out-of-fold normalization, loss evaluation, baseline resolution, and within-fold AR(1) rho
estimation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType

import numpy as np
import pandas as pd

from ..errors import ModelError, get_logger
from ..metrics import compute_metrics, loss_of

_log = get_logger(__name__)

# Preferred order when automatically picking a naive benchmark in `compute_fva` /
# `compute_horizon_decay`.
BASELINE_CANDIDATES: tuple[str, ...] = (
    "naive_seasonal",
    "naive_last",
    "naive_moving_average",
    "naive_mean",
    "naive_drift",
    "snaive",
)

_STAGE_ORDER: Mapping[str, tuple[int, str]] = MappingProxyType(
    {
        "baseline": (1, "Baseline"),
        "statistical": (2, "Statistical"),
        "native": (2, "Statistical / SQL"),
        "ml": (3, "Machine Learning"),
        "deep_learning": (4, "Deep Learning"),
        "automl": (5, "AutoML"),
        "ensemble": (6, "Ensemble"),
    }
)


def _classify_model_stage(model_type: str, baseline_model: str) -> tuple[int, str]:
    """Map ``model_type`` to ``(stage_rank, stage_label)`` on the FVA ladder."""
    from ..models import base_model_name, get_model

    root = base_model_name(model_type)
    if model_type == baseline_model or root.startswith("naive_"):
        return _STAGE_ORDER["baseline"]
    if model_type.startswith("ensemble_"):
        return _STAGE_ORDER["ensemble"]
    try:
        fam = get_model(model_type).family
        return _STAGE_ORDER.get(fam, (2, "Statistical"))
    except (KeyError, ImportError, ValueError, ModelError) as exc:
        _log.debug("Model family lookup fallback for %s: %s", model_type, exc)
        return _STAGE_ORDER["statistical"]


def _resolve_baseline_model(models: Sequence[str], baseline: str | None) -> str:
    """Choose the benchmark model name from ``models``."""
    unique = list(dict.fromkeys(str(m) for m in models))
    if not unique:
        return baseline or "naive_seasonal"
    if baseline is not None and baseline in unique:
        return baseline
    for cand in BASELINE_CANDIDATES:
        if cand in unique:
            return cand
    non_ens = [m for m in unique if not m.startswith("ensemble_")]
    return non_ens[0] if non_ens else unique[0]


def _ensure_oof_columns(oof_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize date and step columns on an OOF DataFrame without mutating the caller's frame."""
    df = oof_df.copy()
    if "forecast_date" not in df.columns and "ds" in df.columns:
        df["forecast_date"] = df["ds"]
    if "ds" not in df.columns and "forecast_date" in df.columns:
        df["ds"] = df["forecast_date"]
    if "ts_id" not in df.columns:
        df["ts_id"] = "series_0"
    if "fold_id" not in df.columns:
        df["fold_id"] = 0
    if "horizon_step" not in df.columns or df["horizon_step"].isna().all():
        df = df.sort_values(["ts_id", "model_type", "fold_id", "forecast_date"])
        df["horizon_step"] = (
            df.groupby(["ts_id", "model_type", "fold_id"], sort=False).cumcount() + 1
        )
    return df


def _cell_metric_loss(
    group: pd.DataFrame,
    metric: str,
    *,
    y_train: np.ndarray | None = None,
) -> float:
    """Compute scalar loss for ``metric`` on one ``(ts_id, model_type)`` or fold slice."""
    y_true = pd.to_numeric(group["y_true"], errors="coerce").to_numpy(dtype=float)
    yhat = pd.to_numeric(group["yhat"], errors="coerce").to_numpy(dtype=float)
    keep = np.isfinite(y_true) & np.isfinite(yhat)
    if not keep.any():
        return float("nan")
    lower = (
        pd.to_numeric(group["yhat_lower"], errors="coerce").to_numpy(dtype=float)[keep]
        if "yhat_lower" in group.columns
        else None
    )
    upper = (
        pd.to_numeric(group["yhat_upper"], errors="coerce").to_numpy(dtype=float)[keep]
        if "yhat_upper" in group.columns
        else None
    )
    eff_y_train = (
        y_train
        if (y_train is not None and len(y_train) >= 2)
        else (y_true[keep] if len(y_true[keep]) >= 2 else None)
    )
    m_dict = compute_metrics(
        y_true[keep],
        yhat[keep],
        y_train=eff_y_train,
        lower=lower if lower is not None and np.isfinite(lower).any() else None,
        upper=upper if upper is not None and np.isfinite(upper).any() else None,
    )
    return float(loss_of(metric, m_dict.get(metric, float("nan"))))


def _ar1_sum_scale(sigmas: np.ndarray, rho: float) -> float:
    """Standard deviation of $\\sum_{i=1}^k e_i$ under AR(1) correlation $\\rho$."""
    k = len(sigmas)
    if k == 0:
        return 0.0
    if k == 1:
        return float(sigmas[0])
    r = float(np.clip(rho, -0.95, 0.98))
    var = float(np.sum(sigmas**2))
    for i in range(k):
        for j in range(i + 1, k):
            var += 2.0 * (r ** (j - i)) * float(sigmas[i]) * float(sigmas[j])
    return math.sqrt(max(var, 0.0))


def _estimate_oof_error_rho(oof_df: pd.DataFrame | None) -> dict[tuple[str, str], float]:
    """Estimate lag-1 residual autocorrelation $\\hat{\\rho}_1$ per ``(ts_id, model_type)``."""
    if oof_df is None or oof_df.empty:
        return {}
    df = _ensure_oof_columns(oof_df)
    rho_map: dict[tuple[str, str], float] = {}
    for (tid, mtype), grp in df.groupby(["ts_id", "model_type"], sort=False):
        x_pairs: list[np.ndarray] = []
        y_pairs: list[np.ndarray] = []
        for _fid, fold_grp in grp.groupby("fold_id", sort=False):
            ordered = fold_grp.sort_values("forecast_date")
            err = (
                pd.to_numeric(ordered["y_true"], errors="coerce")
                - pd.to_numeric(ordered["yhat"], errors="coerce")
            ).to_numpy(dtype=float)
            valid = np.isfinite(err)
            if err.size >= 2:
                pair_ok = valid[:-1] & valid[1:]
                if bool(np.any(pair_ok)):
                    x_pairs.append(err[:-1][pair_ok])
                    y_pairs.append(err[1:][pair_ok])
        if x_pairs:
            all_x = np.concatenate(x_pairs)
            all_y = np.concatenate(y_pairs)
            if all_x.size >= 3:
                e0 = all_x - np.mean(all_x)
                e1 = all_y - np.mean(all_y)
                denom = float(np.sqrt(np.sum(e0**2) * np.sum(e1**2)))
                if denom > 1e-12:
                    rho_map[(str(tid), str(mtype))] = float(
                        np.clip(np.sum(e0 * e1) / denom, -0.5, 0.95)
                    )
    return rho_map


STAGE_ORDER = _STAGE_ORDER
classify_model_stage = _classify_model_stage
resolve_baseline_model = _resolve_baseline_model
ensure_oof_columns = _ensure_oof_columns
cell_metric_loss = _cell_metric_loss
ar1_sum_scale = _ar1_sum_scale
estimate_oof_error_rho = _estimate_oof_error_rho
