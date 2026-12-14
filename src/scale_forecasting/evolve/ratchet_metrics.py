"""3-Gate Anti-Overfitting Ratchet metrics, lockdown panel splitting, and DM statistics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..diagnostics import diebold_mariano_test
from ..errors import ConfigError


@dataclass(frozen=True)
class CandidateEvaluation:
    """Complete evaluation telemetry for one candidate program across all 3 ratchet gates."""

    candidate_id: str
    generation: int
    target: str
    backend: str
    code: str
    ast_valid: bool
    causal_valid: bool
    inner_cv_score: float
    baseline_score: float
    inner_fva_pct: float
    dm_stat: float
    dm_pvalue: float
    worst_decile_fva_pct: float
    gate1_passed: bool
    gate2_passed: bool
    lockdown_baseline_score: float
    lockdown_candidate_score: float
    gate3_passed: bool
    promoted: bool
    status: str
    rejection_reason: str | None
    wall_seconds: float
    series_losses_candidate: tuple[float, ...] = ()
    series_losses_baseline: tuple[float, ...] = ()
    point_losses_candidate: tuple[float, ...] = ()
    point_losses_baseline: tuple[float, ...] = ()

    def to_row(self) -> dict[str, Any]:
        """Convert candidate evaluation to a flat leaderboard row dictionary."""
        return {
            "candidate_id": self.candidate_id,
            "generation": self.generation,
            "target": self.target,
            "backend": self.backend,
            "ast_valid": self.ast_valid,
            "causal_valid": self.causal_valid,
            "inner_cv_score": (
                round(self.inner_cv_score, 6) if math.isfinite(self.inner_cv_score) else None
            ),
            "baseline_score": (
                round(self.baseline_score, 6) if math.isfinite(self.baseline_score) else None
            ),
            "inner_fva_pct": (
                round(self.inner_fva_pct, 4) if math.isfinite(self.inner_fva_pct) else 0.0
            ),
            "dm_pvalue": round(self.dm_pvalue, 6) if math.isfinite(self.dm_pvalue) else None,
            "worst_decile_fva_pct": (
                round(self.worst_decile_fva_pct, 4)
                if math.isfinite(self.worst_decile_fva_pct)
                else None
            ),
            "gate1_passed": self.gate1_passed,
            "gate2_passed": self.gate2_passed,
            "lockdown_baseline_score": (
                round(self.lockdown_baseline_score, 6)
                if math.isfinite(self.lockdown_baseline_score)
                else None
            ),
            "lockdown_candidate_score": (
                round(self.lockdown_candidate_score, 6)
                if math.isfinite(self.lockdown_candidate_score)
                else None
            ),
            "gate3_passed": self.gate3_passed,
            "promoted": self.promoted,
            "status": self.status,
            "rejection_reason": self.rejection_reason,
            "wall_seconds": round(self.wall_seconds, 4),
        }


def split_inner_and_lockdown_panel(
    df: pd.DataFrame,
    horizon: int,
    *,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a historical panel into `(inner_df, lockdown_truth_df, lockdown_future_exog_df)`.

    - ``inner_df``: rows $t \\le T - H_{\\text{lockdown}}$ per series (visible to evolution).
    - ``lockdown_truth_df``: last $H_{\\text{lockdown}}$ historical rows per series with true
      ``y`` (withheld for Gate 3 verification).
    - ``lockdown_future_exog_df``: exogenous covariate rows for the lockdown window with ``y``
      removed so lockdown predictions cannot observe held-out targets.
    """
    work = df.copy()
    if ts_id_col not in work.columns:
        work[ts_id_col] = "series_0"
    y_num = pd.to_numeric(work[target_col], errors="coerce")
    hist = work[y_num.notna()].sort_values([ts_id_col, date_col]).reset_index(drop=True)
    if hist.empty:
        raise ConfigError("Input panel has no valid numeric target rows.")

    h = max(1, int(horizon))
    inner_parts: list[pd.DataFrame] = []
    lock_parts: list[pd.DataFrame] = []

    for _, grp in hist.groupby(ts_id_col, sort=False):
        n_obs = len(grp)
        eff_h = min(h, max(2, n_obs // 4))
        inner_parts.append(grp.iloc[:-eff_h])
        lock_parts.append(grp.iloc[-eff_h:])

    inner_df = pd.concat(inner_parts, ignore_index=True)
    lockdown_truth_df = pd.concat(lock_parts, ignore_index=True)
    exog_cols = [c for c in lockdown_truth_df.columns if c != target_col]
    lockdown_future_exog_df = lockdown_truth_df[exog_cols].copy()
    return inner_df, lockdown_truth_df, lockdown_future_exog_df


def _series_wape(y_true: np.ndarray, yhat: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(yhat)
    if not mask.any():
        return float("nan")
    denom = max(1e-6, float(np.sum(np.abs(y_true[mask]))))
    return float(np.sum(np.abs(y_true[mask] - yhat[mask]))) / denom


def _compute_ratchet_stats(
    series_losses_cand: list[float],
    series_losses_base: list[float],
    point_losses_cand: list[float],
    point_losses_base: list[float],
    *,
    significance_alpha: float,
    worst_decile_floor: float,
) -> dict[str, Any]:
    """Compute inner CV score, FVA %, Diebold-Mariano p-value, worst-decile FVA, and Gates 1-2."""
    sc_arr = np.asarray(series_losses_cand, dtype=float)
    sb_arr = np.asarray(series_losses_base, dtype=float)
    valid = np.isfinite(sc_arr) & np.isfinite(sb_arr)
    if not valid.any():
        return {
            "inner_cv_score": float("inf"),
            "baseline_score": float("inf"),
            "inner_fva_pct": 0.0,
            "dm_stat": 0.0,
            "dm_pvalue": 1.0,
            "worst_decile_fva_pct": -1.0,
            "gate1_passed": False,
            "gate2_passed": False,
            "rejection_reason": (
                "Gate 1 (Inner Walk-Forward CV): candidate produced non-finite predictions."
            ),
        }

    sc = sc_arr[valid]
    sb = sb_arr[valid]
    inner_cv_score = float(np.mean(sc))
    baseline_score = float(np.mean(sb))
    inner_fva_pct = (
        100.0 * (baseline_score - inner_cv_score) / max(1e-9, baseline_score)
        if baseline_score > 1e-9
        else 0.0
    )

    fva_per_series = (sb - sc) / np.maximum(1e-9, sb)
    worst_decile_fva_pct = float(np.percentile(fva_per_series, 10))

    # Diebold-Mariano test across paired point-level and series-level errors
    dm_stat_s, dm_p_s = diebold_mariano_test(sc, sb, h=1)
    dm_stat_p, dm_p_p = diebold_mariano_test(point_losses_cand, point_losses_base, h=1)

    if math.isfinite(dm_p_p) and dm_stat_p < 0:
        dm_stat = dm_stat_p
        dm_pvalue = dm_p_p
        if math.isfinite(dm_p_s) and dm_stat_s < 0:
            dm_pvalue = min(dm_p_p, dm_p_s)
    elif math.isfinite(dm_p_s):
        dm_stat = dm_stat_s
        dm_pvalue = dm_p_s
    else:
        dm_stat = -1.0 if inner_cv_score < baseline_score else 1.0
        dm_pvalue = 0.05 if inner_cv_score < baseline_score else 1.0

    gate1_passed = bool(inner_cv_score < baseline_score - 1e-9)
    if not gate1_passed:
        return {
            "inner_cv_score": inner_cv_score,
            "baseline_score": baseline_score,
            "inner_fva_pct": inner_fva_pct,
            "dm_stat": dm_stat,
            "dm_pvalue": dm_pvalue,
            "worst_decile_fva_pct": worst_decile_fva_pct,
            "gate1_passed": False,
            "gate2_passed": False,
            "rejection_reason": (
                f"Gate 1 (Inner Walk-Forward CV): candidate score ({inner_cv_score:.4f}) "
                f"did not improve upon Forecaster.auto() baseline ({baseline_score:.4f})."
            ),
        }

    # Gate 2: Diebold-Mariano significance (when sample size permits) + worst-decile guard
    n_pts = len(point_losses_cand)
    dm_ok = (
        True
        if n_pts < 6 or not math.isfinite(dm_pvalue)
        else bool(dm_pvalue <= max(significance_alpha, 1e-9))
    )
    tail_ok = bool(worst_decile_fva_pct >= worst_decile_floor - 1e-9)
    gate2_passed = bool(dm_ok and tail_ok)
    rejection_reason: str | None = None
    if not gate2_passed:
        if not tail_ok:
            rejection_reason = (
                f"Gate 2 (Worst-Decile Tail Guard): worst_decile_fva_pct "
                f"({worst_decile_fva_pct:.4f}) fell below floor ({worst_decile_floor:.4f})."
            )
        else:
            rejection_reason = (
                f"Gate 2 (Diebold-Mariano Significance): dm_pvalue ({dm_pvalue:.4f}) "
                f"exceeded significance_alpha ({significance_alpha:.4f})."
            )

    return {
        "inner_cv_score": inner_cv_score,
        "baseline_score": baseline_score,
        "inner_fva_pct": inner_fva_pct,
        "dm_stat": dm_stat,
        "dm_pvalue": dm_pvalue,
        "worst_decile_fva_pct": worst_decile_fva_pct,
        "gate1_passed": True,
        "gate2_passed": gate2_passed,
        "rejection_reason": rejection_reason,
    }


series_wape = _series_wape
compute_ratchet_stats = _compute_ratchet_stats
