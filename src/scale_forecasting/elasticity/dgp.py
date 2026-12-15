"""Synthetic confounded promotional DGP generator for elasticity validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..errors import get_logger
from .nuisance import compute_adstock_vector as _compute_adstock_vector

_log = get_logger(__name__)


def make_confounded_promo_dgp(
    *,
    n_series: int = 3,
    n_days: int = 180,
    true_promo_lift: float = 40.0,
    seasonal_amplitude: float = 35.0,
    pull_forward_fraction: float = 0.25,
    cannibalization_fraction: float = 0.15,
    halo_fraction: float = 0.0,
    adstock_decay: float = 0.0,
    true_pull_forward_dip: float | None = None,
    true_cannibalization_dip: float | None = None,
    true_halo_lift: float | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate a confounded seasonal + promotional retail DGP with known structural parameters.

    Promotions are intentionally scheduled with $4\\times$ higher probability during seasonal peaks
    ($\\sin(2\\pi t / 7) + \\sin(2\\pi t / 30.4375) > 0.35$), causing naive uncontrolled OLS to
    confound seasonal peaks with promotional lift and over-estimate promo lift by $\\ge 25\\%$.
    Includes post-promotion pantry-loading pull-forward dips, cross-SKU cannibalization dips,
    optional complementary halo lift, and optional geometric ad-stock decay.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    t_idx = np.arange(n_days, dtype=np.float64)

    # Seasonal wave shared across series (weekly + monthly harmonics)
    seasonal_wave = 0.55 * np.sin(2.0 * np.pi * t_idx / 7.0) + 0.45 * np.sin(
        2.0 * np.pi * t_idx / 30.4375
    )
    peak_mask = seasonal_wave > 0.20

    # First generate promo schedules across all series so we can compute peer cannibalization
    promo_by_series: list[np.ndarray] = []
    for _i in range(n_series):
        # High promo probability during seasonal peaks (confounding!), low during troughs
        prob = np.where(peak_mask, 0.48, 0.08)
        promo = (rng.uniform(0.0, 1.0, size=n_days) < prob).astype(np.float64)
        promo_by_series.append(promo)

    promo_mat = np.column_stack(promo_by_series)  # shape (n_days, n_series)
    true_pf_dip = (
        -abs(float(true_pull_forward_dip))
        if true_pull_forward_dip is not None
        else -abs(float(true_promo_lift) * float(pull_forward_fraction))
    )
    true_cannib_dip = (
        -abs(float(true_cannibalization_dip))
        if true_cannibalization_dip is not None
        else -abs(float(true_promo_lift) * float(cannibalization_fraction))
    )
    eff_halo_lift = (
        abs(float(true_halo_lift))
        if true_halo_lift is not None
        else abs(float(true_promo_lift) * float(halo_fraction))
    )
    eff_adstock = float(np.clip(float(adstock_decay), 0.0, 0.98))

    frames: list[pd.DataFrame] = []
    for i in range(n_series):
        ts_id = f"sku_{i + 1:03d}"
        base_level = 120.0 + 10.0 * i
        trend = 0.08 * t_idx
        baseline = base_level + trend + float(seasonal_amplitude) * seasonal_wave

        d_vec = promo_mat[:, i]
        a_vec = _compute_adstock_vector(d_vec, eff_adstock) if eff_adstock > 1e-6 else d_vec
        # Post-promo pull-forward dip on the day immediately following an active promo
        d_lag1 = np.zeros(n_days, dtype=np.float64)
        if eff_adstock <= 1e-6:
            d_lag1[1:] = d_vec[:-1] * (1.0 - d_vec[1:])

        # Peer promo intensity when focal SKU is not promoted
        halo_active = np.zeros(n_days, dtype=np.float64)
        if n_series >= 2:
            if eff_halo_lift > 1e-9 and i == 1:
                # Series 0 (sku_001) acts as a complementary halo driver for Series 1 (sku_002)
                halo_active = promo_mat[:, 0]
                sub_cols = [j for j in range(n_series) if j not in (i, 0)]
                if sub_cols:
                    peer_mean = np.mean(promo_mat[:, sub_cols], axis=1)
                    peer_active = np.maximum(0.0, peer_mean - d_vec)
                else:
                    peer_active = np.zeros(n_days, dtype=np.float64)
            else:
                peer_mean = (np.sum(promo_mat, axis=1) - d_vec) / max(1, n_series - 1)
                peer_active = np.maximum(0.0, peer_mean - d_vec)
        else:
            peer_active = np.zeros(n_days, dtype=np.float64)

        causal_lift = float(true_promo_lift) * a_vec
        pf_dip = true_pf_dip * d_lag1
        cannib_dip = true_cannib_dip * peer_active
        halo_vec = eff_halo_lift * halo_active
        noise = rng.normal(0.0, 2.0, size=n_days)

        y = np.maximum(0.0, baseline + causal_lift + pf_dip + cannib_dip + halo_vec + noise)
        row_dict: dict[str, Any] = {
            "ts_id": ts_id,
            "ds": dates,
            "y": np.round(y, 4),
            "promo_flag": d_vec,
            "true_baseline": np.round(baseline, 4),
            "true_causal_lift": np.round(causal_lift, 4),
            "true_pull_forward_dip": np.round(pf_dip, 4),
            "true_cannibalization_dip": np.round(cannib_dip, 4),
        }
        if eff_halo_lift > 1e-9:
            row_dict["true_halo_lift"] = np.round(halo_vec, 4)
        if eff_adstock > 1e-6:
            row_dict["true_adstock_effect"] = np.round(float(true_promo_lift) * (a_vec - d_vec), 4)
        frames.append(pd.DataFrame(row_dict))

    panel_df = pd.concat(frames, ignore_index=True)
    ground_truth: dict[str, Any] = {
        "true_promo_lift": float(true_promo_lift),
        "true_pull_forward_dip": float(true_pf_dip),
        "true_cannibalization_dip": float(true_cannib_dip),
        "seasonal_amplitude": float(seasonal_amplitude),
    }
    if eff_halo_lift > 1e-9:
        ground_truth["true_halo_lift"] = float(eff_halo_lift)
    if eff_adstock > 1e-6:
        ground_truth["adstock_decay"] = float(eff_adstock)
    return panel_df, ground_truth
