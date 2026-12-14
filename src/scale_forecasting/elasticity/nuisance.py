"""Treatment detection, seasonal/holiday nuisance matrices, cross-fitting, and adstock."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..errors import get_logger
from ..seasonality import seasonal_period

_log = get_logger(__name__)


PROMO_ELASTICITY_COLUMNS: tuple[str, ...] = (
    "ts_id",
    "ds",
    "y",
    "baseline_demand",
    "baseline_yhat",
    "net_causal_lift",
    "incremental_promo_lift",
    "adstock_effect",
    "halo_lift",
    "halo_effect",
    "cannibalization_dip",
    "cannibalization_effect",
    "pull_forward_dip",
    "net_incremental_units",
    "net_causal_elasticity",
    "net_promo_lift_pct",
    "own_price_elasticity",
    "promo_lift_pct",
    "naive_ols_lift",
    "confounding_bias_pct",
    "top_cannibal_ts_id",
    "cannibal_similarity_score",
    "top_halo_ts_id",
    "halo_similarity_score",
)

_PROMO_CANDIDATES: tuple[str, ...] = (
    "promo",
    "promotion",
    "onpromotion",
    "promo_flag",
    "promo_depth",
    "discount",
    "discount_pct",
    "markdown",
    "deal",
    "campaign",
    "rebate",
    "coupon",
)

_PRICE_CANDIDATES: tuple[str, ...] = (
    "price",
    "sell_price",
    "unit_price",
    "price_index",
    "price_idx",
    "msrp",
    "list_price",
    "net_price",
    "avg_price",
)


def _detect_treatment_cols(
    df: pd.DataFrame,
    *,
    promo_col: str | None = None,
    price_col: str | None = None,
    exclude_cols: set[str] | None = None,
) -> tuple[str | None, str | None]:
    """Auto-detect promotional and price columns from ``df`` when not explicitly provided."""
    excl = exclude_cols or set()
    cols_lower = {str(c).lower(): str(c) for c in df.columns if str(c) not in excl}

    resolved_promo = promo_col if (promo_col and promo_col in df.columns) else None
    if resolved_promo is None:
        for cand in _PROMO_CANDIDATES:
            if cand in cols_lower:
                resolved_promo = cols_lower[cand]
                break
        if resolved_promo is None:
            for c_low, c_orig in cols_lower.items():
                if any(tok in c_low for tok in ("promo", "discount", "markdown", "deal")):
                    resolved_promo = c_orig
                    break

    resolved_price = price_col if (price_col and price_col in df.columns) else None
    if resolved_price is None:
        for cand in _PRICE_CANDIDATES:
            if cand in cols_lower and cols_lower[cand] != resolved_promo:
                resolved_price = cols_lower[cand]
                break
        if resolved_price is None:
            for c_low, c_orig in cols_lower.items():
                if c_orig != resolved_promo and "price" in c_low and "cost" not in c_low:
                    resolved_price = c_orig
                    break

    return resolved_promo, resolved_price


detect_treatment_cols = _detect_treatment_cols


def _harmonic_schedule_for_freq(
    dates: pd.Series,
    freq: str | None,
) -> tuple[tuple[tuple[float, tuple[int, ...]], ...], bool]:
    """Derive cadence-appropriate Fourier harmonic periods from ``freq`` or timestamps (P0-79)."""
    period = seasonal_period(freq) if freq else None
    if period is None and len(dates) >= 2:
        diffs = dates.sort_values().diff().dropna()
        if not diffs.empty:
            med_diff = pd.Timedelta(diffs.median())
            med_hours = float(med_diff.total_seconds()) / 3600.0
            if med_hours <= 2.0:
                period = 24
            elif med_hours <= 48.0:
                period = 7
            elif med_hours <= 14.0 * 24.0:
                period = 52
            elif med_hours <= 45.0 * 24.0:
                period = 12
            elif med_hours <= 120.0 * 24.0:
                period = 4
            else:
                period = 1
    base_p = float(period or 7)
    if base_p == 24.0:
        return (((base_p, (1, 2, 3)), (base_p * 7.0, (1, 2))), True)
    if base_p == 52.0:
        return (((52.1775, (1, 2, 3)), (13.0444, (1, 2))), False)
    if base_p == 12.0:
        return (((base_p, (1, 2, 3)), (base_p / 3.0, (1, 2))), False)
    if base_p == 4.0:
        return (((base_p, (1, 2)),), False)
    if base_p <= 1.0:
        return ((), False)
    return (
        (
            (base_p, (1, 2)),
            (30.4375, (1, 2)),
            (91.25, (1, 2)),
            (365.25, (1, 2, 3)),
        ),
        True,
    )


def _build_seasonal_nuisance_matrix(
    dates: pd.Series,
    extra_controls: pd.DataFrame | None = None,
    *,
    freq: str | None = None,
) -> np.ndarray:
    """Build cadence-aware nuisance matrix $W_t$ (trend, calendar, and Fourier harmonics)."""
    dt = pd.to_datetime(dates)
    n = len(dt)
    t_idx = np.arange(n, dtype=np.float64)
    t_norm = (t_idx - np.mean(t_idx)) / max(1.0, float(np.std(t_idx)))

    schedule, include_dow = _harmonic_schedule_for_freq(dt, freq)
    cols: list[np.ndarray] = [
        np.ones(n, dtype=np.float64),
        t_norm,
        t_norm**2,
    ]
    if include_dow:
        dow = dt.dt.dayofweek.to_numpy(dtype=np.int64)
        for d_val in range(6):
            dummy = (dow == d_val).astype(np.float64)
            if float(np.std(dummy)) > 1e-9:
                cols.append(dummy)

    fourier_cols: list[np.ndarray] = []
    for period, orders in schedule:
        for k in orders:
            angle = 2.0 * np.pi * k * t_idx / period
            fourier_cols.append(np.sin(angle))
            fourier_cols.append(np.cos(angle))
    # Annual calendar phase derived from actual timestamps (avoids daily index aliasing).
    doy = dt.dt.dayofyear.to_numpy(dtype=np.float64)
    if float(np.std(doy)) > 1e-9:
        for k in (1, 2):
            angle_doy = 2.0 * np.pi * k * doy / 365.25
            fourier_cols.append(np.sin(angle_doy))
            fourier_cols.append(np.cos(angle_doy))
    cols.extend(fourier_cols)
    if extra_controls is not None and not extra_controls.empty:
        for c in extra_controls.columns:
            vals = (
                pd.to_numeric(extra_controls[c], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
            v_std = float(np.std(vals))
            if v_std > 1e-9:
                cols.append((vals - float(np.mean(vals))) / v_std)
    return np.column_stack(cols)


def _cross_fitted_residuals(
    W: np.ndarray,
    targets: np.ndarray,
    *,
    n_folds: int = 5,
    l2_alpha: float = 1.0,
) -> np.ndarray:
    """Compute cross-fitted Robinson / DML residuals $targets - \\hat{E}[targets \\mid W]$."""
    n = W.shape[0]
    p = W.shape[1]
    eff_folds = max(2, min(int(n_folds), max(2, n // 6)))
    preds = np.zeros_like(targets, dtype=np.float64)

    # Contiguous multi-block time-series folds (block_len=2..7) eliminate single-step interleaved
    # autocorrelation leakage while keeping full-span trend & seasonal support on short panels.
    block_len = max(2, min(7, n // max(1, eff_folds * 2)))
    fold_ids = (np.arange(n) // block_len) % eff_folds
    reg = np.eye(p, dtype=np.float64) * float(l2_alpha)
    reg[0, 0] = 0.0  # Unpenalized intercept

    for f_id in range(eff_folds):
        val_mask = fold_ids == f_id
        tr_mask = ~val_mask
        if not np.any(tr_mask) or not np.any(val_mask):
            continue
        W_tr = W[tr_mask]
        y_tr = targets[tr_mask]
        gram = W_tr.T @ W_tr + reg
        try:
            coef = np.linalg.solve(gram, W_tr.T @ y_tr)
        except np.linalg.LinAlgError:
            coef, *_ = np.linalg.lstsq(gram, W_tr.T @ y_tr, rcond=None)
        preds[val_mask] = W[val_mask] @ coef

    return targets - preds


def _fit_ridge_nuisance(
    W: np.ndarray,
    y: np.ndarray,
    *,
    l2_alpha: float = 1.0,
) -> np.ndarray:
    """Fit penalized ridge nuisance baseline $\\hat{g}_0(W)$ on de-promoted demand."""
    p = W.shape[1]
    reg = np.eye(p, dtype=np.float64) * float(l2_alpha)
    reg[0, 0] = 0.0
    gram = W.T @ W + reg
    try:
        coef = np.linalg.solve(gram, W.T @ y)
    except np.linalg.LinAlgError:
        coef, *_ = np.linalg.lstsq(gram, W.T @ y, rcond=None)
    return W @ coef


_MAJOR_HOLIDAY_TOKENS: tuple[str, ...] = (
    "new year",
    "independence",
    "thanksgiving",
    "christmas",
    "easter",
    "good friday",
    "boxing",
    "national day",
    "lunar new year",
    "mid-autumn",
    "diwali",
    "eid",
)


def _build_holiday_nuisance_controls(
    dates: pd.Series,
    holidays: Sequence[Any] | pd.DataFrame | None,
) -> pd.DataFrame | None:
    """Build exact holiday-day, major-holiday, and pre/post holiday-window nuisance columns."""
    if holidays is None:
        return None
    if isinstance(holidays, pd.DataFrame) and holidays.empty:
        return None
    if isinstance(holidays, Sequence) and not isinstance(holidays, (str, bytes)) and not holidays:
        return None

    from ..holiday_window import (
        HolidayWindowConfig,
        build_holiday_window_features,
        extract_holiday_day_ordinals,
    )

    dt_idx = pd.DatetimeIndex(pd.to_datetime(dates))
    if len(dt_idx) == 0:
        return None
    if dt_idx.tz is not None:
        dt_idx = dt_idx.tz_localize(None)
    norm_dates = dt_idx.normalize()
    epoch = pd.Timestamp("1970-01-01")
    d_ord = ((norm_dates - epoch) // pd.Timedelta(days=1)).to_numpy(dtype=np.int64)

    h_ord = extract_holiday_day_ordinals(holidays, ref_dates=norm_dates)
    if len(h_ord) == 0:
        return None

    is_holiday = np.isin(d_ord, h_ord).astype(np.float64)
    is_major_holiday = is_holiday.copy()

    if isinstance(holidays, (list, tuple)):
        country_codes = [
            str(x).strip().upper()
            for x in holidays
            if isinstance(x, str) and 2 <= len(x.strip()) <= 3 and x.strip().isalpha()
        ]
        explicit_items = [
            x
            for x in holidays
            if not (isinstance(x, str) and 2 <= len(x.strip()) <= 3 and x.strip().isalpha())
        ]
        if country_codes:
            import holidays as holidays_pkg

            y_min = int(norm_dates.min().year) - 1
            y_max = int(norm_dates.max().year) + 1
            years = range(y_min, y_max + 1)
            major_dates: list[pd.Timestamp] = []
            for code in country_codes:
                cal = holidays_pkg.country_holidays(code, years=years)
                for day, name in cal.items():
                    name_low = str(name).lower()
                    if (
                        any(tok in name_low for tok in _MAJOR_HOLIDAY_TOKENS)
                        and "juneteenth" not in name_low
                    ):
                        major_dates.append(pd.Timestamp(day))
            if explicit_items:
                for ts in pd.to_datetime(pd.Index(explicit_items)):
                    major_dates.append(pd.Timestamp(ts))
            if major_dates:
                m_idx = pd.DatetimeIndex(major_dates)
                if m_idx.tz is not None:
                    m_idx = m_idx.tz_localize(None)
                m_ord = ((m_idx.normalize() - epoch) // pd.Timedelta(days=1)).to_numpy(
                    dtype=np.int64
                )
                is_major_holiday = np.isin(d_ord, np.unique(m_ord)).astype(np.float64)

    hw = build_holiday_window_features(
        norm_dates,
        holidays,
        HolidayWindowConfig(pre_holiday_days=3, post_holiday_days=2, kernel="linear"),
    )
    n_obs = len(dates)
    return pd.DataFrame(
        {
            "_hol_exact": is_holiday,
            "_hol_major": is_major_holiday,
            "_hol_pre": hw.get("pre_holiday_window", np.zeros(n_obs, dtype=np.float64)),
            "_hol_post": hw.get("post_holiday_window", np.zeros(n_obs, dtype=np.float64)),
        },
        index=dates.index,
    )


def _compute_adstock_vector(d_vec: np.ndarray, decay: float) -> np.ndarray:
    """Apply recursive geometric ad-stock filter $A_t = D_t + \\lambda A_{t-1}$ (pure)."""
    lam = float(np.clip(decay, 0.0, 0.98))
    if lam <= 1e-9 or len(d_vec) == 0:
        return d_vec.copy()
    out = np.empty_like(d_vec, dtype=np.float64)
    acc = 0.0
    for idx, val in enumerate(d_vec):
        acc = float(val) + lam * acc
        out[idx] = acc
    return out


PROMO_CANDIDATES = _PROMO_CANDIDATES
PRICE_CANDIDATES = _PRICE_CANDIDATES
pub_detect_treatment_cols = _detect_treatment_cols
build_seasonal_nuisance_matrix = _build_seasonal_nuisance_matrix
cross_fitted_residuals = _cross_fitted_residuals
fit_ridge_nuisance = _fit_ridge_nuisance
MAJOR_HOLIDAY_TOKENS = _MAJOR_HOLIDAY_TOKENS
build_holiday_nuisance_controls = _build_holiday_nuisance_controls
compute_adstock_vector = _compute_adstock_vector
