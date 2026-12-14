"""Deterministic synthetic DGP benchmark panel generators."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from .schema import BenchmarkDataset, BenchmarkSpec
from .synthetic_catalog import BENCHMARK_NAMES
from .synthetic_catalog import BENCHMARK_SPECS as _SPECS


def load_benchmark(
    name: str,
    *,
    n_series: int | None = None,
    history_length: int | None = None,
    horizon: int | None = None,
    seed: int | None = None,
) -> BenchmarkDataset:
    """Deterministically generate one canonical DGP benchmark dataset by name.

    Args:
        name: Benchmark identifier in :data:`BENCHMARK_NAMES`.
        n_series: Optional override for number of series in the panel.
        history_length: Optional override for historical observations per series.
        horizon: Optional override for forecast horizon steps.
        seed: Optional override for random number generator seed.

    Returns:
        :class:`BenchmarkDataset` containing `.spec`, `.df`, `.future_df`, and `.oracle_future_df`.
    """
    if name not in _SPECS:
        valid = ", ".join(BENCHMARK_NAMES)
        raise ValueError(f"Unknown benchmark '{name}'. Valid benchmarks: {valid}")
    base_spec = _SPECS[name]
    eff_n = int(n_series if n_series is not None else base_spec.n_series)
    eff_t = int(history_length if history_length is not None else base_spec.history_length)
    eff_h = int(horizon if horizon is not None else base_spec.horizon)
    eff_seed = int(seed if seed is not None else base_spec.seed)
    spec = BenchmarkSpec(
        **{
            **asdict(base_spec),
            "n_series": eff_n,
            "history_length": eff_t,
            "horizon": eff_h,
            "seed": eff_seed,
        }
    )
    rng = np.random.default_rng(eff_seed)
    total_len = eff_t + eff_h
    dates = pd.date_range("2025-01-01", periods=total_len, freq=spec.freq)
    t_idx = np.arange(total_len, dtype=np.float64)

    hist_rows: list[pd.DataFrame] = []
    fut_rows: list[pd.DataFrame] = []
    oracle_rows: list[pd.DataFrame] = []

    for i in range(eff_n):
        ts_id = f"series_{i + 1:03d}"
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        weekly = np.sin(2.0 * np.pi * t_idx / 7.0 + phase) + 0.35 * np.cos(
            4.0 * np.pi * t_idx / 7.0 + phase
        )
        extra_cols: dict[str, np.ndarray | list[Any]] = {}
        start_idx = 0

        if name == "dgp_01_smooth_seasonal":
            base_level = float(rng.uniform(80.0, 160.0))
            slope = float(rng.uniform(0.15, 0.45))
            amp = 0.18 * base_level
            mu = np.maximum(1.0, base_level + slope * t_idx + amp * weekly)
            noise = rng.normal(0.0, 0.04 * base_level, size=total_len)
            y_all = np.maximum(0.0, mu + noise)

        elif name == "dgp_02_multiplicative_log":
            log_base = float(rng.uniform(3.2, 4.0))
            log_slope = float(rng.uniform(0.014, 0.021))
            log_season = 0.38 * np.sin(2.0 * np.pi * t_idx / 7.0 + phase)
            sigma = 0.14
            eps = rng.normal(0.0, sigma, size=total_len)
            log_mu = log_base + log_slope * t_idx + log_season
            # Conditional expectation of exp(log_mu + eps) - 1 under log-normal shocks
            mu = np.maximum(0.0, np.expm1(log_mu + 0.5 * sigma**2))
            y_all = np.maximum(0.0, np.expm1(log_mu + eps))

        elif name == "dgp_03_intermittent_lumpy":
            is_sparse = i < round(0.65 * eff_n)
            if is_sparse:
                p_demand = float(rng.uniform(0.22, 0.38))
                mean_size = float(rng.uniform(4.0, 14.0))
                occ = rng.binomial(1, p_demand, size=total_len)
                sizes = rng.poisson(lam=mean_size, size=total_len) + 1
                mu = np.full(total_len, p_demand * (mean_size + 1.0), dtype=np.float64)
                y_all = (occ * sizes).astype(np.float64)
            else:
                lam = float(rng.uniform(12.0, 28.0))
                mu = np.maximum(1.0, lam + 3.5 * np.sin(2.0 * np.pi * t_idx / 7.0 + phase))
                y_all = rng.poisson(lam=mu).astype(np.float64)

        elif name == "dgp_04_true_vs_decoy_covs":
            base_level = float(rng.uniform(90.0, 140.0))
            promo_depth = (
                (rng.uniform(0.0, 1.0, size=total_len) < 0.25)
                * rng.uniform(0.15, 0.45, size=total_len)
            ).round(3)
            price_index = np.clip(
                1.0 + np.cumsum(rng.normal(0.0, 0.015, size=total_len)), 0.75, 1.30
            ).round(3)
            noise_a = rng.normal(0.0, 1.0, size=total_len).round(3)
            noise_b = np.cumsum(rng.normal(0.0, 0.2, size=total_len)).round(3)
            noise_c = rng.uniform(-1.0, 1.0, size=total_len).round(3)

            mu = np.maximum(
                5.0,
                base_level
                + 0.12 * t_idx
                + 14.0 * weekly
                + 85.0 * promo_depth
                - 55.0 * (price_index - 1.0),
            )
            y_all = np.maximum(0.0, mu + rng.normal(0.0, 3.2, size=total_len))
            extra_cols = {
                "promo_depth": promo_depth,
                "price_index": price_index,
                "noise_a": noise_a,
                "noise_b": noise_b,
                "noise_c": noise_c,
            }

        elif name == "dgp_05_horizon_crossover":
            base_level = float(rng.uniform(100.0, 150.0))
            promo_flag = (rng.uniform(0.0, 1.0, size=total_len) < 0.22).astype(np.float64)
            det_signal = base_level + 22.0 * weekly + 48.0 * promo_flag
            # AR(1) shock with phi = 0.78 dominates steps 1..5, then decays into det_signal
            phi = 0.78
            ar_shock = np.zeros(total_len, dtype=np.float64)
            innov = rng.normal(0.0, 11.0, size=total_len)
            for t in range(1, total_len):
                ar_shock[t] = phi * ar_shock[t - 1] + innov[t]
            # Force a meaningful end-of-history shock so the horizon crossover is sharp
            ar_shock[eff_t - 1] = float(rng.choice([-1.0, 1.0]) * rng.uniform(28.0, 42.0))
            for h_idx in range(eff_h):
                t = eff_t + h_idx
                ar_shock[t] = phi * ar_shock[t - 1] + innov[t]
            y_all = np.maximum(1.0, det_signal + ar_shock)
            mu = det_signal.copy()
            last_shock = ar_shock[eff_t - 1]
            for h_idx in range(eff_h):
                mu[eff_t + h_idx] = max(
                    1.0, det_signal[eff_t + h_idx] + (phi ** (h_idx + 1)) * last_shock
                )
            extra_cols = {"promo_flag": promo_flag}

        elif name == "dgp_06_structural_break_spikes":
            base_level = float(rng.uniform(75.0, 125.0))
            break_idx = int(0.65 * eff_t)
            step_shift = np.where(t_idx >= break_idx, 0.65 * base_level, 0.0)
            mu = np.maximum(5.0, base_level + 0.08 * t_idx + step_shift + 12.0 * weekly)
            y_all = np.maximum(0.0, mu + rng.normal(0.0, 3.0, size=total_len))
            # Inject 3 isolated historical anomalous spikes (never in future horizon)
            spike_positions = [int(0.20 * eff_t), int(0.45 * eff_t), int(0.82 * eff_t)]
            for pos in spike_positions:
                if 0 <= pos < eff_t:
                    y_all[pos] += 1.65 * base_level

        elif name == "dgp_07_censored_stockouts":
            base_level = float(rng.uniform(95.0, 135.0))
            promo_flag = (rng.uniform(0.0, 1.0, size=total_len) < 0.20).astype(np.float64)
            mu = np.maximum(10.0, base_level + 0.15 * t_idx + 16.0 * weekly + 45.0 * promo_flag)
            latent_y = np.maximum(0.0, mu + rng.normal(0.0, 3.5, size=total_len))
            # Stockouts occur on ~18% of historical dates where demand is clipped by 45%
            stockout_flag = np.zeros(total_len, dtype=np.int64)
            hist_mask = rng.uniform(0.0, 1.0, size=eff_t) < 0.18
            stockout_flag[:eff_t] = hist_mask.astype(np.int64)
            y_all = latent_y.copy()
            y_all[:eff_t] = np.where(hist_mask, 0.52 * latent_y[:eff_t], latent_y[:eff_t])
            extra_cols = {
                "promo_flag": promo_flag,
                "stockout_flag": stockout_flag,
            }

        elif name == "dgp_08_hierarchical_nonneg":
            region_idx = i // 4
            store_idx = i % 4
            region_name = f"region_{region_idx + 1}"
            store_name = f"store_{region_idx + 1}_{store_idx + 1}"
            ts_id = f"{region_name}__{store_name}"
            base_level = float(rng.uniform(18.0, 55.0))
            region_wave = 8.0 * np.sin(2.0 * np.pi * t_idx / 7.0 + 0.5 * region_idx)
            mu = np.maximum(1.5, base_level + 0.06 * t_idx + region_wave)
            y_all = np.maximum(0.0, mu + rng.normal(0.0, 2.2, size=total_len))
            extra_cols = {
                "region": [region_name] * total_len,
                "store": [store_name] * total_len,
            }

        elif name == "dgp_09_cross_series_global":
            category = "cat_a" if i % 2 == 0 else "cat_b"
            store_tier = "tier_1" if i < eff_n // 2 else "tier_2"
            cat_mult = 1.25 if category == "cat_a" else 0.85
            tier_base = 120.0 if store_tier == "tier_1" else 75.0
            promo_depth = (
                (rng.uniform(0.0, 1.0, size=total_len) < 0.25)
                * rng.uniform(0.10, 0.40, size=total_len)
            ).round(3)
            price_index = np.clip(
                1.0 + np.cumsum(rng.normal(0.0, 0.012, size=total_len)), 0.80, 1.25
            ).round(3)
            shared_wave = 15.0 * np.sin(2.0 * np.pi * t_idx / 7.0)
            # Shared cross-series elasticity law
            mu = np.maximum(
                5.0,
                tier_base
                + cat_mult
                * (shared_wave + 95.0 * promo_depth - 65.0 * (price_index - 1.0) + 0.10 * t_idx),
            )
            y_all = np.maximum(0.0, mu + rng.normal(0.0, 4.0, size=total_len))
            extra_cols = {
                "promo_depth": promo_depth,
                "price_index": price_index,
                "category": [category] * total_len,
                "store_tier": [store_tier] * total_len,
            }

        elif name == "dgp_10_newsvendor_service":
            base_level = float(rng.uniform(60.0, 110.0))
            mu = np.maximum(5.0, base_level + 0.10 * t_idx + 11.0 * weekly)
            sigma = 0.12 * base_level
            y_all = np.maximum(0.0, mu + rng.normal(0.0, sigma, size=total_len))

        elif name == "dgp_11_cold_start_mixed":
            is_cold = i >= round(0.75 * eff_n)
            start_idx = max(0, eff_t - 21) if is_cold else 0
            base_level = float(rng.uniform(70.0, 130.0))
            mu = np.maximum(5.0, base_level + 0.12 * t_idx + 13.0 * weekly)
            y_all = np.maximum(0.0, mu + rng.normal(0.0, 3.0, size=total_len))

        elif name == "dgp_12_already_optimal_white_noise":
            base_level = float(rng.uniform(95.0, 115.0))
            # Pure stationary mean + exact 7-day cycle + irreducible white noise (no trend/covs)
            mu = base_level + 9.0 * np.sin(2.0 * np.pi * t_idx / 7.0 + phase)
            y_all = np.maximum(0.0, mu + rng.normal(0.0, 2.0, size=total_len))

        elif name == "dgp_13_all_decoy_univariate_wins":
            base_level = float(rng.uniform(90.0, 130.0))
            noise_a = rng.normal(0.0, 1.0, size=total_len).round(3)
            noise_b = rng.uniform(-1.0, 1.0, size=total_len).round(3)
            noise_c = rng.normal(0.0, 2.0, size=total_len).round(3)
            mu = np.maximum(5.0, base_level + 0.14 * t_idx + 15.0 * weekly)
            y_all = np.maximum(0.0, mu + rng.normal(0.0, 2.5, size=total_len))
            extra_cols = {
                "noise_a": noise_a,
                "noise_b": noise_b,
                "noise_c": noise_c,
            }

        elif name == "dgp_14_large_hierarchy_intermittent_leaves":
            region_idx = i // 4
            store_idx = i % 4
            region_name = f"region_{region_idx + 1}"
            store_name = f"store_{region_idx + 1}_{store_idx + 1}"
            ts_id = f"{region_name}__{store_name}"
            p_demand = float(rng.uniform(0.28, 0.45))
            mean_size = float(rng.uniform(5.0, 12.0))
            occ = rng.binomial(1, p_demand, size=total_len)
            sizes = rng.poisson(lam=mean_size, size=total_len) + 1
            mu = np.full(total_len, p_demand * (mean_size + 1.0), dtype=np.float64)
            y_all = (occ * sizes).astype(np.float64)
            extra_cols = {
                "region": [region_name] * total_len,
                "store": [store_name] * total_len,
            }

        elif name == "dgp_15_scale_crossover_panel":
            scale_mult = float(rng.uniform(0.75, 1.35))
            common_wave = 18.0 * np.sin(2.0 * np.pi * t_idx / 7.0) + 6.0 * np.cos(
                4.0 * np.pi * t_idx / 7.0
            )
            mu = np.maximum(5.0, scale_mult * (100.0 + 0.18 * t_idx + common_wave))
            y_all = np.maximum(0.0, mu + rng.normal(0.0, 2.8, size=total_len))

        elif name == "dgp_16_monthly_trading_days":
            # Monthly series where business days per month drive volume
            days_in_month = dates.days_in_month.to_numpy(dtype=np.float64)
            base_daily = float(rng.uniform(3.5, 6.0))
            yearly_wave = 0.45 * np.sin(2.0 * np.pi * t_idx / 12.0 + phase)
            mu = np.maximum(10.0, days_in_month * (base_daily + 0.03 * t_idx + yearly_wave))
            y_all = np.maximum(0.0, mu + rng.normal(0.0, 2.0, size=total_len))

        elif name == "dgp_17_missing_gaps_and_leading_zeros":
            base_level = float(rng.uniform(85.0, 130.0))
            mu = np.maximum(5.0, base_level + 0.15 * t_idx + 14.0 * weekly)
            y_all = np.maximum(0.0, mu + rng.normal(0.0, 2.5, size=total_len))
            if i < max(1, eff_n // 2):
                # Inject 24 pre-launch leading zeros at start of history
                lead_z = min(24, max(6, eff_t // 5))
                y_all[:lead_z] = 0.0

        elif name == "dgp_18_promo_lag_pullforward":
            base_level = float(rng.uniform(100.0, 140.0))
            promo_flag = np.zeros(total_len, dtype=np.float64)
            for t_p in range(5, total_len, 9):
                promo_flag[t_p] = 1.0
            promo_lag1 = np.concatenate([[0.0], promo_flag[:-1]])
            mu = np.maximum(
                5.0,
                base_level + 0.10 * t_idx + 12.0 * weekly + 85.0 * promo_flag - 58.0 * promo_lag1,
            )
            y_all = np.maximum(0.0, mu + rng.normal(0.0, 2.2, size=total_len))
            extra_cols = {"promo_flag": promo_flag}

        elif name == "dgp_19_hourly_diurnal_weekly_load":
            base_level = float(rng.uniform(220.0, 340.0))
            diurnal = 42.0 * np.sin(2.0 * np.pi * t_idx / 24.0 + phase) + 18.0 * np.cos(
                4.0 * np.pi * t_idx / 24.0 + phase
            )
            weekly_168 = 26.0 * np.sin(2.0 * np.pi * t_idx / 168.0) - 14.0 * np.cos(
                2.0 * np.pi * t_idx / 168.0
            )
            ambient_temp = np.round(
                22.0
                + 7.5 * np.sin(2.0 * np.pi * (t_idx - 6.0) / 24.0)
                + rng.normal(0.0, 0.9, size=total_len),
                2,
            )
            cooling_load = 4.2 * np.maximum(0.0, ambient_temp - 20.0)
            mu = np.maximum(20.0, base_level + 0.04 * t_idx + diurnal + weekly_168 + cooling_load)
            y_all = np.maximum(0.0, mu + rng.normal(0.0, 3.8, size=total_len))
            extra_cols = {"ambient_temp": ambient_temp}

        else:  # dgp_20_monthly_regime_drift_damped
            base_level = float(rng.uniform(140.0, 220.0))
            annual = 32.0 * np.sin(2.0 * np.pi * t_idx / 12.0 + phase) + 11.0 * np.cos(
                4.0 * np.pi * t_idx / 12.0 + phase
            )
            break_t = max(18, round(0.55 * eff_t))
            regime_shift = np.where(t_idx >= break_t, 48.0, 0.0)
            # Damped trend after cutoff so naive linear extrapolation overshoots long horizons
            damped_trend = np.where(
                t_idx < eff_t,
                1.15 * t_idx,
                1.15 * eff_t + 0.45 * (t_idx - eff_t),
            )
            mu = np.maximum(15.0, base_level + damped_trend + regime_shift + annual)
            y_all = np.maximum(0.0, mu + rng.normal(0.0, 3.2, size=total_len))

        hist_slice = slice(start_idx, eff_t)
        fut_slice = slice(eff_t, total_len)

        h_df = pd.DataFrame(
            {
                "ts_id": ts_id,
                "ds": dates[hist_slice],
                "y": np.round(y_all[hist_slice], 4),
            }
        )
        for col_name, col_vals in extra_cols.items():
            arr = np.asarray(col_vals)
            h_df[col_name] = arr[hist_slice]
        if (
            name == "dgp_17_missing_gaps_and_leading_zeros"
            and i < max(1, eff_n // 2)
            and len(h_df) > 12
        ):
            # Drop 2 relative interior timestamps to simulate missing date gaps safely for any
            # length
            gap_idx = sorted({max(2, int(0.25 * len(h_df))), max(4, int(0.50 * len(h_df)))})
            gap_idx = [idx for idx in gap_idx if idx < len(h_df) - 1]
            if gap_idx:
                h_df = h_df.drop(index=gap_idx).reset_index(drop=True)
        hist_rows.append(h_df)

        if extra_cols:
            f_df = pd.DataFrame(
                {
                    "ts_id": ts_id,
                    "ds": dates[fut_slice],
                }
            )
            for col_name, col_vals in extra_cols.items():
                arr = np.asarray(col_vals)
                if col_name == spec.censored_col:
                    # Future dates are uncensored
                    f_df[col_name] = np.zeros(eff_h, dtype=np.int64)
                else:
                    f_df[col_name] = arr[fut_slice]
            fut_rows.append(f_df)

        o_df = pd.DataFrame(
            {
                "ts_id": ts_id,
                "ds": dates[fut_slice],
                "horizon_step": np.arange(1, eff_h + 1, dtype=np.int64),
                "oracle_yhat": np.round(mu[fut_slice], 4),
                "y_realized": np.round(y_all[fut_slice], 4),
            }
        )
        oracle_rows.append(o_df)

    df = pd.concat(hist_rows, ignore_index=True)
    future_df = pd.concat(fut_rows, ignore_index=True) if fut_rows else pd.DataFrame()
    oracle_future_df = pd.concat(oracle_rows, ignore_index=True)
    return BenchmarkDataset(
        spec=spec,
        df=df,
        future_df=future_df,
        oracle_future_df=oracle_future_df,
    )
