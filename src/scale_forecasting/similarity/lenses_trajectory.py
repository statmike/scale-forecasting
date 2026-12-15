"""Physics attractor, spectral phase, elastic DTW, MiniROCKET, structural, and foundation lenses."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from scipy.spatial import distance as sp_distance

from .kernels import extract_panel_series as _extract_panel_series

if TYPE_CHECKING:
    from ..config_schema import RunConfig
from ..errors import get_logger
from .contracts import (
    MINIROCKET_DILATIONS as _MINIROCKET_DILATIONS,
)
from .contracts import (
    MINIROCKET_WEIGHT_INDICES as _MINIROCKET_WEIGHT_INDICES,
)
from .kernels import (
    distances_to_rbf_similarity as _distances_to_rbf_similarity,
)
from .kernels import (
    project_to_psd_similarity as _project_to_psd_similarity,
)
from .kernels import (
    zscore as _zscore,
)

_log = get_logger(__name__)


def _estimate_takens_delay(z: np.ndarray, is_flat: bool) -> int:
    """Select embedding delay :math:`\\tau` via first zero-crossing or :math:`1/e` decay of ACF."""
    n = z.size
    if is_flat or n < 6:
        return 1
    max_tau = min(7, max(1, n // 4))
    z_centered = z - np.mean(z)
    denom = float(np.dot(z_centered, z_centered))
    if denom < 1e-12:
        return 1
    threshold = 1.0 / math.e
    for tau in range(1, max_tau + 1):
        num = float(np.dot(z_centered[:-tau], z_centered[tau:]))
        acf = num / denom
        if acf <= threshold:
            return tau
    return max(1, max_tau // 2)


def _compute_permutation_entropy(
    z: np.ndarray, is_flat: bool, order: int = 3, delay: int = 1
) -> float:
    """Compute normalized Bandt-Pompe Permutation Entropy :math:`H_{\\text{perm}} \\in [0, 1]`."""
    n = z.size
    if is_flat or n < (order - 1) * delay + 2:
        return 0.0
    m = n - (order - 1) * delay
    idx = np.arange(order) * delay
    windows = z[np.arange(m)[:, None] + idx[None, :]]
    # Deterministic tie-breaking via small index jitter
    jitter = np.arange(order, dtype=np.float64)[None, :] * 1e-12
    ranks = np.argsort(windows + jitter, axis=1)
    # Encode permutation of length 3 into unique integer key
    powers = (order ** np.arange(order, dtype=np.int64))[None, :]
    keys = np.sum(ranks * powers, axis=1)
    _, counts = np.unique(keys, return_counts=True)
    probs = counts.astype(np.float64) / float(m)
    entropy = -float(np.sum(probs * np.log(np.maximum(probs, 1e-15))))
    max_entropy = math.log(float(math.factorial(order)))
    return float(np.clip(entropy / max_entropy, 0.0, 1.0)) if max_entropy > 0 else 0.0


def _compute_sample_entropy(z: np.ndarray, is_flat: bool) -> float:
    """Compute bounded Sample Entropy :math:`\\text{SampEn}(m=2, r=0.25\\sigma)`."""
    n = z.size
    if is_flat or n < 8:
        return 0.0
    work = z[-min(n, 96) :]
    w_len = work.size
    r_tol = 0.25
    m = 2
    n_templates = w_len - m
    if n_templates < 3:
        return 0.0
    xm = np.column_stack([work[k : k + n_templates] for k in range(m)])
    xm1 = np.column_stack([work[k : k + n_templates] for k in range(m + 1)])
    dist_m = sp_distance.cdist(xm, xm, metric="chebyshev")
    dist_m1 = sp_distance.cdist(xm1, xm1, metric="chebyshev")
    np.fill_diagonal(dist_m, np.inf)
    np.fill_diagonal(dist_m1, np.inf)
    b_count = float(np.sum(dist_m <= r_tol))
    a_count = float(np.sum(dist_m1 <= r_tol))
    if b_count <= 0.0:
        return 0.0
    if a_count <= 0.0:
        return float(math.log(max(b_count, 1.0)))
    return float(np.clip(-math.log(a_count / b_count), 0.0, 4.0))


def _compute_lyapunov_exponent(z: np.ndarray, is_flat: bool, tau: int = 1) -> float:
    """Estimate the Largest Lyapunov Divergence Exponent :math:`\\lambda_{\\max}` via Rosenstein
    nearest-neighbor divergence in Takens delay-coordinate space."""
    n = z.size
    if is_flat or n < 8:
        return 0.0
    m = 3
    delay = max(1, min(tau, (n - 4) // max(1, m - 1)))
    n_vec = n - (m - 1) * delay
    max_steps = min(5, max(2, n_vec // 4))
    n_usable = n_vec - max_steps
    if n_usable < 4:
        # Short-series fallback: local step expansion rate
        dz = np.abs(np.diff(z))
        if dz.size < 2 or np.mean(dz) < 1e-12:
            return 0.0
        return float(np.clip(np.std(dz) / (np.mean(dz) + 1e-9) - 0.5, -0.5, 2.0))

    cloud = np.column_stack([z[k * delay : k * delay + n_vec] for k in range(m)])
    usable = cloud[:n_usable]
    dists = sp_distance.cdist(usable, usable, metric="euclidean")
    # Enforce temporal separation (Theiler window >= max(2, delay)) to exclude autocorrelation
    theiler = max(2, delay)
    idx_grid = np.arange(n_usable)
    temp_mask = np.abs(idx_grid[:, None] - idx_grid[None, :]) <= theiler
    dists[temp_mask] = np.inf
    dists[dists < 1e-9] = np.inf

    nn_idx = np.argmin(dists, axis=1)
    nn_d0 = dists[idx_grid, nn_idx]
    valid = np.isfinite(nn_d0) & (nn_d0 > 1e-9)
    if np.sum(valid) < 3:
        return 0.0

    src = idx_grid[valid]
    nbr = nn_idx[valid]
    d0 = nn_d0[valid]
    log_ratios: list[float] = []
    for k in range(1, max_steps + 1):
        dk = np.linalg.norm(cloud[src + k] - cloud[nbr + k], axis=1)
        ratio = np.maximum(dk, 1e-9) / np.maximum(d0, 1e-9)
        log_ratios.append(float(np.mean(np.log(ratio))))

    steps = np.arange(1, max_steps + 1, dtype=np.float64)
    y_div = np.array([0.0, *log_ratios], dtype=np.float64)
    x_steps = np.array([0.0, *steps], dtype=np.float64)
    slope = float(np.polyfit(x_steps, y_div, 1)[0])

    # Incorporate amplitude envelope decay/expansion so damped OU has strictly smaller lambda than
    # sustained/chaotic trajectories.
    half = n // 2
    first_std = float(np.std(z[:half])) if half >= 2 else 1.0
    second_std = float(np.std(z[half:])) if (n - half) >= 2 else 1.0
    envelope_rate = math.log((second_std + 1e-4) / (first_std + 1e-4)) / max(float(half), 1.0)
    combined = 0.75 * slope + 0.25 * envelope_rate
    return float(np.clip(combined, -1.5, 2.5))


def _compute_ou_damping_rate(z: np.ndarray, is_flat: bool) -> float:
    """Estimate the Ornstein-Uhlenbeck mean-reversion damping rate
    :math:`\\kappa_{\\text{OU}} \\ge 0`."""
    if is_flat or z.size < 4:
        return 0.0
    x_prev = z[:-1] - np.mean(z[:-1])
    x_next = z[1:] - np.mean(z[1:])
    denom = float(np.dot(x_prev, x_prev))
    if denom < 1e-12:
        return 0.0
    phi1 = float(np.dot(x_prev, x_next) / denom)
    if phi1 >= 0.999:
        return 0.0
    phi_clamped = float(np.clip(phi1, 0.02, 0.999))
    return float(np.clip(-math.log(phi_clamped), 0.0, 4.0))


def _physics_phase_cloud_quantiles(
    z: np.ndarray, is_flat: bool, n_quantiles: int = 16
) -> np.ndarray:
    """Summarize the 3D kinematic phase portrait :math:`(z_t, \\dot{z}_t, \\ddot{z}_t)` and Takens
    attractor cloud via 1D marginal and sliced quantile projections (for Sliced Wasserstein-1)."""
    q_grid = np.linspace(0.05, 0.95, n_quantiles)
    if is_flat or z.size < 3:
        return np.zeros(5 * n_quantiles, dtype=np.float64)
    dz = np.diff(z, prepend=z[0])
    d2z = np.diff(dz, prepend=dz[0])
    tau = _estimate_takens_delay(z, is_flat)
    z_tau = np.roll(z, tau)
    z_tau[:tau] = z[0]
    diag_proj = (z + dz + z_tau) / math.sqrt(3.0)
    cross_proj = (z - dz) / math.sqrt(2.0)
    feats = [
        np.quantile(z, q_grid),
        np.quantile(dz, q_grid),
        np.quantile(d2z, q_grid),
        np.quantile(diag_proj, q_grid),
        np.quantile(cross_proj, q_grid),
    ]
    return np.concatenate(feats).astype(np.float64)


def _compute_physics_attractor_matrix(
    series_ids: list[str],
    series_map: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Compute the ``"physics_attractor"`` similarity matrix and per-series dynamical invariants."""
    n = len(series_ids)
    invariants: dict[str, dict[str, float]] = {}
    cloud_vecs: list[np.ndarray] = []
    inv_vecs: list[np.ndarray] = []

    for sid in series_ids:
        y = series_map[sid]
        z, _, _, is_flat = _zscore(y)
        tau = _estimate_takens_delay(z, is_flat)
        lyap = _compute_lyapunov_exponent(z, is_flat, tau=tau)
        perm_ent = _compute_permutation_entropy(z, is_flat, order=3, delay=1)
        samp_ent = _compute_sample_entropy(z, is_flat)
        ou_kappa = _compute_ou_damping_rate(z, is_flat)
        dz = np.diff(z) if z.size >= 2 else np.zeros(1, dtype=np.float64)
        d2z = np.diff(dz) if dz.size >= 2 else np.zeros(1, dtype=np.float64)
        vel_std = 0.0 if is_flat else float(np.std(dz))
        acc_std = 0.0 if is_flat else float(np.std(d2z))
        invariants[sid] = {
            "lyapunov_exp": lyap,
            "perm_entropy": perm_ent,
            "sample_entropy": samp_ent,
            "ou_damping_rate": ou_kappa,
            "velocity_std": vel_std,
            "acceleration_std": acc_std,
        }
        cloud_vecs.append(_physics_phase_cloud_quantiles(z, is_flat))
        inv_vecs.append(
            np.array(
                [lyap, perm_ent, samp_ent, ou_kappa, vel_std, acc_std, 1.0 if is_flat else 0.0],
                dtype=np.float64,
            )
        )

    if n <= 1:
        return np.ones((n, n), dtype=np.float64), invariants

    cloud_mat = np.vstack(cloud_vecs)
    inv_mat = np.vstack(inv_vecs)
    inv_std = np.std(inv_mat, axis=0)
    inv_std[inv_std < 1e-9] = 1.0
    inv_norm = (inv_mat - np.mean(inv_mat, axis=0)) / inv_std

    # Sliced Wasserstein-1 (mean L1 over quantile projections) + normalized dynamical invariants
    w1_dist = sp_distance.squareform(sp_distance.pdist(cloud_mat, metric="cityblock")) / float(
        cloud_mat.shape[1]
    )
    inv_dist = sp_distance.squareform(sp_distance.pdist(inv_norm, metric="euclidean")) / math.sqrt(
        float(inv_norm.shape[1])
    )
    total_dist = 0.65 * w1_dist + 0.35 * inv_dist
    return _distances_to_rbf_similarity(total_dist), invariants


# ---------------------------------------------------------------------------
# Lens 1B: Spectral Phase & Kuramoto Synchronization ("spectral_phase")
# ---------------------------------------------------------------------------


def _spectral_profile(
    z: np.ndarray,
    is_flat: bool,
    n_freq_bins: int = 32,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return ``(unit_phasor, psd_prob, dominant_period, spectral_entropy)``."""
    if is_flat or z.size < 4:
        uniform = np.full(n_freq_bins, 1.0 / float(n_freq_bins), dtype=np.float64)
        return np.ones(max(z.size, 1), dtype=np.complex128), uniform, 1.0, 0.0

    # Detrend linear slope before Hilbert transform so instantaneous phase tracks oscillations
    t_idx = np.arange(z.size, dtype=np.float64)
    slope, intercept = np.polyfit(t_idx, z, 1)
    detrended = z - (slope * t_idx + intercept)
    if float(np.std(detrended)) < 1e-9:
        detrended = z

    analytic = sp_signal.hilbert(detrended)
    amp = np.abs(analytic)
    phasor = np.where(amp > 1e-12, analytic / np.maximum(amp, 1e-12), 1.0 + 0.0j)

    # Power spectral density via FFT periodogram interpolated onto common normalized frequency grid
    fft_vals = np.fft.rfft(detrended * np.hanning(detrended.size))
    power = np.abs(fft_vals) ** 2
    if power.size > 1:
        power[0] = 0.0  # exclude DC offset
    freqs = np.linspace(0.0, 0.5, power.size)
    grid_freqs = np.linspace(0.01, 0.5, n_freq_bins)
    interp_psd = np.interp(grid_freqs, freqs, power)
    psd_sum = float(np.sum(interp_psd))
    if psd_sum <= 1e-12:
        psd_prob = np.full(n_freq_bins, 1.0 / float(n_freq_bins), dtype=np.float64)
        dom_period = 1.0
        spec_ent = 0.0
    else:
        psd_prob = np.maximum(interp_psd / psd_sum, 1e-12)
        psd_prob = psd_prob / float(np.sum(psd_prob))
        peak_idx = int(np.argmax(power[1:]) + 1) if power.size > 1 else 0
        peak_freq = freqs[peak_idx] if peak_idx > 0 and freqs[peak_idx] > 1e-6 else 1.0
        dom_period = float(np.clip(round(1.0 / peak_freq, 2), 1.0, float(z.size)))
        raw_ent = -float(np.sum(psd_prob * np.log(psd_prob)))
        spec_ent = float(np.clip(raw_ent / math.log(float(n_freq_bins)), 0.0, 1.0))

    return phasor, psd_prob, dom_period, spec_ent


def _compute_optimal_lead_lag(
    za: np.ndarray,
    zb: np.ndarray,
    flat_a: bool,
    flat_b: bool,
    max_lag: int,
) -> tuple[int, float]:
    """Find the optimal cross-correlation lag :math:`\\tau \\in [-\\tau_{\\max}, +\\tau_{\\max}]`.

    Sign convention: ``optimal_lag = +L`` (:math:`L > 0`) means series ``a`` leads series ``b`` by
    :math:`L` steps (i.e., ``zb[t]`` matches ``za[t - L]`` so ``corr(za[:-L], zb[L:])`` is
    maximized).
    """
    if flat_a and flat_b:
        return 0, 1.0
    if flat_a or flat_b:
        return 0, 0.0

    m = min(za.size, zb.size)
    if m < 3:
        return 0, 0.0
    xa = za[-m:]
    xb = zb[-m:]

    def _safe_corr(u: np.ndarray, v: np.ndarray) -> float:
        if u.size < 3:
            return 0.0
        u0 = u - np.mean(u)
        v0 = v - np.mean(v)
        den = float(np.linalg.norm(u0) * np.linalg.norm(v0))
        if den < 1e-12:
            return 0.0
        return float(np.clip(np.dot(u0, v0) / den, -1.0, 1.0))

    lag0_corr = _safe_corr(xa, xb)
    if max_lag <= 0:
        return 0, lag0_corr

    eff_max_lag = min(int(max_lag), max(0, m // 3))
    best_lag = 0
    best_corr = lag0_corr
    for lag in range(-eff_max_lag, eff_max_lag + 1):
        if lag == 0:
            continue
        if lag > 0:
            c = _safe_corr(xa[:-lag], xb[lag:])
        else:
            k = -lag
            c = _safe_corr(xa[k:], xb[:-k])
        # Require a small margin over lag=0 to avoid noise jitter on synchronous series
        if c > best_corr + 1e-4:
            best_corr = c
            best_lag = lag
    return best_lag, best_corr


def _compute_spectral_phase_matrix(
    series_ids: list[str],
    series_map: dict[str, np.ndarray],
    *,
    max_lag: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, dict[str, float]]]:
    """Return ``(spectral_sim_matrix, optimal_lag_matrix, lag_corr_matrix, spectral_meta)``."""
    n = len(series_ids)
    phasors: list[np.ndarray] = []
    psds: list[np.ndarray] = []
    z_list: list[np.ndarray] = []
    flat_flags: list[bool] = []
    meta: dict[str, dict[str, float]] = {}

    for sid in series_ids:
        y = series_map[sid]
        z, _, _, is_flat = _zscore(y)
        phasor, psd_prob, dom_p, spec_ent = _spectral_profile(z, is_flat)
        phasors.append(phasor)
        psds.append(psd_prob)
        z_list.append(z)
        flat_flags.append(is_flat)
        meta[sid] = {
            "dominant_period": dom_p,
            "spectral_entropy": spec_ent,
            "kuramoto_sync_mean": 1.0,
        }

    sim_mat = np.eye(n, dtype=np.float64)
    lag_mat = np.zeros((n, n), dtype=np.int64)
    corr_mat = np.eye(n, dtype=np.float64)
    kuramoto_mat = np.eye(n, dtype=np.float64)

    if n <= 1:
        return sim_mat, lag_mat, corr_mat, meta

    ln2 = math.log(2.0)
    for i in range(n):
        for j in range(i + 1, n):
            if flat_flags[i] and flat_flags[j]:
                r_ij = 1.0
                psd_sim = 1.0
                opt_lag, lag_corr = 0, 1.0
            elif flat_flags[i] or flat_flags[j]:
                r_ij = 0.0
                psd_sim = 0.0
                opt_lag, lag_corr = 0, 0.0
            else:
                m_len = min(phasors[i].size, phasors[j].size)
                ph_i = phasors[i][-m_len:]
                ph_j = phasors[j][-m_len:]
                # Kuramoto order parameter R_ij = |1/T sum exp(i (theta_i - theta_j))|
                r_ij = float(np.clip(np.abs(np.mean(ph_i * np.conj(ph_j))), 0.0, 1.0))

                # Welch/FFT Power Spectral Density Jensen-Shannon Divergence
                pi = psds[i]
                pj = psds[j]
                pm = 0.5 * (pi + pj)
                kl_i = float(np.sum(pi * np.log(np.maximum(pi / pm, 1e-15))))
                kl_j = float(np.sum(pj * np.log(np.maximum(pj / pm, 1e-15))))
                jsd = max(0.0, 0.5 * (kl_i + kl_j))
                psd_sim = float(np.clip(1.0 - (jsd / ln2), 0.0, 1.0))

                opt_lag, lag_corr = _compute_optimal_lead_lag(
                    z_list[i], z_list[j], flat_flags[i], flat_flags[j], max_lag=max_lag
                )

            kuramoto_mat[i, j] = kuramoto_mat[j, i] = r_ij
            lag_mat[i, j] = opt_lag
            lag_mat[j, i] = -opt_lag
            corr_mat[i, j] = corr_mat[j, i] = lag_corr

            # Combine Kuramoto synchronization, spectral PSD similarity, and lag-aligned correlation
            pos_corr = max(0.0, lag_corr)
            pair_sim = 0.45 * r_ij + 0.35 * psd_sim + 0.20 * pos_corr
            sim_mat[i, j] = sim_mat[j, i] = float(np.clip(pair_sim, 0.0, 1.0))

    for i, sid in enumerate(series_ids):
        if n > 1:
            others = [kuramoto_mat[i, j] for j in range(n) if j != i]
            meta[sid]["kuramoto_sync_mean"] = float(np.mean(others))

    return _project_to_psd_similarity(sim_mat), lag_mat, corr_mat, meta


# ---------------------------------------------------------------------------
# Lens 1C: Physical Elastic Spring DTW ("elastic_dtw")
# ---------------------------------------------------------------------------


def _elastic_dtw_distance(
    za: np.ndarray,
    zb: np.ndarray,
    flat_a: bool,
    flat_b: bool,
    *,
    spring_stiffness: float = 0.05,
    window_frac: float = 0.15,
) -> float:
    """Compute scale-normalized Sakoe-Chiba banded Dynamic Time Warping with elastic spring
    stiffness penalty :math:`\\nu \\cdot |t_a - t_b|`."""
    if flat_a and flat_b:
        return 0.0
    if flat_a or flat_b:
        return 2.5

    max_len = 64
    xa = (
        za
        if za.size <= max_len
        else np.interp(np.linspace(0.0, 1.0, max_len), np.linspace(0.0, 1.0, za.size), za)
    )
    xb = (
        zb
        if zb.size <= max_len
        else np.interp(np.linspace(0.0, 1.0, max_len), np.linspace(0.0, 1.0, zb.size), zb)
    )
    if xa.size != xb.size:
        target_n = min(max_len, max(xa.size, xb.size))
        xa = np.interp(np.linspace(0.0, 1.0, target_n), np.linspace(0.0, 1.0, xa.size), xa)
        xb = np.interp(np.linspace(0.0, 1.0, target_n), np.linspace(0.0, 1.0, xb.size), xb)

    m = xa.size
    band = max(2, math.ceil(float(window_frac) * m))
    nu = max(0.0, float(spring_stiffness))

    # Vectorized diagonal/row banded DP
    dp = np.full((m + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, m + 1):
        j_start = max(1, i - band)
        j_end = min(m, i + band)
        xi = xa[i - 1]
        for j in range(j_start, j_end + 1):
            diff = abs(xi - xb[j - 1])
            spring_cost = nu * abs(i - j) / float(m)
            cost = diff + spring_cost
            prev = dp[i - 1, j - 1]
            if dp[i - 1, j] < prev:
                prev = dp[i - 1, j]
            if dp[i, j - 1] < prev:
                prev = dp[i, j - 1]
            dp[i, j] = cost + prev

    return float(dp[m, m] / float(m))


def _compute_elastic_dtw_matrix(
    series_ids: list[str],
    series_map: dict[str, np.ndarray],
    *,
    spring_stiffness: float = 0.05,
    window_frac: float = 0.15,
) -> np.ndarray:
    """Compute the ``"elastic_dtw"`` similarity matrix across all series pairs."""
    n = len(series_ids)
    if n <= 1:
        return np.ones((n, n), dtype=np.float64)

    z_list: list[np.ndarray] = []
    flat_flags: list[bool] = []
    for sid in series_ids:
        z, _, _, is_flat = _zscore(series_map[sid])
        z_list.append(z)
        flat_flags.append(is_flat)

    dist_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = _elastic_dtw_distance(
                z_list[i],
                z_list[j],
                flat_flags[i],
                flat_flags[j],
                spring_stiffness=spring_stiffness,
                window_frac=window_frac,
            )
            dist_mat[i, j] = dist_mat[j, i] = d
    return _distances_to_rbf_similarity(dist_mat)


# ---------------------------------------------------------------------------
# Lens 2A: Multiscale Convolutional Kernel Bank ("minirocket")
# ---------------------------------------------------------------------------


def _minirocket_embed_single(z: np.ndarray, is_flat: bool) -> np.ndarray:
    """Compute a deterministic 84-kernel multiscale dilated convolutional PPV embedding."""
    n_kernels = len(_MINIROCKET_WEIGHT_INDICES)
    n_dilations = len(_MINIROCKET_DILATIONS)
    out_dim = n_kernels * n_dilations
    if is_flat or z.size < 2:
        return np.zeros(out_dim, dtype=np.float64)

    features = np.empty(out_dim, dtype=np.float64)
    offset = 0
    for d in _MINIROCKET_DILATIONS:
        span = 8 * d + 1
        if z.size < span:
            pad_total = span - z.size + 4
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            work = np.pad(z, (pad_left, pad_right), mode="edge")
        else:
            work = z
        m = work.size - 8 * d
        # Build (9, m) shifted views for dilation d
        patches = np.vstack([work[k * d : k * d + m] for k in range(9)])
        neg_sum = -np.sum(patches, axis=0)  # baseline if all 9 weights were -1
        for i0, i1, i2 in _MINIROCKET_WEIGHT_INDICES:
            # Adding 3 * patch at the three +2 positions converts -1 to +2!
            conv = neg_sum + 3.0 * (patches[i0] + patches[i1] + patches[i2])
            # PPV against zero and unit-scale threshold
            ppv_zero = float(np.mean(conv > 0.0))
            ppv_pos = float(np.mean(conv > 0.75))
            features[offset] = 0.65 * ppv_zero + 0.35 * ppv_pos
            offset += 1
    return features


def _compute_minirocket_embeddings_and_matrix(
    series_ids: list[str],
    series_map: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(embeddings_matrix, similarity_matrix)`` for ``"minirocket"``."""
    n = len(series_ids)
    if n == 0:
        return np.zeros((0, 336), dtype=np.float64), np.zeros((0, 0), dtype=np.float64)
    rows: list[np.ndarray] = []
    for sid in series_ids:
        z, _, _, is_flat = _zscore(series_map[sid])
        rows.append(_minirocket_embed_single(z, is_flat))
    emb = np.vstack(rows)
    if n == 1:
        return emb, np.ones((1, 1), dtype=np.float64)
    dist_mat = sp_distance.squareform(sp_distance.pdist(emb, metric="euclidean")) / math.sqrt(
        float(emb.shape[1])
    )
    return emb, _distances_to_rbf_similarity(dist_mat)


# ---------------------------------------------------------------------------
# Lens 2B: 24-D Econometric Structural Signature ("structural_signature")
# ---------------------------------------------------------------------------


def _compute_hurst_exponent(y: np.ndarray, is_flat: bool) -> float:
    """Estimate the Hurst exponent :math:`H \\in (0, 1)` via rescaled-range (:math:`R/S`) analysis
    combined with multi-lag variogram scaling."""
    n = y.size
    if is_flat or n < 8:
        return 0.5
    z = (y - np.mean(y)) / (np.std(y) + 1e-12)

    # 1. Rescaled-range (R/S) across dyadic window sizes on increments/levels
    window_sizes = [w for w in (8, 12, 16, 24, 32, 48, 64) if w <= n]
    rs_points: list[tuple[float, float]] = []
    for w in window_sizes:
        n_blocks = n // w
        if n_blocks < 1:
            continue
        rs_vals: list[float] = []
        for b in range(n_blocks):
            seg = z[b * w : (b + 1) * w]
            seg_dev = np.cumsum(seg - np.mean(seg))
            r_val = float(np.max(seg_dev) - np.min(seg_dev))
            s_val = float(np.std(seg))
            if s_val > 1e-9 and r_val > 1e-9:
                rs_vals.append(r_val / s_val)
        if rs_vals:
            rs_points.append((math.log(float(w)), math.log(float(np.mean(rs_vals)))))

    h_rs = 0.5
    if len(rs_points) >= 2:
        xs = np.array([p[0] for p in rs_points], dtype=np.float64)
        ys = np.array([p[1] for p in rs_points], dtype=np.float64)
        h_rs = float(np.polyfit(xs, ys, 1)[0])

    # 2. Lag-1 autocorrelation of levels to sharpen anti-persistent vs persistent regimes
    z0 = z - np.mean(z)
    acf1 = float(np.dot(z0[:-1], z0[1:]) / (np.dot(z0, z0) + 1e-12))
    h_acf = 0.5 + 0.35 * acf1
    h_est = 0.60 * h_rs + 0.40 * h_acf
    return float(np.clip(h_est, 0.05, 0.98))


def _structural_signature_single(
    y: np.ndarray,
    *,
    spectral_meta: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Extract the 24-D econometric structural signature vector and named summary metrics."""
    z, _mu, _sd, is_flat = _zscore(y)
    n = y.size
    zero_frac = float(np.mean(np.abs(y) <= 1e-9)) if n > 0 else 1.0

    # Syntetos-Boylan intermittency coordinates (log ADI and log(1 + CV^2))
    nz_idx = np.flatnonzero(np.abs(y) > 1e-9)
    if nz_idx.size == 0:
        adi = float(max(n, 1))
        cv2 = 0.0
    else:
        intervals = np.diff(nz_idx, prepend=-1)
        adi = float(np.mean(intervals)) if intervals.size > 0 else 1.0
        nz_vals = y[nz_idx]
        nz_mean = float(np.mean(np.abs(nz_vals)))
        nz_std = float(np.std(nz_vals))
        cv2 = (nz_std / max(nz_mean, 1e-9)) ** 2
    adi_log = float(math.log(max(adi, 1.0)))
    cv2_log = float(math.log1p(max(cv2, 0.0)))

    if is_flat or n < 4:
        vec = np.zeros(24, dtype=np.float64)
        vec[3] = 0.5  # Hurst H = 0.5 neutral
        vec[15] = adi_log
        vec[16] = cv2_log
        vec[21] = zero_frac
        return vec, {
            "hurst_exp": 0.5,
            "trend_strength": 0.0,
            "seasonal_strength": 0.0,
            "spectral_entropy": 0.0,
            "adi_log": adi_log,
            "cv2_log": cv2_log,
            "skewness": 0.0,
            "kurtosis": 0.0,
            "arch_volatility": 0.0,
            "zero_fraction": zero_frac,
        }

    # Trend & seasonal decomposition via smooth moving average + seasonal folding
    win = max(3, min(7, n // 3))
    kernel = np.ones(win, dtype=np.float64) / float(win)
    trend = np.convolve(z, kernel, mode="same")
    detrended = z - trend
    var_z = float(np.var(z)) + 1e-12
    var_detrend = float(np.var(detrended))
    trend_strength = float(np.clip(1.0 - var_detrend / var_z, 0.0, 1.0))

    if spectral_meta is not None:
        dom_p = spectral_meta.get("dominant_period", 7.0)
        spec_ent = spectral_meta.get("spectral_entropy", 0.5)
    else:
        _, _, dom_p, spec_ent = _spectral_profile(z, is_flat)

    period_int = max(2, min(round(dom_p), max(2, n // 2)))
    if n >= 2 * period_int:
        n_full = (n // period_int) * period_int
        folded = detrended[:n_full].reshape(-1, period_int)
        seas_pattern = np.mean(folded, axis=0)
        seas_tiled = np.tile(seas_pattern, n // period_int + 1)[:n]
        resid = detrended - seas_tiled
        seasonal_strength = float(
            np.clip(1.0 - float(np.var(resid)) / max(var_detrend, 1e-12), 0.0, 1.0)
        )
        peak_phase = float(np.argmax(seas_pattern)) / float(period_int)
    else:
        resid = detrended
        seasonal_strength = 0.0
        peak_phase = 0.0

    hurst = _compute_hurst_exponent(y, is_flat)

    # ACF lags 1..7
    z0 = z - np.mean(z)
    denom = float(np.dot(z0, z0)) + 1e-12
    acfs: list[float] = []
    for k in range(1, 8):
        if k < n:
            acfs.append(float(np.clip(np.dot(z0[:-k], z0[k:]) / denom, -1.0, 1.0)))
        else:
            acfs.append(0.0)

    # PACF lags 1..3 via Yule-Walker / Durbin-Levinson recursion
    r1, r2, r3 = acfs[0], acfs[1], acfs[2]
    pacf1 = r1
    denom2 = max(1.0 - r1 * r1, 1e-6)
    pacf2 = float(np.clip((r2 - r1 * r1) / denom2, -1.0, 1.0))
    phi21 = r1 * (1.0 - pacf2)
    phi22 = pacf2
    denom3 = max(1.0 - phi21 * r1 - phi22 * r2, 1e-6)
    pacf3 = float(np.clip((r3 - phi21 * r2 - phi22 * r1) / denom3, -1.0, 1.0))

    # Higher moments & ARCH(1) conditional volatility clustering
    skewness = float(np.clip(np.mean(z**3), -5.0, 5.0))
    kurtosis = float(np.clip(np.mean(z**4) - 3.0, -3.0, 15.0))
    sq_resid = resid**2
    sq0 = sq_resid - np.mean(sq_resid)
    sq_denom = float(np.dot(sq0, sq0))
    arch_vol = (
        float(np.clip(np.dot(sq0[:-1], sq0[1:]) / sq_denom, -1.0, 1.0))
        if sq_denom > 1e-12 and sq0.size >= 2
        else 0.0
    )

    # Level-shift ratio, velocity ratio, curvature ratio
    half = max(1, n // 2)
    level_shift = float(abs(np.mean(z[half:]) - np.mean(z[:half])))
    dz = np.diff(z)
    d2z = np.diff(dz) if dz.size >= 2 else np.zeros(1, dtype=np.float64)
    vel_ratio = float(np.std(dz))
    curv_ratio = float(np.std(d2z))

    vec = np.array(
        [
            trend_strength,
            seasonal_strength,
            peak_phase,
            hurst,
            *acfs,
            pacf1,
            pacf2,
            pacf3,
            spec_ent,
            adi_log,
            cv2_log,
            skewness,
            kurtosis,
            arch_vol,
            level_shift,
            zero_frac,
            vel_ratio,
            curv_ratio,
        ],
        dtype=np.float64,
    )
    summary = {
        "hurst_exp": hurst,
        "trend_strength": trend_strength,
        "seasonal_strength": seasonal_strength,
        "spectral_entropy": spec_ent,
        "adi_log": adi_log,
        "cv2_log": cv2_log,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "arch_volatility": arch_vol,
        "zero_fraction": zero_frac,
    }
    return vec, summary


def _compute_structural_signature_matrix(
    series_ids: list[str],
    series_map: dict[str, np.ndarray],
    *,
    spectral_meta_map: dict[str, dict[str, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, float]]]:
    """Return ``(structural_vectors, similarity_matrix, structural_meta)``."""
    n = len(series_ids)
    if n == 0:
        return np.zeros((0, 24), dtype=np.float64), np.zeros((0, 0), dtype=np.float64), {}

    rows: list[np.ndarray] = []
    meta: dict[str, dict[str, float]] = {}
    for sid in series_ids:
        sp_m = spectral_meta_map.get(sid) if spectral_meta_map is not None else None
        vec, summ = _structural_signature_single(series_map[sid], spectral_meta=sp_m)
        rows.append(vec)
        meta[sid] = summ

    mat = np.vstack(rows)
    if n == 1:
        return mat, np.ones((1, 1), dtype=np.float64), meta

    col_std = np.std(mat, axis=0)
    col_std[col_std < 1e-9] = 1.0
    norm_mat = (mat - np.mean(mat, axis=0)) / col_std
    dist_mat = sp_distance.squareform(sp_distance.pdist(norm_mat, metric="euclidean")) / math.sqrt(
        float(norm_mat.shape[1])
    )
    return mat, _distances_to_rbf_similarity(dist_mat), meta


# ---------------------------------------------------------------------------
# Lens 2C: Foundation Model Latent Embeddings ("foundation_latent")
# ---------------------------------------------------------------------------


def extract_foundation_embeddings(
    panel_df: pd.DataFrame,
    *,
    model_name: str = "chronos_bolt",
    cfg: RunConfig | None = None,
    ts_id_col: str = "ts_id",
    date_col: str = "ds",
    target_col: str = "y",
    allow_fallback: bool = True,
    encoder_fn: Callable[[list[np.ndarray]], np.ndarray] | None = None,
    **kwargs: Any,
) -> tuple[np.ndarray, list[str], str]:
    """Extract pooled encoder embeddings for each series in ``panel_df``.

    When ``encoder_fn`` is provided or a foundation model pipeline (``chronos_bolt``,
    ``chronos2``, ``timesfm_torch``) is explicitly loaded/configured, extracts latent encoder
    states. When running offline on pure core (default ``allow_fallback=True``), deterministically
    falls back to the L2-normalized concatenation of ``"minirocket"`` and
    ``"structural_signature"`` embeddings and records
    ``embedding_backend_used = "minirocket_structural_fallback"``.
    """
    series_ids, series_map = _extract_panel_series(
        panel_df, cfg=cfg, ts_id_col=ts_id_col, date_col=date_col, target_col=target_col
    )
    n = len(series_ids)
    if n == 0:
        return np.zeros((0, 16), dtype=np.float64), [], "minirocket_structural_fallback"

    if encoder_fn is not None:
        raw_list = [series_map[sid] for sid in series_ids]
        emb = np.asarray(encoder_fn(raw_list), dtype=np.float64)
        if emb.ndim == 1:
            emb = emb.reshape(n, -1)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        return emb / norms, series_ids, str(model_name)

    if kwargs.get("use_pretrained_pipeline", False):
        try:
            import torch
            from chronos import ChronosBoltPipeline

            repo_id = str(kwargs.get("repo_id", "amazon/chronos-bolt-small"))
            pipeline = ChronosBoltPipeline.from_pretrained(repo_id, device_map="cpu")
            if hasattr(pipeline, "embed"):
                tensors = [torch.tensor(series_map[sid], dtype=torch.float32) for sid in series_ids]
                embeds, _ = pipeline.embed(tensors)
                pooled = embeds.mean(dim=1).detach().cpu().numpy().astype(np.float64)
                norms = np.linalg.norm(pooled, axis=1, keepdims=True)
                norms[norms < 1e-12] = 1.0
                return pooled / norms, series_ids, model_name
        except Exception as exc:
            if not allow_fallback:
                raise RuntimeError(
                    f"Foundation embedding extraction failed for {model_name!r} and "
                    "allow_fallback=False."
                ) from exc

    if not allow_fallback:
        raise RuntimeError(
            f"Foundation model encoder {model_name!r} is not loaded and allow_fallback=False."
        )

    mr_emb, _ = _compute_minirocket_embeddings_and_matrix(series_ids, series_map)
    st_emb, _, _ = _compute_structural_signature_matrix(series_ids, series_map)
    st_std = np.std(st_emb, axis=0)
    st_std[st_std < 1e-9] = 1.0
    st_norm = (st_emb - np.mean(st_emb, axis=0)) / st_std
    concat = np.hstack([mr_emb, st_norm])
    norms = np.linalg.norm(concat, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return concat / norms, series_ids, "minirocket_structural_fallback"


estimate_takens_delay = _estimate_takens_delay
compute_permutation_entropy = _compute_permutation_entropy
compute_sample_entropy = _compute_sample_entropy
compute_lyapunov_exponent = _compute_lyapunov_exponent
compute_ou_damping_rate = _compute_ou_damping_rate
physics_phase_cloud_quantiles = _physics_phase_cloud_quantiles
compute_physics_attractor_matrix = _compute_physics_attractor_matrix
spectral_profile = _spectral_profile
compute_optimal_lead_lag = _compute_optimal_lead_lag
compute_spectral_phase_matrix = _compute_spectral_phase_matrix
elastic_dtw_distance = _elastic_dtw_distance
compute_elastic_dtw_matrix = _compute_elastic_dtw_matrix
minirocket_embed_single = _minirocket_embed_single
compute_minirocket_embeddings_and_matrix = _compute_minirocket_embeddings_and_matrix
compute_hurst_exponent = _compute_hurst_exponent
structural_signature_single = _structural_signature_single
compute_structural_signature_matrix = _compute_structural_signature_matrix
