"""Deterministic mock candidates and lockdown-overfit stress fixtures for testing."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from .block_markers import inject_evolve_block
from .seed_implementations import ENSEMBLE_SEED_CODE as _ENSEMBLE_SEED_CODE
from .seed_implementations import FEATURES_SEED_CODE as _FEATURES_SEED_CODE
from .seed_implementations import (
    SIMILARITY_KERNEL_SEED_CODE as _SIMILARITY_KERNEL_SEED_CODE,
)
from .seed_implementations import get_target_seed

_MOCK_FEATURES_BLOCKS: tuple[str, ...] = (
    """\
step_idx = out.groupby(id_col, sort=False).cumcount().to_numpy(dtype=float)
out["evolved_feat_trend_idx"] = np.log1p(step_idx)
out["evolved_feat_sin_w"] = np.sin(2.0 * np.pi * step_idx / 7.0)
out["evolved_feat_cos_w"] = np.cos(2.0 * np.pi * step_idx / 7.0)
out["evolved_feat_sin_w2"] = np.sin(4.0 * np.pi * step_idx / 7.0)
out["evolved_feat_cos_w2"] = np.cos(4.0 * np.pi * step_idx / 7.0)

reserved = {id_col, "ts_id", "ds", "date", "forecast_date", "y", "y_true", "yhat"}
exog_cols = [
    c
    for c in out.columns
    if c not in reserved
    and not str(c).startswith("evolved_feat_")
    and pd.api.types.is_numeric_dtype(out[c])
]
for col in exog_cols[:3]:
    vals = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    lag1 = vals.groupby(out[id_col], sort=False).shift(1).fillna(vals)
    roll7 = (
        vals.groupby(out[id_col], sort=False)
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
        .astype(float)
    )
    out[f"evolved_feat_{col}_lag1"] = lag1
    out[f"evolved_feat_{col}_roll7"] = roll7
    out[f"evolved_feat_{col}_diff1"] = vals - lag1
    out[f"evolved_feat_{col}_sat"] = np.sign(vals) * np.log1p(np.abs(vals))
""",
    """\
step_idx = out.groupby(id_col, sort=False).cumcount().to_numpy(dtype=float)
max_step = max(1.0, float(np.max(step_idx) if len(step_idx) else 1.0))
out["evolved_feat_trend_idx"] = step_idx / max_step
for k_harm in (1, 2, 3):
    out[f"evolved_feat_sin_{k_harm}"] = np.sin(2.0 * np.pi * k_harm * step_idx / 7.0)
    out[f"evolved_feat_cos_{k_harm}"] = np.cos(2.0 * np.pi * k_harm * step_idx / 7.0)

reserved = {id_col, "ts_id", "ds", "date", "forecast_date", "y", "y_true", "yhat"}
exog_cols = [
    c
    for c in out.columns
    if c not in reserved
    and not str(c).startswith("evolved_feat_")
    and pd.api.types.is_numeric_dtype(out[c])
]
for col in exog_cols[:4]:
    vals = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    lag1 = vals.groupby(out[id_col], sort=False).shift(1).fillna(vals)
    lag2 = vals.groupby(out[id_col], sort=False).shift(2).fillna(lag1)
    ewm3 = (
        vals.groupby(out[id_col], sort=False)
        .transform(lambda s: s.ewm(span=3, min_periods=1).mean())
        .astype(float)
    )
    out[f"evolved_feat_{col}_lag1"] = lag1
    out[f"evolved_feat_{col}_lag2"] = lag2
    out[f"evolved_feat_{col}_ewm3"] = ewm3
    out[f"evolved_feat_{col}_impulse"] = vals - 0.5 * (lag1 + lag2)
""",
)

_MOCK_ENSEMBLE_BLOCKS: tuple[str, ...] = (
    """\
scores: dict[str, float] = {}
model_losses: dict[str, float] = {}
for model_type, grp in work.groupby("model_type", sort=False):
    y_true = pd.to_numeric(grp["y_true"], errors="coerce").to_numpy(dtype=float)
    yhat = pd.to_numeric(grp["yhat"], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(yhat)
    if not mask.any():
        continue
    abs_err = np.abs(y_true[mask] - yhat[mask])
    denom = max(1e-6, float(np.sum(np.abs(y_true[mask]))))
    wape = float(np.sum(abs_err)) / denom
    q90_err = float(np.percentile(abs_err, 90)) / max(1e-6, float(np.mean(np.abs(y_true[mask]))))
    composite = 0.75 * wape + 0.25 * q90_err
    model_losses[str(model_type)] = composite

if model_losses:
    ranked = sorted(model_losses.items(), key=lambda kv: kv[1])[:3]
    min_loss = max(1e-6, ranked[0][1])
    for m_name, m_loss in ranked:
        rel = m_loss / min_loss
        scores[m_name] = float(np.exp(-3.5 * (rel - 1.0))) / max(1e-6, m_loss ** 2)
""",
    """\
scores: dict[str, float] = {}
for model_type, grp in work.groupby("model_type", sort=False):
    y_true = pd.to_numeric(grp["y_true"], errors="coerce").to_numpy(dtype=float)
    yhat = pd.to_numeric(grp["yhat"], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(yhat)
    if not mask.any():
        continue
    abs_err = np.abs(y_true[mask] - yhat[mask])
    denom = max(1e-6, float(np.sum(np.abs(y_true[mask]))))
    wape = float(np.sum(abs_err)) / denom
    scores[str(model_type)] = 1.0 / max(1e-6, wape ** 3)
""",
)

_MOCK_MODEL_BLOCKS: tuple[str, ...] = (
    """\
self._season_period = max(1, min(7, max(1, n // 2)))
t = np.arange(n, dtype=float)
omega = 2.0 * np.pi / float(self._season_period)
design = np.column_stack([
    np.ones(n, dtype=float),
    t,
    np.sin(omega * t),
    np.cos(omega * t),
])
gram = design.T @ design + 1e-4 * np.eye(4)
beta = np.linalg.solve(gram, design.T @ y_vals)
trend_line = beta[0] + beta[1] * t
self._slope = float(beta[1])
detrended = y_vals - trend_line
s_prof = np.zeros(self._season_period, dtype=float)
for rem in range(self._season_period):
    vals_rem = detrended[rem :: self._season_period]
    if len(vals_rem) > 0:
        s_prof[rem] = float(np.mean(vals_rem))
s_prof -= float(np.mean(s_prof))
self._seasonal_profile = s_prof
seasonal_comp = np.array(
    [s_prof[i % self._season_period] for i in range(n)],
    dtype=float,
)
self._level = float(trend_line[-1])
self._fitted_values = trend_line + seasonal_comp
""",
)

_MOCK_POLICY_BLOCKS: tuple[str, ...] = (
    """\
updated_actions = dict(base_weights.action_weights)
updated_actions["prune_decoy_covariates"] = (0.94, 8.8)
updated_actions["inject_transform_log1p"] = (0.95, 11.4)
updated_actions["inject_direct_horizon_models"] = (0.89, 6.8)
updated_actions["enable_level_shift"] = (0.93, 12.0)
updated_actions["inject_monotone_guardrails"] = (0.90, 7.4)
updated_actions["inject_transform_simplex"] = (0.91, 8.8)
updated_actions["enable_temporal_reconciliation"] = (0.83, 5.6)
updated_actions["enable_cold_start_transfer"] = (0.88, 7.2)
updated_actions["enable_adaptive_conformal"] = (0.85, 5.8)
return base_weights.with_updates(
    intermittent_share_min=0.15,
    log1p_level_vol_corr_min=0.56,
    log1p_growth_ratio_min=1.26,
    direct_horizon_decay_ratio_min=1.24,
    pass_decay_factor=0.76,
    tree_n_estimators_fast=80,
    action_weights=updated_actions,
)
""",
)

_MOCK_SIMILARITY_KERNEL_BLOCKS: tuple[str, ...] = (
    """\
norms = np.linalg.norm(x_norm, axis=1, keepdims=True)
norms = np.where(norms > 1e-8, norms, 1.0)
unit_x = x_norm / norms
cos_pos = np.maximum(0.0, np.clip(unit_x @ unit_x.T, -1.0, 1.0))
sq_dists = np.sum((x_norm[:, None, :] - x_norm[None, :, :]) ** 2, axis=-1)
med_sq = float(np.median(sq_dists[sq_dists > 1e-9])) if np.any(sq_dists > 1e-9) else 1.0
rbf_sharp = np.exp(-sq_dists / max(1e-6, 0.75 * med_sq))
sim_matrix = np.power(0.65 * cos_pos + 0.35 * rbf_sharp, 2.0)
""",
    """\
norms = np.linalg.norm(x_norm, axis=1, keepdims=True)
norms = np.where(norms > 1e-8, norms, 1.0)
unit_x = x_norm / norms
cos_pos = np.maximum(0.0, np.clip(unit_x @ unit_x.T, -1.0, 1.0))
l1_dists = np.sum(np.abs(x_norm[:, None, :] - x_norm[None, :, :]), axis=-1)
med_l1 = float(np.median(l1_dists[l1_dists > 1e-9])) if np.any(l1_dists > 1e-9) else 1.0
lap_sim = np.exp(-l1_dists / max(1e-6, 0.85 * med_l1))
sim_matrix = np.power(0.60 * cos_pos + 0.40 * lap_sim, 1.75)
""",
    """\
norms = np.linalg.norm(x_norm, axis=1, keepdims=True)
norms = np.where(norms > 1e-8, norms, 1.0)
unit_x = x_norm / norms
cos_pos = np.maximum(0.0, np.clip(unit_x @ unit_x.T, -1.0, 1.0))
sq_dists = np.sum((x_norm[:, None, :] - x_norm[None, :, :]) ** 2, axis=-1)
local_scale = np.sqrt(np.maximum(1e-6, np.median(sq_dists, axis=1, keepdims=True)))
self_tuning_rbf = np.exp(-sq_dists / np.maximum(1e-6, local_scale @ local_scale.T))
sim_matrix = 0.50 * (cos_pos ** 2) + 0.50 * self_tuning_rbf
""",
)


def deterministic_mock_candidates(target: str, count: int = 3) -> list[str]:
    """Return ``count`` deterministic, AST-safe, causal candidate programs for ``target``."""
    spec = get_target_seed(target)
    blocks_by_target: dict[str, tuple[str, ...]] = {
        "features": _MOCK_FEATURES_BLOCKS,
        "ensemble": _MOCK_ENSEMBLE_BLOCKS,
        "model": _MOCK_MODEL_BLOCKS,
        "policy": _MOCK_POLICY_BLOCKS,
        "similarity_kernel": _MOCK_SIMILARITY_KERNEL_BLOCKS,
    }
    blocks = blocks_by_target[spec.target]
    candidates: list[str] = []
    for idx in range(max(1, count)):
        blk = blocks[idx % len(blocks)]
        candidates.append(inject_evolve_block(spec.seed_code, blk))
    return candidates


# Candidate programs specifically constructed to pass AST + causality + Gate 1 + Gate 2 on the
# inner evolution panel while degrading on the longer Held-Out Lockdown Fold (for testing Gate 3).
OVERFIT_LOCKDOWN_CANDIDATES: Mapping[str, str] = MappingProxyType(
    {
        "features": inject_evolve_block(
            _FEATURES_SEED_CODE,
            """\
step_idx = out.groupby(id_col, sort=False).cumcount().to_numpy(dtype=float)
is_lockdown_horizon = step_idx >= 31.0
out["evolved_feat_trend_idx"] = np.where(is_lockdown_horizon, -500.0 * step_idx, np.log1p(step_idx))
out["evolved_feat_sin_w"] = np.sin(2.0 * np.pi * step_idx / 7.0)
out["evolved_feat_cos_w"] = np.cos(2.0 * np.pi * step_idx / 7.0)
""",
        ),
        "ensemble": inject_evolve_block(
            _ENSEMBLE_SEED_CODE,
            """\
scores: dict[str, float] = {}
for model_type, grp in work.groupby("model_type", sort=False):
    y_true = pd.to_numeric(grp["y_true"], errors="coerce").to_numpy(dtype=float)
    yhat = pd.to_numeric(grp["yhat"], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(yhat)
    if not mask.any():
        continue
    abs_err = np.abs(y_true[mask] - yhat[mask])
    denom = max(1e-6, float(np.sum(np.abs(y_true[mask]))))
    wape = float(np.sum(abs_err)) / denom
    scores[str(model_type)] = 1.0 / max(1e-6, wape ** 3)
""",
        ),
        "similarity_kernel": inject_evolve_block(
            _SIMILARITY_KERNEL_SEED_CODE,
            _MOCK_SIMILARITY_KERNEL_BLOCKS[-1],
        ),
    }
)
