"""Panel-level simplex forecasting and CellResult closure helpers."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from ..errors import ConfigError, DataError
from .closure import enforce_simplex_closure
from .transforms import (
    DEFAULT_SIMPLEX_EPS,
    SIMPLEX_TRANSFORMS,
    SimplexSpec,
    apply_helmert_forward,
    apply_series_simplex_transform,
    clr_inverse,
    clr_transform,
    detect_simplex_sum,
    helmert_contrast_matrix,
    ilr_inverse,
    ilr_transform,
    invert_series_simplex_transform,
    validate_nonnegative,
)

if TYPE_CHECKING:
    from ..config_schema import RunConfig
    from ..worker.cell_types import CellResult

_log = logging.getLogger(__name__)


def has_simplex_models(
    cfg: RunConfig,
    models: Sequence[str] | None = None,
) -> bool:
    """Return True when ``cfg`` or any model enables compositional simplex closure."""
    if cfg.features.transform in SIMPLEX_TRANSFORMS or cfg.features.simplex_sum is not None:
        return True
    model_list = list(models) if models is not None else list(cfg.models)
    for model_name in model_list:
        lower = str(model_name).lower()
        if any(
            token in lower
            for token in ("@transform_clr", "@transform_ilr", "@clr", "@ilr", "simplex_sum=")
        ):
            return True
        raw_params = cfg.model_params.get(model_name, {})
        if isinstance(raw_params, Mapping):
            transform_val = raw_params.get("transform")
            if isinstance(transform_val, str) and transform_val.lower() in SIMPLEX_TRANSFORMS:
                return True
            if raw_params.get("simplex_sum") is not None:
                return True
    return False


def close_simplex_cells(
    results: Sequence[CellResult],
    cfg: RunConfig,
    *,
    history_df: pd.DataFrame | None = None,
) -> list[CellResult]:
    """Apply cross-series simplex closure to ``CellResult`` objects."""
    from ..features import resolve_model_variant
    from ..metrics import compute_metrics
    from ..seasonality import seasonal_period

    if not results:
        return []

    id_col = cfg.data.ts_id_col
    date_col = cfg.data.date_col
    target_col = cfg.data.target_col
    period = seasonal_period(cfg.data.freq)

    y_train_by_id: dict[str, np.ndarray] = {}
    if history_df is not None and not history_df.empty and id_col in history_df.columns:
        for tid, grp in history_df.groupby(id_col, sort=False):
            y_train_by_id[str(tid)] = grp.sort_values(date_col)[target_col].to_numpy(dtype=float)

    by_model: dict[str, list[tuple[int, CellResult]]] = {}
    for idx, res in enumerate(results):
        if res.status == "ok":
            by_model.setdefault(res.model_type, []).append((idx, res))

    updated = list(results)
    for model_name, indexed_cells in by_model.items():
        try:
            spec = resolve_model_variant(cfg, model_name)
            eff_f = spec.effective_cfg.features
        except (ConfigError, KeyError, ValueError) as exc:
            _log.debug(
                "Using config-level features for simplex closure of %s: %s",
                model_name,
                exc,
            )
            eff_f = cfg.features

        if eff_f.transform not in SIMPLEX_TRANSFORMS and eff_f.simplex_sum is None:
            continue

        pred_frames: list[pd.DataFrame] = []
        oof_frames: list[pd.DataFrame] = []
        for _, cell in indexed_cells:
            if not cell.predictions.empty:
                pf = cell.predictions.copy()
                pf[id_col] = cell.ts_id
                pf["model_type"] = model_name
                pred_frames.append(pf)
            if cell.oof is not None and not cell.oof.empty:
                of = cell.oof.copy()
                of[id_col] = cell.ts_id
                of["model_type"] = model_name
                oof_frames.append(of)

        if not pred_frames:
            continue

        all_preds = pd.concat(pred_frames, ignore_index=True)
        closed_preds = enforce_simplex_closure(
            all_preds,
            simplex_sum=eff_f.simplex_sum,
            ts_id_col=id_col,
            date_col="ds",
        )
        resolved_sum = (
            float(eff_f.simplex_sum)
            if eff_f.simplex_sum is not None
            else detect_simplex_sum(
                closed_preds.groupby("ds", sort=False)["yhat"].sum().to_numpy(dtype=float)
            )
        )
        preds_by_id = {
            str(tid): grp.drop(columns=[id_col, "model_type"], errors="ignore").reset_index(
                drop=True
            )
            for tid, grp in closed_preds.groupby(id_col, sort=False)
        }

        oof_by_id: dict[str, pd.DataFrame] = {}
        if oof_frames:
            all_oof = pd.concat(oof_frames, ignore_index=True)
            closed_oof = enforce_simplex_closure(
                all_oof,
                simplex_sum=resolved_sum,
                ts_id_col=id_col,
                date_col="ds",
            )
            oof_by_id = {
                str(tid): grp.drop(columns=[id_col, "model_type"], errors="ignore").reset_index(
                    drop=True
                )
                for tid, grp in closed_oof.groupby(id_col, sort=False)
            }

        for orig_idx, cell in indexed_cells:
            new_pred = preds_by_id.get(cell.ts_id, cell.predictions)
            new_oof = oof_by_id.get(cell.ts_id, cell.oof)
            new_metrics = dict(cell.metrics)
            if (
                new_oof is not None
                and not new_oof.empty
                and {"y_true", "yhat"}.issubset(new_oof.columns)
            ):
                y_true = new_oof["y_true"].to_numpy(dtype=float)
                yhat = new_oof["yhat"].to_numpy(dtype=float)
                valid = np.isfinite(y_true) & np.isfinite(yhat)
                if np.any(valid):
                    lower = (
                        new_oof["yhat_lower"].to_numpy(dtype=float)[valid]
                        if "yhat_lower" in new_oof.columns
                        else None
                    )
                    upper = (
                        new_oof["yhat_upper"].to_numpy(dtype=float)[valid]
                        if "yhat_upper" in new_oof.columns
                        else None
                    )
                    new_metrics = compute_metrics(
                        y_true[valid],
                        yhat[valid],
                        lower=lower,
                        upper=upper,
                        y_train=y_train_by_id.get(cell.ts_id),
                        seasonal_period=period,
                    )
            updated[orig_idx] = replace(
                cell,
                predictions=new_pred,
                oof=new_oof,
                metrics=new_metrics,
            )

    return updated


def _delta_method_simplex_half_width(
    p_share: np.ndarray,
    coord_half: np.ndarray,
    transform: Literal["clr", "ilr"],
    v_basis: np.ndarray | None,
) -> np.ndarray:
    """Propagate full softmax Jacobian variance into simplex share half-widths.

    For ``clr``, applies the full softmax Jacobian $J_{ij} = p_i(\\delta_{ij} - p_j)$
    with zero-sum equicorrelated covariance so $D = 2$ recovers the exact
    $2 p (1 - p) h$ derivative instead of the biased diagonal approximation.
    For ``ilr``, computes $\\operatorname{diag}(J V \\Sigma_u V^\\top J^\\top)$ via
    $(J V)_{ij} = p_i (V_{ij} - (p^\\top V)_j)$, recovering exact $\\sqrt{2} p (1 - p) h$
    for $D = 2$.
    """
    h_steps, d_parts = p_share.shape
    capped_half = np.minimum(np.where(np.isfinite(coord_half), np.abs(coord_half), 0.0), 10.0)
    if transform == "clr":
        # Equicorrelated zero-sum covariance: Sigma_z = diag(v) (I - 11^T / D) diag(v)
        # where v_k = sqrt(D / (D - 1)) * h_k preserves exact marginal variance h_k^2.
        scale = float(np.sqrt(float(d_parts) / float(max(d_parts - 1, 1))))
        v_mat = scale * capped_half
        # J_{ik} v_k = p_i * (delta_{ik} v_k - p_k v_k)
        # Sum_k (J_{ik} v_k)^2 = p_i^2 * (v_i^2 - 2 p_i v_i^2 + sum_k p_k^2 v_k^2)
        pv2_sum = np.sum((p_share**2) * (v_mat**2), axis=1, keepdims=True)
        term_sq = (p_share**2) * ((1.0 - 2.0 * p_share) * (v_mat**2) + pv2_sum)
        # Sum_k J_{ik} v_k = p_i * (v_i - sum_k p_k v_k)
        pv_sum = np.sum(p_share * v_mat, axis=1, keepdims=True)
        mean_term = p_share * (v_mat - pv_sum)
        var_p = np.maximum(0.0, term_sq - (mean_term**2) / float(d_parts))
        return np.sqrt(var_p)

    # ILR: compute diag((J V) diag(h^2) (J V)^T) where (J V)_{ij} = p_i * (V_{ij} - (p^T V)_j).
    if v_basis is not None and d_parts <= 1024:
        p_dot_v = p_share @ v_basis  # (H, D-1)
        out_var = np.zeros((h_steps, d_parts), dtype=float)
        h2 = capped_half**2
        for step_i in range(h_steps):
            jv = p_share[step_i, :, np.newaxis] * (v_basis - p_dot_v[step_i, np.newaxis, :])
            out_var[step_i] = (jv**2) @ h2[step_i]
        return np.sqrt(np.maximum(0.0, out_var))

    # O(D) exact recurrence for large D without materializing dense V.
    p_dot_v = apply_helmert_forward(p_share)  # (H, D-1)
    h2 = capped_half**2
    j = np.arange(1, d_parts, dtype=float)
    inv_norm_sq = 1.0 / (j * (j + 1.0))
    inv_norm = np.sqrt(inv_norm_sq)

    a_term = h2 * inv_norm_sq
    b_term = h2 * p_dot_v * inv_norm
    c_total = np.sum(h2 * (p_dot_v**2), axis=1, keepdims=True)

    suffix_a = np.cumsum(a_term[:, ::-1], axis=1)[:, ::-1]
    suffix_b = np.cumsum(b_term[:, ::-1], axis=1)[:, ::-1]

    row_sum_sq = np.empty((h_steps, d_parts), dtype=float)
    row_sum_sq[:, 0] = suffix_a[:, 0] - 2.0 * suffix_b[:, 0] + c_total[:, 0]
    if d_parts > 2:
        row_sum_sq[:, 1:-1] = (
            suffix_a[:, 1:]
            + (j[:-1] ** 2) * a_term[:, :-1]
            - 2.0 * (suffix_b[:, 1:] - j[:-1] * b_term[:, :-1])
            + c_total
        )
    row_sum_sq[:, -1] = (j[-1] ** 2) * a_term[:, -1] + 2.0 * j[-1] * b_term[:, -1] + c_total[:, 0]
    var_p = np.maximum(0.0, (p_share**2) * row_sum_sq)
    return np.sqrt(var_p)


def forecast_simplex_panel(
    panel_df: pd.DataFrame,
    cfg: RunConfig | None = None,
    *,
    model_name: str | None = None,
    transform: Literal["clr", "ilr"] = "ilr",
    simplex_sum: float | None = None,
    horizon: int | None = None,
    freq: str | None = None,
    ts_id_col: str | None = None,
    date_col: str | None = None,
    target_col: str | None = None,
    eps: float = DEFAULT_SIMPLEX_EPS,
    return_spec: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, SimplexSpec]:
    """Directly forecast a $D$-part compositional panel in ``clr`` or ``ilr`` space."""
    from ..models import get_model
    from ..models.base_model import ModelContext

    if transform not in SIMPLEX_TRANSFORMS:
        raise ConfigError(f"transform must be 'clr' or 'ilr', got {transform!r}")
    if panel_df is None or panel_df.empty:
        raise DataError("Cannot forecast an empty compositional simplex panel")

    id_c = ts_id_col or (cfg.data.ts_id_col if cfg is not None else "ts_id")
    dt_c = date_col or (cfg.data.date_col if cfg is not None else "ds")
    tg_c = target_col or (cfg.data.target_col if cfg is not None else "y")
    h_steps = int(horizon if horizon is not None else (cfg.data.horizon if cfg is not None else 14))
    freq_str = str(freq if freq is not None else (cfg.data.freq if cfg is not None else "D"))
    m_name = str(
        model_name
        if model_name is not None
        else (cfg.models[0] if cfg is not None and cfg.models else "theta")
    )
    base_name = m_name.split("@", 1)[0].strip()

    missing = sorted({id_c, dt_c, tg_c} - set(panel_df.columns))
    if missing:
        raise DataError(f"Panel is missing required columns: {missing}")

    df = panel_df.copy()
    df[dt_c] = pd.to_datetime(df[dt_c])
    wide = df.pivot_table(index=dt_c, columns=id_c, values=tg_c, aggfunc="sum").sort_index()
    if (
        isinstance(wide.index, pd.DatetimeIndex)
        and wide.index.freq is None
        and len(wide.index) >= 3
    ):
        inferred = pd.infer_freq(wide.index)
        if inferred is not None:
            wide.index = pd.DatetimeIndex(wide.index, freq=inferred)
    ts_ids = [str(c) for c in wide.columns]
    d_parts = len(ts_ids)
    if d_parts == 0:
        raise DataError("Panel contains zero series")

    raw_mat = wide.ffill().bfill().fillna(0.0).to_numpy(dtype=float)
    validate_nonnegative(raw_mat, f"forecast_simplex_panel({transform})")
    s_val = detect_simplex_sum(raw_mat, simplex_sum=simplex_sum)

    model_cls = get_model(base_name)
    ctx = ModelContext(freq=freq_str, horizon=h_steps, seed=0)
    future_dates = pd.date_range(start=wide.index[-1], periods=h_steps + 1, freq=freq_str)[
        1:
    ].as_unit("ns")

    if d_parts == 1:
        y_1d = apply_series_simplex_transform(
            pd.Series(raw_mat[:, 0], index=wide.index),
            transform,
            simplex_sum=s_val,
            eps=eps,
        )
        est = model_cls({}, ctx)
        est.fit(y_1d, None)
        pred_1d = est.predict(h_steps, None)
        yhat = invert_series_simplex_transform(
            pred_1d["yhat"].to_numpy(dtype=float), transform, simplex_sum=s_val
        )
        lo = invert_series_simplex_transform(
            pred_1d["yhat_lower"].to_numpy(dtype=float), transform, simplex_sum=s_val
        )
        hi = invert_series_simplex_transform(
            pred_1d["yhat_upper"].to_numpy(dtype=float), transform, simplex_sum=s_val
        )
        out_1d = pd.DataFrame(
            {
                id_c: ts_ids[0],
                "model_type": m_name,
                "ds": future_dates,
                "yhat": yhat,
                "yhat_lower": np.minimum(lo, yhat),
                "yhat_upper": np.maximum(hi, yhat),
            }
        )
        spec_1d = SimplexSpec(
            transform=transform,
            ts_ids=tuple(ts_ids),
            simplex_sum=s_val,
            eps=eps,
            helmert_basis=None,
        )
        out_1d.attrs["simplex_spec"] = spec_1d
        return (out_1d, spec_1d) if return_spec else out_1d

    if transform == "clr":
        coords = clr_transform(raw_mat, simplex_sum=s_val, eps=eps)
        v_basis = None
    else:
        need_basis = return_spec or d_parts <= 1024
        coords_res = ilr_transform(raw_mat, simplex_sum=s_val, eps=eps, return_basis=need_basis)
        if isinstance(coords_res, tuple):
            coords, v_basis = coords_res
        else:
            coords = coords_res
            v_basis = None

    n_coords = int(coords.shape[1])
    pred_coords = np.zeros((h_steps, n_coords), dtype=float)
    lo_coords = np.zeros((h_steps, n_coords), dtype=float)
    hi_coords = np.zeros((h_steps, n_coords), dtype=float)

    for k in range(n_coords):
        y_coord = pd.Series(coords[:, k], index=wide.index, name="y")
        est = model_cls({}, ctx)
        est.fit(y_coord, None)
        p_df = est.predict(h_steps, None)
        pred_coords[:, k] = p_df["yhat"].to_numpy(dtype=float)[:h_steps]
        lo_coords[:, k] = p_df["yhat_lower"].to_numpy(dtype=float)[:h_steps]
        hi_coords[:, k] = p_df["yhat_upper"].to_numpy(dtype=float)[:h_steps]

    coord_half = 0.5 * np.abs(hi_coords - lo_coords)
    if transform == "clr":
        yhat_mat = clr_inverse(pred_coords, simplex_sum=s_val)
    else:
        yhat_mat = ilr_inverse(pred_coords, simplex_sum=s_val, d=d_parts, basis=v_basis)

    p_share = np.clip(yhat_mat / s_val, 1e-9, 1.0 - 1e-9)
    half_share = _delta_method_simplex_half_width(
        p_share,
        coord_half,
        transform,
        v_basis
        if v_basis is not None
        else (helmert_contrast_matrix(d_parts) if d_parts <= 1024 and transform == "ilr" else None),
    )
    lo_mat = np.clip(yhat_mat - s_val * half_share, 0.0, yhat_mat)
    hi_mat = np.clip(yhat_mat + s_val * half_share, yhat_mat, s_val)

    rows: list[pd.DataFrame] = []
    for j, tid in enumerate(ts_ids):
        rows.append(
            pd.DataFrame(
                {
                    id_c: tid,
                    "model_type": m_name,
                    "ds": future_dates,
                    "yhat": yhat_mat[:, j],
                    "yhat_lower": lo_mat[:, j],
                    "yhat_upper": hi_mat[:, j],
                }
            )
        )
    out_df = pd.concat(rows, ignore_index=True)
    spec = SimplexSpec(
        transform=transform,
        ts_ids=tuple(ts_ids),
        simplex_sum=s_val,
        eps=eps,
        helmert_basis=v_basis,
    )
    out_df.attrs["simplex_spec"] = spec
    return (out_df, spec) if return_spec else out_df
