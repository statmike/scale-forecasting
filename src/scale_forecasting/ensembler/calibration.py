"""Ensemble OOF empirical bounds and post-blend prediction calibration & rounding."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..calibration import (
    apply_output_constraints,
    apply_quantile_and_cost_rules,
    calibrate_from_arrays,
    calibrate_from_oof,
    empirical_quantile,
    has_output_constraints,
    rearrange_monotone_quantiles,
)

if TYPE_CHECKING:
    from ..config import RunConfig


def ensemble_oof_bounds(
    ens_oof_group: pd.DataFrame,
    fold_id: object,
    cfg: RunConfig,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Empirical 80% prediction intervals for one fold of an ensemble's OOF rows (pure).

    Uses leave-one-fold-out OOF residuals (``y_true - yhat`` from all other folds in
    ``ens_oof_group``, falling back to all folds when only a single fold exists) so every
    ``ensemble_*`` pseudo-model earns non-NaN interval metrics (``coverage_80``, ``pinball_loss``,
    ``winkler_score``, ``interval_width``, ``wis``) on the same footing as base models. Applies
    `calibration.apply_output_constraints` when configured.
    """

    fg = ens_oof_group[ens_oof_group["fold_id"] == fold_id].sort_values("forecast_date")
    if fg.empty:
        return None, None
    other = ens_oof_group[ens_oof_group["fold_id"] != fold_id]
    ref = other if not other.empty else ens_oof_group
    residuals = (ref["y_true"] - ref["yhat"]).dropna().to_numpy(dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    if len(residuals) == 0:
        return None, None
    if len(residuals) == 1:
        half = max(abs(float(residuals[0])), 1e-6)
        q10, q90 = -half, half
    else:
        ordered = np.sort(residuals)
        q10 = empirical_quantile(ordered, 0.10)
        q90 = empirical_quantile(ordered, 0.90)
        if q10 == q90:
            half = max(abs(float(q10)) * 0.1, 1e-6)
            q10, q90 = float(q10) - half, float(q90) + half

    yhat = fg["yhat"].to_numpy(dtype=float)
    frame = pd.DataFrame(
        {
            "yhat": yhat,
            "yhat_lower": yhat + float(q10),
            "yhat_upper": yhat + float(q90),
        }
    )
    if has_output_constraints(cfg.output):
        frame = apply_output_constraints(frame, cfg.output)
    return frame["yhat_lower"].to_numpy(dtype=float), frame["yhat_upper"].to_numpy(dtype=float)


def ensemble_oof_bounds_from_arrays(
    cell_yhat: np.ndarray,
    cell_resid: np.ndarray,
    fold_mask: np.ndarray,
    cfg: RunConfig,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Fast numpy-array equivalent of `ensemble_oof_bounds` for one fold of a cell."""
    if not fold_mask.any():
        return None, None
    other_mask = ~fold_mask
    ref_resid = cell_resid[other_mask] if other_mask.any() else cell_resid
    residuals = ref_resid[np.isfinite(ref_resid)]
    if len(residuals) == 0:
        return None, None
    if len(residuals) == 1:
        half = max(abs(float(residuals[0])), 1e-6)
        q10, q90 = -half, half
    else:
        ordered = np.sort(residuals)
        q10 = empirical_quantile(ordered, 0.10)
        q90 = empirical_quantile(ordered, 0.90)
        if q10 == q90:
            half = max(abs(float(q10)) * 0.1, 1e-6)
            q10, q90 = float(q10) - half, float(q90) + half

    yhat = cell_yhat[fold_mask]
    lo = yhat + float(q10)
    hi = yhat + float(q90)
    if has_output_constraints(cfg.output):
        frame = apply_output_constraints(
            pd.DataFrame({"yhat": yhat, "yhat_lower": lo, "yhat_upper": hi}),
            cfg.output,
        )
        return frame["yhat_lower"].to_numpy(dtype=float), frame["yhat_upper"].to_numpy(dtype=float)
    return lo, hi


_ensemble_oof_bounds_from_arrays = ensemble_oof_bounds_from_arrays


def calibrate_ensemble_predictions(
    pred_rows: list[dict[str, Any]],
    ens_oof: pd.DataFrame,
    cfg: RunConfig,
) -> list[dict[str, Any]]:
    """Calibrate ensemble future prediction intervals from ``ens_oof`` & apply output constraints.

    When ``cfg.output.calibrate_intervals`` is True and ``ens_oof`` has >= 5 residual rows for a
    ``(ts_id, model_type)`` cell, replaces the linearly blended bounds with empirical 10th/90th
    residual quantiles from `calibration.calibrate_from_oof`. Always enforces physical output
    constraints (`calibration.apply_output_constraints`) when configured.
    """

    if not pred_rows:
        return pred_rows
    need_constraints = has_output_constraints(cfg.output)
    need_q_or_cost = (
        cfg.output.quantiles is not None or cfg.output.effective_target_quantile is not None
    )
    need_cal = not ens_oof.empty
    if not need_constraints and not need_cal and not need_q_or_cost:
        return pred_rows

    df = pd.DataFrame(pred_rows)
    had_quantiles_col = "quantiles" in df.columns
    target_qs = cfg.output.effective_quantiles
    lo_q, hi_q = target_qs[0], target_qs[-1]
    emit_quantiles = cfg.output.quantiles is not None or (had_quantiles_col and len(df) <= 50_000)
    use_aci = cfg.output.calibration_method in ("aci", "aci_normalized")

    # Fast array-indexed path when static conformal calibration is used and no custom per-row
    # quantile JSON or cost-weighted target quantile is needed.
    if not emit_quantiles and not need_q_or_cost and not use_aci:
        if need_constraints and "yhat_raw" not in df.columns:
            df["yhat_raw"] = df["yhat"].to_numpy(dtype=float)
        if need_cal:
            yhat_arr = df["yhat"].to_numpy(dtype=float).copy()
            lo_arr = (
                df["yhat_lower"].to_numpy(dtype=float).copy()
                if "yhat_lower" in df.columns
                else np.full(len(df), np.nan, dtype=float)
            )
            hi_arr = (
                df["yhat_upper"].to_numpy(dtype=float).copy()
                if "yhat_upper" in df.columns
                else np.full(len(df), np.nan, dtype=float)
            )
            oof_resid = (
                pd.to_numeric(ens_oof["y_true"], errors="coerce")
                - pd.to_numeric(ens_oof["yhat"], errors="coerce")
            ).to_numpy(dtype=float)
            oof_steps = (
                pd.to_numeric(ens_oof["horizon_step"], errors="coerce").to_numpy(dtype=float)
                if "horizon_step" in ens_oof.columns
                else None
            )
            oof_indices = ens_oof.groupby(["ts_id", "model_type"], sort=False).indices
            pred_indices = df.groupby(["ts_id", "model_type"], sort=False).indices
            q_pair = (lo_q, hi_q)
            for key, p_idx in pred_indices.items():
                o_idx = oof_indices.get(key)
                if o_idx is None or len(o_idx) == 0:
                    continue
                r_slice = oof_resid[o_idx]
                s_slice = oof_steps[o_idx] if oof_steps is not None else None
                cal = calibrate_from_arrays(r_slice, s_slice, q_pair)
                if cal is not None:
                    n_p = len(p_idx)
                    if not cal.by_step:
                        lo_arr[p_idx] = yhat_arr[p_idx] + cal.pooled.quantiles[lo_q]
                        hi_arr[p_idx] = yhat_arr[p_idx] + cal.pooled.quantiles[hi_q]
                    else:
                        qlo_step = np.array(
                            [cal.for_step(s).quantiles[lo_q] for s in range(1, n_p + 1)],
                            dtype=float,
                        )
                        qhi_step = np.array(
                            [cal.for_step(s).quantiles[hi_q] for s in range(1, n_p + 1)],
                            dtype=float,
                        )
                        lo_arr[p_idx] = yhat_arr[p_idx] + qlo_step
                        hi_arr[p_idx] = yhat_arr[p_idx] + qhi_step
                else:
                    valid_r = r_slice[np.isfinite(r_slice)]
                    if len(valid_r) >= 2:
                        qlo, qhi = np.percentile(valid_r, [lo_q * 100.0, hi_q * 100.0])
                        lo_arr[p_idx] = yhat_arr[p_idx] + float(qlo)
                        hi_arr[p_idx] = yhat_arr[p_idx] + float(qhi)
            df["yhat_lower"] = lo_arr
            df["yhat_upper"] = hi_arr
        if need_constraints:
            if cfg.output.integer_rounding != "cumulative_round":
                df = apply_output_constraints(df, cfg.output)
            else:
                c_parts: list[pd.DataFrame] = []
                for (_tid, _mtype), grp in df.groupby(["ts_id", "model_type"], sort=False):
                    c_parts.append(apply_output_constraints(grp.copy(), cfg.output))
                df = pd.concat(c_parts).loc[df.index]
        yh_final = df["yhat"].to_numpy(dtype=float)
        lo_final = df["yhat_lower"].to_numpy(dtype=float)
        hi_final = df["yhat_upper"].to_numpy(dtype=float)
        lo_nan = np.isnan(lo_final)
        hi_nan = np.isnan(hi_final)
        result_fast: list[dict[str, Any]] = []
        for i, row in enumerate(pred_rows):
            rec_fast = dict(row)
            if need_constraints:
                rec_fast["yhat"] = float(yh_final[i])
            rec_fast["yhat_lower"] = None if lo_nan[i] else float(lo_final[i])
            rec_fast["yhat_upper"] = None if hi_nan[i] else float(hi_final[i])
            result_fast.append(rec_fast)
        return result_fast
    else:
        oof_by_cell: dict[tuple[str, str], pd.DataFrame] = {}
        if need_cal:
            for (tid, mtype), g in ens_oof.groupby(["ts_id", "model_type"]):
                oof_by_cell[(str(tid), str(mtype))] = g

        out_parts: list[pd.DataFrame] = []
        for (tid, mtype), group in df.groupby(["ts_id", "model_type"], sort=False):
            cell_df = group.copy()
            if (need_constraints or need_q_or_cost) and "yhat_raw" not in cell_df.columns:
                cell_df["yhat_raw"] = cell_df["yhat"].to_numpy(dtype=float)
            calibrated_this_cell = False
            if need_cal:
                oof_slice = oof_by_cell.get((str(tid), str(mtype)))
                if oof_slice is not None and not oof_slice.empty:
                    cal = calibrate_from_oof(
                        oof_slice,
                        target_qs,
                        residual_column="yhat",
                        method=cfg.output.calibration_method,
                        aci_gamma=cfg.output.aci_gamma,
                    )
                    if cal is not None:
                        calibrated_this_cell = True
                        yhat_vals = cell_df["yhat"].to_numpy(dtype=float)
                        qlo_arr = np.array(
                            [cal.for_step(s).quantiles[lo_q] for s in range(1, len(cell_df) + 1)],
                            dtype=float,
                        )
                        qhi_arr = np.array(
                            [cal.for_step(s).quantiles[hi_q] for s in range(1, len(cell_df) + 1)],
                            dtype=float,
                        )
                        cell_df["yhat_lower"] = yhat_vals + qlo_arr
                        cell_df["yhat_upper"] = yhat_vals + qhi_arr
                        if emit_quantiles:
                            qjson_rows: list[str] = []
                            for idx in range(len(cell_df)):
                                step_q = cal.for_step(idx + 1).quantiles
                                raw_qmap = {
                                    q: float(yhat_vals[idx] + step_q[q])
                                    for q in target_qs
                                    if q in step_q
                                }
                                mono_qmap = rearrange_monotone_quantiles(raw_qmap)
                                qjson_rows.append(
                                    json.dumps(
                                        {str(q): v for q, v in mono_qmap.items()}, sort_keys=True
                                    )
                                )
                            cell_df["quantiles"] = qjson_rows
                        if cfg.output.effective_target_quantile is not None:
                            q_star = cfg.output.effective_target_quantile
                            qstar_arr = np.array(
                                [
                                    cal.for_step(s).quantiles[q_star]
                                    for s in range(1, len(cell_df) + 1)
                                ],
                                dtype=float,
                            )
                            cell_df["yhat"] = yhat_vals + qstar_arr
                    else:
                        resid = (
                            (oof_slice["y_true"] - oof_slice["yhat"]).dropna().to_numpy(dtype=float)
                        )
                        resid = resid[np.isfinite(resid)]
                        if len(resid) >= 2:
                            calibrated_this_cell = True
                            qlo, qhi = np.percentile(resid, [lo_q * 100.0, hi_q * 100.0])
                            yhat_vals = cell_df["yhat"].to_numpy(dtype=float)
                            cell_df["yhat_lower"] = yhat_vals + float(qlo)
                            cell_df["yhat_upper"] = yhat_vals + float(qhi)
                            if emit_quantiles:
                                q_pcts = np.percentile(resid, [q * 100.0 for q in target_qs])
                                qjson_rows = []
                                for idx in range(len(cell_df)):
                                    raw_qmap = {
                                        q: float(yhat_vals[idx] + q_pcts[j])
                                        for j, q in enumerate(target_qs)
                                    }
                                    mono_qmap = rearrange_monotone_quantiles(raw_qmap)
                                    qjson_rows.append(
                                        json.dumps(
                                            {str(q): v for q, v in mono_qmap.items()},
                                            sort_keys=True,
                                        )
                                    )
                                cell_df["quantiles"] = qjson_rows
                            if cfg.output.effective_target_quantile is not None:
                                qstar = float(
                                    np.percentile(
                                        resid, cfg.output.effective_target_quantile * 100.0
                                    )
                                )
                                cell_df["yhat"] = yhat_vals + qstar
            if not calibrated_this_cell and need_q_or_cost:
                cell_df, _ = apply_quantile_and_cost_rules(cell_df, cfg.output)
                if not emit_quantiles and "quantiles" in cell_df.columns:
                    cell_df = cell_df.drop(columns=["quantiles"])
            if need_constraints:
                cell_df = apply_output_constraints(cell_df, cfg.output)
            out_parts.append(cell_df)

        merged = pd.concat(out_parts, ignore_index=True)
    # Restore None for any NaN bounds so BigQuery Write API receives NULL rather than NaN.
    result: list[dict[str, Any]] = []
    for raw_rec in merged.to_dict(orient="records"):
        rec: dict[str, Any] = {str(k): v for k, v in raw_rec.items()}
        for bcol in ("yhat_lower", "yhat_upper"):
            val = rec.get(bcol)
            if val is not None and isinstance(val, float) and np.isnan(val):
                rec[bcol] = None
        result.append(rec)
    return result


pub_ensemble_oof_bounds_from_arrays = _ensemble_oof_bounds_from_arrays
