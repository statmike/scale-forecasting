"""Spatial hierarchical reconciliation (Bottom-Up, Top-Down, Middle-Out, OLS, WLS, MinT)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..config_literals import RECONCILIATION_METHODS, ReconciliationMethod
from ..errors import ConfigError, DataError
from .hierarchy import TOTAL_NODE_ID, HierarchySpec
from .hierarchy import level_key as _level_key
from .shrinkage import (
    VAR_FLOOR as _VAR_FLOOR,
)
from .shrinkage import (
    regularize_spd,
    schafer_strimmer_shrinkage,
    solve_mint_projection,
)
from .shrinkage import (
    residual_matrix as _residual_matrix,
)

_Z_80: float = 1.2815515655446004


def _historical_proportions(
    history_df: pd.DataFrame | None,
    bottom_ids: Sequence[str],
    parent_member_indices: Sequence[int],
    *,
    date_col: str,
    ts_id_col: str,
    target_col: str,
) -> np.ndarray:
    """Average historical proportions ``p_j = mean_t(y_{j,t} / sum_{k in parent} y_{k,t})``.

    Follows Hyndman & Athanasopoulos (FPP3 §11.2, Eq. 11.2). Falls back to uniform proportions
    ``1 / len(parent_member_indices)`` when history is unavailable or the parent sum is zero.
    """
    m = len(parent_member_indices)
    if m == 0:
        return np.empty(0, dtype=float)
    uniform = np.full(m, 1.0 / m, dtype=float)
    if history_df is None or history_df.empty:
        return uniform

    member_ids = [bottom_ids[i] for i in parent_member_indices]
    sub = history_df[history_df[ts_id_col].astype(str).isin(member_ids)]
    if sub.empty:
        return uniform

    wide = (
        sub.pivot_table(index=date_col, columns=ts_id_col, values=target_col, aggfunc="sum")
        .reindex(columns=member_ids)
        .fillna(0.0)
    )
    vals = wide.to_numpy(dtype=float)
    totals = vals.sum(axis=1)
    valid = np.isfinite(totals) & (np.abs(totals) > 1e-12)
    if not valid.any():
        return uniform

    ratios = vals[valid] / totals[valid, np.newaxis]
    props = ratios.mean(axis=0)
    props = np.maximum(props, 0.0)
    total_prop = float(props.sum())
    if not np.isfinite(total_prop) or total_prop <= 1e-12:
        return uniform
    return props / total_prop


def reconcile_matrix(
    spec: HierarchySpec,
    method: ReconciliationMethod,
    *,
    history_df: pd.DataFrame | None = None,
    residuals_df: pd.DataFrame | None = None,
    middle_level: Sequence[str] | None = None,
    date_col: str = "ds",
    ts_id_col: str = "ts_id",
    target_col: str = "y",
) -> np.ndarray:
    """Compute the ``(n_bottom, n_nodes)`` reconciliation matrix ``G`` for ``method`` (pure).

    Every reconciled forecast vector is formed as ``y_tilde = S @ G @ y_hat``. Because ``S`` maps
    the ``n_bottom`` leaf forecasts ``b_tilde = G @ y_hat`` to all ``n_nodes`` series, ``y_tilde``
    is coherent across the hierarchy by construction.
    """
    if method not in RECONCILIATION_METHODS:
        raise ConfigError(
            f"Unknown reconciliation method '{method}'; available: {sorted(RECONCILIATION_METHODS)}"
        )

    s_mat = spec.summing_matrix
    n_nodes, n_bottom = s_mat.shape
    n_agg = n_nodes - n_bottom

    if method == "bottom_up":
        return np.hstack([np.zeros((n_bottom, n_agg), dtype=float), np.eye(n_bottom, dtype=float)])

    if method == "top_down":
        g_mat = np.zeros((n_bottom, n_nodes), dtype=float)
        props = _historical_proportions(
            history_df,
            spec.bottom_ids,
            range(n_bottom),
            date_col=date_col,
            ts_id_col=ts_id_col,
            target_col=target_col,
        )
        g_mat[:, 0] = props
        return g_mat

    if method == "middle_out":
        candidate_levels = [k for k in spec.level_nodes if k not in {TOTAL_NODE_ID, "__bottom__"}]
        if not candidate_levels:
            raise ConfigError("middle_out reconciliation requires at least one intermediate level")
        if middle_level is not None:
            lkey = _level_key(middle_level)
            if lkey not in spec.level_nodes:
                raise ConfigError(
                    f"middle_level '{lkey}' is not in hierarchy levels {candidate_levels}"
                )
        else:
            lkey = candidate_levels[len(candidate_levels) // 2]

        mid_nodes = spec.level_nodes[lkey]
        node_to_idx = {nid: i for i, nid in enumerate(spec.node_ids)}
        g_mat = np.zeros((n_bottom, n_nodes), dtype=float)
        for mid_node in mid_nodes:
            col_idx = node_to_idx[mid_node]
            members = np.flatnonzero(s_mat[col_idx] > 0.5).tolist()
            props = _historical_proportions(
                history_df,
                spec.bottom_ids,
                members,
                date_col=date_col,
                ts_id_col=ts_id_col,
                target_col=target_col,
            )
            for member_idx, prop in zip(members, props, strict=True):
                g_mat[member_idx, col_idx] = prop
        return g_mat

    # Optimal MinT family: G = (S.T @ W^{-1} @ S)^{-1} @ S.T @ W^{-1}
    def _solve_diag_wls(weights: np.ndarray) -> np.ndarray:
        inv_w = 1.0 / np.maximum(weights, _VAR_FLOOR)
        if n_nodes > 500:
            from scipy import sparse as _sp
            from scipy.sparse.linalg import spsolve as _spsolve

            s_sp = _sp.csc_matrix(s_mat)
            st_winv_sp = s_sp.T.multiply(inv_w[np.newaxis, :]).tocsc()
            lhs_sp = (st_winv_sp @ s_sp).tocsc()
            rhs_dense = st_winv_sp.toarray()
            return np.asarray(_spsolve(lhs_sp, rhs_dense), dtype=float)
        st_winv = s_mat.T * inv_w[np.newaxis, :]
        lhs = st_winv @ s_mat
        try:
            return np.linalg.solve(lhs, st_winv)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(lhs, st_winv, rcond=None)[0]

    if method == "ols":
        return _solve_diag_wls(np.ones(n_nodes, dtype=float))

    if method == "wls_struct":
        return _solve_diag_wls(spec.structural_weights)

    res_mat = _residual_matrix(residuals_df, spec.node_ids, ts_id_col=ts_id_col)
    if method == "wls_var":
        if res_mat is None or res_mat.shape[0] == 0:
            return _solve_diag_wls(spec.structural_weights)
        var_diag = np.maximum((res_mat**2).mean(axis=0), _VAR_FLOOR)
        return _solve_diag_wls(var_diag)

    # method in ("mint_shrink", "mint_nonneg")
    if res_mat is None or res_mat.shape[0] == 0:
        return _solve_diag_wls(spec.structural_weights)

    w_shrink, _lam = schafer_strimmer_shrinkage(res_mat)
    return solve_mint_projection(s_mat, w_shrink)


def _mint_whitener(
    spec: HierarchySpec,
    residuals_df: pd.DataFrame | None,
    *,
    ts_id_col: str = "ts_id",
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(W_h^{-1/2} @ S, W_h^{-1/2})`` for constrained non-negative MinT (`mint_nonneg`).

    By Wickramasuriya, Turlach & Hyndman (2020), minimizing
    ``(y_hat - S @ b)^T W_h^{-1} (y_hat - S @ b)`` subject to ``b >= 0`` is equivalent to the
    whitened non-negative least-squares problem
    ``min_{b >= 0} ||(W_h^{-1/2} S) b - W_h^{-1/2} y_hat||_2^2``.
    """
    s_mat = spec.summing_matrix
    res_mat = _residual_matrix(residuals_df, spec.node_ids, ts_id_col=ts_id_col)
    if res_mat is None or res_mat.shape[0] == 0:
        inv_sqrt = 1.0 / np.sqrt(np.maximum(spec.structural_weights, _VAR_FLOOR))
        w_inv_sqrt = np.diag(inv_sqrt)
    else:
        w_shrink, _lam = schafer_strimmer_shrinkage(res_mat)
        w_spd = regularize_spd(w_shrink, rel_floor=_VAR_FLOOR)
        eigvals, eigvecs = np.linalg.eigh(w_spd)
        inv_sqrt_eig = 1.0 / np.sqrt(np.maximum(eigvals, _VAR_FLOOR))
        w_inv_sqrt = (eigvecs * inv_sqrt_eig[np.newaxis, :]) @ eigvecs.T
    return w_inv_sqrt @ s_mat, w_inv_sqrt


def _solve_nonneg_projection(
    vec: np.ndarray,
    spec: HierarchySpec,
    p_mat: np.ndarray,
    nonneg_lhs: np.ndarray,
    w_inv_sqrt: np.ndarray,
) -> np.ndarray:
    """Project ``vec`` coherently and non-negatively via unconstrained check + `nnls` fallback."""
    unconstrained = p_mat @ vec
    if np.all(unconstrained >= 0.0):
        return unconstrained
    from scipy.optimize import nnls

    b_nonneg, _ = nnls(nonneg_lhs, w_inv_sqrt @ vec)
    return np.maximum(0.0, spec.summing_matrix @ b_nonneg)


def _project_slice(
    slice_df: pd.DataFrame,
    spec: HierarchySpec,
    p_mat: np.ndarray,
    *,
    ts_id_col: str,
    nonneg_lhs: np.ndarray | None = None,
    w_inv_sqrt: np.ndarray | None = None,
) -> pd.DataFrame:
    """Apply the coherent projection ``P = S @ G`` to one ``(model, date)`` cross-section."""
    indexed = slice_df.drop_duplicates(subset=[ts_id_col], keep="first").set_index(ts_id_col)
    aligned = indexed.reindex(list(spec.node_ids))
    if aligned["yhat"].isna().any():
        missing = aligned.index[aligned["yhat"].isna()].tolist()
        raise DataError(
            f"Cannot reconcile incomplete cross-section; missing base forecasts for {missing[:5]}"
        )

    out = aligned.reset_index()
    yhat = out["yhat"].to_numpy(dtype=float)
    is_nonneg = nonneg_lhs is not None and w_inv_sqrt is not None
    if is_nonneg:
        if not (nonneg_lhs is not None and w_inv_sqrt is not None):
            raise RuntimeError(
                "Invariant failed: nonneg_lhs is not None and w_inv_sqrt is not None"
            )
        yhat_reconciled = _solve_nonneg_projection(yhat, spec, p_mat, nonneg_lhs, w_inv_sqrt)
    else:
        yhat_reconciled = p_mat @ yhat
    out["yhat"] = yhat_reconciled

    if "yhat_raw" in out.columns and out["yhat_raw"].notna().all():
        raw_vec = out["yhat_raw"].to_numpy(dtype=float)
        out["yhat_raw"] = (
            _solve_nonneg_projection(raw_vec, spec, p_mat, nonneg_lhs, w_inv_sqrt)
            if is_nonneg and nonneg_lhs is not None and w_inv_sqrt is not None
            else (p_mat @ raw_vec)
        )
    if "yhat_adjusted" in out.columns and out["yhat_adjusted"].notna().all():
        out["yhat_adjusted"] = yhat_reconciled

    # Reconcile prediction intervals coherently via Var(y_tilde) = P @ W_h @ P.T.
    if (
        "yhat_lower" in out.columns
        and "yhat_upper" in out.columns
        and out["yhat_lower"].notna().all()
        and out["yhat_upper"].notna().all()
    ):
        half_width = np.maximum(
            0.0,
            0.5
            * (out["yhat_upper"].to_numpy(dtype=float) - out["yhat_lower"].to_numpy(dtype=float)),
        )
        base_var = (half_width / _Z_80) ** 2
        # diag(P @ diag(base_var) @ P.T) == (P**2) @ base_var
        reconciled_var = np.maximum(0.0, (p_mat**2) @ base_var)
        reconciled_hw = _Z_80 * np.sqrt(reconciled_var)
        lo = yhat_reconciled - reconciled_hw
        hi = yhat_reconciled + reconciled_hw
        if is_nonneg:
            lo = np.maximum(0.0, lo)
            hi = np.maximum(yhat_reconciled, hi)
        out["yhat_lower"] = lo
        out["yhat_upper"] = hi

    return out


def verify_coherence(
    df: pd.DataFrame,
    spec: HierarchySpec,
    *,
    value_col: str = "yhat",
    target_col: str | None = None,
    date_col: str = "forecast_date",
    ts_id_col: str = "ts_id",
    atol: float = 1e-6,
) -> float:
    """Verify exact additive coherence ``y_t == S @ b_t`` across all timestamps and models.

    Returns the maximum absolute discrepancy ``max_{m, t} ||y_{m, t} - S @ b_{m, t}||_inf`` and
    raises `DataError` if it exceeds ``atol``.
    """
    if df.empty:
        return 0.0
    dcol = date_col
    if dcol not in df.columns:
        for cand in ("forecast_date", "ds", "date"):
            if cand in df.columns:
                dcol = cand
                break
    vcol = target_col if target_col is not None else value_col
    if (
        target_col is None
        and value_col == "yhat"
        and "path_id" in df.columns
        and "yhat_sample" in df.columns
    ):
        vcol = "yhat_sample"
    elif vcol not in df.columns:
        for cand in ("yhat", "yhat_sample", "y_allocated", "allocated_yhat", "y_sample", "y"):
            if cand in df.columns:
                vcol = cand
                break
    group_cols: list[str] = []
    for gc in ("path_id", "model_type", dcol):
        if gc in df.columns and gc not in group_cols:
            group_cols.append(gc)
    s_mat = spec.summing_matrix
    n_agg = spec.n_aggregated

    max_err = 0.0
    for _key, grp in df.groupby(group_cols, sort=False):
        indexed = grp.drop_duplicates(subset=[ts_id_col], keep="first").set_index(ts_id_col)
        vals = indexed.reindex(list(spec.node_ids))[vcol].to_numpy(dtype=float)
        bottom_vals = vals[n_agg:]
        expected = s_mat @ bottom_vals
        err = float(np.max(np.abs(vals - expected)))
        if not np.isfinite(err) or err > atol:
            raise DataError(
                "Forecasts are not coherent across hierarchy "
                f"(max discrepancy {err:.3e} > {atol:.3e})"
            )
        max_err = max(max_err, err)
    return max_err


historical_proportions = _historical_proportions
mint_whitener = _mint_whitener
solve_nonneg_projection = _solve_nonneg_projection
project_slice = _project_slice
