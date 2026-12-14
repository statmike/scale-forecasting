"""Pure compositional simplex math primitives (Layer-0 leaf).

Implements Aitchison (1986) Centered Log-Ratio (``clr``), Egozcue et al. (2003)
Isometric Log-Ratio (``ilr``) via an $O(D)$ cumulative-sum Helmert recurrence,
and Martin-Fernandez et al. (2003) multiplicative zero replacement.

Zero imports from ``features``, ``models``, ``config``, or ``worker``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import pandas as pd

from ..errors import ConfigError

SIMPLEX_TRANSFORMS: Final[tuple[str, ...]] = ("clr", "ilr")
SIMPLICIAL_TRANSFORMS: Final[frozenset[str]] = frozenset(SIMPLEX_TRANSFORMS)
DEFAULT_SIMPLEX_EPS: Final[float] = 1e-6
DEFAULT_ZERO_DELTA: Final[float] = DEFAULT_SIMPLEX_EPS
_LOGIT_CLIP: Final[float] = 250.0


@dataclass(frozen=True)
class SimplexSpec:
    """Metadata and optional Helmert basis for a $D$-part compositional panel."""

    transform: Literal["clr", "ilr"]
    ts_ids: tuple[str, ...]
    simplex_sum: float = 1.0
    eps: float = DEFAULT_SIMPLEX_EPS
    helmert_basis: np.ndarray | None = None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SimplexSpec):
            return False
        if (
            self.transform != other.transform
            or self.ts_ids != other.ts_ids
            or self.simplex_sum != other.simplex_sum
            or self.eps != other.eps
        ):
            return False
        if self.helmert_basis is None and other.helmert_basis is None:
            return True
        if self.helmert_basis is None or other.helmert_basis is None:
            return False
        return np.array_equal(self.helmert_basis, other.helmert_basis)


def detect_simplex_sum(
    values: np.ndarray | pd.Series | pd.DataFrame | Sequence[float],
    simplex_sum: float | None = None,
) -> float:
    """Validate explicit ``simplex_sum`` or infer ``1.0`` vs ``100.0`` via median.

    Uses the median per-timestamp cross-sectional sum for 2-D matrices (or the
    median element magnitude for 1-D inputs) so a single noisy raw overshoot
    above ``1.0`` never inflates unit-simplex forecasts by 100x.
    """
    if simplex_sum is not None:
        val = float(simplex_sum)
        if not np.isfinite(val) or val <= 0.0:
            raise ConfigError(f"simplex_sum must be finite and > 0, got {simplex_sum!r}")
        return val

    arr = (
        values.to_numpy(dtype=float)
        if isinstance(values, (pd.Series, pd.DataFrame))
        else np.asarray(values, dtype=float)
    )
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 1.0
    if arr.ndim == 2 and arr.shape[1] >= 2:
        row_sums = np.nansum(arr, axis=1)
        pos_sums = row_sums[np.isfinite(row_sums) & (row_sums > 0.0)]
        if pos_sums.size > 0:
            med = float(np.median(pos_sums))
            return 100.0 if abs(med - 100.0) < abs(med - 1.0) else 1.0
    med_elem = float(np.median(finite))
    return 100.0 if med_elem > 1.0 + 1e-6 else 1.0


def helmert_contrast_matrix(d: int) -> np.ndarray:
    """Construct the orthonormal Helmert contrast matrix of shape ``(d, d - 1)``.

    For $d \\ge 2$, satisfies $V^\\top V = I_{d-1}$,
    $V V^\\top = I_d - \\frac{1}{d}\\mathbf{1}\\mathbf{1}^\\top$, and
    $\\mathbf{1}^\\top V = \\mathbf{0}^\\top$.
    """
    if int(d) < 2:
        raise ConfigError(f"helmert_contrast_matrix requires d >= 2, got {d}")
    d_int = int(d)
    v_mat = np.zeros((d_int, d_int - 1), dtype=float)
    for j in range(d_int - 1):
        scale = 1.0 / np.sqrt(float((j + 1) * (j + 2)))
        v_mat[: j + 1, j] = scale
        v_mat[j + 1, j] = -float(j + 1) * scale
    return v_mat


def apply_helmert_forward(z: np.ndarray) -> np.ndarray:
    """Apply $z V$ in $O(D)$ time and memory using cumulative sums."""
    d_cols = int(z.shape[-1])
    if d_cols < 2:
        raise ConfigError(f"apply_helmert_forward requires last dim >= 2, got {d_cols}")
    j = np.arange(1, d_cols, dtype=float)
    scales = 1.0 / np.sqrt(j * (j + 1.0))
    prefix_sums = np.cumsum(z[..., :-1], axis=-1)
    return np.asarray((prefix_sums - j * z[..., 1:]) * scales, dtype=float)


def apply_helmert_inverse(psi: np.ndarray) -> np.ndarray:
    """Apply $\\psi V^\\top$ in $O(D)$ time and memory using reverse cumulative sums."""
    n_coords = int(psi.shape[-1])
    d_orig = n_coords + 1
    j = np.arange(1, d_orig, dtype=float)
    scaled = psi / np.sqrt(j * (j + 1.0))
    suffix_sums = np.cumsum(scaled[..., ::-1], axis=-1)[..., ::-1]
    out = np.empty((*psi.shape[:-1], d_orig), dtype=float)
    out[..., 0] = suffix_sums[..., 0]
    if n_coords > 1:
        out[..., 1:-1] = suffix_sums[..., 1:] - j[:-1] * scaled[..., :-1]
    out[..., -1] = -j[-1] * scaled[..., -1]
    return out


def validate_nonnegative(arr: np.ndarray, context: str = "simplex transform") -> None:
    """Raise ``ConfigError`` if any finite element of ``arr`` is negative."""
    finite = arr[np.isfinite(arr)]
    if finite.size > 0 and float(np.min(finite)) < 0.0:
        min_v = float(np.min(finite))
        raise ConfigError(
            f"{context} requires non-negative target values (y >= 0); got min={min_v:.6g}"
        )


def multiplicative_replacement(
    values: np.ndarray | pd.Series | Sequence[float],
    *,
    eps: float = DEFAULT_SIMPLEX_EPS,
    simplex_sum: float = 1.0,
) -> np.ndarray:
    """Apply Martin-Fernandez et al. (2003) multiplicative zero replacement."""
    s_val = detect_simplex_sum(values, simplex_sum=simplex_sum)
    eps_f = float(eps)
    if not np.isfinite(eps_f) or eps_f <= 0.0 or eps_f >= 0.5:
        raise ConfigError(f"eps must lie in (0, 0.5), got {eps!r}")

    arr = (
        values.to_numpy(dtype=float)
        if isinstance(values, pd.Series)
        else np.asarray(values, dtype=float)
    )
    validate_nonnegative(arr, "multiplicative_replacement")

    was_1d = arr.ndim == 1
    if was_1d:
        if arr.size == 0:
            return arr.copy()
        if arr.size == 1:
            v0 = float(arr[0]) if np.isfinite(arr[0]) else 0.5 * s_val
            return np.array([np.clip(v0, eps_f * s_val, (1.0 - eps_f) * s_val)], dtype=float)
        mat = arr[np.newaxis, :].copy()
    elif arr.ndim == 2:
        mat = arr.copy()
    else:
        raise ConfigError(
            f"multiplicative_replacement expects a 1-D or 2-D array, got shape {arr.shape}"
        )

    n_rows, d_cols = mat.shape
    if d_cols == 1:
        clean = np.where(np.isfinite(mat), mat, 0.5 * s_val)
        out = np.clip(clean, eps_f * s_val, (1.0 - eps_f) * s_val)
        return out[0] if was_1d else out

    out = np.empty_like(mat, dtype=float)
    delta = min(eps_f * s_val, s_val / float(2 * d_cols))
    for r_idx in range(n_rows):
        row = mat[r_idx]
        row = np.where(np.isfinite(row), np.maximum(row, 0.0), 0.0)
        row_total = float(np.sum(row))
        if row_total <= 0.0:
            out[r_idx] = np.full(d_cols, s_val / float(d_cols), dtype=float)
            continue
        closed = row * (s_val / row_total)
        zero_mask = closed < delta
        n_zeros = int(np.sum(zero_mask))
        if n_zeros == 0:
            out[r_idx] = closed
        elif n_zeros >= d_cols:
            out[r_idx] = np.full(d_cols, s_val / float(d_cols), dtype=float)
        else:
            pos_mask = ~zero_mask
            pos_sum = float(np.sum(closed[pos_mask]))
            rem_mass = s_val - float(n_zeros) * delta
            replaced = np.empty(d_cols, dtype=float)
            replaced[zero_mask] = delta
            replaced[pos_mask] = closed[pos_mask] * (rem_mass / pos_sum)
            replaced *= s_val / float(np.sum(replaced))
            out[r_idx] = replaced

    return out[0] if was_1d else out


def clr_transform(
    values: np.ndarray | pd.Series | Sequence[float],
    *,
    simplex_sum: float | None = None,
    eps: float = DEFAULT_SIMPLEX_EPS,
) -> np.ndarray:
    """Compute the Aitchison Centered Log-Ratio (``clr``) forward transform."""
    arr = (
        values.to_numpy(dtype=float)
        if isinstance(values, pd.Series)
        else np.asarray(values, dtype=float)
    )
    validate_nonnegative(arr, "clr_transform")
    s_val = detect_simplex_sum(arr, simplex_sum=simplex_sum)

    if arr.ndim == 2 and arr.shape[1] == 1:
        col_1d = apply_series_simplex_transform(
            pd.Series(arr[:, 0]), "clr", simplex_sum=s_val, eps=eps
        )
        return col_1d.to_numpy(dtype=float)[:, np.newaxis]

    reg = multiplicative_replacement(arr, eps=eps, simplex_sum=s_val)
    if reg.ndim == 1 and reg.size == 1:
        p = float(np.clip(reg[0] / s_val, eps, 1.0 - eps))
        return np.array([0.5 * np.log(p / (1.0 - p))], dtype=float)

    log_p = np.log(reg / s_val)
    mean_log = np.mean(log_p, axis=-1, keepdims=True)
    return np.asarray(log_p - mean_log, dtype=float)


def clr_inverse(
    z: np.ndarray | pd.Series | Sequence[float],
    *,
    simplex_sum: float = 1.0,
) -> np.ndarray:
    """Invert Centered Log-Ratio (``clr``) coordinates back to the simplex."""
    s_val = detect_simplex_sum(np.array([1.0]), simplex_sum=simplex_sum)
    arr = z.to_numpy(dtype=float) if isinstance(z, pd.Series) else np.asarray(z, dtype=float)
    clean = np.where(np.isfinite(arr), arr, 0.0)

    if (clean.ndim == 2 and clean.shape[1] == 1) or (clean.ndim == 1 and clean.size == 1):
        inv_1d = invert_series_simplex_transform(clean.reshape(-1), "clr", simplex_sum=s_val)
        return inv_1d.reshape(clean.shape)

    shifted = np.clip(clean - np.max(clean, axis=-1, keepdims=True), -_LOGIT_CLIP, 0.0)
    exp_z = np.exp(shifted)
    denom = np.sum(exp_z, axis=-1, keepdims=True)
    return np.asarray(s_val * (exp_z / denom), dtype=float)


def ilr_transform(
    values: np.ndarray | pd.Series | Sequence[float],
    *,
    simplex_sum: float | None = None,
    eps: float = DEFAULT_SIMPLEX_EPS,
    return_basis: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute the Isometric Log-Ratio (``ilr``) forward transform.

    Uses an $O(D)$ cumulative-sum Helmert recurrence when ``return_basis=False``
    to avoid materializing dense ``(D, D - 1)`` matrices on large panels.
    """
    arr = (
        values.to_numpy(dtype=float)
        if isinstance(values, pd.Series)
        else np.asarray(values, dtype=float)
    )
    validate_nonnegative(arr, "ilr_transform")
    s_val = detect_simplex_sum(arr, simplex_sum=simplex_sum)

    if arr.ndim == 2 and arr.shape[1] == 1:
        col_1d = apply_series_simplex_transform(
            pd.Series(arr[:, 0]), "ilr", simplex_sum=s_val, eps=eps
        )
        out_1d = col_1d.to_numpy(dtype=float)[:, np.newaxis]
        return (out_1d, np.ones((1, 1), dtype=float)) if return_basis else out_1d
    if arr.ndim == 1 and arr.size == 1:
        col_1d = apply_series_simplex_transform(pd.Series(arr), "ilr", simplex_sum=s_val, eps=eps)
        out_s = col_1d.to_numpy(dtype=float)
        return (out_s, np.ones((1, 1), dtype=float)) if return_basis else out_s

    z = clr_transform(arr, simplex_sum=s_val, eps=eps)
    psi = apply_helmert_forward(z)
    if return_basis:
        v_mat = helmert_contrast_matrix(int(z.shape[-1]))
        return psi, v_mat
    return psi


def ilr_inverse(
    psi: np.ndarray | pd.Series | Sequence[float],
    *,
    simplex_sum: float = 1.0,
    d: int | None = None,
    basis: np.ndarray | None = None,
) -> np.ndarray:
    """Invert Isometric Log-Ratio (``ilr``) coordinates back to the simplex.

    Uses the $O(D)$ reverse cumulative-sum Helmert inverse when ``basis=None``.
    """
    s_val = detect_simplex_sum(np.array([1.0]), simplex_sum=simplex_sum)
    arr = psi.to_numpy(dtype=float) if isinstance(psi, pd.Series) else np.asarray(psi, dtype=float)
    clean = np.where(np.isfinite(arr), arr, 0.0)

    if d == 1:
        inv_1d = invert_series_simplex_transform(clean.reshape(-1), "ilr", simplex_sum=s_val)
        return inv_1d.reshape(clean.shape)

    if basis is not None:
        v_mat = np.asarray(basis, dtype=float)
        d_orig = int(v_mat.shape[0])
        if clean.shape[-1] != d_orig - 1:
            raise ConfigError(
                f"ilr_inverse expected last dimension {d_orig - 1} for d={d_orig}, "
                f"got {clean.shape}"
            )
        z = clean @ v_mat.T
        return clr_inverse(z, simplex_sum=s_val)

    d_orig = int(d) if d is not None else (int(clean.shape[-1]) + 1)
    if d_orig < 2:
        inv_1d = invert_series_simplex_transform(clean.reshape(-1), "ilr", simplex_sum=s_val)
        return inv_1d.reshape(clean.shape)
    if clean.shape[-1] != d_orig - 1:
        raise ConfigError(
            f"ilr_inverse expected last dimension {d_orig - 1} for d={d_orig}, got {clean.shape}"
        )
    z = apply_helmert_inverse(clean)
    return clr_inverse(z, simplex_sum=s_val)


def apply_series_simplex_transform(
    y: pd.Series | np.ndarray,
    transform: str,
    *,
    simplex_sum: float | None = 1.0,
    eps: float = DEFAULT_SIMPLEX_EPS,
) -> pd.Series:
    """Apply 1-D single-series ``clr`` or ``ilr`` transform for per-cell execution."""
    if transform not in SIMPLEX_TRANSFORMS:
        raise ConfigError(f"Unknown simplex transform {transform!r}; expected 'clr' or 'ilr'")
    series_in = y if isinstance(y, pd.Series) else pd.Series(np.asarray(y, dtype=float))
    arr = series_in.to_numpy(dtype=float)
    validate_nonnegative(arr, f"{transform} transform")

    s_val = detect_simplex_sum(arr, simplex_sum=simplex_sum)
    eps_f = float(eps)
    p = np.where(np.isfinite(arr), arr / s_val, 0.5)
    p_clipped = np.clip(p, eps_f, 1.0 - eps_f)
    logit = np.log(p_clipped / (1.0 - p_clipped))
    scale = 0.5 if transform == "clr" else (1.0 / np.sqrt(2.0))
    return pd.Series(scale * logit, index=series_in.index, name=series_in.name)


def invert_series_simplex_transform(
    values: np.ndarray | pd.Series | Sequence[float],
    transform: str,
    *,
    simplex_sum: float | None = 1.0,
) -> np.ndarray:
    """Invert 1-D single-series ``clr`` or ``ilr`` coordinates back into ``(0, S)``."""
    if transform not in SIMPLEX_TRANSFORMS:
        raise ConfigError(f"Unknown simplex transform {transform!r}; expected 'clr' or 'ilr'")
    s_val = detect_simplex_sum(np.array([1.0]), simplex_sum=simplex_sum)
    arr = (
        values.to_numpy(dtype=float)
        if isinstance(values, pd.Series)
        else np.asarray(values, dtype=float)
    )
    inv_scale = 2.0 if transform == "clr" else float(np.sqrt(2.0))
    logit = np.clip(np.where(np.isfinite(arr), arr * inv_scale, 0.0), -_LOGIT_CLIP, _LOGIT_CLIP)
    p = 1.0 / (1.0 + np.exp(-logit))
    return np.asarray(s_val * p, dtype=float)
