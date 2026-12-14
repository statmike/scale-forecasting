"""Shared prescriptive optimization primitives: sparse MILP constraints & canonical frame helpers.

Pure Layer-1 leaf shared across ``inventory/``, ``commercial/``, and ``scenario_optimization/``
so canonical OOF/prediction column resolution (``y_true`` vs ``y``, ``yhat_upper`` vs ``yhat_hi``)
and memory-efficient sparse ``scipy.sparse.csc_matrix`` MILP constraint assembly live in one place.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    from scipy.optimize import LinearConstraint

__all__ = [
    "SparseConstraintBuilder",
    "resolve_oof_target_col",
    "resolve_upper_bound_col",
    "to_sparse_linear_constraint",
]


def resolve_oof_target_col(df: pd.DataFrame) -> str | None:
    """Return the realized target column name in an OOF DataFrame (``y_true`` preferred over "
    "``y``)."""
    for col in ("y_true", "y"):
        if col in df.columns:
            return col
    return None


def resolve_upper_bound_col(df: pd.DataFrame) -> str | None:
    """Return the upper prediction-interval column name (``yhat_upper`` preferred over "
    "``yhat_hi``)."""
    for col in ("yhat_upper", "yhat_hi", "aci_upper"):
        if col in df.columns:
            return col
    return None


class SparseConstraintBuilder:
    """COO-to-CSC sparse linear constraint builder for ``scipy.optimize.milp`` (P0-25).

    Accumulates only non-zero entries in flat triplet lists and constructs a single
    ``scipy.sparse.csc_matrix`` for ``LinearConstraint``, reducing peak constraint-matrix RAM
    by 1,000x-100,000x compared to ``np.vstack`` of dense ``np.zeros(var_count)`` rows.
    """

    def __init__(self, n_vars: int) -> None:
        self.n_vars = int(n_vars)
        self._rows: list[int] = []
        self._cols: list[int] = []
        self._data: list[float] = []
        self._lb: list[float] = []
        self._ub: list[float] = []
        self._n_rows: int = 0

    def __len__(self) -> int:
        return self._n_rows

    def add_row(
        self,
        entries: Sequence[tuple[int, float]],
        lb: float,
        ub: float,
    ) -> None:
        """Append one linear constraint ``lb <= sum(val * x[col]) <= ub``."""
        r = self._n_rows
        for col, val in entries:
            fval = float(val)
            if fval != 0.0:
                self._rows.append(r)
                self._cols.append(int(col))
                self._data.append(fval)
        self._lb.append(float(lb))
        self._ub.append(float(ub))
        self._n_rows += 1

    def to_linear_constraint(self) -> LinearConstraint:
        """Compile accumulated constraints into a sparse ``scipy.optimize.LinearConstraint``."""
        from scipy.optimize import LinearConstraint
        from scipy.sparse import csc_matrix

        mat = csc_matrix(
            (self._data, (self._rows, self._cols)),
            shape=(self._n_rows, self.n_vars),
            dtype=float,
        )
        return LinearConstraint(
            mat,
            np.asarray(self._lb, dtype=float),
            np.asarray(self._ub, dtype=float),
        )


def to_sparse_linear_constraint(
    rows: Sequence[Any],
    lb: Sequence[float] | np.ndarray,
    ub: Sequence[float] | np.ndarray,
    *,
    n_vars: int | None = None,
) -> LinearConstraint:
    """Convert dense or sparse constraint row list into a ``csc_matrix`` ``LinearConstraint``."""
    from scipy.optimize import LinearConstraint
    from scipy.sparse import csc_matrix, issparse, vstack

    if not rows:
        cols = int(n_vars or 0)
        return LinearConstraint(
            csc_matrix((0, cols), dtype=float),
            np.asarray(lb, dtype=float),
            np.asarray(ub, dtype=float),
        )
    if issparse(rows[0]):
        mat = vstack(rows, format="csc")
    else:
        mat = csc_matrix(np.vstack(rows), dtype=float)
    return LinearConstraint(mat, np.asarray(lb, dtype=float), np.asarray(ub, dtype=float))
