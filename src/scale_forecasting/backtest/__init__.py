"""Rolling-origin walk-forward backtest subpackage (pure, zero GCP imports)."""

from __future__ import annotations

from .geometry import (
    NOMINAL_MODE as _NOMINAL_MODE,  # noqa: F401
)
from .geometry import (
    OOF_COLUMNS,
    BacktestOutcome,
    FitTally,
    Fold,
    FoldGeometry,
    achievable_folds,
    assert_panel_supports_folds,
    fit_rows,
    holdout_fold_id,
    hpo_scoring_claim,
    make_folds,
    resolve_geometry,
    suggest_min_train,
    training_width,
    training_window,
)
from .geometry import (
    as_py_date as _as_py_date,  # noqa: F401
)
from .runner import backtest_cell

__all__ = [
    "OOF_COLUMNS",
    "BacktestOutcome",
    "FitTally",
    "Fold",
    "FoldGeometry",
    "achievable_folds",
    "assert_panel_supports_folds",
    "backtest_cell",
    "fit_rows",
    "holdout_fold_id",
    "hpo_scoring_claim",
    "make_folds",
    "resolve_geometry",
    "suggest_min_train",
    "training_width",
    "training_window",
]
