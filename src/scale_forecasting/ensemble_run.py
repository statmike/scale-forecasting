"""BigQuery-backed ensemble execution, microbatch drain, and cross-run ensembling — thin facade."""

from __future__ import annotations

from .ensemble_runner.batch import apply_weights as _apply_weights
from .ensemble_runner.batch import drain_ready as _drain_ready
from .ensemble_runner.batch import ensemble_batch as _ensemble_batch
from .ensemble_runner.batch import ensemble_meta_row as _ensemble_meta_row
from .ensemble_runner.batch import (
    ensemble_refit_mode,
    ensemble_scoring_basis,
    run_ensemble_scoring,
    run_ensembles,
    run_ensembles_microbatch,
)
from .ensemble_runner.cross_run import ensemble_cross_runs, merge_configs_for_ensemble
from .ensemble_runner.cross_run import main as _main
from .ensemble_runner.cross_run import override_ensemble as _override_ensemble
from .ensemble_runner.queries import OOF_READ_COLUMNS, base_read_sql, cross_run_copy_sql
from .ensemble_runner.queries import ready_series as _ready_series

__all__ = [
    "OOF_READ_COLUMNS",
    "_apply_weights",
    "_drain_ready",
    "_ensemble_batch",
    "_ensemble_meta_row",
    "_main",
    "_override_ensemble",
    "_ready_series",
    "base_read_sql",
    "cross_run_copy_sql",
    "ensemble_cross_runs",
    "ensemble_refit_mode",
    "ensemble_scoring_basis",
    "merge_configs_for_ensemble",
    "run_ensemble_scoring",
    "run_ensembles",
    "run_ensembles_microbatch",
]

if __name__ == "__main__":  # pragma: no cover - CLI entry
    _main()

apply_weights = _apply_weights
override_ensemble = _override_ensemble
__all__ = [*__all__, "apply_weights", "override_ensemble"]
