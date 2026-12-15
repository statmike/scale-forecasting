"""Per-cell and panel execution subpackage shared identically across all runtimes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from ..backtest import backtest_cell
from ..features import build_future_features
from ..hardware import visible_device
from ..profiling.process_probes import peak_gpu_bytes as _probe_peak_gpu_bytes
from .cell_context import (
    backtest_outcome,
    model_context,
    worker_id,
)
from .cell_context import (
    collect_diagnostics as _collect_diagnostics,  # noqa: F401
)
from .cell_context import (
    collect_explanations as _collect_explanations,  # noqa: F401
)
from .cell_context import (
    compute_engine as _compute_engine,  # noqa: F401
)
from .cell_context import (
    intraop_threads as _intraop_threads,  # noqa: F401
)
from .cell_context import (
    process_rss_bytes as _process_rss_bytes,  # noqa: F401
)
from .cell_context import (
    require_device as _require_device_impl,
)
from .cell_context import (
    resolve_device as _resolve_device,  # noqa: F401
)
from .cell_runner import resolve_params as _resolve_params  # noqa: F401
from .cell_runner import run_cell as _run_cell_impl
from .cell_types import (
    ERROR_CLASSES,  # noqa: F401
    CellResult,
    classify_error,
    hpo_scoring_basis,
    rollup_metrics,
)
from .cell_types import (
    empty_predictions as _empty_predictions,  # noqa: F401
)
from .panel_runner import is_panel_model
from .panel_runner import run_panel as _run_panel_impl

if TYPE_CHECKING:
    from ..config_schema import RunConfig

_model_context = model_context
_worker_id = worker_id
_backtest_outcome = backtest_outcome
_gpu_probe_useful: bool | None = None


def _peak_gpu_bytes() -> int | None:
    """Peak CUDA bytes allocated by this process, cached when no GPU is present."""
    global _gpu_probe_useful
    if _gpu_probe_useful is False:
        return None
    peak = _probe_peak_gpu_bytes()
    _gpu_probe_useful = peak is not None
    return peak


def _require_device(device: str, family: str, engine: str) -> None:
    """Verify a requested GPU device is actually visible on this worker."""
    _require_device_impl(
        device,
        family,
        engine,
        peak_gpu_fn=_peak_gpu_bytes,
        visible_device_fn=visible_device,
    )


def run_cell(
    series: pd.DataFrame | str,
    model_name: str | pd.DataFrame,
    cfg: RunConfig | str,
    params: dict[str, Any] | RunConfig | None = None,
    _extra_params: dict[str, Any] | None = None,
    *,
    future_df: pd.DataFrame | None = None,
    cold_start_donor_pool: Any | None = None,
) -> CellResult:
    """Execute one ``(series, model)`` cell identically on every runtime."""
    return _run_cell_impl(
        series,
        model_name,
        cfg,
        params,
        _extra_params,
        future_df=future_df,
        cold_start_donor_pool=cold_start_donor_pool,
        _peak_gpu_fn=_peak_gpu_bytes,
        _visible_device_fn=visible_device,
        _backtest_cell_fn=backtest_cell,
        _build_future_features_fn=build_future_features,
    )


def run_panel(
    panel_df: pd.DataFrame,
    model_name: str,
    cfg: RunConfig,
    params: dict[str, Any] | None = None,
    *,
    future_df: pd.DataFrame | None = None,
) -> list[CellResult]:
    """Execute one global, hybrid, or similarity-clustered panel model."""
    return _run_panel_impl(
        panel_df,
        model_name,
        cfg,
        params,
        future_df=future_df,
        _peak_gpu_fn=_peak_gpu_bytes,
        _visible_device_fn=visible_device,
    )


__all__ = [
    "CellResult",
    "backtest_outcome",
    "classify_error",
    "hpo_scoring_basis",
    "is_panel_model",
    "model_context",
    "rollup_metrics",
    "run_cell",
    "run_panel",
    "worker_id",
]
