"""Measured compute profiling — what one cell of a model family actually costs.

Exports duration estimation lazily via PEP 562 ``__getattr__`` so importing
lightweight leaves like ``profiling.process_probes`` or ``profiling.numeric``
never pulls ``numpy``, ``pandas``, or the model registry at import time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .duration import (
        DurationCalibration,
        DurationEstimate,
        FamilyDurationBreakdown,
        calibrate_duration_from_frames,
        calibrate_duration_from_registry,
        predict_run_duration,
    )

__all__ = [
    "DurationCalibration",
    "DurationEstimate",
    "FamilyDurationBreakdown",
    "calibrate_duration_from_frames",
    "calibrate_duration_from_registry",
    "predict_run_duration",
]

_DURATION_EXPORTS = frozenset(__all__)


def __getattr__(name: str) -> Any:
    """Resolve duration-predictor exports lazily on first attribute access."""
    if name in _DURATION_EXPORTS:
        from . import duration

        return getattr(duration, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
