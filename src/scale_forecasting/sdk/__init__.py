"""Python SDK for scale-forecasting: ``Forecaster``, ``Registry``, and structured result types."""

from __future__ import annotations

import time as time

from ..workbench import WorkbenchMixin
from .contracts import (
    TERMINAL_STATUSES as _TERMINAL_STATUSES,
)
from .contracts import (
    TRACE_COLUMNS as _TRACE_COLUMNS,
)
from .contracts import (
    DryRunResult,
    JobTrace,
    ModelResult,
    RunResult,
)
from .contracts import (
    class_or_instance_method as _class_or_instance_method,
)
from .forecaster_auto import ForecasterAutoMixin
from .forecaster_lifecycle import ForecasterLifecycleMixin
from .forecaster_results import ForecasterResultsMixin
from .frames import (
    build_best_params_frame,
    build_explain_frame,
    build_trace_frame,
    build_variant_matrix_frame,
    plot_trace,
)
from .frames import (
    duration_s as _duration_s,
)
from .registry_client import Registry


class Forecaster(
    ForecasterAutoMixin,
    ForecasterLifecycleMixin,
    ForecasterResultsMixin,
    WorkbenchMixin,
):
    """One config, one run, one handle — the primary Python SDK entrypoint for scale-forecasting."""


Registry._forecaster_cls = Forecaster


__all__ = [
    "_TERMINAL_STATUSES",
    "_TRACE_COLUMNS",
    "DryRunResult",
    "Forecaster",
    "JobTrace",
    "ModelResult",
    "Registry",
    "RunResult",
    "_class_or_instance_method",
    "_duration_s",
    "build_best_params_frame",
    "build_explain_frame",
    "build_trace_frame",
    "build_variant_matrix_frame",
    "plot_trace",
]
