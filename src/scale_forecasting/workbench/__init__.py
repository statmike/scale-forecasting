"""Unified analytical, prescriptive, and reporting workbench mixins."""

from __future__ import annotations

from .diagnostics_mixin import WorkbenchDiagnosticsMixin
from .optimization_mixin import WorkbenchOptimizationMixin
from .playground_commercial import PlaygroundWorkbenchMixin
from .prescriptive_mixin import WorkbenchPrescriptiveMixin
from .reporting_mixin import WorkbenchReportingMixin


class WorkbenchMixin(
    WorkbenchDiagnosticsMixin,
    WorkbenchPrescriptiveMixin,
    WorkbenchOptimizationMixin,
    WorkbenchReportingMixin,
    PlaygroundWorkbenchMixin,
):
    """Composed enterprise workbench mixin attached to "
    ":class:`~scale_forecasting.sdk.Forecaster`."""


__all__ = [
    "PlaygroundWorkbenchMixin",
    "WorkbenchDiagnosticsMixin",
    "WorkbenchMixin",
    "WorkbenchOptimizationMixin",
    "WorkbenchPrescriptiveMixin",
    "WorkbenchReportingMixin",
]
