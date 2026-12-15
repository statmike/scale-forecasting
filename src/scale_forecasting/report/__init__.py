"""Self-contained interactive HTML/JSON Forecaster Workbench report subpackage.

Exports ``build_report_payload``, ``render_html_report``, and ``export_report``
eagerly with zero dependency on ``playground``, and resolves ``main`` lazily via
PEP 562 ``__getattr__`` so ``from scale_forecasting.report import main`` stays
backward-compatible without pulling ``playground`` into the exporter layer.
"""

from __future__ import annotations

from typing import Any

from .exporter import export_report
from .extractors import (
    ReportableTarget,
)
from .extractors import (
    build_explorer_series_map as _build_explorer_series_map,  # noqa: F401
)
from .extractors import (
    clean_json_val as _clean_json_val,  # noqa: F401
)
from .extractors import (
    df_to_records as _df_to_records,  # noqa: F401
)
from .extractors import (
    extract_target_frames as _extract_target_frames,  # noqa: F401
)
from .html_renderer import (
    html_table as _html_table,  # noqa: F401
)
from .html_renderer import (
    render_html_report,
)
from .html_renderer import (
    script_safe_json as _script_safe_json,  # noqa: F401
)
from .payload import build_report_payload
from .svg_charts import render_decay_svg as _render_decay_svg  # noqa: F401
from .svg_charts import render_fva_svg as _render_fva_svg  # noqa: F401

__all__ = [
    "ReportableTarget",
    "build_report_payload",
    "export_report",
    "main",
    "render_html_report",
]


def __getattr__(name: str) -> Any:
    """Resolve CLI ``main`` lazily to keep ``report`` strictly below ``playground``."""
    if name == "main":
        from .cli import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
