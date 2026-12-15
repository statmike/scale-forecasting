"""CLI demo runner for ``python -m scale_forecasting.report`` (Layer-6 leaf).

Isolates the ``playground.bakeoff`` import above both ``report.exporter`` and
``playground``, permanently severing SCC #8.
"""

from __future__ import annotations

import argparse

from .exporter import export_report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: ``python -m scale_forecasting.report --out report.html``."""
    parser = argparse.ArgumentParser(
        prog="python -m scale_forecasting.report",
        description="Generate a self-contained HTML Forecaster Workbench report.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output .html file path.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["naive_seasonal", "theta", "holtwinters"],
        help="Models to include when running an offline bake-off report.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=14,
        help="Forecast horizon for offline bake-off report.",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=2,
        help="Backtest folds for offline bake-off report.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Also write a companion .json summary payload next to --out.",
    )
    args = parser.parse_args(argv)

    from ..playground import bakeoff

    bo = bakeoff(models=list(args.models), horizon=int(args.horizon), n_folds=int(args.n_folds))
    written = export_report(bo, args.out, write_json=bool(args.json))
    print(f"Wrote interactive HTML report to {written}")
    return 0
