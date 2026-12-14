"""Orchestrate one run end-to-end — Spark + BigQuery-native in parallel, one run_id.

Thin backward-compatible facade over ``orchestrator``, ``cli_reports``, and ``cli``.
Public surface: ``run``, ``_main``, ``_emit_airflow``, ``_print_probe_report``,
``_print_cancel_report``, ``_print_settle_report``, ``_print_retry_report``.
"""

from __future__ import annotations

from .cli import main_cli as _cli_main
from .cli_reports import (
    emit_airflow as _emit_airflow,
)
from .cli_reports import (
    print_cancel_report as _print_cancel_report,
)
from .cli_reports import (
    print_probe_report as _print_probe_report,
)
from .cli_reports import (
    print_retry_report as _print_retry_report,
)
from .cli_reports import (
    print_settle_report as _print_settle_report,
)
from .orchestrator import log_console_summary as _log_console_summary
from .orchestrator import run

__all__ = [
    "_emit_airflow",
    "_log_console_summary",
    "_main",
    "_print_cancel_report",
    "_print_probe_report",
    "_print_retry_report",
    "_print_settle_report",
    "run",
]


def _main(argv: list[str] | None = None) -> None:
    """CLI entrypoint forwarding module-level hook bindings so monkeypatches apply cleanly."""
    _cli_main(
        argv,
        run_fn=run,
        emit_airflow_fn=_emit_airflow,
        print_probe_report_fn=_print_probe_report,
        print_cancel_report_fn=_print_cancel_report,
        print_settle_report_fn=_print_settle_report,
        print_retry_report_fn=_print_retry_report,
    )


if __name__ == "__main__":  # pragma: no cover - CLI entry
    _main()
