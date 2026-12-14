"""Backward-compatible facade for BigQuery registry operator verbs.

Re-exports all lifecycle, audit, teardown, backup, and borrowing verbs from
``registry.{statuses,doctor,drop_run,close_runs,orphans,backup,borrowing,ops_cli}``
and ``registry.header.all_header_statuses`` with zero circular imports.
"""

from __future__ import annotations

from .backup import EXPORT_FORMATS, export, render_export_sql, render_snapshot_sql, snapshot
from .borrowing import (
    BorrowedModelSource,
    borrow_model_results,
    find_reusable_models,
    match_reusable_models,
    record_borrowed_family_job,
    render_borrow_model_sql,
)
from .close_runs import (
    CloseCandidate,
    ClosePlan,
    close_runs,
    format_close_plan,
    plan_close_runs,
    roll_up_against_plan,
    roll_up_job_statuses,
)
from .doctor import DoctorReport, TableStat, doctor, format_doctor, human_bytes, init
from .drop_run import (
    DropPlan,
    blocking_runs,
    drop_run,
    format_plan,
    plan_drop_run,
    render_delete_rows,
)
from .header import all_header_statuses
from .ops_cli import run_ops_cli
from .orphans import SweepPlan, plan_sweep_orphans, sweep_orphans
from .statuses import LIVE_STATUSES
from .statuses import TERMINAL_JOB_STATUSES as _TERMINAL_JOB_STATUSES  # noqa: F401

__all__ = [
    "EXPORT_FORMATS",
    "LIVE_STATUSES",
    "BorrowedModelSource",
    "CloseCandidate",
    "ClosePlan",
    "DoctorReport",
    "DropPlan",
    "SweepPlan",
    "TableStat",
    "all_header_statuses",
    "blocking_runs",
    "borrow_model_results",
    "close_runs",
    "doctor",
    "drop_run",
    "export",
    "find_reusable_models",
    "format_close_plan",
    "format_doctor",
    "format_plan",
    "human_bytes",
    "init",
    "main",
    "match_reusable_models",
    "plan_close_runs",
    "plan_drop_run",
    "plan_sweep_orphans",
    "record_borrowed_family_job",
    "render_borrow_model_sql",
    "render_delete_rows",
    "render_export_sql",
    "render_snapshot_sql",
    "roll_up_against_plan",
    "roll_up_job_statuses",
    "snapshot",
    "sweep_orphans",
]


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint delegating through module-level verb bindings."""
    run_ops_cli(
        argv,
        handlers={
            "init": init,
            "doctor": doctor,
            "format_doctor": format_doctor,
            "close_runs": close_runs,
            "drop_run": drop_run,
            "sweep_orphans": sweep_orphans,
            "snapshot": snapshot,
            "export": export,
        },
    )


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    main()
