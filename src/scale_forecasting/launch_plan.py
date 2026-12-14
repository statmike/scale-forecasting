"""Offline run planning, feasibility analysis, and artifact staging — thin facade."""

from __future__ import annotations

from .planning.command_assembly import assemble_commands as _assemble_commands
from .planning.command_assembly import emit_idempotency as _emit_idempotency
from .planning.command_assembly import emit_plan as _emit_plan
from .planning.command_assembly import lock_profile_source
from .planning.feasibility import append_feasibility_cost_lines as _append_feasibility_cost_lines
from .planning.feasibility import (
    dry_run_source_bytes,
    feasibility_lines,
    feasibility_report,
    plan_run,
    preflight_short_series,
    read_series_lengths,
)
from .planning.feasibility import file_emitted_rows as _file_emitted_rows
from .planning.feasibility import nodes_with_submit_attempts as _nodes_with_submit_attempts
from .planning.plan_types import Idempotency, LaunchPlan
from .planning.plan_types import RunPlan as _RunPlan
from .planning.plan_types import check_idempotency as _check_idempotency
from .planning.plan_types import needs_batch_infra as _needs_batch_infra
from .planning.plan_types import plan as _plan
from .planning.plan_types import resolve_infra as _resolve_infra
from .planning.plan_types import template_uris as _template_uris
from .planning.stage_orchestrator import manifest_dict as _manifest_dict
from .planning.stage_orchestrator import resolve_settings, stage_run

__all__ = [
    "Idempotency",
    "LaunchPlan",
    "_RunPlan",
    "_append_feasibility_cost_lines",
    "_assemble_commands",
    "_check_idempotency",
    "_emit_idempotency",
    "_emit_plan",
    "_file_emitted_rows",
    "_manifest_dict",
    "_needs_batch_infra",
    "_nodes_with_submit_attempts",
    "_plan",
    "_resolve_infra",
    "_template_uris",
    "dry_run_source_bytes",
    "feasibility_lines",
    "feasibility_report",
    "lock_profile_source",
    "plan_run",
    "preflight_short_series",
    "read_series_lengths",
    "resolve_settings",
    "stage_run",
]
