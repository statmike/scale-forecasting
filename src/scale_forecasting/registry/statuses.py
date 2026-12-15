"""Canonical run and job status sets shared across registry and reaper modules (Layer-0 leaf)."""

from __future__ import annotations

LIVE_STATUSES: frozenset[str] = frozenset({"RUNNING", "PENDING", "AWAITING_CAPACITY", "STAGED"})
TERMINAL_JOB_STATUSES: frozenset[str] = frozenset({"COMPLETED", "FAILED", "PARTIAL", "CANCELLED"})
