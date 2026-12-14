"""BigQuery-native prefix-scoped runtime probe."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, Any

from ..errors import get_logger
from ..registry.tables import bigquery_client
from .vocabulary import (
    NATIVE_FAILED,
    NATIVE_NOT_FOUND,
    NATIVE_RUNNING,
    NATIVE_SUCCEEDED,
    NATIVE_UNKNOWN,
    CancelResult,
    ProbeHandle,
    ProbeResult,
)
from .vocabulary import (
    parse_ts as _parse_ts,
)

if TYPE_CHECKING:
    from ..settings import Settings

from .spark_ray_probes import (
    PROBE_TIMEOUT_S as _PROBE_TIMEOUT_S,
)
from .spark_ray_probes import (
    cancel_failure as _cancel_failure,
)
from .spark_ray_probes import (
    short_detail as _short_detail,
)

_log = get_logger(__name__)

_BQ_MAX_JOBS_SCAN = 2000
_BQ_SCAN_SKEW = timedelta(minutes=5)


class BigQueryProbe:
    """Probe the BigQuery-native family: the run's jobs share a deterministic id *prefix*.

    A native run submits several BigQuery jobs (one per statement) whose ids all start with the
    handle's ``native_id`` prefix (``id_kind="prefix"``), so a bare ``get_job(prefix)`` 404s — we
    ``list_jobs`` in the handle's region (``all_users=True`` so a cross-principal reader still sees
    them, bounded by the job's start time + a hard ceiling) and match the prefix, then roll the
    group up (`_rollup_bigquery_states`). No matches → NOT_FOUND (``exists=False``); err → UNKNOWN.
    """

    name = "bigquery"

    def check(self, handle: ProbeHandle, *, settings: Settings) -> ProbeResult:
        if not handle.native_id or not handle.native_id.strip():
            return ProbeResult(NATIVE_UNKNOWN, exists=True, detail="missing BigQuery job_id prefix")
        try:
            client = bigquery_client(settings.project_id, location=handle.region)
            # all_users=True so a probe run by a different principal than the submitter (e.g. a
            # laptop reattaching to a run the Composer runner SA launched) still sees the jobs.
            # Bounded by the job's start time (when we have it) and a hard ceiling, so a busy
            # project's history doesn't blow the advisory time budget.
            started = _parse_ts(handle.created_at)
            min_creation_time = (started - _BQ_SCAN_SKEW) if started is not None else None
            matched = [
                job
                for job in client.list_jobs(
                    all_users=True,
                    min_creation_time=min_creation_time,
                    max_results=_BQ_MAX_JOBS_SCAN,
                    timeout=_PROBE_TIMEOUT_S,
                )
                if (job.job_id or "").startswith(handle.native_id)
            ]
            if not matched:
                return ProbeResult(
                    NATIVE_NOT_FOUND, exists=False, detail="no matching bigquery jobs"
                )
            native = _rollup_bigquery_states(matched)
            return ProbeResult(native, exists=True, telemetry={"statement_count": len(matched)})
        except Exception as exc:  # noqa: BLE001 - a probe is advisory: degrade, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return ProbeResult(NATIVE_UNKNOWN, exists=True, detail=_short_detail(exc))

    def cancel(self, handle: ProbeHandle, *, settings: Settings) -> CancelResult:
        # Guard empty native_id strictly: "".startswith("") would match and cancel up to
        # 2,000 unrelated live BigQuery jobs across all users in the project!
        if not handle.native_id or not handle.native_id.strip():
            return CancelResult(
                stopped=False,
                already_gone=False,
                detail="missing BigQuery job_id prefix; refusing project-wide cancel",
            )
        try:
            client = bigquery_client(settings.project_id, location=handle.region)
            started = _parse_ts(handle.created_at)
            min_creation_time = (started - _BQ_SCAN_SKEW) if started is not None else None
            live = [
                job
                for job in client.list_jobs(
                    all_users=True,
                    min_creation_time=min_creation_time,
                    max_results=_BQ_MAX_JOBS_SCAN,
                    timeout=_PROBE_TIMEOUT_S,
                )
                if (job.job_id or "").startswith(handle.native_id)
                and (getattr(job, "state", "") or "").upper() != "DONE"
            ]
            if not live:
                return CancelResult(
                    stopped=False, already_gone=True, detail="no live bigquery jobs"
                )
            for job in live:
                client.cancel_job(job.job_id, location=handle.region, timeout=_PROBE_TIMEOUT_S)
            return CancelResult(
                stopped=True, already_gone=False, detail=f"cancelled {len(live)} bigquery job(s)"
            )
        except Exception as exc:  # noqa: BLE001 - cancel is advisory: report failure, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return _cancel_failure(exc)


def _rollup_bigquery_states(jobs: list[Any]) -> str:
    """Collapse a BigQuery statement group (one job per statement) into one normalized state.

    Any statement still live (not ``DONE``) means the group is RUNNING; once all are terminal, a
    single ``error_result`` fails the whole group (worst-terminal-wins), else it SUCCEEDED.
    """
    any_failed = False
    for job in jobs:
        state = (getattr(job, "state", "") or "").upper()
        if state != "DONE":
            return NATIVE_RUNNING
        if getattr(job, "error_result", None):
            any_failed = True
    return NATIVE_FAILED if any_failed else NATIVE_SUCCEEDED


BQ_MAX_JOBS_SCAN = _BQ_MAX_JOBS_SCAN
BQ_SCAN_SKEW = _BQ_SCAN_SKEW
rollup_bigquery_states = _rollup_bigquery_states
