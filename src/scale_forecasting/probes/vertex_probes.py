"""Vertex AI CustomJob and Vertex AutoML PipelineJob runtime probes."""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ..batch_telemetry import platform_phases
from ..errors import get_logger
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

if TYPE_CHECKING:
    from ..settings import Settings

from .spark_ray_probes import (
    BATCH_TERMINAL as _BATCH_TERMINAL,
)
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

_VERTEX_CUSTOM_JOB_STATES = MappingProxyType(
    {
        "JOB_STATE_QUEUED": NATIVE_RUNNING,
        "JOB_STATE_PENDING": NATIVE_RUNNING,
        "JOB_STATE_RUNNING": NATIVE_RUNNING,
        "JOB_STATE_CANCELLING": NATIVE_RUNNING,
        "JOB_STATE_PAUSED": NATIVE_RUNNING,
        "JOB_STATE_UPDATING": NATIVE_RUNNING,
        "JOB_STATE_SUCCEEDED": NATIVE_SUCCEEDED,
        "JOB_STATE_FAILED": NATIVE_FAILED,
        "JOB_STATE_CANCELLED": NATIVE_FAILED,
        "JOB_STATE_EXPIRED": NATIVE_FAILED,
        "JOB_STATE_PARTIALLY_SUCCEEDED": NATIVE_FAILED,
    }
)

# Vertex AI ``PipelineJob`` ``PipelineState``.
_VERTEX_PIPELINE_STATES = MappingProxyType(
    {
        "PIPELINE_STATE_QUEUED": NATIVE_RUNNING,
        "PIPELINE_STATE_PENDING": NATIVE_RUNNING,
        "PIPELINE_STATE_RUNNING": NATIVE_RUNNING,
        "PIPELINE_STATE_CANCELLING": NATIVE_RUNNING,
        "PIPELINE_STATE_PAUSED": NATIVE_RUNNING,
        "PIPELINE_STATE_SUCCEEDED": NATIVE_SUCCEEDED,
        "PIPELINE_STATE_FAILED": NATIVE_FAILED,
        "PIPELINE_STATE_CANCELLED": NATIVE_FAILED,
    }
)


class VertexProbe:
    """Probe a Vertex AI ``CustomJob`` via ``JobServiceClient``.

    Before stamp-back (or during ``_attempt_free_of_taken_ids``), ``handle.native_id`` is the
    deterministic ``display_name`` (``sf-r-...``); after stamp-back, ``handle.native_id`` (and
    ``handle.resource_name``) is the server-assigned ``projects/.../locations/.../customJobs/...``
    resource name. ``_resolve_custom_job`` handles both: a full resource name is fetched directly
    via ``get_custom_job``, while a ``display_name`` is resolved via ``list_custom_jobs``.
    """

    name = "vertex"

    @staticmethod
    def _resolve_custom_job(client: Any, handle: ProbeHandle, settings: Settings) -> Any:
        from google.api_core.exceptions import NotFound

        target = handle.resource_name or handle.native_id
        if not target:
            raise NotFound("vertex custom job id not yet assigned")
        if target.startswith("projects/"):
            return client.get_custom_job(name=target, timeout=_PROBE_TIMEOUT_S)
        region = handle.region or settings.region
        parent = f"projects/{settings.project_id}/locations/{region}"
        matches = list(
            client.list_custom_jobs(
                request={"parent": parent, "filter": f'display_name="{target}"'},
                timeout=_PROBE_TIMEOUT_S,
            )
        )
        if not matches:
            raise NotFound("vertex custom job not found")
        return matches[0]

    def check(self, handle: ProbeHandle, *, settings: Settings) -> ProbeResult:
        try:
            from google.api_core.exceptions import NotFound

            from ..batch_telemetry import platform_phases
            from ..vertex_submit import job_client as _job_client

            region = handle.region or settings.region
            client = _job_client(region)
            try:
                job = self._resolve_custom_job(client, handle, settings)
            except NotFound:
                return ProbeResult(
                    NATIVE_NOT_FOUND, exists=False, detail="vertex custom job not found"
                )
            state = getattr(job, "state", None)
            state_name = getattr(state, "name", str(state))
            native = _VERTEX_CUSTOM_JOB_STATES.get(state_name, NATIVE_UNKNOWN)
            error = getattr(job, "error", None)
            detail = getattr(error, "message", "") or "" if error else ""
            # The same provision / execute split the Spark probe carries, from the CustomJob's own
            # three moments; `start_time` is unset until Vertex has placed the workers.
            phases = platform_phases(
                getattr(job, "create_time", None),
                getattr(job, "start_time", None),
                getattr(job, "end_time", None),
            )
            return ProbeResult(native, exists=True, detail=detail, telemetry=phases)
        except Exception as exc:  # noqa: BLE001 - a probe is advisory: degrade, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return ProbeResult(NATIVE_UNKNOWN, exists=True, detail=_short_detail(exc))

    def cancel(self, handle: ProbeHandle, *, settings: Settings) -> CancelResult:
        try:
            from google.api_core.exceptions import NotFound

            from ..vertex_submit import job_client as _job_client

            region = handle.region or settings.region
            client = _job_client(region)
            try:
                job = self._resolve_custom_job(client, handle, settings)
            except NotFound:
                return CancelResult(
                    stopped=False, already_gone=True, detail="vertex custom job already gone"
                )
            state_name = getattr(getattr(job, "state", None), "name", "")
            norm_state = _VERTEX_CUSTOM_JOB_STATES.get(state_name, NATIVE_UNKNOWN)
            if norm_state in _BATCH_TERMINAL:
                return CancelResult(
                    stopped=False,
                    already_gone=True,
                    detail=f"vertex custom job already {state_name.lower()}",
                    already_completed=(norm_state == NATIVE_SUCCEEDED),
                    already_failed=(norm_state == NATIVE_FAILED),
                )
            try:
                client.cancel_custom_job(name=job.name, timeout=_PROBE_TIMEOUT_S)
            except NotFound:
                return CancelResult(
                    stopped=False, already_gone=True, detail="vertex custom job already gone"
                )
            return CancelResult(
                stopped=True, already_gone=False, detail="vertex custom job cancel issued"
            )
        except Exception as exc:  # noqa: BLE001 - cancel is advisory: report failure, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return _cancel_failure(exc)


class VertexAutoMLProbe:
    """Probe a Vertex AI AutoML / Tabular Workflow ``PipelineJob`` via ``PipelineServiceClient``."""

    name = "vertex_automl"

    @staticmethod
    def _resolve_pipeline_jobs(client: Any, handle: ProbeHandle, settings: Settings) -> list[Any]:
        from google.api_core.exceptions import NotFound

        target = handle.resource_name or handle.native_id
        if not target:
            raise NotFound("vertex automl pipeline job id not yet assigned")
        region = handle.region or settings.region
        parent = f"projects/{settings.project_id}/locations/{region}"
        if target.startswith("projects/"):
            if "/pipelineJobs/" in target:
                return [client.get_pipeline_job(name=target, timeout=_PROBE_TIMEOUT_S)]
            raise NotFound("vertex automl pipeline job not found")

        # Try exact pipelineJob name first, then prefix match on display_name.
        with_exact_name = f"{parent}/pipelineJobs/{target}"
        try:
            return [client.get_pipeline_job(name=with_exact_name, timeout=_PROBE_TIMEOUT_S)]
        except NotFound as exc:
            _log.debug("Exact pipelineJob lookup missed (%s); falling back to prefix list", exc)

        matches = [
            job
            for job in client.list_pipeline_jobs(
                request={"parent": parent},
                timeout=_PROBE_TIMEOUT_S,
            )
            if (getattr(job, "display_name", "") or "").startswith(target)
            or (getattr(job, "name", "") or "").rsplit("/", 1)[-1].startswith(target)
        ]
        if not matches:
            raise NotFound("vertex automl pipeline job not found")
        return matches

    def check(self, handle: ProbeHandle, *, settings: Settings) -> ProbeResult:
        try:
            from google.api_core.exceptions import NotFound

            from ..automl_submit import pipeline_client as _pipeline_client

            region = handle.region or settings.region
            client = _pipeline_client(region)
            try:
                jobs = self._resolve_pipeline_jobs(client, handle, settings)
            except NotFound:
                return ProbeResult(
                    NATIVE_NOT_FOUND,
                    exists=False,
                    detail="vertex automl pipeline job not found",
                )

            any_failed = False
            any_running = False
            any_unknown = False
            detail = ""
            for job in jobs:
                state = getattr(job, "state", None)
                state_name = getattr(state, "name", str(state))
                norm = _VERTEX_PIPELINE_STATES.get(state_name, NATIVE_UNKNOWN)
                if norm == NATIVE_RUNNING:
                    any_running = True
                elif norm == NATIVE_FAILED:
                    any_failed = True
                    error = getattr(job, "error", None)
                    detail = getattr(error, "message", "") or detail if error else detail
                elif norm == NATIVE_UNKNOWN:
                    any_unknown = True
            first_job = jobs[0] if jobs else None
            telem: dict[str, Any] = {}
            if first_job is not None:
                c_t = getattr(first_job, "create_time", None) or handle.created_at
                s_t = getattr(first_job, "start_time", None)
                e_t = getattr(first_job, "end_time", None)
                if any(x is not None for x in (c_t, s_t, e_t)):
                    phases = platform_phases(c_t, s_t, e_t)
                    if any(v is not None for v in phases.values()):
                        telem = phases
            if any_running:
                return ProbeResult(NATIVE_RUNNING, exists=True, detail=detail, telemetry=telem)
            if any_failed:
                return ProbeResult(NATIVE_FAILED, exists=True, detail=detail, telemetry=telem)
            if any_unknown:
                return ProbeResult(
                    NATIVE_UNKNOWN,
                    exists=True,
                    detail=detail or "unmapped vertex automl pipeline state",
                    telemetry=telem,
                )
            return ProbeResult(NATIVE_SUCCEEDED, exists=True, detail=detail, telemetry=telem)
        except Exception as exc:  # noqa: BLE001 - a probe is advisory: degrade, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return ProbeResult(NATIVE_UNKNOWN, exists=True, detail=_short_detail(exc))

    def cancel(self, handle: ProbeHandle, *, settings: Settings) -> CancelResult:
        try:
            from google.api_core.exceptions import NotFound

            from ..automl_submit import pipeline_client as _pipeline_client

            region = handle.region or settings.region
            client = _pipeline_client(region)
            try:
                jobs = self._resolve_pipeline_jobs(client, handle, settings)
            except NotFound:
                return CancelResult(
                    stopped=False,
                    already_gone=True,
                    detail="vertex automl pipeline job already gone",
                )
            live = [
                job
                for job in jobs
                if _VERTEX_PIPELINE_STATES.get(
                    getattr(getattr(job, "state", None), "name", ""), NATIVE_UNKNOWN
                )
                not in _BATCH_TERMINAL
            ]
            if not live:
                states = [
                    _VERTEX_PIPELINE_STATES.get(
                        getattr(getattr(job, "state", None), "name", ""), NATIVE_UNKNOWN
                    )
                    for job in jobs
                ]
                return CancelResult(
                    stopped=False,
                    already_gone=True,
                    detail="vertex automl pipeline job already terminal",
                    already_completed=(bool(states) and all(s == NATIVE_SUCCEEDED for s in states)),
                    already_failed=any(s == NATIVE_FAILED for s in states),
                )
            for job in live:
                client.cancel_pipeline_job(name=job.name, timeout=_PROBE_TIMEOUT_S)
            return CancelResult(
                stopped=True,
                already_gone=False,
                detail=f"cancelled {len(live)} vertex automl pipeline job(s)",
            )
        except Exception as exc:  # noqa: BLE001 - cancel is advisory: report failure, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return _cancel_failure(exc)


VERTEX_CUSTOM_JOB_STATES = _VERTEX_CUSTOM_JOB_STATES
VERTEX_PIPELINE_STATES = _VERTEX_PIPELINE_STATES
