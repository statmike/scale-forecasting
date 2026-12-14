"""Dataproc Spark and Ray runtime probes and shared probe helpers."""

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


_log = get_logger(__name__)

_PROBE_TIMEOUT_S = 20.0

# BigQuery's per-run jobs share an id prefix, but a bare list_jobs walks the whole project history.
# Bound the scan by the job's start time (see `ProbeHandle.created_at`, minus a skew margin) and a
# hard ceiling, so a probe of a busy project stays within its advisory time budget instead of paging
# through unrelated history.


_SPARK_BATCH_STATES = MappingProxyType(
    {
        "PENDING": NATIVE_RUNNING,
        "RUNNING": NATIVE_RUNNING,
        "CANCELLING": NATIVE_RUNNING,
        "SUCCEEDED": NATIVE_SUCCEEDED,
        "FAILED": NATIVE_FAILED,
        "CANCELLED": NATIVE_FAILED,
    }
)

# The batch states past which there is nothing left to stop. Read by `_cancel_serverless` so a
# batch that finished between the plan read and the cancel is reported as gone, not as a failure.
_BATCH_TERMINAL = frozenset({NATIVE_SUCCEEDED, NATIVE_FAILED})

# Dataproc **cluster** ``JobStatus.State``. DONE is the only success; ERROR / CANCELLED /
# ATTEMPT_FAILURE are non-success terminals; everything pre-terminal is RUNNING.
_SPARK_CLUSTER_STATES = MappingProxyType(
    {
        "PENDING": NATIVE_RUNNING,
        "SETUP_DONE": NATIVE_RUNNING,
        "RUNNING": NATIVE_RUNNING,
        "CANCEL_PENDING": NATIVE_RUNNING,
        "CANCEL_STARTED": NATIVE_RUNNING,
        "DONE": NATIVE_SUCCEEDED,
        "ERROR": NATIVE_FAILED,
        "CANCELLED": NATIVE_FAILED,
        "ATTEMPT_FAILURE": NATIVE_FAILED,
    }
)

# Ray Jobs API ``JobStatus``. STOPPED (a job stopped before completing) is a non-success terminal.
_RAY_JOB_STATES = MappingProxyType(
    {
        "PENDING": NATIVE_RUNNING,
        "RUNNING": NATIVE_RUNNING,
        "SUCCEEDED": NATIVE_SUCCEEDED,
        "FAILED": NATIVE_FAILED,
        "STOPPED": NATIVE_FAILED,
    }
)


def _short_detail(exc: Exception) -> str:
    """A concise, scannable degrade reason — the exception type + its first message line,
    truncated — so the probe table shows an actionable hint, not a multi-line repr/traceback."""
    first = (str(exc).strip().splitlines() or [""])[0]
    return f"{type(exc).__name__}: {first}"[:160] if first else type(exc).__name__


def _cancel_failure(exc: Exception) -> CancelResult:
    """Map a swallowed cancel exception to a failed `vocabulary.CancelResult`, with an IAM hint.

    A `PermissionDenied` (or any error whose message names a missing permission) is the common
    enterprise case — a read-only *probe-reader* principal trying to *cancel* without the
    *job-canceller* role (§9 of the runtime-probe design). We translate it to an actionable
    one-liner rather than surfacing a raw stack trace; every other error degrades to a
    `_short_detail` summary. Either way ``stopped=already_gone=False`` so the caller does not
    finalize the registry to CANCELLED."""
    from google.api_core.exceptions import Forbidden, PermissionDenied

    if isinstance(exc, PermissionDenied | Forbidden):
        return CancelResult(
            stopped=False,
            already_gone=False,
            detail="permission denied — cancel needs the job-canceller role "
            "(dataproc.batches.delete / dataproc.jobs.cancel / aiplatform.customJobs.cancel "
            "/ bigquery.jobs.update / Ray stop)",
        )
    return CancelResult(stopped=False, already_gone=False, detail=_short_detail(exc))


class SparkProbe:
    """Probe a Dataproc Spark job — a Serverless batch xor a cluster job, by ``handle.spark_mode``.

    Serverless reuses `batch_telemetry._batch_client` + ``get_batch`` (with
    `batch_telemetry.extract_job_telemetry`
    for the usage overlay); cluster reuses `cluster_telemetry.get_cluster_job`, the non-blocking
    read. A missing batch/job (``NotFound``) is NOT_FOUND (``exists=False``); any other error
    degrades to UNKNOWN.
    """

    name = "spark"

    def check(self, handle: ProbeHandle, *, settings: Settings) -> ProbeResult:
        if handle.spark_mode == "cluster":
            return self._check_cluster(handle, settings=settings)
        return self._check_serverless(handle, settings=settings)

    def _check_serverless(self, handle: ProbeHandle, *, settings: Settings) -> ProbeResult:
        try:
            from google.api_core.exceptions import NotFound

            from ..batch_telemetry import batch_client as _batch_client
            from ..batch_telemetry import extract_job_telemetry

            client = _batch_client(handle.region)
            parent = f"projects/{settings.project_id}/locations/{handle.region}"
            try:
                batch = client.get_batch(
                    name=f"{parent}/batches/{handle.native_id}", timeout=_PROBE_TIMEOUT_S
                )
            except NotFound:
                return ProbeResult(NATIVE_NOT_FOUND, exists=False, detail="batch not found")
            state = getattr(batch, "state", None)
            state_name = getattr(state, "name", str(state))
            native = _SPARK_BATCH_STATES.get(state_name, NATIVE_UNKNOWN)
            detail = getattr(batch, "state_message", "") or ""
            return ProbeResult(
                native, exists=True, detail=detail, telemetry=extract_job_telemetry(batch)
            )
        except Exception as exc:  # noqa: BLE001 - a probe is advisory: degrade, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return ProbeResult(NATIVE_UNKNOWN, exists=True, detail=_short_detail(exc))

    def _check_cluster(self, handle: ProbeHandle, *, settings: Settings) -> ProbeResult:
        # An empty id used to be the normal state of a cluster row for the whole launch window,
        # because the path let Dataproc name the job and only stamped the id back afterwards. It
        # names its own job now (`cluster_submit.build_job`), so a handle written by
        # `job_launch.launch_family_job` always carries one and the read below is reachable during
        # the provisioning window — which is the window that matters, since that is where a killed
        # launcher leaves a row behind.
        #
        # The guard stays for the rows that predate the change and for any caller that builds a
        # handle by hand. Without an id we cannot address the job, and UNKNOWN is the honest answer:
        # a probe must never assert an id it does not truly have. Note what that costs, and why it
        # was worth removing from the common path — UNKNOWN is a permanent refusal by design, so a
        # row that lands here never ages into anything a repair verb will accept.
        if not handle.native_id:
            return ProbeResult(
                NATIVE_UNKNOWN, exists=True, detail="cluster job id not yet assigned"
            )
        try:
            from google.api_core.exceptions import NotFound

            from ..cluster_telemetry import get_cluster_job

            try:
                state_name, detail = get_cluster_job(
                    handle.region, handle.native_id, settings=settings, timeout=_PROBE_TIMEOUT_S
                )
            except NotFound:
                return ProbeResult(NATIVE_NOT_FOUND, exists=False, detail="cluster job not found")
            native = _SPARK_CLUSTER_STATES.get(state_name, NATIVE_UNKNOWN)
            return ProbeResult(native, exists=True, detail=detail)
        except Exception as exc:  # noqa: BLE001 - a probe is advisory: degrade, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return ProbeResult(NATIVE_UNKNOWN, exists=True, detail=_short_detail(exc))

    def cancel(self, handle: ProbeHandle, *, settings: Settings) -> CancelResult:
        if handle.spark_mode == "cluster":
            return self._cancel_cluster(handle, settings=settings)
        return self._cancel_serverless(handle, settings=settings)

    def _cancel_serverless(self, handle: ProbeHandle, *, settings: Settings) -> CancelResult:
        # Stopping a Serverless batch means cancelling the *long-running operation* that created it,
        # not touching the batch resource. There is no `cancel_batch` RPC — `BatchControllerClient`
        # offers only create/get/list/delete, and REST `.../batches/{id}:cancel` is a 404 — so what
        # `gcloud dataproc batches cancel` really does is POST `operations/{id}:cancel` against the
        # operation the batch names in its own `operation` field. Deleting instead, as this did
        # until 2026-09-11, is wrong in both directions: a live batch refuses it outright ("Cannot
        # delete non-terminal batch", so cancel could never stop anything) and a finished one would
        # be destroyed along with the telemetry the registry still reads from it.
        try:
            from google.api_core.exceptions import NotFound

            from ..batch_telemetry import batch_client as _batch_client

            client = _batch_client(handle.region)
            parent = f"projects/{settings.project_id}/locations/{handle.region}"
            try:
                batch = client.get_batch(
                    name=f"{parent}/batches/{handle.native_id}", timeout=_PROBE_TIMEOUT_S
                )
            except NotFound:
                return CancelResult(stopped=False, already_gone=True, detail="batch already gone")

            # The plan layer filters terminal families out before we get here, but a batch can
            # finish in the gap between that read and this one. Nothing to stop → already_gone,
            # which the caller reads as an effective cancel.
            state_name = getattr(getattr(batch, "state", None), "name", "")
            norm_state = _SPARK_BATCH_STATES.get(state_name, NATIVE_UNKNOWN)
            if norm_state in _BATCH_TERMINAL:
                return CancelResult(
                    stopped=False,
                    already_gone=True,
                    detail=f"batch already {state_name.lower()}",
                    already_completed=(norm_state == NATIVE_SUCCEEDED),
                    already_failed=(norm_state == NATIVE_FAILED),
                )

            operation = getattr(batch, "operation", "") or ""
            if not operation:
                # The service stamps `operation` when it accepts the batch; it is empty only in the
                # sliver before that lands, where there is no running work to stop yet.
                return CancelResult(
                    stopped=False, already_gone=False, detail="batch operation not yet assigned"
                )
            try:
                client.transport.operations_client.cancel_operation(
                    name=operation, timeout=_PROBE_TIMEOUT_S
                )
            except NotFound:
                return CancelResult(
                    stopped=False, already_gone=True, detail="batch operation already gone"
                )
            return CancelResult(stopped=True, already_gone=False, detail="batch cancel issued")
        except Exception as exc:  # noqa: BLE001 - cancel is advisory: report failure, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return _cancel_failure(exc)

    def _cancel_cluster(self, handle: ProbeHandle, *, settings: Settings) -> CancelResult:
        if not handle.native_id:
            # No server-assigned id yet (launch window) → nothing addressable to cancel.
            return CancelResult(
                stopped=False, already_gone=False, detail="cluster job id not yet assigned"
            )
        try:
            from google.api_core.exceptions import NotFound

            from ..cluster_telemetry import cancel_cluster_job

            try:
                cancel_cluster_job(
                    handle.region, handle.native_id, settings=settings, timeout=_PROBE_TIMEOUT_S
                )
            except NotFound:
                return CancelResult(
                    stopped=False, already_gone=True, detail="cluster job already gone"
                )
            return CancelResult(stopped=True, already_gone=False, detail="cluster job cancelled")
        except Exception as exc:  # noqa: BLE001 - cancel is advisory: report failure, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return _cancel_failure(exc)


class RayProbe:
    """Probe a Ray-on-Vertex job via its cluster's persistent-resource path.

    Checks the cluster first (`ray_cluster._get_cluster`): a gone cluster (``NotFound``) is
    NOT_FOUND (``exists=False``, "cluster torn down") — and short-circuits before the dashboard
    connect, which would otherwise retry through its warm-up budget against a dead endpoint. When
    the cluster is alive it reuses `ray_jobs._connect_job_client` + ``get_job_status`` (and
    ``get_job_info`` for the failure message). Errors degrade to UNKNOWN, with one exception below.

    **A living cluster that has no such job is NOT_FOUND, not UNKNOWN,** and the distinction is the
    difference between a hole that heals and one that never does. A launcher killed while its
    cluster provisions leaves the cluster up — so the "torn down" arm cannot fire — and a job id
    that was never submitted, so the dashboard 404s. Read as UNKNOWN that is a permanent refusal:
    the run header stays RUNNING because no verb may close it, and the reaper keeps sparing the
    cluster *because* the header says RUNNING. Read as NOT_FOUND (`ray_jobs._is_job_absent_error`,
    which demands two independent markers before it will say so) the existing ladder runs on its
    own: LOST past the startup grace → ``settle`` writes FAILED → ``close-runs`` closes the header
    → the reaper collects the cluster. Nothing about the verdict set changes; the adapter simply
    stops calling a fact an uncertainty.

    **`_init_vertex` first, always.** ``vertex_ray.get_ray_cluster`` takes no project or location —
    it reads the SDK's global config, which a probe process has never set. The launching process
    happens to have pinned it while creating the cluster, so this is invisible in-process and fails
    out-of-process, which is the only way a probe is ever actually run: the regional endpoint is
    unset, Vertex answers 404, and the ``except`` below turns a knowable state into UNKNOWN. Found
    live 2026-09-02 — the same call went 404 → ``RUNNING`` with nothing changed but the init.
    The handle's own region is used, not ``settings.region``, because a cluster may have hopped.
    """

    name = "ray"

    def check(self, handle: ProbeHandle, *, settings: Settings) -> ProbeResult:
        try:
            from google.api_core.exceptions import NotFound

            from ..ray_cluster import get_cluster as _get_cluster
            from ..ray_cluster import init_vertex as _init_vertex
            from ..ray_jobs import connect_job_client as _connect_job_client
            from ..ray_jobs import is_job_absent_error as _is_job_absent_error

            resource_name = handle.resource_name
            if not resource_name:
                # No persistent-resource path → can't address the cluster; can't tell live state.
                return ProbeResult(
                    NATIVE_UNKNOWN, exists=True, detail="handle missing resource_name"
                )
            _init_vertex(settings, handle.region or settings.region)
            try:
                cluster = _get_cluster(resource_name)
            except NotFound:
                return ProbeResult(NATIVE_NOT_FOUND, exists=False, detail="ray cluster torn down")
            client = _connect_job_client(resource_name)
            try:
                status = str(client.get_job_status(handle.native_id))
            except Exception as exc:  # noqa: BLE001 - one shape is a verdict, the rest degrade
                _log.debug("Handled fallback exception in %s: %s", __name__, exc)
                if not _is_job_absent_error(exc):
                    return ProbeResult(NATIVE_UNKNOWN, exists=True, detail=_short_detail(exc))
                return ProbeResult(
                    NATIVE_NOT_FOUND, exists=False, detail="cluster alive; ray job not on it"
                )
            native = _RAY_JOB_STATES.get(status, NATIVE_UNKNOWN)
            detail = ""
            telem: dict[str, Any] = {}
            try:
                info = client.get_job_info(handle.native_id)
                detail = getattr(info, "message", None) or ""
                start_t = getattr(info, "start_time", None)
                end_t = getattr(info, "end_time", None)
                create_t = getattr(cluster, "create_time", None) or handle.created_at or start_t
                if start_t is not None or end_t is not None:
                    phases = platform_phases(create_t, start_t, end_t)
                    if any(v is not None for v in phases.values()):
                        telem = phases
            except Exception as exc:  # noqa: BLE001 - job-info is a best-effort enrichment, not the state
                _log.debug("Ray job_info telemetry enrichment skipped: %s", exc)
            return ProbeResult(native, exists=True, detail=detail, telemetry=telem)
        except Exception as exc:  # noqa: BLE001 - a probe is advisory: degrade, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return ProbeResult(NATIVE_UNKNOWN, exists=True, detail=_short_detail(exc))

    def cancel(self, handle: ProbeHandle, *, settings: Settings) -> CancelResult:
        try:
            from google.api_core.exceptions import NotFound

            from ..ray_cluster import get_cluster as _get_cluster
            from ..ray_cluster import init_vertex as _init_vertex
            from ..ray_jobs import connect_job_client as _connect_job_client

            resource_name = handle.resource_name
            if not resource_name:
                return CancelResult(
                    stopped=False, already_gone=False, detail="handle missing resource_name"
                )
            # Same reason as `check` — without this the SDK has no regional endpoint out-of-process,
            # and a cancel that cannot reach the cluster reports failure instead of stopping a job.
            _init_vertex(settings, handle.region or settings.region)
            try:
                _get_cluster(resource_name)
            except NotFound:
                # The cluster is gone → the job is not running; nothing to stop (§4.1 NOT_FOUND).
                return CancelResult(
                    stopped=False, already_gone=True, detail="ray cluster already torn down"
                )
            client = _connect_job_client(resource_name)
            client.stop_job(handle.native_id)
            return CancelResult(stopped=True, already_gone=False, detail="ray job stop issued")
        except Exception as exc:  # noqa: BLE001 - cancel is advisory: report failure, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return _cancel_failure(exc)


PROBE_TIMEOUT_S = _PROBE_TIMEOUT_S
SPARK_BATCH_STATES = _SPARK_BATCH_STATES
BATCH_TERMINAL = _BATCH_TERMINAL
SPARK_CLUSTER_STATES = _SPARK_CLUSTER_STATES
RAY_JOB_STATES = _RAY_JOB_STATES
short_detail = _short_detail
cancel_failure = _cancel_failure
