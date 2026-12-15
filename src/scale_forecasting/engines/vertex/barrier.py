"""Multi-VM Vertex AI GCS worker-pool synchronization barrier with per-attempt nonces."""

from __future__ import annotations

import json
import os
import re
import time
from typing import TYPE_CHECKING, Any

from ...errors import EngineError, get_logger
from .sharding import WorkerTopology

if TYPE_CHECKING:
    from ...settings import Settings

_log = get_logger(__name__)


def _barrier_attempt_nonce() -> str:
    """Per-attempt nonce preventing stale GCS barrier markers from killing retries (P0-12)."""
    raw = (
        os.environ.get("SF_VERTEX_JOB_ID")
        or os.environ.get("CLOUD_ML_JOB_ID")
        or os.environ.get("SF_GKE_JOB_UID")
        or ""
    ).strip()
    if not raw:
        return ""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_")[-48:]


def _barrier_gcs_parts(
    settings: Settings,
    run_id: str,
    barrier_id: str,
    rank: int,
    *,
    attempt_nonce: str | None = None,
) -> tuple[str, str]:
    """Return `(bucket_name, object_path)` for a worker's barrier marker in `artifact_root`."""
    root = settings.artifact_root
    if root.startswith("gs://"):
        without = root[5:]
        bucket, _, prefix = without.partition("/")
        nonce = attempt_nonce if attempt_nonce is not None else _barrier_attempt_nonce()
        seg = f"{barrier_id}/{nonce}" if nonce else barrier_id
        obj = f"{prefix.rstrip('/')}/{run_id}/_vertex_barrier/{seg}/rank_{rank}.json"
        return bucket, obj.lstrip("/")
    return "", ""


def _write_worker_barrier_marker(
    settings: Settings,
    run_id: str,
    barrier_id: str,
    topology: WorkerTopology,
    payload: dict[str, Any],
) -> None:  # pragma: no cover - live GCS I/O
    """Write this worker's completion marker JSON to GCS so rank 0 waits for all replicas."""
    bucket_name, obj_path = _barrier_gcs_parts(settings, run_id, barrier_id, topology.rank)
    if not bucket_name or not obj_path:
        return
    try:
        from google.cloud import storage

        client = storage.Client(project=settings.project_id)
        blob = client.bucket(bucket_name).blob(obj_path)
        blob.upload_from_string(
            json.dumps(payload, sort_keys=True),
            content_type="application/json",
        )
    except Exception as exc:  # noqa: BLE001 - best-effort barrier write
        _log.warning(
            "vertex barrier marker upload failed for rank=%d/%d (%s): %r",
            topology.rank,
            topology.world_size,
            barrier_id,
            exc,
        )


def _wait_for_worker_pool_barrier(
    settings: Settings,
    run_id: str,
    barrier_id: str,
    topology: WorkerTopology,
    *,
    timeout_s: float = 1800.0,
    poll_interval_s: float = 3.0,
) -> list[dict[str, Any]]:  # pragma: no cover - live GCS I/O
    """Wait on rank 0 until all secondary workers (`1 .. world_size - 1`) upload their markers.

    In Vertex AI ``CustomJob``, ``worker_pool_specs[0]`` (rank 0) is the primary replica whose
    container exit immediately terminates ``worker_pool_specs[1]`` (ranks ``1 .. world_size - 1``).
    Without this barrier, a fast model on rank 0 (e.g. ``theta``) would exit and kill a slower
    sibling model on rank 1 (e.g. ``sarimax``) before rank 1 finishes writing to BigQuery.
    """
    if not topology.is_distributed or not topology.is_primary:
        return []
    bucket_name, _ = _barrier_gcs_parts(settings, run_id, barrier_id, 0)
    if not bucket_name:
        return []

    from google.cloud import storage

    client = storage.Client(project=settings.project_id)
    bucket = client.bucket(bucket_name)
    pending_ranks = set(range(1, topology.world_size))
    collected: dict[int, dict[str, Any]] = {}
    deadline = time.monotonic() + timeout_s

    _log.info(
        "vertex barrier wait: rank 0/%d waiting for peer ranks %s (barrier_id=%s)",
        topology.world_size,
        sorted(pending_ranks),
        barrier_id,
    )
    while pending_ranks and time.monotonic() < deadline:
        for r in list(pending_ranks):
            _, obj_path = _barrier_gcs_parts(settings, run_id, barrier_id, r)
            blob = bucket.blob(obj_path)
            try:
                if blob.exists():
                    doc = json.loads(blob.download_as_text())
                    if isinstance(doc, dict):
                        collected[r] = doc
                        pending_ranks.discard(r)
                        _log.info(
                            "vertex barrier: received marker from rank %d/%d (status=%s cells=%s)",
                            r,
                            topology.world_size,
                            doc.get("status"),
                            doc.get("n_cells"),
                        )
            except Exception as exc:  # noqa: BLE001 - transient GCS read
                _log.warning("vertex barrier poll error for rank %d: %r", r, exc)
        if pending_ranks:
            time.sleep(poll_interval_s)

    if pending_ranks:
        raise EngineError(
            f"Vertex worker-pool barrier timed out after {timeout_s:.0f}s waiting for peer "
            f"rank(s) {sorted(pending_ranks)} in {barrier_id}"
        )

    for r, doc in sorted(collected.items()):
        if doc.get("error"):
            raise EngineError(
                f"Vertex worker rank {r}/{topology.world_size} failed in {barrier_id}: "
                f"{doc['error']}"
            )
    # Best-effort cleanup of barrier blobs once all peers are collected (P0-12).
    for r in range(topology.world_size):
        _, obj_path = _barrier_gcs_parts(settings, run_id, barrier_id, r)
        if obj_path:
            try:
                bucket.blob(obj_path).delete()
            except Exception as exc:  # noqa: BLE001 - best-effort cleanup
                _log.debug("vertex barrier cleanup skipped for rank %d: %r", r, exc)
    return [collected[r] for r in sorted(collected)]


def _should_use_worker_barrier(
    topology: WorkerTopology,
    *,
    manage_header: bool = True,
) -> bool:
    """True when rank 0 must block at a GCS barrier until peer workers (`1..W-1`) finish.

    - On Vertex AI ``CustomJob`` (``source == "vertex_cluster_spec"``), ``worker_pool_specs[0]``
      (rank 0) is the chief replica whose exit immediately terminates ``worker_pool_specs[1]``
      (ranks ``1..W-1``), so rank 0 must always wait for peers.
    - On Kubernetes Indexed Jobs (``source == "k8s_indexed_job"``), each pod (``0..W-1``) is
      tracked independently by the Kubernetes ``batch/v1`` ``Job`` controller until
      ``succeeded == completions``. When ``manage_header=False`` (orchestrated via ``main.run`` /
      ``gke_submit``), pods exit immediately as soon as their own model or shard finishes so GKE
      Cluster Autoscaler can scale down completed nodes while slower pods continue running.
    """
    if not topology.is_distributed:
        return False
    if topology.source in ("k8s_indexed_job", "JOB_COMPLETION_INDEX") and not manage_header:
        return False
    return topology.source in (
        "CLUSTER_SPEC",
        "JOB_COMPLETION_INDEX",
        "vertex_cluster_spec",
        "k8s_indexed_job",
    ) or bool(os.environ.get("SF_VERTEX_JOB_ID"))


barrier_gcs_parts = _barrier_gcs_parts
write_worker_barrier_marker = _write_worker_barrier_marker
wait_for_worker_pool_barrier = _wait_for_worker_pool_barrier
should_use_worker_barrier = _should_use_worker_barrier
