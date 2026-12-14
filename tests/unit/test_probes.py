"""Offline tests for the runtime-probe seam (``scale_forecasting.probes``).

`ProbeHandle` is the coordinate blob captured at launch, written under
``run_jobs.job_telemetry.$.probe_handle``, and parsed back out of a ``v_run_jobs`` row; the first
block pins its serialization round-trip and defensive parse. `RuntimeProbe` / `SparkProbe` /
`RayProbe` / `BigQueryProbe` are the read seam that consumes a handle and returns a normalized
`ProbeResult`; the second block stubs each runtime's lazily-imported client factory so nothing
touches GCP, and pins the native→normalized state maps, the NOT_FOUND (`exists=False`) path, and the
degrade-to-UNKNOWN-never-raise contract.
"""

from __future__ import annotations

import json
import types
from datetime import UTC, datetime
from typing import Any

import pytest

from scale_forecasting.capacity import AWAITING_CAPACITY
from scale_forecasting.errors import ConfigError
from scale_forecasting.probes.cancel import (
    CancelOutcome,
    _assemble_cancel_plan,
    _build_cancel_audit,
    _cancel_steps,
    _roll_header_after_cancel,
)
from scale_forecasting.probes.reconcile import (
    _assemble_probe_report,
    _has_submitted_handle,
    _is_abandoned_wait,
    _is_stale,
    _narrow_to_job,
    _probe_targets,
)
from scale_forecasting.probes.runtimes import (
    _BQ_MAX_JOBS_SCAN,
    BigQueryProbe,
    RayProbe,
    SparkProbe,
    get_probe,
)
from scale_forecasting.probes.vocabulary import (
    NATIVE_FAILED,
    NATIVE_NOT_FOUND,
    NATIVE_RUNNING,
    NATIVE_SUCCEEDED,
    NATIVE_UNKNOWN,
    VERDICT_ABANDONED_WAIT,
    VERDICT_LIKELY_COMPLETED,
    VERDICT_LOST,
    VERDICT_RUNNING,
    VERDICT_STALE_REGISTRY,
    VERDICT_TRUST_REGISTRY,
    VERDICT_UNKNOWN,
    ProbeHandle,
    ProbeResult,
)
from scale_forecasting.review import FamilyProgress, RunProgress
from scale_forecasting.settings import Settings

_SETTINGS = Settings(
    project_id="proj-x",
    connection="proj-x.us-central1.conn",
    warehouse_uri="gs://bkt/warehouse",
)


def test_to_blob_spark_serverless_round_trips() -> None:
    handle = ProbeHandle(
        "spark",
        native_id="sf-run-abc-statistical-a1",
        region="us-central1",
        spark_mode="serverless",
    )
    blob = handle.to_blob()
    assert blob == {
        "runtime": "spark",
        "native_id": "sf-run-abc-statistical-a1",
        "region": "us-central1",
        "id_kind": "exact",
        "spark_mode": "serverless",
    }
    # A round-trip through the parse rebuilds the same handle.
    assert ProbeHandle.from_job_row({"probe_handle": blob}) == handle


def test_to_blob_ray_round_trips_with_resource_name() -> None:
    handle = ProbeHandle(
        "ray",
        native_id="job-1",
        region="us-west1",
        resource_name="projects/p/locations/us-west1/persistentResources/c",
    )
    blob = handle.to_blob()
    assert blob["resource_name"] == "projects/p/locations/us-west1/persistentResources/c"
    assert "spark_mode" not in blob  # omitted when None
    assert ProbeHandle.from_job_row({"probe_handle": blob}) == handle


def test_to_blob_bigquery_carries_prefix_id_kind() -> None:
    handle = ProbeHandle(
        "bigquery", native_id="sf-run-abc-native-a1-", region="us", id_kind="prefix"
    )
    blob = handle.to_blob()
    assert blob["id_kind"] == "prefix"
    # BigQuery has neither a spark mode nor a resource path.
    assert "spark_mode" not in blob
    assert "resource_name" not in blob


def test_to_blob_omits_none_spark_mode_and_resource_name() -> None:
    blob = ProbeHandle("ray", native_id="j", region="us-central1").to_blob()
    assert set(blob) == {"runtime", "native_id", "region", "id_kind"}


def test_from_job_row_parses_json_string_blob() -> None:
    # v_run_jobs projects the handle as a JSON_QUERY string; from_job_row parses it.
    raw = json.dumps(
        {"runtime": "ray", "native_id": "j", "region": "us-west1", "resource_name": "rn"}
    )
    handle = ProbeHandle.from_job_row({"probe_handle": raw})
    assert handle == ProbeHandle("ray", native_id="j", region="us-west1", resource_name="rn")


def test_from_job_row_parses_already_parsed_dict() -> None:
    blob = {"runtime": "spark", "native_id": "b1", "region": "us-central1", "spark_mode": "cluster"}
    handle = ProbeHandle.from_job_row({"probe_handle": blob})
    assert handle == ProbeHandle(
        "spark", native_id="b1", region="us-central1", spark_mode="cluster"
    )


def test_from_job_row_missing_handle_returns_none() -> None:
    assert ProbeHandle.from_job_row({}) is None  # pre-feature run: no column
    assert ProbeHandle.from_job_row({"probe_handle": None}) is None


def test_from_job_row_malformed_blob_returns_none() -> None:
    # Missing a required key → degrade to None (registry-only) rather than raise.
    assert ProbeHandle.from_job_row({"probe_handle": {"runtime": "spark"}}) is None
    # A non-mapping blob → None (the .get on a list would raise KeyError/TypeError path).
    assert ProbeHandle.from_job_row({"probe_handle": json.dumps(["not", "a", "dict"])}) is None


# --- get_probe registry --------------------------------------------------------


def test_get_probe_maps_runtime_to_implementation() -> None:
    assert isinstance(get_probe("spark"), SparkProbe)
    assert isinstance(get_probe("ray"), RayProbe)
    assert isinstance(get_probe("bigquery"), BigQueryProbe)


def test_get_probe_unknown_runtime_raises() -> None:
    with pytest.raises(ConfigError, match="no runtime probe"):
        get_probe("nope")


# --- SparkProbe: Serverless batch ----------------------------------------------


class _FakeBatch:
    """A minimal Dataproc ``Batch`` stand-in: only the fields the probe + telemetry reader touch.

    ``operation`` is the long-running operation the service stamps on the batch when it accepts it.
    Cancel reads it and stops *that*, so it has to be here for the cancel path to be exercised.
    """

    def __init__(
        self,
        state_name: str,
        message: str = "",
        operation: str = "projects/p/regions/us-central1/operations/op-1",
    ) -> None:
        self.state = types.SimpleNamespace(name=state_name)
        self.state_message = message
        self.operation = operation


class _FakeOperationsClient:
    def __init__(self, exc: Exception | None = None) -> None:
        self._exc = exc
        self.cancelled: list[str] = []

    def cancel_operation(self, *, name: str, timeout: float | None = None) -> None:
        del timeout
        if self._exc is not None:
            raise self._exc
        self.cancelled.append(name)


class _FakeBatchClient:
    def __init__(
        self,
        batch: _FakeBatch | None = None,
        exc: Exception | None = None,
        cancel_exc: Exception | None = None,
    ) -> None:
        self._batch = batch
        self._exc = exc
        self.seen: dict[str, Any] = {}
        self.deleted = False
        self.operations_client = _FakeOperationsClient(cancel_exc)
        self.transport = types.SimpleNamespace(operations_client=self.operations_client)

    def get_batch(self, *, name: str, timeout: float) -> _FakeBatch:
        self.seen["name"] = name
        self.seen["timeout"] = timeout
        if self._exc is not None:
            raise self._exc
        assert self._batch is not None
        return self._batch

    def delete_batch(self, *, name: str, timeout: float) -> None:
        self.seen["delete_name"] = name
        self.seen["delete_timeout"] = timeout
        if self._exc is not None:
            raise self._exc
        self.deleted = True


def _serverless_handle() -> ProbeHandle:
    return ProbeHandle(
        "spark",
        native_id="sf-run-abc-statistical-a1",
        region="us-central1",
        spark_mode="serverless",
    )


def _patch_batch_client(monkeypatch: pytest.MonkeyPatch, client: _FakeBatchClient) -> None:
    import scale_forecasting.batch_telemetry as telemetry_mod

    monkeypatch.setattr(telemetry_mod, "_batch_client", lambda region: client)


@pytest.mark.parametrize(
    ("state_name", "expected"),
    [
        ("PENDING", NATIVE_RUNNING),
        ("RUNNING", NATIVE_RUNNING),
        ("CANCELLING", NATIVE_RUNNING),
        ("SUCCEEDED", NATIVE_SUCCEEDED),
        ("FAILED", NATIVE_FAILED),
        ("CANCELLED", NATIVE_FAILED),
        ("STATE_UNSPECIFIED", NATIVE_UNKNOWN),  # unrecognized → UNKNOWN, never a raise
    ],
)
def test_spark_serverless_maps_batch_state(
    monkeypatch: pytest.MonkeyPatch, state_name: str, expected: str
) -> None:
    client = _FakeBatchClient(batch=_FakeBatch(state_name, message="hi"))
    _patch_batch_client(monkeypatch, client)

    result = SparkProbe().check(_serverless_handle(), settings=_SETTINGS)

    assert result.native_state == expected
    assert result.exists is True
    # The probe addresses the batch by its regional resource name and caps the call with a timeout.
    assert client.seen["name"] == (
        "projects/proj-x/locations/us-central1/batches/sf-run-abc-statistical-a1"
    )
    assert client.seen["timeout"] > 0


def test_spark_serverless_not_found_sets_exists_false(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.api_core.exceptions import NotFound

    _patch_batch_client(monkeypatch, _FakeBatchClient(exc=NotFound("gone")))

    result = SparkProbe().check(_serverless_handle(), settings=_SETTINGS)

    assert result.native_state == NATIVE_NOT_FOUND
    assert result.exists is False


def test_spark_serverless_error_degrades_to_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    # Any non-NotFound error (auth, transport) degrades to UNKNOWN — a probe never raises.
    _patch_batch_client(monkeypatch, _FakeBatchClient(exc=RuntimeError("boom")))

    result = SparkProbe().check(_serverless_handle(), settings=_SETTINGS)

    assert result.native_state == NATIVE_UNKNOWN
    assert result.exists is True
    assert "boom" in result.detail


# --- SparkProbe: cluster job ---------------------------------------------------


def _cluster_handle() -> ProbeHandle:
    return ProbeHandle(
        "spark", native_id="real-dataproc-job-id", region="us-west1", spark_mode="cluster"
    )


@pytest.mark.parametrize(
    ("state_name", "expected"),
    [
        ("PENDING", NATIVE_RUNNING),
        ("SETUP_DONE", NATIVE_RUNNING),
        ("RUNNING", NATIVE_RUNNING),
        ("DONE", NATIVE_SUCCEEDED),
        ("ERROR", NATIVE_FAILED),
        ("CANCELLED", NATIVE_FAILED),
        ("ATTEMPT_FAILURE", NATIVE_FAILED),
        ("STATE_UNSPECIFIED", NATIVE_UNKNOWN),
    ],
)
def test_spark_cluster_maps_job_state(
    monkeypatch: pytest.MonkeyPatch, state_name: str, expected: str
) -> None:
    import scale_forecasting.cluster_telemetry as telemetry_mod

    seen: dict[str, Any] = {}

    def _fake_get_cluster_job(region: str, job_id: str, **kw: Any) -> tuple[str, str]:
        seen["region"] = region
        seen["job_id"] = job_id
        seen["timeout"] = kw.get("timeout")
        return state_name, "detail-msg"

    monkeypatch.setattr(telemetry_mod, "get_cluster_job", _fake_get_cluster_job)

    result = SparkProbe().check(_cluster_handle(), settings=_SETTINGS)

    assert result.native_state == expected
    assert result.exists is True
    assert seen == {
        "region": "us-west1",
        "job_id": "real-dataproc-job-id",
        "timeout": pytest.approx(20.0),
    }


def test_spark_cluster_not_found_sets_exists_false(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.api_core.exceptions import NotFound

    import scale_forecasting.cluster_telemetry as telemetry_mod

    def _raise(*a: Any, **kw: Any) -> tuple[str, str]:
        raise NotFound("no such job")

    monkeypatch.setattr(telemetry_mod, "get_cluster_job", _raise)

    result = SparkProbe().check(_cluster_handle(), settings=_SETTINGS)

    assert result.native_state == NATIVE_NOT_FOUND
    assert result.exists is False


def test_spark_cluster_error_degrades_to_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    import scale_forecasting.cluster_telemetry as telemetry_mod

    def _raise(*a: Any, **kw: Any) -> tuple[str, str]:
        raise RuntimeError("transport down")

    monkeypatch.setattr(telemetry_mod, "get_cluster_job", _raise)

    result = SparkProbe().check(_cluster_handle(), settings=_SETTINGS)

    assert result.native_state == NATIVE_UNKNOWN
    assert result.exists is True


def test_spark_cluster_empty_native_id_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    # A launch writes an id now, so this is the legacy row and the hand-built handle rather than
    # the launch window. The behaviour still holds: the probe must NOT call get_cluster_job("")
    # (that would 404 → a false NOT_FOUND/LOST); it reports UNKNOWN(exists=True) without any I/O.
    import scale_forecasting.cluster_telemetry as telemetry_mod

    def _must_not_call(*a: Any, **kw: Any) -> tuple[str, str]:
        raise AssertionError("get_cluster_job must not be called for an empty native_id")

    monkeypatch.setattr(telemetry_mod, "get_cluster_job", _must_not_call)
    handle = ProbeHandle("spark", native_id="", region="us-west1", spark_mode="cluster")

    result = SparkProbe().check(handle, settings=_SETTINGS)

    assert result.native_state == NATIVE_UNKNOWN
    assert result.exists is True
    assert "not yet assigned" in result.detail


def test_a_cluster_job_that_was_never_submitted_reads_not_found_not_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Signature 4: a launcher killed while its Dataproc cluster was still provisioning.

    The distinction this pins is the whole repair. ``UNKNOWN`` never ages into anything — it is a
    permanent refusal, by design, so a verb that saw it could never close the header and the row
    stayed stranded. ``NOT_FOUND`` ages: past the startup grace the reconciler calls it ``LOST``,
    settle writes FAILED/RUNTIME_LOST, and close-runs releases the header.

    Which of the two words comes back used to depend on whether the submit call had returned yet,
    because the id only existed in the response. Now the launch writes the id it is about to submit
    under, so the probe addresses a real job name during the provisioning window and Dataproc's own
    ``NotFound`` is the answer.
    """
    from google.api_core.exceptions import NotFound

    import scale_forecasting.cluster_telemetry as telemetry_mod
    from scale_forecasting.registry.ids import dataproc_job_id, make_job_key

    def _raise(*a: Any, **kw: Any) -> tuple[str, str]:
        raise NotFound("Not found: Job projects/proj-x/regions/us-west1/jobs/...")

    monkeypatch.setattr(telemetry_mod, "get_cluster_job", _raise)
    launch_written = ProbeHandle(
        "spark",
        native_id=dataproc_job_id(make_job_key("run-abc", "statistical", 1)),
        region="us-west1",
        spark_mode="cluster",
    )

    result = SparkProbe().check(launch_written, settings=_SETTINGS)

    assert result.native_state == NATIVE_NOT_FOUND
    assert result.exists is False


# --- RayProbe ------------------------------------------------------------------


class _FakeRayJobClient:
    def __init__(self, status: str, message: str = "") -> None:
        self._status = status
        self._message = message
        self.stopped_id: str | None = None

    def get_job_status(self, job_id: str) -> str:
        return self._status

    def get_job_info(self, job_id: str) -> Any:
        return types.SimpleNamespace(message=self._message)

    def stop_job(self, job_id: str) -> bool:
        self.stopped_id = job_id
        return True


def _ray_handle() -> ProbeHandle:
    return ProbeHandle(
        "ray",
        native_id="job-1",
        region="us-west1",
        resource_name="projects/p/locations/us-west1/persistentResources/c",
    )


def _patch_ray(
    monkeypatch: pytest.MonkeyPatch,
    *,
    client: _FakeRayJobClient | None = None,
    cluster_exc: Exception | None = None,
) -> list[Any]:
    """Stub the Vertex calls and return the trace of what the probe did, in order.

    The trace exists for one reason: ``vertex_ray.get_ray_cluster`` reads the SDK's *global*
    project/location, so the probe must pin them with `_init_vertex` first. Nothing about the
    return value of a stubbed `_get_cluster` can show whether that happened — only the order can.
    """
    import scale_forecasting.ray_cluster as ray_cluster
    import scale_forecasting.ray_jobs as ray_jobs

    trace: list[Any] = []

    def _get_cluster(resource_name: str) -> Any:
        trace.append(("get_cluster", resource_name))
        if cluster_exc is not None:
            raise cluster_exc
        return types.SimpleNamespace(name=resource_name)

    def _init_vertex(settings: Any, region: str) -> None:
        trace.append(("init", region))

    monkeypatch.setattr(ray_cluster, "_get_cluster", _get_cluster)
    monkeypatch.setattr(ray_cluster, "_init_vertex", _init_vertex)
    if client is not None:
        monkeypatch.setattr(ray_jobs, "_connect_job_client", lambda rn: client)
    return trace


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("PENDING", NATIVE_RUNNING),
        ("RUNNING", NATIVE_RUNNING),
        ("SUCCEEDED", NATIVE_SUCCEEDED),
        ("FAILED", NATIVE_FAILED),
        ("STOPPED", NATIVE_FAILED),
        ("WEIRD", NATIVE_UNKNOWN),
    ],
)
def test_ray_maps_job_status(monkeypatch: pytest.MonkeyPatch, status: str, expected: str) -> None:
    _patch_ray(monkeypatch, client=_FakeRayJobClient(status, message="driver msg"))

    result = RayProbe().check(_ray_handle(), settings=_SETTINGS)

    assert result.native_state == expected
    assert result.exists is True
    if expected == NATIVE_FAILED:
        assert result.detail == "driver msg"


def test_ray_cluster_gone_is_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.api_core.exceptions import NotFound

    _patch_ray(monkeypatch, cluster_exc=NotFound("cluster gone"))

    result = RayProbe().check(_ray_handle(), settings=_SETTINGS)

    assert result.native_state == NATIVE_NOT_FOUND
    assert result.exists is False


def test_ray_missing_resource_name_is_unknown() -> None:
    # A handle with no persistent-resource path can't address the cluster → UNKNOWN, not a crash.
    handle = ProbeHandle("ray", native_id="job-1", region="us-west1")
    result = RayProbe().check(handle, settings=_SETTINGS)
    assert result.native_state == NATIVE_UNKNOWN
    assert result.exists is True


def test_ray_connect_error_degrades_to_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    import scale_forecasting.ray_jobs as ray_jobs

    _patch_ray(monkeypatch)

    def _boom(rn: str) -> Any:
        raise RuntimeError("dashboard 524")

    monkeypatch.setattr(ray_jobs, "_connect_job_client", _boom)

    result = RayProbe().check(_ray_handle(), settings=_SETTINGS)

    assert result.native_state == NATIVE_UNKNOWN
    assert result.exists is True


class _RaisingRayJobClient:
    """A reachable dashboard that fails the status call — the shape both tests below turn on."""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def get_job_status(self, job_id: str) -> str:
        raise self._exc


def test_ray_a_living_cluster_with_no_such_job_is_not_found_not_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The provisioning-death signature, and the whole reason this arm exists.

    Kill a launcher while its Ray cluster provisions and the cluster survives — it is the orphan —
    so the "cluster torn down" arm cannot fire, and the job id it was about to submit is one the
    dashboard has never heard of. Degrading that to UNKNOWN is a permanent refusal: the header
    stays RUNNING because no verb may close it, and the reaper keeps sparing the cluster *because*
    the header says RUNNING. NOT_FOUND ages into LOST and the existing repair ladder runs itself.
    """
    exc = RuntimeError("Request failed with status code 404: Job job-1 does not exist.")
    _patch_ray(monkeypatch, client=_RaisingRayJobClient(exc))

    result = RayProbe().check(_ray_handle(), settings=_SETTINGS)

    assert result.native_state == NATIVE_NOT_FOUND
    assert result.exists is False
    assert "not on it" in result.detail  # distinguishable from the torn-down cluster's detail


def test_ray_a_status_call_that_merely_fails_still_degrades_to_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The boundary the arm above must not cross. A transport fault says we could not see, and a
    # probe that read that as absence would let `settle` write FAILED over a running job.
    _patch_ray(monkeypatch, client=_RaisingRayJobClient(RuntimeError("504 Gateway Timeout")))

    result = RayProbe().check(_ray_handle(), settings=_SETTINGS)

    assert result.native_state == NATIVE_UNKNOWN
    assert result.exists is True


def test_ray_pins_the_sdk_to_the_handles_region_before_reading_the_cluster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A probe runs out-of-process, where the Vertex SDK has never been initialized. Without the
    # pin, `get_ray_cluster` resolves against no regional endpoint, Vertex answers 404, and the
    # probe's catch-all turns a knowable RUNNING into UNKNOWN. Observed live 2026-09-02.
    trace = _patch_ray(monkeypatch, client=_FakeRayJobClient("RUNNING"))

    RayProbe().check(_ray_handle(), settings=_SETTINGS)

    # The handle's region, not settings.region — a cluster may have hopped on a capacity stockout.
    assert trace == [("init", "us-west1"), ("get_cluster", _ray_handle().resource_name)]


def test_ray_cancel_pins_the_sdk_before_reading_the_cluster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same failure, worse consequence: an unreachable cluster makes cancel report "could not stop"
    # while the job keeps running and billing.
    client = _FakeRayJobClient("RUNNING")
    trace = _patch_ray(monkeypatch, client=client)

    result = RayProbe().cancel(_ray_handle(), settings=_SETTINGS)

    assert trace[0] == ("init", "us-west1")
    assert result.stopped is True
    assert client.stopped_id == "job-1"


# --- BigQueryProbe -------------------------------------------------------------


class _FakeBqJob:
    def __init__(self, job_id: str, state: str, error_result: Any = None) -> None:
        self.job_id = job_id
        self.state = state
        self.error_result = error_result


class _FakeBqClient:
    def __init__(self, jobs: list[_FakeBqJob]) -> None:
        self._jobs = jobs
        self.seen: dict[str, Any] = {}
        self.cancelled: list[str] = []

    def list_jobs(self, **kwargs: Any) -> list[_FakeBqJob]:
        self.seen.update(kwargs)
        return self._jobs

    def cancel_job(self, job_id: str, *, location: str, timeout: float | None = None) -> None:
        self.cancelled.append(job_id)
        self.seen["cancel_location"] = location


def _bq_handle() -> ProbeHandle:
    return ProbeHandle("bigquery", native_id="sf-run-abc-native-a1-", region="us", id_kind="prefix")


def _patch_bq(monkeypatch: pytest.MonkeyPatch, client: _FakeBqClient) -> None:
    from google.cloud import bigquery

    monkeypatch.setattr(bigquery, "Client", lambda project, location: client)


def test_bigquery_all_statements_done_is_succeeded(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeBqClient(
        [
            _FakeBqJob("sf-run-abc-native-a1-0", "DONE"),
            _FakeBqJob("sf-run-abc-native-a1-1", "DONE"),
            _FakeBqJob("other-run-xyz", "RUNNING"),  # different prefix → excluded
        ]
    )
    _patch_bq(monkeypatch, client)

    result = BigQueryProbe().check(_bq_handle(), settings=_SETTINGS)

    assert result.native_state == NATIVE_SUCCEEDED
    assert result.exists is True
    assert result.telemetry["statement_count"] == 2  # only the two prefix matches
    assert client.seen["timeout"] > 0
    # Cross-principal-visible + bounded: a probe from a non-submitter principal still sees the jobs,
    # and the scan is capped so a busy project's history can't blow the advisory time budget.
    assert client.seen["all_users"] is True
    assert client.seen["max_results"] == _BQ_MAX_JOBS_SCAN


def test_bigquery_any_live_statement_is_running(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_bq(
        monkeypatch,
        _FakeBqClient(
            [
                _FakeBqJob("sf-run-abc-native-a1-0", "DONE"),
                _FakeBqJob("sf-run-abc-native-a1-1", "RUNNING"),
            ]
        ),
    )

    result = BigQueryProbe().check(_bq_handle(), settings=_SETTINGS)

    assert result.native_state == NATIVE_RUNNING


def test_bigquery_one_failed_statement_fails_the_group(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_bq(
        monkeypatch,
        _FakeBqClient(
            [
                _FakeBqJob("sf-run-abc-native-a1-0", "DONE"),
                _FakeBqJob("sf-run-abc-native-a1-1", "DONE", error_result={"reason": "invalid"}),
            ]
        ),
    )

    result = BigQueryProbe().check(_bq_handle(), settings=_SETTINGS)

    assert result.native_state == NATIVE_FAILED


def test_bigquery_no_matching_jobs_is_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_bq(monkeypatch, _FakeBqClient([_FakeBqJob("some-other-job", "DONE")]))

    result = BigQueryProbe().check(_bq_handle(), settings=_SETTINGS)

    assert result.native_state == NATIVE_NOT_FOUND
    assert result.exists is False


def test_bigquery_scan_lower_bounded_by_handle_created_at(monkeypatch: pytest.MonkeyPatch) -> None:
    # created_at (hydrated from the row) lower-bounds the history scan, minus a skew margin; a
    # handle without it (non-BQ / pre-feature) passes min_creation_time=None (fall back to the cap).
    from datetime import UTC, datetime

    started = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    handle = ProbeHandle(
        "bigquery",
        native_id="sf-run-abc-native-a1-",
        region="us",
        id_kind="prefix",
        created_at=started,
    )
    client = _FakeBqClient([_FakeBqJob("sf-run-abc-native-a1-0", "DONE")])
    _patch_bq(monkeypatch, client)

    BigQueryProbe().check(handle, settings=_SETTINGS)
    assert client.seen["min_creation_time"] < started  # skewed slightly earlier for clock drift

    bare = _FakeBqClient([_FakeBqJob("sf-run-abc-native-a1-0", "DONE")])
    _patch_bq(monkeypatch, bare)
    BigQueryProbe().check(_bq_handle(), settings=_SETTINGS)  # no created_at
    assert bare.seen["min_creation_time"] is None


def test_bigquery_error_degrades_to_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.cloud import bigquery

    def _boom(project: str, location: str) -> Any:
        raise RuntimeError("bq down")

    monkeypatch.setattr(bigquery, "Client", _boom)

    result = BigQueryProbe().check(_bq_handle(), settings=_SETTINGS)

    assert result.native_state == NATIVE_UNKNOWN
    assert result.exists is True


# --- P3: staleness (_is_stale) ------------------------------------------------
#
# _is_stale marks the end of a RUNNING job's startup grace: only a RUNNING family whose
# `quiet_seconds` exceeds the threshold is stale (a vanished stale job is LOST; a young one is
# still-starting -> UNKNOWN). Every non-RUNNING status is never stale, and a family with no
# parseable timestamp (quiet_seconds None) declines rather than raising.
#
# The *age* itself is derived once by `review._assemble_progress` (row parsing, latest-signal-wins
# and the unparseable case are tested there) so the monitor's reported quiet time and the probe's
# escalation decision can never disagree; what is tested here is the threshold.

_NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


def _quiet(status: str | None, quiet_seconds: float | None) -> FamilyProgress:
    """A `FamilyProgress` carrying only what `_is_stale` reads: status + quiet time."""
    return _fp("statistical", status, quiet_seconds=quiet_seconds)


def test_is_stale_fresh_running_is_not_stale() -> None:
    assert _is_stale(_quiet("RUNNING", 30.0), None) is False


def test_is_stale_old_running_is_stale() -> None:
    assert _is_stale(_quiet("RUNNING", 3600.0), None) is True


def test_is_stale_respects_explicit_threshold() -> None:
    fp = _quiet("RUNNING", 120.0)
    assert _is_stale(fp, 60.0) is True
    assert _is_stale(fp, 600.0) is False


def test_is_stale_terminal_family_is_never_stale() -> None:
    # An old COMPLETED family must never escalate - this preserves the terminal short-circuit.
    assert _is_stale(_quiet("COMPLETED", 7 * 86400.0), None) is False


def test_is_stale_unknown_quiet_time_is_not_stale() -> None:
    # No job row, or timestamps that did not parse: no evidence of silence, so no escalation.
    assert _is_stale(_quiet("RUNNING", None), None) is False
    assert _is_stale(_quiet(None, None), None) is False


def test_an_emitted_row_gets_the_same_startup_grace_as_a_running_one() -> None:
    """Both statuses are written before the thing they describe exists on the platform — a RUNNING
    row before the submit returns, an EMITTED row before anybody pastes the command — so both need
    a grace period before "the runtime has no such job" means anything. Without this the settle arm
    for a never-run command would be unreachable: the verdict would stay UNKNOWN forever."""
    assert _is_stale(_quiet("EMITTED", 30.0), None) is False
    assert _is_stale(_quiet("EMITTED", 3600.0), None) is True


def test_a_capacity_wait_is_still_never_stale() -> None:
    # It keeps its own, far longer clock (`_is_abandoned_wait`); sharing this one would fail a
    # legitimate multi-hour GPU wait as if its job had vanished.
    assert _is_stale(_quiet("AWAITING_CAPACITY", 7 * 3600.0), None) is False


# --- P3: reconciliation matrix (_assemble_probe_report) -----------------------
#
# One test per row of the §4 verdict matrix over a single family, plus the terminal short-circuit,
# the never-launched fall-through, and the run-wide disagreement roll-up. Pure — no cloud.


def _fp(
    family: str,
    status: str | None,
    *,
    runtime: str | None = "spark",
    n_done: int = 0,
    n_expected: int | None = None,
    quiet_seconds: float | None = None,
) -> FamilyProgress:
    """A minimal `FamilyProgress` carrying only the fields the reconciliation reads."""
    return FamilyProgress(
        family=family,
        runtime=runtime,
        hardware="cpu",
        status=status,
        models=("m1",),
        n_expected=n_expected,
        n_done=n_done,
        fraction=None,
        avg_fit_seconds=None,
        runtime_seconds=None,
        quiet_seconds=quiet_seconds,
    )


def _progress(*families: FamilyProgress, status: str | None = "RUNNING") -> RunProgress:
    return RunProgress(
        run_id="sf-run-abc",
        status=status,
        n_series=None,
        families=tuple(families),
        n_done=sum(f.n_done for f in families),
        n_expected=None,
        fraction=None,
    )


def _only(report: Any) -> Any:
    assert len(report.families) == 1
    return report.families[0]


def test_report_terminal_family_trusts_registry() -> None:
    progress = _progress(_fp("statistical", "COMPLETED"), status="COMPLETED")
    report = _assemble_probe_report(progress, {}, frozenset())
    fv = _only(report)
    assert fv.verdict == VERDICT_TRUST_REGISTRY
    assert fv.disagreement is False
    assert fv.native_state is None and fv.exists is None
    # Terminal short-circuit: nothing was probed.
    assert report.escalated is False
    assert report.disagreement is False


def test_report_no_handle_family_is_unknown() -> None:
    progress = _progress(_fp("statistical", "RUNNING"))
    report = _assemble_probe_report(progress, {}, frozenset({"statistical"}))
    fv = _only(report)
    assert fv.verdict == VERDICT_UNKNOWN
    assert fv.disagreement is False
    assert fv.detail == "no handle recorded"
    assert report.escalated is False  # no native call ran


def test_report_running_native_confirms_running() -> None:
    progress = _progress(_fp("statistical", "RUNNING"))
    native = {"statistical": ProbeResult(NATIVE_RUNNING, exists=True, detail="in flight")}
    report = _assemble_probe_report(progress, native, frozenset())
    fv = _only(report)
    assert fv.verdict == VERDICT_RUNNING
    assert fv.disagreement is False
    assert fv.native_state == NATIVE_RUNNING and fv.exists is True
    assert report.escalated is True


def test_report_failed_native_over_live_registry_is_stale() -> None:
    # A failed runtime job is authoritative regardless of artifact counts.
    progress = _progress(_fp("statistical", "RUNNING"))
    native = {"statistical": ProbeResult(NATIVE_FAILED, exists=True)}
    report = _assemble_probe_report(progress, native, frozenset())
    fv = _only(report)
    assert fv.verdict == VERDICT_STALE_REGISTRY
    assert fv.disagreement is True
    assert report.disagreement is True


def test_report_succeeded_native_with_complete_artifacts_is_stale() -> None:
    # SUCCEEDED is trusted only when the artifacts corroborate it → the registry is genuinely stale.
    progress = _progress(_fp("statistical", "RUNNING", n_done=10, n_expected=10))
    native = {"statistical": ProbeResult(NATIVE_SUCCEEDED, exists=True)}
    report = _assemble_probe_report(progress, native, frozenset())
    fv = _only(report)
    assert fv.verdict == VERDICT_STALE_REGISTRY
    assert fv.disagreement is True


def test_report_succeeded_native_with_incomplete_artifacts_is_unknown() -> None:
    # A native family's BigQuery statements go DONE one-by-one; an all-DONE reading mid-run is a
    # lull between statements, not the end — incomplete artifacts ⇒ ambiguous, don't overrule.
    progress = _progress(_fp("native", "RUNNING", runtime="bigquery", n_done=3, n_expected=10))
    native = {"native": ProbeResult(NATIVE_SUCCEEDED, exists=True)}
    report = _assemble_probe_report(progress, native, frozenset())
    fv = _only(report)
    assert fv.verdict == VERDICT_UNKNOWN
    assert fv.disagreement is False


def test_report_not_found_with_all_artifacts_is_likely_completed() -> None:
    progress = _progress(_fp("statistical", "RUNNING", n_done=10, n_expected=10))
    native = {"statistical": ProbeResult(NATIVE_NOT_FOUND, exists=False)}
    report = _assemble_probe_report(progress, native, frozenset())
    fv = _only(report)
    assert fv.verdict == VERDICT_LIKELY_COMPLETED
    assert fv.disagreement is True
    assert fv.exists is False


def test_report_not_found_stale_with_partial_artifacts_is_lost() -> None:
    # Past the startup grace (family in `stale`): a vanished job with missing artifacts is LOST.
    progress = _progress(_fp("statistical", "RUNNING", n_done=3, n_expected=10))
    native = {"statistical": ProbeResult(NATIVE_NOT_FOUND, exists=False)}
    report = _assemble_probe_report(progress, native, frozenset(), frozenset({"statistical"}))
    fv = _only(report)
    assert fv.verdict == VERDICT_LOST
    assert fv.disagreement is True


def test_report_not_found_stale_with_unknown_denominator_is_lost() -> None:
    # n_expected is None (series count unknown) → we cannot claim completion → LOST (once stale).
    progress = _progress(_fp("statistical", "RUNNING", n_done=99, n_expected=None))
    native = {"statistical": ProbeResult(NATIVE_NOT_FOUND, exists=False)}
    report = _assemble_probe_report(progress, native, frozenset(), frozenset({"statistical"}))
    assert _only(report).verdict == VERDICT_LOST


def test_report_not_found_young_job_is_unknown_not_lost() -> None:
    # Startup grace: a RUNNING row is written before the native job exists, so a fresh probe
    # legitimately 404s. Not yet stale + incomplete artifacts ⇒ UNKNOWN (still starting), never a
    # false LOST — the probe must not cry wolf during a normal launch window.
    progress = _progress(_fp("statistical", "RUNNING", n_done=0, n_expected=10))
    native = {"statistical": ProbeResult(NATIVE_NOT_FOUND, exists=False)}
    report = _assemble_probe_report(progress, native, frozenset())  # not in `stale`
    fv = _only(report)
    assert fv.verdict == VERDICT_UNKNOWN
    assert fv.disagreement is False
    assert "still be starting" in fv.detail


def test_report_unknown_probe_does_not_overrule_registry() -> None:
    progress = _progress(_fp("statistical", "RUNNING"))
    native = {"statistical": ProbeResult(NATIVE_UNKNOWN, exists=True, detail="auth blip")}
    report = _assemble_probe_report(progress, native, frozenset())
    fv = _only(report)
    assert fv.verdict == VERDICT_UNKNOWN
    assert fv.disagreement is False


def test_report_non_terminal_never_launched_trusts_registry() -> None:
    # A configured family with no job row (never launched) is neither probed nor in no_handle.
    progress = _progress(_fp("ensemble", "PENDING"))
    report = _assemble_probe_report(progress, {}, frozenset())
    fv = _only(report)
    assert fv.verdict == VERDICT_TRUST_REGISTRY
    assert fv.disagreement is False


def test_report_disagreement_rolls_up_across_families() -> None:
    progress = _progress(
        _fp("statistical", "COMPLETED"),  # trust registry
        _fp("ml", "RUNNING", n_done=5, n_expected=5),  # NOT_FOUND + complete → likely-completed
        _fp("native", "RUNNING"),  # running-confirmed
    )
    native = {
        "ml": ProbeResult(NATIVE_NOT_FOUND, exists=False),
        "native": ProbeResult(NATIVE_RUNNING, exists=True),
    }
    report = _assemble_probe_report(progress, native, frozenset())
    verdicts = {f.family: f.verdict for f in report.families}
    assert verdicts == {
        "statistical": VERDICT_TRUST_REGISTRY,
        "ml": VERDICT_LIKELY_COMPLETED,
        "native": VERDICT_RUNNING,
    }
    assert report.escalated is True
    assert report.disagreement is True  # driven by the LIKELY_COMPLETED family
    # Per-family carries the registry status + counts straight through.
    ml = next(f for f in report.families if f.family == "ml")
    assert ml.registry_status == "RUNNING"
    assert (ml.n_done, ml.n_expected) == (5, 5)


# --- P5: CANCELLED is terminal (short-circuit + no-op re-cancel) ---------------


def test_report_cancelled_family_trusts_registry() -> None:
    # CANCELLED joins the terminal set: a cancelled job is settled → trusted, never re-escalated.
    progress = _progress(_fp("ml", "CANCELLED"), status="CANCELLED")
    report = _assemble_probe_report(progress, {}, frozenset())
    fv = _only(report)
    assert fv.verdict == VERDICT_TRUST_REGISTRY
    assert fv.native_state is None
    assert report.escalated is False


# --- P5: cancel blast-radius plan (_assemble_cancel_plan, pure) ----------------


def _report(*families: FamilyProgress, native: dict[str, ProbeResult] | None = None) -> Any:
    """Reconcile some families (default: nothing escalated) into a `ProbeReport` for plan tests."""
    return _assemble_probe_report(_progress(*families), native or {}, frozenset())


def test_cancel_plan_marks_running_family_cancellable() -> None:
    report = _report(
        _fp("ml", "RUNNING", runtime="spark", n_done=312, n_expected=500),
        native={"ml": ProbeResult(NATIVE_RUNNING, exists=True)},
    )
    plan = _assemble_cancel_plan(report)
    item = plan.items[0]
    assert item.cancellable is True
    assert "312/500" in item.note and "retained" in item.note
    assert plan.n_cancellable == 1
    assert plan.ensemble_suppressed is False


def test_cancel_plan_terminal_family_untouched() -> None:
    report = _assemble_probe_report(
        _progress(_fp("native", "COMPLETED", runtime="bigquery"), status="COMPLETED"),
        {},
        frozenset(),
    )
    plan = _assemble_cancel_plan(report)
    assert plan.items[0].cancellable is False
    assert "already COMPLETED" in plan.items[0].note
    assert plan.n_cancellable == 0


def test_cancel_plan_already_cancelled_is_noop() -> None:
    # An already-CANCELLED family is terminal → not cancellable (re-cancel is a no-op).
    report = _assemble_probe_report(
        _progress(_fp("ml", "CANCELLED"), status="CANCELLED"), {}, frozenset()
    )
    plan = _assemble_cancel_plan(report)
    assert plan.items[0].cancellable is False
    assert "already CANCELLED" in plan.items[0].note


def test_cancel_plan_suppresses_ensemble_when_base_cancelled() -> None:
    report = _report(
        _fp("ml", "RUNNING"),
        _fp("ensemble", "RUNNING", runtime="bigquery"),
        native={
            "ml": ProbeResult(NATIVE_RUNNING, exists=True),
            "ensemble": ProbeResult(NATIVE_RUNNING, exists=True),
        },
    )
    plan = _assemble_cancel_plan(report)
    assert plan.ensemble_suppressed is True
    ens = next(i for i in plan.items if i.family == "ensemble")
    assert "SKIPPED" in ens.note


def test_cancel_plan_no_ensemble_not_suppressed() -> None:
    report = _report(_fp("ml", "RUNNING"), native={"ml": ProbeResult(NATIVE_RUNNING, exists=True)})
    assert _assemble_cancel_plan(report).ensemble_suppressed is False


def test_cancel_plan_flags_vanished_runtime() -> None:
    # Cancellability is keyed on the registry status, so a family whose runtime job already vanished
    # is still "cancellable" (we finalize the registry) — the note says the runtime is gone.
    report = _assemble_probe_report(
        _progress(_fp("dl", "RUNNING", runtime="ray", n_done=0, n_expected=500)),
        {"dl": ProbeResult(NATIVE_NOT_FOUND, exists=False)},
        frozenset(),
        frozenset({"dl"}),
    )
    item = _assemble_cancel_plan(report).items[0]
    assert item.cancellable is True
    assert "already gone" in item.note


# --- P5: header roll-up after cancel (_roll_header_after_cancel, pure) ---------


def test_roll_header_all_cancelled_is_cancelled() -> None:
    assert _roll_header_after_cancel(["CANCELLED", "CANCELLED"]) == "CANCELLED"


def test_roll_header_mix_of_terminals_is_partial() -> None:
    assert _roll_header_after_cancel(["CANCELLED", "COMPLETED"]) == "PARTIAL"
    assert _roll_header_after_cancel(["CANCELLED", "FAILED"]) == "PARTIAL"


def test_roll_header_live_job_leaves_header_unchanged() -> None:
    # A stop that failed (job still RUNNING) must not finalize the run — leave the header alone.
    assert _roll_header_after_cancel(["CANCELLED", "RUNNING"]) is None


def test_roll_header_no_cancelled_leaves_header_unchanged() -> None:
    assert _roll_header_after_cancel(["COMPLETED", "FAILED"]) is None


def test_roll_header_empty_is_none() -> None:
    assert _roll_header_after_cancel([]) is None


# --- P5: cancel audit blob (_build_cancel_audit, pure) ------------------------


def test_build_cancel_audit_shape() -> None:
    ts = datetime(2026, 8, 29, 12, 0, 0, tzinfo=UTC)
    audit = _build_cancel_audit(
        actor="sa@proj.iam",
        cancelled_at=ts,
        reason="stuck job",
        native_state=NATIVE_RUNNING,
        n_done=7,
    )
    assert audit == {
        "cancelled_by": "sa@proj.iam",
        "cancelled_at": ts.isoformat(),
        "reason": "stuck job",
        "native_state_at_cancel": NATIVE_RUNNING,
        "n_done_at_cancel": 7,
    }


def test_cancelling_a_family_does_not_erase_what_it_took_to_get_here(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The row a cancel finalizes is the one most likely to carry a capacity ledger.

    A family an operator gives up on is very often a family that has been hopping regions looking
    for a T4 — its whole attempt log lives under ``$.capacity``. Rebuilding ``job_telemetry`` from
    the handle and the audit alone would delete the record of every region tried at exactly the
    moment it became the interesting part of the row.
    """
    from scale_forecasting.probes import cancel as cancel_mod
    from scale_forecasting.registry import jobs as jobs_mod

    wrote: list[dict[str, Any]] = []
    monkeypatch.setattr(
        jobs_mod, "update_job", lambda job_id, **kw: wrote.append({"job_id": job_id, **kw})
    )

    ts = datetime(2026, 8, 29, 12, 0, 0, tzinfo=UTC)
    item = cancel_mod.CancelPlanItem(
        family="deep_learning",
        runtime="ray",
        registry_status=AWAITING_CAPACITY,
        native_state=None,
        cancellable=True,
        n_done=0,
        n_expected=100,
        note="",
    )
    cancel_mod._finalize_cancelled(
        {"job_id": "j-1", "started_at": None},
        _serverless_handle(),
        item,
        actor="sa@proj.iam",
        cancelled_at=ts,
        reason="gave up",
        settings=_SETTINGS,
    )

    (call,) = wrote
    assert "job_telemetry" not in call  # never the whole column
    assert set(call["merge_telemetry"]) == {"probe_handle", "cancel"}
    assert call["merge_telemetry"]["cancel"]["cancelled_by"] == "sa@proj.iam"
    assert call["status"] == "CANCELLED"


# --- P5: per-engine cancel() (stubbed clients, never touch GCP) ----------------


def test_spark_serverless_cancel_stops_the_batchs_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The one that matters. Until 2026-09-11 this path called `delete_batch`, which the service
    # refuses on a live batch ("Cannot delete non-terminal batch") — so `--cancel` could not stop a
    # running Serverless job at all, and no offline test caught it because the fake client's delete
    # always succeeded. Cancel goes through the long-running operation the batch names, and the
    # batch resource itself is left alone so its telemetry survives for the registry to read.
    client = _FakeBatchClient(batch=_FakeBatch("RUNNING"))
    _patch_batch_client(monkeypatch, client)

    result = SparkProbe().cancel(_serverless_handle(), settings=_SETTINGS)

    assert result.stopped is True and result.already_gone is False
    assert client.operations_client.cancelled == ["projects/p/regions/us-central1/operations/op-1"]
    assert client.deleted is False, "cancel must not destroy the batch or its telemetry"
    assert client.seen["name"].endswith("/batches/sf-run-abc-statistical-a1")


@pytest.mark.parametrize("state_name", ["SUCCEEDED", "FAILED", "CANCELLED"])
def test_spark_serverless_cancel_terminal_batch_is_already_gone(
    monkeypatch: pytest.MonkeyPatch, state_name: str
) -> None:
    # A batch that finished between the plan read and this call: nothing left to stop, and no
    # pointless operation cancel issued against a settled operation.
    client = _FakeBatchClient(batch=_FakeBatch(state_name))
    _patch_batch_client(monkeypatch, client)

    result = SparkProbe().cancel(_serverless_handle(), settings=_SETTINGS)

    assert result.already_gone is True and result.stopped is False
    assert client.operations_client.cancelled == []


def test_spark_serverless_cancel_without_an_operation_yet_reports_honestly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `operation` is empty only in the sliver before the service stamps it. Nothing is addressable,
    # so neither flag is set — the caller leaves the registry alone rather than claiming a stop.
    client = _FakeBatchClient(batch=_FakeBatch("PENDING", operation=""))
    _patch_batch_client(monkeypatch, client)

    result = SparkProbe().cancel(_serverless_handle(), settings=_SETTINGS)

    assert result.stopped is False and result.already_gone is False
    assert "not yet assigned" in result.detail


def test_spark_serverless_cancel_vanished_operation_is_already_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.api_core.exceptions import NotFound

    client = _FakeBatchClient(batch=_FakeBatch("RUNNING"), cancel_exc=NotFound("op gone"))
    _patch_batch_client(monkeypatch, client)

    result = SparkProbe().cancel(_serverless_handle(), settings=_SETTINGS)

    assert result.already_gone is True and result.stopped is False


def test_spark_serverless_cancel_not_found_is_already_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.api_core.exceptions import NotFound

    _patch_batch_client(monkeypatch, _FakeBatchClient(exc=NotFound("gone")))

    result = SparkProbe().cancel(_serverless_handle(), settings=_SETTINGS)

    assert result.already_gone is True and result.stopped is False


def test_spark_serverless_cancel_permission_denied_gives_iam_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.api_core.exceptions import PermissionDenied

    _patch_batch_client(monkeypatch, _FakeBatchClient(exc=PermissionDenied("nope")))

    result = SparkProbe().cancel(_serverless_handle(), settings=_SETTINGS)

    assert result.stopped is False and result.already_gone is False
    assert "job-canceller" in result.detail  # actionable IAM message, not a stack trace


def test_spark_cluster_cancel_calls_cancel_job(monkeypatch: pytest.MonkeyPatch) -> None:
    import scale_forecasting.cluster_telemetry as telemetry_mod

    seen: dict[str, Any] = {}

    def _fake_cancel(region: str, job_id: str, **kw: Any) -> None:
        seen.update(region=region, job_id=job_id, timeout=kw.get("timeout"))

    monkeypatch.setattr(telemetry_mod, "cancel_cluster_job", _fake_cancel)

    result = SparkProbe().cancel(_cluster_handle(), settings=_SETTINGS)

    assert result.stopped is True
    assert seen == {
        "region": "us-west1",
        "job_id": "real-dataproc-job-id",
        "timeout": pytest.approx(20.0),
    }


def test_spark_cluster_cancel_no_id_reports_failure() -> None:
    # A legacy or hand-built handle with no id → nothing addressable to cancel, and the honest
    # report is "could not", not a false "already gone".
    handle = ProbeHandle("spark", native_id="", region="us-west1", spark_mode="cluster")
    result = SparkProbe().cancel(handle, settings=_SETTINGS)
    assert result.stopped is False and result.already_gone is False
    assert "not yet assigned" in result.detail


def test_ray_cancel_stops_job(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeRayJobClient("RUNNING")
    _patch_ray(monkeypatch, client=client)

    result = RayProbe().cancel(_ray_handle(), settings=_SETTINGS)

    assert result.stopped is True and result.already_gone is False
    assert client.stopped_id == "job-1"


def test_ray_cancel_cluster_gone_is_already_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.api_core.exceptions import NotFound

    _patch_ray(monkeypatch, cluster_exc=NotFound("cluster gone"))

    result = RayProbe().cancel(_ray_handle(), settings=_SETTINGS)

    assert result.already_gone is True and result.stopped is False


def test_bigquery_cancel_cancels_live_statements(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeBqClient(
        [
            _FakeBqJob("sf-run-abc-native-a1-0", "DONE"),  # already done → skipped
            _FakeBqJob("sf-run-abc-native-a1-1", "RUNNING"),  # live → cancelled
            _FakeBqJob("other-run", "RUNNING"),  # different prefix → excluded
        ]
    )
    _patch_bq(monkeypatch, client)

    result = BigQueryProbe().cancel(_bq_handle(), settings=_SETTINGS)

    assert result.stopped is True
    assert client.cancelled == ["sf-run-abc-native-a1-1"]
    assert client.seen["cancel_location"] == "us"


def test_bigquery_cancel_no_live_jobs_is_already_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_bq(monkeypatch, _FakeBqClient([_FakeBqJob("sf-run-abc-native-a1-0", "DONE")]))

    result = BigQueryProbe().cancel(_bq_handle(), settings=_SETTINGS)

    assert result.already_gone is True and result.stopped is False


def test_cancel_error_degrades_without_raising(monkeypatch: pytest.MonkeyPatch) -> None:
    # A non-permission error is reported (not raised) with stopped=already_gone=False.
    _patch_batch_client(monkeypatch, _FakeBatchClient(exc=RuntimeError("transport down")))
    result = SparkProbe().cancel(_serverless_handle(), settings=_SETTINGS)
    assert result.stopped is False and result.already_gone is False
    assert "transport down" in result.detail


# --- --job narrowing (_narrow_to_job) -----------------------------------------
#
# The report an operator reads and the rows `cancel_run` actually stops come out of the same
# filter. If they could disagree, `--job statistical` would preview one family and cancel every
# family in the run, so these tests assert the two move together — including in the untouched
# `job=None` case, where the pair must be the full run on both sides.


def _job_rows() -> list[dict[str, Any]]:
    return [
        {"family": "statistical", "job_id": "j-stat", "status": "RUNNING"},
        {"family": "ml", "job_id": "j-ml", "status": "RUNNING"},
        {"family": "native", "job_id": "j-native", "status": "COMPLETED"},
    ]


def _both_families() -> RunProgress:
    return _progress(
        _fp("statistical", "RUNNING"), _fp("ml", "RUNNING"), _fp("native", "COMPLETED")
    )


def test_narrow_to_job_filters_the_report_and_the_rows_together() -> None:
    progress, rows = _narrow_to_job(_both_families(), _job_rows(), "ml", "sf-run-abc")
    assert [f.family for f in progress.families] == ["ml"]
    assert [r["job_id"] for r in rows] == ["j-ml"]


def test_narrow_to_job_none_touches_neither_side() -> None:
    progress, rows = _narrow_to_job(_both_families(), _job_rows(), None, "sf-run-abc")
    assert [f.family for f in progress.families] == ["statistical", "ml", "native"]
    assert [r["family"] for r in rows] == ["statistical", "ml", "native"]


def test_narrow_to_job_rejects_a_family_this_run_does_not_have() -> None:
    # A typo must fail loudly: filtering to nothing would report an empty, healthy-looking run --
    # and on the cancel path, a plan with no items reads as "nothing to do".
    with pytest.raises(ConfigError, match="unknown family 'statistcal'"):
        _narrow_to_job(_both_families(), _job_rows(), "statistcal", "sf-run-abc")


def test_narrow_to_job_names_the_runs_actual_families_in_the_error() -> None:
    with pytest.raises(ConfigError, match=r"\['ml', 'native', 'statistical'\]"):
        _narrow_to_job(_both_families(), _job_rows(), "deep_learning", "sf-run-abc")


def test_narrow_to_job_copies_rows_rather_than_aliasing_them() -> None:
    # The rows go on to be mutated into audit blobs; the caller's list must not be reached through.
    source = _job_rows()
    _, rows = _narrow_to_job(_both_families(), source, None, "sf-run-abc")
    rows[0]["status"] = "CANCELLED"
    assert source[0]["status"] == "RUNNING"


# --- what a confirmed cancel addresses (_cancel_steps) ------------------------
#
# The join between the blast-radius plan (built from the run's families) and the job rows (from
# `v_run_jobs`) decides which runtime jobs a confirmed cancel actually stops. It sits on the
# destructive path, so every skip in it is asserted here rather than inferred from the live run:
# a terminal family, a never-launched one, and an unaddressable one each have to behave the way
# the preview implied, and in the order the operator just approved.


def _handle_row(family: str, job_id: str, *, handle: dict[str, Any] | None) -> dict[str, Any]:
    row: dict[str, Any] = {"family": family, "job_id": job_id, "status": "RUNNING"}
    if handle is not None:
        row["probe_handle"] = handle
    return row


_SPARK_BLOB = {
    "runtime": "spark",
    "native_id": "b1",
    "region": "us-central1",
    "spark_mode": "serverless",
}


def test_cancel_steps_targets_every_cancellable_family_that_has_a_handle() -> None:
    plan = _assemble_cancel_plan(_report(_fp("statistical", "RUNNING"), _fp("ml", "RUNNING")))
    steps = _cancel_steps(
        plan,
        [
            _handle_row("statistical", "j-stat", handle=_SPARK_BLOB),
            _handle_row("ml", "j-ml", handle=_SPARK_BLOB),
        ],
    )
    assert [s.item.family for s in steps] == ["statistical", "ml"]
    assert all(s.handle.runtime == "spark" for s in steps)


def test_cancel_steps_never_targets_a_terminal_family() -> None:
    # The row is present and perfectly addressable -- it is the plan's `cancellable` flag, not the
    # row, that keeps a COMPLETED family from being stopped.
    report = _assemble_probe_report(
        _progress(_fp("native", "COMPLETED", runtime="bigquery"), status="COMPLETED"),
        {},
        frozenset(),
    )
    steps = _cancel_steps(
        _assemble_cancel_plan(report), [_handle_row("native", "j-native", handle=_SPARK_BLOB)]
    )
    assert steps == ()


def test_cancel_steps_skips_a_planned_family_that_never_launched() -> None:
    # A family the config plans but that has no `run_jobs` row yet has no runtime job to stop, so
    # it is skipped outright -- the header re-read after the loop is what settles its status.
    plan = _assemble_cancel_plan(_report(_fp("statistical", "RUNNING"), _fp("ml", None)))
    steps = _cancel_steps(plan, [_handle_row("statistical", "j-stat", handle=_SPARK_BLOB)])
    assert [s.item.family for s in steps] == ["statistical"]


def test_cancel_steps_reports_a_live_family_it_cannot_address() -> None:
    # No handle (a pre-feature or malformed row) is the one skip that must be *visible*: the job is
    # live and we failed to reach it, which is not the same as there being nothing to stop.
    plan = _assemble_cancel_plan(_report(_fp("ml", "RUNNING")))
    (step,) = _cancel_steps(plan, [_handle_row("ml", "j-ml", handle=None)])
    assert isinstance(step, CancelOutcome)
    assert step.requested is False and step.cancelled is False
    assert step.job_key == "j-ml"
    assert "no handle" in step.detail


def test_cancel_steps_interleaves_outcomes_in_plan_order() -> None:
    # The report has to read in the order of the preview the operator approved, so an unaddressable
    # family keeps its position rather than being collected at one end.
    plan = _assemble_cancel_plan(
        _report(
            _fp("statistical", "RUNNING"), _fp("ml", "RUNNING"), _fp("deep_learning", "RUNNING")
        )
    )
    steps = _cancel_steps(
        plan,
        [
            _handle_row("statistical", "j-stat", handle=_SPARK_BLOB),
            _handle_row("ml", "j-ml", handle=None),
            _handle_row("deep_learning", "j-dl", handle=_SPARK_BLOB),
        ],
    )
    assert [type(s) is CancelOutcome for s in steps] == [False, True, False]
    assert [s.family if isinstance(s, CancelOutcome) else s.item.family for s in steps] == [
        "statistical",
        "ml",
        "deep_learning",
    ]


def test_cancel_steps_copies_the_row_it_hands_to_the_finalizer() -> None:
    plan = _assemble_cancel_plan(_report(_fp("ml", "RUNNING")))
    source = [_handle_row("ml", "j-ml", handle=_SPARK_BLOB)]
    (step,) = _cancel_steps(plan, source)
    step.row["status"] = "CANCELLED"
    assert source[0]["status"] == "RUNNING"


# --- AWAITING_CAPACITY: a live status with nothing to probe -------------------
#
# The status a family wears between capacity attempts is non-terminal, so every "is this still in
# flight?" reader has to agree it is live — but it is the one live status with *no runtime job
# behind it*, so every "go ask the runtime" reader has to agree there is nothing to ask. Those are
# opposite answers to two questions that look alike, which is exactly why each is pinned here
# rather than left to fall out of a frozenset.


def test_a_family_awaiting_capacity_is_never_escalated_to_a_runtime() -> None:
    # The whole point: no cluster was created, so a probe would spend a live API call to be told
    # NOT_FOUND — and the reconciler would then have to decide whether that meant LOST.
    rows = [
        {"family": "statistical", "status": "RUNNING"},
        {"family": "deep_learning", "status": AWAITING_CAPACITY},
        {"family": "native", "status": "COMPLETED"},
    ]
    assert [r["family"] for r in _probe_targets(rows)] == ["statistical"]


def test_probe_targets_still_escalates_an_unknown_or_missing_status() -> None:
    # Unrecognised is not the same as settled: a row we cannot read must still be checked.
    rows = [{"family": "ml", "status": None}, {"family": "dl", "status": "WEIRD"}]
    assert [r["family"] for r in _probe_targets(rows)] == ["ml", "dl"]


# The one row shape the skip above gets wrong, and the pair of tests that fence it in. A launcher
# that dies seconds *after* submitting leaves AWAITING_CAPACITY on a row that has already left the
# walk — seen live as `reaper-orphan-c-5873d5cca61a`, whose job then ran to completion and landed
# every cell while its row still read pre-launch. The id in the handle is what tells the two apart.

_AWAITING_SUBMITTED = {
    "family": "deep_learning",
    "status": AWAITING_CAPACITY,
    "probe_handle": {
        "runtime": "ray",
        "native_id": "raysubmit_1",
        "region": "us-central1",
        "resource_name": "projects/p/locations/us-central1/persistentResources/c",
    },
}
_AWAITING_PRESUBMIT = {
    **_AWAITING_SUBMITTED,
    "probe_handle": {**_AWAITING_SUBMITTED["probe_handle"], "native_id": ""},
}


def test_a_capacity_wait_that_already_submitted_a_job_is_escalated_after_all() -> None:
    assert [r["family"] for r in _probe_targets([_AWAITING_SUBMITTED])] == ["deep_learning"]
    assert _has_submitted_handle(_AWAITING_SUBMITTED) is True


def test_a_capacity_wait_with_no_job_to_ask_about_is_skipped() -> None:
    """A handle with no ``native_id`` names nothing, so the call could only 404 on the empty string.

    This used to be described as the qualifier that keeps escalation from re-probing the fleet, on
    the reading that a non-empty ``native_id`` means a submit happened. It does not: every runtime
    writes the id it is *about to* submit under into the entry handle before launching — see
    `test_launch_family_job_dispatches_ray_for_ray_family` and its cluster counterpart, which pin
    exactly that — so a healthy capacity wait carries one too. What stops a healthy wait being
    *overruled* is `_capacity_reading_is_informative`, not this. The rows below are the ones where
    there is genuinely nothing to address.
    """
    assert _probe_targets([_AWAITING_PRESUBMIT]) == []
    assert _has_submitted_handle(_AWAITING_PRESUBMIT) is False
    assert _has_submitted_handle({"family": "dl", "status": AWAITING_CAPACITY}) is False


def test_a_healthy_capacity_wait_is_not_reported_unknown_just_because_it_was_probed() -> None:
    """The cost of escalating every capacity wait, and the guard that stops it being paid.

    A family hopping regions for a stocked-out GPU carries a job id in its handle (written at
    launch) and so gets escalated and probed. The cluster it named does not exist yet, so the
    runtime answers "no such job" — the same answer an orphaned launcher's vanished job gives.
    Letting that displace the registry reports a perfectly healthy wait as UNKNOWN, which is the
    one verdict `docs/troubleshooting.md` tells an operator means *go look*.
    """
    fp = _fp("deep_learning", AWAITING_CAPACITY, runtime="ray", n_done=0, n_expected=100)
    fv = _only(
        _assemble_probe_report(
            _progress(fp),
            {"deep_learning": ProbeResult(NATIVE_NOT_FOUND, exists=False, detail="cluster gone")},
            frozenset(),
        )
    )
    assert fv.verdict == VERDICT_TRUST_REGISTRY
    assert fv.disagreement is False
    assert "awaiting capacity" in fv.detail


def test_a_degraded_probe_does_not_overrule_a_capacity_wait_either() -> None:
    # UNKNOWN means the probe could not reach the runtime. That is strictly less than what the
    # registry already knows about this row, so it cannot be what the row reports.
    fp = _fp("deep_learning", AWAITING_CAPACITY, runtime="ray", n_done=0, n_expected=100)
    fv = _only(
        _assemble_probe_report(
            _progress(fp),
            {"deep_learning": ProbeResult(NATIVE_UNKNOWN, exists=True, detail="transport down")},
            frozenset(),
        )
    )
    assert fv.verdict == VERDICT_TRUST_REGISTRY


@pytest.mark.parametrize(
    ("native_state", "complete", "informative"),
    [
        # A job the runtime can name was submitted, whatever the row's status still says.
        (NATIVE_RUNNING, False, True),
        (NATIVE_FAILED, False, True),
        (NATIVE_SUCCEEDED, False, True),
        # No job, no cells: indistinguishable from a family still walking. Yield.
        (NATIVE_NOT_FOUND, False, False),
        (NATIVE_UNKNOWN, False, False),
        # Cells that landed were produced by something, so a submit provably happened — this is
        # `reaper-orphan-c-5873d5cca61a`, and it is the reading the whole escalation exists for.
        (NATIVE_NOT_FOUND, True, True),
        (NATIVE_UNKNOWN, True, True),
    ],
)
def test_only_a_reading_that_proves_a_submit_may_overrule_a_capacity_wait(
    native_state: str, complete: bool, informative: bool
) -> None:
    from scale_forecasting.probes.reconcile import _capacity_reading_is_informative

    result = ProbeResult(native_state, exists=native_state != NATIVE_NOT_FOUND)
    assert _capacity_reading_is_informative(result, complete) is informative


def test_a_capacity_wait_that_was_never_escalated_is_unaffected() -> None:
    """Completeness corroborates a reading; on its own it is not one.

    The second assertion is the one with teeth, and the suite caught it being wrong. A row that was
    never escalated has no runtime answer, and if complete cells alone were enough to call that
    "informative" the row would skip the capacity branch entirely — taking the abandoned-wait clock
    and `settle`'s completeness guard with it, which is defect 3 reintroduced from the other side.
    """
    from scale_forecasting.probes.reconcile import _capacity_reading_is_informative

    assert _capacity_reading_is_informative(None, False) is False
    assert _capacity_reading_is_informative(None, True) is False


def test_an_escalated_capacity_wait_reconciles_from_its_runtime_not_its_status() -> None:
    # The short-circuit must yield to a reading it paid for. Runtime SUCCEEDED + every cell landed
    # is an ordinary stale row, and `settle` finishes the repair the dead launcher could not.
    fp = _fp("deep_learning", AWAITING_CAPACITY, runtime="ray", n_done=100, n_expected=100)
    fv = _only(
        _assemble_probe_report(
            _progress(fp),
            {"deep_learning": ProbeResult(NATIVE_SUCCEEDED, exists=True)},
            frozenset(),
        )
    )
    assert fv.verdict == VERDICT_STALE_REGISTRY
    assert fv.disagreement is True


def test_an_escalated_capacity_wait_prefers_the_runtime_over_the_abandoned_clock() -> None:
    # Both witnesses are available and they disagree about what happened. The clock is the witness
    # of last resort — it exists because a pre-launch row has no runtime to ask — so a row that
    # *does* have one must not be failed for having been quiet.
    fp = _fp(
        "deep_learning",
        AWAITING_CAPACITY,
        runtime="ray",
        quiet_seconds=5 * 3600.0,
        n_done=100,
        n_expected=100,
    )
    fv = _only(
        _assemble_probe_report(
            _progress(fp),
            {"deep_learning": ProbeResult(NATIVE_NOT_FOUND, exists=False)},
            frozenset(),
            frozenset(),
            frozenset({"deep_learning"}),  # the clock says abandoned
        )
    )
    assert fv.verdict == VERDICT_LIKELY_COMPLETED  # the cells say otherwise, and they are right


def test_the_orphaned_launcher_row_settles_completed_rather_than_failed() -> None:
    """The whole repair, end to end, on the shape that motivated it.

    Before this, `reaper-orphan-c-5873d5cca61a` was unreachable: the reconciler classified it from
    its status alone, so there was nothing for `settle` to write and nothing for `close-runs` to
    close. Escalating it turns a permanent hole into a one-line repair — and the answer is
    COMPLETED, which is what actually happened to its 2,800 cells.
    """
    from scale_forecasting.probes.settle import _assemble_settle_plan

    report = _assemble_probe_report(
        _progress(_fp("statistical", AWAITING_CAPACITY, runtime="ray", n_done=100, n_expected=100)),
        {"statistical": ProbeResult(NATIVE_NOT_FOUND, exists=False)},
        frozenset(),
    )
    (item,) = _assemble_settle_plan(report).items
    assert item.decision is not None
    assert (item.decision.status, item.decision.failure_reason) == ("COMPLETED", None)


def test_report_awaiting_capacity_trusts_the_registry_rather_than_reporting_unknown() -> None:
    # It arrives in `no_handle` (a row with no cluster has no probe_handle), and the naive reading
    # of that is UNKNOWN — "we could not tell". That would be a lie about the one status where the
    # registry knows exactly what is going on, so the awaiting check runs first.
    progress = _progress(_fp("deep_learning", AWAITING_CAPACITY, runtime="ray"))
    report = _assemble_probe_report(progress, {}, frozenset({"deep_learning"}))
    fv = _only(report)
    assert fv.verdict == VERDICT_TRUST_REGISTRY
    assert fv.disagreement is False
    assert fv.native_state is None and fv.exists is None
    assert "awaiting capacity" in fv.detail


def test_a_family_awaiting_capacity_is_never_stale() -> None:
    # A family waiting on a stocked-out region is quiet on purpose and may stay quiet for an hour;
    # judging that silence against the launch-window grace would report every wait as a lost job.
    assert _is_stale(_quiet(AWAITING_CAPACITY, 7 * 3600.0), None) is False


def test_cancel_plan_counts_an_awaiting_family_as_live_but_unaddressable() -> None:
    report = _assemble_probe_report(
        _progress(_fp("deep_learning", AWAITING_CAPACITY, runtime="ray")),
        {},
        frozenset(),
    )
    item = _assemble_cancel_plan(report).items[0]
    assert item.cancellable is True  # live: it belongs in the blast radius
    assert "no runtime job to stop" in item.note  # but the preview says so before anyone types yes


def test_an_awaiting_family_still_suppresses_the_ensemble() -> None:
    # The ensemble must not run on a base family that never got its compute. Suppression keys off
    # "a base family is being cancelled", and an awaiting base family is one.
    report = _assemble_probe_report(
        _progress(
            _fp("deep_learning", AWAITING_CAPACITY, runtime="ray"),
            _fp("ensemble", "RUNNING", runtime="bigquery"),
        ),
        {},
        frozenset(),
    )
    plan = _assemble_cancel_plan(report)
    assert plan.ensemble_suppressed is True


# --- item 11f: the capacity walk nobody is walking any more --------------------
#
# The one non-terminal status with no runtime to ask, so the only witness available is the clock.
# `_is_abandoned_wait` is its threshold — a deliberate second window, far longer than `_is_stale`'s
# launch grace, because a capacity wait is quiet *on purpose* until it outlives the budget its own
# walk would have terminated at.


def test_a_capacity_wait_inside_the_budget_is_not_abandoned() -> None:
    # Half an hour into a walk whose policy allows an hour: the driver may well still be walking.
    assert _is_abandoned_wait(_quiet(AWAITING_CAPACITY, 1800.0), None) is False


def test_a_capacity_wait_past_double_the_shipped_budget_is_abandoned() -> None:
    # A live walk ends itself at its budget by writing FAILED/CAPACITY_EXHAUSTED. Silence at 3h is
    # therefore evidence about the *driver*, not about the region's capacity.
    assert _is_abandoned_wait(_quiet(AWAITING_CAPACITY, 3 * 3600.0), None) is True


def test_the_abandoned_window_is_tunable_for_a_deployment_that_raised_its_budget() -> None:
    fp = _quiet(AWAITING_CAPACITY, 3 * 3600.0)
    assert _is_abandoned_wait(fp, 3600.0) is True
    assert _is_abandoned_wait(fp, 86400.0) is False


def test_only_a_capacity_wait_can_be_abandoned() -> None:
    # The two windows must not bleed into each other: a RUNNING row quiet for a week belongs to
    # `_is_stale` (it has a runtime to probe), and settling it from the clock alone would skip that.
    assert _is_abandoned_wait(_quiet("RUNNING", 7 * 86400.0), None) is False
    assert _is_abandoned_wait(_quiet("COMPLETED", 7 * 86400.0), None) is False


def test_an_unparseable_timestamp_never_reads_as_abandoned() -> None:
    # Defensive in the same direction as `_is_stale`: no evidence of silence, no verdict from it.
    assert _is_abandoned_wait(_quiet(AWAITING_CAPACITY, None), None) is False
    assert _is_abandoned_wait(_quiet(None, None), None) is False


def test_an_abandoned_wait_contradicts_the_registry_where_a_patient_one_does_not() -> None:
    # Same row, same absent runtime; the only thing that changed is membership of `abandoned`.
    fp = _fp("deep_learning", AWAITING_CAPACITY, runtime="ray", quiet_seconds=3 * 3600.0)
    fv = _only(_assemble_probe_report(_progress(fp), {}, frozenset(), frozenset(), frozenset()))
    assert fv.verdict == VERDICT_TRUST_REGISTRY and fv.disagreement is False

    fv = _only(
        _assemble_probe_report(
            _progress(fp), {}, frozenset(), frozenset(), frozenset({"deep_learning"})
        )
    )
    assert fv.verdict == VERDICT_ABANDONED_WAIT
    assert fv.disagreement is True  # the clock is the witness contradicting the row
    assert fv.native_state is None and fv.exists is None  # still nothing was probed
    assert "3.0h" in fv.detail and "driver is gone" in fv.detail


# --- item 11: settle — write back the verdict the probe already computed -------
#
# The decision table is built against reports the *real* reconciler produced (`_fp` → `_progress` →
# `_assemble_probe_report`), not against hand-built verdicts. Settle adds no inference of its own;
# what it must never do is write on a reading `reconcile` did not commit to, and hand-building the
# input would be exactly the way to miss that.


def _settle_plan(*families: Any, native: dict[str, ProbeResult] | None = None, **kw: Any) -> Any:
    from scale_forecasting.probes.settle import _assemble_settle_plan

    report = _assemble_probe_report(_progress(*families, **kw), native or {}, frozenset())
    return _assemble_settle_plan(report)


def test_a_finished_runtime_over_a_running_row_settles_completed() -> None:
    plan = _settle_plan(
        _fp("statistical", "RUNNING", n_done=10, n_expected=10),
        native={"statistical": ProbeResult(NATIVE_SUCCEEDED, exists=True)},
    )
    (item,) = plan.items
    assert item.decision is not None
    assert (item.decision.status, item.decision.failure_reason) == ("COMPLETED", None)
    assert plan.n_settleable == 1


def test_a_vanished_runtime_with_every_cell_landed_settles_completed() -> None:
    """The Ray case, and the reason this arm has to exist at all.

    A Vertex persistent resource is garbage-collected when its job finishes, so "no record of the
    job, and all the work is in BigQuery" is the *normal* trace of a successful Ray run whose
    driver died before it closed the row. Refusing LIKELY_COMPLETED would leave the verb unable to
    repair the runtime that needs it most.
    """
    plan = _settle_plan(
        _fp("deep_learning", "RUNNING", runtime="ray", n_done=10, n_expected=10),
        native={"deep_learning": ProbeResult(NATIVE_NOT_FOUND, exists=False)},
    )
    (item,) = plan.items
    assert item.verdict == VERDICT_LIKELY_COMPLETED
    assert item.decision is not None and item.decision.status == "COMPLETED"


def test_a_failed_runtime_settles_failed_with_its_own_reason_token() -> None:
    from scale_forecasting.probes.vocabulary import RUNTIME_FAILED

    plan = _settle_plan(
        _fp("ml", "RUNNING", n_done=3, n_expected=10),
        native={"ml": ProbeResult(NATIVE_FAILED, exists=True)},
    )
    (item,) = plan.items
    assert item.decision is not None
    assert (item.decision.status, item.decision.failure_reason) == ("FAILED", RUNTIME_FAILED)


def test_a_lost_job_settles_failed_and_says_so_distinctly() -> None:
    from scale_forecasting.probes.vocabulary import RUNTIME_LOST

    # RUNTIME_LOST is spelled apart from RUNTIME_FAILED because they mean different things to
    # whoever re-runs this: one job died, the other vanished with work unfinished.
    report = _assemble_probe_report(
        _progress(_fp("statistical", "RUNNING", n_done=3, n_expected=10)),
        {"statistical": ProbeResult(NATIVE_NOT_FOUND, exists=False)},
        frozenset(),
        frozenset({"statistical"}),  # past the startup grace
    )
    from scale_forecasting.probes.settle import _assemble_settle_plan

    (item,) = _assemble_settle_plan(report).items
    assert item.verdict == VERDICT_LOST
    assert item.decision is not None
    assert (item.decision.status, item.decision.failure_reason) == ("FAILED", RUNTIME_LOST)


def test_an_abandoned_capacity_wait_settles_failed_and_is_the_only_way_out() -> None:
    """The pre-launch arm: the one settle decision with no runtime reading behind it.

    Without it the row is unreachable by every verb we have — settle had nothing to probe (no
    runtime job was ever created) and ``close-runs`` refuses the header for as long as a
    non-terminal job row exists. CAPACITY_ABANDONED is spelled apart from CAPACITY_EXHAUSTED
    because they mean different things to whoever re-runs this: the policy ran out of candidates,
    versus nobody was left asking.
    """
    from scale_forecasting.probes.settle import _assemble_settle_plan
    from scale_forecasting.probes.vocabulary import CAPACITY_ABANDONED

    report = _assemble_probe_report(
        _progress(
            _fp("deep_learning", AWAITING_CAPACITY, runtime="ray", quiet_seconds=5 * 3600.0),
        ),
        {},
        frozenset(),
        frozenset(),
        frozenset({"deep_learning"}),
    )
    (item,) = _assemble_settle_plan(report).items
    assert item.verdict == VERDICT_ABANDONED_WAIT
    assert item.decision is not None
    assert (item.decision.status, item.decision.failure_reason) == ("FAILED", CAPACITY_ABANDONED)


def test_an_abandoned_wait_whose_every_cell_landed_is_refused_rather_than_failed() -> None:
    """The one arm whose completeness check is load-bearing rather than belt-and-braces.

    ABANDONED_WAIT is reached from the clock alone — nothing upstream of it ever looks at the cell
    counts — so without this guard the arm would render its own contradiction ("capacity walk
    abandoned; 10/10 series landed") and then stamp FAILED over a run whose work is all in
    BigQuery. That is a wrong write rather than a missing one, and it is permanent.
    """
    from scale_forecasting.probes.settle import _assemble_settle_plan

    report = _assemble_probe_report(
        _progress(
            _fp(
                "statistical",
                AWAITING_CAPACITY,
                runtime="ray",
                quiet_seconds=5 * 3600.0,
                n_done=10,
                n_expected=10,
            ),
        ),
        {},
        frozenset(),
        frozenset(),
        frozenset({"statistical"}),
    )
    (item,) = _assemble_settle_plan(report).items
    assert item.verdict == VERDICT_ABANDONED_WAIT  # the verdict is unchanged; only the write is
    assert item.decision is None
    assert "left alone" in item.note


def test_a_capacity_wait_inside_its_budget_is_still_refused_by_settle() -> None:
    # The refusal that keeps the new arm honest: a legitimate wait must stay untouched, or settle
    # would race the walk it is meant to clean up after and stamp FAILED on a run that was fine.
    plan = _settle_plan(_fp("deep_learning", AWAITING_CAPACITY, runtime="ray", quiet_seconds=600.0))
    (item,) = plan.items
    assert item.decision is None
    assert plan.n_settleable == 0


# --- item 29: the emitted command nobody ran ----------------------------------
#
# `launch_plan.stage_run` files an EMITTED row for every job id it hands out, so the attempt
# counter can see a launch this process will never make. When the operator never pastes the
# command, that row is a phantom, and settle is what reaps it.


def _emitted_report(**over: Any) -> Any:
    """A report over one EMITTED family whose id the runtime has never heard of, past its grace."""
    fields: dict[str, Any] = {"n_done": 0, "n_expected": 10}
    fields.update(over)
    return _assemble_probe_report(
        _progress(_fp("statistical", "EMITTED", **fields)),
        {"statistical": ProbeResult(NATIVE_NOT_FOUND, exists=False)},
        frozenset(),
        frozenset({"statistical"}),  # past the startup grace
    )


def test_an_emitted_command_that_was_never_run_settles_as_never_launched() -> None:
    """The phantom row's only way out.

    Nothing else can clear it: the runtime has no job to probe because none was ever created, and
    ``close-runs`` refuses the header for as long as a non-terminal job row exists. NEVER_LAUNCHED
    is spelled apart from RUNTIME_LOST because the two facts are opposites — one job ran and
    vanished with work unfinished, the other never started, so there is nothing to go looking for.
    """
    from scale_forecasting.probes.settle import _assemble_settle_plan
    from scale_forecasting.probes.vocabulary import NEVER_LAUNCHED

    (item,) = _assemble_settle_plan(_emitted_report()).items
    assert item.verdict == VERDICT_LOST  # the reconciler's reading is unchanged
    assert item.decision is not None
    assert (item.decision.status, item.decision.failure_reason) == ("FAILED", NEVER_LAUNCHED)
    assert "never run" in item.decision.reason


def test_the_same_reading_on_a_running_row_is_still_a_loss() -> None:
    # The pair that proves the arm is keyed on the registry status and not on the probe: identical
    # NOT_FOUND readings, opposite conclusions, because only one of these rows describes a job that
    # somebody actually submitted.
    from scale_forecasting.probes.settle import _assemble_settle_plan
    from scale_forecasting.probes.vocabulary import RUNTIME_LOST

    report = _assemble_probe_report(
        _progress(_fp("statistical", "RUNNING", n_done=0, n_expected=10)),
        {"statistical": ProbeResult(NATIVE_NOT_FOUND, exists=False)},
        frozenset(),
        frozenset({"statistical"}),
    )
    (item,) = _assemble_settle_plan(report).items
    assert item.decision is not None and item.decision.failure_reason == RUNTIME_LOST


def test_an_emitted_command_somebody_did_run_is_left_alone() -> None:
    # The operator pasted it and the job is live. Settling here would stamp FAILED over a running
    # job, which is the one mistake this verb must never make.
    from scale_forecasting.probes.settle import _assemble_settle_plan

    report = _assemble_probe_report(
        _progress(_fp("statistical", "EMITTED", n_done=0, n_expected=10)),
        {"statistical": ProbeResult(NATIVE_RUNNING, exists=True)},
        frozenset(),
        frozenset({"statistical"}),
    )
    (item,) = _assemble_settle_plan(report).items
    assert item.verdict == VERDICT_RUNNING
    assert item.decision is None


def test_an_emitted_command_whose_work_all_landed_settles_completed_not_failed() -> None:
    # A staged command that ran to completion, where the launcher died before closing the row: the
    # artifacts are the witness, and the general LIKELY_COMPLETED arm handles it. The
    # never-launched arm must not get in front of that, or it would fail a finished run.
    from scale_forecasting.probes.settle import _assemble_settle_plan

    (item,) = _assemble_settle_plan(_emitted_report(n_done=10, n_expected=10)).items
    assert item.verdict == VERDICT_LIKELY_COMPLETED
    assert item.decision is not None and item.decision.status == "COMPLETED"


def test_a_freshly_emitted_command_is_left_alone_until_its_grace_runs_out() -> None:
    # An operator who is merely slow to paste must not have their command reaped out from under
    # them. Before the grace expires the reading is UNKNOWN, and settle writes on no such reading.
    from scale_forecasting.probes.settle import _assemble_settle_plan

    report = _assemble_probe_report(
        _progress(_fp("statistical", "EMITTED", n_done=0, n_expected=10)),
        {"statistical": ProbeResult(NATIVE_NOT_FOUND, exists=False)},
        frozenset(),
        frozenset(),  # still inside the startup grace
    )
    (item,) = _assemble_settle_plan(report).items
    assert item.verdict == VERDICT_UNKNOWN
    assert item.decision is None


@pytest.mark.parametrize(
    ("label", "families", "native", "why"),
    [
        (
            "running",
            (_fp("statistical", "RUNNING"),),
            {"statistical": ProbeResult(NATIVE_RUNNING, exists=True)},
            "the job is live",
        ),
        (
            "no handle",
            (_fp("statistical", "RUNNING"),),
            {},
            "we could not address the runtime at all",
        ),
        (
            "probe degraded",
            (_fp("statistical", "RUNNING"),),
            {"statistical": ProbeResult(NATIVE_UNKNOWN, exists=True)},
            "the probe itself could not tell",
        ),
        (
            "succeeded but cells missing",
            (_fp("native", "RUNNING", runtime="bigquery", n_done=3, n_expected=10),),
            {"native": ProbeResult(NATIVE_SUCCEEDED, exists=True)},
            "an all-DONE reading mid-run is a lull between statements",
        ),
        (
            "vanished but young",
            (_fp("statistical", "RUNNING", n_done=0, n_expected=10),),
            {"statistical": ProbeResult(NATIVE_NOT_FOUND, exists=False)},
            "a job inside its startup grace has not lost anything yet",
        ),
        (
            "awaiting capacity",
            (_fp("deep_learning", AWAITING_CAPACITY, runtime="ray"),),
            {},
            "it has not started; there is nothing to settle",
        ),
    ],
)
def test_an_ambiguous_reading_is_refused_and_the_refusal_is_the_feature(
    label: str, families: tuple[Any, ...], native: dict[str, ProbeResult], why: str
) -> None:
    """A verb that guessed would be worse than no verb — its guesses would read as measurements."""
    plan = _settle_plan(*families, native=native)
    (item,) = plan.items
    assert item.decision is None, f"{label}: {why}"
    assert plan.n_settleable == 0
    assert item.note.startswith("left alone:")


def test_a_row_that_is_already_terminal_is_never_rewritten() -> None:
    # The registry is authoritative once the work is done — and a re-settle that "corrected"
    # COMPLETED to COMPLETED would still stamp a fresh audit blob claiming a repair happened.
    plan = _settle_plan(
        _fp("statistical", "COMPLETED", n_done=10, n_expected=10),
        status="COMPLETED",
        native={"statistical": ProbeResult(NATIVE_SUCCEEDED, exists=True)},
    )
    (item,) = plan.items
    assert item.decision is None
    assert item.note == "already COMPLETED, untouched"


def test_the_plan_lists_the_families_it_will_not_touch_too() -> None:
    # "What won't change, and why" is the question an operator with a stuck run is actually asking.
    plan = _settle_plan(
        _fp("statistical", "RUNNING", n_done=10, n_expected=10),
        _fp("ml", "RUNNING"),
        _fp("ensemble", "COMPLETED"),
        native={
            "statistical": ProbeResult(NATIVE_SUCCEEDED, exists=True),
            "ml": ProbeResult(NATIVE_RUNNING, exists=True),
        },
    )
    assert [i.family for i in plan.items] == ["statistical", "ml", "ensemble"]
    assert plan.n_settleable == 1
    from scale_forecasting.probes.settle import format_settle_plan

    text = format_settle_plan(plan)
    assert "1 of 3 job row(s) would be settled" in text
    assert "RUNNING -> COMPLETED" in text


def test_the_settle_join_needs_a_job_row_but_not_a_handle() -> None:
    """Unlike cancel, settle addresses no runtime — so an unparseable handle is not a blocker.

    That is the whole difference between the two verbs at this seam: cancel must *reach* the job,
    settle only has to write down what the probe already learned about it.
    """
    from scale_forecasting.probes.settle import _settle_steps

    plan = _settle_plan(
        _fp("statistical", "RUNNING", n_done=10, n_expected=10),
        _fp("ml", "RUNNING", n_done=10, n_expected=10),
        _fp("dl", "RUNNING", runtime="ray"),
        native={
            "statistical": ProbeResult(NATIVE_SUCCEEDED, exists=True),
            "ml": ProbeResult(NATIVE_SUCCEEDED, exists=True),
            "dl": ProbeResult(NATIVE_RUNNING, exists=True),
        },
    )
    # statistical has a row and no handle; ml is settleable but has no row at all; dl is live.
    steps = _settle_steps(plan, [{"family": "statistical", "job_id": "j-1", "probe_handle": None}])
    assert [s.row["job_id"] for s in steps] == ["j-1"]


def test_the_settle_audit_records_the_whole_evidence_not_just_the_verdict() -> None:
    from scale_forecasting.probes.settle import _build_settle_audit

    ts = datetime(2026, 9, 3, 12, 0, 0, tzinfo=UTC)
    plan = _settle_plan(
        _fp("statistical", "RUNNING", n_done=10, n_expected=10),
        native={"statistical": ProbeResult(NATIVE_SUCCEEDED, exists=True)},
    )
    audit = _build_settle_audit(
        plan.items[0], actor="sa@proj.iam", settled_at=ts, reason="driver was OOM-killed"
    )
    # A settled row is the one row whose terminal status was written by somebody who was not
    # running the job, so the blob has to carry enough for a reader to re-derive — and disagree.
    assert audit == {
        "settled_by": "sa@proj.iam",
        "settled_at": ts.isoformat(),
        "from_status": "RUNNING",
        "verdict": VERDICT_STALE_REGISTRY,
        "native_state": NATIVE_SUCCEEDED,
        "n_done": 10,
        "n_expected": 10,
        "reason": "driver was OOM-killed",
    }


def test_the_audit_falls_back_to_the_decisions_own_reason() -> None:
    from scale_forecasting.probes.settle import _build_settle_audit

    plan = _settle_plan(
        _fp("statistical", "RUNNING", n_done=10, n_expected=10),
        native={"statistical": ProbeResult(NATIVE_SUCCEEDED, exists=True)},
    )
    audit = _build_settle_audit(
        plan.items[0], actor=None, settled_at=datetime(2026, 9, 3, tzinfo=UTC), reason=""
    )
    assert audit["reason"] == "runtime succeeded; 10/10 series landed"


def test_the_settle_write_is_guarded_against_every_terminal_status() -> None:
    from scale_forecasting.probes.settle import _SETTLE_GUARD

    # Wider than the lifecycle's sticky guard: settle runs later than everything, so between its
    # probe read and its UPDATE the process that owns the job may have closed the row itself — and
    # that writer was there.
    assert set(_SETTLE_GUARD) == {"COMPLETED", "FAILED", "PARTIAL", "CANCELLED"}


def test_the_header_hint_says_who_closes_the_header_settle_did_not() -> None:
    from scale_forecasting.probes.settle import _header_hint

    plan = _settle_plan(
        _fp("statistical", "RUNNING", n_done=10, n_expected=10),
        _fp("ml", "RUNNING"),
        native={
            "statistical": ProbeResult(NATIVE_SUCCEEDED, exists=True),
            "ml": ProbeResult(NATIVE_RUNNING, exists=True),
        },
    )
    # A family still live ⇒ name it; that is why close_runs would still refuse.
    assert "still non-terminal: ml" in _header_hint(
        plan, {"statistical": "COMPLETED", "ml": "RUNNING"}
    )
    # Everything terminal ⇒ point at the verb that owns the header tier.
    assert "close_runs" in _header_hint(plan, {"statistical": "COMPLETED", "ml": "COMPLETED"})


def test_a_terminal_header_needs_no_hint_at_all() -> None:
    from scale_forecasting.probes.settle import _header_hint

    plan = _settle_plan(_fp("statistical", "COMPLETED"), status="COMPLETED")
    assert _header_hint(plan, {"statistical": "COMPLETED"}) == ""


def test_platform_phases_supports_protobuf_iso8601_and_epoch_timestamps() -> None:
    from scale_forecasting.batch_telemetry import platform_phases

    # ISO-8601 / RFC-3339 timestamps (GKE Kubernetes Job status)
    k8s_phases = platform_phases(
        "2026-10-14T12:00:00Z",
        "2026-10-14T12:01:30Z",
        "2026-10-14T12:04:00Z",
    )
    assert k8s_phases == {
        "provision_s": 90.0,
        "execute_s": 150.0,
        "total_wall_s": 240.0,
    }

    # Epoch seconds (GCE status marker)
    gce_phases = platform_phases(1700000000, 1700000045, 1700000165)
    assert gce_phases == {
        "provision_s": 45.0,
        "execute_s": 120.0,
        "total_wall_s": 165.0,
    }

    # Epoch milliseconds (Ray JobInfo start_time / end_time)
    ray_phases = platform_phases(1700000000000, 1700000030000, 1700000090000)
    assert ray_phases == {
        "provision_s": 30.0,
        "execute_s": 60.0,
        "total_wall_s": 90.0,
    }
