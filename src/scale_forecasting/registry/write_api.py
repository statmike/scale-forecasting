"""Storage Write API transport — protobuf encoding, chunking and retry for the cell tables.

The high-volume write path. Rows arrive already assembled (`registry.rows`); this turns them into
protobuf, splits them into requests that fit the API's byte and row ceilings, and appends them
under a bounded retry. `registry.cells` is the only caller — the three cell tables are the only
writes big enough to be worth the Write API rather than a parameterized INSERT.
"""

from __future__ import annotations

import os
import threading
import time
from functools import cache
from typing import Any

from ..errors import get_logger
from .rows import METRIC_COLUMNS, as_date

_log = get_logger(__name__)

_DATE_COLUMNS: frozenset[str] = frozenset(
    {"forecast_date", "cutoff_date", "first_val_date", "last_val_date"}
)
_JSON_COLUMNS: frozenset[str] = frozenset(
    {"quantiles", "explanations", "best_params", "fit_diagnostics"}
)


# The Storage Write API serializes rows as protobuf. Each cell table has a fixed column
# order (its "spec"): the field number is the write order and the type char selects the
# proto scalar type. These specs mirror the DDL and the keys the pure assemblers emit,
# so a spec and its assembler must be edited together.
#
# Type chars → proto scalar (and how the value is encoded):
#   "S" TYPE_STRING  — str as-is; a date/datetime is ``.isoformat()``-ed (DATE→"YYYY-MM-DD",
#                      TIMESTAMP→RFC3339). Both are accepted by the Write API as strings.
#   "D" TYPE_DOUBLE  — FLOAT64.
#   "I" TYPE_INT64   — INT64.
# A None value leaves the (proto2-optional) field unset, which the Write API writes as NULL.

_PRED_SPEC: tuple[tuple[str, str], ...] = (
    ("run_id", "S"),
    ("ts_id", "S"),
    ("model_type", "S"),
    ("compute_engine", "S"),
    ("ensemble_id", "S"),
    ("forecast_date", "S"),
    ("yhat", "D"),
    # Both arms, always. `yhat` is whichever one the run selected (`output.point_forecast`);
    # these two say what the choice was between, so a reader can re-score the other one without
    # re-running the forecast.
    ("yhat_raw", "D"),
    ("yhat_adjusted", "D"),
    ("yhat_lower", "D"),
    ("yhat_upper", "D"),
    ("quantiles", "S"),
    # The write timestamp the newest-wins dedupe sorts on. Only `ensemble_run` writes predictions
    # through this spec (the engines load their own), and it stamped nothing here until 2026-09-11,
    # so every ensemble prediction row before that date carries NULL — which is why every read of
    # this table orders `created_at DESC NULLS LAST` rather than plain DESC.
    ("created_at", "S"),
    ("explanations", "S"),
)

_OOF_SPEC: tuple[tuple[str, str], ...] = (
    ("run_id", "S"),
    ("ts_id", "S"),
    ("model_type", "S"),
    ("fold_id", "I"),
    ("forecast_date", "S"),
    ("y_true", "D"),
    ("yhat", "D"),
    ("yhat_raw", "D"),
    ("yhat_adjusted", "D"),
    # Reserved, as above: the fold's origin and the step within its horizon, the interval bounds
    # the native path already has and the Python path does not, and the write timestamp.
    ("cutoff_date", "S"),
    ("horizon_step", "I"),
    ("yhat_lower", "D"),
    ("yhat_upper", "D"),
    ("created_at", "S"),
    # Only the ensemble path fills this: base-model rows leave it NULL, exactly as they do in
    # `forecast_predictions`. It is what keeps two ensemble configs under one run_id apart.
    ("ensemble_id", "S"),
    # The blind control arm's forecast for this same date, on the frozen backtest schemes. NULL
    # everywhere else — see `backtest.OOF_COLUMNS`.
    ("yhat_stale", "D"),
)

_META_SPEC: tuple[tuple[str, str], ...] = (
    ("run_id", "S"),
    ("ts_id", "S"),
    ("model_type", "S"),
    ("compute_engine", "S"),
    ("model_hash", "S"),
    ("ensemble_id", "S"),
    ("fold_id", "I"),
    *((name, "D") for name in METRIC_COLUMNS),
    ("fit_seconds", "D"),
    ("best_params", "S"),
    ("model_artifact", "S"),
    ("created_at", "S"),
    # Per-cell wall-clock lane + worker identity for the run trace (SDK trace()). None on rows the
    # native/ensemble engines emit (no per-cell worker); those families trace at the run_jobs grain.
    ("worker_id", "S"),
    ("cell_started_at", "S"),
    ("cell_ended_at", "S"),
    # What the fit cost, harvested from the fit the run was doing anyway (compute.profile.measure).
    # `fit_seconds` above is the wall-clock half; together these let a completed run be read back
    # as a `ComputeProfile` that sizes a later one — see profiling.cost.harvest_profile.
    ("cpu_seconds", "D"),
    ("process_rss_bytes", "I"),
    ("peak_gpu_bytes", "I"),
    ("intraop_threads", "I"),
    ("n_obs", "I"),
    # Reserved — the cell-outcome block. Today a cell that fails is absent from this table and a
    # backtest that quietly ran fewer folds than asked leaves no trace; these columns are where
    # that record will go, so the migration is paid once rather than per phase.
    ("cell_status", "S"),
    ("error_class", "S"),
    ("error_detail", "S"),
    ("backtest_status", "S"),
    ("backtest_note", "S"),
    ("n_folds_achieved", "I"),
    ("achieved_step", "I"),
    ("achieved_min_train", "I"),
    ("first_val_date", "S"),
    ("last_val_date", "S"),
    ("interval_source", "S"),
    ("point_forecast_source", "S"),
    ("point_forecast_decision", "S"),
    ("interval_calibration", "S"),
    ("point_forecast_margin", "D"),
    ("ensemble_scoring", "S"),
    ("hpo_scoring", "S"),
    # What the cell paid for, in fits. `n_fits` is the backtest arms plus the final full-history
    # fit — the measured counterpart of the plan-time `config.Workload.n_fits`. `n_hpo_fits` is what
    # a per-series search burned on top, kept separate so `fit_seconds / n_fits` stays readable and
    # total-paid-for is still available as the sum.
    ("n_fits", "I"),
    ("train_rows_total", "I"),
    ("n_hpo_fits", "I"),
    # Whatever the fitting library said about the fit — per-model, not comparable across models,
    # and deliberately not a metric column. Same shape as `best_params`: a JSON bag.
    ("fit_diagnostics", "S"),
    # Reserved — what hardware the cell asked for, what it found, and what it actually ran on.
    ("device_requested", "S"),
    ("device_available", "S"),
    ("device_used", "S"),
    ("device_name", "S"),
    # How the model was carried between fold origins, and what going stale cost in the run's
    # decision metric — see `backtest.BacktestOutcome`.
    ("backtest_refit", "S"),
    ("staleness_gap", "D"),
)

# Which assembler feeds which table, and its column spec. Driven in this one place so
# write_cells stays a loop, not three near-identical blocks.
_CELL_TABLES: tuple[str, ...] = ("forecast_predictions", "backtest_oof", "forecast_metadata")

# Write API request limits: batch serialized rows under ~10MB and a sane row cap per request.
_MAX_REQUEST_BYTES = 9 * 1024 * 1024
_MAX_REQUEST_ROWS = 10_000

# Retry-on-transient for the Storage Write API append. The service returns transient 500/503/429s
# (e.g. a 500 "error while verifying authorization") that Google's own guidance says to retry with
# backoff — over a multi-hour 100k run we make thousands of appends, so ≥1 blip is likely and must
# not fail an otherwise-complete run. Safe by construction: the default stream is at-least-once and
# the registry dedupes-on-read under a deterministic run_id, so re-sending a whole append never
# double-counts. Naming mirrors ray_jobs.py's manual-retry idiom.
_WRITE_RETRY_ATTEMPTS = 5  # total attempts per append (1 initial + 4 retries)
_WRITE_RETRY_BACKOFF_SECONDS = 2.0  # exponential base: 2, 4, 8, 16s


_write_client_lock = threading.Lock()
_write_client: Any = None
_write_client_pid: int | None = None


def get_write_client() -> Any:  # pragma: no cover - constructs a real gRPC client
    """The process's `BigQueryWriteClient`, built lazily per PID under a thread lock.

    **Lazy and PID-keyed on purpose.** A `BigQueryWriteClient` owns a gRPC channel with
    background threads; PySpark or multiprocessing forks inherit broken file descriptors if a
    channel is created before `fork()`. Keying the cache by `os.getpid()` inside a lock ensures
    every process builds its own healthy gRPC channel thread-safely on first use while reusing it
    across all buckets inside that process.
    """
    global _write_client, _write_client_pid
    pid = os.getpid()
    with _write_client_lock:
        if _write_client is None or _write_client_pid != pid:
            from google.cloud import bigquery_storage_v1

            _write_client = bigquery_storage_v1.BigQueryWriteClient()
            _write_client_pid = pid
        return _write_client


@cache
def _proto_for(table_name: str, spec: tuple[tuple[str, str], ...]) -> tuple[Any, Any]:
    """Build a protobuf message class + descriptor matching a table's column spec.

    Fields are proto2-optional (so an unset field → BigQuery NULL) and numbered by write
    order. A private `DescriptorPool` isolates the registration so repeated calls (or
    two tables in one process) never collide on a duplicate proto file name.

    Cached on ``(table_name, spec)``, both of which are immutable and few — three specs exist and
    they are module constants. The result is a message *class* and a descriptor, neither of which
    carries per-call state, so callers share them freely: `_encode_rows` instantiates the class
    per row and the descriptor is only ever read. Uncached, a 62,500-bucket run rebuilt three
    descriptor pools per bucket. The private-pool isolation is unaffected — a distinct key still
    gets its own pool; the cache just stops the *same* key from building one twice.
    """
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    type_map = {
        "S": descriptor_pb2.FieldDescriptorProto.TYPE_STRING,
        "D": descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE,
        "I": descriptor_pb2.FieldDescriptorProto.TYPE_INT64,
    }
    optional = descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL

    dp = descriptor_pb2.DescriptorProto()
    dp.name = "Row"
    for number, (col, type_char) in enumerate(spec, start=1):
        field = dp.field.add()
        field.name = col
        field.number = number
        field.type = type_map[type_char]
        field.label = optional

    file_dp = descriptor_pb2.FileDescriptorProto()
    file_dp.name = f"{table_name}.proto"
    file_dp.package = "scale_forecasting.registry"
    file_dp.message_type.add().CopyFrom(dp)

    pool = descriptor_pool.DescriptorPool()
    file_desc = pool.Add(file_dp)
    msg_desc = file_desc.message_types_by_name["Row"]
    msg_cls = message_factory.GetMessageClass(msg_desc)

    proto_descriptor = descriptor_pb2.DescriptorProto()
    msg_desc.CopyToProto(proto_descriptor)
    return msg_cls, proto_descriptor


def _encode_rows(
    msg_cls: Any, spec: tuple[tuple[str, str], ...], rows: list[dict[str, Any]]
) -> list[bytes]:
    """Serialize assembled row dicts to protobuf bytes per the column spec.

    None values are left unset (→ NULL). ``"S"`` columns holding a date/datetime are
    ``.isoformat()``-ed; everything else is set directly.
    """
    serialized: list[bytes] = []
    for row in rows:
        msg = msg_cls()
        for col, type_char in spec:
            value = row.get(col)
            if col in _DATE_COLUMNS:
                value = as_date(value)
            if value is None:
                continue
            if type_char == "S":
                setattr(msg, col, value.isoformat() if hasattr(value, "isoformat") else value)
            elif type_char == "D":
                setattr(msg, col, float(value))
            else:  # "I"
                setattr(msg, col, int(value))
        serialized.append(msg.SerializeToString())
    return serialized


def _chunk_rows(serialized: list[bytes]) -> list[list[bytes]]:
    """Split serialized rows into request-sized batches (Write API ~10MB/request)."""
    batches: list[list[bytes]] = []
    batch: list[bytes] = []
    size = 0
    for row in serialized:
        row_bytes = len(row)
        if batch and (size + row_bytes > _MAX_REQUEST_BYTES or len(batch) >= _MAX_REQUEST_ROWS):
            batches.append(batch)
            batch, size = [], 0
        batch.append(row)
        size += row_bytes
    if batch:
        batches.append(batch)
    return batches


def _decode_proto_rows(proto_descriptor: Any, serialized: list[bytes]) -> list[dict[str, Any]]:
    """Decode serialized protobuf rows back into JSON-loadable dicts for batch-load fallback."""
    import json

    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    file_dp = descriptor_pb2.FileDescriptorProto()
    file_dp.name = "fallback_row.proto"
    file_dp.package = "scale_forecasting.registry.fallback"
    file_dp.message_type.add().CopyFrom(proto_descriptor)
    pool = descriptor_pool.DescriptorPool()
    file_desc = pool.Add(file_dp)
    msg_cls = message_factory.GetMessageClass(
        file_desc.message_types_by_name[proto_descriptor.name]
    )

    out: list[dict[str, Any]] = []
    for raw in serialized:
        msg = msg_cls()
        msg.ParseFromString(raw)
        d: dict[str, Any] = {}
        for field_desc, val in msg.ListFields():
            col = field_desc.name
            if col in _JSON_COLUMNS and isinstance(val, str) and val:
                try:
                    val = json.loads(val)
                except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
                    _log.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)
            d[col] = val
        out.append(d)
    return out


def _append_via_batch_load_fallback(
    project: str,
    dataset: str,
    table: str,
    proto_descriptor: Any,
    serialized: list[bytes],
) -> None:
    """Fallback to a BigQuery batch load job when ``forecast_date`` falls outside the Storage Write
    API's ``[-3650d, +366d]`` streaming buffer partition window (e.g., >10-year historical
    benchmarks like M5 Walmart or >1-year long-horizon forecasts).
    """
    from google.cloud import bigquery

    from ..errors import RegistryError
    from .tables import bigquery_client

    if not serialized:
        return
    try:
        rows = _decode_proto_rows(proto_descriptor, serialized)
        client = bigquery_client(project)
        fq = f"{project}.{dataset}.{table}"
        job_cfg = bigquery.LoadJobConfig(write_disposition="WRITE_APPEND")
        client.load_table_from_json(rows, fq, job_config=job_cfg).result()
    except Exception as exc:
        raise RegistryError(f"BigQuery batch-load fallback to {table} failed: {exc}") from exc


def _append_via_write_api(
    write_client: Any,
    project: str,
    dataset: str,
    table: str,
    proto_descriptor: Any,
    serialized: list[bytes],
) -> None:
    """Append serialized rows to a table's default stream via the Storage Write API.

    Uses the direct ``append_rows(requests=...)`` bidi call (not the ``AppendRowsStream``
    wrapper, which masks the underlying gRPC error): the first request carries the
    stream + writer schema, each subsequent request carries only rows.

    Transient service errors (500/503/429/deadline) are retried with exponential backoff — safe
    because the default stream is at-least-once and the registry dedupes-on-read (re-sending the
    whole append can't double-count). When rows contain ``forecast_date`` partitions outside
    BigQuery's ``[-3650d, +366d]`` streaming buffer window, transparently falls back to a BigQuery
    batch load job (`_append_via_batch_load_fallback`). A permanent error is re-raised as
    `RegistryError` with the real error attached, unchanged.
    """
    from google.api_core.exceptions import (
        DeadlineExceeded,
        GoogleAPICallError,
        InternalServerError,
        ServiceUnavailable,
        TooManyRequests,
    )
    from google.cloud.bigquery_storage_v1 import types

    from ..errors import RegistryError

    # Transient server-side errors the append should retry rather than fail the run on.
    transient = (InternalServerError, ServiceUnavailable, TooManyRequests, DeadlineExceeded)

    def _is_retryable(exc: GoogleAPICallError) -> bool:
        """Whether an append error is a transient blip worth retrying (vs a real data/config fault).

        Covers the transient status types plus one intermittent 400 the Storage Write API emits
        under long, high-volume append streams: ``Cannot route on empty project id ''`` — a gRPC
        routing-header race, NOT a real empty project (the same client wrote fine for hours before
        it). A fresh ``append_rows`` call repopulates the routing header. Genuine 400s (bad schema,
        proto mismatch) don't mention routing, so they still fail fast.
        """
        if isinstance(exc, transient):
            return True
        msg = str(exc).lower()
        return "empty project id" in msg or "cannot route" in msg

    parent = write_client.table_path(project, dataset, table)
    stream = f"{parent}/_default"  # default stream = at-least-once, no stream management
    batches = _chunk_rows(serialized)

    def requests(start_idx: int) -> Any:
        for i, batch in enumerate(batches[start_idx:]):
            request = types.AppendRowsRequest()
            proto_data = types.AppendRowsRequest.ProtoData()
            if i == 0:
                request.write_stream = stream
                proto_data.writer_schema = types.ProtoSchema(proto_descriptor=proto_descriptor)
            proto_rows = types.ProtoRows()
            proto_rows.serialized_rows.extend(batch)
            proto_data.rows = proto_rows
            request.proto_rows = proto_data
            yield request

    # Retry only uncommitted batches so transient mid-stream errors do not duplicate already-
    # acknowledged sub-chunks (P1-G6-12).
    committed_batches = 0
    for attempt in range(1, _WRITE_RETRY_ATTEMPTS + 1):
        try:
            for response in write_client.append_rows(requests=requests(committed_batches)):
                row_errors = list(getattr(response, "row_errors", []) or [])
                error_obj = getattr(response, "error", None)
                error_code = int(getattr(error_obj, "code", 0) or 0)
                error_msg = str(getattr(error_obj, "message", "") or "")
                if error_code != 0 or row_errors:
                    detail = "; ".join(f"row {re.index}: {re.message}" for re in row_errors)
                    low_detail = f"{error_msg} {detail}".lower()
                    if "outside the allowed bounds" in low_detail or "3650 days" in low_detail:
                        _log.info(
                            "Partition date on %s is outside Storage Write API [-3650d, +366d] "
                            "streaming window; falling back to BigQuery batch load (%d rows).",
                            table,
                            len(serialized),
                        )
                        _append_via_batch_load_fallback(
                            project, dataset, table, proto_descriptor, serialized
                        )
                        return
                    raise RegistryError(
                        f"Storage Write API append to {table} failed: {error_code} {error_msg}"
                        + (f" [{detail}]" if detail else "")
                    )
                committed_batches += 1
            return
        except GoogleAPICallError as exc:
            # Non-retryable API error (real bad schema/data) — same behavior as before the retry
            # loop existed: fail fast with the real error attached.
            if not _is_retryable(exc):
                raise RegistryError(f"Storage Write API append to {table} failed: {exc}") from exc
            if attempt == _WRITE_RETRY_ATTEMPTS:
                raise RegistryError(
                    f"Storage Write API append to {table} failed after {attempt} attempts: {exc}"
                ) from exc
            backoff = _WRITE_RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
            _log.warning(
                "transient Storage Write API error on %s (attempt %d/%d), retrying in %.0fs: %s",
                table,
                attempt,
                _WRITE_RETRY_ATTEMPTS,
                backoff,
                exc,
            )
            time.sleep(backoff)


CELL_TABLES = _CELL_TABLES

META_SPEC = _META_SPEC

OOF_SPEC = _OOF_SPEC

PRED_SPEC = _PRED_SPEC


def append_via_write_api(*args: Any, **kwargs: Any) -> Any:
    """Shared internal helper delegating to `_append_via_write_api`."""
    return _append_via_write_api(*args, **kwargs)


def encode_rows(*args: Any, **kwargs: Any) -> Any:
    """Shared internal helper delegating to `_encode_rows`."""
    return _encode_rows(*args, **kwargs)


def proto_for(*args: Any, **kwargs: Any) -> Any:
    """Shared internal helper delegating to `_proto_for`."""
    return _proto_for(*args, **kwargs)
