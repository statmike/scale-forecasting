"""One runtime probe per compute backend plus registry dispatch."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from ..errors import ConfigError
from .bigquery_probe import BQ_MAX_JOBS_SCAN as _BQ_MAX_JOBS_SCAN
from .bigquery_probe import BQ_SCAN_SKEW as _BQ_SCAN_SKEW
from .bigquery_probe import BigQueryProbe
from .bigquery_probe import rollup_bigquery_states as _rollup_bigquery_states
from .compute_probes import GCE_RUNNING_STATES as _GCE_RUNNING_STATES
from .compute_probes import GCE_TERMINAL_STATES as _GCE_TERMINAL_STATES
from .compute_probes import GceProbe, GkeProbe
from .spark_ray_probes import BATCH_TERMINAL as _BATCH_TERMINAL
from .spark_ray_probes import PROBE_TIMEOUT_S as _PROBE_TIMEOUT_S
from .spark_ray_probes import RAY_JOB_STATES as _RAY_JOB_STATES
from .spark_ray_probes import SPARK_BATCH_STATES as _SPARK_BATCH_STATES
from .spark_ray_probes import SPARK_CLUSTER_STATES as _SPARK_CLUSTER_STATES
from .spark_ray_probes import RayProbe, SparkProbe
from .spark_ray_probes import cancel_failure as _cancel_failure
from .spark_ray_probes import short_detail as _short_detail
from .vertex_probes import VERTEX_CUSTOM_JOB_STATES as _VERTEX_CUSTOM_JOB_STATES
from .vertex_probes import VERTEX_PIPELINE_STATES as _VERTEX_PIPELINE_STATES
from .vertex_probes import VertexAutoMLProbe, VertexProbe
from .vocabulary import RuntimeProbe

_PROBES: Mapping[str, RuntimeProbe] = MappingProxyType(
    {
        "spark": SparkProbe(),
        "ray": RayProbe(),
        "bigquery": BigQueryProbe(),
        "vertex": VertexProbe(),
        "gce": GceProbe(),
        "gke": GkeProbe(),
        "vertex_automl": VertexAutoMLProbe(),
    }
)


def get_probe(runtime: str) -> RuntimeProbe:
    """Return the probe for ``runtime``, raising `ConfigError` on an unregistered runtime."""
    try:
        return _PROBES[runtime]
    except KeyError as exc:
        raise ConfigError(
            f"no runtime probe registered for {runtime!r}; known: {sorted(_PROBES)}"
        ) from exc


__all__ = [
    "_BATCH_TERMINAL",
    "_BQ_MAX_JOBS_SCAN",
    "_BQ_SCAN_SKEW",
    "_GCE_RUNNING_STATES",
    "_GCE_TERMINAL_STATES",
    "_PROBES",
    "_PROBE_TIMEOUT_S",
    "_RAY_JOB_STATES",
    "_SPARK_BATCH_STATES",
    "_SPARK_CLUSTER_STATES",
    "_VERTEX_CUSTOM_JOB_STATES",
    "_VERTEX_PIPELINE_STATES",
    "BigQueryProbe",
    "GceProbe",
    "GkeProbe",
    "RayProbe",
    "SparkProbe",
    "VertexAutoMLProbe",
    "VertexProbe",
    "_cancel_failure",
    "_rollup_bigquery_states",
    "_short_detail",
    "get_probe",
]
