"""Compute Engine Single-VM submitter — thin facade over ``gce``."""

from __future__ import annotations

from .code_delivery import VERTEX_BOOTSTRAP_CODE as VERTEX_BOOTSTRAP_CODE
from .gce.compute_api import authorized_session as _authorized_session
from .gce.compute_api import (
    delete_instance,
    get_instance,
    read_status_marker,
    resolve_gce_candidates,
)
from .gce.compute_api import insert_and_wait_running as _insert_and_wait_running
from .gce.compute_api import instance_url as _instance_url
from .gce.compute_api import poll_gce_instance as _poll_gce_instance
from .gce.compute_api import write_status_marker as _write_status_marker
from .gce.plan import ACTIVE_INSTANCE_STATES as _ACTIVE_INSTANCE_STATES
from .gce.plan import COMPUTE_API as _COMPUTE_API
from .gce.plan import COS_IMAGE as _COS_IMAGE
from .gce.plan import DEFAULT_BOOT_DISK_GB as _DEFAULT_BOOT_DISK_GB
from .gce.plan import GCE_ACCELERATOR_TYPES as _GCE_ACCELERATOR_TYPES
from .gce.plan import HTTP_TIMEOUT_S as _HTTP_TIMEOUT_S
from .gce.plan import POLL_INTERVAL_SECONDS as _POLL_INTERVAL_SECONDS
from .gce.plan import TERMINATED_INSTANCE_STATES as _TERMINATED_INSTANCE_STATES
from .gce.plan import WATCHDOG_CHECK_SECONDS as _WATCHDOG_CHECK_SECONDS
from .gce.plan import GceInstancePlan, plan_gce_job, status_object_path
from .gce.startup_script import build_gce_instance_spec_dict, build_gce_startup_script
from .gce.submit import build_parser as _build_parser
from .gce.submit import main, submit_gce

__all__ = [
    "_ACTIVE_INSTANCE_STATES",
    "_COMPUTE_API",
    "_COS_IMAGE",
    "_DEFAULT_BOOT_DISK_GB",
    "_GCE_ACCELERATOR_TYPES",
    "_HTTP_TIMEOUT_S",
    "_POLL_INTERVAL_SECONDS",
    "_TERMINATED_INSTANCE_STATES",
    "_WATCHDOG_CHECK_SECONDS",
    "GceInstancePlan",
    "_authorized_session",
    "_build_parser",
    "_insert_and_wait_running",
    "_instance_url",
    "_poll_gce_instance",
    "_write_status_marker",
    "build_gce_instance_spec_dict",
    "build_gce_startup_script",
    "delete_instance",
    "get_instance",
    "main",
    "plan_gce_job",
    "read_status_marker",
    "resolve_gce_candidates",
    "status_object_path",
    "submit_gce",
]

if __name__ == "__main__":  # pragma: no cover - CLI entry
    main()
