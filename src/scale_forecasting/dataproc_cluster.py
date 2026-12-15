"""The Dataproc **cluster** a Spark forecast run gets: its shape, its size, its lifetime.

Not the job that runs on it — that is `cluster_submit`. This module answers "what cluster, and how
does one come to exist", which has callers that never submit anything: `main` and `airflow_tasks`
provision **one** shared cluster for a run whose families would otherwise each create and delete
their own (a family finishing first would delete the cluster out from under the rest).

Three layers, read top to bottom:

* **shape** — `build_cluster` assembles the ``dataproc_v1.Cluster`` message; `worker_machine_type` /
  `master_machine_type` are the hardware catalogue behind it. They stay beside `cluster_sizing`
  because that sizes the executor for the machine `build_cluster` will provision, and a fleet sized
  for a machine other than the one created is a silent mis-shape.
* **size** — `cluster_sizing`, the cluster analog of `submit.plan_sizing`, returning a worker count
  as well as properties because a cluster's ceiling is physical and fixed at *create*.
* **lifetime** — create (walking zone/region capacity candidates), delete, and the shared-cluster
  provision/teardown pair the DAG orchestrator calls. Client-side teardown is only half of it:
  `build_lifecycle_config` puts an idle bound and an absolute age bound on the cluster itself, so a
  killed orchestrator leaves a cluster that reclaims itself rather than one that bills forever.

The GCP imports stay lazy inside the functions that touch the network so importing this module never
pulls the ``[spark]`` extra; the pure spec builders are import-free and unit-tested. The exact GPU
init-action + accelerator wiring is validated against a live cluster (deferred); the message shapes
are pinned here so the specs and their tests stay deterministic.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from datetime import timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .batch_infra import BatchInfra
from .capacity import (
    DEFAULT_POLICIES,
    HARD_CEILING,
    CapacityExhausted,
    CapacityLedger,
    CapacityPolicy,
    current_publisher,
)
from .capacity import walk as capacity_walk
from .cluster_deps import (
    VENV_ARCHIVE_METADATA_KEY as _VENV_ARCHIVE_METADATA_KEY,
)
from .cluster_deps import (
    VENV_DIR as _VENV_DIR,
)
from .cluster_deps import (
    VENV_DIR_METADATA_KEY as _VENV_DIR_METADATA_KEY,
)
from .cluster_deps import (
    resolve_cluster_deps as _resolve_cluster_deps,
)
from .cluster_deps import (
    stage_cluster_init as _stage_cluster_init,
)
from .compute_fallback import Candidate, resolve_candidates
from .errors import ConfigError, get_logger

if TYPE_CHECKING:
    from .config import RunConfig
    from .profiling.cost import ComputeProfile
    from .settings import Settings

_log = get_logger(__name__)


# Dataproc *cluster* image version (distinct from the Serverless runtime version): the 2.2 line on
# Debian 12, matching the Serverless runtime so on-cluster and batch code run the same stack.
_DEFAULT_IMAGE_VERSION = "2.2-debian12"

# The cluster a run gets when nothing sized it — `cluster_sizing` derives a worker count from the
# fan-out and only falls back here when profiling is switched off. A cluster's workers bill from
# create to delete, so unlike a Serverless batch the ceiling *is* this number: there is no
# Dataproc autoscaling policy behind it, and the honest statement of that is a derived, clamped
# count rather than a policy we do not have. Kept off the config so the run_id digest is unchanged.
_DEFAULT_WORKER_COUNT = 2

# Core counts for the two instance groups. Fixed, not config: the profiler derives the *executor*
# shape from the machine type, and letting a user pick both the machine and the shape gives two
# knobs that can disagree. `compute.machine_family` picks the family; these pick the size.
_MASTER_CORES = 4
_WORKER_CORES = 8
# What `machine_family="auto"` resolves to — today's shipped behaviour, so an existing config
# renders the identical cluster (and, since the field's default is unchanged, the identical run_id).
_AUTO_MACHINE_FAMILY = "n1"
_DEFAULT_MASTER_MACHINE = f"{_AUTO_MACHINE_FAMILY}-standard-{_MASTER_CORES}"
_DEFAULT_WORKER_MACHINE = f"{_AUTO_MACHINE_FAMILY}-standard-{_WORKER_CORES}"

# GPU worker machine + Vertex/Compute accelerator enum per short gpu_type. A T4 is an add-on card on
# an n1 worker; an L4 is bundled into a g2 machine. (Both still declare an AcceleratorConfig so
# Dataproc exposes the device to Spark.)
_GPU_WORKER_MACHINE = MappingProxyType(
    {
        "T4": "n1-standard-8",
        "L4": "g2-standard-8",
        "A100": "a2-highgpu-1g",
        "A100_80GB": "a2-ultragpu-1g",
    }
)
_GPU_ACCELERATOR_TYPE = MappingProxyType(
    {
        "T4": "nvidia-tesla-t4",
        "L4": "nvidia-l4",
        "A100": "nvidia-tesla-a100",
        "A100_80GB": "nvidia-a100-80gb",
    }
)

# The stock Dataproc GPU-driver install action — installs the NVIDIA driver on each node at create,
# so the executor's Python worker can use the GPU for the torch fit inside the pandas UDF.
_GPU_INIT_ACTION = "gs://goog-dataproc-initialization-actions-us-central1/gpu/install_gpu_driver.sh"
# The stock driver install compiles the NVIDIA kernel modules from source, which exceeds Dataproc's
# 10-minute default per-init-action timeout. Give it a generous ceiling so the build finishes (still
# well under the client-side create wait below).
_GPU_INIT_TIMEOUT = timedelta(minutes=30)

# GPU clusters pin the image sub-version; CPU clusters stay on the floating 2.2 line above.
#
# The reason is an incompatibility we do not control. `install_gpu_driver.sh` builds NVIDIA's kernel
# modules from source unless a prebuilt tarball is already cached, and that source calls
# ``pci_resize_resource`` with three arguments. Debian's 6.1.0-52 headers — which
# ``2.2.87-debian12`` boots — declare a fourth (``int exclude_bars``), so the compile stops at
# ``nv-pci.o``. It is not a timeout and not a transient: every released driver fails identically
# (550.142, 550.163.01, 570.172.08, 580.82.07), and so does Debian's own packaged
# ``nvidia-open-kernel-dkms`` — so neither the ``gpu-driver-version`` nor the
# ``gpu-driver-provider`` metadata knob reaches around it.
#
# ``2.2.85-debian12`` is the previous sub-minor and boots ``6.1.0-49``, where the build succeeds —
# and, for a deployment that has already built once, where the cached tarball skips the build
# entirely. Pinned on the GPU path only, so CPU clusters keep tracking the line. Revisit when NVIDIA
# adds a conftest for the new signature, or Debian updates its driver package.
_GPU_IMAGE_VERSION = "2.2.85-debian12"

# **This pin has a shelf life, and it expires quietly.** The cached driver tarball is what makes a
# GPU cluster create in minutes instead of ~17 minutes, and it was retained for a window measured
# from the image's release (roughly 2026-11-21 for ``2.2.85-debian12``). Re-verified live on
# 2026-12-05 via ``06_cluster_gpu.json`` (attempt 4): ``2.2.85-debian12`` remains active and
# compiles the NVIDIA driver cleanly from source on kernel ``6.1.0-49`` (~17 min create, 100/100
# Tesla T4 cells). Re-check ahead of Dataproc 2.2's 2027-03-31 end of support whether the driver
# builds cleanly on the current 2.2 line again, move the pin if it does not, and re-run smoke 06.
#
# The date is a constant rather than prose so `test_the_gpu_image_pin_is_still_in_date` fails the
# offline gate when it passes, ensuring someone re-checks the pin on a live GPU cluster.
_GPU_IMAGE_PIN_REVIEW_BY = "2027-02-01"

# How long to block on a control-plane operation — creating the cluster, deleting it — before
# giving up. These are the operations whose duration is genuinely bounded and has nothing to do with
# the size of the run: the slowest create observed is a GPU cluster building its driver at init,
# around twenty minutes, so two hours is generous by an order of magnitude and a wait that reaches
# it means Dataproc is stuck, not busy.
#
# It used to bound the *job* wait as well, and that was the bug of 2026-09-13 — a number chosen
# against how long a cluster takes to appear, silently governing how long a three-hour fit was
# allowed to run. The job wait is a different question with a different answer and now lives in its
# own setting (``BatchInfra.cluster_job_wait_seconds``), which is where the reasoning is written
# down.
_WAIT_TIMEOUT_SECONDS = 7200.0

# Dataproc's own bounds on ``LifecycleConfig``. The defaults live on `BatchInfra` (this module
# imports it, so they cannot live here without a cycle); the *limits* live here, with the builder
# that has to satisfy them. Rejecting an out-of-range value locally beats discovering it in a
# create that fails after the code is already staged.
_MIN_IDLE_TTL_SECONDS = 300
_MAX_LIFECYCLE_TTL_SECONDS = 14 * 86400


def cluster_name(run_id: str, spark_cluster_name: str | None, suffix: str | None = None) -> str:
    """The cluster name: the reuse target if set, else ``sf-cluster-<run_id>`` (Dataproc-legal).

    Dataproc cluster names must be lowercase alnum + hyphens, start with a letter, ≤ 51 chars, no
    trailing hyphen. The ``run_id`` is already a slug + hex digest, so the ``sf-cluster-`` prefix
    keeps it legal; clamp to 51 with no trailing hyphen.

    ``suffix`` distinguishes several clusters within one run — today only the hardware kind, when a
    run's cluster families split across CPU and GPU and get one right-sized cluster each (see
    `shared_clusters.shared_spark_cluster`). It is clamped *with* the suffix rather than after it,
    because appending to an already-clamped name is how two long run_ids end up sharing a name. A
    run needing only one cluster passes ``None`` and gets the unchanged name.
    """
    if spark_cluster_name:
        return spark_cluster_name
    if suffix:
        tail = f"-{suffix}"
        return f"sf-cluster-{run_id}"[: 51 - len(tail)].rstrip("-") + tail
    return f"sf-cluster-{run_id}"[:51].rstrip("-")


# --- pure: cluster spec + sizing (no network) ----------------------------------


def build_cluster(
    *,
    infra: BatchInfra,
    settings: Settings,
    project_id: str,
    name: str,
    hardware: str = "cpu",
    gpu_type: str | None = None,
    accelerator_count: int = 1,
    worker_count: int = _DEFAULT_WORKER_COUNT,
    venv_archive_uri: str | None = None,
    venv_init_uri: str | None = None,
    gpu_image_uri: str | None = None,
    zone: str | None = None,
    subnetwork_uri: str | None = None,
    machine_family: str = "auto",
) -> object:
    """Assemble the ``dataproc_v1.Cluster`` message for one run (pure — builds the message only).

    A master + ``worker_count`` workers on the resolved subnet, running as the compute SA with
    internal-IP-only networking (the same isolation the batch uses). ``hardware="gpu"`` puts an
    accelerator on each worker (`_GPU_WORKER_MACHINE`/`_GPU_ACCELERATOR_TYPE` by ``gpu_type``) so
    the executor's Python worker can use the device. A CPU cluster attaches no accelerator and runs
    the default worker machine. ``machine_family`` (``compute.machine_family``) picks the GCE family
    for the master and the CPU workers; a GPU worker's machine is fixed by its accelerator (see
    `worker_machine_type`).

    ``zone`` and ``subnetwork_uri`` are the capacity-failover overrides (see `compute_fallback`):
    ``zone=None`` (default) lets Dataproc auto-place within the subnet's region — the pre-failover
    behavior — while an explicit zone pins the create to it; ``subnetwork_uri=None`` uses the
    deployment subnet (``infra.subnetwork_uri``); a value overrides it for a cross-region attempt.

    The GPU **driver** is delivered one of two ways: with ``gpu_image_uri`` the cluster boots from a
    custom image that has the driver pre-baked (fast, repeatable — no per-create compile), so no
    GPU-driver init action is added and `image_version` is dropped in favour of that image. Without
    it (the fallback) the stock GPU-driver init action installs the driver on each node at create.

    Every cluster built here carries a ``LifecycleConfig`` (`build_lifecycle_config`) sized from
    ``infra`` — the server-side backstop for the case where our own teardown never runs because the
    orchestrator was killed. A reuse target gets none, because we did not create it and do not own
    when it ends.

    ``venv_archive_uri`` + ``venv_init_uri`` wire the packed-venv delivery: the archive URI (and the
    target dir) ride as cluster metadata, and `venv_init_uri` (the staged `_stage_cluster_init`
    script) becomes a `NodeInitializationAction` that unpacks the venv to `_VENV_DIR` on every node
    at create — so driver + executors share the absolute interpreter (`build_job` points Spark's
    Python there). Both are required together for a forecast cluster; omitting them (the
    pure-builder tests) yields a bare cluster with no venv metadata or init action.
    """
    from google.cloud import dataproc_v1 as dataproc

    zone_uri = zone or ""  # empty = Dataproc auto-places within the subnet's region
    subnet = subnetwork_uri or infra.subnetwork_uri

    metadata: dict[str, str] = {}
    if venv_archive_uri:
        metadata[_VENV_ARCHIVE_METADATA_KEY] = venv_archive_uri
        metadata[_VENV_DIR_METADATA_KEY] = _VENV_DIR

    # A GPU cluster boots from the pre-baked custom image when one is supplied; otherwise it
    # installs the driver at create time (the fallback). This gates several GPU-only knobs below.
    use_gpu_image = hardware == "gpu" and bool(gpu_image_uri)

    gce_kwargs: dict[str, Any] = {}
    if hardware == "gpu":
        if not use_gpu_image:
            # Fallback (no pre-baked image): the stock init action installs the driver at create.
            # Skip its cuDNN + NCCL install — both compile from source (the whole GPU-stack build
            # can run ~150 min on small nodes and is what stalls the cluster create), and we don't
            # need the system copies (the deep-learning wheel bundles its own cuDNN/NCCL). The
            # action gates both on a non-empty cuDNN version; an empty metadata value reads back as
            # empty, so it installs the base driver + CUDA only.
            metadata["cudnn-version"] = ""
        # The NVIDIA kernel modules are unsigned, which Secure Boot (on by default in the Dataproc
        # image) refuses to load — whether they were baked into the custom image or built by the
        # init action. Turn Secure Boot off on the GPU cluster's VMs so the driver loads, keeping
        # vTPM + integrity monitoring on. CPU clusters keep the stronger default (Secure Boot on).
        gce_kwargs["shielded_instance_config"] = dataproc.ShieldedInstanceConfig(
            enable_secure_boot=False,
            enable_vtpm=True,
            enable_integrity_monitoring=True,
        )

    gce = dataproc.GceClusterConfig(
        subnetwork_uri=subnet,
        service_account=infra.compute_sa,
        internal_ip_only=True,
        zone_uri=zone_uri,
        metadata=metadata,
        **gce_kwargs,
    )
    # A custom image is set per instance group (master + workers), not on SoftwareConfig; it carries
    # its own Dataproc version, so `image_version` is omitted when one is used.
    image_kwargs: dict[str, Any] = {"image_uri": gpu_image_uri} if use_gpu_image else {}

    master = dataproc.InstanceGroupConfig(
        num_instances=1,
        machine_type_uri=master_machine_type(machine_family),
        **image_kwargs,
    )

    init_actions: list[Any] = []
    # Unpack the venv first so it's in place before any downstream action; the GPU driver install
    # (below) is independent and appended after.
    if venv_init_uri:
        init_actions.append(dataproc.NodeInitializationAction(executable_file=venv_init_uri))
    if hardware == "gpu":
        worker_machine, accelerators = _gpu_worker(gpu_type, accelerator_count=accelerator_count)
        if not use_gpu_image:
            # No pre-baked driver image: install the driver on each node at create time. (With a
            # pre-baked image the driver is already on disk, so no init action is needed.)
            init_actions.append(
                dataproc.NodeInitializationAction(
                    executable_file=_GPU_INIT_ACTION,
                    execution_timeout=_GPU_INIT_TIMEOUT,
                )
            )
    else:
        worker_machine, accelerators = worker_machine_type("cpu", None, machine_family), []

    worker = dataproc.InstanceGroupConfig(
        num_instances=worker_count,
        machine_type_uri=worker_machine,
        accelerators=accelerators,
        **image_kwargs,
    )
    software_kwargs: dict[str, Any] = {
        # Dynamic allocation lets the job scale executors within the cluster to the run's fan-out.
        "properties": {"spark:spark.dynamicAllocation.enabled": "true"},
    }
    if not use_gpu_image:
        # A *cluster* image version (2.2-debian12), distinct from the Serverless *runtime* version.
        # Omitted on the custom-image path (the image pins its own version). A GPU cluster takes the
        # pinned sub-minor instead — see `_GPU_IMAGE_VERSION` for the driver build that forces it.
        software_kwargs["image_version"] = (
            _GPU_IMAGE_VERSION if hardware == "gpu" else _DEFAULT_IMAGE_VERSION
        )
    software = dataproc.SoftwareConfig(**software_kwargs)

    # The server-side backstop behind our own teardown — see `build_lifecycle_config`. Attached to
    # every cluster we create, and to no cluster we merely reuse (we do not own those lifetimes).
    lifecycle = build_lifecycle_config(
        infra.cluster_idle_ttl_seconds, infra.cluster_max_age_seconds
    )
    lifecycle_kwargs: dict[str, Any] = {"lifecycle_config": lifecycle} if lifecycle else {}

    return dataproc.Cluster(
        project_id=project_id,
        cluster_name=name,
        config=dataproc.ClusterConfig(
            gce_cluster_config=gce,
            master_config=master,
            worker_config=worker,
            software_config=software,
            initialization_actions=init_actions,
            **lifecycle_kwargs,
        ),
    )


def build_lifecycle_config(idle_ttl_seconds: int, max_age_seconds: int) -> Any | None:
    """The ``LifecycleConfig`` bounding a cluster's lifetime, or ``None`` if both bounds are off.

    The server-side backstop behind our own teardown, and the only one that survives the
    orchestrator dying: a ``finally`` cannot run in a process that was killed, and a Dataproc
    cluster left behind that way bills until a human notices. See the block on `BatchInfra`.

    ``idle_delete_ttl`` reclaims a cluster with no YARN application; ``auto_delete_ttl`` is the
    absolute wall for a cluster that stays busy doing the wrong thing. Either is disabled with 0.
    Both are validated against Dataproc's own limits, because a rejected create wastes the staging
    that already happened, and the value came from an env var a human typed.
    """
    from google.cloud import dataproc_v1 as dataproc

    if idle_ttl_seconds and not _MIN_IDLE_TTL_SECONDS <= idle_ttl_seconds <= (
        _MAX_LIFECYCLE_TTL_SECONDS
    ):
        raise ConfigError(
            f"cluster idle ttl {idle_ttl_seconds}s outside Dataproc's "
            f"{_MIN_IDLE_TTL_SECONDS}–{_MAX_LIFECYCLE_TTL_SECONDS}s range (0 disables it)"
        )
    if max_age_seconds and not 0 < max_age_seconds <= _MAX_LIFECYCLE_TTL_SECONDS:
        raise ConfigError(
            f"cluster max age {max_age_seconds}s outside Dataproc's "
            f"1–{_MAX_LIFECYCLE_TTL_SECONDS}s range (0 disables it)"
        )
    kwargs: dict[str, Any] = {}
    if idle_ttl_seconds:
        kwargs["idle_delete_ttl"] = timedelta(seconds=idle_ttl_seconds)
    if max_age_seconds:
        kwargs["auto_delete_ttl"] = timedelta(seconds=max_age_seconds)
    return dataproc.LifecycleConfig(**kwargs) if kwargs else None


def master_machine_type(machine_family: str = "auto") -> str:
    """The GCE machine type for the cluster's master (pure). Always CPU — it schedules."""
    return f"{_resolve_machine_family(machine_family)}-standard-{_MASTER_CORES}"


def _resolve_machine_family(machine_family: str) -> str:
    """``compute.machine_family`` → a GCE family prefix, with ``"auto"`` resolved (pure)."""
    return _AUTO_MACHINE_FAMILY if machine_family == "auto" else machine_family


def worker_machine_type(
    hardware: str, gpu_type: str | None = None, machine_family: str = "auto"
) -> str:
    """The GCE machine type this run's workers get (pure).

    The one place the answer lives, because `build_cluster` provisions against it and
    `cluster_sizing` sizes the executor that will run on it — two readings of the same fact,
    and a fleet sized for a machine other than the one created is a silent mis-shape. Raises on
    an unknown ``gpu_type``: a Dataproc cluster supports T4 or L4 (unlike Serverless, L4-only).

    ``machine_family`` (``compute.machine_family``) selects the family for a **CPU** worker; the
    size stays `_WORKER_CORES`, because the profiler derives the executor shape from the machine
    rather than the other way round. It is **ignored on GPU**, and that is a platform fact, not an
    oversight: the accelerator dictates the machine (a T4 is an add-on card that only attaches to
    n1, an L4 comes bundled inside g2), so honouring a family here would ask for a shape GCE will
    not sell. A run whose families span both hardware kinds therefore gets its CPU workers on the
    chosen family and its GPU workers on the accelerator's — the honest answer for each.
    """
    if hardware != "gpu":
        return f"{_resolve_machine_family(machine_family)}-standard-{_WORKER_CORES}"
    gt = gpu_type or "T4"
    try:
        return _GPU_WORKER_MACHINE[gt]
    except KeyError:
        raise ConfigError(
            f"unsupported gpu_type '{gt}' for a Dataproc cluster; "
            f"supported: {sorted(_GPU_WORKER_MACHINE)}"
        ) from None


def _gpu_worker(gpu_type: str | None, *, accelerator_count: int = 1) -> tuple[str, list[Any]]:
    """The (worker machine type, [AcceleratorConfig]) for a GPU cluster worker (pure)."""
    from google.cloud import dataproc_v1 as dataproc

    machine = worker_machine_type("gpu", gpu_type)
    accel = dataproc.AcceleratorConfig(
        accelerator_type_uri=_GPU_ACCELERATOR_TYPE[gpu_type or "T4"],
        accelerator_count=max(1, int(accelerator_count)),
    )
    return machine, [accel]


def cluster_sizing(
    cfg: RunConfig,
    models: list[str] | None = None,
    *,
    hardware: str = "cpu",
    gpu_type: str | None = None,
    max_workers: int | None = None,
    profile: ComputeProfile | None = None,
) -> tuple[int | None, dict[str, str], dict[str, Any]]:
    """``(worker count, job properties, audit record)`` this run's shape implies (pure).

    The cluster analog of `submit.plan_sizing`, and it returns one thing more: a batch's
    fleet is entirely a property, while a cluster's ceiling is a physical worker count fixed at
    create — so the caller feeds the count to `build_cluster` and the properties to `build_job`.
    `resources.cluster.plan_dataproc_cluster` does the arithmetic; this only assembles its inputs.

    **The unit sized against is a task, not a cell** — the bucket count
    (`engines.spark_io.default_bucket_count`), each bucket holding
    ``compute.bucket_target_cells`` cells that run *sequentially* in one pandas frame. Sizing
    against cells would ask for that many times more workers than the fan-out can keep busy, and
    on a cluster an idle worker is a billed VM rather than an unclaimed quota slot.

    **Most of the win needs no measurement**: the executor shape, the thread pins, the
    device-aware ``spark.task.cpus`` and the worker count all follow from the machine type and the
    fan-out alone. The memory *split* is what a profile buys, and — as on the batch path — it
    cannot be measured here, because the cluster's shape is fixed at *create*, before any of our
    code runs on it. So ``profile`` is a previous run's measurement, resolved by
    `profiling.source.profile_for_run` and handed in; this function stays pure and never goes
    looking.

    The third element is the audit record (`resources.audit.sizing_telemetry`) — plan, translation
    and the evidence behind them — stamped onto the run header by `submit_cluster_job` so a cluster
    run's sizing is as readable after the fact as a batch's.

    ``max_workers`` is the operator's ceiling, defaulting to ``compute.max_executors`` so an
    orchestrated run can set one at all; ``compute.profile.mode == "off"`` returns
    ``(None, {}, {})``, the documented escape hatch back to the pre-profiler two-worker cluster —
    nothing is decided, so there is nothing to record.
    """
    if cfg.compute.profile.mode == "off":
        return None, {}, {}

    # `device_memory_bytes` lives with the Ray engine because that is where the device table is
    # maintained; one table, consulted by every runtime, beats a second copy that drifts.
    from .engines.ray_io import device_memory_bytes
    from .engines.spark_io import default_bucket_count
    from .models import get_model
    from .resources.audit import sizing_telemetry
    from .resources.cluster import plan_dataproc_cluster

    executed = models if models is not None else cfg.models
    families: list[str] = []
    for name in executed:
        family = get_model(name).family
        if family not in families:
            families.append(family)

    gpu = hardware == "gpu"
    fraction = cfg.compute.gpu_fraction
    plan, translation = plan_dataproc_cluster(
        profile,
        families,
        default_bucket_count(cfg, executed),
        machine_type=worker_machine_type(hardware, gpu_type, cfg.compute.machine_family),
        # Every GPU cluster we build attaches exactly one card per worker (`_gpu_worker`).
        accelerators=1 if gpu else 0,
        gpu=gpu,
        device_bytes=device_memory_bytes(gpu_type or cfg.compute.gpu_type) if gpu else None,
        static_gpu_fraction=float(fraction) if isinstance(fraction, float) else None,
        # As on the batch path: an explicit argument wins over `compute.max_executors`, which is
        # the same ceiling expressed where an orchestrated run can actually reach it.
        max_workers=max_workers if max_workers is not None else cfg.compute.max_executors,
        # See the same call in `submit.sizing_properties`: a controlled-measurement run
        # unpins the native thread pools so `effective_cores` measures the library, not the cap.
        pin_threads=not cfg.compute.profile.unpins_threads,
    )
    _log.info("cluster sizing: %s", translation.to_dict())
    return (
        translation.worker_count,
        translation.properties,
        sizing_telemetry(plan, translation=translation, profile=profile),
    )


# --- I/O: the cluster's lifetime -----------------------------------------------


def _cluster_client(region: str) -> object:  # pragma: no cover - thin client factory
    from google.api_core.client_options import ClientOptions
    from google.cloud import dataproc_v1 as dataproc

    return dataproc.ClusterControllerClient(
        client_options=ClientOptions(api_endpoint=f"{region}-dataproc.googleapis.com:443")
    )


def _create_cluster(
    client: Any, project_id: str, region: str, cluster: object
) -> None:  # pragma: no cover - live Dataproc I/O, exercised by the @gcp smoke
    """Create the cluster and block until it's RUNNING (raises on a create error)."""
    op = client.create_cluster(
        request={"project_id": project_id, "region": region, "cluster": cluster}
    )
    op.result(timeout=_WAIT_TIMEOUT_SECONDS)


def _explain_create_failure(
    exc: Exception, gpu_image_uri: str | None, hardware: str | None = None
) -> Exception:
    """Return the exception to raise for a non-capacity create failure (pure).

    Passes almost everything straight through. What it rewrites is a *retired image version*, and
    only on the two GPU paths that carry a version the operator never chose and cannot find in any
    config. A CPU create runs on the floating alias, which resolves forward and never retires, so
    a retirement error there is about something the operator did pin and is left alone.

    The two rewritten cases differ in what has to change. A pre-baked custom image has the
    sub-minor it was built from baked in and cannot move, so the way out is to stop using it or to
    rebuild it. A stock GPU create is pinned in *our* code (`_GPU_IMAGE_VERSION`), so the way out
    is to move or drop that pin — and the error should say so rather than send someone hunting
    through their config for a version string that is not there.

    Note what is *not* claimed: nothing here re-bakes or reroutes. Both pins have an expiry the
    product cannot see, and the honest response to hitting one is to say so.
    """
    from .compute_fallback import is_retired_image_error
    from .errors import EngineError

    if not is_retired_image_error(exc):
        return exc
    if gpu_image_uri:
        return EngineError(
            f"Dataproc refused the custom GPU image {gpu_image_uri}: the Dataproc version baked "
            f"into it has been retired, and a baked image cannot move to a newer one. Unset "
            f"SF_GPU_IMAGE to use the fallback (stock image + the GPU-driver init action, which "
            f"compiles the driver at create), or rebuild the image from a current version. "
            f"Underlying error: {exc}"
        )
    if hardware == "gpu":
        return EngineError(
            f"Dataproc retired image version {_GPU_IMAGE_VERSION}, which GPU clusters are pinned "
            f"to because the GPU-driver init action cannot compile NVIDIA's kernel modules on the "
            f"kernel newer images boot (see _GPU_IMAGE_VERSION in dataproc_cluster.py). This pin "
            f"is in the code, not in your config. Check whether the driver builds on the current "
            f"{_DEFAULT_IMAGE_VERSION} line again — if it does, the pin can be dropped; if not, "
            f"move it to the newest sub-minor that still builds, or supply a pre-baked driver "
            f"image via SF_GPU_IMAGE. Underlying error: {exc}"
        )
    return exc


def _attempt_cluster_at(
    cand: Candidate, *, project_id: str, name: str, build_kwargs: dict[str, Any]
) -> Candidate:  # pragma: no cover - live Dataproc I/O, exercised by the @gcp smoke
    """One attempt: build the cluster pinned to this candidate's zone/subnet and create it there."""
    cluster = build_cluster(
        name=name, zone=cand.zone, subnetwork_uri=cand.subnetwork_uri, **build_kwargs
    )
    _log.info("attempting cluster %s at %s", name, cand.label)
    _create_cluster(_cluster_client(cand.region), project_id, cand.region, cluster)
    _log.info("cluster %s created at %s", name, cand.label)
    return cand


def _describe_candidate_failure(
    cand: Candidate, exc: Exception, *, project_id: str, name: str
) -> str:  # pragma: no cover - live Dataproc I/O, exercised by the @gcp smoke
    """Tear down whatever the failed create left behind, then hand the walk the failure text.

    A create that errors mid-provision can still leave a resource, and it has to go before the hop
    — and before this candidate can be attempted again on a later pass.
    """
    _delete_cluster(_cluster_client(cand.region), project_id, cand.region, name)
    return str(exc) or repr(exc)


def _apply_quota_preflight(
    candidates: list[Candidate],
    *,
    project_id: str,
    build_kwargs: dict[str, Any],
    ledger: CapacityLedger,
) -> tuple[list[Candidate], dict[str, int]]:
    """Drop the candidates whose region cannot host this cluster; size the ones that can.

    Returns ``(survivors, worker count by region)``. A region absent from the second is asking for
    exactly the worker count that was planned.

    A Dataproc create that runs out of quota is not cheap — the API accepts it, provisions what it
    can, and reports the shortfall minutes later — so the same trade the Ray path makes applies
    here: one HTTP GET buys the answer that a create would otherwise charge for. What differs is
    the shape of the answer. Candidates are **zonal** while these meters are **regional**, so the
    read is per distinct region and its verdict lands on every candidate in it; and a clamp lowers
    a physical worker count rather than an autoscaling ceiling, because a cluster's size is fixed at
    create.

    Blocked regions are recorded in ``ledger`` as a `capacity.HARD_CEILING` per candidate label with
    ``elapsed_seconds=0`` — honest, since nothing was spent — which both explains the omission in
    telemetry and puts those labels in `CapacityLedger.dead_candidates` so a later pass of the walk
    cannot pick them back up.

    Degrades to "everything as planned" if the read fails. A diagnostic that can block a launch is
    worse than no diagnostic.
    """
    from .quota.demands import clamp_worker_count, preflight_cluster

    _quota_mod = sys.modules.get("scale_forecasting.quota")
    eff_preflight = getattr(_quota_mod, "preflight_cluster", preflight_cluster)

    hardware = build_kwargs.get("hardware", "cpu")
    gpu_type = build_kwargs.get("gpu_type")
    machine_family = build_kwargs.get("machine_family", "auto")
    workers = int(build_kwargs.get("worker_count") or _DEFAULT_WORKER_COUNT)
    regions = list(dict.fromkeys(cand.region for cand in candidates))

    try:
        preflights = eff_preflight(
            regions,
            project_id,
            master_machine_type=master_machine_type(machine_family),
            worker_machine_type=worker_machine_type(hardware, gpu_type, machine_family),
            worker_count=workers,
            gpu_type=gpu_type if hardware == "gpu" else None,
            # Every GPU cluster we build attaches exactly one card per worker (`_gpu_worker`).
            accelerators_per_worker=1 if hardware == "gpu" else 0,
        )
    except Exception as exc:  # noqa: BLE001 - a diagnostic must never sink a launch
        _log.debug("quota preflight unavailable (non-fatal): %r", exc)
        return candidates, {}

    granted: dict[str, int] = {}
    blocked: set[str] = set()
    for region, preflight in preflights.items():
        ledger.preflight.append(preflight.to_dict())
        for line in preflight.render():
            _log.info("%s", line)
        if preflight.blocked:
            _log.warning(
                "quota preflight rules out %s without attempting a create: %s",
                region,
                preflight.block_reason,
            )
            blocked.add(region)
            continue
        granted[region] = clamp_worker_count(workers, preflight)

    for cand in candidates:
        if cand.region in blocked:
            reason = preflights[cand.region].block_reason
            ledger.record(cand.label, HARD_CEILING, f"quota preflight: {reason}", 0.0)
    return [cand for cand in candidates if cand.region not in blocked], granted


def _create_cluster_across_candidates(
    candidates: list[Candidate],
    *,
    project_id: str,
    name: str,
    build_kwargs: dict[str, Any],
    policy: CapacityPolicy | None = None,
    ledger: CapacityLedger | None = None,
    on_state: Callable[[CapacityLedger], None] | None = None,
    preflight: bool = True,
) -> Candidate:  # pragma: no cover - orchestrates live Dataproc I/O, exercised by the @gcp smoke
    """Create the cluster, walking ``candidates`` until one has room; return the one that won.

    Compute capacity is zonal and stocks out transiently (`compute_fallback`): the first candidate
    is the deployment region with auto-zone placement — identical to the pre-failover single attempt
    — so a run that would have succeeded takes the same first step. Each attempt targets its
    candidate's region (the regional cluster client) and pins its zone + subnet via `build_cluster`.

    The loop is `capacity.walk`, shared with the Vertex Ray path. **This makes the Dataproc walk
    more patient than it was in two ways, both deliberate.** It now comes *back* to a stocked-out
    zone after a back-off instead of walking the list once, and it now hops on a failure it cannot
    classify instead of re-raising (see `capacity.classify` for why that default is inverted). What
    still stops it at once is a `capacity.CONFIG_FAULT` — a bad machine type, a permission, a
    retired image — because another zone cannot fix any of those.

    Before the first create, `_apply_quota_preflight` reads each distinct region's Compute Engine
    allowance: a region that cannot seat even one worker is recorded as a `capacity.HARD_CEILING`
    and never attempted, and a region that can seat fewer workers than were planned gets a cluster
    sized to what it will grant. ``preflight=False`` (``compute.capacity.preflight``) skips the
    read; the walk then behaves exactly as it did before it existed.

    ``policy`` defaults to the shipped Dataproc-cluster patience; callers with a config pass
    ``cfg.compute.capacity.policy_for("dataproc_cluster")``. ``on_state`` publishes
    ``AWAITING_CAPACITY`` mid-walk, defaulting to whatever `capacity.publishing_to` installed for
    this family (`job_launch` does).
    """
    ledger = ledger if ledger is not None else CapacityLedger(service="dataproc_cluster")
    granted: dict[str, int] = {}
    if preflight:
        candidates, granted = _apply_quota_preflight(
            candidates, project_id=project_id, build_kwargs=build_kwargs, ledger=ledger
        )
    if not candidates:
        ledger.exhausted = True
        publish = on_state if on_state is not None else current_publisher()
        if publish is not None:
            publish(ledger)
        raise CapacityExhausted(
            "dataproc_cluster: quota preflight ruled out every candidate region; "
            "no create was attempted",
            ledger,
        )

    def attempt(cand: Candidate) -> Candidate:
        workers = granted.get(cand.region)
        kwargs = build_kwargs if workers is None else {**build_kwargs, "worker_count": workers}
        return _attempt_cluster_at(cand, project_id=project_id, name=name, build_kwargs=kwargs)

    try:
        return capacity_walk(
            candidates,
            attempt,
            ledger=ledger,
            policy=policy or DEFAULT_POLICIES["dataproc_cluster"],
            label=lambda cand: cand.label,
            describe_failure=lambda cand, exc: _describe_candidate_failure(
                cand, exc, project_id=project_id, name=name
            ),
            on_state=on_state if on_state is not None else current_publisher(),
        )
    except CapacityExhausted:
        raise
    except Exception as exc:
        # The walk re-raises a CONFIG_FAULT verbatim, which is right for every case but one: a
        # retired image on a GPU create names a version the operator never chose — it came from a
        # baked image or from our own pin. Rewrite only that.
        explained = _explain_create_failure(
            exc, build_kwargs.get("gpu_image_uri"), build_kwargs.get("hardware")
        )
        if explained is exc:
            raise
        raise explained from exc


def _delete_cluster(
    client: Any, project_id: str, region: str, name: str
) -> None:  # pragma: no cover - live Dataproc I/O, exercised by the @gcp smoke
    """Delete the cluster, block until gone (best-effort — a delete error is logged, not raised)."""
    try:
        op = client.delete_cluster(
            request={"project_id": project_id, "region": region, "cluster_name": name}
        )
        op.result(timeout=_WAIT_TIMEOUT_SECONDS)
    except Exception as exc:  # noqa: BLE001 - teardown is best-effort; never mask the run's outcome
        _log.warning("cluster %s delete failed (non-fatal, may need manual cleanup): %r", name, exc)


def provision_shared_cluster(
    cfg: RunConfig,
    *,
    run_id: str,
    use_gpu: bool,
    gpu_type: str | None = None,
    settings: Settings | None = None,
    infra: BatchInfra | None = None,
    models: list[str] | None = None,
    worker_count: int | None = None,
    max_workers: int | None = None,
    name_suffix: str | None = None,
) -> tuple[str, str]:  # pragma: no cover - live Dataproc I/O, exercised by the @gcp smoke
    """Create one shared ephemeral Dataproc cluster for a run's families; return ``(name, region)``.

    The multi-family analog of `submit_cluster_job`'s create step. When a run has more than one
    ephemeral cluster family the DAG orchestrator provisions **one** cluster here rather than let
    each family create its own: every family derives the same ``sf-cluster-<run_id>`` name and would
    each create *and* tear it down, so a family finishing first deletes the cluster out from under
    the others (``cluster is in state DELETING and cannot accept jobs``). The caller decides how
    many of these a run gets: `shared_clusters.shared_spark_cluster` calls this **once per hardware
    kind**, passing ``name_suffix`` to keep the names distinct, because a Dataproc cluster has
    exactly one worker machine type and so cannot be CPU and GPU at once. (The shared *Ray* cluster
    is one cluster for both, and that asymmetry is real rather than an inconsistency — a Vertex Ray
    cluster carries separate CPU and GPU worker pools.) The caller threads the name **and region**
    into every cluster family's
    `submit_cluster_job` as the ``spark_cluster_name``/``spark_cluster_region`` reuse target (each
    submits its own failure-isolated job to the region the cluster landed in, no per-family
    create/delete) and tears it down once via `teardown_shared_cluster` after all families join.
    Like the single-family path the create walks zone/region candidates (`compute_fallback`), so
    the returned region may differ from the deployment region on a capacity hop.

    Sized like the single-family path: ``models`` is the union of the cluster families' models —
    the only ones that will ever land here — so the worker count follows *their* fan-out rather
    than the whole run's (a run whose native/Ray families dwarf its Spark ones would otherwise buy
    idle VMs). ``worker_count`` overrides the derivation; ``max_workers`` caps it.
    """
    from .profiling.source import profile_for_run
    from .settings import Settings

    settings = settings or Settings.resolve()
    infra = infra or BatchInfra.resolve()
    name = cluster_name(run_id, None, name_suffix)
    venv_archive_uri = _resolve_cluster_deps(cfg, infra)
    venv_init_uri = _stage_cluster_init(infra)
    derived_workers, _properties, _sizing = cluster_sizing(
        cfg,
        models,
        hardware="gpu" if use_gpu else "cpu",
        gpu_type=gpu_type,
        max_workers=max_workers,
        profile=profile_for_run(cfg, settings=settings),
    )
    workers = worker_count if worker_count is not None else derived_workers
    workers = workers if workers is not None else _DEFAULT_WORKER_COUNT
    _log.info(
        "provisioning shared Dataproc cluster %s: use_gpu=%s workers=%d",
        name,
        use_gpu,
        workers,
    )
    candidates = resolve_candidates(settings=settings, infra=infra)
    landed = _create_cluster_across_candidates(
        candidates,
        project_id=settings.project_id,
        name=name,
        build_kwargs={
            "infra": infra,
            "settings": settings,
            "project_id": settings.project_id,
            "hardware": "gpu" if use_gpu else "cpu",
            "gpu_type": gpu_type,
            "worker_count": workers,
            "venv_archive_uri": venv_archive_uri,
            "venv_init_uri": venv_init_uri,
            "gpu_image_uri": infra.gpu_image_uri,
            "machine_family": cfg.compute.machine_family,
        },
        policy=cfg.compute.capacity.policy_for("dataproc_cluster"),
        preflight=cfg.compute.capacity.preflight,
    )
    return name, landed.region


def teardown_shared_cluster(
    name: str, region: str, settings: Settings | None = None
) -> None:  # pragma: no cover - live Dataproc I/O, exercised by the @gcp smoke
    """Delete the shared ephemeral Dataproc cluster (best-effort — a delete error is logged).

    Deletes in ``region`` — the one `provision_shared_cluster` landed in, which a capacity hop may
    have moved off the deployment region.
    """
    from .settings import Settings

    settings = settings or Settings.resolve()
    _delete_cluster(_cluster_client(region), settings.project_id, region, name)


DEFAULT_WORKER_COUNT = _DEFAULT_WORKER_COUNT


def cluster_client(*args: Any, **kwargs: Any) -> Any:
    """Shared internal helper delegating to `_cluster_client`."""
    return _cluster_client(*args, **kwargs)


def create_cluster_across_candidates(*args: Any, **kwargs: Any) -> Any:
    """Shared internal helper delegating to `_create_cluster_across_candidates`."""
    return _create_cluster_across_candidates(*args, **kwargs)


def delete_cluster(*args: Any, **kwargs: Any) -> Any:
    """Shared internal helper delegating to `_delete_cluster`."""
    return _delete_cluster(*args, **kwargs)
