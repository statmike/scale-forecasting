"""Ray hardware device memory, accelerator maps, and pool unit shapes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

from ...resources.catalog import machine_cores, machine_memory_bytes
from ...resources.fleet import (
    UnitShape,
)

if TYPE_CHECKING:
    from ...config import RunConfig
from types import MappingProxyType

from ...errors import get_logger

_log = get_logger(__name__)


_GPU_FAMILY: Final = "deep_learning"

# Device memory per supported accelerator — the denominator when auto-calibration turns a measured
# peak-memory footprint into a GPU fraction. Per *device*, not per node (a node may carry several,
# which is `accelerator_count`). Getting this wrong is silently expensive in both directions: too
# small under-packs the device (paying for GPU we don't use), too large over-packs it (OOM).
_DEVICE_MEMORY_BYTES = MappingProxyType(
    {
        "T4": 16 * 1024**3,  # NVIDIA Tesla T4 — 16 GiB
        "L4": 24 * 1024**3,  # NVIDIA L4 — 24 GiB
        "A100": 40 * 1024**3,  # NVIDIA A100 40GB — 40 GiB
        "A100_80GB": 80 * 1024**3,  # NVIDIA A100 80GB — 80 GiB
    }
)
# Fallback for an unrecognised accelerator: assume the smallest device we know, so an unknown GPU
# under-packs (wastes capacity) rather than over-packs (OOMs the run).
_DEFAULT_DEVICE_MEMORY_BYTES = min(_DEVICE_MEMORY_BYTES.values())

# Accelerator type strings Vertex expects, keyed by the config's short ``gpu_type``.
_ACCELERATOR_TYPES = MappingProxyType(
    {
        "T4": "NVIDIA_TESLA_T4",
        "L4": "NVIDIA_L4",
        "A100": "NVIDIA_TESLA_A100",
        "A100_80GB": "NVIDIA_A100_80GB",
    }
)

# Each accelerator attaches to one machine family: a T4 is an add-on card on an N1 VM, an L4 is
# bundled into a G2 VM, and A100 / A100_80GB ride A2 VMs. Sizing/creation must pair the two
# correctly, so the gpu machine type is validated against the chosen ``gpu_type`` at plan time.
_GPU_MACHINE_PREFIX = MappingProxyType(
    {
        "T4": "n1-",
        "L4": "g2-",
        "A100": "a2-",
        "A100_80GB": "a2-ultragpu-",
    }
)

# When ``gpu_fraction == "auto"`` we can't run the live calibration at *submit* time (no cluster
# yet) to size the pool, so sizing uses this nominal fraction (→ 2 NeuralProphet slots per T4). The
# on-cluster `calibrate_gpu_fraction` refines the *actual* ``num_gpus`` per task once a T4 is
# available; the node count is fixed at create time, so only the sizing math uses this.
#
# It is also the answer when the calibration cannot measure — which, until the probe was moved onto
# a GPU worker (`_measure_np_peaks_on_device`), was *every run*. Treat a change to this number as a
# change to real fleet density, not as a change to a default nobody reaches.
_NOMINAL_AUTO_FRACTION = 0.5

# How long to wait for the calibration probes before giving up and using the nominal fraction. The
# probes are three NeuralProphet fits on whole devices; generous, because the alternative to waiting
# is sizing the entire run off a guess, and bounded, because a GPU pool that never scales must not
# hang the driver.
_CALIBRATION_TIMEOUT_S = 600.0

# Clamp calibrated fractions to a sane band: below this a single task barely uses the GPU (packing
# overhead dominates), above 1.0 is meaningless (one task can't want more than a whole device).
#
# The floor is a *default*. `catalog.device_floor_fraction` lowers it on a node whose cores would
# have run more cells than ``0.1`` permits, because a card split ten ways on a sixteen-core node is
# the device axis idling cores — read that function before changing this number.
_MIN_FRACTION = 0.1

# Safety ceiling on chunk count, mirroring spark_io's bucket ceiling: even a huge run shouldn't
# shatter into an unbounded number of tiny Ray tasks (scheduler overhead, tiny writes).
_MAX_CHUNKS = 100_000


# --- pure: which models want a GPU ---------------------------------------------


def split_gpu_cpu_models(
    cfg: RunConfig, models: list[str] | None = None, *, use_gpu: bool | None = None
) -> tuple[list[str], list[str]]:
    """Partition the executed models into ``(gpu_models, cpu_models)`` by family (pure).

    A model routes to the GPU pool iff its registered ``family`` is ``deep_learning``
    (NeuralProphet) — the only family a GPU helps — **and this job actually has a GPU pool**.
    Everything else (statistical/ml) is CPU. ``models`` is the executed subset (`main.run`);
    ``None`` means ``cfg.models``. ``use_gpu`` overrides the flat ``compute.use_gpu`` with the
    family's resolved hardware, the same way `plan_cluster` takes it.

    **The ``use_gpu`` half is what keeps a GPU-less job from planning a cluster with no workers.**
    A deep-learning model still runs without a GPU — it falls back to CPU inside the cell — so with
    no GPU pool its cells belong to the CPU pool, not to a pool that will not exist. Splitting on
    family alone put them in ``gpu_models``, whose cells were then zeroed because ``use_gpu`` was
    False, while ``cpu_models`` was empty because every executed model was deep-learning: both pools
    derived 0 nodes and the run hung on a head-only cluster with nothing to schedule on. That is not
    an exotic config — ``deep_learning`` resolves to ``hardware="cpu"`` whenever ``compute.use_gpu``
    is left at its default, so ``{"python_runtime": "ray", "models": ["neuralprophet"]}`` reached
    it.

    Order is preserved within each list so logs and chunking stay deterministic. Unknown names raise
    `ModelError` via the factory — the same up-front validation the
    router does.
    """
    from ...models import get_model

    executed = models if models is not None else cfg.models
    effective_use_gpu = cfg.compute.use_gpu if use_gpu is None else use_gpu
    gpu_models: list[str] = []
    cpu_models: list[str] = []
    for name in executed:
        if effective_use_gpu and get_model(name).family == _GPU_FAMILY:
            gpu_models.append(name)
        else:
            cpu_models.append(name)
    return gpu_models, cpu_models


def resolve_job_gpu(cfg: RunConfig) -> tuple[bool, str | None]:
    """This Ray job's GPU decision, from the *resolved* per-family compute (pure).

    The single answer to "does this job have a device, and which one" — the same
    `config.RunConfig.resolve_family_compute` the submitter provisions from and the DAG
    orchestrator plans from. The engine must ask this rather than read ``compute.use_gpu``
    directly, because that flat field is only one of the two ways a run can request a GPU.

    **This exists because reading the flat field shipped a real defect.** A config that asks
    per-family — ``compute.families.deep_learning.hardware: "gpu"``, which is the documented
    way — leaves ``compute.use_gpu`` at ``False``. The submitter resolved the family and
    provisioned accelerators; the engine read the flat field, sent every deep-learning cell to
    the CPU pool, and the devices sat idle for the whole run with nothing reporting it. It also
    ran the reverse: flat ``use_gpu: true`` with a family override of ``hardware: "cpu"``
    provisioned no GPU nodes while the engine still asked Ray for ``num_gpus``, leaving tasks
    permanently unschedulable. Both disappear once provisioning and routing read one function.

    Returns ``(has_gpu, gpu_type)``. Only ``deep_learning`` can resolve to a GPU, so that is the
    family asked; a config with no deep-learning model still answers, and the answer costs
    nothing because the resolver is pure.
    """
    try:
        dl = cfg.resolve_family_compute(_GPU_FAMILY)
    except ValueError:
        return bool(cfg.compute.use_gpu), cfg.compute.gpu_type if cfg.compute.use_gpu else None
    return dl.hardware == "gpu", dl.gpu_type


# --- pure: auto-fraction calibration -------------------------------------------


def _clamp_fraction(fraction: float, floor: float | None = None) -> float:
    """Clamp a GPU fraction to ``[floor, 1.0]``, defaulting to `_MIN_FRACTION` (pure)."""
    return max(_MIN_FRACTION if floor is None else floor, min(1.0, fraction))


def gpu_slots_per_device(fraction: float) -> int:
    """How many fractional tasks pack onto one GPU: ``floor(1 / fraction)`` (≥ 1) (pure).

    Ray schedules by summing each task's ``num_gpus`` against a device's capacity of 1.0, so a
    fraction of ``0.25`` packs 4 tasks; ``0.5`` packs 2. Always at least one (a task can't be
    smaller than a whole device if the fraction rounds it there).
    """
    return max(1, math.floor(1.0 / fraction))


def device_memory_bytes(gpu_type: str | None) -> int:
    """Device memory for one accelerator of ``gpu_type`` (pure; unknown → the smallest known).

    The denominator of the auto-fraction. Kept a lookup rather than a constant because the two
    supported devices differ by 50% (T4 16 GiB, L4 24 GiB): sizing an L4 against the T4 constant
    packs only two-thirds of the tasks the device could actually hold.
    """
    return _DEVICE_MEMORY_BYTES.get(gpu_type or "", _DEFAULT_DEVICE_MEMORY_BYTES)


def _resolve_ray_pool_machine_and_acc(
    cfg: RunConfig, *, gpu: bool, gpu_type: str | None = None
) -> tuple[str, int]:
    """Resolve ``(machine_type, accelerator_count)`` for a Ray CPU or GPU pool (pure)."""
    if gpu:
        dl_ov = cfg.compute.families.get(_GPU_FAMILY)
        eff_gpu = gpu_type or (dl_ov.gpu_type if dl_ov and dl_ov.gpu_type else cfg.compute.gpu_type)
        acc = (
            dl_ov.accelerator_count
            if dl_ov and dl_ov.accelerator_count is not None
            else cfg.compute.accelerator_count
        )
        if dl_ov is not None and dl_ov.machine_type is not None:
            fc = cfg.resolve_family_compute(_GPU_FAMILY)
            return fc.machine_type or cfg.compute.ray_gpu_machine_type, acc
        if cfg.compute.machine_type not in ("auto", "n2-standard-8"):
            from ...config import resolve_vm_machine_type

            return (
                resolve_vm_machine_type(
                    "gpu", eff_gpu, cfg.compute.machine_type, accelerator_count=acc
                ),
                acc,
            )
        return cfg.compute.ray_gpu_machine_type, acc

    for fam in ("statistical", "ml"):
        ov = cfg.compute.families.get(fam)
        if ov is not None and ov.machine_type is not None:
            fc = cfg.resolve_family_compute(fam)
            if fc.machine_type:
                return fc.machine_type, 0
    if cfg.compute.machine_type != "auto" and not cfg.compute.machine_type.startswith(
        ("g2-", "a2-")
    ):
        return cfg.compute.machine_type, 0
    return cfg.compute.ray_cpu_machine_type, 0


def pool_unit_shape(cfg: RunConfig, *, gpu: bool, gpu_type: str | None = None) -> UnitShape:
    """One worker node of the CPU or GPU pool: cores and RAM from the machine type (pure).

    Shared by `plan_pool` and `calibrate_gpu_fraction` because the two have to agree about the
    node. The calibration decides how finely to split a card, `plan_pool` decides how many cells
    that card then holds, and both answers are bounded by the same cores — sizing them off two
    independently-built shapes is how the two drift apart.
    """
    machine_type, acc = _resolve_ray_pool_machine_and_acc(cfg, gpu=gpu, gpu_type=gpu_type)
    return UnitShape(
        cores=machine_cores(machine_type),
        memory_bytes=machine_memory_bytes(machine_type),
        accelerators=acc if gpu else 0,
    )


GPU_FAMILY = _GPU_FAMILY
DEVICE_MEMORY_BYTES = _DEVICE_MEMORY_BYTES
DEFAULT_DEVICE_MEMORY_BYTES = _DEFAULT_DEVICE_MEMORY_BYTES
ACCELERATOR_TYPES = _ACCELERATOR_TYPES
GPU_MACHINE_PREFIX = _GPU_MACHINE_PREFIX
NOMINAL_AUTO_FRACTION = _NOMINAL_AUTO_FRACTION
CALIBRATION_TIMEOUT_S = _CALIBRATION_TIMEOUT_S
MIN_FRACTION = _MIN_FRACTION
MAX_CHUNKS = _MAX_CHUNKS
clamp_fraction = _clamp_fraction
resolve_ray_pool_machine_and_acc = _resolve_ray_pool_machine_and_acc
