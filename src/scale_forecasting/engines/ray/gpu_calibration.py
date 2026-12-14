"""On-device GPU memory peak calibration for Ray NeuralProphet actors."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from ...resources.catalog import device_floor_fraction
from ...resources.fleet import (
    schedulable_cores,
)
from .hardware_catalog import pool_unit_shape, split_gpu_cpu_models

if TYPE_CHECKING:
    import pandas as pd

    from ...config import RunConfig
from ...errors import get_logger
from .hardware_catalog import (
    CALIBRATION_TIMEOUT_S as _CALIBRATION_TIMEOUT_S,
)
from .hardware_catalog import (
    NOMINAL_AUTO_FRACTION as _NOMINAL_AUTO_FRACTION,
)
from .hardware_catalog import (
    clamp_fraction as _clamp_fraction,
)
from .hardware_catalog import (
    device_memory_bytes,
)

_log = get_logger(__name__)


def calibrate_gpu_fraction(
    cfg: RunConfig,
    *,
    sample_series: list[pd.DataFrame] | None = None,
    measured_peaks_bytes: list[int | None] | None = None,
    gpu_type: str | None = None,
) -> float:
    """Resolve the ``num_gpus`` fraction each NeuralProphet task requests.

    Two paths, mirroring the config's ``compute.gpu_fraction``:

    * **fixed float** → return it unchanged (the operator pinned it; no profiling).
    * **``"auto"``** → size the fraction to the model's real footprint: fit NeuralProphet on a few
      sample series measuring peak GPU memory, take the worst case, add a safety margin, and divide
      by **the device's** memory — so ``fraction ≈ peak × margin / device_bytes`` and
      ``floor(1/fraction)`` tasks pack without an OOM. Clamped to ``[floor, 1.0]``, where the
      floor is `_MIN_FRACTION` or lower — see `catalog.device_floor_fraction`, which lets it drop
      on a node whose cores would have run more cells than a flat ``0.1`` allows.

    ``gpu_type`` picks that denominator (`device_memory_bytes`); ``None`` falls back to
    ``compute.gpu_type``. It is an argument rather than read from ``cfg`` because a family's
    accelerator is resolved per-job and deliberately kept out of the config (the ``run_id`` digest
    must stay identical across every family in a run) — the same reason `plan_cluster` takes it.

    The measurement is injectable so the sizing math is unit-testable **without a GPU** in the
    offline gate: pass ``measured_peaks_bytes`` to skip the live fit entirely. On a real cluster
    (`run`) the peaks are measured live by `_measure_np_peaks_on_device`, which dispatches
    ``sample_series`` to GPU workers. With nothing to measure it falls back to
    `_NOMINAL_AUTO_FRACTION`. The chosen fraction + measurements are logged to the registry so
    the sizing decision is auditable (done by the caller).

    **A failed probe is not a measurement of zero, and treating it as one inverted the result.**
    Earlier code returned 0 from a probe that raised; ``max`` of three zeros is zero; and
    `_clamp_fraction` turns a zero raw fraction into exactly ``_MIN_FRACTION`` — the *smallest
    legal* fraction, i.e. the *densest* packing, on the strength of a measurement that never
    happened. Non-positive samples are therefore dropped before the ``max``, and a sample list that
    empties out lands on the nominal fraction, the same as no samples at all.

    **That fix was correct and it was not sufficient, because the probe could not run at all.** It
    was being called on the head node, which has no accelerator, so "no usable samples" was not an
    edge case — it was every run, and the function's real output was whichever constant the
    fallback held. `_measure_np_peaks_on_device` puts the probe on a worker that has a card. The
    fallback is now what it always claimed to be: the answer when measurement is impossible, rather
    than the answer.
    """
    fraction = cfg.compute.gpu_fraction
    if isinstance(fraction, float):
        return float(fraction)

    # auto: profile peak memory (injected for offline tests, measured live on the cluster).
    if measured_peaks_bytes is None:
        series = (sample_series or [])[: cfg.compute.gpu_calibration_samples]
        facade = sys.modules.get("scale_forecasting.engines.ray_io")
        measure_fn = getattr(facade, "_measure_np_peaks_on_device", _measure_np_peaks_on_device)
        measured_peaks_bytes = measure_fn(series, cfg)
    usable = [peak for peak in measured_peaks_bytes if peak and peak > 0]
    if not usable:
        return _NOMINAL_AUTO_FRACTION

    raw = (max(usable) * cfg.compute.gpu_safety_margin) / device_memory_bytes(
        gpu_type or cfg.compute.gpu_type
    )
    unit = pool_unit_shape(cfg, gpu=True)
    return _clamp_fraction(raw, device_floor_fraction(schedulable_cores(unit), unit.accelerators))


def _measure_np_peaks_on_device(
    series: list[pd.DataFrame], cfg: RunConfig
) -> list[int | None]:  # pragma: no cover - live GPU path, exercised only by the @gpu smoke
    """Measure each sample's peak device memory **on a node that has a device**.

    `_measure_np_peak_bytes` needs a card. `calibrate_gpu_fraction` is called from the driver
    section of `ray_engine.run`, and that driver is the Ray **job entrypoint — it runs on the head
    node, which carries no accelerator.** Called inline, therefore, the probe raised on
    ``torch.cuda.reset_peak_memory_stats`` for every sample on every run that has ever been made,
    and ``"auto"`` silently collapsed to whatever the no-samples fallback happened to be. It was
    never a calibration; it was a constant with a measurement's name on it. Measured live
    2026-09-16 on a 10,000-series run: the fallback of the day put two NeuralProphet cells on each
    T4 where cores would have allowed seven, and cost 44 % of the fleet's per-device throughput.

    The fix is only to run the probe somewhere else. Each sample is dispatched as a Ray task
    requesting a whole device, so the scheduler places it on the GPU pool. Nothing about the
    measurement changes — it is the same module-level function, called with the same arguments.

    **Dispatch is best-effort in exactly the way the measurement is.** Ray is already connected by
    this point (`ray_engine.run` calls ``ray.init()`` before sizing) and the GPU pool is already
    provisioned (the cluster is created before the job is submitted), so the common case is a
    straightforward remote call. But a pool that never scales would leave the tasks pending
    forever, and a calibration is not worth hanging a run over — hence the bounded wait, after
    which we return "not measured" and the caller lands on the nominal fraction, which is precisely
    the behaviour this function replaces. Degrading to the old answer is acceptable; blocking is
    not.
    """
    if not series:
        return []
    try:
        import ray

        probe = ray.remote(num_gpus=1)(_measure_np_peak_bytes)
        futures = [probe.remote(s, cfg) for s in series]
        return list(ray.get(futures, timeout=_CALIBRATION_TIMEOUT_S))
    except Exception as _exc:  # noqa: BLE001 - see above: a probe that cannot run is not a measurement
        _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
        return [None] * len(series)


def _measure_np_peak_bytes(
    series: pd.DataFrame, cfg: RunConfig
) -> int | None:  # pragma: no cover - live GPU path, exercised only by the @gpu smoke
    """Fit NeuralProphet on one series and return the peak CUDA bytes it allocated.

    Live-only (needs a real GPU): resets the torch allocator's high-water mark, fits one cell via
    the shared `run_cell`, and reads ``torch.cuda.max_memory_allocated``. Dispatched onto a GPU
    worker by `_measure_np_peaks_on_device` — calling it on the driver measures nothing, which is
    the bug that function exists to fix.

    Any failure returns ``None`` — *not measured* — and so does a genuine zero, because a fit that
    allocated nothing on the device is a fit that did not run on the device. Both are dropped by
    the caller rather than being maxed as if they were footprints. The distinction matters because
    returning 0 made `calibrate_gpu_fraction` size every cell at the *minimum* fraction it is
    allowed to request, which is the *densest* packing, on the strength of a probe that had failed.
    """
    try:
        import torch

        from ...worker import run_cell

        gpu_models, _ = split_gpu_cpu_models(cfg, cfg.models, use_gpu=True)
        probe_model = gpu_models[0] if gpu_models else "neuralprophet"
        torch.cuda.reset_peak_memory_stats()
        run_cell(series, probe_model, cfg)
        return int(torch.cuda.max_memory_allocated()) or None
    except Exception as _exc:  # noqa: BLE001 - calibration is best-effort; fall back to nominal
        _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
        return None


measure_np_peaks_on_device = _measure_np_peaks_on_device
measure_np_peak_bytes = _measure_np_peak_bytes
