"""Low-level OS and CUDA process telemetry probes (Layer-0 leaf).

Extracted from ``profiling/measure.py`` so both ``worker`` and
``profiling.measure`` can probe RSS high-water marks, CUDA peak allocations,
and native BLAS/OpenMP thread-pool caps without creating a runtime cycle.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from collections.abc import Iterator

from ..hardware import device_probe_faulted

_log = logging.getLogger(__name__)

# Environment variables capping native BLAS/OpenMP thread pools loaded lazily.
INTRAOP_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

# ``getrusage.ru_maxrss`` is KiB on Linux and bytes on macOS.
RSS_UNIT_BYTES: int = 1 if sys.platform == "darwin" else 1024


def rss_bytes() -> int | None:  # pragma: no cover - platform probe, live-only
    """Return this process's peak-RSS high-water mark in bytes, or None."""
    try:
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * RSS_UNIT_BYTES
    except Exception as exc:  # noqa: BLE001 - a probe must never sink the run it is sizing
        _log.debug("RSS probe unavailable: %s", exc)
        return None


def reset_rss_peak() -> bool:  # pragma: no cover - platform probe, live-only
    """Zero this process's Linux peak-RSS high-water mark when writable."""
    try:
        with open("/proc/self/clear_refs", "w", encoding="utf-8") as handle:
            handle.write("5")
        return True
    except OSError as exc:
        _log.debug("RSS peak reset unavailable: %s", exc)
        return False


@contextlib.contextmanager
def pinned_intraop_threads(limit: int) -> Iterator[int | None]:
    """Cap native BLAS/OpenMP thread pools to ``limit`` for the block.

    Yields ``limit`` when both environment variables and ``threadpoolctl``
    succeeded, or ``None`` when the cap could not be applied completely.
    """
    previous = {name: os.environ.get(name) for name in INTRAOP_ENV_VARS}
    for name in INTRAOP_ENV_VARS:
        os.environ[name] = str(limit)

    def _restore_env() -> None:
        for name, was in previous.items():
            if was is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = was

    try:
        from threadpoolctl import threadpool_limits

        controller = threadpool_limits(limits=limit)
    except Exception as exc:  # noqa: BLE001 - an un-pinnable environment is a state, not a failure
        _log.debug("Intra-op thread pinning unavailable: %s", exc)
        try:
            yield None
        finally:
            _restore_env()
        return
    try:
        yield limit
    finally:
        try:
            controller.restore_original_limits()
        except Exception as exc:  # noqa: BLE001 - restoring is best-effort; the fit already ran
            _log.debug("Failed to restore threadpoolctl limits: %s", exc)
        _restore_env()


def peak_gpu_bytes(*, reset: bool = False) -> int | None:  # pragma: no cover - needs a GPU
    """Return peak CUDA bytes allocated since last reset, or None if unmeasured."""
    if device_probe_faulted():
        return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        if reset:
            torch.cuda.reset_peak_memory_stats()
            return None
        return int(torch.cuda.max_memory_allocated())
    except Exception as exc:  # noqa: BLE001 - no accelerator is a normal state, not a failure
        _log.debug("CUDA peak memory probe unavailable: %s", exc)
        return None
