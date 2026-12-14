"""Pure Dataproc Serverless Spark GPU property assembly (Layer-1 leaf).

Extracted from ``submit.py`` so both ``commands.build_spark_commands`` and
``submit.build_batch`` build identical GPU batches without forming a cycle.
"""

from __future__ import annotations

from .errors import ConfigError

SERVERLESS_GPU_TYPE = "L4"
SERVERLESS_DEFAULT_GPU_CORES = 4
GPU_EXECUTOR_FAILURE_FACTOR = 2
GPU_MIN_EXECUTOR_FAILURES = 8
GPU_EXECUTOR_FAILURE_WINDOW = "30m"


def serverless_gpu_properties(gpu_type: str) -> dict[str, str]:
    """Return Dataproc Serverless L4 GPU attachment and RAPIDS pool properties."""
    if gpu_type != SERVERLESS_GPU_TYPE:
        raise ConfigError(
            f"Dataproc Serverless supports {SERVERLESS_GPU_TYPE} only, not {gpu_type!r}; "
            "use spark_mode='cluster' or runtime='ray' for other accelerators"
        )
    return {
        "spark.dataproc.executor.compute.tier": "premium",
        "spark.dataproc.executor.disk.tier": "premium",
        "spark.dataproc.executor.resource.accelerator.type": gpu_type.lower(),
        "spark.rapids.memory.gpu.pool": "NONE",
    }


def gpu_executor_failures(max_executors: int | None) -> int:
    """Compute executor loss tolerance for a Serverless GPU batch (pure)."""
    if max_executors is None:
        return GPU_MIN_EXECUTOR_FAILURES
    return max(GPU_MIN_EXECUTOR_FAILURES, GPU_EXECUTOR_FAILURE_FACTOR * max_executors)


def apply_gpu_properties(
    props: dict[str, str],
    *,
    gpu_type: str | None = None,
    max_executors: int | None = None,
) -> None:
    """Add the Serverless GPU block to ``props`` in place."""
    from .resources.serverless import serverless_gpu_executor_memory_mb

    props.update(serverless_gpu_properties(gpu_type or SERVERLESS_GPU_TYPE))
    cores = int(props.get("spark.executor.cores", SERVERLESS_DEFAULT_GPU_CORES))
    props.setdefault("spark.executor.memory", f"{serverless_gpu_executor_memory_mb(cores)}m")
    props.setdefault("spark.executor.maxNumFailures", str(gpu_executor_failures(max_executors)))
    props.setdefault("spark.executor.failuresValidityInterval", GPU_EXECUTOR_FAILURE_WINDOW)
