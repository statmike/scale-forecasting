"""Portable launch commands for a run — the two-tier command builder (pure, no network).

A run is fully described by its staged config, so the exact command that launches it can be
reconstructed offline and handed to any machine. This module builds that command in two tiers:

* **universal** — ``python -m scale_forecasting.<launcher> --config-uri gs://…`` — runs anywhere
  the package and ADC are present; it re-stages the current code and submits.
* **native** — ``gcloud dataproc batches submit pyspark …`` — runs with only ``gcloud`` + ADC, no
  Python package. It exists **only for Spark**: a Dataproc Serverless batch maps onto a single
  ``gcloud`` verb. A Ray run is submitted through a Ray ``JobSubmissionClient`` handshake, which has
  no ``gcloud`` equivalent, so its native form is ``None`` and the universal form is the portable
  one.

The driver-arg assembly (`build_driver_args`) is the **same** one `submit.build_batch` and
`ray_submit.build_entrypoint` use to build what actually runs, so an emitted command cannot drift
from the real submission. The native command references the staged GCS artifacts, so it is
byte-faithful to the exact batch; the universal command reproduces the config-driven run with the
launcher's current code.

Public surface: ``LaunchCommands``, ``build_driver_args``, ``build_main_command``,
``build_spark_commands``, ``build_ray_commands``, ``shell_join``.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._infra_args import infra_args_from
from .hardware import hardware_args, spark_executor_env

if TYPE_CHECKING:
    from .batch_infra import BatchInfra
    from .settings import Settings


@dataclass(frozen=True)
class LaunchCommands:
    """The command(s) that launch a run, in two portability tiers.

    ``universal`` always exists; ``native`` is set only where a package-free form exists (Spark).
    """

    runtime: str  # "spark" | "ray" | "vertex" | "gce"
    universal: str  # python -m … (needs the package + ADC)
    native: str | None  # gcloud … (needs only gcloud + ADC); None where none exists


def shell_join(parts: list[str]) -> str:
    """Join argv into a single copy-pasteable shell line, quoting each token as needed."""
    return " ".join(shlex.quote(p) for p in parts)


def build_driver_args(
    config_uri: str,
    settings: Settings,
    *,
    models: list[str] | None = None,
    manage_header: bool = True,
    provisioned_hardware: str | None = None,
) -> list[str]:
    """The on-cluster driver arg list shared by the Spark batch, the Ray entrypoint, and emission.

    ``--config-uri`` (the staged config, whose digest is the shared ``run_id``) + the ``--sf-*``
    infra identity, plus — only when non-default — ``--models m1,m2`` (executed subset) and
    ``--manage-header false`` (contributor mode). Defaults omit the optional flags so a standalone
    run builds the plain arg list. Each runtime runs its single built-in engine (Spark's
    cross-join/explode strategy, Ray's), so there is no method flag.

    ``provisioned_hardware`` is what the submitter actually bought for this job. It appears as
    ``--provisioned-hardware gpu`` and **only on a GPU job** (`hardware.hardware_args`): "cpu" and
    absent select the same device behaviour, so emitting it would change every existing command to
    say nothing new. It is a job arg and not part of ``cfg``, so it moves no ``run_id`` — the same
    reason ``--models`` is one.
    """
    args: list[str] = ["--config-uri", config_uri, *infra_args_from(settings)]
    if models is not None:
        args += ["--models", ",".join(models)]
    if not manage_header:
        args += ["--manage-header", "false"]
    args += hardware_args(provisioned_hardware)
    return args


def build_spark_commands(
    *,
    settings: Settings,
    infra: BatchInfra,
    batch_id: str,
    package_uri: str,
    launcher_uri: str,
    config_uri: str,
    max_executors: int | None = None,
    models: list[str] | None = None,
    manage_header: bool = True,
    properties: dict[str, str] | None = None,
    provisioned_hardware: str | None = None,
    gpu_type: str | None = None,
) -> LaunchCommands:
    """Both command tiers for a Dataproc Serverless (Spark) run.

    The native ``gcloud dataproc batches submit pyspark`` command reconstructs the exact
    `submit.build_batch` spec — same launcher/py-files/runtime/image/SA/subnet/ttl/properties and
    the same ``build_driver_args`` list — so it is byte-faithful to the batch that would be
    submitted. The universal command is the standalone re-submission via the ``submit`` launcher.

    ``properties`` is the sizing overlay (`submit.sizing_properties`), merged with the same
    precedence `submit.build_batch` uses — overlay first, an explicit ``max_executors`` over it —
    and emitted as a *single* comma-joined ``--properties`` flag, because a second occurrence of
    that flag replaces the first rather than adding to it. The universal command needs nothing:
    re-running the launcher against the same staged config recomputes the identical overlay,
    which is the point of deriving it rather than storing it.

    Dependency delivery is resolved through `submit.serverless_dep_properties`, so a deployment
    running the ``packed_venv`` envelope emits a command with no ``--container-image`` and the
    archive properties instead — the same batch, spelled for ``gcloud``.

    ``provisioned_hardware`` reaches the batch twice, because a driver and an executor are two
    processes: as the ``--provisioned-hardware`` driver arg, and as the
    ``spark.executorEnv.SF_PROVISIONED_HARDWARE`` property that carries the same fact to every
    executor (see `hardware`). Both halves are emitted here so the printed command reconstructs the
    device behaviour of the batch and not just its shape. On a CPU job both are empty.

    **The universal command has to carry the family's shape too.** A multi-family run submits one
    batch per family, so the naked ``submit --config-uri …`` line — which would run the whole config
    on CPU under the derived ``sf-<run_id>`` id — describes none of them, and two families' copies
    of it would collide on that one id. ``--models`` / ``--batch-id`` / ``--hardware`` /
    ``--gpu-type`` are emitted whenever they differ from those standalone defaults, which is what
    keeps the two tiers describing the same batch.
    """
    driver = build_driver_args(
        config_uri,
        settings,
        models=models,
        manage_header=manage_header,
        provisioned_hardware=provisioned_hardware,
    )

    from .batch_infra import serverless_dep_properties

    # The dependency envelope, from the same resolver `submit.build_batch` uses — so the printed
    # command and the submitted batch can never disagree about how deps reach the job. The default
    # container mode yields the image and no properties (this command is unchanged); packed_venv
    # yields no image and the archive properties instead, so the --container-image flag is dropped.
    container_image, dep_props = serverless_dep_properties(infra)

    gcloud: list[str] = [
        "gcloud",
        "dataproc",
        "batches",
        "submit",
        "pyspark",
        launcher_uri,
        f"--project={settings.project_id}",
        f"--region={settings.region}",
        f"--batch={batch_id}",
        f"--py-files={package_uri}",
        f"--version={infra.runtime_version}",
    ]
    if container_image:
        gcloud.append(f"--container-image={container_image}")
    gcloud += [
        f"--service-account={infra.compute_sa}",
        f"--subnet={infra.subnetwork_uri}",
        f"--ttl={infra.ttl_seconds}s",
    ]
    props: dict[str, str] = {**dep_props, **(properties or {})}
    if max_executors is not None:
        props["spark.dynamicAllocation.maxExecutors"] = str(max_executors)
    if provisioned_hardware == "gpu":
        # The accelerator attachment and its knock-on sizing, from the same function `build_batch`
        # applies — ordered after the overlay and the executor cap for the same reason it is there,
        # since its memory/failure defaults read the values those two settled.
        from .spark_properties import apply_gpu_properties

        apply_gpu_properties(props, gpu_type=gpu_type, max_executors=max_executors)
    props.update(spark_executor_env(provisioned_hardware))
    if props:
        gcloud.append("--properties=" + ",".join(f"{k}={v}" for k, v in props.items()))
    gcloud += ["--", *driver]

    universal_argv = ["python", "-m", "scale_forecasting.submit", "--config-uri", config_uri]
    if max_executors is not None:
        universal_argv += ["--max-executors", str(max_executors)]
    if models is not None:
        universal_argv += ["--models", ",".join(models)]
    # Always stated, never derived. The derived id is `sf-<run_id>`, which this function has no
    # run_id to recompute — and where the caller passed the derived id anyway, naming it explicitly
    # submits the identical batch. Guessing would be the only way to get this wrong.
    universal_argv += ["--batch-id", batch_id]
    if provisioned_hardware == "gpu":
        universal_argv += ["--hardware", "gpu"]
        if gpu_type:
            universal_argv += ["--gpu-type", gpu_type]

    return LaunchCommands(
        runtime="spark",
        universal=shell_join(universal_argv),
        native=shell_join(gcloud),
    )


def build_main_command(config_uri: str) -> LaunchCommands:
    """The orchestrator command that reproduces a full run from its staged config (universal-only).

    ``python -m scale_forecasting.main --config-uri gs://…/<run_id>.json`` runs the whole config —
    the Python-runtime engine (Spark or Ray) in parallel with the BigQuery-native engine under one
    ``run_id`` — so it is the faithful "run this config" form for a *mixed* run, where a single
    per-runtime command would cover only one engine. There is no ``gcloud`` verb that orchestrates
    both engines, so ``native`` is ``None``.
    """
    argv = ["python", "-m", "scale_forecasting.main", "--config-uri", config_uri]
    return LaunchCommands(runtime="main", universal=shell_join(argv), native=None)


def build_ray_commands(
    *,
    config_uri: str,
    cluster_name: str | None = None,
) -> LaunchCommands:
    """The (universal-only) command for a Ray-on-Vertex run.

    Ray job submission is a ``JobSubmissionClient`` handshake to the cluster dashboard, with no
    ``gcloud`` verb that submits a job to an existing cluster, so ``native`` is ``None`` and the
    universal ``ray_submit`` command is the portable form. ``--cluster-name`` is emitted only when
    a standing cluster is being reused.
    """
    argv = ["python", "-m", "scale_forecasting.ray_submit", "--config-uri", config_uri]
    if cluster_name is not None:
        argv += ["--cluster-name", cluster_name]
    return LaunchCommands(runtime="ray", universal=shell_join(argv), native=None)


def build_vertex_commands(
    *,
    config_uri: str,
    package_uri: str | None = None,
    settings: Settings | None = None,
    infra: BatchInfra | None = None,
    display_name: str | None = None,
    models: list[str] | None = None,
    job_id: str | None = None,
    hardware: str | None = None,
    gpu_type: str | None = None,
    machine_type: str = "n2-standard-8",
    worker_count: int = 1,
    accelerator_type: str | None = None,
    accelerator_count: int = 0,
) -> LaunchCommands:
    """Build universal (`vertex_submit`) and native (`gcloud ai custom-jobs create`) commands."""
    argv = ["python", "-m", "scale_forecasting.vertex_submit", "--config-uri", config_uri]
    if models is not None:
        argv += ["--models", ",".join(models)]
    if job_id is not None:
        argv += ["--job-id", job_id]
    if hardware is not None:
        argv += ["--hardware", hardware]
    if gpu_type is not None:
        argv += ["--gpu-type", gpu_type]
    if machine_type:
        argv += ["--machine-type", machine_type]
    if worker_count > 1:
        argv += ["--workers", str(worker_count)]

    native: str | None = None
    if settings is not None and infra is not None and infra.container_image and package_uri:
        pool_base = f"machine-type={machine_type}"
        if (
            accelerator_type
            and accelerator_count > 0
            and accelerator_type != "ACCELERATOR_TYPE_UNSPECIFIED"
        ):
            pool_base += (
                f",accelerator-type={accelerator_type},accelerator-count={accelerator_count}"
            )
        pool_0 = f"{pool_base},replica-count=1,container-image-uri={infra.container_image}"
        gcloud = [
            "gcloud",
            "ai",
            "custom-jobs",
            "create",
            f"--project={settings.project_id}",
            f"--region={settings.region}",
            f"--display-name={display_name or job_id or 'sf-vertex'}",
            f"--worker-pool-spec={pool_0}",
        ]
        if worker_count > 1:
            pool_1 = (
                f"{pool_base},replica-count={worker_count - 1},"
                f"container-image-uri={infra.container_image}"
            )
            gcloud.append(f"--worker-pool-spec={pool_1}")
        if infra.compute_sa:
            gcloud.append(f"--service-account={infra.compute_sa}")
        driver_args = build_driver_args(
            config_uri,
            settings,
            models=models,
            manage_header=False,
            provisioned_hardware=hardware,
        )
        from .code_delivery import VERTEX_BOOTSTRAP_CODE

        cmd_tokens = ["/opt/venv/bin/python", "-c", VERTEX_BOOTSTRAP_CODE]
        arg_tokens = ["--package-uri", package_uri, *driver_args]
        cmd_delim = next(
            (d for d in ("@", "|", "~", "%", ";") if not any(d in tok for tok in cmd_tokens)),
            "|",
        )
        arg_delim = next(
            (d for d in ("@", "|", "~", "%", ";") if not any(d in tok for tok in arg_tokens)),
            "|",
        )
        gcloud.append(f"--command=^{cmd_delim}^" + cmd_delim.join(cmd_tokens))
        gcloud.append(f"--args=^{arg_delim}^" + arg_delim.join(arg_tokens))
        native = shell_join(gcloud)

    return LaunchCommands(runtime="vertex", universal=shell_join(argv), native=native)


def build_gce_commands(
    *,
    config_uri: str,
    package_uri: str | None = None,
    settings: Settings | None = None,
    infra: BatchInfra | None = None,
    instance_name: str | None = None,
    models: list[str] | None = None,
    hardware: str | None = None,
    gpu_type: str | None = None,
    machine_type: str = "n2-standard-8",
) -> LaunchCommands:
    """Build universal (`gce_submit`) and native (`gcloud compute instances`) commands."""
    argv = ["python", "-m", "scale_forecasting.gce_submit", "--config-uri", config_uri]
    if models is not None:
        argv += ["--models", ",".join(models)]
    if instance_name is not None:
        argv += ["--instance-name", instance_name]
    if hardware is not None:
        argv += ["--hardware", hardware]
    if gpu_type is not None:
        argv += ["--gpu-type", gpu_type]
    if machine_type:
        argv += ["--machine-type", machine_type]

    native: str | None = None
    if settings is not None and infra is not None and infra.container_image and package_uri:
        zone = f"{settings.region}-a"
        gcloud = [
            "gcloud",
            "compute",
            "instances",
            "create-with-container",
            instance_name or "sf-gce",
            f"--project={settings.project_id}",
            f"--zone={zone}",
            f"--machine-type={machine_type}",
            f"--container-image={infra.container_image}",
            "--no-address",
            f"--max-run-duration={infra.ttl_seconds}s",
            "--instance-termination-action=DELETE",
            "--maintenance-policy=TERMINATE",
            "--no-restart-on-failure",
        ]
        if infra.compute_sa:
            gcloud.append(f"--service-account={infra.compute_sa}")
            gcloud.append("--scopes=https://www.googleapis.com/auth/cloud-platform")
        if infra.subnetwork_uri:
            gcloud.append(f"--subnet={infra.subnetwork_uri}")
        driver_args = build_driver_args(
            config_uri,
            settings,
            models=models,
            manage_header=False,
            provisioned_hardware=hardware,
        )
        for token in ["--package-uri", package_uri, *driver_args]:
            gcloud.append(f"--container-arg={token}")
        native = shell_join(gcloud)

    return LaunchCommands(runtime="gce", universal=shell_join(argv), native=native)


def build_gke_commands(
    *,
    config_uri: str,
    package_uri: str | None = None,
    settings: Settings | None = None,
    infra: BatchInfra | None = None,
    job_id: str | None = None,
    gke_mode: str = "job",
    cluster_name: str | None = None,
    models: list[str] | None = None,
    hardware: str | None = None,
    gpu_type: str | None = None,
    machine_type: str = "n2-standard-8",
    worker_count: int = 1,
) -> LaunchCommands:
    """Build universal (`gke_submit`) and native (`gcloud container clusters`) commands."""
    argv = ["python", "-m", "scale_forecasting.gke_submit", "--config-uri", config_uri]
    if models is not None:
        argv += ["--models", *models]
    if job_id is not None:
        argv += ["--job-id", job_id]
    if gke_mode and gke_mode != "job":
        argv += ["--gke-mode", gke_mode]
    if cluster_name is not None:
        argv += ["--cluster-name", cluster_name]
    if hardware is not None:
        argv += ["--hardware", hardware]
    if gpu_type is not None:
        argv += ["--gpu-type", gpu_type]
    if machine_type:
        argv += ["--machine-type", machine_type]
    if worker_count > 1:
        argv += ["--workers", str(worker_count)]

    native: str | None = None
    if settings is not None and infra is not None and infra.container_image and package_uri:
        zone = f"{settings.region}-a"
        target_cluster = cluster_name or job_id or "sf-gke"
        gcloud = [
            "gcloud",
            "container",
            "clusters",
            "create",
            target_cluster[:40].rstrip("-"),
            f"--project={settings.project_id}",
            f"--zone={zone}",
            f"--machine-type={machine_type}",
            f"--num-nodes={max(1, worker_count)}",
            "--disk-type=pd-balanced",
            "--disk-size=100",
        ]
        if infra.compute_sa:
            gcloud.append(f"--service-account={infra.compute_sa}")
        if infra.subnetwork_uri:
            gcloud.append(f"--subnetwork={infra.subnetwork_uri}")
        native = shell_join(gcloud)

    return LaunchCommands(runtime="gke", universal=shell_join(argv), native=native)


def build_automl_commands(
    *,
    config_uri: str,
    job_id: str | None = None,
    automl_mode: str = "tabular_workflow",
    models: list[str] | None = None,
    hardware: str | None = None,
    gpu_type: str | None = None,
    machine_type: str | None = None,
    max_workers: int | None = None,
) -> LaunchCommands:
    """Build the universal (`automl_submit`) command for a Vertex AI AutoML family job."""
    argv = ["python", "-m", "scale_forecasting.automl_submit", "--config-uri", config_uri]
    if models is not None:
        argv += ["--models", ",".join(models)]
    if job_id is not None:
        argv += ["--job-id", job_id]
    if automl_mode and automl_mode != "tabular_workflow":
        argv += ["--automl-mode", automl_mode]
    if hardware is not None:
        argv += ["--hardware", hardware]
    if gpu_type is not None:
        argv += ["--gpu-type", gpu_type]
    if machine_type:
        argv += ["--machine-type", machine_type]
    if max_workers is not None:
        argv += ["--max-workers", str(max_workers)]
    return LaunchCommands(runtime="vertex_automl", universal=shell_join(argv), native=None)
