"""Offline tests for the Dataproc **cluster** path — all four of its modules.

One file, because the four are one story: `dataproc_cluster` (the cluster's shape, size and
lifetime), `cluster_deps` (how the locked venv reaches it), `cluster_submit` (the job placed on it)
and `cluster_telemetry` (reading that job back). Several tests here are about exactly the seam
*between* two of them — the interpreter the init action lands vs. the one the job asks Spark for,
or the machine `build_cluster` provisions vs. the one `cluster_sizing` shapes an executor for — and
those are the tests worth having, so they are not split apart by module.

No network: the pure spec builders (`cluster_name`, `build_cluster`, `_gpu_worker`, `build_job`) are
exercised against real ``RunConfig``/``Settings``/``BatchInfra`` objects. The create→submit→delete
lifecycle is the ``@gcp`` cluster smoke; here nothing touches GCP.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from scale_forecasting.batch_infra import BatchInfra
from scale_forecasting.config import RunConfig
from scale_forecasting.errors import ConfigError
from scale_forecasting.settings import Settings

# build_cluster/build_job assemble google.cloud.dataproc_v1 messages — skip the module cleanly when
# the [spark] extra is absent (parity with test_submit).
pytest.importorskip("google.cloud.dataproc_v1")

from scale_forecasting import (
    cluster_deps,
    cluster_submit,
    cluster_telemetry,
    dataproc_cluster,
)


def _cfg(**over: Any) -> RunConfig:
    base: dict[str, Any] = {
        "run_name": "cluster test",
        "data": {"source_table": "source_series_native", "horizon": 7},
        "models": ["theta", "holtwinters"],
    }
    base.update(over)
    return RunConfig(**base)


def _settings() -> Settings:
    return Settings(
        project_id="proj-x",
        connection="proj-x.us-central1.conn",
        warehouse_uri="gs://bkt/warehouse",
        dataset_id="ds_x",
        region="us-central1",
    )


def _infra() -> BatchInfra:
    return BatchInfra(
        code_bucket="code-bkt",
        container_image="us-docker.pkg.dev/proj-x/repo/runtime:latest",
        compute_sa="compute@proj-x.iam.gserviceaccount.com",
        subnetwork_uri="projects/proj-x/regions/us-central1/subnetworks/sf",
    )


# --- cluster_name --------------------------------------------------------------


def test_cluster_name_derives_from_run_id() -> None:
    assert dataproc_cluster.cluster_name("run-abc123", None) == "sf-cluster-run-abc123"


def test_cluster_name_reuse_target_wins() -> None:
    assert dataproc_cluster.cluster_name("run-abc", "my-standing-cluster") == "my-standing-cluster"


def test_cluster_name_clamped_no_trailing_hyphen() -> None:
    name = dataproc_cluster.cluster_name("x" * 100, None)
    assert len(name) <= 51
    assert not name.endswith("-")


def test_cluster_name_suffix_distinguishes_two_clusters_in_one_run() -> None:
    # A run whose cluster families split across CPU and GPU gets one cluster each, so the names
    # have to differ — same run_id, two clusters.
    assert dataproc_cluster.cluster_name("run-abc", None, "cpu") == "sf-cluster-run-abc-cpu"
    assert dataproc_cluster.cluster_name("run-abc", None, "gpu") == "sf-cluster-run-abc-gpu"


def test_cluster_name_suffix_clamps_within_the_limit_not_past_it() -> None:
    """Two long run_ids must not collide by having the suffix appended after clamping.

    Appending to an already-51-char name would either overflow the limit or be truncated back to
    the same string for both hardware kinds — and two clusters sharing a name is the exact race
    this split exists to avoid.
    """
    cpu = dataproc_cluster.cluster_name("x" * 100, None, "cpu")
    gpu = dataproc_cluster.cluster_name("x" * 100, None, "gpu")
    assert len(cpu) <= 51 and len(gpu) <= 51
    assert cpu.endswith("-cpu") and gpu.endswith("-gpu")
    assert cpu != gpu


def test_cluster_name_reuse_target_ignores_the_suffix() -> None:
    # A standing cluster's name is the operator's, not ours to decorate.
    assert dataproc_cluster.cluster_name("run-abc", "my-standing", "gpu") == "my-standing"


# --- build_cluster: CPU + GPU wire spec ----------------------------------------


def test_build_cluster_cpu_default_attaches_no_accelerator() -> None:
    cluster = dataproc_cluster.build_cluster(
        infra=_infra(),
        settings=_settings(),
        project_id="proj-x",
        name="sf-cluster-run-abc",
    )
    cfg = cluster.config
    assert cluster.cluster_name == "sf-cluster-run-abc"
    assert cfg.gce_cluster_config.internal_ip_only is True
    assert cfg.gce_cluster_config.service_account == "compute@proj-x.iam.gserviceaccount.com"
    assert cfg.gce_cluster_config.subnetwork_uri.endswith("/subnetworks/sf")
    assert cfg.worker_config.machine_type_uri == dataproc_cluster._DEFAULT_WORKER_MACHINE
    assert list(cfg.worker_config.accelerators) == []
    assert list(cfg.initialization_actions) == []
    assert dict(cfg.gce_cluster_config.metadata) == {}  # no venv wired → no venv metadata
    assert cfg.software_config.image_version == dataproc_cluster._DEFAULT_IMAGE_VERSION


def test_build_cluster_wires_venv_init_action_and_metadata() -> None:
    cluster = dataproc_cluster.build_cluster(
        infra=_infra(),
        settings=_settings(),
        project_id="proj-x",
        name="sf-cluster-run-abc",
        venv_archive_uri="gs://code-bkt/envs/deadbeef.tar.gz",
        venv_init_uri="gs://code-bkt/init/sf-venv-init-abcd1234.sh",
    )
    cfg = cluster.config
    # The archive URI + target dir ride as cluster metadata for the init action to read at create.
    meta = dict(cfg.gce_cluster_config.metadata)
    assert meta["sf-venv-archive-uri"] == "gs://code-bkt/envs/deadbeef.tar.gz"
    assert meta["sf-venv-dir"] == "/opt/sf-venv"
    # The staged init script is a node init action so the venv lands on master + workers alike.
    init = list(cfg.initialization_actions)
    assert len(init) == 1
    assert init[0].executable_file == "gs://code-bkt/init/sf-venv-init-abcd1234.sh"


def test_build_cluster_gpu_with_venv_runs_both_init_actions() -> None:
    cluster = dataproc_cluster.build_cluster(
        infra=_infra(),
        settings=_settings(),
        project_id="proj-x",
        name="sf-cluster-run-abc",
        hardware="gpu",
        gpu_type="T4",
        venv_archive_uri="gs://code-bkt/envs/deadbeef.tar.gz",
        venv_init_uri="gs://code-bkt/init/sf-venv-init-abcd1234.sh",
    )
    # Venv unpack first, then the GPU-driver install — both present, venv before GPU.
    init = [a.executable_file for a in cluster.config.initialization_actions]
    assert init == [
        "gs://code-bkt/init/sf-venv-init-abcd1234.sh",
        dataproc_cluster._GPU_INIT_ACTION,
    ]


def test_build_cluster_gpu_t4_attaches_n1_accelerator_and_init_action() -> None:
    cluster = dataproc_cluster.build_cluster(
        infra=_infra(),
        settings=_settings(),
        project_id="proj-x",
        name="sf-cluster-run-abc",
        hardware="gpu",
        gpu_type="T4",
    )
    cfg = cluster.config
    assert cfg.worker_config.machine_type_uri == "n1-standard-8"
    accels = list(cfg.worker_config.accelerators)
    assert len(accels) == 1
    assert accels[0].accelerator_type_uri == "nvidia-tesla-t4"
    assert accels[0].accelerator_count == 1
    # The GPU-driver install action must be present so the executor's worker can use the card.
    init = list(cfg.initialization_actions)
    assert len(init) == 1
    assert init[0].executable_file == dataproc_cluster._GPU_INIT_ACTION
    # It compiles the driver from source, so it carries a longer-than-default execution timeout.
    assert init[0].execution_timeout == dataproc_cluster._GPU_INIT_TIMEOUT
    assert dataproc_cluster._GPU_INIT_TIMEOUT.total_seconds() > 600  # above the 10-min default
    # An empty cuDNN version tells the init action to skip the cuDNN + NCCL source builds (the
    # deep-learning wheel bundles its own), leaving just the base driver + CUDA.
    assert dict(cfg.gce_cluster_config.metadata)["cudnn-version"] == ""


def test_a_gpu_cluster_pins_the_image_and_a_cpu_cluster_does_not() -> None:
    # The driver install compiles NVIDIA's kernel modules, and that source does not build against
    # the kernel the floating 2.2 line now boots. The GPU path takes the pinned sub-minor; the CPU
    # path, which runs no driver install, keeps tracking the line. See `_GPU_IMAGE_VERSION`.
    def image_of(hardware: str, gpu_type: str | None) -> str:
        cluster = dataproc_cluster.build_cluster(
            infra=_infra(),
            settings=_settings(),
            project_id="proj-x",
            name="sf-cluster-run-abc",
            hardware=hardware,
            gpu_type=gpu_type,
        )
        return cluster.config.software_config.image_version

    assert image_of("gpu", "T4") == dataproc_cluster._GPU_IMAGE_VERSION
    assert image_of("cpu", None) == dataproc_cluster._DEFAULT_IMAGE_VERSION
    # A pin only means something if it is narrower than what it replaces.
    assert dataproc_cluster._GPU_IMAGE_VERSION != dataproc_cluster._DEFAULT_IMAGE_VERSION
    assert dataproc_cluster._GPU_IMAGE_VERSION.startswith("2.2.")


def test_the_gpu_image_pin_is_still_in_date() -> None:
    """Fails on a date, on purpose. The pin is not wrong — nobody has looked at it lately.

    The cached NVIDIA kernel-module tarball for `_GPU_IMAGE_VERSION` is what makes a GPU cluster
    create in minutes rather than compiling from source, and it is retained for a window measured
    from the image's release (around 2026-11-21 for ``2.2.85-debian12``). What makes that worth a
    calendar alarm is the shape of the failure: the create does not break, it gets slow, then
    slower, then one day the from-source build meets a kernel it cannot compile against and stops —
    and nothing in that error mentions a version pin, so the person who meets it debugs a GPU driver
    instead of reading one line of our code.

    This is the only test in the suite that fails without a code change, which is the entire point.
    When it goes red: check whether the driver builds on the current 2.2 line again (if it does, the
    pin can be dropped), otherwise move `_GPU_IMAGE_VERSION` to the newest sub-minor that still
    builds, push `_GPU_IMAGE_PIN_REVIEW_BY` out, and re-run the cluster GPU smoke to prove it.
    """
    from datetime import date

    review_by = date.fromisoformat(dataproc_cluster._GPU_IMAGE_PIN_REVIEW_BY)
    assert date.today() <= review_by, (
        f"_GPU_IMAGE_VERSION ({dataproc_cluster._GPU_IMAGE_VERSION}) is past its review date "
        f"({review_by}). The cached GPU-driver tarball for that image is expiring: cluster GPU "
        f"creates go from fast to slow to broken, and the error will not name the pin. Re-check "
        f"the current 2.2 line, re-pin if needed, move _GPU_IMAGE_PIN_REVIEW_BY, and re-run the "
        f"cluster GPU smoke."
    )


def test_build_cluster_gpu_disables_secure_boot_only_on_gpu() -> None:
    # The GPU-driver install action loads unsigned NVIDIA kernel modules, which Secure Boot blocks;
    # a GPU cluster turns Secure Boot off (vTPM + integrity monitoring stay on).
    gpu = dataproc_cluster.build_cluster(
        infra=_infra(),
        settings=_settings(),
        project_id="proj-x",
        name="sf-cluster-run-abc",
        hardware="gpu",
        gpu_type="T4",
    )
    shielded = gpu.config.gce_cluster_config.shielded_instance_config
    assert shielded.enable_secure_boot is False
    assert shielded.enable_vtpm is True
    assert shielded.enable_integrity_monitoring is True
    # A CPU cluster builds no kernel modules, so it keeps the image default (no override set).
    cpu = dataproc_cluster.build_cluster(
        infra=_infra(),
        settings=_settings(),
        project_id="proj-x",
        name="sf-cluster-run-abc",
    )
    assert "shielded_instance_config" not in cpu.config.gce_cluster_config


def test_build_cluster_gpu_with_custom_image_bakes_driver_no_init_action() -> None:
    # A pre-baked GPU image delivers the driver, so the cluster boots from it (image_uri on master +
    # workers), drops the create-time GPU-driver init action, and omits image_version (the custom
    # image pins its own Dataproc version). The accelerator + Secure-Boot-off still apply.
    image = "projects/proj-x/global/images/sf-dataproc-gpu-abcd1234"
    cluster = dataproc_cluster.build_cluster(
        infra=_infra(),
        settings=_settings(),
        project_id="proj-x",
        name="sf-cluster-run-abc",
        hardware="gpu",
        gpu_type="T4",
        gpu_image_uri=image,
    )
    cfg = cluster.config
    assert cfg.master_config.image_uri == image
    assert cfg.worker_config.image_uri == image
    # No GPU-driver init action (the driver is baked in); no cuDNN-skip metadata (nothing installs).
    assert list(cfg.initialization_actions) == []
    assert "cudnn-version" not in dict(cfg.gce_cluster_config.metadata)
    # Custom image carries its own version, so image_version is unset.
    assert not cfg.software_config.image_version
    # The physical card is still attached, and unsigned modules still need Secure Boot off.
    assert next(iter(cfg.worker_config.accelerators)).accelerator_type_uri == "nvidia-tesla-t4"
    assert cfg.gce_cluster_config.shielded_instance_config.enable_secure_boot is False


def test_build_cluster_gpu_custom_image_keeps_venv_init_action() -> None:
    # The custom image bakes only the OS + driver; the venv (deps) still ships via its init action.
    image = "projects/proj-x/global/images/sf-dataproc-gpu-abcd1234"
    cluster = dataproc_cluster.build_cluster(
        infra=_infra(),
        settings=_settings(),
        project_id="proj-x",
        name="sf-cluster-run-abc",
        hardware="gpu",
        gpu_type="T4",
        gpu_image_uri=image,
        venv_archive_uri="gs://code-bkt/envs/deadbeef.tar.gz",
        venv_init_uri="gs://code-bkt/init/sf-venv-init-abcd1234.sh",
    )
    init = [a.executable_file for a in cluster.config.initialization_actions]
    assert init == ["gs://code-bkt/init/sf-venv-init-abcd1234.sh"]  # venv only, no GPU driver


def test_build_cluster_cpu_ignores_gpu_image_uri() -> None:
    # A stray gpu_image_uri on a CPU cluster is ignored: stock image_version, no per-group image.
    cluster = dataproc_cluster.build_cluster(
        infra=_infra(),
        settings=_settings(),
        project_id="proj-x",
        name="sf-cluster-run-abc",
        gpu_image_uri="projects/proj-x/global/images/sf-dataproc-gpu-abcd1234",
    )
    cfg = cluster.config
    assert cfg.software_config.image_version == dataproc_cluster._DEFAULT_IMAGE_VERSION
    assert not cfg.master_config.image_uri
    assert not cfg.worker_config.image_uri


def test_build_cluster_gpu_l4_attaches_g2_machine() -> None:
    cluster = dataproc_cluster.build_cluster(
        infra=_infra(),
        settings=_settings(),
        project_id="proj-x",
        name="sf-cluster-run-abc",
        hardware="gpu",
        gpu_type="L4",
    )
    cfg = cluster.config
    assert cfg.worker_config.machine_type_uri == "g2-standard-8"
    assert next(iter(cfg.worker_config.accelerators)).accelerator_type_uri == "nvidia-l4"


def test_build_cluster_honours_worker_count() -> None:
    cluster = dataproc_cluster.build_cluster(
        infra=_infra(),
        settings=_settings(),
        project_id="proj-x",
        name="sf-cluster-run-abc",
        worker_count=5,
    )
    assert cluster.config.worker_config.num_instances == 5


# --- lifetime bounds -------------------------------------------------------------


def test_every_cluster_we_create_carries_both_lifetime_bounds() -> None:
    """The backstop for a killed orchestrator: a ``finally`` cannot run in a dead process."""
    from datetime import timedelta

    cluster = dataproc_cluster.build_cluster(
        infra=_infra(),
        settings=_settings(),
        project_id="proj-x",
        name="sf-cluster-run-abc",
    )
    lifecycle = cluster.config.lifecycle_config
    assert lifecycle.idle_delete_ttl == timedelta(seconds=1800)
    assert lifecycle.auto_delete_ttl == timedelta(seconds=86400)


def test_lifetime_bounds_follow_infra_not_config() -> None:
    """They live on `BatchInfra` on purpose — a config field would shift every run_id."""
    from dataclasses import replace
    from datetime import timedelta

    infra = replace(_infra(), cluster_idle_ttl_seconds=600, cluster_max_age_seconds=7200)
    cluster = dataproc_cluster.build_cluster(
        infra=infra, settings=_settings(), project_id="proj-x", name="sf-cluster-run-abc"
    )
    assert cluster.config.lifecycle_config.idle_delete_ttl == timedelta(seconds=600)
    assert cluster.config.lifecycle_config.auto_delete_ttl == timedelta(seconds=7200)


def test_zero_disables_a_bound_without_disabling_the_other() -> None:
    """The escape hatch for deliberately holding a cluster open, one bound at a time."""
    from dataclasses import replace
    from datetime import timedelta

    infra = replace(_infra(), cluster_idle_ttl_seconds=0)
    cluster = dataproc_cluster.build_cluster(
        infra=infra, settings=_settings(), project_id="proj-x", name="sf-cluster-run-abc"
    )
    lifecycle = cluster.config.lifecycle_config
    # An unset duration reads back as zero, not as absent — assert the *other* bound survived.
    assert lifecycle.idle_delete_ttl == timedelta(0)
    assert lifecycle.auto_delete_ttl == timedelta(seconds=86400)


def test_both_bounds_zero_omits_the_lifecycle_config_entirely() -> None:
    from dataclasses import replace

    infra = replace(_infra(), cluster_idle_ttl_seconds=0, cluster_max_age_seconds=0)
    assert (
        dataproc_cluster.build_lifecycle_config(
            infra.cluster_idle_ttl_seconds, infra.cluster_max_age_seconds
        )
        is None
    )


@pytest.mark.parametrize(
    ("idle", "max_age", "match"),
    [
        (60, 86400, "idle ttl"),  # under Dataproc's 5-minute floor
        (1800, 15 * 86400, "max age"),  # over Dataproc's 14-day ceiling
    ],
)
def test_out_of_range_bounds_raise_locally_rather_than_at_create(
    idle: int, max_age: int, match: str
) -> None:
    """A rejected create wastes staging that already happened, and the value came from a human."""
    with pytest.raises(ConfigError, match=match):
        dataproc_cluster.build_lifecycle_config(idle, max_age)


# --- _gpu_worker ---------------------------------------------------------------


def test_gpu_worker_defaults_to_t4() -> None:
    machine, accels = dataproc_cluster._gpu_worker(None)
    assert machine == "n1-standard-8"
    assert accels[0].accelerator_type_uri == "nvidia-tesla-t4"


def test_gpu_worker_unknown_type_raises() -> None:
    with pytest.raises(ConfigError, match="unsupported gpu_type"):
        dataproc_cluster._gpu_worker("H100")


# --- worker_machine_type / cluster_sizing ---------------------------------------


def test_the_worker_machine_is_read_from_one_place_by_both_readers() -> None:
    """`build_cluster` provisions against it and `cluster_sizing` sizes the executor for it."""
    assert dataproc_cluster.worker_machine_type("cpu") == "n1-standard-8"
    assert dataproc_cluster.worker_machine_type("gpu") == "n1-standard-8"  # a T4 rides an n1
    assert dataproc_cluster.worker_machine_type("gpu", "L4") == "g2-standard-8"
    assert dataproc_cluster.worker_machine_type("gpu", "A100") == "a2-highgpu-1g"
    assert dataproc_cluster.worker_machine_type("gpu", "A100_80GB") == "a2-ultragpu-1g"
    with pytest.raises(ConfigError, match="unsupported gpu_type"):
        dataproc_cluster.worker_machine_type("gpu", "H100")


def test_machine_family_selects_the_cpu_worker_and_master_family() -> None:
    """`compute.machine_family` was declared-but-inert for a long time; this is the wiring."""
    assert dataproc_cluster.worker_machine_type("cpu", None, "n2") == "n2-standard-8"
    assert dataproc_cluster.worker_machine_type("cpu", None, "n2d") == "n2d-standard-8"
    assert dataproc_cluster.worker_machine_type("cpu", None, "e2") == "e2-standard-8"
    assert dataproc_cluster.master_machine_type("c2") == "c2-standard-4"
    assert dataproc_cluster.master_machine_type("n2d") == "n2d-standard-4"


def test_machine_family_auto_is_exactly_todays_behaviour() -> None:
    """The default must render the identical cluster, or every existing config re-shapes."""
    assert dataproc_cluster.worker_machine_type("cpu", None, "auto") == "n1-standard-8"
    assert dataproc_cluster.master_machine_type("auto") == dataproc_cluster._DEFAULT_MASTER_MACHINE
    assert dataproc_cluster.worker_machine_type("cpu") == dataproc_cluster._DEFAULT_WORKER_MACHINE


def test_machine_family_is_ignored_on_gpu_because_the_accelerator_dictates_the_machine() -> None:
    """A T4 only attaches to n1 and an L4 comes bundled in g2 — honouring a family here would ask
    GCE for a shape it does not sell."""
    assert dataproc_cluster.worker_machine_type("gpu", "T4", "n2") == "n1-standard-8"
    assert dataproc_cluster.worker_machine_type("gpu", "L4", "e2") == "g2-standard-8"


def test_build_cluster_applies_the_machine_family_to_both_instance_groups() -> None:
    cluster = dataproc_cluster.build_cluster(
        infra=_infra(),
        settings=_settings(),
        project_id="proj-x",
        name="sf-cluster-run-abc",
        machine_family="n2",
    )
    assert cluster.config.master_config.machine_type_uri == "n2-standard-4"
    assert cluster.config.worker_config.machine_type_uri == "n2-standard-8"


def test_machine_family_reaches_the_sizing_plan_not_just_the_provisioned_cluster() -> None:
    """A fleet sized for a machine other than the one created is a silent mis-shape, so the
    knob has to land in both readers."""
    unit = {}
    for family in ("auto", "n2"):
        _, _, audit = dataproc_cluster.cluster_sizing(
            _cfg(compute={"machine_family": family}), ["theta"]
        )
        unit[family] = audit["plans"][0]["unit"]
    # Same 8 cores, different memory per core (n1-standard 3.75 GiB vs n2-standard 4.0) — the
    # sizer costing the machine it will actually get.
    assert unit["auto"]["cores"] == unit["n2"]["cores"] == 8
    assert unit["auto"]["memory_bytes"] == 30 * 1024**3
    assert unit["n2"]["memory_bytes"] == 32 * 1024**3


def test_machine_family_rejects_a_family_the_sizer_cannot_price() -> None:
    """Only families in `resources.catalog._MEMORY_PER_CORE_GIB` are offered — otherwise the
    profiler would silently fall back to a default memory-per-core for a machine it does not
    know."""
    with pytest.raises(ValidationError):
        _cfg(compute={"machine_family": "m1"})


def test_profiling_off_sizes_nothing_and_falls_back_to_the_old_cluster() -> None:
    # The documented escape hatch: mode="off" restores the pre-profiler two-worker cluster with
    # no job overlay at all.
    cfg = _cfg(
        data={"source_table": "t", "horizon": 7, "series_limit": 100},
        compute={"profile": {"mode": "off"}},
    )
    assert dataproc_cluster.cluster_sizing(cfg) == (None, {}, {})


def test_a_handed_in_profile_reshapes_the_cluster_executor() -> None:
    """The consumer half on the cluster path — same seam, same reason as the batch path.

    A cluster's shape is fixed at *create*, so the only measurement available here is a previous
    run's. `cluster_sizing` is handed one (by `profiling.profile_for_run`) rather than fetching it,
    which is what keeps this function pure and offline-testable.
    """
    from scale_forecasting.profiling.cost import build_profile
    from scale_forecasting.profiling.measure import MeasuredFit

    cfg = _cfg(data={"source_table": "t", "horizon": 7, "series_limit": 100})
    profile = build_profile(
        [
            MeasuredFit(
                ts_id=f"s{i}",
                model_type="theta",
                family="statistical",
                n_obs=400,
                wall_s=2.0,
                cpu_s=2.0,
                peak_rss_bytes=0,
                peak_gpu_bytes=None,
                ok=True,
                error=None,
                intraop_threads=1,
                process_rss_bytes=6 * 1024**3,
            )
            for i in range(4)
        ]
    )
    assert dataproc_cluster.cluster_sizing(cfg, profile=profile) != dataproc_cluster.cluster_sizing(
        cfg
    )


def test_the_cluster_sizing_shapes_the_executor_to_the_worker_it_will_run_on() -> None:
    cfg = _cfg(data={"source_table": "t", "horizon": 7, "series_limit": 100})
    workers, props, _sizing = dataproc_cluster.cluster_sizing(cfg)
    # One executor per n1-standard-8 worker, minus the core YARN keeps for the AppMaster.
    assert props["spark.executor.cores"] == "7"
    # Unlike the batch overlay, memory is always stated — Dataproc bakes a stale default
    # otherwise (see resources.cluster.translate_cluster).
    assert props["spark.executor.memory"] == "3584m"
    assert props["spark.executorEnv.OMP_NUM_THREADS"] == "1"
    assert props["spark.dynamicAllocation.maxExecutors"] == str(workers)


def test_the_cluster_sizing_also_hands_back_the_record_of_how_it_decided() -> None:
    """The cluster path had no header telemetry at all before this — a cluster run read blank.

    The third element is what `_stamp_cluster_telemetry` files under ``$.sizing.<family>``, so a
    worker split someone questions after an OOM is answerable from the registry.
    """
    cfg = _cfg(data={"source_table": "t", "horizon": 7, "series_limit": 100})
    workers, props, sizing = dataproc_cluster.cluster_sizing(cfg)
    assert sizing["family"] == "statistical"
    assert sizing["profile"] is None  # nothing was handed in; the record says so
    # The record describes the job that was actually submitted, not a second computation of it.
    assert sizing["translation"]["properties"] == props
    assert sizing["translation"]["worker_count"] == workers


def test_the_cluster_sizing_sizes_against_tasks_not_cells() -> None:
    # 100 series x 2 models = 200 cells -> ceil(200/8) = 25 buckets. Seven cells at a time per
    # worker x 8 target each = 56, so one worker suffices and Dataproc's own floor of two stands.
    cfg = _cfg(
        data={"source_table": "t", "horizon": 7, "series_limit": 100},
        compute={"bucket_target_cells": 8},
    )
    workers, _props, _sizing = dataproc_cluster.cluster_sizing(cfg)
    assert workers == 2


def test_the_cluster_sizing_widens_with_the_fan_out_and_stops_at_the_cap() -> None:
    cfg = _cfg(
        data={"source_table": "t", "horizon": 7, "series_limit": 20_000},
        compute={"bucket_target_cells": 8},
    )
    wide, _props, _sizing = dataproc_cluster.cluster_sizing(cfg)
    capped, _props, _sizing = dataproc_cluster.cluster_sizing(cfg, max_workers=3)
    assert wide > 2
    assert capped == 3


def test_the_cluster_sizing_sizes_to_the_executed_subset_not_the_whole_config() -> None:
    # Below the spend cap on both sides, so the comparison is the arithmetic and not the clamp.
    cfg = _cfg(data={"source_table": "t", "horizon": 7, "series_limit": 1_000})
    full, _props, _sizing = dataproc_cluster.cluster_sizing(cfg)
    subset, _props, _sizing = dataproc_cluster.cluster_sizing(cfg, ["theta"])
    assert 2 < subset < full < 10


def test_a_gpu_cluster_bounds_the_cells_that_share_the_card() -> None:
    # The whole point of the cluster translation: without spark.task.cpus a 7-core executor would
    # run seven neuralprophet cells on one T4 whatever fraction the config asked for.
    cfg = _cfg(
        models=["neuralprophet"],
        data={"source_table": "t", "horizon": 7, "series_limit": 100},
        compute={"gpu_fraction": 0.5},
    )
    _workers, props, _sizing = dataproc_cluster.cluster_sizing(cfg, hardware="gpu", gpu_type="T4")
    assert props["spark.task.cpus"] == "3"  # 7 // 3 = 2 cells on the card
    # Withheld deliberately: Dataproc leaves YARN GPU isolation off, so a resource request the
    # NodeManager never advertises fails every executor at launch.
    assert "spark.executor.resource.gpu.amount" not in props
    assert "spark.task.resource.gpu.amount" not in props


# --- build_job -----------------------------------------------------------------


def test_build_job_places_pyspark_job_on_cluster_with_contract() -> None:
    job = cluster_submit.build_job(
        cluster="sf-cluster-run-abc",
        launcher_uri="gs://code-bkt/runs/spark_main.py",
        package_uri="gs://code-bkt/runs/pkg-1234.zip",
        config_uri="gs://code-bkt/runs/run-abc.json",
        settings=_settings(),
        models=["theta", "holtwinters"],
        manage_header=False,
    )
    assert job.placement.cluster_name == "sf-cluster-run-abc"
    ps = job.pyspark_job
    assert ps.main_python_file_uri == "gs://code-bkt/runs/spark_main.py"
    assert list(ps.python_file_uris) == ["gs://code-bkt/runs/pkg-1234.zip"]
    args = list(ps.args)
    assert args[:2] == ["--config-uri", "gs://code-bkt/runs/run-abc.json"]
    # The same on-cluster contract as the Serverless batch (subset + contributor-mode header).
    assert args[args.index("--models") + 1] == "theta,holtwinters"
    assert args[args.index("--manage-header") + 1] == "false"


def test_build_job_defaults_omit_oncluster_flags() -> None:
    job = cluster_submit.build_job(
        cluster="sf-cluster-run-abc",
        launcher_uri="gs://c/spark_main.py",
        package_uri="gs://c/pkg.zip",
        config_uri="gs://c/run.json",
        settings=_settings(),
    )
    args = list(job.pyspark_job.args)
    assert "--models" not in args
    assert "--manage-header" not in args


def test_build_job_names_the_job_when_given_an_id() -> None:
    # The id goes on the wire, which is what lets the probe handle carry it *before* the submit
    # returns. Without that the cluster path is the one surface whose job cannot be addressed
    # during its own provisioning window.
    job = cluster_submit.build_job(
        cluster="sf-cluster-run-abc",
        launcher_uri="gs://c/spark_main.py",
        package_uri="gs://c/pkg.zip",
        config_uri="gs://c/run.json",
        settings=_settings(),
        job_id="run-abc-statistical-1",
    )
    assert job.reference.job_id == "run-abc-statistical-1"


def test_build_job_without_an_id_leaves_the_naming_to_dataproc() -> None:
    # An unset JobReference is how the API is told to assign one. Asserting the empty string rather
    # than absence because proto3 has no null: what matters is that we sent no id.
    job = cluster_submit.build_job(
        cluster="sf-cluster-run-abc",
        launcher_uri="gs://c/spark_main.py",
        package_uri="gs://c/pkg.zip",
        config_uri="gs://c/run.json",
        settings=_settings(),
    )
    assert job.reference.job_id == ""


def test_the_family_job_key_is_a_legal_dataproc_cluster_job_id() -> None:
    # The id `job_launch` puts in the handle is the one `build_job` submits, so it has to be legal
    # for a *cluster job* and not only for a Serverless batch. Dataproc's job-id charset is the
    # wider of the two, so a batch-legal id qualifies — pinned here rather than argued, because the
    # whole repair path now rests on the two ids being the same string.
    import re

    from scale_forecasting.registry.ids import JOB_FAMILIES, dataproc_job_id, make_job_key

    for family in JOB_FAMILIES:
        job_id = dataproc_job_id(make_job_key("run-abc", family, 1))
        assert re.fullmatch(r"[a-zA-Z0-9_-]{4,100}", job_id), job_id


# --- packed-venv delivery (cluster dependency mechanism) -----------------------


def test_build_job_use_venv_points_python_at_absolute_venv() -> None:
    job = cluster_submit.build_job(
        cluster="sf-cluster-run-abc",
        launcher_uri="gs://c/spark_main.py",
        package_uri="gs://c/pkg.zip",
        config_uri="gs://c/run.json",
        settings=_settings(),
        use_venv=True,
    )
    ps = job.pyspark_job
    # The venv is delivered by the cluster init action to an absolute path (not attached to the job:
    # job archives reach only executors, never the client-mode driver), so no archive_uris here and
    # both driver + executor Python point at the same absolute interpreter.
    assert list(ps.archive_uris) == []
    assert ps.properties["spark.pyspark.python"] == "/opt/sf-venv/bin/python"
    assert ps.properties["spark.pyspark.driver.python"] == "/opt/sf-venv/bin/python"


def test_build_job_carries_the_sizing_overlay() -> None:
    job = cluster_submit.build_job(
        cluster="sf-cluster-run-abc",
        launcher_uri="gs://c/spark_main.py",
        package_uri="gs://c/pkg.zip",
        config_uri="gs://c/run.json",
        settings=_settings(),
        properties={"spark.executor.cores": "7", "spark.task.cpus": "3"},
    )
    props = dict(job.pyspark_job.properties)
    assert props["spark.executor.cores"] == "7"
    assert props["spark.task.cpus"] == "3"


def test_the_venv_interpreter_pins_win_over_any_sizing_overlay() -> None:
    """A shape decision must never displace the interpreter — that would run bare Python."""
    job = cluster_submit.build_job(
        cluster="sf-cluster-run-abc",
        launcher_uri="gs://c/spark_main.py",
        package_uri="gs://c/pkg.zip",
        config_uri="gs://c/run.json",
        settings=_settings(),
        use_venv=True,
        properties={"spark.pyspark.python": "/usr/bin/python3", "spark.executor.cores": "7"},
    )
    props = dict(job.pyspark_job.properties)
    assert props["spark.pyspark.python"] == "/opt/sf-venv/bin/python"
    assert props["spark.executor.cores"] == "7"


def test_build_job_without_venv_stays_bare() -> None:
    job = cluster_submit.build_job(
        cluster="sf-cluster-run-abc",
        launcher_uri="gs://c/spark_main.py",
        package_uri="gs://c/pkg.zip",
        config_uri="gs://c/run.json",
        settings=_settings(),
    )
    ps = job.pyspark_job
    assert list(ps.archive_uris) == []
    assert "spark.pyspark.python" not in dict(ps.properties)


def _infra_with_venv() -> BatchInfra:
    return BatchInfra(
        code_bucket="code-bkt",
        container_image="us-docker.pkg.dev/proj-x/repo/runtime:latest",
        compute_sa="compute@proj-x.iam.gserviceaccount.com",
        subnetwork_uri="projects/proj-x/regions/us-central1/subnetworks/sf",
        venv_archive_uri="gs://code-bkt/envs/deadbeef.tar.gz",
    )


def test_resolve_cluster_deps_returns_archive_for_packed_venv() -> None:
    cfg = _cfg(compute={"spark_deps": "packed_venv"})
    assert (
        cluster_deps._resolve_cluster_deps(cfg, _infra_with_venv())
        == "gs://code-bkt/envs/deadbeef.tar.gz"
    )


def test_resolve_cluster_deps_rejects_container_on_cluster() -> None:
    cfg = _cfg(compute={"spark_deps": "container"})
    with pytest.raises(ConfigError, match="Serverless mechanism"):
        cluster_deps._resolve_cluster_deps(cfg, _infra_with_venv())


def test_resolve_cluster_deps_requires_archive_uri() -> None:
    cfg = _cfg(compute={"spark_deps": "packed_venv"})
    # infra without a venv archive configured — a cluster forecast job can't run bare.
    with pytest.raises(ConfigError, match="packed-venv archive"):
        cluster_deps._resolve_cluster_deps(cfg, _infra())


# --- get_cluster_job: non-blocking state read (probe path) ---------------------


class _FakeJobResult:
    def __init__(self, state_name: str, details: str = "") -> None:
        import types as _types

        self.status = _types.SimpleNamespace(
            state=_types.SimpleNamespace(name=state_name), details=details
        )


class _FakeJobClient:
    def __init__(self, result: Any = None, exc: Exception | None = None) -> None:
        self._result = result
        self._exc = exc
        self.seen: dict[str, Any] = {}

    def get_job(self, *, request: dict[str, Any], timeout: Any) -> Any:
        self.seen["request"] = request
        self.seen["timeout"] = timeout
        if self._exc is not None:
            raise self._exc
        return self._result


def test_get_cluster_job_returns_state_and_detail(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeJobClient(result=_FakeJobResult("RUNNING", details="in progress"))
    monkeypatch.setattr(cluster_telemetry, "_job_client", lambda region: client)

    state, detail = cluster_telemetry.get_cluster_job(
        "us-west1", "job-abc", settings=_settings(), timeout=20.0
    )

    assert (state, detail) == ("RUNNING", "in progress")
    # Addresses the job by (project, region, job_id) and forwards the timeout ceiling.
    assert client.seen["request"] == {
        "project_id": "proj-x",
        "region": "us-west1",
        "job_id": "job-abc",
    }
    assert client.seen["timeout"] == 20.0


def test_get_cluster_job_missing_detail_is_empty_string(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeJobClient(result=_FakeJobResult("DONE"))
    monkeypatch.setattr(cluster_telemetry, "_job_client", lambda region: client)

    state, detail = cluster_telemetry.get_cluster_job("us-central1", "j", settings=_settings())

    assert state == "DONE"
    assert detail == ""


def test_get_cluster_job_propagates_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    # An unknown job id raises NotFound so the probe caller can map it to NOT_FOUND (not a crash).
    from google.api_core.exceptions import NotFound

    monkeypatch.setattr(
        cluster_telemetry, "_job_client", lambda region: _FakeJobClient(exc=NotFound("gone"))
    )

    with pytest.raises(NotFound):
        cluster_telemetry.get_cluster_job("us-central1", "j", settings=_settings())


def test_cluster_init_script_reads_metadata_and_unpacks_to_absolute_dir() -> None:
    script = cluster_deps._CLUSTER_INIT_SCRIPT
    # Reads both metadata keys the cluster carries, and unpacks to the absolute venv dir the job's
    # Python points at — so driver + executors resolve the same interpreter.
    assert "attributes/sf-venv-archive-uri" in script
    assert "attributes/sf-venv-dir" in script
    assert 'TMP_ARCHIVE="$(mktemp -t sf-venv.XXXXXX.tar.gz)"' in script
    assert "trap 'rm -f -- \"${TMP_ARCHIVE}\"' EXIT" in script
    assert 'tar xzf "${TMP_ARCHIVE}" --no-same-owner -C "${VENV_DIR}"' in script
    assert "set -euo pipefail" in script  # a fetch/unpack failure fails the node, not silently bare
    assert cluster_deps._VENV_PYTHON == "/opt/sf-venv/bin/python"


# --- explaining a create failure the operator cannot trace to any config ---------


def test_a_retired_custom_gpu_image_is_explained_and_names_the_fallback() -> None:
    raw = RuntimeError(
        "400 Selected software image version '2.2.86-debian12' can no longer be used to "
        "create new clusters."
    )
    explained = dataproc_cluster._explain_create_failure(
        raw, "projects/p/global/images/sf-dataproc-gpu-abcd1234"
    )
    assert explained is not raw  # rewritten, not passed through
    text = str(explained)
    assert "sf-dataproc-gpu-abcd1234" in text  # the image nobody would think to suspect
    assert "SF_GPU_IMAGE" in text  # the knob that turns it off
    assert "2.2.86-debian12" in text  # the original message, retained


def test_the_same_failure_on_a_cpu_cluster_is_left_alone() -> None:
    # A CPU cluster creates from the moving alias, which resolves forward and never retires, so a
    # retirement message there is about a version the operator did choose. Rewriting it adds noise.
    raw = RuntimeError("400 Selected software image version can no longer be used")
    assert dataproc_cluster._explain_create_failure(raw, None, "cpu") is raw


def test_a_retired_pinned_gpu_image_points_at_the_pin_rather_than_the_config() -> None:
    # The stock GPU path is pinned to a sub-minor in our own code, so when that sub-minor retires
    # the raw message names a version the operator will never find by grepping their config.
    raw = RuntimeError(
        f"400 Selected software image version '{dataproc_cluster._GPU_IMAGE_VERSION}' can no "
        "longer be used to create new clusters."
    )
    explained = dataproc_cluster._explain_create_failure(raw, None, "gpu")
    assert explained is not raw
    text = str(explained)
    assert dataproc_cluster._GPU_IMAGE_VERSION in text  # the pin that expired
    assert "_GPU_IMAGE_VERSION" in text  # where to go change it
    assert "SF_GPU_IMAGE" in text  # the other way out
    assert "can no longer be used" in text  # the original message, retained


def test_an_ordinary_failure_is_passed_through_even_with_a_custom_image() -> None:
    raw = RuntimeError("Invalid machine type n1-bogus-9")
    assert dataproc_cluster._explain_create_failure(raw, "projects/p/global/images/x") is raw


# --- the quota preflight in front of the capacity walk -------------------------------------------


def _candidates() -> list[Any]:
    from scale_forecasting.compute_fallback import Candidate

    return [
        Candidate(region="us-central1", zone=None, subnetwork_uri="s"),
        Candidate(region="us-central1", zone="us-central1-b", subnetwork_uri="s"),
        Candidate(region="us-east1", zone="us-east1-c", subnetwork_uri="t"),
    ]


def _stub_preflights(monkeypatch, limits: dict[str, dict[str, str]]) -> None:
    """Pin `quota.preflight_cluster` to a per-region metric->limit table, no network."""
    from scale_forecasting import quota

    real = quota.preflight_cluster

    def fake(regions, project_id, **kwargs):
        def fetch(service, metric):
            value = limits.get(metric, {})
            return {
                "consumerQuotaLimits": [
                    {
                        "quotaBuckets": [
                            {"dimensions": {"region": r}, "effectiveLimit": v}
                            for r, v in value.items()
                        ]
                    }
                ]
            }

        return real(regions, project_id, fetch=fetch, **kwargs)

    monkeypatch.setattr(quota, "preflight_cluster", fake)


def _apply(monkeypatch, limits, ledger, **build):
    from scale_forecasting.dataproc_cluster import _apply_quota_preflight

    _stub_preflights(monkeypatch, limits)
    kwargs: dict = {
        "hardware": "gpu",
        "gpu_type": "T4",
        "worker_count": 8,
        "machine_family": "auto",
    }
    kwargs.update(build)
    return _apply_quota_preflight(_candidates(), project_id="p", build_kwargs=kwargs, ledger=ledger)


def test_a_region_with_no_gpu_quota_loses_every_candidate_in_it(monkeypatch):
    """The meters are regional and the candidates are zonal, so one verdict rules out both zones."""
    from scale_forecasting.capacity import HARD_CEILING, CapacityLedger

    ledger = CapacityLedger(service="dataproc_cluster")
    live, granted = _apply(
        monkeypatch,
        {
            "compute.googleapis.com/nvidia_t4_gpus": {"us-central1": "4", "us-east1": "0"},
            "compute.googleapis.com/cpus": {"us-central1": "200", "us-east1": "200"},
        },
        ledger,
    )
    assert [c.label for c in live] == ["us-central1/auto", "us-central1/us-central1-b"]
    assert ledger.dead_candidates == frozenset({"us-east1/us-east1-c"})
    assert all(a.verdict == HARD_CEILING for a in ledger.attempts)
    # Nothing was spent establishing it, and the ledger says so rather than implying a create.
    assert all(a.elapsed_seconds == 0.0 for a in ledger.attempts)
    assert granted["us-central1"] == 4


def test_a_clean_region_asks_for_exactly_what_was_planned(monkeypatch):
    from scale_forecasting.capacity import CapacityLedger

    ledger = CapacityLedger(service="dataproc_cluster")
    live, granted = _apply(
        monkeypatch,
        {
            "compute.googleapis.com/nvidia_t4_gpus": {"us-central1": "16", "us-east1": "16"},
            "compute.googleapis.com/cpus": {"us-central1": "200", "us-east1": "200"},
        },
        ledger,
    )
    assert len(live) == 3
    assert set(granted.values()) == {8}
    assert not ledger.attempts


def test_the_preflight_reading_rides_into_telemetry(monkeypatch):
    from scale_forecasting.capacity import CapacityLedger

    ledger = CapacityLedger(service="dataproc_cluster")
    _apply(
        monkeypatch,
        {
            "compute.googleapis.com/nvidia_t4_gpus": {"us-central1": "4", "us-east1": "0"},
            "compute.googleapis.com/cpus": {"us-central1": "200", "us-east1": "200"},
        },
        ledger,
    )
    payload = ledger.to_json()
    assert {entry["region"] for entry in payload["preflight"]} == {"us-central1", "us-east1"}


def test_an_unreadable_meter_leaves_every_candidate_standing(monkeypatch):
    """A diagnostic that can block a launch is worse than no diagnostic."""
    from scale_forecasting import quota
    from scale_forecasting.capacity import CapacityLedger

    def boom(*args, **kwargs):
        raise RuntimeError("no ADC")

    monkeypatch.setattr(quota, "preflight_cluster", boom)
    from scale_forecasting.dataproc_cluster import _apply_quota_preflight

    ledger = CapacityLedger(service="dataproc_cluster")
    live, granted = _apply_quota_preflight(
        _candidates(),
        project_id="p",
        build_kwargs={"hardware": "gpu", "gpu_type": "T4", "worker_count": 8},
        ledger=ledger,
    )
    assert len(live) == 3
    assert granted == {}
    assert not ledger.attempts


def _walk_with_preflight(monkeypatch, *, preflight: bool, limits: dict) -> dict:
    """Drive the capacity walk with the create stubbed out; return the kwargs the create saw.

    Everything here is offline: `quota.preflight_cluster` reads a table instead of the API and
    `_attempt_cluster_at` records rather than provisions, so the only live thing left is the
    branch under test.
    """
    from scale_forecasting import dataproc_cluster as dc

    _stub_preflights(monkeypatch, limits)
    seen: dict = {}

    def fake_attempt(cand, *, project_id, name, build_kwargs):
        seen.update(build_kwargs)
        return cand

    monkeypatch.setattr(dc, "_attempt_cluster_at", fake_attempt)
    dc._create_cluster_across_candidates(
        _candidates(),
        project_id="p",
        name="sf-cluster-run-abc",
        build_kwargs={
            "hardware": "gpu",
            "gpu_type": "T4",
            "worker_count": 8,
            "machine_family": "auto",
        },
        preflight=preflight,
    )
    return seen


_TIGHT_QUOTA = {
    "compute.googleapis.com/nvidia_t4_gpus": {"us-central1": "4", "us-east1": "4"},
    "compute.googleapis.com/cpus": {"us-central1": "200", "us-east1": "200"},
}


def test_the_preflight_clamps_the_create_to_what_the_region_will_grant(monkeypatch):
    """The on case, stated so the off case below means something."""
    assert (
        _walk_with_preflight(monkeypatch, preflight=True, limits=_TIGHT_QUOTA)["worker_count"] == 4
    )


def test_preflight_off_asks_for_the_planned_fleet_and_never_reads_the_quota(monkeypatch):
    """`compute.capacity.preflight=false` is the documented escape for an operator who knows their
    quota and wants the submit path shorter. Skipping the read has to mean *both* halves: no API
    call, and no clamp — the create asks for the eight workers that were planned and finds out from
    Dataproc, exactly as it did before the preflight existed."""
    from scale_forecasting import quota

    def boom(*args, **kwargs):  # the read is the thing being skipped; calling it fails the test
        raise AssertionError("preflight=False still read the quota")

    monkeypatch.setattr(quota, "preflight_cluster", boom)
    assert _walk_with_preflight(monkeypatch, preflight=False, limits={})["worker_count"] == 8


# --- the wait on a cluster job: patience vs. teardown --------------------------
#
# The 2026-09-13 loss in one section. A GPU cluster job was two hours into a three-hour fit when
# the launcher's own hard-coded two-hour ceiling expired; teardown lives in a ``finally``, so the
# launcher deleted the cluster out from under a healthy job and took 1,941 landed cells with it.
# Two things were wrong and both are tested here: the ceiling was not the operator's to move, and
# "I stopped watching" was treated as "the job is over".


class _ClusterLifecycle:
    """Every seam `submit_cluster_job` touches, replaced — so the lifecycle runs entirely offline.

    Records the one thing these tests are about: whether the cluster got deleted.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, outcome: Any) -> None:
        import types

        from scale_forecasting import job_outcome
        from scale_forecasting.profiling import source as profile_source

        self.deleted: list[str] = []
        self.stamped: list[str] = []
        self.wait_kwargs: dict[str, Any] = {}

        def _wait(client, project_id, region, job, **kwargs):
            self.wait_kwargs.update(kwargs)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(profile_source, "profile_for_run", lambda cfg, **k: None)
        monkeypatch.setattr(job_outcome, "launch_window_start", lambda: None)
        monkeypatch.setattr(
            cluster_submit, "stage_code", lambda bucket: ("gs://p.zip", "gs://m.py")
        )
        monkeypatch.setattr(cluster_submit, "stage_config", lambda *a, **k: "gs://cfg.json")
        monkeypatch.setattr(cluster_submit, "_stage_cluster_init", lambda infra: "gs://init.sh")
        monkeypatch.setattr(cluster_submit, "resolve_candidates", lambda **k: ["candidate"])
        monkeypatch.setattr(
            cluster_submit,
            "_create_cluster_across_candidates",
            lambda *a, **k: types.SimpleNamespace(region="us-central1"),
        )
        monkeypatch.setattr(cluster_submit, "_cluster_client", lambda region: object())
        monkeypatch.setattr(cluster_submit, "_job_client", lambda region: object())
        monkeypatch.setattr(cluster_submit, "build_job", lambda **k: object())
        monkeypatch.setattr(
            cluster_submit, "_stamp_cluster_telemetry", lambda rid, s, st: self.stamped.append(rid)
        )
        monkeypatch.setattr(
            cluster_submit,
            "_delete_cluster",
            lambda client, project, region, name: self.deleted.append(name),
        )
        monkeypatch.setattr(cluster_submit, "_submit_job_and_wait", _wait)


def _done_job() -> Any:
    return ("real-job-id", "DONE", "")


def _venv_cfg() -> RunConfig:
    return _cfg(compute={"spark_deps": "packed_venv"})


def test_a_job_that_finishes_still_tears_its_ephemeral_cluster_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The baseline the next two tests are measured against: nothing here weakens teardown."""
    lifecycle = _ClusterLifecycle(monkeypatch, _done_job())
    job_id, region = cluster_submit.submit_cluster_job(
        _venv_cfg(), settings=_settings(), infra=_infra_with_venv()
    )
    assert (job_id, region) == ("real-job-id", "us-central1")
    assert len(lifecycle.deleted) == 1


def test_the_deterministic_id_reaches_the_submitted_job(monkeypatch: pytest.MonkeyPatch) -> None:
    # `job_id` used to be a return-value fallback and nothing else — it never reached the wire, so
    # Dataproc named the job and the registry could not know the name until the call came back.
    _ClusterLifecycle(monkeypatch, _done_job())
    built: dict[str, Any] = {}
    monkeypatch.setattr(cluster_submit, "build_job", lambda **k: built.update(k) or object())

    cluster_submit.submit_cluster_job(
        _venv_cfg(), settings=_settings(), infra=_infra_with_venv(), job_id="run-abc-statistical-1"
    )

    assert built["job_id"] == "run-abc-statistical-1"


def test_a_submit_that_returns_no_id_still_reports_the_one_we_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Once we name the job, an empty id in the response is a gap in the response and not a gap in
    # our knowledge. Returning "" here would throw away an id the caller is about to record.
    _ClusterLifecycle(monkeypatch, ("", "DONE", ""))

    job_id, _region = cluster_submit.submit_cluster_job(
        _venv_cfg(), settings=_settings(), infra=_infra_with_venv(), job_id="run-abc-statistical-1"
    )

    assert job_id == "run-abc-statistical-1"


def test_a_job_that_fails_still_tears_its_ephemeral_cluster_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A terminal FAILED job is *finished*, so its cluster has no further work to do."""
    from scale_forecasting.errors import EngineError

    lifecycle = _ClusterLifecycle(monkeypatch, ("real-job-id", "FAILED", "OOM in the executor"))
    with pytest.raises(EngineError, match="terminal state FAILED"):
        cluster_submit.submit_cluster_job(
            _venv_cfg(), settings=_settings(), infra=_infra_with_venv()
        )
    assert len(lifecycle.deleted) == 1


def test_a_wait_that_merely_expires_leaves_the_cluster_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 2026-09-13 regression test. A `WaitExpired` says nothing about the job — it says the
    launcher stopped looking. Tearing down on it is the launcher killing its own healthy run."""
    from scale_forecasting.errors import EngineError

    lifecycle = _ClusterLifecycle(monkeypatch, cluster_submit.WaitExpired("job-9", 86400.0))
    with pytest.raises(EngineError) as caught:
        cluster_submit.submit_cluster_job(
            _venv_cfg(), settings=_settings(), infra=_infra_with_venv()
        )
    assert lifecycle.deleted == []
    message = str(caught.value)
    # The operator is left with three things: the job to follow, where its cluster is, and the dial.
    assert "job-9" in message
    assert "LEFT RUNNING" in message
    assert "us-central1" in message
    assert "SF_CLUSTER_JOB_WAIT_S" in message
    # Telemetry is stamped on this path too — the sizing is exactly what a stuck job needs read.
    assert len(lifecycle.stamped) == 1


def test_the_cluster_job_wait_comes_from_infra_not_from_a_module_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other half of the 2026-09-13 defect: the ceiling was hard-coded, so no operator could
    move it. It is now `BatchInfra.cluster_job_wait_seconds`, and it must be what gets threaded."""
    lifecycle = _ClusterLifecycle(monkeypatch, _done_job())
    infra = _infra_with_venv()
    cluster_submit.submit_cluster_job(_venv_cfg(), settings=_settings(), infra=infra)
    assert lifecycle.wait_kwargs["wait_timeout"] == float(infra.cluster_job_wait_seconds)
    assert lifecycle.wait_kwargs["grace_s"] == infra.stall_grace_seconds


def test_the_default_client_wait_outlasts_every_bound_that_actually_stops_the_spend() -> None:
    """A client wait shorter than the cluster's own bounds converts long runs into lost ones for no
    saving: the launcher going away stops no meter. So it sits above the server-side ttl that does.

    It also sits well above the control-plane ceiling, which is a different number for a different
    job — `dataproc_cluster._WAIT_TIMEOUT_SECONDS` bounds create and delete, operations that take
    minutes; conflating the two is what broke.
    """
    infra = _infra_with_venv()
    assert infra.cluster_job_wait_seconds >= infra.cluster_max_age_seconds
    assert infra.cluster_job_wait_seconds > dataproc_cluster._WAIT_TIMEOUT_SECONDS
