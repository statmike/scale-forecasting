"""Offline tests for the whole Ray-on-Vertex launch path — five modules, one file.

No network: the pure job-spec assembly (:func:`ray_submit.build_entrypoint`,
:func:`ray_telemetry.extract_ray_telemetry`), infra resolution (:class:`ray_infra.RayInfra`), the
error classifiers and region fallback in ``ray_cluster``, the dashboard-warmup and token-refresh
policy in ``ray_jobs``, and the whole cluster lifecycle with ``vertex_ray`` +
``JobSubmissionClient`` monkeypatched — asserting the two load-bearing lifecycle properties:
**ephemeral creates then deletes (even when the job raises)**, and **reuse skips both create and
delete**. The live T4 path is the ``@gpu`` smoke in ``tests/integration/test_ray_gpu_smoke.py``.

Deliberately one file rather than five. The highest-value tests here are *about the seam between*
modules — that ``submit_ray`` tears an ephemeral cluster down even when ``ray_jobs`` raises, that a
stockout inside ``ray_cluster``'s fallback loop still yields a job from ``submit_ray``. Filing those
under one module or the other would hide that they are cross-module assertions. Same precedent as
``test_submit.py`` and ``test_dataproc_cluster.py``.

**Patch the defining module, always.** Every fake below is installed on the module that *defines*
the name (``ray_cluster``, ``ray_jobs``, ``ray_telemetry``), never on ``ray_submit`` — which is why
``ray_submit`` calls its siblings module-qualified (``ray_cluster._get_cluster(...)``) rather than
importing their symbols. The two exceptions are ``ray_submit``'s own names, ``_stage_config`` and
``submit_ray``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pytest

from scale_forecasting import (
    capacity,
    ray_cluster,
    ray_infra,
    ray_jobs,
    ray_reaper,
    ray_submit,
    ray_telemetry,
)
from scale_forecasting.config import RunConfig
from scale_forecasting.engines import ray_io
from scale_forecasting.errors import ConfigError, EngineError
from scale_forecasting.profiling import source as profiling_source
from scale_forecasting.registry.ids import make_run_id
from scale_forecasting.settings import Settings


@pytest.fixture(autouse=True)
def _no_launch_sweep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Creating a cluster now reclaims leaked ones first; offline, that would be live Vertex I/O.

    The switch is the product's own (`ray_reaper.SWEEP_ON_LAUNCH_ENV`), so this both keeps the
    tests offline and exercises the documented way to turn the sweep off.
    """
    monkeypatch.setenv(ray_reaper.SWEEP_ON_LAUNCH_ENV, "0")


_CPU = "theta"
_GPU = "neuralprophet"


def _cfg(**over: Any) -> RunConfig:
    base: dict[str, Any] = {
        "run_name": "ray submit test",
        "python_runtime": "ray",
        "data": {"source_table": "source_series_native", "horizon": 7, "series_limit": 8},
        "models": [_CPU, _GPU],
        "compute": {"use_gpu": True},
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


def _infra(**over: Any) -> ray_infra.RayInfra:
    base: dict[str, Any] = {
        "network": "projects/proj-x/global/networks/scale-forecasting",
        "compute_sa": "compute@proj-x.iam.gserviceaccount.com",
        "code_bucket": "code-bkt",
    }
    base.update(over)
    return ray_infra.RayInfra(**base)


# --- build_entrypoint: the on-cluster command ----------------------------------


def test_build_entrypoint_wires_config_and_infra_args() -> None:
    ep = ray_submit.build_entrypoint("gs://code-bkt/runs/run-abc.json", _settings())
    assert ep.startswith("python -m scale_forecasting.ray_entry --config-uri ")
    assert "gs://code-bkt/runs/run-abc.json" in ep
    assert "--sf-project-id proj-x" in ep


def test_build_entrypoint_defaults_omit_oncluster_flags() -> None:
    # Standalone submit (no subset, header-owning) omits both coordination flags, like build_batch.
    ep = ray_submit.build_entrypoint("gs://c/r.json", _settings())
    assert "--models" not in ep
    assert "--manage-header" not in ep


def test_build_entrypoint_appends_oncluster_flags_when_non_default() -> None:
    ep = ray_submit.build_entrypoint(
        "gs://c/r.json", _settings(), models=[_CPU, _GPU], manage_header=False
    )
    assert "--models theta,neuralprophet" in ep
    assert "--manage-header false" in ep


# --- RayInfra resolution -------------------------------------------------------


def test_ray_infra_resolve_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SF_RAY_NETWORK", "projects/p/global/networks/n")
    monkeypatch.setenv("SF_COMPUTE_SA", "sa@x.iam")
    monkeypatch.setenv("SF_CODE_BUCKET", "code-bkt")
    infra = ray_infra.RayInfra.resolve()
    assert infra.network.endswith("/networks/n")
    assert infra.code_bucket == "code-bkt"
    assert infra.ray_version == ray_infra._DEFAULT_RAY_VERSION


def test_ray_infra_resolve_without_network_is_public_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # SF_RAY_NETWORK is optional: unset → network is None → public endpoint (no VPC peering needed).
    monkeypatch.delenv("SF_RAY_NETWORK", raising=False)
    monkeypatch.delenv("SF_RAY_NETWORK_ATTACHMENT", raising=False)
    monkeypatch.setenv("SF_COMPUTE_SA", "sa@x.iam")
    monkeypatch.setenv("SF_CODE_BUCKET", "code-bkt")
    infra = ray_infra.RayInfra.resolve()
    assert infra.network is None
    assert infra.network_attachment is None
    assert infra.compute_sa == "sa@x.iam"


def test_ray_infra_resolve_reads_network_attachment(monkeypatch: pytest.MonkeyPatch) -> None:
    # SF_RAY_NETWORK_ATTACHMENT (PSC-I) resolves onto network_attachment — the preferred path.
    monkeypatch.delenv("SF_RAY_NETWORK", raising=False)
    monkeypatch.setenv(
        "SF_RAY_NETWORK_ATTACHMENT",
        "projects/123/regions/us-central1/networkAttachments/scale-forecasting-ray",
    )
    monkeypatch.setenv("SF_COMPUTE_SA", "sa@x.iam")
    monkeypatch.setenv("SF_CODE_BUCKET", "code-bkt")
    infra = ray_infra.RayInfra.resolve()
    assert infra.network_attachment.endswith("/networkAttachments/scale-forecasting-ray")
    assert infra.network is None


def test_ray_infra_resolve_missing_var_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("SF_RAY_NETWORK", "SF_COMPUTE_SA", "SF_CODE_BUCKET"):
        monkeypatch.delenv(var, raising=False)
    # network is optional now, so the first *required* var that's missing is SF_COMPUTE_SA.
    with pytest.raises(ConfigError, match="SF_COMPUTE_SA"):
        ray_infra.RayInfra.resolve()


def test_ray_infra_from_terraform_outputs_maps_keys() -> None:
    outputs = {
        "network_id": "projects/p/global/networks/scale-forecasting",
        "compute_sa": "sa@x.iam",
        "code_bucket": "code-bkt",
    }
    infra = ray_infra.RayInfra.from_terraform_outputs(outputs)
    assert infra.network == "projects/p/global/networks/scale-forecasting"
    assert infra.compute_sa == "sa@x.iam"
    assert infra.code_bucket == "code-bkt"


def test_ray_infra_from_terraform_outputs_without_network_is_public() -> None:
    # network_id is optional (a deployment without private-services access omits it) → public.
    infra = ray_infra.RayInfra.from_terraform_outputs({"compute_sa": "s", "code_bucket": "b"})
    assert infra.network is None
    assert infra.network_attachment is None


def test_ray_infra_from_terraform_outputs_reads_network_attachment() -> None:
    # network_attachment_id (PSC-I) is the supported private path — carried through from TF outputs.
    outputs = {
        "compute_sa": "sa@x.iam",
        "code_bucket": "code-bkt",
        "network_attachment_id": (
            "projects/123/regions/us-central1/networkAttachments/scale-forecasting-ray"
        ),
    }
    infra = ray_infra.RayInfra.from_terraform_outputs(outputs)
    assert infra.network_attachment.endswith("/networkAttachments/scale-forecasting-ray")


def test_ray_infra_from_terraform_outputs_missing_key_raises() -> None:
    with pytest.raises(ConfigError, match="code_bucket"):
        ray_infra.RayInfra.from_terraform_outputs({"compute_sa": "s"})


# --- extract_ray_telemetry: the header overlay ---------------------------------


class _FakeCluster:
    """Mirrors the vertex_ray Cluster shape (only the fields telemetry + submit read)."""

    dashboard_address = "1.2.3.4:8265"
    ray_version = "2.47"
    python_version = "3.11"


def test_extract_ray_telemetry_flattens_plan_and_cluster() -> None:
    cfg = _cfg()
    plan = ray_io.plan_cluster(cfg, run_id="rid")
    tel = ray_telemetry.extract_ray_telemetry(
        plan,
        cluster=_FakeCluster(),
        job_id="job-1",
        job_status="SUCCEEDED",
        total_wall_s=123.4,
        reuse=False,
    )
    assert tel["runtime"] == "ray"
    assert tel["cluster_name"] == plan.cluster_name
    assert tel["reuse"] is False
    assert tel["job_id"] == "job-1"
    assert tel["total_wall_s"] == 123.4
    assert tel["cpu_node_count"] == plan.cpu_node_count
    assert tel["gpu_node_count"] == plan.gpu_node_count
    assert tel["accelerator_type"] == "NVIDIA_TESLA_T4"
    assert tel["ray_version"] == "2.47"
    # Elastic spec shows up for auditability on v_run_summary.
    assert tel["autoscale"] is True
    assert tel["cpu_min_nodes"] == plan.cpu_min_nodes
    assert tel["cpu_max_nodes"] == plan.cpu_max_nodes
    assert tel["gpu_min_nodes"] == plan.gpu_min_nodes
    assert tel["gpu_max_nodes"] == plan.gpu_max_nodes


def test_extract_ray_telemetry_is_json_serializable() -> None:
    import json

    plan = ray_io.plan_cluster(_cfg(), run_id="rid")
    tel = ray_telemetry.extract_ray_telemetry(
        plan,
        cluster=_FakeCluster(),
        job_id="j",
        job_status="SUCCEEDED",
        total_wall_s=1.0,
        reuse=False,
    )
    assert json.loads(json.dumps(tel, sort_keys=True))["runtime"] == "ray"


def test_extract_ray_telemetry_degrades_on_bare_cluster() -> None:
    # A cluster object missing ray/python/dashboard attrs yields None for them, never a raise.
    plan = ray_io.plan_cluster(_cfg(), run_id="rid")
    tel = ray_telemetry.extract_ray_telemetry(
        plan, cluster=object(), job_id="j", job_status="STOPPED", total_wall_s=None, reuse=True
    )
    assert tel["ray_version"] is None
    assert tel["dashboard_address"] is None
    assert tel["reuse"] is True


# --- _worker_resources: the AutoscalingSpec wiring ------------------------------
#
# The pool builder imports vertex_ray lazily, so we inject fakes via sys.modules — this keeps the
# test offline and independent of whether the [ray] extra is installed. The fakes record the kwargs
# each Resources gets so we can assert whether an AutoscalingSpec was attached.
#
# Both bindings are patched, not just sys.modules, and the reason is subtle enough to be worth
# stating. `from google.cloud.aiplatform import vertex_ray` resolves the *attribute* on the parent
# package first and only falls back to sys.modules if that lookup fails. vertex_ray is a lazy
# submodule, so the attribute is normally absent and the sys.modules patch wins — but the moment any
# test in the same session genuinely imports it, the attribute exists for the rest of the run and
# the double is silently bypassed. The fakes then never get used, `_worker_resources` returns real
# Resources objects with no `.kwargs`, and these two tests fail in a full run while passing in
# isolation.
#
# That is not hypothetical: it happened when a throwaway test imported the real SDK, and the symptom
# was two unrelated-looking failures 200 tests later. A test double whose correctness depends on
# what else the session imported is a guard that stops guarding without saying so.


@pytest.fixture
def _fake_vertex_ray(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inject fake ``vertex_ray`` + ``AutoscalingSpec`` modules that record Resources kwargs."""
    import sys
    import types

    class _FakeResources:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeAutoscalingSpec:
        def __init__(self, *, min_replica_count: int, max_replica_count: int) -> None:
            self.min_replica_count = min_replica_count
            self.max_replica_count = max_replica_count

    vr_mod = types.ModuleType("google.cloud.aiplatform.vertex_ray")
    vr_mod.Resources = _FakeResources  # type: ignore[attr-defined]
    res_mod = types.ModuleType("google.cloud.aiplatform.vertex_ray.util.resources")
    res_mod.AutoscalingSpec = _FakeAutoscalingSpec  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google.cloud.aiplatform.vertex_ray", vr_mod)
    monkeypatch.setitem(sys.modules, "google.cloud.aiplatform.vertex_ray.util.resources", res_mod)

    from google.cloud import aiplatform

    monkeypatch.setattr(aiplatform, "vertex_ray", vr_mod, raising=False)


def test_worker_resources_attaches_autoscaling_spec_per_pool(_fake_vertex_ray: None) -> None:
    plan = ray_io.plan_cluster(
        _cfg(compute={"use_gpu": True, "ray_cpu_max_nodes": 20, "ray_gpu_max_nodes": 4}),
        run_id="rid",
    )
    workers = ray_cluster._worker_resources(plan)
    assert len(workers) == 2  # CPU + GPU pool
    specs = {}
    for w in workers:
        spec = w.kwargs["autoscaling_spec"]
        assert spec is not None
        # Distinguish CPU vs GPU pool by the accelerator kwarg.
        pool = "gpu" if w.kwargs.get("accelerator_count") else "cpu"
        specs[pool] = (spec.min_replica_count, spec.max_replica_count)
    assert specs["cpu"] == (plan.cpu_min_nodes, 20)
    assert specs["gpu"] == (plan.gpu_min_nodes, 4)


def test_worker_resources_omits_spec_when_autoscale_off(_fake_vertex_ray: None) -> None:
    plan = ray_io.plan_cluster(
        _cfg(compute={"use_gpu": True, "ray_autoscale": False}), run_id="rid"
    )
    workers = ray_cluster._worker_resources(plan)
    assert workers  # pools still built
    for w in workers:
        assert w.kwargs["autoscaling_spec"] is None
        assert w.kwargs["node_count"] >= 1  # fixed path keeps the derived node count


# --- submit_ray: the lifecycle (vertex_ray + JobSubmissionClient monkeypatched) --
#
# The helpers that touch the network (_create_cluster/_get_cluster/_delete_cluster/_submit_and_poll)
# are monkeypatched to record calls, so the lifecycle *ordering* is what's under test — the pure
# plan/entrypoint/telemetry are covered above.


@pytest.fixture
def _stubbed_lifecycle(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Stub the network seams + staging + telemetry; record the lifecycle calls in order."""
    calls: dict[str, Any] = {
        "created": 0,
        "deleted": 0,
        "submitted": 0,
        "telemetry": None,
        "order": [],
    }

    def _fake_stage(cfg: RunConfig, run_id: str, infra: ray_infra.RayInfra) -> str:
        return f"gs://code-bkt/runs/{run_id}.json"

    def _fake_create(plan: Any, infra: Any, name: str, labels: dict[str, str]) -> str:
        calls["created"] += 1
        calls["order"].append("create")
        calls["create_name"] = name
        calls["create_labels"] = labels
        return f"projects/proj-x/locations/us-central1/persistentResources/{name}"

    def _fake_get(resource_name: str) -> Any:
        calls["order"].append("get")
        return _FakeCluster()

    def _fake_delete(resource_name: str) -> None:
        calls["deleted"] += 1
        calls["order"].append("delete")
        calls["delete_name"] = resource_name
        calls.setdefault("delete_names", []).append(resource_name)

    def _fake_submit(
        cluster_resource_name: str,
        entrypoint: str,
        runtime_env: dict,
        *,
        wait: bool,
        submission_id: str | None = None,
    ) -> tuple[str, str]:
        calls["submitted"] += 1
        calls["order"].append("submit")
        calls["submit_resource_name"] = cluster_resource_name
        calls["entrypoint"] = entrypoint
        calls["runtime_env"] = runtime_env
        calls["wait"] = wait
        calls["submission_id"] = submission_id
        return "job-xyz", "SUCCEEDED", ""

    def _fake_stamp(
        telemetry: dict, run_id: str, settings: Settings, *, sizing: dict | None = None
    ) -> None:
        calls["telemetry"] = telemetry
        calls["sizing"] = sizing

    def _fake_init(settings: Settings, region: str) -> None:
        calls["init_project"] = settings.project_id
        calls.setdefault("init_regions", []).append(region)

    def _fake_cluster_error(resource_name: str) -> str:
        # Default: no resource-side error text (tests that need one override this).
        return calls.get("cluster_error", "")

    def _fake_state(resource_name: str) -> str:
        # Default: nothing is squatting on the run-derived name, so the pre-create clear is a
        # no-op. Tests about leftovers override this. Stubbed rather than left real because the
        # real read builds a Vertex client and would go looking for credentials.
        calls.setdefault("state_reads", []).append(resource_name)
        return str(calls.get("resource_state", ray_cluster._ABSENT))

    monkeypatch.setattr(ray_cluster, "_init_vertex", _fake_init)
    monkeypatch.setattr(ray_cluster, "_resource_state", _fake_state)
    monkeypatch.setattr(ray_cluster, "_cluster_error_message", _fake_cluster_error)
    monkeypatch.setattr(ray_submit, "_stage_config", _fake_stage)
    monkeypatch.setattr(ray_cluster, "_create_cluster", _fake_create)
    monkeypatch.setattr(ray_cluster, "_get_cluster", _fake_get)
    monkeypatch.setattr(ray_cluster, "_delete_cluster", _fake_delete)
    monkeypatch.setattr(ray_jobs, "_submit_and_poll", _fake_submit)
    monkeypatch.setattr(ray_telemetry, "_stamp_ray_telemetry", _fake_stamp)
    # No registry to ask for a past run's measurements: submit sizes off declared config here, the
    # same as an unprofiled deployment. (Left unstubbed, `profile_for_run` would try a real
    # BigQuery lookup against the fake project and degrade to None the slow way.)
    monkeypatch.setattr(profiling_source, "profile_for_run", lambda cfg, settings=None: None)
    return calls


def test_submit_ray_ephemeral_creates_submits_and_deletes(
    _stubbed_lifecycle: dict[str, Any],
) -> None:
    calls = _stubbed_lifecycle
    job_id, resource_name, region = ray_submit.submit_ray(
        _cfg(), settings=_settings(), infra=_infra(), wait=True, submission_id="sf-rid-ml-a1"
    )
    assert job_id == "job-xyz"
    # submit_ray also hands back the cluster's resource path + landed region for later probing.
    assert resource_name.endswith("/persistentResources/" + calls["create_name"])
    assert region == "us-central1"
    assert calls["created"] == 1
    assert calls["submitted"] == 1
    assert calls["deleted"] == 1  # ephemeral tears down
    assert calls["order"] == ["create", "get", "submit", "delete"]
    assert calls["telemetry"]["cluster_name"].startswith("sf-ray-")
    # Every cluster we create is labelled on the way up: `ray_reaper` has nothing to scope itself
    # with otherwise, and an unlabelled cluster is one it can never reclaim.
    assert calls["create_labels"] == {"app": "scale-forecasting", "registry": "ds_x"}
    # Vertex SDK is pinned to the configured project (never the ambient GOOGLE_CLOUD_PROJECT).
    assert calls["init_project"] == "proj-x"
    # The caller-supplied id is threaded to the Ray job so its own submission id is deterministic.
    assert calls["submission_id"] == "sf-rid-ml-a1"


def test_creating_a_cluster_first_reclaims_what_a_killed_run_left_behind(
    _stubbed_lifecycle: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The only always-on half of the leak fix, so the wiring is worth pinning.

    Vertex has no TTL to hang a ceiling on, so `ray_reaper.sweep_on_launch` runs at the one moment
    this deployment is guaranteed to be awake and paying attention: just before it asks the same
    region for more capacity. If this call goes missing, nothing reclaims a leaked cluster until a
    human thinks to run the verb.
    """
    swept: list[tuple[str, ...]] = []

    def _fake_sweep(settings: Any, regions: Any) -> tuple[str, ...]:
        swept.append(tuple(regions))
        return ()

    monkeypatch.setattr(ray_reaper, "sweep_on_launch", _fake_sweep)
    ray_submit.submit_ray(_cfg(), settings=_settings(), infra=_infra(), wait=True)
    assert swept == [("us-central1",)]


def test_submit_ray_records_both_pool_plans_under_its_own_family(
    _stubbed_lifecycle: dict[str, Any],
) -> None:
    """Ray sizes two pools per job, and the record has to say which job they belong to.

    A deep-learning job still has a (fallback) CPU pool labelled ``"cpu"``; filing the record
    under a pool's label would bury the job under a name no reader would look for.
    """
    calls = _stubbed_lifecycle
    ray_submit.submit_ray(_cfg(), settings=_settings(), infra=_infra(), models=[_GPU], wait=True)
    sizing = calls["sizing"]
    assert sizing["family"] == "deep_learning"
    assert len(sizing["plans"]) == 2  # the CPU pool and the GPU pool, sized separately
    # Ray sets task options rather than platform properties, so there is nothing to translate.
    assert sizing["translation"] is None


def test_submit_ray_deletes_even_when_job_raises(
    _stubbed_lifecycle: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The teardown-in-finally guarantee: a non-SUCCEEDED terminal state raises, but the ephemeral
    # cluster is still deleted (no orphaned T4s billing forever).
    calls = _stubbed_lifecycle

    def _failing_submit(
        cluster_resource_name: str,
        entrypoint: str,
        runtime_env: dict,
        *,
        wait: bool,
        submission_id: str | None = None,
    ) -> tuple[str, str, str]:
        calls["order"].append("submit")
        detail = "message: boom\ndriver log tail:\nTraceback ... RuntimeError: boom"
        return "job-fail", "FAILED", detail

    monkeypatch.setattr(ray_jobs, "_submit_and_poll", _failing_submit)

    with pytest.raises(EngineError, match="RuntimeError: boom") as excinfo:
        ray_submit.submit_ray(_cfg(), settings=_settings(), infra=_infra(), wait=True)
    # The driver diagnosis (message + log tail) is folded into the raised error, not just "FAILED",
    # so the *cause* survives even after the ml_job log stream ages out.
    assert "FAILED" in str(excinfo.value)
    assert "message: boom" in str(excinfo.value)
    assert calls["created"] == 1
    assert calls["deleted"] == 1  # deleted despite the raise
    # telemetry is stamped before the raise, so a failed run still records its sizing.
    assert calls["telemetry"] is not None


def test_submit_ray_reuse_skips_create_and_delete(_stubbed_lifecycle: dict[str, Any]) -> None:
    calls = _stubbed_lifecycle
    ray_submit.submit_ray(
        _cfg(compute={"use_gpu": True, "ray_cluster_name": "standing-cluster"}),
        settings=_settings(),
        infra=_infra(),
        wait=True,
    )
    assert calls["created"] == 0  # reuse never creates
    assert calls["deleted"] == 0  # reuse never deletes
    assert calls["submitted"] == 1
    assert calls["order"] == ["get", "submit"]
    assert calls["telemetry"]["reuse"] is True


def test_submit_ray_cluster_name_override_forces_reuse(_stubbed_lifecycle: dict[str, Any]) -> None:
    # A CLI --cluster-name reuses even when the config didn't name one.
    calls = _stubbed_lifecycle
    ray_submit.submit_ray(
        _cfg(), settings=_settings(), infra=_infra(), cluster_name="adhoc-cluster", wait=True
    )
    assert calls["created"] == 0
    assert calls["deleted"] == 0
    assert calls["telemetry"]["reuse"] is True


def test_submit_ray_carries_oncluster_contract_to_entrypoint(
    _stubbed_lifecycle: dict[str, Any],
) -> None:
    calls = _stubbed_lifecycle
    ray_submit.submit_ray(
        _cfg(),
        models=[_GPU],
        manage_header=False,
        settings=_settings(),
        infra=_infra(),
        wait=True,
    )
    assert "--models neuralprophet" in calls["entrypoint"]
    assert "--manage-header false" in calls["entrypoint"]
    # the runtime_env ships current src + requirements
    assert calls["runtime_env"]["working_dir"].endswith("/src")


def test_submit_ray_n_series_override_resizes_and_changes_run_id(
    _stubbed_lifecycle: dict[str, Any],
) -> None:
    # n_series is the scale knob: it changes the staged config (hence run_id) AND the fixed plan.
    calls = _stubbed_lifecycle
    base_run_id = make_run_id(
        _cfg(data={"source_table": "source_series_native", "horizon": 7, "series_limit": 8})
    )
    ray_submit.submit_ray(_cfg(), settings=_settings(), infra=_infra(), n_series=1000, wait=True)
    # the ephemeral cluster name embeds the (new-scale) run_id, distinct from the base scale's.
    assert not calls["create_name"].endswith(base_run_id)


def test_submit_ray_no_wait_skips_poll_telemetry_and_teardown_check(
    _stubbed_lifecycle: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # wait=False is valid on a standing (reuse) cluster: skips poll, telemetry, and teardown.
    calls = _stubbed_lifecycle

    def _immediate_submit(
        cluster_resource_name: str,
        entrypoint: str,
        runtime_env: dict,
        *,
        wait: bool,
        submission_id: str | None = None,
    ) -> tuple[str, str, str]:
        calls["order"].append("submit")
        calls["wait"] = wait
        return "job-nw", "PENDING", ""

    monkeypatch.setattr(ray_jobs, "_submit_and_poll", _immediate_submit)
    job_id, _resource_name, _region = ray_submit.submit_ray(
        _cfg(),
        settings=_settings(),
        infra=_infra(),
        cluster_name="standing-ray",
        wait=False,
    )
    assert job_id == "job-nw"
    assert calls["wait"] is False
    assert calls["telemetry"] is None  # no telemetry without wait
    assert calls["deleted"] == 0  # standing cluster is left alone


def test_submit_ray_no_wait_rejects_ephemeral_cluster(
    _stubbed_lifecycle: dict[str, Any],
) -> None:
    # P0-18: --no-wait on an ephemeral Vertex Ray cluster must fail fast instead of destroying
    # the cluster mid-job or leaking billing resources.
    from scale_forecasting.errors import ConfigError

    with pytest.raises(ConfigError, match="--no-wait"):
        ray_submit.submit_ray(_cfg(), settings=_settings(), infra=_infra(), wait=False)


# --- region fallback: resolution + the multi-region create loop --------------------------------
#
# Failure classification is no longer here: both cluster paths share `scale_forecasting.capacity`,
# and the live-observed Vertex messages that shaped it are regression-tested in test_capacity.py.


@pytest.mark.parametrize(
    ("resource_name", "expected"),
    [
        ("projects/307701787156/locations/us-central1/persistentResources/x", "us-central1"),
        ("projects/p/locations/us-east1/persistentResources/sf-ray", "us-east1"),
        ("not-a-resource-name", None),
    ],
)
def test_region_from_resource_name(resource_name: str, expected: str | None) -> None:
    # The regional endpoint for the error read is derived from the resource path, not assumed.
    assert ray_cluster._region_from_resource_name(resource_name) == expected


# --- dashboard warm-up classifier: retry the connection race, not real faults ------------------


@pytest.mark.parametrize(
    "message",
    [
        "524 Server Error: status code 524 for url: https://x.../api/version",
        "504 Gateway Timeout for url: https://.../api/version",
        "503 Server Error: Service Temporarily Unavailable",
        "Connection refused",
        "HTTPConnectionPool: Max retries exceeded",
        "Read timed out",
    ],
)
def test_is_dashboard_warmup_error_true_for_transient(message: str) -> None:
    # The dashboard isn't serving through the proxy yet — retrying the connection is right.
    assert ray_jobs._is_dashboard_warmup_error(Exception(message)) is True


@pytest.mark.parametrize(
    "message",
    [
        "401 Client Error: Unauthorized",
        "403 Client Error: Forbidden",
        "Ray cluster version 2.9 is incompatible with client 2.47",
    ],
)
def test_is_dashboard_warmup_error_false_for_real_faults(message: str) -> None:
    # Auth / version-mismatch won't fix themselves by waiting — must propagate, not spin.
    assert ray_jobs._is_dashboard_warmup_error(Exception(message)) is False


# --- submission-id clash classifier: name the one failure a re-run can fix ---------------------
#
# Ray answers a duplicate submission_id with a 400 the SDK re-raises as a bare RuntimeError, so the
# only thing to classify on is the message. Getting it wrong costs something in either direction:
# too narrow and the clash goes out as a nameless launcher failure, too wide and an unrelated
# failure is relabelled as a name clash, sending the operator to look for a job nobody created.


@pytest.mark.parametrize(
    "message",
    [
        "Job with submission_id sf-rid-statistical-a2 already exists",
        "RuntimeError: Job with submission id sf-rid-ml-a1 already exists.",
        "job id 'sf-rid-dl-a3' exists on this cluster",
    ],
)
def test_a_duplicate_submission_id_is_recognised(message: str) -> None:
    assert ray_jobs._is_submission_id_taken_error(Exception(message)) is True


@pytest.mark.parametrize(
    "message",
    [
        "401 Client Error: Unauthorized",
        "runtime_env setup failed: no such file",
        # Both halves have to be present. An id with no "exists" is not a clash...
        "submission_id sf-rid-statistical-a2 was rejected",
        # ...and an "exists" about something that is not the job id is not one either.
        "the working directory already exists",
    ],
)
def test_anything_else_stays_the_failure_it_was(message: str) -> None:
    assert ray_jobs._is_submission_id_taken_error(Exception(message)) is False


def test_connect_job_client_uses_resource_name_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # We address the cluster by its resource name; the [ray] resolver discovers and authenticates
    # the dashboard itself. (Dashboard reachability is an execution-context property, not something
    # the addressing form controls.)
    resource_name = "projects/proj-x/locations/us-central1/persistentResources/sf-ray-abc"
    seen: list[str] = []

    class _FakeJobClient:
        def __init__(self, address: str) -> None:
            seen.append(address)

    monkeypatch.setattr("ray.job_submission.JobSubmissionClient", _FakeJobClient, raising=False)
    client = ray_jobs._connect_job_client(resource_name)
    assert isinstance(client, _FakeJobClient)
    assert seen == [f"vertex_ray://{resource_name}"]


def test_connect_job_client_reraises_non_transient_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A real fault (auth) must propagate at once — not spin the warm-up retry loop.
    resource_name = "projects/proj-x/locations/us-central1/persistentResources/sf-ray-abc"
    seen: list[str] = []

    class _FakeJobClient:
        def __init__(self, address: str) -> None:
            seen.append(address)
            raise Exception("403 Client Error: Forbidden")

    monkeypatch.setattr("ray.job_submission.JobSubmissionClient", _FakeJobClient, raising=False)
    with pytest.raises(Exception, match="403"):
        ray_jobs._connect_job_client(resource_name)
    assert seen == [f"vertex_ray://{resource_name}"]


# --- poll-loop auth expiry: refresh the client on a 401, don't abort a long run ----------------


@pytest.mark.parametrize(
    "message",
    [
        "401 Client Error: Unauthorized",
        "Request failed with status code 401: <html>...Unauthorized...</html>",
        "Unauthorized",
    ],
)
def test_is_auth_expiry_error_true_for_401(message: str) -> None:
    # A 401 during the poll loop = the client's OAuth token expired — refresh & retry, not fail.
    assert ray_jobs._is_auth_expiry_error(Exception(message)) is True


@pytest.mark.parametrize(
    "message",
    [
        "403 Client Error: Forbidden",
        "500 Internal Server Error",
        "Ray job failed",
    ],
)
def test_is_auth_expiry_error_false_for_non_401(message: str) -> None:
    # Anything that isn't a 401 is not a recoverable token expiry — must propagate.
    assert ray_jobs._is_auth_expiry_error(Exception(message)) is False


# --- job-absence classifier: the one dashboard error that is a fact, not a fault ---------------


def test_is_job_absent_error_true_for_the_sdk_404_the_dashboard_actually_raises() -> None:
    # The verbatim shape: `_raise_error` renders the server's 404 body into the RuntimeError text.
    exc = RuntimeError(
        "Request failed with status code 404: Job raysubmit_4LamXRuQpYdSMg7J does not exist."
    )
    assert ray_jobs._is_job_absent_error(exc) is True


@pytest.mark.parametrize(
    "message",
    [
        # A bare 404 is a statement about the *route*, not about the job — a misrouted proxy, a
        # dashboard endpoint that moved. Absence needs the server to say the job is absent.
        "Request failed with status code 404: <html>404 Not Found</html>.",
        "404 Client Error: Not Found for url: https://.../api/jobs/raysubmit_x",
        # The same API says "does not exist" about a runtime-env package at *submit* time, which is
        # a broken submission, not a missing job.
        "Request failed with status code 404: Package gcs://x.zip does not exist.",
        # And the transport faults `_is_recoverable_poll_error` forgives must stay forgiven.
        "504 Gateway Timeout for url: https://.../api/jobs/raysubmit_x",
        "401 Client Error: Unauthorized",
        "Ray job failed",
    ],
)
def test_is_job_absent_error_false_for_everything_it_must_not_claim(message: str) -> None:
    """The asymmetry this classifier is built around, pinned as tests.

    A false negative costs nothing — the caller degrades to the UNKNOWN it would have returned
    anyway. A false positive lets a repair verb write FAILED over a job that is alive. So every
    shape that merely *resembles* absence has to be refused, and both markers are required.
    """
    assert ray_jobs._is_job_absent_error(Exception(message)) is False


def test_a_job_absence_404_is_not_also_a_recoverable_poll_error() -> None:
    # The two classifications must not overlap: the poll loop retries what it can recover from, and
    # retrying a job that is genuinely gone would spend the whole budget to learn nothing.
    exc = RuntimeError("Request failed with status code 404: Job raysubmit_x does not exist.")
    assert ray_jobs._is_recoverable_poll_error(exc) is False


def test_submit_and_poll_refreshes_client_on_401(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 401 mid-poll rebuilds the Jobs client (fresh token) and polls to a terminal state.

    Simulates a run outliving the ~60-min OAuth TTL: the first client returns RUNNING then raises a
    401; the poll must reconnect (a *second* client) and finish on SUCCEEDED — not abort the run.
    """
    resource_name = "projects/proj-x/locations/us-central1/persistentResources/sf-ray-abc"
    connects: list[int] = []

    class _FakeClient:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.calls = 0

        def submit_job(self, *, entrypoint: str, runtime_env: dict) -> str:
            return "job-1"

        def get_job_status(self, job_id: str) -> str:
            self.calls += 1
            # First client: RUNNING once, then the token expires → 401 on the next poll.
            if self.idx == 0:
                if self.calls == 1:
                    return "RUNNING"
                raise RuntimeError("Request failed with status code 401: Unauthorized")
            # Second client (post-refresh) reports the job finished.
            return "SUCCEEDED"

    def _fake_connect(_name: str) -> _FakeClient:
        idx = len(connects)
        connects.append(idx)
        return _FakeClient(idx)

    monkeypatch.setattr(ray_jobs, "_connect_job_client", _fake_connect)
    monkeypatch.setattr(ray_jobs.time, "sleep", lambda _s: None)

    job_id, status, detail = ray_jobs._submit_and_poll(
        resource_name, "python -m x", {"working_dir": "/src"}, wait=True
    )
    assert (job_id, status) == ("job-1", "SUCCEEDED")
    assert detail == ""  # no failure detail on a SUCCEEDED run
    assert len(connects) == 2  # connected once to submit/poll, reconnected once after the 401


# --- poll-loop transport blips: a dropped request is not a failed job -------------------------

# The verbatim error that ended `ray-100k-3fbc82fe3b6d` on 2026-09-10 at minute 79 of a 100,000-
# series run. Kept whole rather than paraphrased: the classifier reads the *string*, so a
# paraphrase would test a message the proxy never actually sends.
_LIVE_SSL_BLIP = (
    "HTTPSConnectionPool(host='a0312de907097985-dot-us-central1.aiplatform-training."
    "googleusercontent.com', port=443): Max retries exceeded with url: "
    "/api/jobs/sf-ray-100k-3fbc82fe3b6d-statistical-a1 (Caused by SSLError(SSLError(5, "
    "'[SSL: UNEXPECTED_EOF_WHILE_READING] unexpected eof while reading (_ssl.c:2590)')))"
)


@pytest.mark.parametrize(
    "message",
    [
        _LIVE_SSL_BLIP,
        "401 Client Error: Unauthorized",
        "504 Gateway Timeout for url: https://.../api/jobs/x",
        "Connection aborted",
        "Read timed out",
    ],
)
def test_is_recoverable_poll_error_true_for_channel_faults(message: str) -> None:
    # Every one of these describes the link to the dashboard, not the job running on the cluster.
    assert ray_jobs._is_recoverable_poll_error(Exception(message)) is True


@pytest.mark.parametrize(
    "message",
    [
        "403 Client Error: Forbidden",
        "Ray cluster version 2.9 is incompatible with client 2.47",
        "Job entrypoint command failed with exit code 1",
    ],
)
def test_is_recoverable_poll_error_false_for_real_faults(message: str) -> None:
    # A poll loop that forgives everything never terminates — these must still propagate.
    assert ray_jobs._is_recoverable_poll_error(Exception(message)) is False


def test_status_with_recovery_returns_without_reconnecting_when_the_poll_works() -> None:
    reconnects: list[int] = []
    status = ray_jobs._status_with_recovery(lambda: "RUNNING", lambda: reconnects.append(1))
    assert status == "RUNNING"
    # The happy path is every poll but a handful in a run's life; it must stay free.
    assert reconnects == []


def test_status_with_recovery_survives_a_blip(monkeypatch: pytest.MonkeyPatch) -> None:
    """One dropped request, then the channel is back — the run keeps going.

    This is the whole point of the fix. Before it, the exception below reached `_submit_and_poll`'s
    caller, which marked the run FAILED and tore down the fleet.
    """
    monkeypatch.setattr(ray_jobs.time, "sleep", lambda _s: None)
    reconnects: list[int] = []
    calls: list[int] = []

    def _poll() -> str:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError(_LIVE_SSL_BLIP)
        return "SUCCEEDED"

    assert ray_jobs._status_with_recovery(_poll, lambda: reconnects.append(1)) == "SUCCEEDED"
    assert len(reconnects) == 1


def test_status_with_recovery_gives_up_after_consecutive_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patience is bounded: a channel that never comes back still ends the run, and says why."""
    monkeypatch.setattr(ray_jobs.time, "sleep", lambda _s: None)
    reconnects: list[int] = []

    def _poll() -> str:
        raise RuntimeError(_LIVE_SSL_BLIP)

    with pytest.raises(RuntimeError, match="UNEXPECTED_EOF_WHILE_READING"):
        ray_jobs._status_with_recovery(_poll, lambda: reconnects.append(1), attempts=3)
    # Three attempts means two recoveries between them — the last failure raises rather than
    # spending a reconnect nobody will use.
    assert len(reconnects) == 2


def test_status_with_recovery_reraises_a_real_fault_immediately() -> None:
    reconnects: list[int] = []

    def _poll() -> str:
        raise RuntimeError("Ray cluster version 2.9 is incompatible with client 2.47")

    with pytest.raises(RuntimeError, match="incompatible"):
        ray_jobs._status_with_recovery(_poll, lambda: reconnects.append(1))
    assert reconnects == []


def test_status_with_recovery_budget_is_per_call_not_cumulative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run that hiccups once an hour must never accumulate toward the give-up threshold.

    The budget counts *consecutive* failures, which falls out of it being scoped to one call. Here
    two separate polls each fail once and each recover; had the budget been shared across the run,
    a long enough run would eventually exhaust it on blips that were minutes apart.
    """
    monkeypatch.setattr(ray_jobs.time, "sleep", lambda _s: None)
    reconnects: list[int] = []

    def _flaky_once() -> Callable[[], str]:
        calls: list[int] = []

        def _poll() -> str:
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError(_LIVE_SSL_BLIP)
            return "RUNNING"

        return _poll

    for _ in range(2):
        assert (
            ray_jobs._status_with_recovery(_flaky_once(), lambda: reconnects.append(1), attempts=2)
            == "RUNNING"
        )
    assert len(reconnects) == 2


# --- arming the recovery on purpose (SF_RAY_POLL_FAULT) ----------------------------------------

# Everything below tests the *knob*, not the recovery — the recovery is already covered above. What
# the knob has to get right is narrow and easy to get wrong silently: an ordinary run must be
# untouched, an armed run must raise something the poll actually forgives, and the arm must run out.


def test_nothing_is_armed_when_the_switch_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    # The whole-suite property: every run that does not ask for a fault gets exactly today's poll.
    monkeypatch.delenv(ray_jobs.POLL_FAULT_ENV, raising=False)
    assert ray_jobs.armed_poll_faults() == ()
    polls: list[int] = []
    armed = ray_jobs._arm_poll_faults(lambda: (polls.append(1), "RUNNING")[1], "job-1")
    assert [armed() for _ in range(3)] == ["RUNNING"] * 3
    assert len(polls) == 3  # not one call was intercepted


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("transport", ("transport",)),
        ("auth", ("auth",)),
        ("transport,auth", ("transport", "auth")),
        (" AUTH , Transport ", ("auth", "transport")),  # case and whitespace are an operator typing
        ("1", ("transport",)),  # anything truthy that is not "auth" arms the transport fault...
        ("trnasport", ("transport",)),  # ...including a typo, which must never arm *nothing*
        ("", ()),
        ("   ", ()),
    ],
)
def test_what_the_switch_arms(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: tuple[str, ...]
) -> None:
    monkeypatch.setenv(ray_jobs.POLL_FAULT_ENV, raw)
    assert ray_jobs.armed_poll_faults() == expected


def test_every_armed_fault_is_one_the_poll_forgives() -> None:
    """The load-bearing test. An injected message the classifier misses would kill the live run.

    The knob's entire promise is that it can be carried on a run that is happening anyway: the
    fault arrives, the recovery absorbs it, the run completes. That promise is two independent
    strings agreeing — the message here and the marker list in `_is_dashboard_warmup_error` /
    `_is_auth_expiry_error` — and nothing but this test holds them together. Tighten a marker and
    the arm silently becomes a run-killer.
    """
    for shape, message in ray_jobs._POLL_FAULT_MESSAGES.items():
        assert ray_jobs._is_recoverable_poll_error(RuntimeError(message)) is True, shape
    # And each one has to arrive at the door it was written for, not just at *a* door.
    assert ray_jobs._is_auth_expiry_error(RuntimeError(ray_jobs._POLL_FAULT_MESSAGES["auth"]))
    assert ray_jobs._is_dashboard_warmup_error(
        RuntimeError(ray_jobs._POLL_FAULT_MESSAGES["transport"])
    )


def test_an_armed_fault_fires_once_and_then_gets_out_of_the_way() -> None:
    polls: list[int] = []
    armed = ray_jobs._arm_poll_faults(
        lambda: (polls.append(1), "RUNNING")[1], "job-1", shapes=["transport"]
    )
    with pytest.raises(RuntimeError, match="503"):
        armed()
    assert polls == []  # the injected poll never reached the dashboard
    # A fault that re-armed itself would leave the job polling forever and never reach terminal.
    assert [armed() for _ in range(3)] == ["RUNNING"] * 3


def test_two_armed_faults_fire_in_order_on_consecutive_polls() -> None:
    armed = ray_jobs._arm_poll_faults(lambda: "RUNNING", "job-1", shapes=["transport", "auth"])
    with pytest.raises(RuntimeError, match="503"):
        armed()
    with pytest.raises(RuntimeError, match="401"):
        armed()
    assert armed() == "RUNNING"


def test_both_halves_of_the_evidence_survive_the_same_log_level(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`smoke_testing.md` promises two log lines and calls one-without-the-other a finding.

    The first armed live run (2026-09-22) produced exactly that: four injection lines and no
    answering retries, because the injection logged at WARNING and the retry at INFO while the
    harness logs at WARNING. The recovery had worked — the run reached COMPLETED — but the runbook's
    own invocation could not show it. Asserting both lines at *one* level is what keeps the promise
    and the code in step; splitting them again fails here rather than during a live wave.
    """
    caplog.set_level(logging.WARNING, logger="scale_forecasting.ray_jobs")
    armed = ray_jobs._arm_poll_faults(lambda: "SUCCEEDED", "job-1", shapes=["transport"])
    assert ray_jobs._status_with_recovery(armed, lambda: None, backoff_s=0) == "SUCCEEDED"

    text = caplog.text
    assert "SF_RAY_POLL_FAULT is armed: injecting a transport fault" in text
    assert "Ray job poll failed on attempt 1/4" in text
    assert "reconnecting and retrying" in text


def test_the_arm_is_per_job_so_a_two_family_run_proves_the_recovery_twice() -> None:
    # Module state would have made "once" mean once per process, and the second Ray job of a run
    # would sail through unarmed — half the evidence, silently.
    first = ray_jobs._arm_poll_faults(lambda: "RUNNING", "job-statistical", shapes=["transport"])
    second = ray_jobs._arm_poll_faults(lambda: "RUNNING", "job-deep-learning", shapes=["transport"])
    for armed in (first, second):
        with pytest.raises(RuntimeError, match="503"):
            armed()


def test_an_armed_run_still_polls_to_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """The knob riding a real recovery: fault, forgive, reconnect, finish. Nothing is lost."""
    monkeypatch.setattr(ray_jobs.time, "sleep", lambda _s: None)
    reconnects: list[int] = []
    armed = ray_jobs._arm_poll_faults(lambda: "SUCCEEDED", "job-1", shapes=["transport", "auth"])
    assert ray_jobs._status_with_recovery(armed, lambda: reconnects.append(1)) == "SUCCEEDED"
    # Two injected faults, two reconnects, one real poll — and a status the caller can act on.
    assert len(reconnects) == 2


def test_arming_more_faults_than_the_budget_forgives_still_ends_the_run() -> None:
    """An operator can over-arm, and the answer is the ordinary give-up, not a hang.

    Worth pinning because the failure it would otherwise cause is expensive: the poll giving up
    tears the fleet down. Four attempts forgive three faults, so four arms is one too many — and
    the run ends with the injected message in the log, which at least says what killed it.
    """
    armed = ray_jobs._arm_poll_faults(lambda: "SUCCEEDED", "job-1", shapes=["transport"] * 4)
    with pytest.raises(RuntimeError, match="SF_RAY_POLL_FAULT"):
        ray_jobs._status_with_recovery(armed, lambda: None, attempts=4, backoff_s=0)


def test_submit_and_poll_survives_a_transport_blip(monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end through `_submit_and_poll`: the live 2026-09-10 failure now polls to SUCCEEDED.

    Mirrors `test_submit_and_poll_refreshes_client_on_401` in shape, because the remedy is the
    same — rebuild the client and carry on — and only the triggering error differs.
    """
    resource_name = "projects/proj-x/locations/us-central1/persistentResources/sf-ray-abc"
    connects: list[int] = []

    class _FakeClient:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.calls = 0

        def submit_job(self, *, entrypoint: str, runtime_env: dict) -> str:
            return "job-1"

        def get_job_status(self, job_id: str) -> str:
            self.calls += 1
            # First client: one good poll, then the TLS session dies mid-read.
            if self.idx == 0:
                if self.calls == 1:
                    return "RUNNING"
                raise RuntimeError(_LIVE_SSL_BLIP)
            return "SUCCEEDED"

    def _fake_connect(_name: str) -> _FakeClient:
        idx = len(connects)
        connects.append(idx)
        return _FakeClient(idx)

    monkeypatch.setattr(ray_jobs, "_connect_job_client", _fake_connect)
    monkeypatch.setattr(ray_jobs.time, "sleep", lambda _s: None)

    job_id, status, detail = ray_jobs._submit_and_poll(
        resource_name, "python -m x", {"working_dir": "/src"}, wait=True
    )
    assert (job_id, status) == ("job-1", "SUCCEEDED")
    assert detail == ""
    assert len(connects) == 2  # connected once to submit/poll, reconnected once after the blip


def test_submit_and_poll_captures_driver_detail_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A FAILED terminal state pulls the driver's error message + log tail at the moment of failure.

    The Jobs client holds both facts (``get_job_info().message`` + ``get_job_logs()``); capturing
    them here means the cause survives even after the ``ml_job`` log stream ages out of Cloud
    Logging's freshness window — no post-hoc archaeology.
    """
    resource_name = "projects/proj-x/locations/us-central1/persistentResources/sf-ray-abc"

    class _Info:
        message = "Job entrypoint command failed with exit code 1"

    class _FakeClient:
        def submit_job(self, *, entrypoint: str, runtime_env: dict) -> str:
            return "job-1"

        def get_job_status(self, job_id: str) -> str:
            return "FAILED"

        def get_job_info(self, job_id: str) -> _Info:
            return _Info()

        def get_job_logs(self, job_id: str) -> str:
            return "line1\nline2\nTraceback (most recent call last):\nValueError: bad series"

    monkeypatch.setattr(ray_jobs, "_connect_job_client", lambda _n: _FakeClient())
    monkeypatch.setattr(ray_jobs.time, "sleep", lambda _s: None)

    job_id, status, detail = ray_jobs._submit_and_poll(
        resource_name, "python -m x", {"working_dir": "/src"}, wait=True
    )
    assert (job_id, status) == ("job-1", "FAILED")
    assert "Job entrypoint command failed" in detail
    assert "ValueError: bad series" in detail


def test_fetch_job_failure_detail_is_defensive(monkeypatch: pytest.MonkeyPatch) -> None:
    # Diagnosis is best-effort: if the info/logs calls themselves raise, the helper must swallow
    # and return what it could gather — never mask the job failure with a diagnosis crash.
    class _BrokenClient:
        def get_job_info(self, job_id: str) -> Any:
            raise RuntimeError("info endpoint down")

        def get_job_logs(self, job_id: str) -> str:
            raise RuntimeError("logs endpoint down")

    detail = ray_jobs._fetch_job_failure_detail(_BrokenClient(), "job-1")
    assert detail == ""  # both sources failed → empty, no exception escapes


def test_submit_and_poll_reraises_non_401_poll_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # A non-401 poll error is a real fault — it must propagate, not trigger a client refresh.
    resource_name = "projects/proj-x/locations/us-central1/persistentResources/sf-ray-abc"
    connects: list[int] = []

    class _FakeClient:
        def submit_job(self, *, entrypoint: str, runtime_env: dict) -> str:
            return "job-1"

        def get_job_status(self, job_id: str) -> str:
            raise RuntimeError("500 Internal Server Error")

    def _fake_connect(_name: str) -> _FakeClient:
        connects.append(len(connects))
        return _FakeClient()

    monkeypatch.setattr(ray_jobs, "_connect_job_client", _fake_connect)
    monkeypatch.setattr(ray_jobs.time, "sleep", lambda _s: None)

    with pytest.raises(RuntimeError, match="500"):
        ray_jobs._submit_and_poll(resource_name, "python -m x", {"working_dir": "/src"}, wait=True)
    assert len(connects) == 1  # no refresh on a non-401


def test_client_needs_refresh_false_when_fresh() -> None:
    # Still comfortably inside the token TTL → keep the existing client, no rebuild.
    born = 100.0
    assert (
        ray_jobs._client_needs_refresh(born, born + ray_jobs._CLIENT_MAX_AGE_SECONDS - 1.0) is False
    )


def test_client_needs_refresh_true_at_and_past_ttl() -> None:
    # At the age threshold (and beyond) the cached OAuth token may be near expiry → rebuild.
    born = 100.0
    assert ray_jobs._client_needs_refresh(born, born + ray_jobs._CLIENT_MAX_AGE_SECONDS) is True
    assert (
        ray_jobs._client_needs_refresh(born, born + ray_jobs._CLIENT_MAX_AGE_SECONDS + 500.0)
        is True
    )


def test_submit_and_poll_proactively_refreshes_before_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Jobs client is rebuilt once it ages past the token TTL — no 401 required.

    A long run whose client crosses ``_CLIENT_MAX_AGE_SECONDS`` gets a fresh client *proactively*,
    so the next poll is already authenticated and the reactive 401 path is never exercised. Here no
    client ever raises a 401; the second connect must be driven purely by the age check.
    """
    resource_name = "projects/proj-x/locations/us-central1/persistentResources/sf-ray-abc"
    connects: list[int] = []

    class _FakeClient:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def submit_job(self, *, entrypoint: str, runtime_env: dict) -> str:
            return "job-1"

        def get_job_status(self, job_id: str) -> str:
            # No 401 anywhere — the first client is still RUNNING, the rebuilt one is done.
            return "RUNNING" if self.idx == 0 else "SUCCEEDED"

    def _fake_connect(_name: str) -> _FakeClient:
        idx = len(connects)
        connects.append(idx)
        return _FakeClient(idx)

    # Clock: born at 0, fresh on the first poll, aged past the TTL on the second (then steady).
    aged = ray_jobs._CLIENT_MAX_AGE_SECONDS + 1.0
    ticks = [0.0, 0.0, aged, aged]

    def _clock() -> float:
        return ticks.pop(0) if len(ticks) > 1 else ticks[0]

    monkeypatch.setattr(ray_jobs, "_connect_job_client", _fake_connect)
    monkeypatch.setattr(ray_jobs.time, "sleep", lambda _s: None)
    monkeypatch.setattr(ray_jobs.time, "monotonic", _clock)

    job_id, status, detail = ray_jobs._submit_and_poll(
        resource_name, "python -m x", {"working_dir": "/src"}, wait=True
    )
    assert (job_id, status) == ("job-1", "SUCCEEDED")
    assert detail == ""
    assert len(connects) == 2  # rebuilt once purely due to age — no 401 was ever raised


def test_resolve_regions_defaults_to_settings_region() -> None:
    # No ray_regions configured → just the data-plane region.
    assert ray_cluster._resolve_regions(_cfg(), _settings()) == ["us-central1"]


def test_resolve_regions_appends_home_region_last() -> None:
    # A configured list that omits home still ends up trying home as the final fallback.
    cfg = _cfg(compute={"use_gpu": True, "ray_regions": ["us-east1", "us-west1"]})
    assert ray_cluster._resolve_regions(cfg, _settings()) == ["us-east1", "us-west1", "us-central1"]


def test_resolve_regions_keeps_order_when_home_already_listed() -> None:
    cfg = _cfg(compute={"use_gpu": True, "ray_regions": ["us-central1", "us-east1"]})
    assert ray_cluster._resolve_regions(cfg, _settings()) == ["us-central1", "us-east1"]


def test_submit_ray_falls_back_to_next_region_on_capacity_stockout(
    _stubbed_lifecycle: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # region 1 stocks out (capacity error) → its partial resource is torn down and region 2 is
    # tried, which succeeds. The winning region's cluster is torn down after the job.
    calls = _stubbed_lifecycle

    def _stockout_then_ok(plan: Any, infra: Any, name: str, labels: dict[str, str]) -> str:
        calls["created"] += 1
        calls["order"].append("create")
        if calls["created"] == 1:
            raise RuntimeError("Resources are insufficient in region: us-east1.")
        calls["create_name"] = name
        return f"projects/proj-x/locations/us-west1/persistentResources/{name}"

    monkeypatch.setattr(ray_cluster, "_create_cluster", _stockout_then_ok)
    cfg = _cfg(compute={"use_gpu": True, "ray_regions": ["us-east1", "us-west1"]})
    job_id, _resource_name, region = ray_submit.submit_ray(
        cfg, settings=_settings(), infra=_infra(), wait=True
    )

    assert job_id == "job-xyz"
    assert region == "us-west1"  # the region the create actually landed in after the hop
    assert calls["created"] == 2  # first region failed, second succeeded
    assert calls["init_regions"][:2] == ["us-east1", "us-west1"]  # tried in order
    # teardown count = 1 stocked-out region + 1 successful region after the job.
    assert calls["deleted"] == 2
    # the stocked-out region's resource path was among the deletes.
    assert any("us-east1" in name for name in calls["delete_names"])


def test_an_ambient_publisher_reaches_the_walk_several_frames_below_it(
    _stubbed_lifecycle: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The end-to-end proof that the AWAITING_CAPACITY plumbing actually connects.

    `job_launch` installs a publisher at the top of one family's launch; the walk that would use it
    runs three frames down, inside `submit_ray` → `_create_cluster_across_regions`. Nothing in
    between passes it, so if the contextvar hand-off is wrong this is silently dead telemetry — a
    row that stays RUNNING through a twenty-minute stockout, which is the exact failure the state
    was added to end. Asserting on the ledger the publisher receives, not merely that it was called.
    """
    calls = _stubbed_lifecycle

    def _stockout_then_ok(plan: Any, infra: Any, name: str, labels: dict[str, str]) -> str:
        calls["created"] += 1
        calls["order"].append("create")
        if calls["created"] == 1:
            raise RuntimeError("Resources are insufficient in region: us-east1.")
        return f"projects/proj-x/locations/us-west1/persistentResources/{name}"

    monkeypatch.setattr(ray_cluster, "_create_cluster", _stockout_then_ok)
    published: list[dict[str, Any]] = []
    cfg = _cfg(compute={"use_gpu": True, "ray_regions": ["us-east1", "us-west1"]})
    with capacity.publishing_to(lambda led: published.append(led.to_json())):
        ray_submit.submit_ray(cfg, settings=_settings(), infra=_infra(), wait=True)

    assert published, "the walk never reached the ambient publisher"
    attempts = published[-1]["attempts"]
    assert [a["candidate"] for a in attempts] == ["us-east1"]
    assert attempts[0]["verdict"] == capacity.TRANSIENT_CAPACITY
    # The cloud's own words survive the hop — the thing three classifier defects were fixed by.
    assert "insufficient in region: us-east1" in attempts[0]["message"]


def test_an_explicit_on_state_still_wins_over_the_ambient_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ambient publisher is a *default*, not an override — a direct caller keeps control."""
    tried: list[str] = []

    def _fake_attempt(plan: Any, infra: Any, name: str, settings: Any, region: str) -> Any:
        tried.append(region)
        if len(tried) == 1:
            raise RuntimeError("Resources are insufficient in region: us-east1.")
        return (f"projects/p/locations/{region}/persistentResources/{name}", region)

    monkeypatch.setattr(ray_cluster, "_attempt_cluster_in_region", _fake_attempt)
    monkeypatch.setattr(ray_cluster, "_describe_region_failure", lambda n, s, r, exc: str(exc))

    explicit: list[Any] = []
    ambient: list[Any] = []
    with capacity.publishing_to(ambient.append):
        _resource, region = ray_cluster._create_cluster_across_regions(
            None,
            None,
            "sf-ray-x",
            _settings(),
            ["us-east1", "us-west1"],
            policy=capacity.CapacityPolicy(backoff_seconds=0.0),
            on_state=explicit.append,
        )
    assert region == "us-west1"
    assert len(explicit) == 1  # the caller's own callback saw the stockout...
    assert ambient == []  # ...and the ambient one was never consulted


def test_submit_ray_falls_back_when_capacity_reason_only_on_resource_error(
    _stubbed_lifecycle: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real Vertex behavior: create raises a GENERIC "returned an error" while the capacity
    # reason lives only on the resource's error.message. The classifier must read the resource
    # error (not just the exception string) and still hop — this is the bug the live smoke caught.
    calls = _stubbed_lifecycle
    calls["cluster_error"] = (
        "Resources are insufficient in region: us-east1. Try a different region."
    )

    def _generic_then_ok(plan: Any, infra: Any, name: str, labels: dict[str, str]) -> str:
        calls["created"] += 1
        calls["order"].append("create")
        if calls["created"] == 1:
            raise RuntimeError("[Ray on Vertex AI]: Cluster ... returned an error.")
        # region 2 succeeds → clear the resource-error so it isn't misread on a later call.
        calls["cluster_error"] = ""
        return f"projects/proj-x/locations/us-west1/persistentResources/{name}"

    monkeypatch.setattr(ray_cluster, "_create_cluster", _generic_then_ok)
    cfg = _cfg(compute={"use_gpu": True, "ray_regions": ["us-east1", "us-west1"]})
    job_id, _resource_name, _region = ray_submit.submit_ray(
        cfg, settings=_settings(), infra=_infra(), wait=True
    )

    assert job_id == "job-xyz"
    assert calls["created"] == 2  # hopped despite the generic exception text
    assert calls["init_regions"][:2] == ["us-east1", "us-west1"]


def test_submit_ray_fails_fast_on_a_region_invariant_error_without_trying_more_regions(
    _stubbed_lifecycle: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A cause that travels with the request (here, the machine type) must NOT hop — another region
    # asks for the same machine type and gets the same answer. Fail on the first attempt.
    calls = _stubbed_lifecycle

    def _bad_config(plan: Any, infra: Any, name: str, labels: dict[str, str]) -> str:
        calls["created"] += 1
        raise RuntimeError("machine type's memory is too small")

    monkeypatch.setattr(ray_cluster, "_create_cluster", _bad_config)
    cfg = _cfg(compute={"use_gpu": True, "ray_regions": ["us-east1", "us-west1"]})
    with pytest.raises(RuntimeError, match="memory is too small"):
        ray_submit.submit_ray(cfg, settings=_settings(), infra=_infra(), wait=True)
    assert calls["created"] == 1  # did not try the second region


def test_a_stockout_that_mentions_the_machine_type_still_hops(
    _stubbed_lifecycle: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Capacity wins the tie: this names a machine type but is plainly about the *place*."""
    calls = _stubbed_lifecycle

    def _stockout_then_ok(plan: Any, infra: Any, name: str, labels: dict[str, str]) -> str:
        calls["created"] += 1
        if calls["created"] == 1:
            raise RuntimeError(
                "machine type g2-standard-8: resources are insufficient in region us-east1"
            )
        calls["cluster_error"] = ""
        return f"projects/proj-x/locations/us-west1/persistentResources/{name}"

    monkeypatch.setattr(ray_cluster, "_create_cluster", _stockout_then_ok)
    cfg = _cfg(compute={"use_gpu": True, "ray_regions": ["us-east1", "us-west1"]})
    job_id, _resource_name, _region = ray_submit.submit_ray(
        cfg, settings=_settings(), infra=_infra(), wait=True
    )
    assert job_id == "job-xyz"
    assert calls["created"] == 2


def test_submit_ray_raises_when_all_regions_stock_out(
    _stubbed_lifecycle: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """One pass over every region, then `CapacityExhausted` — still an `EngineError` to callers.

    ``capacity.enabled: false`` is not incidental here: it is the escape hatch resolving to exactly
    one pass, which is also what this test wants (the back-off schedule and the multi-pass budgets
    are proven against an injected clock in `test_capacity.py`, not against a real one here).
    """
    calls = _stubbed_lifecycle

    def _always_stockout(plan: Any, infra: Any, name: str, labels: dict[str, str]) -> str:
        calls["created"] += 1
        raise RuntimeError("Resources are insufficient in region: x. try a different region")

    monkeypatch.setattr(ray_cluster, "_create_cluster", _always_stockout)
    cfg = _cfg(
        compute={
            "use_gpu": True,
            "ray_regions": ["us-east1", "us-west1"],
            "capacity": {"enabled": False},
        }
    )
    with pytest.raises(EngineError, match="no capacity after 3 attempt"):
        ray_submit.submit_ray(cfg, settings=_settings(), infra=_infra(), wait=True)
    assert calls["created"] == 3  # us-east1, us-west1, then home us-central1


# --- verified teardown + clearing a leftover: the SDK's success line is not evidence -----------


def test_await_absent_returns_once_the_resource_is_gone() -> None:
    """The wait ends on NOT_FOUND, and it polls until it gets there rather than asking once."""
    seen = iter(["RUNNING", "STOPPING", ray_cluster._ABSENT])
    slept: list[float] = []
    ticks = iter(range(100))
    final = ray_cluster._await_absent(
        lambda: next(seen),
        timeout_s=100.0,
        poll_s=5.0,
        sleep=slept.append,
        clock=lambda: float(next(ticks)),
    )
    assert final == ray_cluster._ABSENT
    assert slept == [5.0, 5.0]


def test_await_absent_gives_up_at_the_deadline_and_names_the_last_state() -> None:
    """A resource that never goes away must not be reported as gone — the caller needs the state."""
    ticks = iter([0.0, 0.0, 30.0])
    final = ray_cluster._await_absent(
        lambda: "RUNNING",
        timeout_s=10.0,
        poll_s=5.0,
        sleep=lambda _s: None,
        clock=lambda: next(ticks),
    )
    assert final == "RUNNING"


def test_await_absent_stops_at_once_when_the_state_cannot_be_read() -> None:
    """Re-asking a question we cannot ask just burns the timeout; answer 'unverifiable' now."""
    slept: list[float] = []
    final = ray_cluster._await_absent(
        lambda: ray_cluster._UNREADABLE,
        timeout_s=300.0,
        poll_s=10.0,
        sleep=slept.append,
        clock=lambda: 0.0,
    )
    assert final == ray_cluster._UNREADABLE
    assert slept == []


def test_clear_stale_resource_deletes_a_leftover_in_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """ERROR wreckage on the run-derived name blocks the next create, so it is cleared."""
    deleted: list[str] = []
    monkeypatch.setattr(ray_cluster, "_resource_state", lambda name: "ERROR")
    monkeypatch.setattr(ray_cluster, "_delete_cluster", lambda name: deleted.append(name) or True)
    ray_cluster._clear_stale_resource("projects/p/locations/us-central1/persistentResources/c")
    assert deleted == ["projects/p/locations/us-central1/persistentResources/c"]


@pytest.mark.parametrize("state", ["RUNNING", "PROVISIONING"])
def test_clear_stale_resource_leaves_a_live_cluster_alone(
    state: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A same-named *live* cluster may be a concurrent run of this config. Colliding beats
    deleting someone else's cluster out from under them."""
    deleted: list[str] = []
    monkeypatch.setattr(ray_cluster, "_resource_state", lambda name: state)
    monkeypatch.setattr(ray_cluster, "_delete_cluster", lambda name: deleted.append(name) or True)
    ray_cluster._clear_stale_resource("projects/p/locations/us-central1/persistentResources/c")
    assert deleted == []


def test_clear_stale_resource_is_a_no_op_when_nothing_is_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deleted: list[str] = []
    monkeypatch.setattr(ray_cluster, "_resource_state", lambda name: ray_cluster._ABSENT)
    monkeypatch.setattr(ray_cluster, "_delete_cluster", lambda name: deleted.append(name) or True)
    ray_cluster._clear_stale_resource("projects/p/locations/us-central1/persistentResources/c")
    assert deleted == []


def test_the_create_walk_clears_the_name_in_every_region_it_tries(
    _stubbed_lifecycle: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each region holds its own copy of the run-derived name, so each is checked before create."""
    calls = _stubbed_lifecycle

    def _stockout_then_ok(plan: Any, infra: Any, name: str, labels: dict[str, str]) -> str:
        calls["created"] += 1
        if calls["created"] == 1:
            raise RuntimeError("Resources are insufficient in region: us-east1")
        return f"projects/proj-x/locations/us-west1/persistentResources/{name}"

    monkeypatch.setattr(ray_cluster, "_create_cluster", _stockout_then_ok)
    cfg = _cfg(compute={"use_gpu": True, "ray_regions": ["us-east1", "us-west1"]})
    ray_submit.submit_ray(cfg, settings=_settings(), infra=_infra(), wait=True)
    regions_checked = [path.split("/locations/")[1].split("/")[0] for path in calls["state_reads"]]
    assert regions_checked == ["us-east1", "us-west1"]
