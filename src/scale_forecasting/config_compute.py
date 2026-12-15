"""Compute, scaling, profiling, and capacity Pydantic config blocks (Layer 1)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .capacity import DEFAULT_POLICIES, CapacityPolicy
from .config_literals import (
    PROFILE_SOURCE_KEYWORDS,
    AutomlMode,
    ComputeFamily,
    EnsembleMode,
    GkeMode,
    GpuType,
    Hardware,
    ProfileMeasure,
    ProfileMode,
    RayMode,
    Runtime,
    SparkMode,
)
from .config_literals import (
    RUN_ID_RE as _RUN_ID_RE,
)
from .errors import get_logger

_log = get_logger(__name__)


class FamilyCompute(BaseModel):
    """A sparse per-family compute override, layered over the flat `ComputeConfig` defaults.

    Every field is optional: an unset field inherits the run-level default (``python_runtime``,
    Spark ``serverless``, CPU, the flat ``gpu_type``), so a config sets only what a family needs to
    differ on. There is no ``native`` family here — native models always run in BigQuery. See
    `RunConfig.resolve_family_compute` for how these layer onto the defaults; the block is inert
    until the DAG orchestrator consumes it.

    Hardware constraints (validated): only the ``deep_learning`` family may request a GPU (enforced
    where the family key is known, in `ComputeConfig`); Dataproc Serverless offers **L4 only** (no
    T4/A100 — use ``spark_mode="cluster"`` or ``runtime="ray"``/``"vertex"``/``"gce"``); Spark-only
    fields (``spark_mode``/``spark_cluster_name``) are rejected on ``runtime in ("ray", "vertex",
    "gce")``; VM fields (``machine_type``/``workers``) are rejected on ``runtime in ("spark",
    "ray")``; and ``runtime="gce"`` is strictly single-VM (``workers`` cannot exceed 1).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    runtime: Runtime | None = None
    spark_mode: SparkMode | None = None
    # Reuse an existing Dataproc cluster by name (requires spark_mode="cluster"). None = ephemeral
    # per-run cluster (create → submit → delete), mirroring the Ray cluster lifecycle.
    spark_cluster_name: str | None = None
    gke_mode: GkeMode | None = None
    gke_cluster_name: str | None = None
    ray_mode: RayMode | None = None
    automl_mode: AutomlMode | None = None
    hardware: Hardware | None = None
    gpu_type: GpuType | None = None
    accelerator_count: int | None = Field(default=None, gt=0)
    machine_type: str | None = None
    workers: int | None = Field(default=None, gt=0)
    min_workers: int | None = Field(default=None, gt=0)
    max_workers: int | None = Field(default=None, gt=0)

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_vertex_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        legacy_machine = out.pop("vertex_machine_type", None)
        legacy_workers = out.pop("vertex_workers", None)
        if legacy_machine is not None:
            out.setdefault("machine_type", legacy_machine)
        if legacy_workers is not None:
            out.setdefault("workers", legacy_workers)
        return out

    @property
    def vertex_machine_type(self) -> str | None:
        return self.machine_type

    @property
    def vertex_workers(self) -> int | None:
        return self.workers

    @model_validator(mode="after")
    def _check(self) -> FamilyCompute:
        if self.runtime in ("ray", "vertex", "gce", "gke", "vertex_automl") and (
            self.spark_mode is not None or self.spark_cluster_name is not None
        ):
            raise ValueError("spark_mode/spark_cluster_name are only valid when runtime is 'spark'")
        if self.runtime in ("spark", "ray", "vertex", "gce", "vertex_automl") and (
            self.gke_mode is not None
        ):
            raise ValueError("gke_mode is only valid when runtime is 'gke'")
        if self.runtime in ("spark", "vertex", "gce", "gke", "vertex_automl") and (
            self.ray_mode is not None
        ):
            raise ValueError("ray_mode is only valid when runtime is 'ray'")
        if self.runtime in ("spark", "ray", "vertex", "gce", "gke") and (
            self.automl_mode is not None
        ):
            raise ValueError("automl_mode is only valid when runtime is 'vertex_automl'")
        if self.gke_cluster_name is not None and (
            self.runtime in ("spark", "vertex", "gce", "vertex_automl")
            or (self.runtime == "ray" and self.ray_mode == "vertex")
        ):
            raise ValueError(
                "gke_cluster_name is only valid when runtime is 'gke' or ray_mode is 'gke'"
            )
        if (
            self.min_workers is not None
            and self.max_workers is not None
            and self.min_workers > self.max_workers
        ):
            raise ValueError(
                f"min_workers ({self.min_workers}) cannot exceed max_workers ({self.max_workers})"
            )
        if (
            self.runtime in ("vertex", "gce") or (self.runtime == "gke" and self.gke_mode == "job")
        ) and (self.min_workers is not None or self.max_workers is not None):
            raise ValueError(
                "min_workers/max_workers are only valid on autoscaling runtimes "
                "('ray', 'spark', 'vertex_automl', or 'gke' with gke_mode='ray'); "
                "use 'workers' for fixed-pool 'vertex', 'gce', or 'gke' job mode"
            )
        if self.spark_mode == "serverless" and self.machine_type is not None:
            raise ValueError(
                "Dataproc Serverless does not use VM machine_type; "
                "use spark_mode='cluster' or runtime='vertex'/'gce'/'gke'/'ray'"
            )
        if self.runtime == "gce" and self.workers is not None and self.workers > 1:
            raise ValueError(
                "runtime='gce' supports single-VM execution only (workers=1); "
                "use runtime='vertex' or 'gke' for multi-worker pools"
            )
        if self.spark_cluster_name is not None and self.spark_mode not in (None, "cluster"):
            raise ValueError("spark_cluster_name requires spark_mode='cluster'")
        if self.spark_mode == "serverless" and self.gpu_type is not None and self.gpu_type != "L4":
            raise ValueError(
                f"Dataproc Serverless supports L4 only, not {self.gpu_type}; "
                "use spark_mode='cluster' or runtime='ray'/'vertex'/'gce'/'gke' "
                f"for {self.gpu_type}"
            )
        if self.hardware == "cpu" and (
            self.gpu_type is not None or self.accelerator_count is not None
        ):
            raise ValueError(
                "gpu_type/accelerator_count is set but hardware='cpu'; "
                "drop it or set hardware='gpu'"
            )
        return self


class EnsembleCompute(BaseModel):
    """*When* the ensemble DAG node runs. Not *where* — there is only one where.

    Distinct from `EnsembleConfig`, which selects the ensemble *strategies*. ``mode="barrier"``
    ensembles once after every base model finishes; ``mode="microbatch"`` ensembles each series as
    soon as its upstream base models complete, so the ensemble overlaps the families instead of
    queueing behind the slowest one.

    Both modes are live. The microbatch shape was measured on Airflow in smoke 15 (2026-09-20): the
    ensemble task started in the same second as the four family tasks, ran 2,879 s alongside them,
    and finished 20 s after the last member — which is not a shape barrier mode can produce.

    **This model used to carry ``runtime``, ``spark_mode`` and ``spark_cluster_name`` too.** They
    were accepted by the loader, documented as inert, and read by nothing: the ensemble node is
    hard-wired to the driver (`dag.build_dag_nodes` stamps it ``runtime="bigquery"``, and
    `job_launch.run_ensemble` blends in driver pandas, taking no cluster of its own). Because they
    were still in the config digest, setting one started a new run and changed nothing about it.
    They are gone rather than documented-as-inert so the surface stops offering a choice that does
    not exist. Setting one now fails at load, which beats quietly starting a differently-keyed run
    that behaves identically.

    **No ``run_id`` moved.** Identity hashes ``model_dump()``, defaults included, so dropping three
    defaulted fields would ordinarily re-key every config in existence and stale the whole
    validation ledger to buy a tidier surface. ``registry.ids._REMOVED_DEFAULTS`` pins the three
    keys back into the digest at the values they used to carry, which is legitimate here precisely
    because nothing ever read them: no id on record ever meant anything different from what it
    means now.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: EnsembleMode = "barrier"
    # Seconds between readiness polls in ``mode="microbatch"`` (how often the ensemble drains the
    # series whose base models have all landed). Inert in ``barrier`` mode. Part of the run_id.
    microbatch_interval_s: float = Field(default=60.0, gt=0)


class ProfileConfig(BaseModel):
    """Whether to *measure* what a run costs before sizing it, and with how much headroom.

    Sizing today is a pure cell **count**: ``n_series x n_models x n_folds``, turned into nodes by a
    flat cells-per-slot constant. Nothing in that arithmetic knows that a deep-learning fit and a
    naive mean differ by orders of magnitude, so a fleet is provisioned for the count and not for
    the work. Turning this on replaces the guess with a short instrumented pre-pass
    (``scale_forecasting.profiling``): fit a stratified sample of series, measure what they actually
    consumed, and size each family's slot from the measurement.

    The two margins are deliberately different, and the asymmetry is the point: over-estimating
    time buys extra slots, which costs money, while under-estimating memory OOM-kills the task,
    which costs the run. So memory carries the larger headroom, and the two are applied to
    different tails — ``memory_margin`` to the sample **max** (a slot must hold the worst case that
    lands in it), ``time_margin`` to the **median** (a fleet is sized for typical work, and sizing
    it for the worst case over-provisions every run).

    Part of the ``run_id`` digest — unlike the two fields that are not (its own ``source``, and
    ``compute.capacity``, both of which are resolved or operational rather than authored). It
    changes the resource
    shape rather than the numbers a run produces, so it is arguable — but the config *is* the
    experiment record, and a run whose fleet was sized differently is not the same run for
    performance purposes. Silently varying the shape under a stable id would be the worse trade.

    **A profile is produced by one run and consumed by later ones**, which is why ``mode`` is
    split into a *source* (what evidence to consume) and a *measure* (what evidence to produce)
    below. Every runtime consumes: ``submit.sizing_properties``, ``dataproc_cluster.cluster_sizing``
    and the Ray sizing paths all resolve one through `profiling.source.profile_for_run`.

    What differs per runtime is **when the measurement can be taken**, and only Ray gets a choice.
    ``spark.executor.cores`` and ``spark.task.cpus`` are fixed at submit (Serverless) or at create
    (cluster), before any of our code runs out there, so on Spark the only evidence that can reach
    a sizing decision is *prior* evidence — a harvest, or the shipped baseline. ``ray_engine`` can
    additionally call `profiling.source.resolve_profile` and measure in-run, because a Ray task's
    ``num_cpus``/``num_gpus`` is a request made against a pool that already exists. So ``"auto"``
    and ``"always"`` still differ only on the Ray path; ``"off"`` is the setting that is
    load-bearing everywhere, where it also suppresses the static-arithmetic overlay.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # off    — no measurement; size from static config exactly as before. The escape hatch, and
    #          the setting to reach for if a pre-pass ever misbehaves in production.
    # auto   — measure only when the fan-out is big enough to repay the pre-pass (see min_cells).
    # always — measure unconditionally. What the smokes use, so the path stays exercised cheaply
    #          on runs far too small for `auto` to trigger on.
    mode: ProfileMode = "auto"
    # Series to fit in the pre-pass, spread across length/complexity strata (see
    # `profiling.sampling.select_profile_sample`). The floor is set by wanting more than one point
    # per stratum; the ceiling by the pre-pass being pure overhead that every run pays.
    samples: int = Field(default=8, gt=0)
    # `mode="auto"` profiles only at or above this many cells. Below it the pre-pass costs a
    # meaningful fraction of the run it is sizing, and a small run's mis-sizing is cheap anyway.
    min_cells: int = Field(default=1000, gt=0)
    # Headroom on measured peaks (memory) and medians (time). Must exceed 1.0: a margin of exactly
    # 1.0 sizes a slot at the largest value that was *observed to fit*, with nothing left for the
    # series that was not sampled. Kept in step with `profiling.cost._DEFAULT_MEMORY_MARGIN` /
    # `_DEFAULT_TIME_MARGIN` by a unit test rather than by an import, so this module stays free of
    # pandas — see `test_config_profile_defaults_match_profiling`.
    memory_margin: float = Field(default=1.3, gt=1.0)
    time_margin: float = Field(default=1.2, gt=1.0)
    # What evidence this run *produces*, as distinct from what it consumes. The two are separate
    # questions and the pre-pass framing conflated them; see the class docstring.
    #
    # harvest (default) — record what each cell's fit actually cost (CPU seconds, the worker's
    #           absolute RSS high-water, peak device bytes, the thread cap in force) onto its
    #           `forecast_metadata` row. Every run already performs these fits, so the marginal
    #           cost is three cheap probes per cell and four scalars per row — no sample, no
    #           pre-pass, no extra infrastructure. A completed run is then itself a profile:
    #           `profiling.cost.harvest_profile` aggregates those rows into the same
    #           `ComputeProfile` the translators already consume, which is what makes "size this run
    #           like run X" a query rather than an artifact store.
    # controlled — harvest, and additionally do not pin the native thread pools, so
    #           `effective_cores` measures what a model's threading actually wants instead of
    #           reading back the pin the fleet imposed. This *changes how the run executes* and
    #           will usually make it slower, so it is for a small deliberate sizing run, never
    #           for production work. It is the only way to measure that axis at all.
    # off     — record nothing. Also implied by ``mode="off"``, so one setting turns the whole
    #           profiler off in an incident rather than two.
    measure: ProfileMeasure = "harvest"
    # What evidence this run *consumes*, the mirror of `measure`. Four values, three of them
    # keywords:
    #
    # auto (default) — resolve at **plan** time to the newest profile matching this run's data
    #           signature, falling back to the shipped baseline and then to static arithmetic. The
    #           resolved reference is written into the staged config before the digest is taken, so
    #           a user who never thinks about any of this still gets evidence, and re-running a
    #           staged config still reproduces exactly. Two `auto` runs a week apart may land on
    #           different ids — correct, not a bug: different evidence is a different fleet, and a
    #           different fleet is a different run.
    # <run_id> — consume that run's harvest. The explicit, reproducible form, and what `auto`
    #           resolves itself into.
    # baseline — consume the version shipped with the product and nothing else. The cold-start
    #           answer, and the one axis (`effective_cores`) a user should never have to measure.
    # none    — consume nothing; size from static arithmetic. Distinct from `mode="off"`, which
    #           additionally turns off the arithmetic itself. This one still sizes; it just does
    #           not read anyone's measurements.
    source: str = "auto"

    @field_validator("source")
    @classmethod
    def _source_is_a_keyword_or_a_run_id(cls, value: str) -> str:
        """Reject a source that is neither keyword nor run_id, rather than silently finding nothing.

        A typo here is invisible at runtime — an unresolvable reference degrades to static sizing,
        which is exactly what the run would have done anyway, so the operator would believe they
        pinned a profile and never learn otherwise.
        """
        if value in PROFILE_SOURCE_KEYWORDS or _RUN_ID_RE.match(value):
            return value
        raise ValueError(
            f"compute.profile.source must be one of {PROFILE_SOURCE_KEYWORDS} or a run_id "
            f"(<name-slug>-<12 hex>); got {value!r}"
        )

    @property
    def consumes_evidence(self) -> bool:
        """Should this run try to size itself from measurements? (``mode="off"`` vetoes it.)"""
        return self.mode != "off" and self.source != "none"

    @property
    def needs_source_resolution(self) -> bool:
        """Is the source still a *question* rather than an answer? (i.e. must plan time lock it.)"""
        return self.consumes_evidence and self.source == "auto"

    @property
    def records_measurements(self) -> bool:
        """Should this run write per-cell measurements? (``mode="off"`` vetoes ``measure``.)"""
        return self.mode != "off" and self.measure != "off"

    @property
    def unpins_threads(self) -> bool:
        """Should the fleet leave native thread pools uncapped so `effective_cores` is real?"""
        return self.records_measurements and self.measure == "controlled"


class CapacityServicePolicy(BaseModel):
    """A partial override of one service's shipped retry policy — every field optional.

    Partial on purpose. A user who wants to wait longer for a GPU should be able to say only
    ``{"max_wall_seconds": 7200}`` and inherit the rest; requiring the whole policy would mean
    copying four numbers they have no opinion about and silently freezing them against future
    default changes. Unset fields fall through to `capacity.DEFAULT_POLICIES[service]`.

    Bounds are validated here as well as in `capacity.CapacityPolicy`, so a bad config fails at load
    with a pydantic error naming the field rather than at provisioning time with a ValueError.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # 0 disables a bound; see `capacity.CapacityPolicy` for what each one counts.
    max_attempts: int | None = Field(default=None, ge=0)
    max_wall_seconds: float | None = Field(default=None, ge=0)
    max_passes: int | None = Field(default=None, ge=0)
    backoff_seconds: float | None = Field(default=None, ge=0)
    backoff_multiplier: float | None = Field(default=None, ge=1.0)
    backoff_max_seconds: float | None = Field(default=None, ge=0)


class RetryResources(BaseModel):
    """What a **repair** may claim differently from the attempt it repairs.

    A repair re-submits a handful of cells out of a run that was sized for all of them. The fleet
    arithmetic does not know that: it sizes from the config's fan-out, so a forty-cell repair of a
    hundred-thousand-cell family asks for the hundred-thousand-cell fleet and pays for it. This is
    where a run says how wide its repairs should be instead.

    It lives here, under ``compute.capacity``, for the reason the parent's docstring already gives:
    everything under ``capacity`` is excluded from the ``run_id`` digest, and a repair that resized
    itself must stay the *same run*. A sibling of ``compute.max_executors`` would fork the id, which
    would mean the repair wrote its rows under a run nobody was looking at.

    It is a config block rather than only a CLI flag for the same reason ``compute.max_executors``
    is: the unattended repair paths (`airflow_tasks.retry_families`, `main`'s ``--retry``) launch
    from a config and nothing else, so a ceiling reachable only through an argument is a ceiling an
    orchestrated repair can never set. An explicit ``max_executors=`` argument still wins over it
    (`job_launch.submit_retry`) — the operator at the terminal overrides the file.

    **Why only this one knob, and what may join it.** A repair reuses the config its run staged, so
    the only settings it can vary are the ones the *driver* reads at launch: anything the worker
    reads out of the staged config (``bucket_target_cells``, ``max_parallelism``, the model list,
    the data block) is the same bytes for the repair as for the attempt, by construction. Of the
    driver-side knobs, ``max_executors`` is the one the launchers already take as an argument
    (`job_launch.launch_family_job`). Note its reach: it caps a Spark **batch's**
    ``spark.dynamicAllocation.maxExecutors`` and is ignored by the Ray and in-process paths, so a
    Ray family's repair still provisions from the fan-out.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_executors: int | None = Field(default=None, gt=0)


class CapacityConfig(BaseModel):
    """How hard to look for room when a service says it has none — per service (G2).

    "Resources are not available" is a **state**, not an exception: a run walks its candidate
    places, and if none has room it waits and walks them again, until an attempt budget or a clock
    runs out. `scale_forecasting.capacity` implements that; this is where a run tunes it.

    **Not part of the ``run_id`` digest** — excluded in `registry.ids._NOT_IDENTITY`, and there is a
    test that says so. Same rule as ``compute.profile.source``, for the same reason: a run's
    identity is *what was asked for*, and patience is an operational knob. If it moved the digest,
    waiting longer for a GPU would fork your run id and break dedupe-on-read.

    ``enabled: false`` restores the pre-retry behaviour exactly — one pass over the candidates, no
    back-off — which is the escape hatch if a retry loop ever misbehaves in production. It does not
    disable *classification*: a config fault still stops immediately and a quota ceiling is still
    named as one in the ledger, because those were improvements to the diagnosis, not to the
    patience.

    BigQuery has no entry and that omission is deliberate (`capacity.UNMANAGED_SERVICES`): slot
    contention is resolved BigQuery-side and surfaces as latency, not as a create that failed
    somewhere and could be retried elsewhere. There is no candidate list to walk.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    # Read the region's quota *before* attempting a create (`scale_forecasting.quota`): drop regions
    # that cannot host the fleet at all, lower a ceiling the allowance will not grant, and report
    # what the ceiling is costing in wall clock. On by default because its failure mode is benign —
    # an unreadable meter changes nothing — and its success mode saves a ~12-minute create attempt.
    # `false` skips the read entirely, for a deployment whose runner SA is not granted
    # ``serviceusage.services.get`` and would rather not log the resulting miss on every launch.
    preflight: bool = True
    # Vertex Ray cluster creation — walks `compute.ray_regions`. The most expensive attempt
    # (~12 min for a GPU provision), so the shipped default is fewest tries and longest wait.
    ray: CapacityServicePolicy = Field(default_factory=CapacityServicePolicy)
    # Vertex AI CustomJob creation — walks `compute.ray_regions` without a Ray head-node bootstrap.
    vertex: CapacityServicePolicy = Field(default_factory=CapacityServicePolicy)
    # Vertex AI AutoML Tabular Workflow PipelineJob / ForecastingTrainingJob + BatchPredictionJob.
    vertex_automl: CapacityServicePolicy = Field(default_factory=CapacityServicePolicy)
    # Compute Engine single-VM creation — walks the zone/region candidates from `compute_fallback`.
    gce: CapacityServicePolicy = Field(default_factory=CapacityServicePolicy)
    # Google Kubernetes Engine cluster / node-pool creation and job dispatch.
    gke: CapacityServicePolicy = Field(default_factory=CapacityServicePolicy)
    # Dataproc cluster creation — walks the zone/region candidates from `compute_fallback`.
    dataproc_cluster: CapacityServicePolicy = Field(default_factory=CapacityServicePolicy)
    # Dataproc Serverless batch submission — region only, and rejections come back in seconds.
    dataproc_serverless: CapacityServicePolicy = Field(default_factory=CapacityServicePolicy)
    # How wide a *repair* runs (see `RetryResources`). Not a capacity *policy* — it does not tune
    # the candidate walk — but it belongs to the same digest-excluded operational surface, and
    # giving it its own top-level block would mean a second exclusion entry saying the same thing.
    retry: RetryResources = Field(default_factory=RetryResources)

    def policy_for(self, service: str) -> CapacityPolicy:
        """Resolve this config into the runtime policy for ``service`` (pure).

        The shipped per-service default with any authored field laid over it, plus the
        ``enabled: false`` collapse to a single pass. Raises `KeyError` for a service with no
        candidate walk (BigQuery), because asking for its retry policy is a programming error rather
        than a configuration one.
        """
        base = DEFAULT_POLICIES[service]
        override: CapacityServicePolicy = getattr(self, service)
        fields = {
            key: value
            for key, value in override.model_dump().items()
            if value is not None and key != "max_passes"
        }
        max_passes = (
            1
            if not self.enabled
            else (override.max_passes if override.max_passes is not None else base.max_passes)
        )
        return replace(base, max_passes=max_passes, **fields)


_L4_SINGLE_GPU_MACHINES: frozenset[str] = frozenset(
    {
        "g2-standard-4",
        "g2-standard-8",
        "g2-standard-12",
        "g2-standard-16",
        "g2-standard-32",
    }
)
_L4_MULTI_GPU_MACHINES: Mapping[int, str] = MappingProxyType(
    {
        2: "g2-standard-24",
        4: "g2-standard-48",
        8: "g2-standard-96",
    }
)
_A100_MACHINES: Mapping[int, str] = MappingProxyType(
    {
        1: "a2-highgpu-1g",
        2: "a2-highgpu-2g",
        4: "a2-highgpu-4g",
        8: "a2-highgpu-8g",
        16: "a2-megagpu-16g",
    }
)
_A100_80GB_MACHINES: Mapping[int, str] = MappingProxyType(
    {
        1: "a2-ultragpu-1g",
        2: "a2-ultragpu-2g",
        4: "a2-ultragpu-4g",
        8: "a2-ultragpu-8g",
    }
)


def _default_gpu_machine_type(gpu_type: str | None, accelerator_count: int) -> str:
    eff_gpu = gpu_type or "T4"
    if eff_gpu == "T4":
        if accelerator_count not in (1, 2, 4):
            raise ValueError(
                f"accelerator_count for T4 must be 1, 2, or 4 (got {accelerator_count})"
            )
        return "n1-standard-16" if accelerator_count == 4 else "n1-standard-8"
    if eff_gpu == "L4":
        if accelerator_count == 1:
            return "g2-standard-8"
        if accelerator_count in _L4_MULTI_GPU_MACHINES:
            return _L4_MULTI_GPU_MACHINES[accelerator_count]
        raise ValueError(
            f"accelerator_count for L4 must be 1, 2, 4, or 8 (got {accelerator_count})"
        )
    if eff_gpu == "A100":
        if accelerator_count in _A100_MACHINES:
            return _A100_MACHINES[accelerator_count]
        raise ValueError(
            f"accelerator_count for A100 must be 1, 2, 4, 8, or 16 (got {accelerator_count})"
        )
    if eff_gpu == "A100_80GB":
        if accelerator_count in _A100_80GB_MACHINES:
            return _A100_80GB_MACHINES[accelerator_count]
        raise ValueError(
            f"accelerator_count for A100_80GB must be 1, 2, 4, or 8 (got {accelerator_count})"
        )
    raise ValueError(f"Unsupported gpu_type {eff_gpu!r}")


def resolve_vm_machine_type(
    hardware: str,
    gpu_type: str | None = None,
    default_machine_type: str = "auto",
    override_machine_type: str | None = None,
    *,
    accelerator_count: int = 1,
) -> str:
    """Resolve and validate the GCE/Vertex VM machine type for a family's hardware (pure).

    Enforces GCP's three structural GPU-to-VM compatibility patterns at config load time:
    * ``T4`` (``NVIDIA_TESLA_T4``): attaches to ``n1-*`` in counts of ``{1, 2, 4}`` (1-2 GPUs cap
      at 48 vCPUs; default ``n1-standard-8`` for 1-2 GPUs, ``n1-standard-16`` for 4 GPUs).
    * ``L4`` (``NVIDIA_L4``): bundled into ``g2-standard-*`` in counts of ``{1, 2, 4, 8}`` (1 GPU
      allows ``g2-standard-{4,8,12,16,32}``, default ``g2-standard-8``; 2/4/8 GPUs require fixed
      shapes ``g2-standard-{24,48,96}``).
    * ``A100`` (``NVIDIA_TESLA_A100``, 40 GiB) & ``A100_80GB`` (``NVIDIA_A100_80GB``, 80 GiB):
      strict 1:1 mapping from ``accelerator_count`` to ``a2-highgpu-{1,2,4,8}g`` /
      ``a2-megagpu-16g`` or ``a2-ultragpu-{1,2,4,8}g``.
    """
    from .resources.catalog import machine_cores

    if hardware == "gpu":
        auto_gpu = _default_gpu_machine_type(gpu_type, accelerator_count)
        if override_machine_type is not None and override_machine_type != "auto":
            chosen = override_machine_type
        elif default_machine_type in ("auto", "n2-standard-8"):
            chosen = auto_gpu
        else:
            chosen = default_machine_type

        eff_gpu = gpu_type or "T4"
        if eff_gpu == "T4":
            if not chosen.startswith("n1-"):
                raise ValueError(
                    f"Vertex AI / GCE T4 GPUs require an n1-* machine type (got {chosen!r})"
                )
            cores = machine_cores(chosen) or 0
            if accelerator_count in (1, 2) and cores > 48:
                raise ValueError(
                    f"T4 with accelerator_count={accelerator_count} allows at most 48 vCPUs "
                    f"on n1-* (got {chosen!r} with {cores} vCPUs)"
                )
        elif eff_gpu == "L4":
            if not chosen.startswith("g2-"):
                raise ValueError(
                    f"Vertex AI / GCE L4 GPUs require a g2-* machine type (got {chosen!r})"
                )
            if accelerator_count == 1 and chosen not in _L4_SINGLE_GPU_MACHINES:
                raise ValueError(
                    f"1x L4 GPU requires one of {sorted(_L4_SINGLE_GPU_MACHINES)} (got {chosen!r})"
                )
            if accelerator_count > 1 and chosen != _L4_MULTI_GPU_MACHINES.get(accelerator_count):
                expected = _L4_MULTI_GPU_MACHINES[accelerator_count]
                raise ValueError(
                    f"{accelerator_count}x L4 GPUs require machine_type={expected!r} "
                    f"(got {chosen!r})"
                )
        elif eff_gpu == "A100":
            expected = _A100_MACHINES[accelerator_count]
            if chosen != expected:
                raise ValueError(
                    f"{accelerator_count}x A100 GPUs require machine_type={expected!r} "
                    f"(got {chosen!r})"
                )
        elif eff_gpu == "A100_80GB":
            expected = _A100_80GB_MACHINES[accelerator_count]
            if chosen != expected:
                raise ValueError(
                    f"{accelerator_count}x A100_80GB GPUs require machine_type={expected!r} "
                    f"(got {chosen!r})"
                )
        return chosen

    if override_machine_type is not None and override_machine_type != "auto":
        chosen = override_machine_type
    elif default_machine_type == "auto" or default_machine_type.startswith(("g2-", "a2-")):
        chosen = "n2-standard-8"
    else:
        chosen = default_machine_type

    if chosen.startswith(("g2-", "a2-")):
        raise ValueError(
            f"CPU workloads cannot use GPU-attached machine family {chosen!r}; "
            "set hardware='gpu' or choose a CPU machine family (e.g. 'n2-standard-8')"
        )
    return chosen


def resolve_vertex_machine_type(
    hardware: str,
    gpu_type: str | None,
    cpu_machine_type: str = "auto",
    gpu_machine_type: str = "auto",
    override_machine_type: str | None = None,
    *,
    accelerator_count: int = 1,
) -> str:
    """Backward-compatible wrapper around `resolve_vm_machine_type`."""
    default_mt = (
        gpu_machine_type if hardware == "gpu" and gpu_machine_type != "auto" else cpu_machine_type
    )
    return resolve_vm_machine_type(
        hardware,
        gpu_type,
        default_mt,
        override_machine_type,
        accelerator_count=accelerator_count,
    )


class ComputeConfig(BaseModel):
    """Runtime scale, dependency delivery, and cost guardrails."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_parallelism: int = Field(default=1000, gt=0)
    # Target cells per Spark bucket (applyInPandas frame). Buckets = ceil(cells / this), so each
    # task materializes ~this many series-histories — the knob that keeps per-task memory bounded as
    # scale grows. This is a *shuffle-partition* count, distinct from executor concurrency (capped
    # separately by spark.dynamicAllocation.maxExecutors). Small keeps frames tiny; large amortizes
    # write_cells over fatter batches. See engines/spark_io.default_bucket_count.
    bucket_target_cells: int = Field(default=8, gt=0)
    # The operator's *infrastructure* ceiling on the Spark fleet: the most executors a batch may
    # scale to (spark.dynamicAllocation.maxExecutors), or the most workers a cluster may hold.
    # None (default) = no operator ceiling, and the fleet arithmetic sizes to the fan-out alone.
    #
    # This exists because the derived sizing has no idea what the project can actually be given.
    # It answers "how wide would this run like to be", which at 100k series is hundreds of
    # executors; a regional CPU quota answers "how wide may it be", and the two had no way to meet.
    # Live, that gap is not a slow run but a dead one — Dataproc rejects the batch outright
    # ("Insufficient 'CPUS' quota. Requested 380.0, available 200.0") before any work starts.
    #
    # It lives on the config rather than only on `submit`/`--max-executors` because every job the
    # DAG launches is launched *from a config*: a ceiling reachable only through a CLI flag is a
    # ceiling an orchestrated run can never set. Budget for concurrency when picking one — the
    # families of a single run submit at the same time, so a two-family run at N executors of C
    # cores wants roughly 2 x N x C cores of headroom, plus a driver each.
    max_executors: int | None = Field(default=None, gt=0)
    # GCE machine family for a **Dataproc cluster's** master and CPU workers (`"auto"` = n1, the
    # shipped default). Only families `resources.catalog._MEMORY_PER_CORE_GIB` can price are
    # offered, so the profiler's executor sizing stays honest for whatever is picked. Deliberately
    # narrow in two directions: the *size* is not a knob (the profiler derives cores from the
    # fan-out), and it does not reach the GPU worker, whose machine type the accelerator dictates (a
    # T4 rides an n1, an L4 is bundled into a g2). No-op on Serverless, which has no machine concept
    # at all — its shape is executor cores/memory properties. See
    # dataproc_cluster.worker_machine_type.
    machine_family: Literal["auto", "n1", "n2", "n2d", "e2", "c2"] = "auto"
    spark_deps: Literal["packed_venv", "container"] = "packed_venv"
    # Persist each fitted model as a GCS artifact (ObjectRef in forecast_metadata.model_artifact,
    # model-artifact lineage). Off by default: at 100k×N cells the object count + write cost is
    # material, so a run opts in explicitly (demos do; the hero scale run need not). See
    # BaseModel.serialize.
    persist_models: bool = False
    use_gpu: bool = False
    gpu_type: GpuType = "T4"
    # "auto" = profile-driven calibration, or a fixed fraction in (0, 1].
    gpu_fraction: Literal["auto"] | float = "auto"
    budget_usd: float = Field(default=50.0, ge=0.0)

    # --- Unified VM & Worker Pool Sizing --------------------------------------
    # Universal compute knobs across runtimes:
    # * `machine_type = "auto"` resolves from `(hardware, gpu_type, accelerator_count)`:
    #     - CPU -> `n2-standard-8`
    #     - T4  -> `n1-standard-8` (1-2 GPUs) or `n1-standard-16` (4 GPUs)
    #     - L4  -> `g2-standard-8` (1 GPU) or `g2-standard-{24,48,96}` (2/4/8 GPUs)
    #     - A100 -> `a2-highgpu-{1,2,4,8}g` / `a2-megagpu-16g`
    #     - A100_80GB -> `a2-ultragpu-{1,2,4,8}g`
    # * `workers` sets fixed worker VM count on `runtime == "vertex"` (or caps workers/executors
    #   when set on `spark`/`ray`); `runtime == "gce"` is strictly single-VM (`workers == 1`).
    # * `min_workers` / `max_workers` set autoscaling bounds on `ray` and `spark`.
    machine_type: str = "auto"
    workers: int = Field(default=1, gt=0)
    min_workers: int | None = Field(default=None, gt=0)
    max_workers: int | None = Field(default=None, gt=0)

    @model_validator(mode="before")
    @classmethod
    def _remap_legacy_vertex_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            out = dict(data)
            v_mt = out.pop("vertex_machine_type", None)
            v_gpu_mt = out.pop("vertex_gpu_machine_type", None)
            if "machine_type" not in out:
                if v_gpu_mt is not None and v_gpu_mt != "auto":
                    out["machine_type"] = v_gpu_mt
                elif v_mt is not None:
                    out["machine_type"] = v_mt
            if "vertex_workers" in out:
                vw = out.pop("vertex_workers")
                if "workers" not in out and vw is not None:
                    out["workers"] = vw
            return out
        return data

    @property
    def vertex_machine_type(self) -> str:
        return "n2-standard-8" if self.machine_type == "auto" else self.machine_type

    @property
    def vertex_gpu_machine_type(self) -> str:
        return self.machine_type if self.machine_type.startswith(("n1-", "g2-", "a2-")) else "auto"

    @property
    def vertex_workers(self) -> int:
        return self.workers

    # --- Ray on Vertex ---------------------------------------------------------
    # The Ray runtime sizes an *autoscaling* cluster to the run's fan-out (default) and packs
    # GPU-benefiting models (NeuralProphet) onto fractional T4 slots while stats/ML run on CPU.
    # These knobs feed engines/ray_io.plan_cluster + calibrate_gpu_fraction; they are inert unless
    # python_runtime == "ray".
    #
    # Autoscaling. Autoscaling is the default (ray_autoscale): each pool scales in [min, max] driven
    # by Ray's pending-task demand, so a pool can grow to chew a deep task queue and shrink the
    # expensive T4 pool when idle — the right default for a bursty, embarrassingly-parallel fleet
    # where a fixed pool can do neither. Determinism is preserved because the whole spec (the flag,
    # the per-pool min/max, and the fixed-size-equivalent the fan-out implies) is a pure function of
    # the config, snapshotted into run_id + job_telemetry. ray_autoscale=False selects a fixed-size
    # cluster instead. NOTE: under autoscaling the Vertex SDK ignores a pool's node_count (it starts
    # at min_replica_count and scales to max); the derived per-pool node count is therefore the
    # *initial* size only for the fixed path, and telemetry otherwise.
    #
    # Reuse opt-in: target an existing cluster by name (skip create + skip teardown). None (default)
    # = ephemeral per-run cluster (create → submit → delete-in-finally).
    ray_cluster_name: str | None = None
    # Where the Ray cluster executes when runtime == "ray":
    #   "vertex" (default) : Vertex AI Managed Ray cluster.
    #   "gke"              : Ray on Google Kubernetes Engine (KubeRay / native K8s Ray cluster).
    ray_mode: RayMode = "vertex"
    # --- Google Kubernetes Engine (GKE) ----------------------------------------
    # Execution mode when runtime == "gke":
    #   "job" (default) : Kubernetes batch/v1 Indexed Job (`completionMode: Indexed`) running
    #                     `vertex_engine.py` (`JOB_COMPLETION_INDEX` -> WorkerTopology).
    #   "ray"           : Ray on GKE (`ray_engine.py` over KubeRay / native K8s Ray pods).
    gke_mode: GkeMode = "job"
    # Target an existing GKE cluster by name (or via `SF_GKE_CLUSTER`). None (default) = ephemeral
    # per-run GKE Standard cluster when neither `gke_cluster_name` nor `SF_GKE_CLUSTER` is set.
    gke_cluster_name: str | None = None
    # Kubernetes namespace for GKE Indexed Jobs and Ray pods.
    gke_namespace: str = "default"
    # --- Vertex AI AutoML / Tabular Workflows ----------------------------------
    # Execution mode when runtime == "vertex_automl":
    #   "tabular_workflow" (default) : Vertex AI Pipelines (KFP v2) Tabular Workflow for Forecasting
    #                                  with worker pool overrides, stage_1 tuning artifact export &
    #                                  warm-start reuse, and BatchPredictionJob explanations.
    #   "training_job"               : Managed Vertex AI *ForecastingTrainingJob +
    #                                  BatchPredictionJob.
    automl_mode: AutomlMode = "tabular_workflow"
    # Priority-ordered candidate regions for the ephemeral cluster. GPU capacity is regional and can
    # stock out transiently (a create is accepted, then fails to reach RUNNING with "Resources are
    # insufficient in region: <r>") even when quota is fine — so the launcher tries these in order,
    # tearing down each stocked-out attempt first. None (default) = just the [settings.region] list.
    # Only the *cluster* hops; the data plane (dataset/buckets/connection, hence config staging and
    # registry writes) stays in settings.region, so a cross-region list means cross-region reads.
    ray_regions: list[str] | None = None
    # Machine types for the two fixed worker pools. GPU workers must be N1 for T4 attachment.
    # The head node runs no cells (the driver only), so the worker pools stay independently sized —
    # but it must be big enough to serve the Ray dashboard/proxy leg. Vertex has a hard >18GB RAM
    # floor (n1-standard-4 = 15GB is rejected at create), but the *operational* floor is higher: a
    # 30GB/8-vCPU head (n1-standard-8) boots and reaches RUNNING yet its managed dashboard proxy
    # never comes up, so the JobSubmissionClient `/api/version` handshake 524s (30s timeout, 0
    # bytes). n1-standard-16 (60GB/16-vCPU) serves the handshake in <7s. So the
    # head default is n1-standard-16; do not drop it below that or Ray job submission will hang.
    ray_head_machine_type: str = "n1-standard-16"
    ray_cpu_machine_type: str = "n1-standard-8"
    ray_gpu_machine_type: str = "n1-standard-8"
    # GPUs per GPU worker node. Validated against gpu_type below.
    accelerator_count: int = Field(default=1, gt=0)
    # Pool sizing: how many cells one worker slot should chew through before we add another node
    # (amortizes per-node warm-up), plus a hard ceiling so a huge fan-out can't request an unbounded
    # cluster. n_gpu_nodes/n_cpu_nodes are derived, then clamped to [1, ray_max_nodes] — and under
    # autoscaling that derived count is also what sets each pool's ceiling (see the max_nodes
    # fields), so ray_max_nodes is the guardrail, not the operating point.
    ray_target_cells_per_slot: int = Field(default=8, gt=0)
    ray_max_nodes: int = Field(default=16, gt=0)
    # Autoscaling (default-on). When True each worker pool is created with a Vertex
    # AutoscalingSpec(min, max) and grows/shrinks with Ray's task demand; when False both pools are
    # fixed at their derived node_count. The per-pool min/max are
    # resolved offline in plan_cluster and snapshotted into run_id + job_telemetry, so an autoscaled
    # run stays as reproducible/auditable as a fixed one.
    ray_autoscale: bool = True
    # Per-pool autoscaling floor. Vertex Ray keeps at least one node allocated per pool (an
    # effective min of 0 is not honored), so the floor is 1; raise it to pre-warm a pool and skip
    # the cold 1→N ramp. Inert when ray_autoscale is False.
    ray_cpu_min_nodes: int = Field(default=1, gt=0)
    ray_gpu_min_nodes: int = Field(default=1, gt=0)
    # Per-pool autoscaling ceiling — an explicit *pin*. None (default) means the ceiling is DERIVED
    # from the run's own fan-out (the pool's derived node count, floored at 2 and capped by the hard
    # ceiling ray_max_nodes), so a small run scales to a small pool and a large one is not stuck at
    # a constant. Set it to pin a pool instead: e.g. cap the expensive GPU pool while leaving the
    # cheap CPU pool free to derive. A pin below the pool's min_nodes is rejected at plan time.
    # Inert when ray_autoscale is False (both pools are then fixed at their derived node_count).
    ray_cpu_max_nodes: int | None = Field(default=None, gt=0)
    ray_gpu_max_nodes: int | None = Field(default=None, gt=0)
    # Auto-fraction calibration (gpu_fraction == "auto"): how many series to profile and the
    # headroom multiplier applied to measured peak GPU memory before dividing by device memory.
    gpu_calibration_samples: int = Field(default=3, gt=0)
    gpu_safety_margin: float = Field(default=1.3, gt=1.0)
    # Measured compute profiling — the general form of the two knobs above. Auto-fraction
    # calibration profiles one axis (GPU bytes) for one model on one runtime; this profiles every
    # axis for every family on all three. The two coexist deliberately: auto-fraction refines
    # on-cluster after creation, because the GPU axis needs a GPU; this one sizes the fleet, which
    # has to happen before the fleet exists. That ordering is the whole constraint — a fleet is
    # fixed at submit (Serverless) or at create (cluster, Ray pool), and the submit host is kept
    # deliberately lean (no model stack, a 2-vCPU Composer worker), so there is nowhere in *this*
    # run to take a measurement that could resize it. Ray is the partial exception: per-task
    # num_cpus/num_gpus is requested in-run, so `ray_engine` really does profile and repack — but
    # within a pool that is already provisioned. Measurements that size a fleet therefore have to
    # come from an earlier run. See `ProfileConfig`.
    profile: ProfileConfig = Field(default_factory=ProfileConfig)
    # How hard to look for room when a service says it has none. The second field under `compute`
    # that is NOT part of the run_id digest (see `CapacityConfig`) — patience is an operational
    # knob, not a description of the experiment.
    capacity: CapacityConfig = Field(default_factory=CapacityConfig)
    # How the Ray driver reads the source panel. Both paths hit the SAME BigQuery Storage Read API
    # (no query slots, matching Spark) and yield the SAME driver-side pandas panel, so the
    # downstream fan-out is byte-identical either way — this knob only chooses the client:
    #   driver_collect (default) : google-cloud-bigquery-storage BigQueryReadClient, assembling the
    #                              Arrow streams. The default, known-good path.
    #   ray_data                 : ray.data.read_bigquery(project_id=, dataset=), the Ray-native
    #                              reader (same Storage Read API underneath), then .to_pandas().
    #                              Opt-in — the Ray-native ingest path, kept off by default so the
    #                              known-good reader stays the default until a live Ray run vets it.
    ray_read_mode: Literal["driver_collect", "ray_data"] = "driver_collect"

    # Storage Read API parallelism: the max number of read streams to request when collecting the
    # source panel. Shared across engines that read through the Storage Read API — the Spark
    # connector (its ``maxParallelism`` option) and Ray's driver_collect reader (the
    # ``create_read_session`` ``max_stream_count``). 0 (default) lets the server pick the stream
    # count from the table size — the known-good default; set a positive cap to bound read
    # parallelism (e.g. to stay inside a slot/quota budget). Inert for the ray_data path (Ray sizes
    # its own blocks) and for BigQuery-native models (they read via the query API, not the Storage
    # Read API). Part of the config, so changing it yields a new run_id.
    read_max_streams: int = Field(default=0, ge=0)

    # --- per-family compute (the multi-runtime job DAG) ------------------------
    # Sparse overrides layered over the flat defaults above: each family (statistical/ml/
    # deep_learning/automl) may pick its own runtime + hardware; an unset family inherits the
    # run-level python_runtime / Spark-serverless / CPU defaults (or vertex_automl for automl).
    # Native models are never here — they always run in BigQuery. ``ensemble`` runs the ensemble
    # DAG node on its own runtime with a barrier|microbatch trigger. See
    # RunConfig.resolve_family_compute.
    families: dict[ComputeFamily, FamilyCompute] = Field(default_factory=dict)
    ensemble: EnsembleCompute = Field(default_factory=EnsembleCompute)
    # Cross-run cell borrowing: reuse completed model variants from a prior run on the identical
    # BigQuery table snapshot, series universe, horizon, and model_spec_hash. Excluded from run_id.
    reuse_prior_runs: bool = False
    reuse_from_run_id: str | None = None

    @field_validator("reuse_from_run_id")
    @classmethod
    def _check_reuse_from_run_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if _RUN_ID_RE.match(value):
            return value
        raise ValueError(
            "compute.reuse_from_run_id must be a valid run_id "
            f"(<name-slug>-<12 hex>); got {value!r}"
        )

    @model_validator(mode="after")
    def _check_families(self) -> ComputeConfig:
        # GPU is supported on deep_learning and automl; statistical/ml are CPU work. The family key
        # is known here (unlike inside FamilyCompute), so this is where that constraint is enforced.
        for fam, fc in self.families.items():
            if fam not in ("deep_learning", "automl") and (
                fc.hardware == "gpu" or fc.gpu_type is not None
            ):
                raise ValueError(
                    f"family '{fam}' cannot use a GPU (hardware='gpu'/gpu_type set); "
                    "only the deep_learning and automl families support GPU"
                )
            if fam == "automl" and fc.runtime is not None and fc.runtime != "vertex_automl":
                raise ValueError(
                    f"family 'automl' models require runtime='vertex_automl' (got {fc.runtime!r})"
                )
            if fam != "automl" and (fc.runtime == "vertex_automl" or fc.automl_mode is not None):
                raise ValueError(
                    f"family '{fam}': runtime='vertex_automl'/automl_mode is only valid for the "
                    "'automl' family"
                )
        return self

    @model_validator(mode="after")
    def _check_gpu_fraction(self) -> ComputeConfig:
        if isinstance(self.gpu_fraction, float) and not (0.0 < self.gpu_fraction <= 1.0):
            raise ValueError("gpu_fraction must be 'auto' or a float in (0, 1]")
        if (
            self.min_workers is not None
            and self.max_workers is not None
            and self.min_workers > self.max_workers
        ):
            raise ValueError(
                f"min_workers ({self.min_workers}) cannot exceed max_workers ({self.max_workers})"
            )
        _default_gpu_machine_type(self.gpu_type, self.accelerator_count)
        if self.use_gpu and self.machine_type not in ("auto", "n2-standard-8"):
            resolve_vm_machine_type(
                "gpu",
                self.gpu_type,
                self.machine_type,
                accelerator_count=self.accelerator_count,
            )
        # Per-pool autoscaling bounds must be coherent: an explicit max cannot fall below its min
        # (an unset max defers to ray_max_nodes, checked against the pool min too). Fail at load
        # rather than at cluster-create, where a bad spec would waste a provision attempt.
        for pool, min_nodes, max_nodes in (
            ("cpu", self.ray_cpu_min_nodes, self.ray_cpu_max_nodes),
            ("gpu", self.ray_gpu_min_nodes, self.ray_gpu_max_nodes),
        ):
            resolved_max = max_nodes if max_nodes is not None else self.ray_max_nodes
            if min_nodes > resolved_max:
                raise ValueError(
                    f"ray_{pool}_min_nodes ({min_nodes}) exceeds the {pool} pool max "
                    f"({resolved_max}); lower the min or raise ray_{pool}_max_nodes/ray_max_nodes"
                )
        return self


# --- resolved per-family compute ----------------------------------------------


@dataclass(frozen=True)
class ResolvedFamilyCompute:
    """One family's effective compute after layering its override on the flat defaults (pure).

    The fully-resolved plan the DAG orchestrator acts on: ``runtime`` is where the family's job
    runs; ``spark_mode``/``spark_cluster_name`` are ``None`` unless ``runtime == "spark"``;
    ``gke_mode``/``gke_cluster_name`` apply when ``runtime == "gke"`` (or ``runtime == "ray"`` with
    ``ray_mode == "gke"``); ``ray_mode`` applies when ``runtime == "ray"``; ``automl_mode`` applies
    when ``runtime == "vertex_automl"``; ``gpu_type`` is ``None`` unless ``hardware == "gpu"``.
    Produced by `RunConfig.resolve_family_compute`.
    """

    family: str
    runtime: str
    spark_mode: str | None
    spark_cluster_name: str | None
    hardware: str
    gpu_type: str | None
    machine_type: str | None = None
    workers: int | None = None
    min_workers: int | None = None
    max_workers: int | None = None
    accelerator_count: int = 0
    gke_mode: str | None = None
    gke_cluster_name: str | None = None
    ray_mode: str | None = None
    automl_mode: str | None = None

    @property
    def vertex_machine_type(self) -> str | None:
        return self.machine_type

    @property
    def vertex_workers(self) -> int | None:
        return self.workers


default_gpu_machine_type = _default_gpu_machine_type
