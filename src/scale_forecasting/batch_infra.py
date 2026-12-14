"""The resolved Dataproc deployment envelope — what infrastructure a run has to work with.

`BatchInfra` is the frozen answer to "where does code go, what image runs it, as whom, on which
subnet" — resolved once from ``SF_*`` environment (parity with `Settings`) or from a
``terraform output -json`` map, then passed down unchanged.

**It is deliberately not part of `submit`.** Most of what consults it never submits a serverless
batch: the Dataproc-*cluster* path reads the packed-venv archive and GPU image URIs off it,
`commands` renders a portable ``gcloud`` line from it, `compute_fallback` inspects it to decide
whether a runtime is even reachable, and `main` threads it through every family launch. Living in
the submitter made it look like a submitter detail; it is the deployment's shape.

`serverless_dep_properties` lives here for the same reason — it is the one place the two dependency
envelopes (shared runtime image vs. packed-venv archive) are spelled out, and both the real submit
and the printed ``gcloud`` command read it, so they cannot disagree about how deps arrive.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .errors import ConfigError

# Batch-submission infra env vars (beyond the SF_* identity Settings resolves). Kept together so the
# docstring, resolve(), and any tooling agree.
_ENV_CODE_BUCKET = "SF_CODE_BUCKET"
_ENV_CONTAINER_IMAGE = "SF_CONTAINER_IMAGE"
_ENV_COMPUTE_SA = "SF_COMPUTE_SA"
_ENV_SUBNETWORK = "SF_SUBNETWORK_URI"

# Optional: the packed-venv archive URI (gs://…/envs/<hash>.tar.gz). The Dataproc-cluster runtime's
# dependency-delivery mechanism — clusters can't use the custom container, so a cluster job attaches
# this archive instead (see cluster_deps). Unset for serverless/Ray-only deployments.
_ENV_VENV_ARCHIVE = "SF_VENV_ARCHIVE"

# Optional: the custom GPU cluster image URI (a Compute image with the NVIDIA driver pre-baked,
# built from the same 2.2 line). GPU Dataproc *clusters* boot from it so the driver is already
# present at create time instead of being compiled on every node. Unset → GPU clusters install the
# driver at create via the stock init action (the fallback). CPU clusters, serverless, Ray ignore.
_ENV_GPU_IMAGE = "SF_GPU_IMAGE"

# Optional: standing GKE cluster name for `runtime == "gke"` or `ray_mode == "gke"` when
# `compute.gke_cluster_name` is unset. Unset → GKE submitter provisions an ephemeral cluster per run
# (or shared cluster across families) and tears it down in `finally`.
_ENV_GKE_CLUSTER = "SF_GKE_CLUSTER"

_DEFAULT_RUNTIME_VERSION = "2.2"

# How a Dataproc SERVERLESS batch gets its dependencies. Two envelopes around the *same* locked
# environment:
#   "container"   (default) — the shared runtime image. Nothing installs at launch, and the batch's
#                             Python is ours regardless of which Python the runtime version ships.
#   "packed_venv"           — the self-contained venv archive the Dataproc-*cluster* path uses,
#                             attached via ``spark.archives``. Lets a deployment with no Artifact
#                             Registry run Spark, at the cost of a per-node fetch of the archive.
#
# This is deployment infrastructure, NOT a run parameter, so it lives on `BatchInfra` (env-resolved,
# like the archive URI itself) and deliberately not in `ComputeConfig`: both envelopes deliver the
# byte-identical uv.lock environment, so the science of a run is the same either way, and folding
# the choice into the config would fold it into the ``run_id`` — making one experiment two runs.
# ``compute.spark_deps`` stays what it has always been: the Dataproc-*cluster* knob.
#
# ⚠️ ``packed_venv`` on serverless is UNPROVEN and is the reason this switch exists. Job archives are
# localized to the *executors'* working dirs; whether the serverless *driver* gets one is the open
# question (on a cluster it does not — see ``cluster_deps._VENV_DIR``, where an init action
# lands the venv at an absolute path instead, a fix serverless has no equivalent of). Default stays
# "container" until a live batch says otherwise.
_ENV_SERVERLESS_DEPS = "SF_SERVERLESS_DEPS"
_SERVERLESS_DEPS_CONTAINER = "container"
_SERVERLESS_DEPS_PACKED_VENV = "packed_venv"

# Where ``spark.archives``' ``#env`` fragment unpacks, and the interpreter inside it — relative to
# the working directory Spark localizes into.
_VENV_UNPACK_DIR = "env"
_VENV_ARCHIVE_PYTHON = f"./{_VENV_UNPACK_DIR}/bin/python"

# Batch max-runtime cap (``ExecutionConfig.ttl``). Dataproc Serverless applies a DEFAULT ttl of 4h
# when none is set — which silently CANCELS a longer-running batch mid-flight (a full 100k explode
# run can exceed 4h, and the cancel kills it before it writes its run_registry summary row, so the
# efficiency views render blank). We set an explicit, generous 24h so a full-scale run finishes on
# its own. Override per-submit with ``--ttl``. This bounds the batch's lifetime, NOT the client wait
# (that's ``batch_job_wait_seconds`` below): a serverless batch bills only for what it uses, so a
# high ceiling costs nothing extra — it just stops the platform from guillotining a healthy long
# run.
_DEFAULT_TTL_SECONDS = 86400

# Cluster lifetime bounds (``LifecycleConfig``), the *cluster* analog of the batch ttl above — and
# needed for a different reason. A batch is guillotined by a platform default; a cluster has no
# default at all, so the only thing that has ever deleted one of ours is the ``finally`` in
# `cluster_submit.submit_cluster_job` / `shared_clusters.shared_spark_cluster`. A ``finally`` does
# not survive the process being killed, and we have already watched that happen: a notebook hit its
# deadline mid-wait and was killed between "batch succeeded" and "header closed". That run was on
# Serverless so nothing leaked; the same kill on the cluster path leaks a whole cluster, billing
# indefinitely, with nothing left running that knows to reclaim it.
#
# Two bounds, because they catch different failures. **Idle** reclaims the orphan quickly: a cluster
# with no YARN application is either finished or abandoned. **Max age** is the absolute wall for the
# case where something *is* running and wrong (a wedged job keeps the cluster non-idle forever).
# Both are ceilings, not schedules — when teardown works they never fire and cost nothing.
#
# 30 min of idle is well clear of the gap between create and first submit (staging + submit is
# minutes) while still reclaiming an orphan the same hour. 24 h of max age matches the batch ttl
# above for the same reason it was chosen there: a full-scale run must finish on its own.
# Override with ``SF_CLUSTER_IDLE_TTL`` / ``SF_CLUSTER_MAX_AGE``; 0 disables either bound, which is
# the escape hatch for someone deliberately holding a cluster open.
_ENV_CLUSTER_IDLE_TTL = "SF_CLUSTER_IDLE_TTL"
_ENV_CLUSTER_MAX_AGE = "SF_CLUSTER_MAX_AGE"
_DEFAULT_CLUSTER_IDLE_TTL_SECONDS = 1800
_DEFAULT_CLUSTER_MAX_AGE_SECONDS = 86400

# How long a submitted job may write nothing at all before the submitter stops waiting and cancels
# it. The third bound in this file and the only one that watches *progress* rather than the clock:
# the two above ask "has this lived too long", and a run that is genuinely stuck has not.
#
# It exists because the ceilings above are useless against the failure they would otherwise have to
# catch. A batch that churns executors it cannot start burns fleet at full rate while producing
# nothing, and the only thing that would eventually stop it is a 24 h ttl set deliberately high so a
# healthy 100k run survives. Waiting a day to find out is not a bound. Zero rows written is the
# signal that separates the two cases, because a healthy run of any size writes its first metadata
# row as soon as its first cell finishes.
#
# 45 minutes is chosen against what has to happen before that first row: create or provision, unpack
# the environment, read the source, fit one cell. The slowest of those observed — a GPU cluster
# create with a driver init action — is around 20 minutes, and the longest whole *successful* GPU
# smoke was 28. Doubling the create leaves generous room for a cold day without letting a genuinely
# dead run bill for an hour. Override with ``SF_STALL_GRACE_S``; 0 disables the watchdog.
_ENV_STALL_GRACE = "SF_STALL_GRACE_S"
_DEFAULT_STALL_GRACE_SECONDS = 2700

# How long the submitter blocks on a job before it stops waiting — one per runtime. The fourth and
# fifth entries here, and the only ones that are not safety bounds at all: they are patience
# settings, and they are written down at length because getting that distinction wrong has already
# cost a run.
#
# On 2026-09-13 a GPU cluster job was killed two hours in, with 1,941 of 3,000 cells landed and the
# fit proceeding normally. Nothing was wrong with it. The submitter's wait simply expired against a
# hard-coded 2 h, and because teardown lives in a ``finally``, giving up on watching the job also
# deleted the cluster underneath it. The run was lost to its own launcher.
#
# The mistake worth naming is the reasoning that put 2 h there: it read as a cost bound, and it is
# not one. Nothing about how long the client blocks changes what the job bills — the three bounds
# above are what do that, and between them they cover every way a job can outlive its usefulness. A
# cluster with nothing running is reclaimed by the idle ttl. Anything wedged writes no cells and is
# cancelled by the stall watchdog. Whatever survives both is killed by max age, or by the batch
# ttl. A short client wait adds nothing to that; it only converts long runs into lost ones.
#
# So both defaults match the wall that actually ends the job — the cluster's max age, the batch's
# ttl — on the principle of waiting exactly as long as the thing is allowed to exist, and letting
# the bounds that know something be the ones that end it.
#
# Serverless was never as exposed as the cluster path, because a client wait expiring there
# destroys nothing: the batch runs on under its own ttl. What it loses is the telemetry stamp and
# an honest exit code, so a healthy 100k run reports as a failure to whatever launched it. Same
# reasoning, milder symptom, same fix. ``--wait-timeout`` still overrides per submit.
_ENV_CLUSTER_JOB_WAIT = "SF_CLUSTER_JOB_WAIT_S"
_DEFAULT_CLUSTER_JOB_WAIT_SECONDS = 86400
_ENV_BATCH_JOB_WAIT = "SF_BATCH_JOB_WAIT_S"
_DEFAULT_BATCH_JOB_WAIT_SECONDS = 86400


def _env_seconds(name: str, default: int) -> int:
    """Read a non-negative integer seconds value from ``name``, else ``default``.

    Raises rather than falling back on a malformed value: a typo'd ceiling that silently reverts to
    the default is the kind of thing nobody notices until a cluster outlives a weekend.
    """
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        seconds = int(raw)
    except ValueError:
        raise ConfigError(f"{name}={raw!r} is not an integer number of seconds") from None
    if seconds < 0:
        raise ConfigError(f"{name}={raw!r} must be >= 0 (0 disables the bound)")
    return seconds


@dataclass(frozen=True)
class BatchInfra:
    """Dataproc-batch infra identity — what submitting a batch needs beyond `Settings`.

    Resolved from ``SF_*`` env (parity with ``Settings``) or ``terraform output``. Frozen and
    passed down so a run's batch targets the resolved infra.
    """

    code_bucket: str  # bucket the package zip + launcher + config JSON are staged to
    container_image: str  # full runtime image incl. tag
    compute_sa: str  # runtime SA the batch runs as (scale-forecasting-compute)
    subnetwork_uri: str  # subnet with Private Google Access + internal-ingress firewall
    runtime_version: str = _DEFAULT_RUNTIME_VERSION
    ttl_seconds: int = _DEFAULT_TTL_SECONDS  # batch max-runtime cap; > default 4h so 100k finishes
    # Packed-venv archive URI for the Dataproc-*cluster* path (clusters can't use the container).
    # Optional: only cluster families with spark_deps="packed_venv" need it; serverless/Ray ignore.
    venv_archive_uri: str | None = None
    # Custom GPU cluster image URI (NVIDIA driver pre-baked). Optional: only GPU cluster families
    # use it; when unset a GPU cluster installs the driver at create. CPU/serverless/Ray ignore it.
    gpu_image_uri: str | None = None
    # Which envelope delivers deps to a SERVERLESS batch — see `_ENV_SERVERLESS_DEPS`. Clusters and
    # Ray ignore it (they have exactly one mechanism each).
    serverless_deps: str = _SERVERLESS_DEPS_CONTAINER
    # Server-side lifetime bounds for a Dataproc CLUSTER we create — see the block above. Serverless
    # (which has `ttl_seconds`) and Ray ignore them. 0 disables a bound.
    cluster_idle_ttl_seconds: int = _DEFAULT_CLUSTER_IDLE_TTL_SECONDS
    cluster_max_age_seconds: int = _DEFAULT_CLUSTER_MAX_AGE_SECONDS
    # How long a job may write no cells before the submitter cancels it — see the block above.
    stall_grace_seconds: int = _DEFAULT_STALL_GRACE_SECONDS
    # How long the submitter blocks on a job — patience, not a cost bound. See above.
    cluster_job_wait_seconds: int = _DEFAULT_CLUSTER_JOB_WAIT_SECONDS
    batch_job_wait_seconds: int = _DEFAULT_BATCH_JOB_WAIT_SECONDS
    # Optional standing GKE cluster name (resolved from `SF_GKE_CLUSTER` or `gke_cluster_name`).
    gke_cluster_name: str | None = None

    @classmethod
    def resolve(cls) -> BatchInfra:
        """Build from the ``SF_*`` batch-infra environment; raise naming the first missing var.

        ``SF_CONTAINER_IMAGE`` is required for the default ``container`` envelope and *not* required
        under ``SF_SERVERLESS_DEPS=packed_venv`` — a deployment that delivers deps by archive has no
        Artifact Registry to name, which is the point of the switch.
        """
        serverless_deps = os.environ.get(_ENV_SERVERLESS_DEPS) or _SERVERLESS_DEPS_CONTAINER
        if serverless_deps not in {_SERVERLESS_DEPS_CONTAINER, _SERVERLESS_DEPS_PACKED_VENV}:
            raise ConfigError(
                f"invalid {_ENV_SERVERLESS_DEPS}={serverless_deps!r}; "
                f"expected {_SERVERLESS_DEPS_CONTAINER!r} or {_SERVERLESS_DEPS_PACKED_VENV!r}"
            )
        required = {
            "code_bucket": _ENV_CODE_BUCKET,
            "compute_sa": _ENV_COMPUTE_SA,
            "subnetwork_uri": _ENV_SUBNETWORK,
        }
        if serverless_deps == _SERVERLESS_DEPS_CONTAINER:
            required["container_image"] = _ENV_CONTAINER_IMAGE
        values: dict[str, str] = {"container_image": os.environ.get(_ENV_CONTAINER_IMAGE) or ""}
        for field_name, env_name in required.items():
            raw = os.environ.get(env_name)
            if not raw:
                raise ConfigError(
                    f"missing required environment variable {env_name} "
                    f"(set it, or use BatchInfra.from_terraform_outputs for local dev)"
                )
            values[field_name] = raw
        return cls(
            code_bucket=values["code_bucket"],
            container_image=values["container_image"],
            compute_sa=values["compute_sa"],
            subnetwork_uri=values["subnetwork_uri"],
            runtime_version=os.environ.get("SF_RUNTIME_VERSION") or _DEFAULT_RUNTIME_VERSION,
            venv_archive_uri=os.environ.get(_ENV_VENV_ARCHIVE) or None,
            gpu_image_uri=os.environ.get(_ENV_GPU_IMAGE) or None,
            serverless_deps=serverless_deps,
            cluster_idle_ttl_seconds=_env_seconds(
                _ENV_CLUSTER_IDLE_TTL, _DEFAULT_CLUSTER_IDLE_TTL_SECONDS
            ),
            cluster_max_age_seconds=_env_seconds(
                _ENV_CLUSTER_MAX_AGE, _DEFAULT_CLUSTER_MAX_AGE_SECONDS
            ),
            stall_grace_seconds=_env_seconds(_ENV_STALL_GRACE, _DEFAULT_STALL_GRACE_SECONDS),
            cluster_job_wait_seconds=_env_seconds(
                _ENV_CLUSTER_JOB_WAIT, _DEFAULT_CLUSTER_JOB_WAIT_SECONDS
            ),
            batch_job_wait_seconds=_env_seconds(
                _ENV_BATCH_JOB_WAIT, _DEFAULT_BATCH_JOB_WAIT_SECONDS
            ),
            gke_cluster_name=os.environ.get(_ENV_GKE_CLUSTER) or None,
        )

    @classmethod
    def from_terraform_outputs(
        cls, outputs: dict[str, str], image_tag: str = "latest"
    ) -> BatchInfra:
        """Build from a ``terraform output -json`` value map (local dev/tests).

        Reads the keys the ``terraform/main`` stage emits — ``code_bucket``, ``runtime_image_repo``
        (a base path; ``image_tag`` is appended), ``compute_sa``, ``subnetwork_uri``, the optional
        ``venv_archive_uri`` (the packed-venv archive for the cluster path), the optional
        ``gpu_image_uri`` (the pre-baked GPU cluster image), and the optional ``gke_cluster_name``.
        """
        try:
            return cls(
                code_bucket=outputs["code_bucket"],
                container_image=f"{outputs['runtime_image_repo']}:{image_tag}",
                compute_sa=outputs["compute_sa"],
                subnetwork_uri=outputs["subnetwork_uri"],
                venv_archive_uri=outputs.get("venv_archive_uri") or None,
                gpu_image_uri=outputs.get("gpu_image_uri") or None,
                gke_cluster_name=outputs.get("gke_cluster_name") or None,
            )
        except KeyError as exc:
            raise ConfigError(f"terraform outputs missing key: {exc.args[0]}") from exc


def serverless_dep_properties(infra: BatchInfra) -> tuple[str, dict[str, str]]:
    """Resolve serverless dependency delivery → ``(container_image, extra properties)`` (pure).

    The one place the two envelopes are spelled out, shared by `build_batch` and the ``gcloud``
    emitter so the submitted batch and the printed command can't disagree about how deps arrive:

    - ``container`` (default) — the image, no properties.
    - ``packed_venv`` — no image, and three properties: ``spark.archives`` attaches the
      self-contained venv archive under ``#env``, and ``PYSPARK_PYTHON`` is repointed at the
      interpreter inside it for **both** sides (``spark.dataproc.driverEnv.*`` for the driver,
      ``spark.executorEnv.*`` for the executors — the driver-side prefix is Dataproc-specific).

    Raises `ConfigError` on an unknown mode, and on ``packed_venv`` with no archive URI resolved:
    a batch submitted without either envelope would run against the stock runtime's Python and fail
    deep inside a model fit, long after the point where the mistake was fixable.
    """
    if infra.serverless_deps == _SERVERLESS_DEPS_CONTAINER:
        return infra.container_image, {}
    if infra.serverless_deps != _SERVERLESS_DEPS_PACKED_VENV:
        raise ConfigError(
            f"unknown {_ENV_SERVERLESS_DEPS}={infra.serverless_deps!r}; expected "
            f"{_SERVERLESS_DEPS_CONTAINER!r} or {_SERVERLESS_DEPS_PACKED_VENV!r}"
        )
    if not infra.venv_archive_uri:
        raise ConfigError(
            f"{_ENV_SERVERLESS_DEPS}={_SERVERLESS_DEPS_PACKED_VENV!r} needs the packed-venv "
            f"archive; set {_ENV_VENV_ARCHIVE} (terraform output venv_archive_uri)"
        )
    return "", {
        "spark.archives": f"{infra.venv_archive_uri}#{_VENV_UNPACK_DIR}",
        "spark.dataproc.driverEnv.PYSPARK_PYTHON": _VENV_ARCHIVE_PYTHON,
        "spark.executorEnv.PYSPARK_PYTHON": _VENV_ARCHIVE_PYTHON,
    }


DEFAULT_TTL_SECONDS = _DEFAULT_TTL_SECONDS

ENV_VENV_ARCHIVE = _ENV_VENV_ARCHIVE
