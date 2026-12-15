"""The closed vocabularies every probe layer speaks — states, verdicts, handles, results.

The lowest layer of this package, and it exists because all three layers above it must agree on
exactly these words. `runtimes` produces them, `reconcile` fuses them into verdicts, and `cancel`
acts on those verdicts; putting any of this in one of those modules would make the other two
import it and cycle.

Two vocabularies live here and they are deliberately distinct even where they share a spelling.
The ``NATIVE_*`` set is what a *runtime* says about a job right now. The registry literals
(`_REGISTRY_RUNNING`, `_CANCELLED`, `_TERMINAL`) are what a ``run_jobs`` row last *wrote*. Both
spell "RUNNING", and conflating them is precisely the bug this package exists to catch: a stale
registry row that still says RUNNING for a job whose runtime is long gone.

`ProbeHandle` is the coordinate blob that makes reconciliation possible at all — built at launch,
serialized under ``run_jobs.job_telemetry.$.probe_handle``, parsed back out by a reader. It stays
a pure dataclass with dict (de)serialization only, no GCP imports, so importing this module never
pulls a cloud extra.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from ..capacity import AWAITING_CAPACITY
from ..registry.time_parse import parse_ts

if TYPE_CHECKING:
    from ..settings import Settings


# --- normalized runtime states (closed set) -----------------------------------
# Every probe maps its platform-native job state into this closed set, so a reader reconciles a job
# against the registry using one vocabulary regardless of which runtime ran it. NOT_FOUND is
# distinct from FAILED (the job/cluster is gone, not failed) and from UNKNOWN (we couldn't tell).
NATIVE_RUNNING = "RUNNING"
NATIVE_SUCCEEDED = "SUCCEEDED"
NATIVE_FAILED = "FAILED"
NATIVE_NOT_FOUND = "NOT_FOUND"
NATIVE_UNKNOWN = "UNKNOWN"

# Registry-side status literals — deliberately kept distinct from the normalized runtime-state
# vocabulary above (they share the "RUNNING" spelling but mean different things: a registry row's
# last-written status vs. a live native reading). `_TERMINAL` is a local dup of
# `sdk._TERMINAL_STATUSES` kept here to avoid an import cycle (probes is imported low, sdk high). A
# family in one of these is trusted outright — its work is done, so it is never escalated. CANCELLED
# is a terminal literal too (a stopped job is done): it short-circuits the probe and makes a
# re-cancel of an already-cancelled job a no-op.
_REGISTRY_RUNNING = "RUNNING"
_CANCELLED = "CANCELLED"
_TERMINAL = frozenset({"COMPLETED", "FAILED", "PARTIAL", _CANCELLED})
# A local dup of `registry.rows.EMITTED`, kept here for the same reason `_TERMINAL` dups
# `sdk._TERMINAL_STATUSES`: probes is imported low and registry high. The status means a job id was
# handed out by `launch_plan.stage_run` to be run by somebody who is not the launcher. It is
# non-terminal, so it *is* escalated to its runtime — which is the point, since the only question
# worth asking about such a row is whether the command was ever actually run.
_EMITTED = "EMITTED"

# `capacity.AWAITING_CAPACITY` is re-exported here so the three probe layers can name it without
# each importing the capacity module. It is the one non-terminal status that must **not** be
# escalated to a runtime: a family waiting between capacity attempts has no runtime job yet *by
# definition*, so probing it would 404 and the reconciler would have to guess. The registry already
# knows the exact answer — which is the distinction this package exists to draw.
_AWAITING_CAPACITY = AWAITING_CAPACITY

# --- reconciled verdicts (closed set) -----------------------------------------
# One verdict per family after fusing registry status + landed artifacts + (only when the family was
# escalated) the live native reading. When the native truth contradicts the registry, the verdict
# also carries a `disagreement` flag so a reader can surface exactly the rows that need attention.
VERDICT_TRUST_REGISTRY = "TRUST_REGISTRY"  # terminal / never-probed: registry is authoritative
VERDICT_RUNNING = "RUNNING_CONFIRMED"  # runtime confirms the job is still live
VERDICT_STALE_REGISTRY = "STALE_REGISTRY"  # runtime is terminal but the registry never caught up
VERDICT_LIKELY_COMPLETED = "LIKELY_COMPLETED"  # job gone + expected artifacts all landed
VERDICT_LOST = "LOST"  # job gone with artifacts missing / denominator unknown
VERDICT_ABANDONED_WAIT = "ABANDONED_WAIT"  # AWAITING_CAPACITY long past any walk's own budget
VERDICT_UNKNOWN = "UNKNOWN"  # couldn't tell (no handle, or the probe itself degraded)

# --- failure_reason tokens the settle verb writes ------------------------------
# `run_jobs.failure_reason` is the short machine-readable why behind a FAILED row (see
# `registry.params`), and `capacity.CAPACITY_EXHAUSTED` was its first token. These two are the
# settle verb's: a row that goes FAILED because the *runtime* said so, and one that goes FAILED
# because the runtime job vanished with its work unfinished. They are spelled apart from an
# ordinary FAILED on purpose — a row settled from outside the process that ran it was never
# written by that process's own handler, and an operator reading the registry a week later should
# be able to filter for exactly that.
RUNTIME_FAILED = "RUNTIME_FAILED"  # the runtime reported FAILED; the registry never caught up
RUNTIME_LOST = "RUNTIME_LOST"  # the runtime job is gone with its artifacts incomplete
# The third: a capacity walk that nobody is walking any more. Spelled apart from
# `capacity.CAPACITY_EXHAUSTED` because the two facts are different and the difference is
# actionable. EXHAUSTED means the policy did its job and ran out of candidates — raise
# `max_attempts`, add a region, or accept the region has no room. ABANDONED means the *driver*
# went away mid-walk (Ctrl-C, a closed shell, a restarted kernel) and nothing was ever asked for
# again — the run tells you nothing about whether capacity existed.
CAPACITY_ABANDONED = "CAPACITY_ABANDONED"  # the walk stopped being walked; no verdict was reached
# The fourth: the emitted command nobody ran. `launch_plan.stage_run` files an `_EMITTED` row for
# every job id it hands out, so the attempt counter can see a launch the launcher will never make
# (`registry.rows.EMITTED`). When the platform confirms that id was never created, the row is a
# phantom and this is what it settles as. Spelled apart from ``RUNTIME_LOST`` because the two facts
# are opposites: LOST means a job ran and vanished with work unfinished — go look for what happened
# to it. NEVER_LAUNCHED means nothing ever ran, and there is nothing to look for.
NEVER_LAUNCHED = "NEVER_LAUNCHED"  # a staged command that was emitted and never executed


@dataclass(frozen=True)
class ProbeHandle:
    """The runtime coordinates for one family's job — the write-blob and read-parse shared type.

    ``native_id`` is the platform-native id (a Serverless ``batch_id``, a Ray ``submission_id``, a
    Dataproc *cluster* job's server-assigned id, or a BigQuery job-id prefix); it is ``""`` when the
    real id isn't known yet (a cluster job pre-stamp-back). ``region`` is where the job runs.
    ``id_kind`` is ``"prefix"`` for BigQuery (whose jobs share a deterministic id prefix) and
    ``"exact"`` otherwise; it is carried on the persisted blob so a reader (and the P5 cancel path)
    can tell a prefix match from an exact id without re-deriving it per runtime. ``spark_mode``
    (``"serverless"`` | ``"cluster"``) is set for Spark only; ``resource_name`` (the Ray persistent-
    resource path) for Ray only. ``created_at`` is *not* a persisted coordinate — it is hydrated
    from the job row at read time (`from_job_row`) purely to lower-bound the BigQuery history scan;
    it is excluded from `to_blob` and is ``None`` for non-BQ handles and pre-feature rows.
    """

    runtime: str
    native_id: str
    region: str
    id_kind: str = "exact"
    spark_mode: str | None = None
    resource_name: str | None = None
    created_at: Any = None

    def to_blob(self) -> dict[str, Any]:
        """The compact dict stored under ``run_jobs.job_telemetry.$.probe_handle``.

        Omits the runtime-specific fields (``spark_mode``/``resource_name``) when unset so a handle
        carries only the coordinates its runtime actually has.
        """
        blob: dict[str, Any] = {
            "runtime": self.runtime,
            "native_id": self.native_id,
            "region": self.region,
            "id_kind": self.id_kind,
        }
        if self.spark_mode is not None:
            blob["spark_mode"] = self.spark_mode
        if self.resource_name is not None:
            blob["resource_name"] = self.resource_name
        return blob

    @classmethod
    def from_job_row(cls, row: dict[str, Any]) -> ProbeHandle | None:
        """Parse the handle out of a ``v_run_jobs`` row, or ``None`` when there isn't a usable one.

        ``row["probe_handle"]`` is the ``JSON_QUERY`` string the view projects (or an already-parsed
        dict); ``None`` (a pre-feature run) or a malformed/incomplete blob returns ``None`` so a
        reader degrades to registry-only rather than raising.
        """
        raw = row.get("probe_handle")
        if not raw:
            return None
        try:
            blob = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(blob, dict):
                return None
            return cls(
                runtime=blob["runtime"],
                native_id=blob["native_id"],
                region=blob["region"],
                id_kind=blob.get("id_kind", "exact"),
                spark_mode=blob.get("spark_mode"),
                resource_name=blob.get("resource_name"),
                # Hydrated from the row (not the blob) to bound the BigQuery job-history scan.
                created_at=row.get("started_at") or row.get("created_at"),
            )
        except (KeyError, TypeError, ValueError):
            return None


@dataclass(frozen=True)
class ProbeResult:
    """One runtime's live answer for a job: the normalized state + whether it still exists.

    ``native_state`` is one of the closed ``NATIVE_*`` set. ``exists`` is ``False`` only for
    ``NATIVE_NOT_FOUND`` (the job / cluster is gone) — a reader uses it to tell "torn down" apart
    from "failed". ``detail`` is a short human reason (a status message, or — when a probe
    degrades — a one-line ``Type: message`` summary of the swallowed exception, via
    `runtimes._short_detail`). ``telemetry`` carries any extra fields the
    probe cheaply gathered (Dataproc batch usage, statement counts); it is always a plain JSON-able
    dict, empty when the probe has nothing to add.
    """

    native_state: str
    exists: bool
    detail: str = ""
    telemetry: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CancelResult:
    """One runtime's answer to a *cancel* request for a job — the write-boundary evidence.

    ``stopped`` is ``True`` when the runtime accepted the stop (the job was live and is now being
    torn down). ``already_gone`` is ``True`` when there was nothing to stop — the batch/job/cluster
    was already ``NotFound`` (a Ray cluster GC'd on completion is the common case), which the caller
    treats as an effective cancel (the job is not running). Either flag ``True`` means the registry
    row may be finalized to ``CANCELLED``; when *both* are ``False`` the stop genuinely failed
    (permission denied, timeout) and the caller leaves the registry as-is and reports honestly.
    ``detail`` is a short human reason (a permission hint, a NotFound note, or a
    `runtimes._short_detail` of the swallowed exception). Like `check`, cancel is advisory: it never
    raises.
    """

    stopped: bool
    already_gone: bool
    detail: str = ""
    already_completed: bool = False
    already_failed: bool = False


@dataclass(frozen=True)
class FamilyVerdict:
    """Reconciled truth for one family: registry state versus live runtime state.

    Lives in ``probes.vocabulary`` so ``review.progress`` and ``probes.reconcile``
    share the verdict contract without forming an import cycle.
    """

    family: str
    runtime: str | None
    registry_status: str | None
    native_state: str | None
    exists: bool | None
    verdict: str
    disagreement: bool
    n_done: int
    n_expected: int | None
    detail: str
    telemetry: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProbeReport:
    """Reconciled snapshot for a run: header status plus one verdict per family."""

    run_id: str
    status: str | None
    escalated: bool
    families: tuple[FamilyVerdict, ...]
    disagreement: bool


class RuntimeProbe(Protocol):
    """Read (and, on request, stop) one family's runtime job from its `ProbeHandle`.

    ``name`` is the ``runtime`` key. ``check`` maps the platform-native job state into the closed
    ``NATIVE_*`` set and never raises: a probe is advisory, so any error (auth, timeout, a torn-down
    cluster the native call chokes on) degrades to ``ProbeResult(NATIVE_UNKNOWN, exists=True, ...)``
    rather than propagating. ``cancel`` issues the runtime's stop and returns a `CancelResult`; it
    likewise never raises (a failed stop is reported, not thrown).
    """

    name: str

    def check(self, handle: ProbeHandle, *, settings: Settings) -> ProbeResult: ...

    def cancel(self, handle: ProbeHandle, *, settings: Settings) -> CancelResult: ...


_parse_ts = parse_ts

AWAITING_CAPACITY = _AWAITING_CAPACITY

CANCELLED = _CANCELLED

EMITTED = _EMITTED

REGISTRY_RUNNING = _REGISTRY_RUNNING

TERMINAL = _TERMINAL
