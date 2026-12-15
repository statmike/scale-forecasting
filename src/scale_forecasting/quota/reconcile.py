"""Pure quota reconciliation, clamping advisor, and attachment region filters (Layer 2)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .metrics import (
    ATTACHMENT_REGION_RE,
    QUOTA_BLOCKED,
    QUOTA_CLAMPED,
    QUOTA_OK,
    QUOTA_UNKNOWN,
    QuotaDemand,
    QuotaMetric,
    QuotaReading,
)


@dataclass(frozen=True)
class QuotaOutcome:
    """One demand judged against one reading, with the bounds it leaves behind (pure).

    ``min_units`` / ``max_units`` are the bounds to *use*; ``demand`` still carries what was asked
    for, so the difference between the two is legible without reconstructing it.

    ``autoscale_viable`` is False in the one case that has no autoscaling expression at all: an
    allowance that permits exactly one node. Vertex requires ``min < max`` strictly, so a ceiling of
    one cannot be written as a range and the pool has to be created fixed-size instead. Discovered
    the hard way — a spec with ``min == max`` is rejected outright, and the resulting
    ``InvalidArgument`` was being retried as though the cloud were merely busy.

    ``advisory`` marks the one outcome that is ``QUOTA_OK`` and still worth saying out loud: a
    *shared* meter that will not cover the full fleet. Nothing is reshaped — that is what shared
    scope means — but "this region has 24 vCPUs and your cluster wants 68" is precisely the
    sentence an operator needs, and without this flag `QuotaPreflight.render` would drop it for
    being OK.
    """

    demand: QuotaDemand
    reading: QuotaReading
    status: str
    min_units: int
    max_units: int
    autoscale_viable: bool
    detail: str
    advisory: bool = False

    @property
    def clamped(self) -> bool:
        """True when the usable ceiling came out below the one the profiler asked for."""
        return self.max_units < self.demand.max_units

    @property
    def noteworthy(self) -> bool:
        """True when this outcome has something to tell a reader — anything but a clean pass."""
        return self.status != QUOTA_OK or self.advisory

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict — part of one ``job_telemetry.$.capacity.preflight`` entry."""
        return {
            "status": self.status,
            "advisory": self.advisory,
            "pool": self.demand.pool,
            "region": self.demand.region,
            "metric": self.demand.metric.console_name,
            "limit": self.reading.limit,
            "asked_min_units": self.demand.min_units,
            "asked_max_units": self.demand.max_units,
            "min_units": self.min_units,
            "max_units": self.max_units,
            "autoscale_viable": self.autoscale_viable,
            "detail": self.detail,
        }


def reconcile(demand: QuotaDemand, reading: QuotaReading) -> QuotaOutcome:
    """Judge one ask against one allowance and return the bounds to actually use (pure).

    The rules, and the asymmetry between them is the whole design:

    * **Unknown limit** → `QUOTA_UNKNOWN`, bounds untouched. Never guess.
    * **Zero** → `QUOTA_BLOCKED`. The region cannot host this pool at all.
    * **A shared metric that cannot seat the minimum** → `QUOTA_BLOCKED`. Reported, not reshaped:
      see `QuotaMetric.scope` for why a shared shortfall is not divided up automatically.
    * **Fewer units allowed than the ceiling asks** → `QUOTA_CLAMPED`, ceiling lowered to what fits.
    * **Fewer units allowed than the *floor* asks** → the floor comes down too, because a pool whose
      minimum exceeds quota does not start. This is the only circumstance in which a quota reading
      touches ``min_units``: a *generous* allowance never raises a floor, since quota is evidence
      about permission and ``min_units`` is evidence about load. An eight-node allowance does not
      mean a two-node job wants eight nodes.
    * **Otherwise** → `QUOTA_OK`.

    Finally ``min < max`` is re-established, because lowering a ceiling onto a floor produces
    exactly the malformed spec Vertex rejects. Where the ceiling has room the floor steps back one;
    where the ceiling is one node there is nowhere to step, so ``autoscale_viable`` goes False and
    the caller creates the pool fixed-size.
    """
    asked_min, asked_max = demand.min_units, demand.max_units

    if reading.limit is None:
        return QuotaOutcome(
            demand, reading, QUOTA_UNKNOWN, asked_min, asked_max, True, reading.detail
        )

    if reading.limit <= 0:
        return QuotaOutcome(
            demand,
            reading,
            QUOTA_BLOCKED,
            asked_min,
            asked_max,
            True,
            f"{demand.metric.console_name} is 0 in {demand.region}",
        )

    if demand.fixed_only:
        # A whole-cluster total, not a rate. It either fits or it does not; there is no ceiling to
        # lower, because the number is the sum of three differently-shaped pools.
        if demand.fixed > reading.limit:
            return QuotaOutcome(
                demand,
                reading,
                QUOTA_BLOCKED,
                asked_min,
                asked_max,
                True,
                f"{demand.pool} needs {demand.fixed} {demand.metric.unit} but "
                f"{demand.metric.console_name} allows {reading.limit} in {demand.region}",
            )
        return QuotaOutcome(
            demand,
            reading,
            QUOTA_OK,
            asked_min,
            asked_max,
            True,
            f"{demand.fixed}/{reading.limit} {demand.metric.unit} in {demand.region}",
        )

    allowed = demand.units_within(reading.limit)

    if allowed < 1:
        needed = demand.amount(1)
        return QuotaOutcome(
            demand,
            reading,
            QUOTA_BLOCKED,
            asked_min,
            asked_max,
            True,
            f"one {demand.pool} node needs {needed} {demand.metric.unit} but "
            f"{demand.region} allows {reading.limit}",
        )

    if demand.metric.scope == "shared":
        # Report-only, except for the one case that is not a judgement call: the floor does not fit,
        # so the create fails no matter how the shortfall would have been apportioned.
        if allowed < asked_min:
            return QuotaOutcome(
                demand,
                reading,
                QUOTA_BLOCKED,
                asked_min,
                asked_max,
                True,
                f"{demand.pool} floor of {asked_min} needs {demand.amount(asked_min)} "
                f"{demand.metric.unit} but {demand.region} allows {reading.limit}",
            )
        if allowed < asked_max:
            return QuotaOutcome(
                demand,
                reading,
                QUOTA_OK,
                asked_min,
                asked_max,
                True,
                f"{demand.metric.console_name} ({reading.limit}) is below the "
                f"{demand.amount(asked_max)} a full {demand.pool} pool would use; shared meter, "
                f"not clamped",
                advisory=True,
            )
        return QuotaOutcome(demand, reading, QUOTA_OK, asked_min, asked_max, True, reading.detail)

    if allowed >= asked_max:
        return QuotaOutcome(demand, reading, QUOTA_OK, asked_min, asked_max, True, reading.detail)

    max_units = allowed
    min_units = min(asked_min, max_units)
    autoscale_viable = max_units > 1
    if autoscale_viable and min_units >= max_units:
        min_units = max_units - 1

    detail = (
        f"{demand.metric.console_name} allows {reading.limit} in {demand.region}, so the "
        f"{demand.pool} pool tops out at {max_units} node(s) instead of {asked_max}"
    )
    if not autoscale_viable:
        detail += "; a one-node ceiling cannot be autoscaled, so the pool is fixed-size"
    elif min_units < asked_min:
        detail += f"; floor lowered {asked_min} -> {min_units} to fit"

    return QuotaOutcome(
        demand, reading, QUOTA_CLAMPED, min_units, max_units, autoscale_viable, detail
    )


# --- the advisor --------------------------------------------------------------------------------

# Multiples of the current allowance to price out in the "what would a raise buy" table. Small and
# concrete on purpose: an operator files a quota increase for a number, and 2x/4x are the numbers
# that get approved. A table running to 100x reads as a sales pitch rather than as advice.
_RAISE_MULTIPLES: tuple[int, ...] = (2, 4)

# How far above the current ceiling the "no longer throttled" width may be before it stops being
# advice. A 10,000-cell run at two cells per T4 saturates at 5,000 devices; printing "at 5000
# node(s): ~2m" beside a real allowance of 12 is not a suggestion anyone can act on, it is just a
# reminder that the work is large. Beyond this multiple the saturating width is still reported in
# the throttle line — as a fact about the run — but it is dropped from the table of asks.
_MAX_PROJECTION_MULTIPLE = 8


@dataclass(frozen=True)
class QuotaAdvice:
    """Why a run will take as long as it will, and what a quota increase would change (pure).

    The user-facing half of this module, and the reason it is not merely a guard. A clamp that
    silently succeeds leaves an operator with a run that is four times slower than it needed to be
    and no way to know that quota was the cause — the wall clock looks like the model's fault. This
    turns the throttle into a number, and then into a number someone can put on a quota request.
    """

    pool: str
    region: str
    metric: QuotaMetric
    limit: int | None
    ceiling_units: int
    saturating_units: int
    n_cells: int
    slots_per_unit: int
    seconds_per_cell: float | None
    projections: tuple[tuple[int, float | None], ...] = field(default=())
    density_note: str | None = None
    """`fleet.RuntimeResourcePlan.density_note`, carried here so it prints where it matters.

    The note explains where ``slots_per_unit`` came from when the answer is not the obvious one —
    memory holding a pool below what its cores allow, or a measured memory bound that the runtime
    will not actually enforce. It used to be logged only by the engine, minutes into a run and
    nowhere near the node count it qualifies. But the person reading the saturating width is
    sizing a quota request from it, and that number is ``n_cells / slots_per_unit`` — so the
    sentence explaining ``slots_per_unit`` belongs beside it, not in a different log.
    """

    @property
    def throttled(self) -> bool:
        """True when the fleet cannot grow wide enough to run every cell at once."""
        return self.saturating_units > self.ceiling_units > 0

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict for telemetry."""
        return {
            "pool": self.pool,
            "region": self.region,
            "metric": self.metric.console_name,
            "limit": self.limit,
            "ceiling_units": self.ceiling_units,
            "saturating_units": self.saturating_units,
            "throttled": self.throttled,
            "slots_per_unit": self.slots_per_unit,
            "density_note": self.density_note,
            "projections": [
                {"units": units, "estimated_wall_s": seconds} for units, seconds in self.projections
            ],
        }

    def render(self) -> list[str]:
        """Human-readable lines — what gets logged at plan time and on a clamp."""
        head = f"quota: {self.pool} pool in {self.region} — {self.metric.console_name}"
        limit = "unknown" if self.limit is None else str(self.limit)
        lines = [f"{head} = {limit}, usable nodes = {self.ceiling_units}"]
        if self.throttled:
            lines.append(
                f"  this run would saturate at {self.saturating_units} nodes "
                f"({self.n_cells} cells / {self.slots_per_unit} per node); the ceiling holds it "
                f"to {self.ceiling_units}"
            )
        # Printed whether or not the run is throttled: it qualifies the per-node density, and the
        # density is what turns a cell count into a node count in either case.
        if self.density_note:
            lines.append(f"  density: {self.density_note}")
        # A column of "~unknown" is not a projection table, it is three rows of noise. With nothing
        # measured, the ceiling and the throttle ratio above are the whole of what can be said.
        for units, seconds in self.projections:
            if seconds is None:
                continue
            marker = "  now" if units == self.ceiling_units else "  at "
            lines.append(f"{marker} {units:>4} node(s): ~{format_duration(seconds)}")
        return lines


def format_duration(seconds: float) -> str:
    """``4512.0`` → ``1h15m`` (pure). Coarse on purpose — these are estimates, not measurements."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"{minutes}m"
    return f"{minutes // 60}h{minutes % 60:02d}m"


def estimate_wall_seconds(
    n_cells: int, slots_per_unit: int, units: int, seconds_per_cell: float | None
) -> float | None:
    """Wall clock for ``n_cells`` at a given fleet width (pure; unmeasured → ``None``).

    ``ceil(n_cells / concurrency) x seconds_per_cell``. Deliberately the crudest possible model: it
    ignores stragglers, scheduling gaps and the cluster create, all of which make it an
    *under*-estimate of the absolute time. That is fine, because the number it exists to produce is
    a **ratio** — halve the fleet and the estimate doubles — and every one of those omissions is
    roughly constant across the widths being compared.
    """
    if seconds_per_cell is None or units <= 0 or slots_per_unit <= 0 or n_cells <= 0:
        return None
    concurrency = slots_per_unit * units
    return math.ceil(n_cells / concurrency) * seconds_per_cell


def advise(
    outcome: QuotaOutcome,
    *,
    n_cells: int,
    slots_per_unit: int,
    saturating_units: int,
    seconds_per_cell: float | None,
    density_note: str | None = None,
) -> QuotaAdvice:
    """Price the current ceiling against the alternatives it is being compared to (pure).

    The projection set is the current ceiling, then `_RAISE_MULTIPLES` of it, then — when the run is
    throttled and the width that would un-throttle it is a number anyone could actually be granted
    (`_MAX_PROJECTION_MULTIPLE`) — that width too. It is the one worth putting on a quota request,
    which is why it is singled out; it is also the one that goes absurd fastest on a large fan-out,
    which is why it is bounded.
    """
    ceiling = outcome.max_units
    widths = {ceiling}
    for multiple in _RAISE_MULTIPLES:
        widths.add(ceiling * multiple)
    if ceiling < saturating_units <= ceiling * _MAX_PROJECTION_MULTIPLE:
        widths.add(saturating_units)

    projections = tuple(
        (units, estimate_wall_seconds(n_cells, slots_per_unit, units, seconds_per_cell))
        for units in sorted(widths)
    )
    return QuotaAdvice(
        pool=outcome.demand.pool,
        region=outcome.demand.region,
        metric=outcome.demand.metric,
        limit=outcome.reading.limit,
        ceiling_units=ceiling,
        saturating_units=saturating_units,
        n_cells=n_cells,
        slots_per_unit=slots_per_unit,
        seconds_per_cell=seconds_per_cell,
        projections=projections,
        density_note=density_note,
    )


# --- the whole answer for one region --------------------------------------------------------------


@dataclass(frozen=True)
class QuotaPreflight:
    """Every outcome for one region, plus the one-line answer: may this region be attempted?

    ``blocked`` is what turns a preflight into a saved 12 minutes. A region that answers True here
    is recorded as a `capacity.HARD_CEILING` and dropped from the candidate walk **without a create
    attempt being spent on it** — the same conclusion the walk would eventually reach, reached
    before the money.
    """

    region: str
    outcomes: tuple[QuotaOutcome, ...]
    advice: tuple[QuotaAdvice, ...] = field(default=())

    @property
    def blocked(self) -> bool:
        """True when any pool cannot be placed here at all."""
        return any(outcome.status == QUOTA_BLOCKED for outcome in self.outcomes)

    @property
    def clamped(self) -> bool:
        """True when any pool's ceiling was lowered to fit."""
        return any(outcome.status == QUOTA_CLAMPED for outcome in self.outcomes)

    @property
    def block_reason(self) -> str:
        """Every blocking detail joined — the message the `HARD_CEILING` ledger entry carries."""
        return "; ".join(o.detail for o in self.outcomes if o.status == QUOTA_BLOCKED)

    def for_pool(self, pool: str) -> QuotaOutcome | None:
        """The pool-scoped outcome for ``pool``, or ``None`` when no meter covered it.

        Pool-scoped only: a shared vCPU outcome names a pool too, but it never carries adjusted
        bounds (see `QuotaMetric.scope`), so returning one to a caller asking "what should this
        pool's bounds be" would hand back the unclamped numbers as though they had been checked.
        """
        for outcome in self.outcomes:
            if outcome.demand.pool == pool and outcome.demand.metric.scope == "pool":
                return outcome
        return None

    def render(self) -> list[str]:
        """Human-readable lines for the plan output and the launch log."""
        lines: list[str] = []
        for outcome in self.outcomes:
            if outcome.noteworthy:
                lines.append(f"quota [{outcome.status}] {outcome.detail}")
        for advice in self.advice:
            lines.extend(advice.render())
        return lines

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict — one entry under ``job_telemetry.$.capacity.preflight``.

        It rides in `capacity.CapacityLedger` rather than a column of its own because it answers
        the same question the attempt list answers — why this run landed where it landed — and a
        reader should not have to join two places for the two halves of that answer.
        """
        return {
            "region": self.region,
            "blocked": self.blocked,
            "clamped": self.clamped,
            "outcomes": [o.to_dict() for o in self.outcomes],
            "advice": [a.to_dict() for a in self.advice],
        }


def attachment_region(network_attachment: str) -> str | None:
    """The region a network-attachment resource name lives in (pure; unparseable → ``None``)."""
    match = ATTACHMENT_REGION_RE.search(network_attachment)
    return match.group(1) if match else None


def regions_without_attachment(
    network_attachment: str | None, regions: list[str]
) -> dict[str, str]:
    """Candidate regions a PSC-I cluster cannot be created in, mapped to why (pure).

    **A network attachment is a regional resource, and Terraform builds exactly one.** So a config
    listing three ``ray_regions`` while `RayInfra.network_attachment` names an attachment in
    ``us-central1`` has, in fact, one usable region — the other two 404 on the attachment, and they
    do it *before* quota is ever consulted, which is why no amount of quota-reading finds them.

    Found live 2026-09-04, where a single-candidate walk against a region with no attachment churned
    for 35 minutes on a config that could never have succeeded. The check costs a regex.

    Returns ``{}`` when no attachment is configured (public or VPC-peered clusters have no such
    constraint) or when the name does not parse — an unreadable prerequisite is not evidence of a
    missing one, and blocking a launch on a failed *parse* would be the worst kind of false
    negative.
    """
    if not network_attachment:
        return {}
    home = attachment_region(network_attachment)
    if home is None:
        return {}
    return {
        region: (
            f"the PSC-I network attachment is in {home}; network attachments are regional and "
            f"there is none in {region}"
        )
        for region in regions
        if region != home
    }
