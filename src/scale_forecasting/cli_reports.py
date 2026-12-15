"""CLI formatting and emission helpers for Airflow DAGs, probes, cancel, settle, and retry."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .registry.ids import make_run_id

if TYPE_CHECKING:
    from .config_schema import RunConfig
    from .probes.cancel import CancelReport
    from .probes.reconcile import ProbeReport
    from .probes.settle import SettleReport
    from .retry_run import RetryReport


def _emit_airflow(
    cfg: RunConfig, config_uri: str, *, out_path: str | None = None, with_retry: bool = False
) -> str:
    """Render this run's Airflow DAG to a local file and return the path (offline — touches no GCP).

    The "emit" verb: resolves the run's DAG and renders it to a standalone ``dag_<run_id>.py``
    (`airflow_emit.emit_airflow_dag`) whose tasks load the config from ``config_uri`` — the same
    ``--config``/``--config-uri`` value passed in, embedded verbatim. Pass a ``gs://``
    ``--config-uri`` (a staged config, digest == run_id) to emit a DAG a Composer environment can
    run directly; a local ``--config`` path emits a DAG suitable for local parse/compile checks and
    inspection. ``out_path`` overrides the default ``./dag_<run_id>.py`` destination. Writing is the
    only side effect.

    ``with_retry`` adds the repair node (``--with-retry``), off by default so the same emit command
    keeps producing the same DAG it always has. It stays an argument here rather than a config field
    because every config field feeds the ``run_id`` digest: "repair automatically" and "repair by
    hand" must be the same run, not two.
    """
    from pathlib import Path

    from .airflow_emit import emit_airflow_dag

    run_id = make_run_id(cfg)
    source = emit_airflow_dag(cfg, config_uri, with_retry=with_retry)
    out = Path(out_path) if out_path else Path(f"dag_{run_id}.py")
    out.write_text(source, encoding="utf-8")
    return str(out)


def _print_probe_report(report: ProbeReport) -> None:
    """Print a `ProbeReport` as one compact per-family table — one job or a whole run, same shape.

    A header line (``run <id>  status=…  escalated=…  disagreement=…``) then one row per family:
    ``family · runtime · registry · native · verdict · n_done/n_expected · detail``. Written to
    stdout (not the logger) because the report *is* the ``--probe`` verb's output — it must show
    regardless of the log level — and it stays plain text (no plots, no colour) so it reads
    identically in a terminal, a notebook, or a Composer task log.
    """
    row_fmt = "  %-14s %-8s %-10s %-10s %-17s %-9s %s"
    print(
        f"run {report.run_id}  status={report.status}  "
        f"escalated={report.escalated}  disagreement={report.disagreement}"
    )
    print(row_fmt % ("family", "runtime", "registry", "native", "verdict", "done/exp", "detail"))
    for fv in report.families:
        expected = fv.n_expected if fv.n_expected is not None else "?"
        print(
            row_fmt
            % (
                fv.family,
                fv.runtime or "-",
                fv.registry_status or "-",
                fv.native_state or "-",
                fv.verdict,
                f"{fv.n_done}/{expected}",
                fv.detail or "",
            )
        )


def _print_cancel_report(report: CancelReport) -> None:
    """Print a `CancelReport` — the blast-radius preview, then (if executed) the per-family outcome.

    A no-``--force`` call is a **preview only**: it lists what *would* stop and what data is kept,
    then a "Confirm with --force" line. With ``--force`` it also prints each family's outcome and
    the run's rolled-up header status. Written to stdout (not the logger): the report *is* the
    ``--cancel`` verb's output and must show regardless of log level.

    **After executing, the headline counts what actually stopped, not what the plan intended to
    stop.** A per-engine cancel can fail — an unreachable job handle, a job that reached a terminal
    state between the plan and the call — and the per-family lines below already say "NOT
    cancelled". A headline still reporting ``n_cancellable`` contradicted the table printed three
    lines under it, which is the reading that gets believed because it comes first.
    """
    plan = report.plan
    if report.executed:
        n_stopped = sum(1 for oc in report.outcomes if oc.cancelled)
        head = (
            f"Cancelled run {report.run_id}: {n_stopped} of {plan.n_cancellable} "
            f"in-flight job(s) stopped"
        )
    else:
        head = f"Cancel run {report.run_id}: {plan.n_cancellable} in-flight job(s) will be stopped"
    print(f"{head}; partial results are RETAINED")
    row_fmt = "  %-14s %-16s %-10s %s"
    print(row_fmt % ("family", "runtime", "status", "effect"))
    for item in plan.items:
        print(row_fmt % (item.family, item.runtime or "-", item.registry_status or "-", item.note))
    if plan.ensemble_suppressed:
        print("  note: the ensemble node is suppressed because a base family is cancelled")
    if not report.executed:
        print("Confirm with --force (CLI) / confirm=True (SDK) to stop these jobs.")
        return
    print(f"actor={report.actor}  reason={report.reason or '-'}  header={report.header_status}")
    for oc in report.outcomes:
        state = "cancelled" if oc.cancelled else "NOT cancelled"
        print(f"  {oc.family:<14} {state:<14} {oc.detail}")


def _print_settle_report(report: SettleReport) -> None:
    """Print a `SettleReport` — the plan (always), then (if executed) what each row ended up as.

    The plan block is `probes.settle.format_settle_plan` verbatim rather than a second rendering of
    the same fields: a preview an operator reads before confirming, and the record of what was
    confirmed, must not be able to disagree about what the plan said.

    **After executing, the headline counts rows whose status was actually re-read as the settled
    one.** A settle UPDATE carries a terminal-status guard, so a job that finished on its own
    between the probe and the write keeps its own status and the statement silently touches
    nothing. `SettleOutcome.final_status` is the re-read truth; the headline agrees with it.
    """
    from .probes.settle import format_settle_plan

    print(format_settle_plan(report.plan))
    if not report.executed:
        print("Confirm with --force (CLI) / yes=True (SDK) to write these rows.")
        return
    n_settled = sum(1 for oc in report.outcomes if oc.settled)
    print(
        f"Settled {n_settled} of {report.plan.n_settleable} job row(s); "
        f"actor={report.actor}  reason={report.reason or '-'}"
    )
    for oc in report.outcomes:
        state = "settled" if oc.settled else "NOT settled"
        print(f"  {oc.family:<16} {state:<12} final={oc.final_status or '-':<10} {oc.detail}")
    if report.header_hint:
        print(f"  {report.header_hint}")


def _print_retry_report(report: RetryReport) -> None:
    """Print a `RetryReport` — the decision table (always), then what was launched (if executed).

    The plan block is `retry_run.format_retry_plan` verbatim, for the same reason settle prints
    `format_settle_plan` verbatim: the preview an operator read before confirming and the record of
    what they confirmed must not be two renderings that can disagree.

    A confirmed call that had nothing submittable is reported as ``executed=False`` and prints the
    plan and no launch line — that is not a failure, it is the correct answer for a run whose every
    remaining gap is a `SKIP_*`, and dressing it up as a launch would be the misleading version.
    """
    from .retry_run import format_retry_plan

    print(format_retry_plan(report.plan))
    if not report.executed:
        if report.plan.submittable:
            print("Confirm with --force (CLI) / confirm=True (SDK) to submit this repair.")
        return
    outcome = report.outcome
    launched = ", ".join(outcome.families) if outcome and outcome.families else "-"
    print(
        f"Submitted repair of run {report.run_id}: families={launched}  "
        f"actor={report.actor}  reason={report.reason or '-'}"
    )
    for family, exc in sorted((outcome.errors if outcome else {}).items()):
        print(f"  {family:<16} FAILED to launch: {exc}")


emit_airflow = _emit_airflow
print_probe_report = _print_probe_report
print_cancel_report = _print_cancel_report
print_settle_report = _print_settle_report
print_retry_report = _print_retry_report
