"""Command-line interface for ``python -m scale_forecasting.main``."""

from __future__ import annotations

import sys
from typing import Any

from . import launch_plan
from .cli_reports import (
    emit_airflow as _emit_airflow,
)
from .cli_reports import (
    print_cancel_report as _print_cancel_report,
)
from .cli_reports import (
    print_probe_report as _print_probe_report,
)
from .cli_reports import (
    print_retry_report as _print_retry_report,
)
from .cli_reports import (
    print_settle_report as _print_settle_report,
)
from .errors import get_logger
from .orchestrator import run
from .registry.ids import make_run_id

_log = get_logger(__name__)


def _main(
    argv: list[str] | None = None,
    *,
    run_fn: Any = None,
    emit_airflow_fn: Any = None,
    print_probe_report_fn: Any = None,
    print_cancel_report_fn: Any = None,
    print_settle_report_fn: Any = None,
    print_retry_report_fn: Any = None,
) -> None:
    """CLI: ``main (--config …|--config-uri …|--run-id …) [--dry-run|--stage-only|--probe|…]``."""
    import argparse

    from .config import load_config_uri
    from .errors import configure_cli_logging, require_extra

    configure_cli_logging()

    p = argparse.ArgumentParser(prog="main", description="Run a forecast (Spark + BigQuery).")
    # Where the config comes from. A local path (--config, the interactive UX), a gs:// URI
    # (--config-uri, what the emitted portable "main" command references — the staged config, digest
    # == run_id), or the registry itself (--run-id, for an operator who inherited a broken run and
    # has its id but not its file). Exactly one is required. They are three ways to *obtain* the
    # config, not three ways to run: every verb below plans from a config either way.
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", help="path to the run config JSON")
    src.add_argument("--config-uri", help="gs:// (or local) URI of a staged run config JSON")
    src.add_argument(
        "--run-id",
        help="read the config back out of an existing run's registry header (with --retry)",
    )
    src.add_argument(
        "--auto",
        action="store_true",
        help=(
            "synthesize a glass-box RunConfig via the Auto-Forecaster "
            "(tier=first_light|wide_field|deep_sky|deep_field)"
        ),
    )
    p.add_argument(
        "--table",
        default="source_series_wide_native",
        help="with --auto: BigQuery source table or local CSV/Parquet path",
    )
    p.add_argument(
        "--benchmark",
        default=None,
        help="with --auto: synthetic DGP benchmark name (e.g. dgp_01_smooth_seasonal)",
    )
    p.add_argument(
        "--horizon",
        type=int,
        default=14,
        help="with --auto: forecast horizon H in native frequency steps (default: 14)",
    )
    p.add_argument(
        "--tier",
        default="wide_field",
        choices=[
            "first_light",
            "wide_field",
            "deep_sky",
            "deep_field",
            "glimpse",
            "starlight",
            "survey",
        ],
        help="with --auto: observational exposure tier (default: wide_field)",
    )
    p.add_argument(
        "--where",
        default="auto",
        choices=["auto", "local", "bigquery", "cloud_cpu", "cloud_all"],
        help="with --auto: execution sandbox envelope (default: auto)",
    )
    p.add_argument(
        "--goal",
        default="accuracy",
        choices=["accuracy", "probabilistic", "service_level", "fast"],
        help="with --auto: optimization objective (default: accuracy)",
    )
    p.add_argument(
        "--autofocus",
        action="store_true",
        help=(
            "with --auto: enable bounded iterative autofocus refinement "
            "(default max_autofocus_passes=1)"
        ),
    )
    p.add_argument(
        "--autofocus-mode",
        default="dag",
        choices=["dag", "linear"],
        help="with --auto --autofocus: multi-branch 'dag' or single-path 'linear' (default: dag)",
    )
    p.add_argument(
        "--max-passes",
        type=int,
        default=None,
        help="with --auto --autofocus: maximum total passes including Pass 1 (e.g. 3)",
    )
    p.add_argument(
        "--max-autofocus-passes",
        type=int,
        default=1,
        help="with --auto --autofocus: maximum refinement passes after Pass 1 (default: 1)",
    )
    p.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="with --auto: optional hard wall-clock budget in minutes",
    )
    p.add_argument(
        "--max-wall-clock-minutes",
        type=float,
        default=None,
        help="with --auto: optional hard wall-clock budget in minutes",
    )
    p.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help="with --auto: optional cloud spend ceiling in USD",
    )
    p.add_argument(
        "--decision-metric",
        default=None,
        help="with --auto: pin a specific decision metric (e.g. wape, mase, rmse)",
    )
    p.add_argument(
        "--n-folds",
        type=int,
        default=None,
        help="with --auto: pin expanding-window backtest fold count",
    )
    p.add_argument(
        "--baselines",
        default="auto",
        help="with --auto: baseline anchor policy ('auto', 'none', or comma-separated models)",
    )
    p.add_argument(
        "--holidays",
        default=None,
        help="with --auto: comma-separated ISO country codes for holiday features (e.g. US,GB)",
    )
    p.add_argument(
        "--allowed-families",
        default=None,
        help="with --auto: comma-separated model families to allow (e.g. statistical,ml)",
    )
    p.add_argument(
        "--models",
        default=None,
        help="with --auto: comma-separated exact model shortlist to pin",
    )
    p.add_argument(
        "--include-models",
        default=None,
        help="with --auto: comma-separated models to union into the tier shortlist",
    )
    p.add_argument(
        "--exclude-models",
        default=None,
        help="with --auto: comma-separated models to remove from the tier shortlist",
    )
    p.add_argument(
        "--init-config",
        help=(
            "with --auto: write synthesized RunConfig JSON to this path, print rationale, and exit"
        ),
    )
    verbs = p.add_mutually_exclusive_group()
    verbs.add_argument(
        "--dry-run", action="store_true", help="resolve + estimate fanout offline; touch no GCP"
    )
    verbs.add_argument(
        "--stage-only",
        action="store_true",
        help="stage artifacts to GCS + emit the runnable command + manifest; do not submit",
    )
    verbs.add_argument(
        "--emit-airflow",
        action="store_true",
        help="render this run's Airflow DAG to a local dag_<run_id>.py; touch no GCP",
    )
    verbs.add_argument(
        "--quota",
        action="store_true",
        help="read this run's capacity meters in every candidate region and report what they "
        "allow, what they would clamp, and what a quota increase would buy in wall clock; "
        "reads only, launches nothing",
    )
    verbs.add_argument(
        "--probe",
        action="store_true",
        help="registry-first reconciled status of this config's run; escalate incomplete/stale "
        "jobs to their runtime; touch no runtime if the run is already terminal",
    )
    verbs.add_argument(
        "--cancel",
        action="store_true",
        help="stop this config's in-flight jobs and finalize the registry to CANCELLED; without "
        "--force this only PREVIEWS the blast radius and stops nothing",
    )
    verbs.add_argument(
        "--settle",
        action="store_true",
        help="repair this run's stale job rows from the probe's own verdicts (a probe that "
        "writes); without --force this only PREVIEWS what would be written",
    )
    verbs.add_argument(
        "--retry",
        action="store_true",
        help="classify what this run failed to produce and re-submit only the models that could "
        "still succeed; without --force this only PREVIEWS the decision table and launches "
        "nothing",
    )
    p.add_argument(
        "--job",
        help="with --probe/--cancel/--settle: narrow to one family "
        "(statistical/ml/deep_learning/native/ensemble)",
    )
    p.add_argument(
        "--reason",
        help="with --cancel/--settle/--retry --force: free-text reason recorded in the audit trail",
    )
    p.add_argument(
        "--feasibility",
        action="store_true",
        help="with --dry-run: read the source panel's per-series observation counts and report the "
        "fits behind the cells, the achieved-fold cohorts, and the min_train the panel supports; "
        "reads only, launches nothing",
    )
    p.add_argument(
        "--emit-out",
        help="where to write the emitted DAG (default: ./dag_<run_id>.py); implies --emit-airflow",
    )
    p.add_argument(
        "--with-retry",
        action="store_true",
        help="include the repair node in the emitted DAG: after the families finish it re-submits "
        "the cells they failed to produce, so the ensemble blends those too. Barrier ensembles "
        "only (a microbatch ensemble has already drained by then); with --emit-airflow",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="acknowledge re-running an already-run config (shapes the exists-vs-new guidance)",
    )
    p.add_argument(
        "--ignore-unavailable-models",
        action="store_true",
        help="filter the config's models list to those whose optional Python packages are "
        "installed in the current environment",
    )
    ns = p.parse_args(argv)

    # The two verbs whose help says "touch no GCP" are the only ones a core-only install can serve
    # (`--feasibility` turns the plan into a BigQuery read). Everything else reaches the registry or
    # a runtime, so name the extra here, before a `gs://` config or a registry lookup trips over a
    # bare ``ModuleNotFoundError`` further in.
    offline_verb = (
        (ns.dry_run and not ns.feasibility)
        or ns.emit_airflow
        or bool(ns.emit_out)
        or (ns.auto and (bool(ns.init_config) or bool(ns.benchmark) or ns.where == "local"))
    )
    if not offline_verb:
        require_extra("gcp", purpose="Every `main` verb except --dry-run and --emit-airflow")

    if ns.auto:
        from pathlib import Path

        from .autoforecast.autofocus_loop import run_auto_session
        from .autoforecast.blueprint import build_config as build_auto_config

        def _csv_list(val: str | None) -> list[str] | None:
            if not val:
                return None
            return [item.strip() for item in val.split(",") if item.strip()]

        data_source: object = ns.table
        future_df_auto: object = None
        horizon_val: int | None = ns.horizon
        if ns.benchmark:
            from .benchmarks import load_benchmark

            ds_bench = load_benchmark(ns.benchmark)
            data_source = ds_bench.df
            future_df_auto = ds_bench.future_df if not ds_bench.future_df.empty else None
            effective_argv = sys.argv[1:] if argv is None else list(argv)
            if not any(
                tok == "--horizon" or tok.startswith("--horizon=") for tok in effective_argv
            ):
                horizon_val = ds_bench.spec.horizon
        else:
            table_path = Path(str(ns.table))
            if table_path.is_file():
                import pandas as pd

                data_source = (
                    pd.read_parquet(table_path)
                    if table_path.suffix.lower() == ".parquet"
                    else pd.read_csv(table_path)
                )

        baselines_arg: str | list[str] | None = ns.baselines
        if isinstance(baselines_arg, str) and "," in baselines_arg:
            baselines_arg = _csv_list(baselines_arg)

        bp = build_auto_config(
            data_source,  # type: ignore[arg-type]
            future_df=future_df_auto,  # type: ignore[arg-type]
            horizon=horizon_val,
            tier=ns.tier,
            where=ns.where,
            goal=ns.goal,
            allowed_families=_csv_list(ns.allowed_families),
            models=_csv_list(ns.models),
            include_models=_csv_list(ns.include_models),
            exclude_models=_csv_list(ns.exclude_models),
            baselines=baselines_arg,
            holidays=_csv_list(ns.holidays),
            decision_metric=ns.decision_metric,
            n_folds=ns.n_folds,
            max_minutes=ns.max_minutes,
            max_wall_clock_minutes=ns.max_wall_clock_minutes,
            max_usd=ns.max_usd,
            only_available_models=ns.ignore_unavailable_models or ns.where == "local",
        )
        print(bp.explain())
        written_auto_cfg: str | None = None
        if ns.init_config:
            written_auto_cfg = str(bp.to_file(ns.init_config))
            _log.info("wrote synthesized RunConfig JSON: %s", written_auto_cfg)
            if not (ns.emit_airflow or ns.emit_out):
                return
        if ns.emit_airflow or ns.emit_out:
            max_p = (
                int(ns.max_passes)
                if ns.max_passes is not None
                else max(2, int(ns.max_autofocus_passes) + 1)
            )
            default_dag_path = (
                f"dag_autofocus_{bp.run_id}.py" if ns.autofocus else f"dag_{bp.run_id}.py"
            )
            out_dag_path = ns.emit_out or default_dag_path
            bp.emit_airflow_dag(
                written_auto_cfg,
                out_path=out_dag_path,
                autofocus=bool(ns.autofocus),
                autofocus_mode=ns.autofocus_mode,
                max_passes=max_p,
                with_retry=ns.with_retry,
            )
            _log.info("wrote Airflow DAG: %s", out_dag_path)
            return
        if ns.autofocus and not ns.dry_run and not ns.feasibility:
            f_auto = run_auto_session(
                data_source,  # type: ignore[arg-type]
                future_df=future_df_auto,  # type: ignore[arg-type]
                horizon=horizon_val,
                tier=ns.tier,
                where=ns.where,
                goal=ns.goal,
                allowed_families=_csv_list(ns.allowed_families),
                models=_csv_list(ns.models),
                include_models=_csv_list(ns.include_models),
                exclude_models=_csv_list(ns.exclude_models),
                baselines=baselines_arg,
                holidays=_csv_list(ns.holidays),
                decision_metric=ns.decision_metric,
                n_folds=ns.n_folds,
                autofocus=True,
                autofocus_mode=ns.autofocus_mode,
                max_passes=ns.max_passes,
                max_autofocus_passes=ns.max_autofocus_passes,
                max_minutes=ns.max_minutes,
                max_wall_clock_minutes=ns.max_wall_clock_minutes,
                max_usd=ns.max_usd,
                execute=True,
            )
            print(f_auto.ledger_df().to_string(index=False))
            bv_df = f_auto.baseline_value_df()
            if not bv_df.empty:
                print("\nBaseline Value Ladder:")
                print(bv_df.to_string(index=False))
            pa_df = f_auto.practitioner_assessment_df()
            if not pa_df.empty:
                print("\nPractitioner Trust & Evidence Assessment:")
                print(pa_df.to_string(index=False))
            return
        cfg = bp.config
    elif ns.run_id:
        # Restricted to --retry on purpose. The other verbs already reach a run through its config's
        # digest, so an id would be a convenience there; here it is the *only* way in for an
        # operator who was handed an id and nothing else, which is the case the flag exists for.
        if not ns.retry:
            p.error("--run-id is only supported with --retry; other verbs take --config")
        from .retry_run import config_for_run

        cfg = config_for_run(ns.run_id)
    else:
        cfg = load_config_uri(ns.config or ns.config_uri)
    if ns.ignore_unavailable_models:
        cfg = cfg.with_available_models()
    run_dispatch = run if run_fn is None else run_fn
    emit_dispatch = _emit_airflow if emit_airflow_fn is None else emit_airflow_fn
    probe_print = _print_probe_report if print_probe_report_fn is None else print_probe_report_fn
    cancel_print = (
        _print_cancel_report if print_cancel_report_fn is None else print_cancel_report_fn
    )
    settle_print = (
        _print_settle_report if print_settle_report_fn is None else print_settle_report_fn
    )
    retry_print = _print_retry_report if print_retry_report_fn is None else print_retry_report_fn
    if ns.emit_airflow or ns.emit_out:
        out = emit_dispatch(
            cfg, ns.config or ns.config_uri, out_path=ns.emit_out, with_retry=ns.with_retry
        )
        _log.info("wrote Airflow DAG: %s", out)
        return
    if ns.stage_only:
        result = launch_plan.stage_run(cfg, force=ns.force)
        _log.info("staged: %s", result.run_id)
        return
    if ns.quota:
        from .dag import gpu_usefulness_report, plan_dag
        from .quota.report import report_for_run

        for line in report_for_run(cfg):
            _log.info("%s", line)
        # A device that will be billed and barely used is a cost finding, so it belongs next to the
        # quota numbers rather than only in the submit log.
        for line in gpu_usefulness_report(cfg, plan_dag(cfg).jobs):
            _log.warning("%s", line)
        return
    if ns.probe:
        from .probes.reconcile import probe_run

        report = probe_run(make_run_id(cfg), job=ns.job)
        probe_print(report)
        return
    if ns.cancel:
        from .probes.cancel import cancel_run

        # --force is the cancel confirmation gate: without it, cancel_run only previews the blast
        # radius and stops nothing (the "never implicit" rule, §7.1).
        cancel_report = cancel_run(
            make_run_id(cfg), job=ns.job, confirm=ns.force, reason=ns.reason or ""
        )
        cancel_print(cancel_report)
        return
    if ns.settle:
        from .probes.settle import settle_run

        # --force is settle's confirmation gate too. The CLI spells every confirmation `--force`;
        # the SDK deliberately does not (`yes=`, not `confirm=`) because settle repairs a status
        # field in our own registry rather than stopping running work in the cloud.
        settle_report = settle_run(
            make_run_id(cfg), job=ns.job, yes=ns.force, reason=ns.reason or ""
        )
        settle_print(settle_report)
        return
    if ns.retry:
        from .retry_run import retry_run

        # `--force` is the retry confirmation gate as well, which makes the flag quadruple-purposed
        # (cancel, settle, retry, and `run`'s COMPLETED short-circuit). Deliberate: the CLI spells
        # every confirmation the same way so an operator never has to remember which verb wants
        # which word. It is emphatically *not* `run`'s force — that one re-runs a finished run
        # wholesale, which is the opposite of a targeted repair — so this path never reaches `run`.
        retry_report = retry_run(cfg, confirm=ns.force, reason=ns.reason or "")
        retry_print(retry_report)
        return
    # `--feasibility` implies the plan verb, the way `--emit-out` implies `--emit-airflow`. It is a
    # planning question, and a flag whose name promises a report must never be the thing that
    # launched a run because it was passed without `--dry-run`.
    dry_run = ns.dry_run or ns.feasibility
    run_id = run_dispatch(cfg, dry_run=dry_run, force=ns.force)
    _log.info("%s: %s", "planned" if dry_run else "submitted", run_id)
    # After the plan, not instead of it: the plan is the offline answer and stands on its own, and
    # the feasibility read is the optional extra that costs a query. Kept out of `run` so
    # `plan_run` stays GCP-free for every other caller.
    if ns.feasibility:
        for line in launch_plan.feasibility_report(cfg):
            _log.info("%s", line)


main_cli = _main
