"""CLI entrypoint for ``python -m scale_forecasting.registry.ops`` (Layer 6 leaf).

Isolated strictly above both ``registry.*`` and ``ray_reaper`` so ``registry.ops``
never forms a cycle with ``ray_reaper``.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from typing import Any

from ..errors import configure_cli_logging, get_logger, require_extra
from .backup import EXPORT_FORMATS, export, snapshot
from .close_runs import close_runs
from .doctor import doctor, format_doctor, init
from .drop_run import drop_run
from .orphans import sweep_orphans

_log = get_logger(__name__)


def run_ops_cli(
    argv: list[str] | None = None,
    *,
    handlers: Mapping[str, Any] | None = None,
) -> None:
    """Execute ``python -m scale_forecasting.registry.ops <verb> [...]``."""
    configure_cli_logging()
    require_extra("gcp", purpose="Registry operations")
    h = handlers or {}
    fn_init = h.get("init", init)
    fn_doctor = h.get("doctor", doctor)
    fn_format_doctor = h.get("format_doctor", format_doctor)
    fn_close_runs = h.get("close_runs", close_runs)
    fn_drop_run = h.get("drop_run", drop_run)
    fn_sweep_orphans = h.get("sweep_orphans", sweep_orphans)
    fn_snapshot = h.get("snapshot", snapshot)
    fn_export = h.get("export", export)

    parser = argparse.ArgumentParser(
        prog="registry-ops",
        description="Manage one scale-forecasting registry (the dataset SF_REGISTRY_DATASET_ID, "
        "or SF_DATASET_ID, resolves to). No full-wipe verb — delete the dataset in BigQuery.",
    )
    sub = parser.add_subparsers(dest="verb", required=True)

    p_init = sub.add_parser("init", help="create this registry's tables + views (idempotent)")
    p_init.add_argument(
        "--create-dataset",
        action="store_true",
        help="also create the dataset if absent (Terraform normally owns this)",
    )
    sub.add_parser("doctor", help="read-only health report")

    p_close = sub.add_parser(
        "close-runs", help="finalize abandoned RUNNING headers from their own job rows"
    )
    p_close.add_argument(
        "run_ids", nargs="*", help="run ids to close (default: every stuck header)"
    )
    p_close.add_argument("--yes", action="store_true", help="execute (default is a preview)")

    p_drop = sub.add_parser("drop-run", help="delete named run(s): artifacts, models, rows")
    p_drop.add_argument("run_ids", nargs="+", help="one or more run ids")
    p_drop.add_argument("--yes", action="store_true", help="execute (default is a preview)")
    p_drop.add_argument("--force", action="store_true", help="drop even if a run looks in-flight")

    p_sweep = sub.add_parser("sweep-orphans", help="delete artifacts with no run_registry row")
    p_sweep.add_argument("--yes", action="store_true", help="execute (default is a preview)")

    p_reap = sub.add_parser("reap-clusters", help="delete Ray clusters whose run has finished")
    p_reap.add_argument(
        "--region",
        action="append",
        dest="regions",
        default=None,
        help="a region to sweep; repeatable (default: the data-plane region alone)",
    )
    p_reap.add_argument(
        "--min-age-seconds",
        type=float,
        default=None,
        help="how old a cluster with no run header must be before it counts as garbage",
    )
    p_reap.add_argument("--yes", action="store_true", help="execute (default is a preview)")

    p_snap = sub.add_parser("snapshot", help="BigQuery table snapshots of the registry")
    p_snap.add_argument("suffix", help="names the snapshot set, e.g. 20260831")
    p_snap.add_argument("--into", default=None, help="target dataset (default: the registry's own)")
    p_snap.add_argument("--expiration-days", type=int, default=None, help="snapshot TTL in days")

    p_exp = sub.add_parser("export", help="dump the registry to GCS")
    p_exp.add_argument("destination", help="gs:// prefix to export under")
    p_exp.add_argument("--format", default="PARQUET", choices=EXPORT_FORMATS, dest="fmt")

    ns = parser.parse_args(argv)
    if ns.verb == "init":
        fn_init(create_dataset=ns.create_dataset)
    elif ns.verb == "doctor":
        _log.warning("%s", fn_format_doctor(fn_doctor()))
    elif ns.verb == "close-runs":
        fn_close_runs(ns.run_ids or None, yes=ns.yes)
    elif ns.verb == "drop-run":
        fn_drop_run(ns.run_ids, yes=ns.yes, force=ns.force)
    elif ns.verb == "sweep-orphans":
        fn_sweep_orphans(yes=ns.yes)
    elif ns.verb == "reap-clusters":
        from ..ray_reaper import DEFAULT_MIN_AGE_SECONDS, reap_clusters

        reap_clusters(
            regions=ns.regions,
            min_age_seconds=(
                DEFAULT_MIN_AGE_SECONDS if ns.min_age_seconds is None else ns.min_age_seconds
            ),
            yes=ns.yes,
        )
    elif ns.verb == "snapshot":
        fn_snapshot(ns.suffix, into=ns.into, expiration_days=ns.expiration_days)
    elif ns.verb == "export":
        fn_export(ns.destination, fmt=ns.fmt)
