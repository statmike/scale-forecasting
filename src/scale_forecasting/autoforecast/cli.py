"""CLI entrypoint for ``python -m scale_forecasting.auto``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..policy.constants import EXPOSURE_TIERS
from .autofocus_loop import run_auto_session
from .blueprint import build_config


def _main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: ``python -m scale_forecasting.auto``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="scale_forecasting.auto",
        description="Glass-Box Auto-Forecaster & Bounded autofocus CLI.",
    )
    parser.add_argument(
        "--benchmark",
        default="dgp_01_smooth_seasonal",
        help="DGP benchmark name (or --source-table for BigQuery table)",
    )
    parser.add_argument("--source-table", help="BigQuery source table name")
    parser.add_argument(
        "--tier",
        default="wide_field",
        choices=list(EXPOSURE_TIERS),
        help="Observational Astronomy Exposure Tier",
    )
    parser.add_argument(
        "--where",
        default="auto",
        choices=["auto", "local", "bigquery", "cloud_cpu", "cloud_all"],
        help="Execution sandbox envelope",
    )
    parser.add_argument(
        "--goal",
        default="accuracy",
        choices=["accuracy", "probabilistic", "service_level", "fast"],
        help="Optimization objective",
    )
    parser.add_argument(
        "--autofocus-mode",
        default="dag",
        choices=["dag", "linear"],
        help="Autofocus topology: multi-branch tournament 'dag' or sequential 'linear'",
    )
    parser.add_argument(
        "--decision-metric",
        help="Optional explicit decision metric pin (e.g. wape, mase, rmse, pinball)",
    )
    parser.add_argument(
        "--init-config",
        help="Compile and write the Glass-Box RunConfig JSON to this path without running",
    )
    parser.add_argument(
        "--no-autofocus",
        action="store_true",
        help="Run a single pass without closed-loop autofocus",
    )
    parser.add_argument("--max-minutes", type=float, help="Wall-clock budget in minutes")
    parser.add_argument("--max-usd", type=float, help="Cloud cost budget in USD")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args(argv)

    if args.source_table:
        target_data: Any = args.source_table
        fut_df = None
    else:
        from ..benchmark_bank.synthetic_generators import load_benchmark

        bds = load_benchmark(args.benchmark)
        target_data = bds.df
        fut_df = bds.future_df if not bds.future_df.empty else None

    if args.init_config:
        bp = build_config(
            target_data,
            future_df=fut_df,
            tier=args.tier,
            where=args.where,
            goal=args.goal,
            decision_metric=args.decision_metric,
            max_minutes=args.max_minutes,
            max_usd=args.max_usd,
        )
        if args.init_config != "-":
            Path(args.init_config).write_text(bp.to_json(indent=2) + "\n", encoding="utf-8")
        if args.json:
            print(json.dumps(bp.to_dict(), indent=2))
        else:
            print(bp.summary())
            print("\nRationale Table:")
            print(bp.rationale_df.to_string(index=False))
        return 0

    session = run_auto_session(
        target_data,
        future_df=fut_df,
        tier=args.tier,
        where=args.where,
        goal=args.goal,
        decision_metric=args.decision_metric,
        autofocus=not args.no_autofocus,
        autofocus_mode=args.autofocus_mode,
        max_minutes=args.max_minutes,
        max_usd=args.max_usd,
    )
    ledger = session.ledger_df()
    if args.json:
        print(
            json.dumps(
                {"run_id": session.run_id, "passes": ledger.to_dict(orient="records")}, indent=2
            )
        )
    else:
        if session.blueprint is not None:
            print(session.blueprint.summary())
        print("\nAutofocus Pass Ledger:")
        print(ledger.to_string(index=False))
    return 0


auto_cli = _main
