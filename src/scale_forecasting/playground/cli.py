"""CLI entrypoint for ``python -m scale_forecasting.playground``."""

from __future__ import annotations

from .bakeoff import run_model, summarize
from .catalog import available_models


def _main(argv: list[str] | None = None) -> int:
    """``python -m scale_forecasting.playground`` — the dev loop from the terminal.

    Secondary to the notebook (which is the first-class dev surface), this exists for CI
    and quick checks. ``--list`` shows the models; otherwise run one and print the summary.
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="scale_forecasting.playground",
        description="Run one forecasting model on sample data, offline.",
    )
    parser.add_argument("--list", action="store_true", help="list available models and exit")
    parser.add_argument("--model", help="model name to run (see --list)")
    parser.add_argument("--freq", default="D", help="frequency (D, W, MS, ME, h)")
    parser.add_argument("--horizon", type=int, default=28, help="forecast horizon (steps)")
    parser.add_argument("--backtest", action="store_true", help="score with a 3-fold backtest")
    parser.add_argument("--exog", action="store_true", help="include the example exog driver")
    args = parser.parse_args(argv)

    if args.list or not args.model:
        print("available models:")
        for name in available_models():
            print(f"  {name}")
        if not args.model:
            print("\nrun one with: --model <name> [--backtest] [--exog] [--freq D]")
        return 0

    run = run_model(
        args.model,
        freq=args.freq,
        horizon=args.horizon,
        backtest=args.backtest,
        with_exog=args.exog,
    )
    print(summarize(run))
    return 0 if run.result.status == "ok" else 1


playground_cli = _main
