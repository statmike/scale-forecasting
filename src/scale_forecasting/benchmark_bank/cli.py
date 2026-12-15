"""CLI entrypoint for the synthetic DGP benchmark bank."""

from __future__ import annotations

from .synthetic_catalog import benchmark_catalog
from .synthetic_generators import load_benchmark


def _main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: ``python -m scale_forecasting.benchmarks [--list] [--name <dgp>]``."""
    import argparse
    import json

    parser = argparse.ArgumentParser(
        prog="scale_forecasting.benchmarks",
        description="Inspect or generate the 20 canonical Synthetic DGP Benchmark panels.",
    )
    parser.add_argument("--list", action="store_true", help="List all 20 canonical DGP benchmarks")
    parser.add_argument("--name", help="Generate and summarize one benchmark panel by name")
    parser.add_argument("--json", action="store_true", help="Output summary as JSON")
    args = parser.parse_args(argv)

    if args.list or not args.name:
        cat = benchmark_catalog()
        if args.json:
            print(json.dumps(cat.to_dict(orient="records"), indent=2))
        else:
            print(
                cat[["name", "expected_regime", "true_transform", "title"]].to_string(index=False)
            )
        return 0

    ds = load_benchmark(args.name)
    payload = {
        "spec": ds.spec.to_dict(),
        "hist_rows": len(ds.df),
        "future_rows": len(ds.future_df),
        "oracle_rows": len(ds.oracle_future_df),
        "columns": list(ds.df.columns),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Benchmark : {ds.spec.name} ({ds.spec.title})")
        print(f"Regime    : {ds.spec.expected_regime} | Transform: {ds.spec.true_transform}")
        print(
            f"Shape     : {len(ds.df)} hist rows ({ds.spec.n_series} series x H={ds.spec.horizon})"
        )
        print(f"Columns   : {', '.join(ds.df.columns)}")
        print(f"Actions   : {', '.join(ds.spec.expected_autofocus_actions)}")
    return 0


benchmark_cli = _main
