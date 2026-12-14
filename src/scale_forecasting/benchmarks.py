"""Synthetic DGP & Public Benchmark Bank — backward-compatible facade over ``benchmark_bank``."""

from __future__ import annotations

from .benchmark_bank.cli import benchmark_cli as _main
from .benchmark_bank.public_catalog import (
    PUBLIC_BENCHMARK_NAMES,
    PUBLIC_BENCHMARK_SPECS,
    list_public_benchmarks,
    public_benchmark_catalog,
)
from .benchmark_bank.public_fetchers import fetch_public_benchmark
from .benchmark_bank.public_fetchers import parse_monash_tsf_zip as _parse_monash_tsf_zip
from .benchmark_bank.schema import BenchmarkDataset, BenchmarkSpec, PublicBenchmarkSpec
from .benchmark_bank.synthetic_catalog import (
    BENCHMARK_NAMES,
    BENCHMARK_SPECS,
    benchmark_catalog,
    list_benchmarks,
)
from .benchmark_bank.synthetic_generators import load_benchmark

__all__ = [
    "BENCHMARK_NAMES",
    "BENCHMARK_SPECS",
    "PUBLIC_BENCHMARK_NAMES",
    "PUBLIC_BENCHMARK_SPECS",
    "BenchmarkDataset",
    "BenchmarkSpec",
    "PublicBenchmarkSpec",
    "_main",
    "_parse_monash_tsf_zip",
    "benchmark_catalog",
    "fetch_public_benchmark",
    "list_benchmarks",
    "list_public_benchmarks",
    "load_benchmark",
    "public_benchmark_catalog",
]

if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(_main())
