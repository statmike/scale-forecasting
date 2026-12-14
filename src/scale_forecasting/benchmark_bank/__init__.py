"""Synthetic DGP and real-world public time-series benchmark bank."""

from __future__ import annotations

from .public_catalog import (
    PUBLIC_BENCHMARK_NAMES,
    PUBLIC_BENCHMARK_SPECS,
    list_public_benchmarks,
    public_benchmark_catalog,
)
from .public_fetchers import fetch_public_benchmark, parse_monash_tsf_zip
from .schema import BenchmarkDataset, BenchmarkSpec, PublicBenchmarkSpec
from .synthetic_catalog import (
    BENCHMARK_NAMES,
    BENCHMARK_SPECS,
    benchmark_catalog,
    list_benchmarks,
)
from .synthetic_generators import load_benchmark

__all__ = [
    "BENCHMARK_NAMES",
    "BENCHMARK_SPECS",
    "PUBLIC_BENCHMARK_NAMES",
    "PUBLIC_BENCHMARK_SPECS",
    "BenchmarkDataset",
    "BenchmarkSpec",
    "PublicBenchmarkSpec",
    "benchmark_catalog",
    "fetch_public_benchmark",
    "list_benchmarks",
    "list_public_benchmarks",
    "load_benchmark",
    "parse_monash_tsf_zip",
    "public_benchmark_catalog",
]
