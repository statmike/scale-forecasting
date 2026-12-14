"""Offline local playground for rapid forecasting, bake-offs, and prescriptive prototyping."""

from __future__ import annotations

from ..data_gen.samples import sample_data
from .bakeoff import BakeOff, bakeoff, run_model, summarize
from .catalog import available_models, build_config, metric_catalog, model_catalog
from .cli import playground_cli as _main
from .single_run import PlaygroundRun

__all__ = [
    "BakeOff",
    "PlaygroundRun",
    "_main",
    "available_models",
    "bakeoff",
    "build_config",
    "metric_catalog",
    "model_catalog",
    "run_model",
    "sample_data",
    "summarize",
]
