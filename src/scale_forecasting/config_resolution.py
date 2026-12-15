"""High-level RunConfig variant expansion and installed-model resolution helpers."""

from __future__ import annotations

from typing import Any

from .config_schema import RunConfig


def expand_config_variants(cfg: RunConfig) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Expand univariate baselines and ablation modes for ``cfg``."""
    from .features.model_variants import expand_model_variants

    return expand_model_variants(cfg)


def filter_available_config_models(cfg: RunConfig) -> RunConfig:
    """Return a copy of ``cfg`` restricted to locally installed models."""
    return cfg.with_available_models()
